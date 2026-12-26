"""통합 렌더 엔진: 출력 픽셀별 월드 방향 → 공장보정 렌즈 좌표 샘플링 + 겹침띠 플로우 블렌딩.

equirect·인물 앵글·4K 마스터가 모두 이 엔진 하나로 원본(듀얼 어안)에서 직접 렌더된다.
월드 좌표: x 오른쪽, y 아래, z 정면(렌즈0 광축). 경도(yaw)는 +x 쪽이 +, 위도(pitch)는 위가 +
— ffmpeg v360(yaw/pitch)과 같은 규약이라 people.json 각도를 그대로 쓴다.
"""
import math, os, subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .calib import euler, offset_v6_from_metadata, omni_project, parse_offset_v6, read_metadata_bytes

CROP, STREAM_SCALE = 32, 0.5      # 보정 좌표(7744) → 센서 크롭 7680 → 스트림 3840
FEATHER = float(os.environ.get("MULTICAM360_FEATHER", "0.12"))   # 광축 cos 기준 페더 폭
# 어안 → 출력 보간. 선형은 저역통과처럼 뭉개져 Studio 대비 선명도 72%(본체)·53%(이음새)로 측정됨(M15) → 큐빅 기본
INTERP = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}[
    os.environ.get("MULTICAM360_INTERP", "cubic")]
# 인코딩 전 마감 필터(ffmpeg -vf). 노이즈가 많으면 인코더가 비트를 노이즈에 써서 디테일을 잃는다(M15 실측:
# 프레임 선명도 Studio 대비 1.24 → 인코딩 후 0.87). 빈 값이면 끔
# M15 실측(Studio 대비): 약한 시간축 디노이즈 + 약한 언샤프가 인코딩 손실을 가장 잘 보완
FINISH_VF = os.environ.get("MULTICAM360_FINISH_VF", "hqdn3d=6:4.5:9:6.75,unsharp=5:5:0.6:5:5:0")


# 색 변환은 BT.709로 고정: 기본값(BT.601)으로 풀고 다시 묶으면 밝기·색이 틀어지고 태그도 비어
# Studio 대비 밝기 −4로 측정됐다(M15). 원본 insv·Studio 출력은 BT.709·TV 범위
DEC_COLOR = "scale=in_color_matrix=bt709:in_range=tv"
ENC_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]


TEN_BIT = os.environ.get("MULTICAM360_10BIT", "1") == "1"      # Studio 출력과 같은 10비트(main10)
ENC_Q = os.environ.get("MULTICAM360_ENC_Q", "70")                 # 품질 고정(VideoToolbox -q:v 1~100). 빈 값이면 비트레이트 지정
DRAFT_Q = os.environ.get("MULTICAM360_DRAFT_Q", "55")             # 각도만 고르는 파노라마 미리보기. 70과 눈으로 같고 크기는 3분의 1(받아 오는 시간이 그만큼 준다)


def _enc_vf(draft=False):
    ten = TEN_BIT and not draft
    vf = ",".join(x for x in ("" if draft else FINISH_VF, "scale=out_color_matrix=bt709:out_range=tv", f"format={'p010le' if ten else 'yuv420p'}") if x)
    return ["-vf", vf] + ENC_TAGS + (["-profile:v", "main10"] if ten else [])


def _enc_rate(br, draft=False):
    return ["-q:v", DRAFT_Q if draft else ENC_Q] if ENC_Q else ["-b:v", br]
FLOW_SCALE = 0.5
FLOW_EMA = float(os.environ.get("MULTICAM360_FLOW_EMA", "0.8"))   # M15-3: 0.6→0.8, 프레임 간 플로우 변화 6.1→0.8px
FLOW_MAX_ELEV = float(os.environ.get("MULTICAM360_FLOW_MAX_ELEV", "55"))   # 이 고도 밖(천장·바닥 극)은 플로우 생략, 페더만
FLOW_TILE = int(os.environ.get("MULTICAM360_FLOW_TILE", "0"))              # 플로우 영역 세로 분할(0 = 세로 전체 한 스트립, M15-2 실측 최선)
# 이음새 합성 방식: feather = 선형 알파 / band2 = 저주파 넓게·고주파 좁게 + 플로우 신뢰도 낮은 곳은 한쪽 렌즈만
SEAM_MODE = os.environ.get("MULTICAM360_SEAM_MODE", "band2")
BAND2_K = float(os.environ.get("MULTICAM360_BAND2_K", "10"))       # 고주파 알파 기울기(클수록 좁은 전환)
LOW_CONF = os.environ.get("MULTICAM360_LOW_CONF", "1") == "1"      # 두 렌즈가 안 맞는 곳은 저주파도 넓게 섞지 않는다. 섞으면 가까운 사람의 옆선에 뿌연 테가 생긴다
BAND2_SIGMA = float(os.environ.get("MULTICAM360_BAND2_SIGMA", "6"))  # 저/고주파 분리 가우시안 σ(px)
CONF_FB = float(os.environ.get("MULTICAM360_CONF_FB", "1.5"))      # 전후방 플로우 불일치 허용(px, 출력 해상도)
CONF_RES = float(os.environ.get("MULTICAM360_CONF_RES", "24"))     # 정렬 후 밝기 잔차 허용(0~255)
FLOW_SMOOTH = float(os.environ.get("MULTICAM360_FLOW_SMOOTH", "32"))   # 플로우 공간 평활 σ(px, 출력 해상도). 0=끔. 패치 단위 물결(워프 출렁임) 억제
FLOW_VCLAMP = float(os.environ.get("MULTICAM360_FLOW_VCLAMP", "3"))   # 수직 플로우 성분 상한(px). 시차는 거의 수평이라 수직은 보정 잔차 수준만. 0=끔
FLOW_MAX = float(os.environ.get("MULTICAM360_FLOW_MAX", "0"))         # 플로우 크기 상한(px). 0=끔
EMA_ADAPT = float(os.environ.get("MULTICAM360_EMA_ADAPT", "0"))    # >0이면 플로우 변화량(px)에 따라 EMA 감쇠(σ). 기본 0 — DIS 잡음(~6px)이 σ를 넘어 평활이 꺼지던 실측


# ---------- 방향 격자 ----------

def equirect_dirs(W):
    H = W // 2
    lon = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi
    lat = (np.arange(H) + 0.5) / H * np.pi - np.pi / 2          # 위쪽 행 = 음수 = 위
    LON, LAT = np.meshgrid(lon, lat)
    return np.stack([np.cos(LAT) * np.sin(LON), np.sin(LAT), np.cos(LAT) * np.cos(LON)], -1)


def flat_dirs(yaw, pitch, hfov, w, h):
    """직선 원근(rectilinear) 화면. 세로 화각은 hfov와 화면비로 정확히 결정."""
    f = (w / 2) / math.tan(math.radians(hfov / 2))
    xs = (np.arange(w) + 0.5 - w / 2) / f
    ys = (np.arange(h) + 0.5 - h / 2) / f
    X, Y = np.meshgrid(xs, ys)
    r = np.stack([X, Y, np.ones_like(X)], -1)
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    return _orient(r, yaw, pitch)[0]   # 위로 들기(pitch+) 후 +x 쪽으로 돌기(yaw+)


def _orient(r, yaw, pitch):
    p, y = math.radians(pitch), math.radians(yaw)
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    return r @ (Ry @ Rx).T, Ry @ Rx


def pannini_scale(hfov, w, d):
    """파니니 화면에서 가장자리(±hfov/2)가 화면 폭 끝에 오도록 하는 픽셀 배율."""
    phi = math.radians(hfov / 2)
    xmax = (d + 1) / (d + math.cos(phi)) * math.sin(phi)
    return (w / 2) / xmax


def pannini_dirs(yaw, pitch, hfov, w, h, d=0.7):
    """파니니 투영 화면 (Sharpless 일반식). d=0 → 직선 원근, d=1 → 표준 파니니.
    세로선은 곧게 유지하고 가로 가장자리 늘어짐을 줄인다 — 넓은 화각 인물 화면용."""
    f = pannini_scale(hfov, w, d)
    xs = (np.arange(w) + 0.5 - w / 2) / f
    ys = (np.arange(h) + 0.5 - h / 2) / f
    X, Y = np.meshgrid(xs, ys)
    k = X ** 2 / (d + 1) ** 2
    disc = np.clip(k ** 2 * d ** 2 - (k + 1) * (k * d ** 2 - 1), 0, None)
    cphi = (-k * d + np.sqrt(disc)) / (k + 1)
    S = (d + 1) / (d + cphi)
    phi = np.arctan2(X, S * cphi)
    theta = np.arctan(Y / S)                       # y 아래 + (화면 좌표)
    r = np.stack([np.sin(phi) * np.cos(theta), np.sin(theta), np.cos(phi) * np.cos(theta)], -1)
    return _orient(r, yaw, pitch)[0]


def pannini_project(cam_dir, hfov, w, h, d=0.7):
    """카메라 좌표 방향 → 파니니 화면 픽셀 (pannini_dirs의 역)."""
    x, y, z = cam_dir
    phi = math.atan2(x, z)
    theta = math.atan2(y, math.hypot(x, z))
    S = (d + 1) / (d + math.cos(phi))
    f = pannini_scale(hfov, w, d)
    return w / 2 + f * S * math.sin(phi), h / 2 + f * S * math.tan(theta)


def dir_to_yaw_pitch(d):
    return math.degrees(math.atan2(d[0], d[2])), math.degrees(-math.asin(d[1] / np.linalg.norm(d)))


# ---------- 렌즈 ----------

def load_lenses(meta_path):
    return parse_offset_v6(offset_v6_from_metadata(read_metadata_bytes(meta_path)))


def lens_rotations(lenses):
    """렌즈별 월드→카메라 회전. 규칙 근거: re/README.md (오일러 zxy, 렌즈1 = 상대회전 + Y축 180°).
    z(약 90°, 센서 장착각)는 두 렌즈에 렌즈1 값을 같이 쓴다 — 렌즈별 z를 그대로 쓰면 두 z 차이(X6 0.77°)만큼
    렌즈1이 광축 둘레로 돌아 이음새에 세로 단차가 남았다. 9개 클립 45프레임 실측 잔차 −0.796°(클립별 −0.78~−0.82)와
    이 규칙의 보정량 −0.765°가 0.03° 안에서 일치하고, 기울기 성분은 0(re/lens_roll_est.py, 2026-10-26)."""
    z = lenses[1]["rot"][2]
    R = [euler(l["rot"][0], l["rot"][1], z, "zxy").T for l in lenses]
    M1 = R[1] @ R[0].T @ np.diag([-1.0, 1, -1])
    corr = os.environ.get("MULTICAM360_LENS1_CORR")            # 실험용: "롤,x,y"(도) — 렌즈1 샘플링 방향에 추가 회전
    if corr:
        r, x, y = (float(v) for v in corr.split(","))
        M1 = M1 @ euler(x, y, r, "xyz")
    return [np.eye(3), M1]


class Projector:
    """하나의 출력 화면(방향 격자)에 대한 샘플링 맵·블렌딩 가중치·플로우 영역."""

    def __init__(self, lenses, dirs, stream_w=3840, flow=True, feather=None):
        feather = FEATHER if feather is None else feather
        self.h, self.w = dirs.shape[:2]
        self.S, self.flow_on = stream_w, flow
        scale = STREAM_SCALE * stream_w / 3840     # 입력이 축소 프레임이면 좌표도 같이 축소
        D = dirs.reshape(-1, 3)
        mx, my, wts = [], [], []
        for k, (L, M) in enumerate(zip(lenses, lens_rotations(lenses))):
            rays = D @ M.T
            px, valid = omni_project(rays, L)
            lx = (px[:, 0] - k * L["size"][1] - CROP) * scale
            ly = (px[:, 1] - CROP) * scale
            inside = valid & (lx >= 0) & (lx < stream_w - 1) & (ly >= 0) & (ly < stream_w - 1)
            z = rays[:, 2] / np.linalg.norm(rays, axis=1)
            wts.append((np.clip((z - np.cos(L["max_fov"])) / feather, 0, 1) * inside).reshape(self.h, self.w))
            mx.append(np.clip(lx + k * stream_w, 0, 2 * stream_w - 1).reshape(self.h, self.w).astype(np.float32))
            my.append(np.clip(ly, 0, stream_w - 1).reshape(self.h, self.w).astype(np.float32))
        self.alpha = (wts[1] / (wts[0] + wts[1] + 1e-6)).astype(np.float32)   # 0=렌즈0, 1=렌즈1
        use1 = self.alpha >= 0.5
        self.full = cv2.convertMaps(np.where(use1, mx[1], mx[0]), np.where(use1, my[1], my[0]), cv2.CV_16SC2)
        self.mx, self.my = mx, my
        band = (self.alpha > 0.001) & (self.alpha < 0.999)
        elev = np.degrees(np.abs(np.arcsin(np.clip(dirs[..., 1], -1, 1))))
        self.regions = []                     # (y0, y1, x0, x1, flow)
        self.zone = (elev < FLOW_MAX_ELEV)    # 영역이 겹치면(고도 경계 타일·세로 스트립) 플로우 결과를 페더가 덮지 않게 구역으로 가른다
        for flow_zone in (True, False):
            zone = band & (self.zone == flow_zone)
            if FLOW_TILE:
                row_spans = [(r0, min(r0 + FLOW_TILE, self.h)) for r0 in range(0, self.h, FLOW_TILE)]
            else:                                  # 세로 스트립: 그 구역이 실제로 차지하는 행 범위만(극 쪽 행은 페더 구역으로)
                rows = np.where(zone.any(1))[0]
                row_spans = [(g[0], g[-1] + 1) for g in np.split(rows, np.where(np.diff(rows) > 1)[0] + 1)] if len(rows) else []
            for r0, r1 in row_spans:
                cols = np.where(zone[r0:r1].any(0))[0]
                if not len(cols):
                    continue
                for g in np.split(cols, np.where(np.diff(cols) > 1)[0] + 1):
                    self.regions.append((r0, r1, max(g[0] - 16, 0), min(g[-1] + 17, self.w), flow_zone))
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) if flow else None
        self.prev = {}

    def __call__(self, pair):
        """pair = 두 렌즈 hstack (S, 2S, 3) uint8 → 출력 (h, w, 3) uint8"""
        out = cv2.remap(pair, *self.full, INTERP)
        for i, (y0, y1, x0, x1, flow) in enumerate(self.regions):
            a = self.alpha[y0:y1, x0:x1]
            m = (a > 0.001) & (a < 0.999) & (self.zone[y0:y1, x0:x1] == flow)
            if not m.any():
                continue
            m0x, m0y = self.mx[0][y0:y1, x0:x1], self.my[0][y0:y1, x0:x1]
            m1x, m1y = self.mx[1][y0:y1, x0:x1], self.my[1][y0:y1, x0:x1]
            conf = None
            if flow and self.flow_on:
                I0 = cv2.remap(pair, m0x, m0y, cv2.INTER_LINEAR)        # 플로우 추정용(저해상도로 줄여 씀)
                I1 = cv2.remap(pair, m1x, m1y, cv2.INTER_LINEAR)
                g0 = cv2.resize(cv2.cvtColor(I0, cv2.COLOR_BGR2GRAY), None, fx=FLOW_SCALE, fy=FLOW_SCALE)
                g1 = cv2.resize(cv2.cvtColor(I1, cv2.COLOR_BGR2GRAY), None, fx=FLOW_SCALE, fy=FLOW_SCALE)
                if min(g0.shape) >= 16:
                    # 두 렌즈 노출 차이가 플로우를 흔들지 않게 밝기 정규화
                    g1 = np.clip((g1.astype(np.float32) - g1.mean()) * (g0.std() / (g1.std() + 1e-6)) + g0.mean(),
                                 0, 255).astype(np.uint8)
                    Fs = self.dis.calc(g0, g1, None)
                    if FLOW_SMOOTH > 0:
                        Fs = cv2.GaussianBlur(Fs, (0, 0), FLOW_SMOOTH * FLOW_SCALE)
                    if FLOW_VCLAMP > 0:
                        Fs[..., 1] = np.clip(Fs[..., 1], -FLOW_VCLAMP * FLOW_SCALE, FLOW_VCLAMP * FLOW_SCALE)
                    if FLOW_MAX > 0:
                        mag = np.hypot(Fs[..., 0], Fs[..., 1]); lim = FLOW_MAX * FLOW_SCALE
                        Fs *= np.where(mag > lim, lim / (mag + 1e-6), 1.0)[..., None]
                    F = cv2.resize(Fs, (x1 - x0, y1 - y0)) / FLOW_SCALE
                    if SEAM_MODE == "band2":
                        conf = self._confidence(g0, g1, Fs, (x1 - x0, y1 - y0))
                    if i in self.prev:
                        P = self.prev[i]
                        if EMA_ADAPT > 0:        # 움직임이 큰 곳은 이전 플로우를 버린다(지연 고스트 방지)
                            d2 = ((F - P) ** 2).sum(-1)
                            w = (FLOW_EMA * np.exp(-d2 / (EMA_ADAPT ** 2)))[..., None]
                            F = w * P + (1 - w) * F
                        else:
                            F = FLOW_EMA * P + (1 - FLOW_EMA) * F
                    self.prev[i] = F
                    gy, gx = np.mgrid[0:y1 - y0, 0:x1 - x0].astype(np.float32)
                    # 플로우를 좌표 맵에 합성한 뒤 원본에서 한 번만 샘플링 — 두 번 보간하면 이음새가 뭉개짐(M15 실측)
                    w0 = (gx - a * F[..., 0], gy - a * F[..., 1]); w1 = (gx + (1 - a) * F[..., 0], gy + (1 - a) * F[..., 1])
                    m0x, m0y = (cv2.remap(m, *w0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for m in (m0x, m0y))
                    m1x, m1y = (cv2.remap(m, *w1, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for m in (m1x, m1y))
            I0 = cv2.remap(pair, m0x, m0y, INTERP)
            I1 = cv2.remap(pair, m1x, m1y, INTERP)
            if SEAM_MODE == "band2":
                blended = self._band2(I0, I1, a, conf, i)
            else:
                a3 = a[..., None]
                blended = (I0 * (1 - a3) + I1 * a3).astype(np.uint8)
            out[y0:y1, x0:x1] = np.where(m[..., None], blended, out[y0:y1, x0:x1])
        return out

    def _confidence(self, g0, g1, Fs, size):
        return cv2.resize(flow_confidence(self.dis, g0, g1, Fs), size)

    def _band2(self, I0, I1, a, conf, i):
        if conf is not None:
            key = ("conf", i)
            if key in self.prev:                      # 신뢰도 맵도 시간축으로 눌러 전환 플리커 억제
                conf = 0.5 * self.prev[key] + 0.5 * conf
            self.prev[key] = conf
        return band2_blend(I0, I1, a, conf)


def flow_confidence(dis, g0, g1, Fs, Fb=None):
    """플로우 신뢰도 0~1 (플로우 해상도). 전후방 불일치가 크거나 정렬 뒤 밝기 잔차가 큰 곳(가림·오대응)은 0. Fb는 미리 잰 역방향 플로우"""
    if Fb is None: Fb = dis.calc(g1, g0, None)
    gy, gx = np.mgrid[0:g0.shape[0], 0:g0.shape[1]].astype(np.float32)
    Fbw = cv2.remap(Fb, gx + Fs[..., 0], gy + Fs[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb_err = np.hypot(*(Fs + Fbw).transpose(2, 0, 1)) / FLOW_SCALE
    g1w = cv2.remap(g1, gx + Fs[..., 0], gy + Fs[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    res = cv2.GaussianBlur(cv2.absdiff(g0, g1w).astype(np.float32), (0, 0), 1.5)
    c = np.exp(-(fb_err / CONF_FB) ** 2) * np.exp(-(res / CONF_RES) ** 2)
    return cv2.GaussianBlur(c.astype(np.float32), (0, 0), 4)


def band2_blend(I0, I1, a, conf, sigma=BAND2_SIGMA, cut=None):
    """저주파는 넓은 알파로(노출·비네팅 단차 숨김), 고주파는 좁은 전환으로(잔여 플로우 오차 블러 방지).
    신뢰도 낮은 곳은 고주파를 한쪽 렌즈에서만 가져온다(고스트 대신 한쪽 원본 선명도).
    out = L0(1−a) + L1·a + H0(1−a_hi) + H1·a_hi  =  I0 + (I1−I0)·a_hi + (L1−L0)·(a−a_hi)"""
    h, w = a.shape
    m = np.float32(.5 / BAND2_K)
    c = np.float32(.5) if cut is None else np.clip(cut, m, np.float32(1) - m)          # 밴드 끝에서 a_hi가 0·1에 닿도록 가르는 자리를 안쪽으로 제한
    a_hi = np.clip((a - c) * np.float32(BAND2_K) + np.float32(0.5), np.float32(0), np.float32(1))
    if conf is not None:
        a_hi = conf * a_hi + (1 - conf) * (a >= c).astype(np.float32)
    # 저주파는 1/4 해상도에서 블러 후 확대(σ/4) — 같은 결과에 블러 비용 1/16
    small = (max(w // 4, 1), max(h // 4, 1))
    lo = lambda img: cv2.GaussianBlur(cv2.resize(img, small, interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), sigma / 4)
    dL = cv2.resize(lo(I1) - lo(I0), (w, h), interpolation=cv2.INTER_LINEAR)          # 작은 해상도에서 float 변환
    out = cv2.blendLinear(I0, I1, 1 - a_hi, a_hi).astype(np.float32)                  # I0 + (I1−I0)·a_hi
    lo_w = (a - a_hi) * conf if LOW_CONF and conf is not None else a - a_hi
    out += dL * (lo_w[..., None] if I0.ndim == 3 else lo_w)
    return np.rint(np.clip(out, 0, 255)).astype(np.uint8)


# ---------- 영상 렌더: 디코딩 1회 → 출력 여러 개 ----------

def src_layout(src):
    """원본의 형식 → (ffmpeg에서 두 렌즈를 나란히 놓는 필터, 렌즈 한쪽의 폭).
    insv는 렌즈마다 영상 줄이 하나씩(3840), 카메라가 함께 만드는 .lrv는 한 줄에 두 렌즈가 나란히(2048x1024) 들어 있고 좌우 자리가 반대다.
    자리만 바꾸면 같은 번호의 프레임이 insv와 0.04px 안에서 겹친다(X6 실측 2026-12-25)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0", src],
                         capture_output=True, text=True, check=True).stdout.split()
    w, h = (int(x) for x in out[0].strip(",").split(",")[:2])
    if w == 2 * h:
        return "[0:v:0]split[la][lb];[la]crop=iw/2:ih:iw/2:0[l0];[lb]crop=iw/2:ih:0:0[l1];[l0][l1]hstack", h
    return "[0:0][0:1]hstack", w


def render_many(src, outputs, start=None, dur=None, fps="30000/1001"):
    """outputs: [(Projector, out_path, bitrate)]. 원본을 한 번만 디코딩해 모든 출력에 동시에 쓴다."""
    pair_vf, S = src_layout(src)
    dec = ["ffmpeg", "-v", "error", "-hwaccel", "videotoolbox"] + (["-ss", str(start)] if start is not None else []) + \
          (["-t", str(dur)] if dur is not None else []) + \
          ["-i", src, "-filter_complex", f"{pair_vf},{DEC_COLOR},format=bgr24[v]", "-map", "[v]", "-f", "rawvideo", "-"]
    encs = []
    for pj, path, br in outputs:
        encs.append(subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{pj.w}x{pj.h}", "-r", fps,
             "-i", "-"] + (["-ss", str(start)] if start is not None else []) + (["-t", str(dur)] if dur is not None else []) +
            ["-i", src, "-map", "0:v", "-map", "1:a:0"] + _enc_vf() + ["-c:v", "hevc_videotoolbox"] + _enc_rate(br) + ["-tag:v", "hvc1",
             "-c:a", "aac", "-b:a", "192k", "-shortest", path], stdin=subprocess.PIPE, bufsize=10 ** 8))
    pd = subprocess.Popen(dec, stdout=subprocess.PIPE, bufsize=10 ** 8)
    fsz, n = S * 2 * S * 3, 0
    try:
        while True:
            buf = pd.stdout.read(fsz)
            if len(buf) < fsz:
                break
            pair = np.frombuffer(buf, np.uint8).reshape(S, 2 * S, 3)
            for (pj, _, _), e in zip(outputs, encs):
                e.stdin.write(pj(pair).tobytes())
            n += 1
    finally:
        for e in encs:
            e.stdin.close()
        rcs = [e.wait() for e in encs]
        pd.wait()
    if any(rcs) or pd.returncode:
        raise RuntimeError(f"인코딩/디코딩 실패 dec={pd.returncode} enc={rcs}")
    return n


# 동적 렌더 이음새: band2 = 카메라에 붙은 이음새 띠에서 플로우 정렬 + 2밴드 합성 / feather = 가중치 페더만
DYN_SEAM = os.environ.get("MULTICAM360_DYN_SEAM", "band2")
SEAM_PPD = 12          # 이음새 띠 플로우 해상도(px/도) — 정적 렌더 플로우 해상도(70°·1920폭 출력의 절반)와 같다
FLOW_EVERY = int(os.environ.get("MULTICAM360_FLOW_EVERY", "5"))      # seam="flow"는 다섯 장에 한 번 잰다. 두 렌즈의 어긋남은 천천히 변한다
SEAM_EVERY = int(os.environ.get("MULTICAM360_SEAM_EVERY", "2"))      # seam="band2"가 이음새를 다시 재는 간격(장). 사이 장은 앞의 것을 쓴다
SEAM_HALF = 12         # 띠 반폭(도). 겹침 띠(약 ±7°)를 덮는다
SEAM_MARGIN = 24       # 보이는 열 앞뒤 여유(px, 2°) — DIS 가장자리 오차가 쓰는 곳까지 오지 않게
CUT_MAX = float(os.environ.get("MULTICAM360_CUT_MAX", "5"))        # 두 렌즈를 가르는 자리를 고리에서 옮길 수 있는 폭(도). 0이면 늘 고리 위에서 가른다
CUT_STAY = float(os.environ.get("MULTICAM360_CUT_STAY", "1"))      # 지난번 자리에서 끝까지 옮길 때 드는 값. 클수록 자리를 덜 옮긴다(0.3이면 끊김은 더 줄지만 자리가 네 배 흔들린다)
CUT_EMA = float(os.environ.get("MULTICAM360_CUT_EMA", "0.8"))       # 가르는 자리가 새 길로 옮겨 가는 빠르기(한 장에 남는 옛 자리의 몫)
WIDE_REACH = float(os.environ.get("MULTICAM360_WIDE_REACH", "60"))  # 가까운 것 때문에 두 렌즈가 어긋난 양을 고리에서 이 각도(도)까지 나눠 편다. 섞이는 띠(±7도) 안에서만 메우면 20cm 앞의 얼굴은 그 안에서 폭이 4할 가까이 눌린다. 0이면 띠 안에서만
WIDE_HOLD = 8.0        # 고리에서 이 각도(도) 안은 통째로 옮기고 그 밖에서 푼다. 섞이는 띠(±7도)보다 조금 넓게
WIDE_SIGMA = float(os.environ.get("MULTICAM360_WIDE_SIGMA", "10"))  # 그 양을 고리를 따라 고르는 폭(도). 얼굴만 한 것만 넓게 펴고 잔 것은 띠 안에서 메운다
WIDE_EMA = float(os.environ.get("MULTICAM360_WIDE_EMA", "0.85"))    # 한 장에 남는 옛 값의 몫. 넓은 곳이 함께 움직이므로 잰 값이 바뀌어도 툭 옮겨 가지 않게
_STRIP_MAPS = {}
AHEAD = int(os.environ.get("MULTICAM360_AHEAD", "8"))      # 함께 그리는 장 수


def _strip_dirs(th_deg, ph_deg):
    """이음새 좌표(θ = 렌즈0 광축에 수직인 고리 둘레 각, φ = 고리에서 광축 쪽으로 벗어난 각) → 카메라 좌표 방향."""
    th, ph = np.radians(th_deg), np.radians(ph_deg)
    return np.stack([np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), np.sin(ph)], -1)


class SeamStrip:
    """카메라 좌표에 고정된 이음새 띠에서 두 렌즈 사이 플로우를 추정한다.

    띠는 카메라에 붙어 있어 뷰가 매 프레임 돌아도 같은 자리 — 정적 렌더처럼 시간축 EMA가 그대로 성립한다.
    열 = θ(이음새를 따라), 행 = φ(이음새를 가로질러 = 두 렌즈 시차 방향). 고리 전체 상태를 들고
    매 프레임 뷰에 보이는 열만 계산한다. 단위는 정적 렌더 플로우(출력 절반 해상도)와 같아 같은 상수를 쓴다.
    """

    def __init__(self, lenses, stream_w=3840):
        p = SEAM_PPD
        self.W, self.H = 360 * p, 2 * SEAM_HALF * p
        key = (stream_w, repr(lenses))
        if key not in _STRIP_MAPS:           # 렌즈 샘플링 맵(2배 해상도로 뽑아 절반으로 줄임)은 뷰끼리 공유
            th = (np.arange(2 * self.W) + 0.5) / (2 * p) - 180
            ph = (np.arange(2 * self.H) + 0.5) / (2 * p) - SEAM_HALF
            D = _strip_dirs(*np.meshgrid(th, ph)).reshape(-1, 3)
            scale = STREAM_SCALE * stream_w / 3840
            maps = []
            for k, (L, M) in enumerate(zip(lenses, lens_rotations(lenses))):
                px, _ = omni_project(D @ M.T, L)
                lx = np.clip((px[:, 0] - k * L["size"][1] - CROP) * scale, 0, stream_w - 1) + k * stream_w
                ly = np.clip((px[:, 1] - CROP) * scale, 0, stream_w - 1)
                sh = (2 * self.H, 2 * self.W)
                maps.append(cv2.convertMaps(np.nan_to_num(lx).reshape(sh).astype(np.float32),
                                            np.nan_to_num(ly).reshape(sh).astype(np.float32), cv2.CV_16SC2))
            th1 = (np.arange(self.W) + 0.5) / p - 180
            ph1 = (np.arange(self.H) + 0.5) / p - SEAM_HALF
            elev = np.degrees(np.arcsin(np.abs(_strip_dirs(*np.meshgrid(th1, ph1))[..., 1])))   # 카메라 세로축 기준 고도
            taper = np.clip((FLOW_MAX_ELEV + 5 - elev) / 10, 0, 1).astype(np.float32)          # 천장·바닥 극은 플로우 끔
            _STRIP_MAPS[key] = (maps, taper)
        self.maps, self.taper = _STRIP_MAPS[key]
        self.F = np.zeros((self.H, self.W, 2), np.float32)
        self.C = np.ones((self.H, self.W), np.float32)
        self.seen = np.zeros(self.W, bool)
        self.P = np.zeros(self.W, np.float32)          # 열마다 두 렌즈를 가르는 자리(고리에서 벗어난 도)
        self.G, self.known, self.begun = np.zeros(self.W, np.float32), np.zeros(self.W, bool), False          # 열마다 넓게 펴는 양(near). begun: 첫 장을 그린 뒤
        self.dis, self.back = (cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) for _ in range(2))
        self.pool = ThreadPoolExecutor(1)          # 역방향 플로우는 정방향과 함께 잰다

    def cols_for(self, th_deg):
        """보이는 이음새 점들의 θ → 덮는 열 번호(원형, 연속). 없으면 None."""
        occ = np.zeros(self.W, bool)
        occ[np.floor((th_deg + 180) * SEAM_PPD).astype(int) % self.W] = True
        idx = np.where(occ)[0]
        if not len(idx):
            return None
        gaps = np.diff(np.r_[idx, idx[0] + self.W])          # 원형으로 이어 가장 큰 빈칸 바깥이 덮는 구간
        g = int(np.argmax(gaps))
        start, n = idx[(g + 1) % len(idx)] - SEAM_MARGIN, self.W - int(gaps[g]) + 1 + 2 * SEAM_MARGIN
        return np.arange(start, start + min(n, self.W)) % self.W

    def update(self, pair, cols, trust=True, steps=1):
        """현재 프레임에서 cols 열의 플로우·신뢰도를 갱신하고 (F, C) 그 열만 돌려준다. 신뢰도를 안 쓰면 trust=False(역방향 플로우를 건너뛴다).
        steps: 지난번 잰 뒤로 지난 장 수. 띄엄띄엄 재도 이력이 같은 빠르기로 바뀌게 한다"""
        c0, n = 2 * int(cols[0]), 2 * len(cols)
        if n > 2 and not ((np.diff(cols) % self.W) == 1).all():          # 이어진 열이 아니면 하나씩 고른다(느리다)
            c2 = np.stack([2 * cols, 2 * cols + 1], 1).ravel(); take = lambda m: np.ascontiguousarray(m[:, c2])
        else:
            take = lambda m: np.ascontiguousarray(m[:, c0:c0 + n]) if c0 + n <= 2 * self.W else np.concatenate([m[:, c0:], m[:, :c0 + n - 2 * self.W]], 1)
        g = []
        for m1, m2 in self.maps:
            I = cv2.remap(pair, take(m1), take(m2), cv2.INTER_LINEAR)
            I = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY) if I.ndim == 3 else cv2.convertScaleAbs(cv2.subtract(I, 16), alpha=255 / 219)      # 밝기 줄기(16-235)는 0-255로 펴서 같은 문턱을 쓴다
            g.append(cv2.resize(I, (len(cols), self.H), interpolation=cv2.INTER_AREA))
        g0, g1 = g
        g1 = np.clip((g1.astype(np.float32) - g1.mean()) * (g0.std() / (g1.std() + 1e-6)) + g0.mean(), 0, 255).astype(np.uint8)
        Fb = self.pool.submit(self.back.calc, g1, g0, None) if trust else None
        Fs = self.dis.calc(g0, g1, None)
        if FLOW_SMOOTH > 0:          # 넓게 고르는 일이라 1/4로 줄여서 한다(같은 결과에 시간 1/8)
            h, w = Fs.shape[:2]
            Fs = cv2.resize(cv2.GaussianBlur(cv2.resize(Fs, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA), (0, 0), FLOW_SMOOTH * FLOW_SCALE / 4), (w, h), interpolation=cv2.INTER_LINEAR)
        if FLOW_VCLAMP > 0:            # 시차는 이음새를 가로지르는 방향(행) — 따라가는 성분(열)은 보정 잔차 수준만
            Fs[..., 0] = np.clip(Fs[..., 0], -FLOW_VCLAMP * FLOW_SCALE, FLOW_VCLAMP * FLOW_SCALE)
        if FLOW_MAX > 0:
            mag = np.hypot(Fs[..., 0], Fs[..., 1]); lim = FLOW_MAX * FLOW_SCALE
            Fs *= np.where(mag > lim, lim / (mag + 1e-6), 1.0)[..., None]
        C = flow_confidence(self.dis, g0, g1, Fs, Fb.result()) if trust else self.C[:, cols]
        tp = self.taper[:, cols]
        F = Fs * tp[..., None]
        seen = self.seen[cols][None, :]
        k, kc = FLOW_EMA ** steps, .5 ** steps
        F = np.where(seen[..., None], k * self.F[:, cols] + (1 - k) * F, F)
        C = np.where(seen, kc * self.C[:, cols] + (1 - kc) * C, C)
        if trust and CUT_MAX > 0: self.P[cols] = self._cut(C, self.P[cols], seen[0], steps) * tp[self.H // 2]
        self.F[:, cols], self.C[:, cols], self.seen[cols] = F, C, True
        self.last_cols = cols
        return F, C


    def near(self, F, cols):
        """열마다 넓게 펼 양(띠 px) = 가까운 것 때문에 두 렌즈가 어긋난 양의 큰 줄기. 잰 값 F는 렌즈0의 그림 자리에 적혀 있으므로,
        두 렌즈가 반씩 옮겨 만날 때 고리 위에 오는 자리의 값을 읽는다. 프레임마다 차례대로 부른다"""
        h, mid = F.shape[0], (F.shape[0] - 1) / 2
        f = cv2.blur(np.ascontiguousarray(F[..., 1]), (1, SEAM_PPD))
        x, g = np.arange(f.shape[1], dtype=np.float32)[None], f[h // 2][None]
        for _ in range(2): g = cv2.remap(f, x, np.clip(mid - g / 2, 0, h - 1), cv2.INTER_LINEAR)
        k = int(3 * WIDE_SIGMA * SEAM_PPD)
        g = cv2.GaussianBlur(np.pad(g[0], k, "wrap" if len(cols) == self.W else "edge")[None], (0, 0), WIDE_SIGMA * SEAM_PPD)[0, k:-k]
        if self.begun:          # 처음 재는 열도 지금 화면에 쓰이던 값에서 조금씩 옮겨 간다. 화면이 돌아 띠가 새로 들어와도 그림이 툭 옮겨 가지 않는다
            was = self.spread()
            g = WIDE_EMA * (0 if was is None else was[cols]) + (1 - WIDE_EMA) * g
        self.G[cols], self.known[cols] = g, True

    def spread(self):
        """고리 전체의 넓게 펼 양. 아직 재지 않은 열은 양옆의 잰 열에서 이어 받는다(띠가 화면 밖으로 나가도 마지막 값이 남아 화면이 툭 옮겨 가지 않는다). 잰 열이 없으면 None"""
        i = np.flatnonzero(self.known)
        return np.interp(np.arange(self.W), i, self.G[i], period=self.W).astype(np.float32) if len(i) else None

    def _cut(self, C, P, seen, steps):
        """열마다 두 렌즈를 가를 자리. 두 렌즈가 안 맞는 곳(가까운 사람의 옆선, 그 뒤 배경)을 지나지 않는 길을 고른다.
        늘 고리 위에서 가르면 그런 곳에 곧은 세로 금이 생긴다. 길은 천천히 꺾이고, 지난번 길과 고리 쪽을 조금 더 좋아한다"""
        r, n = int(CUT_MAX * SEAM_PPD) // 2, C.shape[1]          # 행은 둘씩, 열은 넷씩 묶어 본다
        m, mid, R = max(2, n // 4), self.H // 2, 2 * (int(CUT_MAX * SEAM_PPD) // 2) + 1
        cost = 1 - cv2.resize(np.ascontiguousarray(cv2.blur(C, (1, 2 * SEAM_PPD))[mid - 2 * r:mid + 2 * r + 1:2]), (m, R), interpolation=cv2.INTER_AREA)      # 섞이는 폭(2도)만큼 모아서
        ph = (np.arange(-r, r + 1) * 2 / SEAM_PPD).astype(np.float32)[:, None]
        old, was = cv2.resize(P[None], (m, 1), interpolation=cv2.INTER_AREA), cv2.resize(seen[None].astype(np.float32), (m, 1), interpolation=cv2.INTER_AREA) > .5
        cost += .05 * np.abs(ph) / CUT_MAX + np.where(was, CUT_STAY * np.abs(ph - old) / CUT_MAX, 0)
        acc, back, pad, rows = cost[:, 0].copy(), [], np.full(2, np.inf, np.float32), np.arange(R)
        for j in range(1, m):
            e = np.concatenate([pad, acc, pad])
            opts = np.stack([e[k:k + R] + .02 * abs(k - 2) for k in range(5)])          # 한 열에 두 칸까지 꺾인다
            k = opts.argmin(0); back.append(k - 2)
            acc = cost[:, j] + opts[k, rows]
        i = int(acc.argmin()); path = [i]
        for b in back[::-1]: i += int(b[i]); path.append(i)
        new = cv2.GaussianBlur(cv2.resize(np.ascontiguousarray(ph[path[::-1], 0][None]), (n, 1), interpolation=cv2.INTER_LINEAR), (0, 0), 8)[0]
        k = CUT_EMA ** steps
        return np.where(seen, k * P + (1 - k) * new, new)


class DynamicProjector:
    """프레임마다 바뀌는 회전 Q(뷰 좌표 → 카메라 좌표)로 렌더 (안정화·추적용).

    투영 맵은 부드럽게 변하므로 1/down 간격의 격자에서만 계산하고 키운다. 격자는 화면 밖으로 한 줄 더 둔다 — 안 그러면 가장자리 반 칸이
    끝값으로 채워져 1px쯤 어긋난다(4K 평면 실측 2026-12-25: 그 전 1/4에서 최대 1.3px → 한 줄 더 두면 1/16에서도 0.07px).
    seam="band2": 이음새 플로우는 카메라에 붙은 띠(SeamStrip)에서 추정·평활하고(뷰가 돌아도 이력 유효),
    그 변위를 샘플링 방향에 합성해 원본에서 한 번만 샘플링한 뒤 2밴드로 합성한다(정적 Projector와 같은 방식).
    seam="flow": 같은 플로우로 두 렌즈를 맞춘 뒤 2밴드 없이 페더로 합친다. 플로우만 차례로 재고 그리기는 여러 장을 함께 하므로 빠르다(파노라마 미리보기).
    seam="feather": 가중치 페더만(이력 없는 띄엄띄엄 샘플 — 안정화 앵커 추정 등).
    """
    def __init__(self, lenses, view_dirs, stream_w=3840, seam=None, down=4):
        self.lenses, self.S = lenses, stream_w
        self.h, self.w = view_dirs.shape[:2]
        sw, sh = max(2, round(self.w / down)), max(2, round(self.h / down))
        self.step = self.w / sw, self.h / sh          # 격자 한 칸(px)
        self.small = self._pad(cv2.resize(view_dirs.astype(np.float32), (sw, sh), interpolation=cv2.INTER_LINEAR))
        self.rots = lens_rotations(lenses)
        self.scale = STREAM_SCALE * stream_w / 3840
        self.early = seam == "flow"
        self.strip = SeamStrip(lenses, stream_w) if self.early or (seam or DYN_SEAM) == "band2" else None

    def _spread(self, th, ph, g):
        """넓게 펴기: 화면의 자리(고리 좌표 th, ph)를 옮겨 놓을 자리와 거기서 두 렌즈를 섞는 비율. g = 그 열에서 넓게 펼 양(도).
        두 렌즈를 띠 안에서 맞추면 그림이 섞는 비율의 기울기만큼 눌린다(가까운 얼굴은 띠 끝에서 두 배 넘게). 화면의 자리를 미리 그 반대로 옮겨 두면
        띠 안의 그림은 제 크기로 나오고 띠가 화면에서 그만큼 넓어진다. 밀려난 만큼(g의 절반)은 띠 밖에서 WIDE_REACH까지 천천히 푼다.
        옮겨 놓을 자리 p는 p + (½ − 섞는 비율(p))·g·ease(p) = ph 를 푼 것. 왼쪽이 p를 따라 늘 커지므로 반씩 좁혀 찾는다"""
        cs, sn = np.cos(np.radians(th)), np.sin(np.radians(th))
        edges = [(M[2], np.cos(L["max_fov"])) for L, M in zip(self.lenses, self.rots)]
        def mix(p):
            r = np.radians(p); c = np.cos(r)
            D = np.stack([c * cs, c * sn, np.sin(r)], -1)
            w0, w1 = (np.clip((D @ z - e) / FEATHER, 0, 1) for z, e in edges)
            return w1 / (w0 + w1 + 1e-6)
        ease = lambda p: np.cos(np.radians(np.clip((np.abs(p) - WIDE_HOLD) / (WIDE_REACH - WIDE_HOLD), 0, 1) * 90))
        lo, hi = ph - np.abs(g) / 2 - .01, ph + np.abs(g) / 2 + .01
        for _ in range(12):
            p = (lo + hi) / 2
            low = p + (.5 - mix(p)) * g * ease(p) < ph
            lo, hi = np.where(low, p, lo), np.where(low, hi, p)
        p = (lo + hi) / 2
        return p, mix(p).astype(np.float32)

    @staticmethod
    def _pad(small):
        small = np.pad(small, ((1, 1), (1, 1), (0, 0)), "reflect", reflect_type="odd")          # 바깥 한 줄은 안쪽 두 줄을 곧게 이어서
        return small / np.linalg.norm(small, axis=-1, keepdims=True)

    def zoom(self, hfov):
        """평면 화면의 화각을 바꾼다(프레임마다 화각이 달라지는 컷). 격자만 다시 만든다. grid를 부르기 전에 차례대로"""
        sh, sw = self.small.shape[0] - 2, self.small.shape[1] - 2
        self.small = self._pad(flat_dirs(0, 0, hfov, sw, sh).astype(np.float32))

    def _project(self, D, k):
        L, M = self.lenses[k], self.rots[k]
        rays = D @ M.T
        px, valid = omni_project(rays, L)
        lx = (px[:, 0] - k * L["size"][1] - CROP) * self.scale + k * self.S
        ly = (px[:, 1] - CROP) * self.scale
        z = rays[:, 2] / np.linalg.norm(rays, axis=1)
        return np.nan_to_num(lx), np.nan_to_num(ly), np.clip((z - np.cos(L["max_fov"])) / FEATHER, 0, 1) * valid

    def flow(self, pair):
        """seam="flow"의 앞 단계. 고리 전체의 (플로우, 넓게 펼 양). 끝 열을 한 번 더 붙여 ±180도에서 끊기지 않게 한다"""
        self.turn = getattr(self, "turn", -1) + 1
        if self.turn % FLOW_EVERY == 0:
            self.ring, _ = self.strip.update(pair, np.arange(self.strip.W), trust=False, steps=FLOW_EVERY / 3)      # 세 장에 한 번 재던 때와 같은 빠르기로 바뀌게
            self.seam = np.concatenate([self.ring, self.ring[:, :1]], 1)
        if WIDE_REACH <= 0: return self.seam, None
        self.strip.near(self.ring, np.arange(self.strip.W))          # 잰 값은 다섯 장에 한 번 바뀌어도 이것은 장마다 조금씩 따라간다
        self.strip.begun = True
        return self.seam, self.strip.spread()

    def grid(self, Q, pair=None, flow=None):
        """격자 위의 두 렌즈 좌표와 섞는 비율, 신뢰도. 이음새 이력(strip)을 고치므로 프레임 순서대로 불러야 한다"""
        sh, sw = self.small.shape[:2]
        D = self.small.reshape(-1, 3) @ Q.T                  # 뷰 → 카메라(렌즈0) 좌표
        (x0, y0, w0), (x1, y1, w1) = self._project(D, 0), self._project(D, 1)
        a = (w1 / (w0 + w1 + 1e-6)).astype(np.float32)
        conf = cut = None
        if self.strip is not None and pair is not None:
            band = (a > 0.001) & (a < 0.999)
            th = np.degrees(np.arctan2(D[:, 1], D[:, 0]))
            ph = np.degrees(np.arcsin(np.clip(D[:, 2], -1, 1)))
            cols = np.arange(self.strip.W) if self.early else self.strip.cols_for(th[(np.abs(ph) < SEAM_HALF) & (band | (WIDE_REACH > 0))])      # 넓게 펴면 띠가 화면에서 넓어진다
            F = G = None
            if cols is not None and len(cols) >= 16:
                if self.early: (F, G), C = flow, None
                else:
                    self.turn = getattr(self, "turn", -1) + 1
                    if self.turn % SEAM_EVERY == 0 or not self.strip.seen[cols].all(): F, C = self.strip.update(pair, cols, steps=SEAM_EVERY)      # 새로 보이는 열이 있으면 기다리지 않고 잰다
                    else: F, C = self.strip.F[:, cols], self.strip.C[:, cols]
                    if WIDE_REACH > 0: self.strip.near(F, cols)
            if WIDE_REACH > 0 and not self.early: G, self.strip.begun = self.strip.spread(), True
            if G is not None:          # 넓게 펴기: 화면의 자리를 먼저 옮겨 놓고 아래는 그 자리에서 그대로 한다. 두 렌즈를 맞추는 일은 달라지지 않는다
                ph, a = self._spread(th, ph, np.clip(np.interp((th + 180) * SEAM_PPD - .5, np.arange(len(G)), G, period=len(G)) / SEAM_PPD, -2, 16))
                if F is None: (x0, y0, _), (x1, y1, _) = (self._project(_strip_dirs(th, ph), k) for k in (0, 1))
            if F is not None:
                # θ → 이번에 계산한 열 안의 위치(원형), φ → 행. 띠 밖·계산 안 한 열은 플로우 0·신뢰도 1
                cx = ((th + 180) * SEAM_PPD - 0.5 - cols[0]) % self.strip.W
                cy = (ph + SEAM_HALF) * SEAM_PPD - 0.5
                mx, my = cx.reshape(sh, sw).astype(np.float32), cy.reshape(sh, sw).astype(np.float32)
                Fv = cv2.remap(F, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1, 2)
                if C is not None: conf = cv2.remap(C, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1)
                if C is not None and CUT_MAX > 0:          # 가르는 자리를 섞는 비율의 값으로 바꿔 둔다. 고리 위면 0.5
                    Dc = _strip_dirs((cols + .5) / SEAM_PPD - 180, self.strip.P[cols])
                    c0, c1 = self._project(Dc, 0)[2], self._project(Dc, 1)[2]
                    cut = np.interp(cx, np.arange(len(cols)), c1 / (c0 + c1 + 1e-6), left=.5, right=.5).astype(np.float32)
                dth, dph = Fv[:, 0] / SEAM_PPD, Fv[:, 1] / SEAM_PPD     # 띠 px → 도
                # 정적 렌더와 같은 규약: 렌즈0은 −a·F, 렌즈1은 +(1−a)·F 만큼 옮겨 같은 장면 점을 본다
                x0, y0, w0 = self._project(_strip_dirs(th - a * dth, ph - a * dph), 0)
                x1, y1, w1 = self._project(_strip_dirs(th + (1 - a) * dth, ph + (1 - a) * dph), 1)
                if self.early: a = np.where(w0 + w1 > 1e-3, w1 / (w0 + w1 + 1e-6), a).astype(np.float32)      # 아주 가까운 것은 옮겨 간 자리가 렌즈 그림 밖으로 나간다. 그 렌즈는 섞지 않는다(섞으면 빈 값이 초록 줄로 보인다)
        return x0, y0, x1, y1, a, conf, cut

    def grow(self, g, half=False, lazy=False):
        """격자 → 화소마다 (렌즈별 x, 렌즈별 y, 섞는 비율, 신뢰도). 순서와 상관없어 여러 장을 함께 해도 된다.
        half: 색 줄기(가로세로 절반)의 좌표로. lazy: 한 렌즈만 보이면 그 렌즈 것만 만들고 나머지는 None"""
        (sh, sw), (dx, dy), k = self.small.shape[:2], self.step, 2 if half else 1
        px, py = round(dx / k), round(dy / k)
        up = lambda v: np.ascontiguousarray(cv2.resize(v.reshape(sh, sw).astype(np.float32), (round(sw * dx / k), round(sh * dy / k)), interpolation=cv2.INTER_LINEAR)[py:py + self.h // k, px:px + self.w // k])
        to = (lambda v: up(v / 2 - .25)) if half else up          # 색 화소의 가운데는 밝기 화소 둘의 가운데
        x0, y0, x1, y1, a, conf, cut = g
        if lazy and a.max() <= .001: return [to(x0), None], [to(y0), None], None, None, None
        if lazy and a.min() >= .999: return [None, to(x1)], [None, to(y1)], None, None, None
        return [to(x0), to(x1)], [to(y0), to(y1)], up(a), (None if conf is None else up(conf)), (None if cut is None else up(cut))

    def maps(self, Q, pair=None, flow=None):
        return self.grow(self.grid(Q, pair, flow))[:4]

    def paint(self, img, xs, ys, alpha, conf, cut=None, sigma=BAND2_SIGMA):
        """좌표대로 옮겨 두 렌즈를 합친다. img는 두 렌즈를 나란히 놓은 그림(색 3줄기 또는 한 줄기)"""
        if alpha is None:
            k = 0 if xs[1] is None else 1
            return cv2.remap(img, xs[k], ys[k], INTERP)
        I0 = cv2.remap(img, xs[0], ys[0], INTERP)
        I1 = cv2.remap(img, xs[1], ys[1], INTERP)
        out = cv2.blendLinear(I0, I1, 1 - alpha, alpha)
        if conf is None:
            return out
        m = (alpha > 0.001) & (alpha < 0.999)
        rows, cols = np.where(m.any(1))[0], np.where(m.any(0))[0]
        if not len(rows):
            return out
        y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        b = band2_blend(I0[y0:y1, x0:x1], I1[y0:y1, x0:x1], alpha[y0:y1, x0:x1], conf[y0:y1, x0:x1], sigma, None if cut is None else cut[y0:y1, x0:x1])
        m = m[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = np.where(m[..., None] if out.ndim == 3 else m, b, out[y0:y1, x0:x1])
        return out

    def __call__(self, pair, Q, flow=None, grid=None):
        """pair: 두 렌즈를 나란히 놓은 BGR 한 장, 또는 (밝기, 색, 색) 세 줄기(yuv420p). 받은 꼴대로 돌려준다"""
        yuv = isinstance(pair, (tuple, list))
        if self.early and flow is None and grid is None: flow = self.flow(pair[0] if yuv else pair)
        g = grid or self.grid(Q, pair[0] if yuv else pair, flow)
        self.last = full = self.grow(g, lazy=True)          # 측정용(re/dyn_seam_ab.py)
        if not yuv: return self.paint(pair, *full)
        half = self.grow(g, half=True, lazy=True)
        return [self.paint(pair[0], *full)] + [self.paint(c, *half, sigma=BAND2_SIGMA / 2) for c in pair[1:]]


def render_dynamic(src, outputs, rot_fn, start=None, dur=None, fps="30000/1001", fps_f=30000 / 1001, every=1, draft=False, yuv=False):
    """outputs: [(DynamicProjector, path, bitrate, view_fn)]. rot_fn(t) → 카메라→세계 R,
    view_fn(t) → 뷰→세계 V, 또는 (V, 그 프레임의 화각). 프레임 회전 Q = Rᵀ·V (뷰 → 카메라). every=6이면 여섯 장에 한 장만(훑어보기용).
    draft: 각도를 고르는 데만 쓸 영상. 잡음 제거와 10비트를 건너뛴다.
    yuv: 색을 풀지 않고 원본의 형식(yuv420p) 그대로 옮긴다. 받아 올 양이 절반이라 빠르고 색 변환을 두 번 거치지 않는다"""
    pair_vf, S = src_layout(src)
    thin = f",framestep={every}" if every > 1 else ""
    if every > 1:
        fps, fps_f = f"30000/{1001 * every}", fps_f / every
    dec = ["ffmpeg", "-v", "error", "-hwaccel", "videotoolbox"] + (["-ss", str(start)] if start is not None else []) + \
          (["-t", str(dur)] if dur is not None else []) + \
          ["-i", src, "-filter_complex", f"{pair_vf}{thin}," + ("format=yuv420p[v]" if yuv else f"{DEC_COLOR},format=bgr24[v]"), "-map", "[v]", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    ten = TEN_BIT and not draft
    vf = ["-vf", ",".join(x for x in ("" if draft else "format=yuv420p10le," + FINISH_VF, f"format={'p010le' if ten else 'yuv420p'}") if x)] + ENC_TAGS + (["-profile:v", "main10"] if ten else []) if yuv else _enc_vf(draft)      # 잡음을 지우기 전에 10비트로 올려야 안개나 어두운 벽이 계단지지 않는다
    encs = []
    for pj, path, br, _ in outputs:
        encs.append(subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p" if yuv else "bgr24", *(ENC_TAGS if yuv else []), "-s", f"{pj.w}x{pj.h}", "-r", fps,
             "-i", "-"] + (["-ss", str(start)] if start is not None else []) + (["-t", str(dur)] if dur is not None else []) +
            ["-i", src, "-map", "0:v", "-map", "1:a:0"] + vf + ["-c:v", "hevc_videotoolbox"] + _enc_rate(br, draft) + ["-tag:v", "hvc1",
             "-c:a", "aac", "-b:a", "192k", "-shortest", path], stdin=subprocess.PIPE, bufsize=10 ** 8))
    pd = subprocess.Popen(dec, stdout=subprocess.PIPE, bufsize=0)
    fsz, n, ahead, free = S * 2 * S * 3 // (2 if yuv else 1), 0, AHEAD, []

    def read():      # 한 장을 다 쓴 버퍼에 받는다. 매번 새로 잡으면 그것만으로 한 장에 수 ms가 든다
        buf = free.pop() if free else np.empty(fsz, np.uint8)
        mv, k = memoryview(buf), 0
        while k < fsz and (r := pd.stdout.readinto(mv[k:])): k += r
        if k < fsz: return None, None
        if not yuv: return buf, buf.reshape(S, 2 * S, 3)
        return buf, (buf[:S * 2 * S].reshape(S, 2 * S), buf[S * 2 * S:S * 2 * S * 5 // 4].reshape(S // 2, S), buf[S * 2 * S * 5 // 4:].reshape(S // 2, S))

    def aimed(pj, view_fn, t):      # 화각이 함께 오면 격자를 그 화각으로 바꾼다. 차례대로 도는 before에서만 부른다
        v = view_fn(t)
        if isinstance(v, tuple): pj.zoom(v[1]); v = v[0]
        return v

    def before(pair, t):      # 이음새 이력을 고치는 일은 차례대로 여기서, 그리기는 여러 장을 함께
        R, one = rot_fn(t), pair[0] if yuv else pair
        return [{"flow": pj.flow(one)} if pj.early else {"grid": pj.grid(R.T @ aimed(pj, view_fn, t), one)} if pj.strip else {} for pj, _, _, view_fn in outputs]

    def draw(pair, t, pre):
        R = rot_fn(t)
        return [pj(pair, None if "grid" in k else R.T @ view_fn(t), **k) for (pj, _, _, view_fn), k in zip(outputs, pre.result())]

    def put():
        buf, job = queue.popleft()
        for e, x in zip(encs, job.result()):
            for plane in (x if yuv else [x]): e.stdin.write(plane)
        free.append(buf)

    queue = deque()
    try:
        with ThreadPoolExecutor(ahead) as ex, ThreadPoolExecutor(1) as line:      # line은 한 줄이라 before가 프레임 순서대로 돈다. 받기와 쓰기는 그동안 따로 간다
            while (got := read())[0] is not None:
                buf, pair = got
                queue.append((buf, ex.submit(draw, pair, n / fps_f, line.submit(before, pair, n / fps_f))))
                n += 1
                if len(queue) >= ahead:
                    put()
            while queue:
                put()
    finally:
        for e in encs:
            e.stdin.close()
        rcs = [e.wait() for e in encs]
        pd.wait()
    if any(rcs) or pd.returncode:
        raise RuntimeError(f"인코딩/디코딩 실패 dec={pd.returncode} enc={rcs}")
    return n
