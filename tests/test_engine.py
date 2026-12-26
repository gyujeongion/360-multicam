import math, os, subprocess, sys, tempfile

import cv2
import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from multicam360.engine import Projector, dir_to_yaw_pitch, equirect_dirs, flat_dirs, load_lenses
from multicam360.reframe import rect_vfov

L0, L1, META = (os.path.join(REPO, "re", f) for f in ("l0.png", "l1.png", "tail8m.bin"))
need_fixture = pytest.mark.skipif(not all(map(os.path.exists, (L0, L1, META))), reason="렌즈 스틸 픽스처 없음")


def test_flat_center_direction():
    d = flat_dirs(30, 10, 70, 64, 36)
    c = (d[17, 31] + d[18, 32]) / 2
    yaw, pitch = dir_to_yaw_pitch(c)
    assert abs(yaw - 30) < 0.5 and abs(pitch - 10) < 0.5


def test_flat_vertical_fov_exact():
    w, h, hfov = 1600, 900, 70
    d = flat_dirs(0, 0, hfov, w, h)
    top = math.degrees(-math.asin(d[0, w // 2, 1]))
    assert abs(2 * top - rect_vfov(hfov, w, h)) < 0.2   # hfov*9/16(=39.4)이 아니라 43.0


def test_equirect_yaw_column():
    W = 360
    d = equirect_dirs(W)
    yaw, pitch = dir_to_yaw_pitch(d[90, 270])            # 270열 = +90도
    assert abs(yaw - 90.5) < 1.1 and abs(pitch) < 1.1


@need_fixture
def test_matches_v360_convention():
    """엔진 flat 화면 == 엔진 equirect을 ffmpeg v360(yaw/pitch)으로 편 화면 → 각도 규약 일치 (people.json 호환)."""
    lenses = load_lenses(META)
    pair = np.hstack([cv2.imread(L0), cv2.imread(L1)])
    eq = Projector(lenses, equirect_dirs(3840), flow=False)(pair)
    yaw, pitch, hfov, w, h = -53.4, 8, 70, 640, 360
    mine = Projector(lenses, flat_dirs(yaw, pitch, hfov, w, h), flow=False)(pair)
    with tempfile.TemporaryDirectory() as t:
        cv2.imwrite(f"{t}/eq.png", eq)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{t}/eq.png", "-vf",
                        f"v360=input=e:output=flat:yaw={yaw}:pitch={pitch}:h_fov={hfov}:v_fov={rect_vfov(hfov, w, h)}"
                        f":w={w}:h={h}:interp=lanczos", f"{t}/ref.png"], check=True)
        ref = cv2.imread(f"{t}/ref.png")
    g = lambda x: cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0)
    mae = float(np.abs(g(mine) - g(ref)).mean())
    shifted = float(np.abs(g(mine)[:, 20:] - g(ref)[:, :-20]).mean())   # 대조군: 20px 어긋나면 커져야 함
    assert mae < 8, mae
    assert mae < shifted * 0.6, (mae, shifted)


@need_fixture
def test_seam_flow_reduces_ghost():
    """겹침띠에서 플로우 적용 시 두 렌즈 정렬 오차가 줄어든다 (근거리 이음새)."""
    lenses = load_lenses(META)
    pair = np.hstack([cv2.imread(L0), cv2.imread(L1)])
    pj = Projector(lenses, equirect_dirs(3840), flow=True)
    flows = [r for r in pj.regions if r[4]]
    assert flows, "플로우 영역 없음"
    out_flow = pj(pair)
    pj.flow_on = False
    out_plain = pj(pair)
    # 플로우가 실제로 화면을 바꾸는지: 플로우 영역 안은 바뀌고, 영역 밖은 그대로
    d = np.abs(out_flow.astype(int) - out_plain.astype(int)).sum(-1)
    inside = np.zeros(d.shape, bool)
    for y0, y1, x0, x1, _ in flows:
        inside[y0:y1, x0:x1] = True
    assert d[inside].mean() > 2.0, d[inside].mean()
    assert d[~inside].max() == 0


def test_seam_strip_cols_wrap():
    """보이는 θ가 ±180°를 걸쳐도 덮는 열이 연속(원형) 한 덩어리로 나온다."""
    from multicam360.engine import SEAM_MARGIN, SEAM_PPD, SeamStrip
    st = SeamStrip.__new__(SeamStrip)
    st.W = 360 * SEAM_PPD
    cols = st.cols_for(np.array([178.0, 179.5, -179.5, -178.0]))
    assert len(cols) == 4 * SEAM_PPD + 1 + 2 * SEAM_MARGIN, len(cols)
    assert (np.diff(cols) % st.W == 1).all()


@need_fixture
def test_dynamic_seam_flow_aligns(monkeypatch):
    """동적 렌더(band2): 이음새 띠 플로우로 두 렌즈 정렬 오차가 줄고, 넓게 펴지 않으면 같은 뷰의 정적 렌더(band2)와 화면이 맞는다."""
    from multicam360 import engine
    from multicam360.engine import DynamicProjector
    lenses = load_lenses(META)
    pair = np.hstack([cv2.imread(L0), cv2.imread(L1)])
    view = flat_dirs(90, 0, 70, 640, 360)                 # 이음새(yaw ±90°)를 가운데에
    monkeypatch.setattr(engine, "WIDE_REACH", 0)          # 정적 렌더는 띠 안에서만 메운다
    pj = DynamicProjector(lenses, view)
    xs, ys, a0, _ = pj.maps(np.eye(3))                     # 변위 없음
    xf, yf, a1, conf = pj.maps(np.eye(3), pair)            # 띠 플로우 변위
    assert conf is not None and np.allclose(a0, a1)
    g = lambda x, y: cv2.cvtColor(cv2.remap(pair, x, y, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mid = (a0 > 0.3) & (a0 < 0.7)
    assert mid.sum() > 1000
    r_plain = float(np.abs(g(xs[0], ys[0]) - g(xs[1], ys[1]))[mid].mean())
    r_flow = float(np.abs(g(xf[0], yf[0]) - g(xf[1], yf[1]))[mid].mean())
    assert r_flow < r_plain * 0.85, (r_flow, r_plain)
    dyn = DynamicProjector(lenses, view)(pair, np.eye(3))
    st = Projector(lenses, view, flow=True)(pair)
    mae = float(np.abs(cv2.GaussianBlur(dyn, (5, 5), 0).astype(int) - cv2.GaussianBlur(st, (5, 5), 0).astype(int)).mean())
    assert mae < 4, mae


@need_fixture
def test_zoom_matches_a_projector_built_at_that_angle():
    """프레임마다 화각을 바꿔 그린 그림이 처음부터 그 화각으로 만든 것과 같다."""
    from multicam360.engine import DynamicProjector
    lenses = load_lenses(META)
    pair = np.hstack([cv2.imread(L0), cv2.imread(L1)])
    pj = DynamicProjector(lenses, flat_dirs(0, 0, 100, 640, 360), seam="feather")
    wide = pj(pair, np.eye(3))
    pj.zoom(60)
    got, want = pj(pair, np.eye(3)), DynamicProjector(lenses, flat_dirs(0, 0, 60, 640, 360), seam="feather")(pair, np.eye(3))
    assert np.abs(got.astype(int) - want.astype(int)).mean() < .5
    assert np.abs(got.astype(int) - wide.astype(int)).mean() > 5


@need_fixture
def test_bake_does_not_read_outside_a_lens():
    """굽기(seam="flow"): 가까운 것 때문에 크게 어긋나도, 섞이는 렌즈가 읽는 자리는 그 렌즈의 그림 안이다."""
    from multicam360.engine import DynamicProjector, SEAM_PPD
    lenses = load_lenses(META)
    pair = np.hstack([cv2.imread(L0), cv2.imread(L1)])
    pj = DynamicProjector(lenses, flat_dirs(90, 0, 70, 640, 360), seam="flow")
    F, G = (x * 3 for x in pj.flow(pair))          # 얼굴이 20cm쯤에 있을 때만큼 키운다
    assert np.abs(F[..., 1]).max() / SEAM_PPD > 9
    xs, ys, a, _ = pj.grow(pj.grid(np.eye(3), pair, (F, G)))[:4]
    S = pair.shape[0]
    for k in (0, 1):
        used = (a < .98) if k == 0 else (a > .02)
        assert used.any() and xs[k][used].min() >= k * S and xs[k][used].max() <= (k + 1) * S - 1 and ys[k][used].min() >= 0 and ys[k][used].max() <= S - 1


def test_cut_goes_around_where_lenses_disagree():
    """두 렌즈가 안 맞는 곳이 고리 위에 있으면 가르는 자리가 그곳을 돌아가고, 다 맞는 곳에서는 고리 위에 머문다."""
    from multicam360.engine import SEAM_HALF, SEAM_PPD, SeamStrip
    st = SeamStrip.__new__(SeamStrip)
    st.H = 2 * SEAM_HALF * SEAM_PPD
    C = np.ones((st.H, 400), np.float32)
    C[st.H // 2 - 24:st.H // 2 + 24, 150:250] = 0          # 고리 위 ±2도가 안 맞는다
    P = st._cut(C, np.zeros(400, np.float32), np.zeros(400, bool), 1)
    assert np.abs(P[180:220]).min() > 2.5, P[180:220]
    assert np.abs(P[:40]).max() < .5 and np.abs(P[-40:]).max() < .5
    assert np.abs(np.diff(P)).max() < .2          # 길이 갑자기 꺾이지 않는다


def test_band2_switches_lenses_at_the_cut():
    from multicam360.engine import band2_blend
    I0, I1 = np.zeros((8, 200, 3), np.uint8), np.full((8, 200, 3), 200, np.uint8)
    a = np.tile(np.linspace(0, 1, 200, dtype=np.float32), (8, 1))
    conf = np.zeros_like(a)                               # 안 맞는 곳: 섞지 않고 갈아탄다
    mid = band2_blend(I0, I1, a, conf)
    moved = band2_blend(I0, I1, a, conf, cut=np.full_like(a, .3))
    assert mid[0, 95, 0] == 0 and mid[0, 105, 0] == 200
    assert moved[0, 55, 0] == 0 and moved[0, 65, 0] == 200
    # 극단 cut(0 또는 1)에서도 밴드 끝(a=0, a=1)이 깨지지 않고 순수 I0/I1로 이어진다
    edge_lo = band2_blend(I0, I1, a, np.ones_like(a), cut=np.zeros_like(a))
    edge_hi = band2_blend(I0, I1, a, np.ones_like(a), cut=np.ones_like(a))
    assert edge_lo[0, 0, 0] == 0 and edge_hi[0, -1, 0] == 200
    # 반올림 확인: 두 렌즈가 100·101로 같을 때 a=0.5에서 버림(100) 편향 없이 반올림된다
    same0 = np.full((8, 200), 100, np.uint8)
    same1 = np.full((8, 200), 102, np.uint8)
    blended = band2_blend(same0, same1, np.full((8, 200), .5, np.float32), np.ones((8, 200), np.float32))
    assert int(blended[0, 100]) == 101


def test_equirect_grow_has_no_edge_clamp():
    """성긴 격자(down=16)를 키울 때 파노라마 좌우 끝(x=0, W-1)이 끝값으로 눌리지 않고 360/W도 간격으로 이어진다."""
    from multicam360.engine import DynamicProjector
    W = 3840
    dirs = equirect_dirs(W)
    pj = DynamicProjector.__new__(DynamicProjector)
    pj.h, pj.w = dirs.shape[:2]
    sw, sh = round(pj.w / 16), round(pj.h / 16)
    pj.step = pj.w / sw, pj.h / sh
    small = np.pad(cv2.resize(dirs.astype(np.float32), (sw, sh), interpolation=cv2.INTER_LINEAR),
                   ((1, 1), (1, 1), (0, 0)), "reflect", reflect_type="odd")
    pj.small = small / np.linalg.norm(small, axis=-1, keepdims=True)
    # 경도 0..W-1 선형 좌표를 grow로 복원했을 때 양끝(0, W-1)에 클램핑(0 간격)이나 단차가 없어야 한다
    xs = np.broadcast_to(np.arange(-1, sw + 1, dtype=np.float32)[None, :], pj.small.shape[:2]) * pj.step[0] + pj.step[0] / 2
    g = (xs.ravel(), np.zeros(xs.size, np.float32), xs.ravel(), np.zeros(xs.size, np.float32), np.zeros(xs.size, np.float32), None, None)
    u = pj.grow(g)[0][0][pj.h // 2]
    assert np.allclose(np.diff(u[:16]), 1.0, atol=1e-3)
    assert np.allclose(np.diff(u[-16:]), 1.0, atol=1e-3)
    assert abs((u[0] - u[-1]) % W - 1.0) < 1e-2


@need_fixture
def test_equirect_bake_wrap_seam_continuous():
    """파노라마 미리보기(seam=flow, down=16, yuv)의 좌우 끝(±180°)에 단차가 생기지 않는다."""
    from multicam360.engine import DynamicProjector
    lenses = load_lenses(META)
    pair = np.hstack([cv2.imread(L0), cv2.imread(L1)])
    S = pair.shape[0]
    yuv = cv2.cvtColor(pair, cv2.COLOR_BGR2YUV_I420)
    planes = (yuv[:S], yuv[S:S + S // 4].reshape(S // 2, S), yuv[S + S // 4:].reshape(S // 2, S))
    pj = DynamicProjector(lenses, equirect_dirs(3840), stream_w=S, seam="flow", down=16)
    for deg in (0, 90):                                   # 0도=단일 렌즈, 90도=두 렌즈 이음새가 ±180° 경계에 겹칠 때
        rad = math.radians(deg)
        Q = np.array([[math.cos(rad), 0, math.sin(rad)], [0, 1, 0], [-math.sin(rad), 0, math.cos(rad)]])
        Yo, Uo, Vo = pj(planes, Q)
        for ch, band in ((Yo, slice(400, 1500)), (Uo, slice(200, 750)), (Vo, slice(200, 750))):
            edge = float(np.abs(ch[band, 0].astype(float) - ch[band, -1].astype(float)).mean())
            near = float(np.abs(ch[band, 1].astype(float) - ch[band, 2].astype(float)).mean())
            assert edge < max(near * 1.5, near + 1.5), (deg, edge, near)


@need_fixture
def test_near_object_is_spread_wide_not_squeezed_in_the_band():
    """가까운 것 때문에 크게 어긋난 양(8도)을 띠 안에서만 메우면 그 안의 그림이 절반 가까이 눌린다. 넓게 펴면 띠 안은 거의 그대로이고 밖도 조금만 눌린다."""
    from multicam360.engine import DynamicProjector, SEAM_PPD
    lenses = load_lenses(META)
    pair = np.hstack([cv2.imread(L0), cv2.imread(L1)])
    pj = DynamicProjector(lenses, flat_dirs(90, 0, 70, 640, 360), seam="flow")          # 이음새가 화면 가운데를 세로로 지난다
    F, G = pj.flow(pair)
    F = np.zeros_like(F); F[..., 1] = 8 * SEAM_PPD
    px, _, a, _ = pj.grow(pj.grid(np.eye(3)))[:4]
    step = lambda xs: np.diff(xs[0], axis=1) / np.diff(px[0], axis=1)          # 렌즈0의 그림에서 옆 화소까지의 거리(맞추지 않았을 때를 1로)
    band, out = ((a > .05) & (a < .45))[:, 1:], (a < .001)[:, 1:]
    narrow, wide = (step(pj.grow(pj.grid(np.eye(3), pair, (F, g)))[0]) for g in (np.zeros_like(G), np.full_like(G, 8 * SEAM_PPD)))
    assert np.abs(narrow[band] - 1).mean() > .4 and np.abs(wide[out] - 1).max() < .15
    # 띠 안에서 렌즈0이 읽는 자리는 화면의 자리에서 한쪽으로 4도(어긋남의 절반) 옮긴 곳 그대로다
    from multicam360.engine import _strip_dirs
    D = pj.small.reshape(-1, 3)
    x, y, _ = pj._project(_strip_dirs(np.degrees(np.arctan2(D[:, 1], D[:, 0])), np.degrees(np.arcsin(D[:, 2])) - 4), 0)
    want = pj.grow((x, y, x, y, np.full(len(x), .5, np.float32), None, None))[0][0]
    got = [pj.grow(pj.grid(np.eye(3), pair, (F, g)))[0][0] for g in (np.zeros_like(G), np.full_like(G, 8 * SEAM_PPD))]
    inside = (a > .05) & (a < .45)
    assert np.abs(got[0] - want)[inside].mean() > 20 and np.abs(got[1] - want)[inside].mean() < 1
    # 넓게 펴도 두 렌즈는 띠 안에서 맞는다
    pj = DynamicProjector(lenses, flat_dirs(90, 0, 70, 640, 360))
    xs, ys, a = pj.maps(np.eye(3))[:3]
    xf, yf, af = pj.maps(np.eye(3), pair)[:3]
    g = lambda x, y: cv2.cvtColor(cv2.remap(pair, x, y, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY).astype(np.float32)
    off = lambda x, y, a: float(np.abs(g(x[0], y[0]) - g(x[1], y[1]))[(a > .3) & (a < .7)].mean())
    assert not np.allclose(a, af) and off(xf, yf, af) < off(xs, ys, a) * .85


@need_fixture
def test_view_turning_into_the_seam_does_not_jump():
    """화면이 돌아 이음새 띠가 새로 들어와도 넓게 펴는 양은 조금씩 따라간다. 한 장 사이에 그림이 툭 옮겨 가지 않는다."""
    from multicam360.engine import DynamicProjector
    from multicam360.track import _view_basis
    lenses = load_lenses(META)
    pair = np.hstack([cv2.imread(L0), cv2.imread(L1)])
    pj = DynamicProjector(lenses, flat_dirs(0, 0, 70, 640, 360))
    moved = []
    for yaw in range(30, 91):          # 띠(yaw 90)가 화면 밖에 있다가 가운데로 온다
        Q = _view_basis(yaw, 0)
        x, y, _, _, a = pj.grid(Q, pair)[:5]
        px, py, _, _, pa = pj.grid(Q)[:5]
        own = (a < .001) & (pa < .001)          # 렌즈0만 보이는 곳이 넓게 펴느라 옮겨 간 양(원본 화소)
        moved.append(float(np.hypot(x - px, y - py)[own].max()) if own.any() else 0.)
    assert max(moved) > 15 and np.abs(np.diff(moved)).max() < max(moved) / 4, moved
