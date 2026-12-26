"""각도를 숫자로 들고 가는 360 편집. 화면은 마지막에 쓴 구간만 만든다.

  scan  <일감.json>  카메라가 함께 만든 가벼운 사본(.lrv)만 읽어 컷마다 후보 화면을 뽑고, 고르기 좋게 시트 그림으로 늘어놓는다
  bake  <일감.json>  컷마다 앞뒤 3초를 더해 원본에서 4K 파노라마를 만든다. 외부 리뷰 앱이 이것을 실시간으로 돌려 본다
  note  <일감.json>  파노라마로 리뷰 앱 자료(<일감>.note.json, .note.src.json, 미리보기)를 만든다. 다른 촬영과 섞을 때는 여기의 seg와 src를 옮겨 쓴다
  again <일감.json> --spec <리뷰 앱의 새 spec>  사용자가 앱에서 자르고 돌린 대로 새 일감(<spec 이름>.aim.json)을 만든다.
                     파노라마는 그대로 이어 쓰므로, 이것을 note하면 다음 판의 미리보기가 나온다
  flat  <일감.json>  정해진 각도대로 원본에서 4K 평면 영상을 만든다. 다 정해진 뒤 최종본에 한 번만 쓴다

일감에 "talk": {"<src>": ["받아쓰기.json", 시작 초]}를 주면 scan이 대사마다 말한 사람을 입에서 읽어 컷의 say에 적고, 말하는 사람을 따라가는
shots([[시작 초, 후보 이름], …])를 만든다. mouth_<컷>.jpg로 입을 확인해 틀린 who나 shots를 고친다. shots가 있으면 pick과 view보다 먼저다.

일감은 {"cuts": [{"id": "차1", "src": "nas:/…/VID_….insv", "a": 초, "b": 초, "text": "하는 말"}]}. scan이 컷마다 cams(후보)와 view(고른 각도)를 적는다.
시트를 보고 "pick": "2"처럼 적으면 그 후보를, "view": [yaw, pitch, hfov]를 직접 고치면 그 각도를 쓴다.

결과는 일감과 같은 자리의 <일감 이름>.360/에 모인다. --host를 주면 그 컴퓨터에서 돌리고 결과만 가져온다.

각도(view)는 [yaw, pitch, hfov] 도 단위이고 그 컷의 기준 방향에서 잰다. yaw는 오른쪽, pitch는 위가 +. 화면은 직선 원근(engine.flat_dirs)이고
리뷰 앱의 360 뷰어가 같은 식을 쓴다. 기준 방향(base)은 차가 돌거나 카메라가 흔들려도 같은 사람이 같은 각도에 있게 하는 시각별 yaw다.
"""
import argparse, json, math, os, pickle, shlex, subprocess, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np

from . import engine, talk
from .config import REPO, _user_config, nas_ffmpeg, nas_host, nas_ssh, remote_dir
from .engine import DynamicProjector, equirect_dirs, flat_dirs, load_lenses, render_dynamic, src_layout
from .imu import read_trailer
from .track import _cluster_seats, _detect_all, _view_basis, build_imu, imu_bursts, rot_lookup, smooth_path, track_seats

F = 30000 / 1001
SIDES = [{"name": n, "view": [y, 0, 90]} for n, y in (("앞", 0), ("오른쪽", 90), ("뒤", 180), ("왼쪽", -90))]
LIGHT_FPS = 5      # 훑어보기용 파노라마
HAND = 90          # 컷 앞뒤에 붙이는 여유(3초)
NEAR = 60          # 이 초보다 가까운 컷들은 한 번에 훑는다


def light(path):
    """원본 insv 옆의 가벼운 사본. VID_날짜_시각_00_004.insv → LRV_날짜_시각_01_004.lrv"""
    d, n = os.path.split(path)
    p = n.split("_")
    return os.path.join(d, "_".join(["LRV", *p[1:3], "01", os.path.splitext(p[4])[0]]) + ".lrv")


def there(path):
    if not path.startswith("nas:"): return os.path.exists(path)
    return subprocess.run([*nas_ssh(), "test -f " + shlex.quote(path[4:])], stdin=subprocess.DEVNULL).returncode == 0


def fetch(src, a, b, out):
    """[a, b)초를 다시 압축하지 않고 가져온다. 첫 프레임의 원본 프레임 번호를 돌려준다(키프레임부터라 a보다 조금 앞)."""
    lens = ["-map", "0:0", "-map", "0:1"] if src.endswith(".insv") else ["-map", "0:v"]
    path = src[4:] if src.startswith("nas:") else src
    cmd = ["-v", "error", "-copyts", "-ss", f"{max(0, a - .05):.3f}", "-t", f"{b - a + .1:.3f}", "-i", path, *lens, "-map", "0:a:0", "-c", "copy", "-f", "matroska", "-"]
    cmd = [*nas_ssh(), " ".join(map(shlex.quote, [nas_ffmpeg(), *cmd]))] if src.startswith("nas:") else ["ffmpeg", "-nostdin", *cmd]
    with open(out, "wb") as f:
        subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=f, check=True)
    pts = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1", "-show_entries", "packet=pts_time", "-of", "csv=p=0", out],
                         capture_output=True, text=True, check=True).stdout.split()[0]
    return round(float(pts.strip(",")) * F)


def grab(src, a, b, d, name, ref=None):
    """구간 영상, 보정값, 자세. 이미 있으면 다시 하지 않는다 → (파일, 첫 프레임 번호). ref는 yaw 0으로 삼을 순간(track.build_imu)"""
    os.makedirs(d, exist_ok=True)
    mkv, meta, note = (os.path.join(d, name + x) for x in (".mkv", ".trailer", ".json"))
    key = [src, a, b, ref]
    if os.path.exists(note) and (n := json.load(open(note)))["key"] == key:
        return mkv, n["f0"]
    f0 = fetch(src, a, b, mkv)
    share = os.path.join(d, os.path.splitext(os.path.basename(src))[0] + ".trailer")      # 같은 파일의 여러 구간이 함께 쓴다
    if not os.path.exists(share):
        open(share + ".part", "wb").write(read_trailer(src)); os.replace(share + ".part", share)
    if os.path.lexists(meta): os.remove(meta)
    os.symlink(os.path.basename(share), meta)
    imu = build_imu(mkv, meta, os.path.join(d, name + ".npz"), start=f0 / F, search=.3, ref=ref)
    json.dump({"key": key, "f0": f0, "frames": imu["frames"], "corr": round(float(imu["corr"]), 3)}, open(note, "w"))
    return mkv, f0


def _faces(job):
    """파노라마의 프레임 몇 장에서 얼굴. 여러 줄기로 나눠 돈다"""
    from .faces import FaceKit
    pano, ks = job
    cv2.setNumThreads(2)
    kit, cap, out, i = FaceKit(), cv2.VideoCapture(pano), {}, 0
    while cap.grab():
        if i in ks: out[i] = _detect_all(kit, cap.retrieve()[1], 480 / math.tan(math.radians(50)), size=True, pitches=(0, 42))      # 아래(-42)까지 보면 술잔과 몸통을 얼굴로 잡는다
        i += 1
    return out


LOOK = 3           # 얼굴 찾는 방식의 번호. 바꾸면 올린다(남겨 둔 결과를 다시 만든다)


def faces(pano, step=2, jobs=5):
    """얼굴 목록 (초들, [[(yaw, pitch, 신원, 정면인지)]], [[높이(도)]], 1초에 몇 장). track.track_seats가 읽는 자리에도 남긴다"""
    st, cap = os.stat(pano), cv2.VideoCapture(pano)
    n, fps, rate = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS), LIGHT_FPS / step
    cache, ks = f"{pano}.dets_{rate}.pkl", list(range(0, n, step))
    if not os.path.exists(cache) or pickle.load(open(cache, "rb")).get("look") != LOOK:
        with ProcessPoolExecutor(jobs) as ex:
            got = {k: v for d in ex.map(_faces, [(pano, set(ks[i::jobs])) for i in range(jobs)]) for k, v in d.items()}
        ks = sorted(got)
        pickle.dump({"look": LOOK, "key": (st.st_size, int(st.st_mtime), rate), "ts": np.array(ks) / fps, "obs": [[f[:4] for f in got[k]] for k in ks], "tall": [[f[4] for f in got[k]] for k in ks]}, open(cache, "wb"))
    d = pickle.load(open(cache, "rb"))
    return d["ts"], d["obs"], d["tall"], rate


def seats_base(pano, imu, ts, obs, rate):
    """앉은 사람들이 함께 도는 양 → [(초, yaw)]. 얼굴이 모자라면 없음"""
    seats = _cluster_seats(obs[:int(20 * rate)], min_ratio=.25)
    if not seats: return None
    people = [{"id": chr(65 + i), "yaw": s["y"], "face_pitch": s["p"]} for i, s in enumerate(sorted(seats, key=lambda s: -s["n"]))]
    _, inside, _ = track_seats(pano, people, rate, with_interior=True, bursts=imu_bursts(imu), return_segments=True)
    return _path(smooth_path([r[:3] for r in inside], 1.0))


def camera_base(imu, dur):
    """카메라가 보는 쪽 → [(초, yaw)]. 들고 걸을 때는 든 사람이 카메라에 붙어 다닌다"""
    rot, ts = rot_lookup(imu), np.arange(0, dur, .1)
    d = np.array([rot(t)[:, 2] for t in ts])
    return _path(smooth_path([(t, math.degrees(math.atan2(x, z)), 0) for t, (x, _, z) in zip(ts, d)], 1.0)[::2])


def _path(p): return [[round(float(t), 3), round(float(y), 2)] for t, y, _ in p]
def turn(y): return (y + 180) % 360 - 180


def base_fn(base):
    t, y = np.array(base, float).T
    return lambda x: float(np.interp(x, t, y))


def sweep(src, a, b, d):
    """[a, b)초를 가벼운 사본으로 훑는다 → 파노라마, 기준 방향 후보, 얼굴. 시각은 모두 원본의 초로 적는다"""
    note = os.path.join(d, f"sweep{LOOK}.pkl")
    if os.path.exists(note): return pickle.load(open(note, "rb"))
    lrv = light(src)
    mkv, f0 = grab(lrv if there(lrv) else src, a, b, d, "light")      # 사본을 안 옮긴 촬영이면 원본으로. 느릴 뿐 결과는 같다
    pano, imu = os.path.join(d, "pano.mp4"), os.path.join(d, "light.npz")
    if not os.path.exists(pano):
        pj, tmp = DynamicProjector(load_lenses(os.path.join(d, "light.trailer")), equirect_dirs(2048), stream_w=src_layout(mkv)[1], seam="feather"), os.path.join(d, "pano.tmp.mp4")
        render_dynamic(mkv, [(pj, tmp, "12M", lambda t: np.eye(3))], rot_lookup(imu), every=6)
        os.replace(tmp, pano)
    ts, obs, tall, rate = faces(pano)
    off, bases = f0 / F, {"자리": seats_base(pano, imu, ts, obs, rate), "카메라": camera_base(imu, b - a + .3), "바깥": [[0, 0], [1, 0]]}
    out = {"pano": pano, "off": off, "bases": {k: [[round(t + off, 3), y] for t, y in v] for k, v in bases.items() if v},
           "faces": [(float(t + off), y, p, h) for t, o, hs in zip(ts, obs, tall) for (y, p, *_), h in zip(o, hs)], "times": (ts + off).tolist()}
    pickle.dump(out, open(note, "wb"))
    return out


def lead(faces, reach=25, gap=1.5):
    """얼굴 [(초, yaw, pitch, 높이)] → 크게, 오래 보이는 한 사람의 자취. 잠깐 놓쳐도 잇고, 멀리 뛰거나 크기가 확 바뀌면 다른 사람으로 본다"""
    fs = sorted(faces); best, back = [], []
    for t, y, p, h in fs:
        s, k = 0, -1
        for j in range(len(best) - 1, -1, -1):
            dt = t - fs[j][0]
            if dt > gap: break
            far = math.hypot(turn(y - fs[j][1]) * math.cos(math.radians(p)), p - fs[j][2])
            if dt > 0 and far < reach * max(1, dt / .4) ** .5 and .5 < h / fs[j][3] < 2 and (v := best[j] - h * far / reach - 2 * dt) > s: s, k = v, j
        best.append(s + h); back.append(k)
    i, out = int(np.argmax(best)) if best else -1, []
    while i >= 0: out.append(fs[i]); i = back[i]
    return out[::-1]


def trails(faces):
    """얼굴들 → 사람마다의 자취. 오래 보인 순서"""
    out = []
    while len(one := lead(faces)) > 2 and len(out) < 12: out.append(one); faces = [f for f in faces if f not in one]
    return out


def lead_base(one, cam=None):
    """그 사람을 따라 도는 기준 방향 → [(초, yaw)]. cam(카메라가 보는 쪽)을 주면, 카메라를 든 사람처럼 카메라에 붙어 다닌 사람은
    얼굴을 놓친 앞뒤에서도 카메라를 따라 돈다. 아니면 마지막에 본 쪽에 머문다"""
    y = np.degrees(np.unwrap(np.radians([x[1] for x in one])))
    out = _path(smooth_path([(x[0], v, 0) for x, v in zip(one, y)], 1.0))
    if cam:
        c = base_fn(cam)
        if np.std(np.degrees(np.unwrap(np.radians([v - c(x[0]) for x, v in zip(one, y)])))) < np.std(y):
            out = [[t, round(out[0][1] + v - c(out[0][0]), 2)] for t, v in cam if t < out[0][0]] + out + [[t, round(out[-1][1] + v - c(out[-1][0]), 2)] for t, v in cam if t > out[-1][0]]
    return out


def held(trs, base):
    """기준 방향이 사람들을 붙잡고 있는 비율(한 각도에서 16도 안에 머문 정도). 크게, 오래 보인 사람일수록 무겁게 본다"""
    got = []
    for tr in trs:
        d = np.array([turn(f[1] - base(f[0])) for f in tr]); d = d[0] + (d - d[0] + 180) % 360 - 180
        got.append(((abs(d - np.median(d)) < 16).mean(), len(tr) * np.median([f[3] for f in tr])))
    return float(np.average([g for g, _ in got], weights=[n for _, n in got])) if got else 0.


def spread(yaws):
    """얼굴이 몇 군데에 모여 있는지. 작을수록 기준 방향이 사람들을 잘 붙잡고 있다"""
    h = np.bincount((np.array(yaws) % 360 / 5).astype(int), minlength=72).astype(float)
    h = h + .5 * (np.roll(h, 1) + np.roll(h, -1)); h = h[h > 0] / h.sum()
    return float(-(h * np.log(h)).sum())


def people(seen, times, whose={}, faces=()):
    """기준 방향에서 본 얼굴 [(초, yaw, pitch, 높이)] → 사람들. on은 컷의 몇 할에서 얼굴이 보이는지.
    whose는 얼굴마다의 자취 번호(faces는 seen과 같은 순서의 원래 얼굴). 움직인 사람이 두 자리로 나뉘면 큰 쪽만 남긴다"""
    raw = {id(x): f for x, f in zip(seen, faces)}
    got = []; mid = lambda g: turn(float(np.median([turn(x[1] - g[0][1]) for x in g])) + g[0][1])      # 뒤쪽 ±180도 경계에 걸쳐도 맞는 가운데
    for f in sorted(seen, key=lambda f: -f[3]):
        for g in got:
            if abs(turn(f[1] - mid(g))) < 16 and abs(f[2] - np.median([x[2] for x in g])) < 16: g.append(f); break
        else: got.append([f])
    out = [{"yaw": mid(g), "pitch": float(np.median([x[2] for x in g])), "tall": float(np.median([x[3] for x in g])), "on": len({x[0] for x in g}) / max(1, len(times)), "seen": {x[0] for x in g}, "tr": Counter(whose.get(raw.get(id(x))) for x in g).most_common(1)[0][0]} for g in got]
    out, once = sorted((p for p in out if p["on"] >= .3), key=lambda p: -p["tall"] * p["on"] ** 2), []      # 크지만 드문드문한 것은 주먹이나 무늬를 얼굴로 본 것일 때가 많다
    for p in out:
        if p["tr"] is None or all(p["tr"] != q["tr"] for q in once): once.append(p)
    return once[:4]


def sway(p, fs, base):
    """그 사람의 자취 → 자리에서 좌우로 움직인 폭(도, 10%와 90%), 가장 클 때의 얼굴 높이(90%). 자리를 벗어나 보인 시각도 seen에 더한다"""
    if len(fs) < 5: return
    d = np.array([turn(f[1] - base(f[0]) - p["yaw"]) for f in fs])
    p["sway"], p["big"], p["seen"] = [float(np.percentile(d, 10)), float(np.percentile(d, 90))], float(np.percentile([f[3] for f in fs], 90)), p["seen"] | {f[0] for f in fs}


GONE = 2.5         # 컷의 앞이나 끝에서 이 초 넘게 얼굴이 안 보이면 그동안은 그 사람 화면을 쓰지 않는다


def cover(c, ps, times):
    """화면의 주인이 컷(또는 shots의 한 화면)의 앞이나 끝에서 오래 안 보이면 그동안은 보이는 사람, 없으면 넓은 화면으로 넘긴다.
    가운데서 잠깐 놓친 것은 고개를 돌린 것일 때가 많아 그대로 둔다 → 알림 글들"""
    old = c.get("shots") or [[c["a"], c["cams"][0]["name"]]]
    new, said, ends = [], [], [x[0] for x in old[1:]] + [c["b"]]
    def fill(a, b):      # 그 사이에 가장 잘 보이는 사람. 6할을 못 채우면 넓게
        ts = [t for t in times if a <= t <= b]
        n, k = max(((sum(t in p["seen"] for t in ts), -i) for i, p in enumerate(ps)), default=(0, 0))
        return str(1 - k) if ts and n >= .6 * len(ts) else "넓게"
    for (a, name), b in zip(old, ends):
        p = ps[int(name) - 1] if str(name).isdigit() and int(name) <= len(ps) else None
        seen = sorted(t for t in p["seen"] if a <= t <= b) if p else None
        if seen is None or b - a < GONE: new.append([a, name]); continue
        first, last = (seen[0], seen[-1]) if seen else (b, b)
        cut = [[a, fill(a, first)], [round(first - .4, 2), name]] if first - a >= GONE else [[a, name]]
        if seen and b - last >= GONE: cut.append([round(last + .4, 2), fill(last, b)])
        said += [f"얼굴 없음: {c['id']} {x:.1f}-{y:.1f} [{name}] → [{w}]" for (x, w), y in zip(cut, [q[0] for q in cut[1:]] + [b]) if w != name]
        new += cut
    new = [x for i, x in enumerate(new) if not i or x[1] != new[i - 1][1]]
    if said: c["shots"] = new
    return said


def cams(ps):
    """사람들 → 카메라 [{name, view}]. 얼굴이 화면 높이의 26%, 위에서 42% 자리에 오게 하고, 옆 사람 쪽을 조금 비운다.
    가까이 다가와 얼굴이 커지는 사람은 가장 클 때 45%를 넘지 않게, 좌우로 움직이는 사람은 그 폭이 화면 가운데 60%에 들게 넓힌다(얼굴이 15%보다 작아지지는 않게)"""
    def at(yaw, pitch, h, x=.5, y=.42):      # (yaw, pitch)가 화면의 (x, y)에 오는 각도
        f = .5 / math.tan(math.radians(h / 2))
        return [round(turn(yaw - math.degrees(math.atan((x - .5) / f))), 1), round(min(60, max(-60, pitch - math.degrees(math.atan((.5 - y) * 9 / 16 / f)))), 1), round(h, 1)]
    def clear(p, v):      # 옆 사람 얼굴이 가장자리에 반쯤 걸리면 그만큼 비켜 돌린다. p가 너무 밀리면 두 사람 화면에 맡긴다
        f = .5 / math.tan(math.radians(v[2] / 2)); x = lambda q: .5 + f * math.tan(math.radians(max(-85, min(85, turn(q["yaw"] - v[0])))))
        for q in ps:
            w = f * math.radians(q["tall"]) * .55
            if q is p or not (-w < x(q) < w or 1 - w < x(q) < 1 + w): continue
            side = 1 if x(q) > .5 else -1
            v = at(p["yaw"], p["pitch"], v[2], min(.68, max(.32, x(p) + side * ((x(q) + w if side < 0 else 1 - x(q) + w)))))
        return v
    wide = lambda v: math.degrees(2 * math.atan(math.tan(math.radians(min(v, 150) / 2)) * 16 / 9))
    out = []
    for i, p in enumerate(ps):
        side = np.sign(sum(turn(q["yaw"] - p["yaw"]) for q in ps if q is not p))
        lo, hi = p.get("sway", (0, 0)); mid = min(20, max(-20, (lo + hi) / 2)); r = min(40, max(hi - mid, mid - lo))
        h = max(min(88, max(48, wide(p["tall"] / .26))), min(110, wide(p.get("big", 0) / .45)), min(100, wide(p["tall"] / .15), math.degrees(2 * math.atan(.5 * math.tan(math.radians(r)) / .3))))
        out.append({"name": str(i + 1), "view": clear(p, at(p["yaw"] + mid, p["pitch"], h, .5 - .09 * side * (r < 12)))})
    for i, p in enumerate(ps):
        for j, q in enumerate(ps[:i]):
            gap = turn(q["yaw"] - p["yaw"])
            between = any(0 < turn(r["yaw"] - p["yaw"]) / gap < 1 for r in ps if r is not p and r is not q) if gap else True
            if 12 < abs(gap) < 80 and not between:
                out.append({"name": f"{j + 1}+{i + 1}", "view": at(p["yaw"] + gap / 2, (p["pitch"] + q["pitch"]) / 2, min(110, max(60, abs(gap) + 2.6 * max(p["tall"], q["tall"]))))})
    y = ps[0]["yaw"] + float(np.mean([turn(p["yaw"] - ps[0]["yaw"]) for p in ps])) if ps else 0
    return out[:6] + [{"name": "넓게", "view": at(y, ps[0]["pitch"] if ps else 0, 112)}] + ([] if len(ps) > 1 else SIDES)      # 얼굴이 거의 없으면 네 방향을 보고 고른다


def view_of(c): return next((x["view"] for x in c["cams"] if x["name"] == str(c["pick"])), None) if c.get("pick") else c.get("view")


def frame(c, w):
    """컷 하나의 기준 방향(by, base)과 후보 화면(cams)을 적는다 → (사람들, 자취들, 따라 기준이 더해진 w)"""
    inside = [f for f in w["faces"] if c["a"] <= f[0] <= c["b"]]
    rel = {k: [(t, turn(y - base_fn(v)(t)), p, h) for t, y, p, h in inside] for k, v in w["bases"].items()}
    ts = [t for t in w["times"] if c["a"] <= t <= c["b"]]
    c["by"] = min(rel, key=lambda k: spread([f[1] for f in rel[k]])) if len({f[0] for f in inside}) >= len(ts) / 2 else "카메라"      # 얼굴이 드문드문하면 우연히 모인 쪽을 믿지 않는다
    trs = trails(inside)      # 걸으며 찍으면 사람마다 다르게 움직여 함께 붙잡을 방향이 없다. 그때는 주인공 한 사람을 따라 돈다
    if trs and held(trs, base_fn(got := lead_base(trs[0], w["bases"].get("카메라")))) > held(trs, base_fn(w["bases"][c["by"]])) + .1:
        c["by"], w = "따라", {**w, "bases": {**w["bases"], "따라": got}}
        rel["따라"] = [(t, turn(y - base_fn(got)(t)), p, h) for t, y, p, h in inside]
    c["base"] = [x for x in w["bases"][c["by"]] if c["a"] - 6 < x[0] < c["b"] + 6] or w["bases"][c["by"]][-1:]
    ps = people(rel[c["by"]], ts, {f: i for i, tr in enumerate(trs) for f in tr}, inside)
    for p in ps:
        if p["tr"] is not None: sway(p, trs[p["tr"]], base_fn(c["base"]))
    c["cams"] = cams(ps)
    c["on"] = [round(p["on"], 2) for p in ps]
    c.pop("pick", None); c.pop("shots", None); c["view"] = c["cams"][0]["view"]
    return ps, trs, w


def scan(job, d):
    runs = []
    for c in sorted(job["cuts"], key=lambda c: (c["src"], c["a"])):
        if runs and runs[-1][0]["src"] == c["src"] and c["a"] - max(x["b"] for x in runs[-1]) < NEAR: runs[-1].append(c)
        else: runs.append([c])
    def look_over(r):
        a, b = max(0, r[0]["a"] - 5), max(c["b"] for c in r) + 5
        return sweep(r[0]["src"], a, b, os.path.join(d, f"{os.path.splitext(os.path.basename(r[0]['src']))[0]}_{a:.0f}_{b:.0f}"))
    n, todo = 0, []
    with ThreadPoolExecutor(3) as ex: swept = list(ex.map(look_over, runs))
    for r, w in zip(runs, swept):
        ref = w["off"] + float(np.load(os.path.join(os.path.dirname(w["pano"]), "light.npz"))["time_offset"])      # 굽기와 최종본도 이 순간을 yaw 0으로 써야 base와 맞는다
        for c in r:
            c["ref"] = round(ref, 4)
            ps, trs, w = frame(c, w)
            todo.append((c, {**w, "trails": trs}, ps, c["base"], d, [t for t in w["times"] if c["a"] <= t <= c["b"]]))
        for i in range(0, len(r), 6):
            n += 1; cv2.imwrite(os.path.join(d, f"sheet{n}.jpg"), sheet(w, r[i:i + 6]), [1, 88])
    said = [x for x in todo if x[0].get("say") and x[2]]
    if said:
        with ProcessPoolExecutor(3) as ex:
            for (c, *_), got in zip(said, ex.map(talk._who, said)): c.update(got)
        for c, *_ in said:
            for x in c["say"]:
                if x["sure"] < talk.UNSURE: print(f"입 확인: {c['id']} {x['a']:.1f} [{x['who']}] {x['text']}")
    for c, _, ps, _, _, ts in todo:
        for x in cover(c, ps, ts) if ps else []: print(x)
    return n


def sheet(w, cuts, cw=400, ch=225):
    """컷마다 세 줄(20%, 50%, 80% 자리), 칸마다 후보. 왼쪽 위에 컷 이름과 후보 이름"""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", 22)
    cap, rows, cols = cv2.VideoCapture(w["pano"]), [], max(len(c["cams"]) for c in cuts)
    for c in cuts:
        for k in (.2, .5, .8):
            t = c["a"] + (c["b"] - c["a"]) * k
            cap.set(cv2.CAP_PROP_POS_FRAMES, round((t - w["off"]) * cap.get(cv2.CAP_PROP_FPS))); ok, eq = cap.read()
            if not ok: continue
            row = np.zeros((ch, cw * cols, 3), np.uint8)
            for i, x in enumerate(c["cams"]):
                y, p, h = x["view"]
                row[:, i * cw:(i + 1) * cw - 4] = look(eq, y + base_fn(c["base"])(t), p, h, cw, ch)[:, :-4]
            im = Image.fromarray(row[..., ::-1]); dr = ImageDraw.Draw(im)
            for i, x in enumerate(c["cams"]): dr.text((i * cw + 8, 4), f"{c['id']} [{x['name']}]", (255, 230, 0), font, stroke_width=3, stroke_fill=(0, 0, 0))
            rows.append(np.array(im)[..., ::-1])
        rows.append(np.full((6, cw * cols, 3), 255, np.uint8))
    return np.vstack(rows)


def source(c, d, kind):      # 최종본에는 컷을 늘릴 여유가 필요 없다. 몇 장만 남긴다
    h = HAND if kind == "bake" else 8
    return max(0, round(c["a"] * F) - h), round(c["b"] * F) + h, os.path.join(d, "raw", os.path.splitext(os.path.basename(c["src"]))[0])


def _ready(x):
    a, b, raw = source(*x)
    grab(x[0]["src"], a / F, b / F, raw, f"{a}_{b}", x[0]["ref"])


RENDER_VER = 2      # 엔진 투영·이음새·색이 바뀌어 이전 산출물을 다시 뽑아야 할 때 올린다(2: 바깥 1칸 격자 패딩·yuv·동적 이음새)


def _render_sig(kind, down):
    """캐시 키에 넣을 렌더 설정 서명. 환경변수로 튜닝 값을 바꾸면 자동으로 다시 뽑는다"""
    if kind == "bake":
        return [RENDER_VER, "flow2", down, engine.FLOW_EVERY, engine.DRAFT_Q, engine.WIDE_REACH, engine.WIDE_SIGMA, engine.WIDE_EMA]      # flow2: 렌즈 그림 밖을 읽어 생기던 초록 줄을 없앴다(2026-12-27). 그 전에 구운 것은 다시 굽는다
    return [RENDER_VER, "band2", down, engine.CUT_MAX, engine.CUT_STAY, engine.LOW_CONF, engine.BAND2_K, engine.BAND2_SIGMA, engine.SEAM_EVERY, engine.TEN_BIT, engine.ENC_Q, engine.FINISH_VF, engine.WIDE_REACH, engine.WIDE_SIGMA, engine.WIDE_EMA]


def steer(follow):
    """앱의 따라가기 [[원본 프레임, 더할 yaw, 더할 pitch(, 더할 화각)], ...] → 프레임마다 더할 (yaw, pitch, 화각). 화각이 없는 점은 0. 적힌 곳 밖은 끝의 값 그대로"""
    if not follow: return lambda f: (0., 0., 0.)
    at, ways = [x[0] for x in follow], [[x[k] if len(x) > k else 0. for x in follow] for k in (1, 2, 3)]
    return lambda f: tuple(float(np.interp(f, at, w)) for w in ways)


def wide(hfov, more): return min(max(hfov + more, 30.), 120.)      # 리뷰 앱과 같은 한계


def glide(a, b, f0, f1, steps=12):
    """화면 a에서 화면 b로 옮겨 가는 길. 천천히 떠나 천천히 닿고, 가까운 쪽으로 돈다. view가 a인 컷의 follow에 그대로 적는다(f0 앞은 a, f1 뒤는 b에 머문다)"""
    ease = [(k / steps) ** 2 * (3 - 2 * k / steps) for k in range(steps + 1)]
    return [[round(f0 + (f1 - f0) * k / steps), round(turn(b[0] - a[0]) * e, 2), round((b[1] - a[1]) * e, 2), round((b[2] - a[2]) * e, 2)] for k, e in enumerate(ease)]


def render(c, d, kind, size):
    """컷 하나를 원본에서. 결과 파일의 첫 프레임이 원본의 몇 번째 프레임인지(f0)를 함께 적는다"""
    a, b, raw = source(c, d, kind)
    base, v = base_fn(c["base"]), view_of(c)
    view = list(v) if v is not None else None
    down = int(os.environ.get("MULTICAM360_DOWN", "16"))
    way = steer(c.get("follow") if kind == "flat" else None)
    key = [c["src"], a, b, c["ref"], c["base"], size, view if kind == "flat" else "flow", _render_sig(kind, down), *([c["follow"]] if kind == "flat" and c.get("follow") else [])]
    out = os.path.join(d, kind, f"{c['id']}.mp4")
    note = out[:-4] + ".json"
    if os.path.exists(out) and os.path.exists(note) and json.load(open(note))["key"] == key: return json.load(open(note))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    mkv, f0 = grab(c["src"], a / F, b / F, raw, f"{a}_{b}", c["ref"])
    dirs = equirect_dirs(size) if kind == "bake" else flat_dirs(0, 0, view[2], size, size * 9 // 16)
    y, p = (0, 0) if kind == "bake" else view[:2]
    pj, tmp = DynamicProjector(load_lenses(os.path.join(raw, f"{a}_{b}.trailer")), dirs, stream_w=src_layout(mkv)[1], seam="flow" if kind == "bake" else "band2", down=down), out[:-4] + ".tmp.mp4"
    zooms = kind == "flat" and any(len(x) > 3 and x[3] for x in c.get("follow") or [])
    def basis(t):
        dy, dp, dz = way(f0 + t * F)
        V = _view_basis(base(f0 / F + t) + y + dy, p + dp)
        return (V, wide(view[2], dz)) if zooms else V
    render_dynamic(mkv, [(pj, tmp, "60M", basis)], rot_lookup(os.path.join(raw, f"{a}_{b}.npz")), draft=kind == "bake", yuv=True)
    os.replace(tmp, out)
    n = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", out], capture_output=True, text=True, check=True).stdout.strip().strip(","))
    r = {"key": key, "path": out, "f0": f0, "f1": f0 + n}
    write(note, r)
    return r


def look(eq, yaw, pitch, hfov, w, h):
    """파노라마 한 장에서 평면 화면"""
    H, W = eq.shape[:2]
    d = flat_dirs(yaw, pitch, hfov, w, h)
    mx = ((np.arctan2(d[..., 0], d[..., 2]) / (2 * np.pi) + .5) * W - .5).astype(np.float32)
    my = ((np.arcsin(np.clip(d[..., 1], -1, 1)) / np.pi + .5) * H - .5).astype(np.float32)
    return cv2.remap(eq, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def key_of(src): return "360_" + os.path.splitext(os.path.basename(src))[0].removeprefix("VID_")      # 끝 번호만 쓰면 다른 날 촬영과 겹친다


def trail(pano, ss, first, n, view, follow, out, w=1920, h=1080):
    """따라가는 컷의 미리보기. 파노라마를 한 장씩 그 프레임의 각도로 편다. ffmpeg의 v360은 각도를 바꿀 때마다 앞의 회전 위에 더해 쓸 수 없다"""
    cap = cv2.VideoCapture(pano); W, H = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
    way, (y, p, fov), size = steer(follow), view, W * H * 3 // 2
    src = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-hwaccel", "videotoolbox", "-ss", f"{ss:.6f}", "-i", pano, "-frames:v", str(n), "-an", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    dst = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "30000/1001", "-i", "-", "-ss", f"{ss:.6f}", "-i", pano, "-map", "0:v", "-map", "1:a", "-af", f"apad,atrim=duration={n / F:.6f}",
                            "-c:v", "h264_videotoolbox", "-b:v", "14M", "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "pcm_s16le", out], stdin=subprocess.PIPE)
    for i in range(n):
        if len(raw := src.stdout.read(size)) < size: break
        raw, (dy, dp, dz) = np.frombuffer(raw, np.uint8), way(first + i)
        uv = np.dstack(raw[W * H:].reshape(2, H // 2, W // 2))
        dst.stdin.write(look(raw[:W * H].reshape(H, W), y + dy, p + dp, wide(fov, dz), w, h).tobytes())
        dst.stdin.write(look(uv, y + dy, p + dp, wide(fov, dz), w // 2, h // 2).transpose(2, 0, 1).tobytes())
    src.stdout.close(); dst.stdin.close()
    if src.wait() or dst.wait(): sys.exit(f"따라가는 화면을 만들지 못함: {pano}")


def note(job, path, d):
    """리뷰 앱 자료. 컷의 처음과 끝은 원본 프레임 번호로 맞춘다"""
    stem, segs, smap, parts, at = os.path.splitext(path)[0], [], {}, [], 0
    for x in job["cuts"]:
        for c in talk.expand(x):
            a, b, k, f, (y, p, h) = round(c["a"] * F), round(c["b"] * F), key_of(c["src"]), c["bake"], view_of(c)
            y = turn(y)
            segs.append({"t": at / F, "d": (b - a) / F, "k": k, "src0": a / F, "id": c["id"], "cut": x["id"], "who": c.get("who", ""), "view": [y, p, h], "cams": c["cams"], **({"follow": c["follow"]} if c.get("follow") else {})})
            smap.setdefault(k, []).append({"path": f["path"], "f0": f["f0"], "f1": f["f1"], "pano": f["path"]})
            out = os.path.join(d, f"part_{len(parts)}.mov"); parts.append(out); at += b - a
            ss = max(0.0, (a - f["f0"] - .5) / F)
            if c.get("follow"): trail(f["path"], ss, a, b - a, (y, p, h), c["follow"], out); continue
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-hwaccel", "videotoolbox", "-ss", f"{ss:.6f}", "-i", f["path"], "-vf", f"v360=e:flat:yaw={y}:pitch={p}:h_fov={h}:v_fov={math.degrees(2 * math.atan(math.tan(math.radians(h / 2)) * 9 / 16)):.4f}:w=1920:h=1080,trim=end_frame={b - a},setpts=N/(30000/1001)/TB",
                            "-af", f"apad,atrim=duration={(b - a) / F:.6f}", "-c:v", "h264_videotoolbox", "-b:v", "14M", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", out], check=True)
    lst = os.path.join(d, "parts.txt")
    with open(lst, "w") as f: f.writelines(f"file '{p}'\n" for p in parts)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", stem + ".note.mp4"], check=True)
    n = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", stem + ".note.mp4"], capture_output=True, text=True, check=True).stdout.strip().strip(","))
    if n != at: sys.exit(f"미리보기 프레임 수가 다름: {n} != {at}")
    for p in parts: os.remove(p)
    name = os.path.basename(stem)
    q = {"id": job.get("title", name), "title": job.get("title", name), "media": [{"type": "video", "src": stem + ".note.mp4"}], "dur": at / F, "clean": True, "ch": [], "cap": [], "seg": segs, "asks": []}
    write(stem + ".note.json", {"id": name, "title": job.get("title", name), "questions": [q]}); write(stem + ".note.src.json", smap)
    return stem + ".note.json"


def again(job, spec):
    """앱에서 고친 컷마다 원래 일감에서 촬영 파일과 기준 방향을 찾아 붙인다"""
    out, seen, slack = [], Counter(), HAND / F + .1
    def bounds(c):
        bk = c.get("bake") or {}
        if "f0" in bk and "f1" in bk and bk["f0"] / F <= c["a"] + .1 and bk["f1"] / F >= c["b"] - .1:
            return bk["f0"] / F - .05, bk["f1"] / F + .05
        return c["a"] - slack, c["b"] + slack
    for g in (g for q in json.load(open(spec))["questions"] for g in q["seg"] if "view" in g):
        a, b = g["src0"], g["src0"] + g["d"]
        cand = [c for c in job["cuts"] if key_of(c["src"]) == g["k"] and bounds(c)[0] <= a and b <= bounds(c)[1]]
        if not cand:
            raise ValueError(f"일감에서 컷을 찾을 수 없음: {g.get('id')} ({g['k']} {a:.2f}-{b:.2f})")
        gid = g.get("id", "")
        old = max(cand, key=lambda c: (
            bool(g.get("cut")) and c["id"] == g["cut"],
            gid == c["id"] or gid.startswith(c["id"] + "_"),
            min(b, c["b"]) - max(a, c["a"]),
            -abs((a + b) / 2 - (c["a"] + c["b"]) / 2),
        ))
        base_id = gid or old["id"]
        seen[base_id] += 1
        cid = base_id if seen[base_id] == 1 else f"{base_id}_{seen[base_id]}"
        out.append({**{k: old[k] for k in ("src", "ref", "base", "by", "cams", "bake") if k in old}, "id": cid, "who": g.get("who", ""), "a": a, "b": b, "view": g["view"], **({"follow": g["follow"]} if g.get("follow") else {})})
    return {**{k: v for k, v in job.items() if k != "cuts"}, "cuts": out}


def write(p, x):
    with open(p + ".tmp", "w") as f: json.dump(x, f, ensure_ascii=False, indent=1)
    os.replace(p + ".tmp", p)


def lines(p):
    """받아쓰기를 컷마다 나눠 적는다. 이미 적힌 say는 사람이 고친 것일 수 있어 그대로 둔다"""
    job = json.load(open(p)); talks = job.get("talk", {})
    for c in job["cuts"]:
        if c["src"] in talks and "say" not in c:
            f, at = talks[c["src"]]
            c["say"] = talk.lines(json.load(open(os.path.join(os.path.dirname(os.path.abspath(p)), f)))["tokens"], at, c["a"], c["b"])
    write(p, job)


def _render(a):
    cv2.setNumThreads(4)
    return render(*a)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="multicam360.aim", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["scan", "bake", "note", "again", "flat"]); ap.add_argument("job"); ap.add_argument("--spec")
    ap.add_argument("--host", help="돌릴 컴퓨터(ssh 이름)"); ap.add_argument("--width", type=int, default=3840); ap.add_argument("--jobs", type=int, default=3, help="함께 뽑는 컷 수")
    a = ap.parse_args(argv)
    d = os.path.splitext(os.path.abspath(a.job))[0] + ".360"
    if a.cmd == "scan": lines(a.job)
    if a.host and a.cmd not in ("note", "again"): return remote(a, d)      # 이 둘은 가져온 파노라마와 앱 자료를 쓰므로 여기서 돌린다
    job = json.load(open(a.job))
    if a.cmd == "flat": job["cuts"] = [s for c in job["cuts"] for s in talk.expand(c)]
    os.makedirs(d, exist_ok=True)
    if a.cmd == "note": print(note(job, os.path.abspath(a.job), d)); return 0
    if a.cmd == "again":
        p = os.path.splitext(a.spec)[0] + ".aim.json"; write(p, again(job, a.spec)); print(p); return 0
    if a.cmd == "scan":
        print(f"시트 {scan(job, d)}장: {d}")
    else:
        with ProcessPoolExecutor(a.jobs) as ex:
            first = list({c["src"]: c for c in job["cuts"][::-1]}.values())      # 파일마다 한 컷이 자세 기록을 받아 두면 나머지가 함께 쓴다
            list(ex.map(_ready, [(c, d, a.cmd) for c in first])); list(ex.map(_ready, [(c, d, a.cmd) for c in job["cuts"]]))
            for c, r in zip(job["cuts"], ex.map(_render, [(c, d, a.cmd, a.width) for c in job["cuts"]])):
                c[a.cmd] = {k: r[k] for k in ("path", "f0", "f1")}; print(c["id"], r["f1"] - r["f0"], "프레임", r["path"], flush=True)
    write(a.job, job)
    return 0


def remote(a, d):
    """일감만 보내고, 결과 가운데 볼 것만 가져온다. 원본과 파노라마 재료는 그쪽에 남는다"""
    there, name = f"{remote_dir()}/work/aim", os.path.basename(a.job)
    run = lambda *c: subprocess.run(c, check=True, stdin=subprocess.DEVNULL)
    lan = os.environ.get("MULTICAM360_NAS_LAN") or _user_config().get("nas_lan", "")
    run("ssh", a.host, f"mkdir -p {there} {remote_dir()}/multicam360")
    run("rsync", "-az", "--include", "*.py", "--exclude", "*", f"{REPO}/multicam360/", f"{a.host}:{remote_dir()}/multicam360/")
    run("rsync", "-a", a.job, f"{a.host}:{there}/")
    env = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(os.environ.items()) if k.startswith("MULTICAM360_") and k not in ("MULTICAM360_NAS_HOST", "MULTICAM360_NAS_LAN"))
    run("ssh", a.host, f"cd {remote_dir()} && PATH=/opt/homebrew/bin:$PATH MULTICAM360_NAS_HOST={shlex.quote(nas_host())} MULTICAM360_NAS_LAN={shlex.quote(lan)} {env} .venv/bin/python -m multicam360.aim {a.cmd} {shlex.quote(f'work/aim/{name}')} --width {a.width} --jobs {a.jobs}")
    os.makedirs(d, exist_ok=True)
    far = f"{a.host}:{there}/{os.path.splitext(name)[0]}.360/"
    run("rsync", "-a", "--exclude", ".*", *(["--include", "sheet*.jpg", "--include", "mouth_*.jpg"] if a.cmd == "scan" else ["--include", f"{a.cmd}/***"]), "--exclude", "*", far, d + "/")
    run("rsync", "-a", f"{a.host}:{there}/{name}", a.job)
    job = json.load(open(a.job))
    for c in job["cuts"]:
        if a.cmd in c: c[a.cmd]["path"] = os.path.join(d, a.cmd, os.path.basename(c[a.cmd]["path"]))
    write(a.job, job)
    return 0


if __name__ == "__main__":
    sys.exit(main())
