"""대사마다 누가 말하는지를 입에서 읽고, 말하는 사람을 따라 화면을 넘긴다. aim.scan이 부른다.

화자 분리(소리)는 두 사람을 한 사람으로 묶는 일이 잦아(차 안 실측) 대사를 나누고, 바로 이어진 같은 목소리를 묶는 데까지만 쓴다. 누구인지는
그 자리에서 사람별 입 움직임과 소리를 맞춰(Light-ASD) 정한다. 틀릴 수 있으므로 눈으로 확인할 입 그림(mouth_<컷>.jpg)을 함께 남긴다.
"""
import math, os, re, subprocess, sys

import cv2
import numpy as np

from .config import asd_dir
from .engine import DEC_COLOR, DynamicProjector, flat_dirs, load_lenses, src_layout
from .track import _view_basis, rot_lookup

FPS = 25           # Light-ASD가 배운 장수
LEAD = .2          # 말이 시작되기 조금 전에 넘긴다
SHORT = 1.2        # 이보다 짧은 말(맞장구)에는 넘기지 않는다
UNSURE = .4        # 1등과 2등의 점수 차가 이보다 작으면 눈으로 확인한다. 차 안 대사 22개에서 틀린 것은 모두 이 아래였다


def turn(y): return (y + 180) % 360 - 180


def lines(tokens, at, a, b, gap=.7):
    """받아쓰기 토큰(소니옥스 형식, at초에서 시작) → [a, b)초의 대사 [{a, b, text}]. 말하는 사람이 바뀌거나 쉬거나 문장이 끝나면 나눈다"""
    out, end = [], True
    for t in tokens:
        s, e, x = t["start_ms"] / 1000 + at, t["end_ms"] / 1000 + at, t["text"]
        if not re.search(r"\w", x):      # 문장부호는 제시각에 찍히지 않는다. 글자만 붙이고 시각은 버린다
            if out: out[-1]["text"] += x; end |= x.strip() in (".", "?", "!")
            continue
        if not out or end or t.get("speaker") != out[-1]["voice"] or s - out[-1]["b"] > gap: out.append({"a": s, "b": e, "text": "", "voice": t.get("speaker")})
        out[-1]["b"], out[-1]["text"], end = e, out[-1]["text"] + x, x.rstrip()[-1:] in (".", "?", "!")
    return [{"a": round(max(a, x["a"]), 2), "b": round(min(b, x["b"]), 2), "text": x["text"].strip(), "voice": x["voice"]} for x in out if min(b, x["b"]) - max(a, x["a"]) > .2]


def follow(trails, ps, base):
    """사람마다 얼굴이 있던 자리 → 시각별 (yaw, pitch). 자취마다 가장 오래 겹친 사람에게 준다. 그래서 그 자리를 벗어나 걸어가도 놓치지 않는다"""
    near = lambda f, p: abs(turn(f[1] - base(f[0]) - p["yaw"])) < 16 and abs(f[2] - p["pitch"]) < 16
    own = [[] for _ in ps]
    for tr in trails:
        n = [sum(near(f, p) for f in tr) for p in ps]; k = int(np.argmax(n))
        if n[k] >= .3 * len(tr): own[k] += [f for f in tr if not own[k] or f[0] not in {g[0] for g in own[k]}]
    return [_path(sorted(o), p, base) for o, p in zip(own, ps)]


def _path(got, p, base):
    if not got: return lambda t: (p["yaw"], p["pitch"])
    t, y, q = np.array([(t, turn(y - base(t)), q) for t, y, q, _ in got]).T
    y = np.degrees(np.unwrap(np.radians(y))); y += 360 * round((p["yaw"] - float(np.median(y))) / 360)
    med = lambda v: np.array([np.median(v[max(0, i - 1):i + 2]) for i in range(len(v))])
    y, q = med(y), med(q)
    return lambda x: (float(np.interp(x, t, y)), float(np.interp(x, t, q)))


def mouths(mkv, meta, npz, off, a, b, ps, trails, base):
    """[a, b)초의 사람별 얼굴 화면 → [장, 사람, 224, 224, 3]"""
    pair, S = src_layout(mkv)
    pj = [DynamicProjector(load_lenses(meta), flat_dirs(0, 0, min(120, 1.4 * p["tall"]), 224, 224), stream_w=S, seam="feather") for p in ps]
    rot, at = rot_lookup(npz), follow(trails, ps, base)
    dec = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-hwaccel", "videotoolbox", "-ss", f"{a - off:.3f}", "-t", f"{b - a:.3f}", "-i", mkv, "-filter_complex", f"{pair},fps={FPS},{DEC_COLOR},format=bgr24[v]", "-map", "[v]", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, bufsize=10 ** 8)
    out, size = [], S * 2 * S * 3
    while len(buf := dec.stdout.read(size)) == size:
        t = a + len(out) / FPS; R = rot(t - off).T; im = np.frombuffer(buf, np.uint8).reshape(S, 2 * S, 3)
        out.append([j(im, R @ _view_basis(base(t) + g(t)[0], g(t)[1] - .2 * p["tall"])) for j, g, p in zip(pj, at, ps)])
    if dec.wait(): raise RuntimeError("얼굴 화면을 읽지 못함")
    return np.array(out)


def scores(films, wav):
    """사람별, 장별 말하는 점수. 클수록 소리와 입이 맞는다"""
    import python_speech_features, torch
    d = asd_dir(); sys.path.insert(0, d)
    from ASD import ASD, DEVICE
    s = ASD(); s.loadParameters(os.path.join(d, "weight", "pretrain_AVA_CVPR.model")); s.eval()
    mf = python_speech_features.mfcc(wav, 16000, numcep=13, winlen=.025, winstep=.01)
    n = min(len(mf) // 4, len(films)); out = np.zeros((films.shape[1], n))
    with torch.no_grad():
        for k in range(films.shape[1]):
            v = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[56:168, 56:168] for f in films[:n, k]])
            for w in (1, 2, 3, 4, 6):      # 짧게도 길게도 보고 평균낸다(원저자의 방식)
                got = []
                for i in range(0, n, w * FPS):
                    if n - i < 5: got.extend([got[-1] if got else 0.] * (n - i)); break
                    A, V = (torch.FloatTensor(x).unsqueeze(0).to(DEVICE) for x in (mf[i * 4:min(n, i + w * FPS) * 4], v[i:i + w * FPS]))
                    got.extend(s.lossAV.forward(s.model.forward_audio_visual_backend(s.model.forward_audio_frontend(A), s.model.forward_visual_frontend(V))))
                out[k] += np.array(got[:n]) / 5
    return out


def judge(say, S, a):
    """대사마다 말하는 사람(who, 후보 이름)과 얼마나 확실한지(sure, 2등과의 점수 차). 한 목소리로 이어진 대사는 함께 본다 → 대사별 점수"""
    span = [(max(0, int((x["a"] - a) * FPS)), max(int((x["a"] - a) * FPS) + 3, int((x["b"] - a) * FPS))) for x in say]
    one, out = [S[:, i:j].mean(1) if S[:, i:j].size else np.zeros(len(S)) for i, j in span], []
    for n, x in enumerate(say):
        i = j = n
        while x.get("voice") and i and say[i - 1].get("voice") == x["voice"]: i -= 1
        while x.get("voice") and j + 1 < len(say) and say[j + 1].get("voice") == x["voice"]: j += 1
        m = np.average(one[i:j + 1], axis=0, weights=[q - p for p, q in span[i:j + 1]]); top = int(m.argmax())
        x["who"], x["sure"] = str(top + 1), round(float(m[top] - np.sort(m)[-2]), 2) if len(m) > 1 else 9
        out.append(m)
    return out


def who(c, w, ps, base, d):
    """컷의 대사에 말한 사람을 적고 입 그림을 남긴다"""
    if not c.get("say") or not ps: return c
    a, b, box = c["a"], c["b"], os.path.dirname(w["pano"]); f = lambda x: os.path.join(box, "light" + x)
    films = mouths(f(".mkv"), f(".trailer"), f(".npz"), w["off"], a, b, ps, w["trails"], base)
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{a - w['off']:.3f}", "-t", f"{b - a:.3f}", "-i", f(".mkv"), "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    S = scores(films, np.frombuffer(raw, np.int16))
    rows = [(x, m, np.linspace(max(0, (x["a"] - a) * FPS), min((x["b"] - a) * FPS, len(films) - 1), 12).astype(int)) for x, m in zip(c["say"], judge(c["say"], S, a))]
    cv2.imwrite(os.path.join(d, f"mouth_{c['id']}.jpg"), strip(rows, films), [1, 88])
    c["shots"] = shots(c)
    return c


def _who(x):      # 컷 여러 개를 함께 돌릴 때 서로 자리를 다투지 않게
    import torch
    torch.set_num_threads(4); cv2.setNumThreads(2)
    return who(*x[:3], lambda t, b=np.array(x[3], float).T: float(np.interp(t, *b)), x[4])


def strip(rows, films, z=128):
    from PIL import Image, ImageDraw, ImageFont
    font, out = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", 18), []
    for x, m, ks in rows:
        n = films.shape[1]; im = np.zeros((26 + n * z, 60 + len(ks) * z, 3), np.uint8)
        for k in range(n): im[26 + k * z:26 + (k + 1) * z, 60:] = np.hstack([cv2.resize(films[i, k], (z, z)) for i in ks])
        im = Image.fromarray(im[..., ::-1]); dr = ImageDraw.Draw(im)
        dr.text((4, 2), f"{x['a']:.1f}-{x['b']:.1f}  {x['text']}", (255, 255, 255), font)
        for k in range(n): dr.text((4, 32 + k * z), f"[{k + 1}]\n{m[k]:+.1f}", (90, 255, 90) if str(k + 1) == x["who"] else (200, 200, 200), font)
        out.append(np.array(im)[..., ::-1])
    return np.vstack(out)


def shots(c):
    """대사와 말한 사람 → [[시작 초, 후보 이름]]. 맞장구와 말이 없는 동안은 앞 화면에 머문다"""
    turns = []
    for x in c.get("say", []):
        if turns and turns[-1][2] == x["who"]: turns[-1][1] = x["b"]
        else: turns.append([x["a"], x["b"], x["who"]])
    long = [t for t in turns if t[1] - t[0] >= SHORT] or turns[:1]
    out = []
    for s, _, w in long:
        if out and out[-1][1] == w: continue
        s = c["a"] if not out else round(max(out[-1][0], s - LEAD), 2)
        if out and s - out[-1][0] < SHORT: out[-1][1] = w
        else: out.append([s, w])
    return out


def expand(c):
    """shots가 있는 컷 → 화면마다 컷 하나씩. 파노라마(bake)와 기준 방향은 같은 것을 함께 쓴다"""
    s = c.get("shots")
    if not s: return [c]
    ends = [x[0] for x in s[1:]] + [c["b"]]
    say = lambda a, b: " ".join(x["text"] for x in c.get("say", []) if a <= (x["a"] + x["b"]) / 2 < b)
    return [{**{k: v for k, v in c.items() if k not in ("shots", "say", "view")}, "id": c["id"] if len(s) == 1 else f"{c['id']}_{i + 1}", "a": a, "b": b, "pick": str(p), "text": say(a, b)} for i, ((a, p), b) in enumerate(zip(s, ends))]
