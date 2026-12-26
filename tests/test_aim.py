"""360 각도 편집(aim.py)에서 영상 없이 확인할 수 있는 것"""
import json, math, os, sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multicam360 import aim
from multicam360.engine import equirect_dirs, flat_dirs


def where(p, view):
    """(yaw, pitch)가 화면의 어디에 보이는지. 너비와 높이를 1로"""
    y, x = math.radians(p["pitch"]), math.radians(p["yaw"])
    d = np.array([math.cos(y) * math.sin(x), -math.sin(y), math.cos(y) * math.cos(x)]) @ aim._view_basis(view[0], view[1])
    f = .5 / math.tan(math.radians(view[2] / 2))
    return .5 + f * d[0] / d[2], .5 + f * d[1] / d[2] * 16 / 9


def person(yaw, pitch=5, tall=12, on=1.0): return {"yaw": yaw, "pitch": pitch, "tall": tall, "on": on}


def test_light_name():
    assert aim.light("nas:/v/x6/VID_20261024_015734_00_004.insv") == "nas:/v/x6/LRV_20261024_015734_01_004.lrv"


def test_look_is_the_same_picture_as_the_renderer():
    eq = ((equirect_dirs(1024) + 1) * 127).astype(np.uint8)      # 색이 곧 방향인 파노라마
    got, want = aim.look(eq, 50, 20, 70, 160, 90), (flat_dirs(50, 20, 70, 160, 90) + 1) * 127
    assert np.abs(got - want).mean() < 1.5


def test_single_leaves_headroom_and_faces_the_other():
    ps = [person(-60), person(30)]
    c = {x["name"]: x["view"] for x in aim.cams(ps)}
    x, y = where(ps[0], c["1"]); assert .36 < x < .46 and .38 < y < .46      # 옆 사람이 오른쪽에 있으니 왼쪽에 서고 오른쪽을 비운다
    x, y = where(ps[1], c["2"]); assert .54 < x < .64 and .38 < y < .46
    assert "1+2" not in c and c["넓게"][2] > 100      # 90도 떨어진 두 사람은 한 화면에 억지로 넣지 않는다


def test_low_camera_keeps_the_head_in_frame():      # 가슴 높이로 든 카메라. 예전에는 위로 35도까지만 봐서 머리가 잘렸다
    p = person(170, pitch=52, tall=16); v = aim.cams([p])[0]["view"]
    x, y = where(p, v); assert .3 < x < .7 and .3 < y < .5


@pytest.mark.parametrize("tint", [(1, 1, 1), (.02, .02, 1)])      # 흰 조명, 붉은 조명
def test_faces_above_are_found_once(tint):
    from multicam360.track import _detect_all, _view_basis
    eq = np.zeros((512, 1024, 3), np.uint8); d = equirect_dirs(1024).reshape(512, 1024, 3)
    for y, p in ((20, 50), (-100, 5)): eq[d @ (_view_basis(y, p) @ np.array([0, 0, 1.])) > math.cos(math.radians(6))] = np.array(tint) * 255

    class Kit:      # 밝은 동그라미를 얼굴로 여긴다
        def detect(self, v):
            _, _, st, _ = cv2.connectedComponentsWithStats((v.max(2) > 128).astype(np.uint8))
            return [(x, y, x + w, y + h, .9, np.zeros(15)) for x, y, w, h, n in st[1:] if n > 300]
    f = 480 / math.tan(math.radians(50)); kit = Kit()
    got = sorted((round(o[0] / 5) * 5, round(o[1] / 5) * 5) for o in _detect_all(kit, eq, f, size=True, pitches=(0, 42)))
    assert got == [(-100, 5), (20, 50)]


def test_neighbour_face_is_not_cut_by_the_edge():
    ps = [person(-12, tall=16), person(23, tall=9)]
    c = {x["name"]: x["view"] for x in aim.cams(ps)}
    x, _ = where(ps[0], c["2"]); half = .5 / math.tan(math.radians(c["2"][2] / 2)) * math.radians(16) * .5
    assert x < -half * .8 or x > half                  # 다 보이거나 다 안 보이거나
    assert .3 <= where(ps[1], c["2"])[0] <= .7
    a, b = where(ps[0], c["1+2"])[0], where(ps[1], c["1+2"])[0]; assert .1 < a < b < .9


def test_two_shot_skips_someone_between():
    names = [x["name"] for x in aim.cams([person(-30), person(0), person(30)])]
    assert "1+2" in names and "2+3" in names and "1+3" not in names


def test_lead_follows_the_walker_not_the_crowd():      # 뒤쪽 경계를 넘어 100도를 걸어간 사람. 중간에 세 번 놓치고, 작은 얼굴이 곁을 지난다
    me = [(t * .4, aim.turn(130 + t * 3.4), 8, 20) for t in range(30) if t not in (9, 10, 20)]
    one = aim.lead(me + [(t * .4, 170, 5, 7) for t in range(30)]); assert one == me
    base = aim.lead_base(one)
    assert aim.held([one], lambda t: 0) < .5 and aim.held([one], aim.base_fn(base)) == 1
    assert aim.lead([]) == []


def test_mover_is_one_person_and_keeps_the_mouth():      # 앉은 사람 곁에서 한 사람이 자리를 옮긴다
    from multicam360 import talk
    me = [(t, 0 if t < 6 else 40, 5, 20) for t in range(10)]; other = [(t, -90, 5, 20) for t in range(10)]
    trs = [me, other]; seen = [tuple(f) for f in me + other]
    ps = aim.people(seen, range(10), {f: i for i, tr in enumerate(trs) for f in tr}, seen)
    assert sorted(round(p["yaw"]) for p in ps) == [-90, 0] and len(aim.people(seen, range(10))) == 3
    k = [round(p["yaw"]) for p in ps].index(0); assert talk.follow(trs, ps, lambda t: 0)[k](9) == (40, 5)


def test_flickering_big_blob_does_not_push_out_a_small_face():      # 차 손잡이를 쥔 주먹(크지만 3할만)이 뒷자리 얼굴을 밀어냈었다
    seen = [(t, y, 5, h) for y, h in ((-150, 22), (-40, 22), (110, 14), (-86, 8)) for t in range(20)] + [(t, 20, 41, 31) for t in range(7)]
    assert sorted(round(p["yaw"]) for p in aim.people(seen, range(20))) == [-150, -86, -40, 110]


def test_people_across_the_back_seam():
    seen = [(t, 179 if t % 2 else -179, 5, 12) for t in range(10)] + [(0, 60, 5, 12)]
    ps = aim.people(seen, range(10)); assert len(ps) == 1 and abs(abs(ps[0]["yaw"]) - 180) < 2 and ps[0]["on"] == 1


def test_base_stays_with_the_camera_holder_after_the_face_is_lost():      # 카메라를 든 사람은 카메라가 돌면 같이 돈다. 얼굴을 놓친 뒤에도
    cam = [[t * .2, t * 2.] for t in range(100)]
    one = [(t * .4, aim.turn(40 + t * 4.), 5, 20) for t in range(25)]      # 0-9.6초만 보였다. 카메라보다 늘 40도 옆
    base = aim.base_fn(aim.lead_base(one, cam)); assert abs(base(15) - 190) < 6
    walker = [(t * .4, 40 + 6 * math.sin(t), 5, 20) for t in range(25)]      # 카메라만 돌고 사람은 제자리. 마지막에 본 쪽에 머문다
    assert abs(aim.base_fn(aim.lead_base(walker, cam))(15) - 40) < 8 and aim.lead_base(one) == aim.lead_base(one, None)


def test_close_or_moving_face_gets_a_wider_view():
    v = lambda **k: aim.cams([{**person(0, tall=8), "seen": set(), **k}])[0]["view"]
    assert v()[2] < 60 and 85 < v(big=30)[2] <= 110      # 잠깐 코앞까지 다가온 얼굴은 그때도 화면에 들어가게
    wide = v(sway=[-25, 25]); assert v()[2] + 15 < wide[2] and 8 / (wide[2] * 9 / 16) > .14      # 움직이는 폭만큼 넓히되 얼굴이 콩알이 되지는 않게
    far = v(sway=[0, 30]); x, _ = where(person(15), far); assert abs(x - .5) < .05      # 한쪽으로만 움직이면 그 가운데를 본다


def test_cover_hands_over_while_the_face_is_gone():
    ts = [round(t * .4, 1) for t in range(50)]      # 20초
    ps = [{**person(0), "seen": {t for t in ts if t < 12}}, {**person(60), "seen": set(ts)}]
    c = {"id": "x", "a": 0, "b": 20, "cams": aim.cams(ps)}
    said = aim.cover(c, ps, ts); assert len(said) == 1 and c["shots"] == [[0, "1"], [12.0, "2"]]      # 끝에서 8초 동안 안 보인다. 보이는 사람에게
    ps[1]["seen"] = set(); c.pop("shots"); aim.cover(c, ps, ts); assert c["shots"] == [[0, "1"], [12.0, "넓게"]]
    ps[0]["seen"] = {t for t in ts if not 5 < t < 9}; c.pop("shots"); assert aim.cover(c, ps, ts) == [] and "shots" not in c      # 가운데서 놓친 것은 그대로
    ps[0]["seen"] = {t for t in ts if t > 6}; c["shots"] = [[0, "1"], [10, "넓게"]]; aim.cover(c, ps, ts); assert c["shots"] == [[0, "넓게"], [6.0, "1"], [10, "넓게"]]


def test_steady_base_wins():
    assert aim.spread([10, 11, 9, 100, 101]) < aim.spread([10, 40, 70, 100, 130])


def test_no_face_still_gives_a_view():
    c = {"cams": aim.cams([])}; assert [x["name"] for x in c["cams"]] [0] == "넓게"


def test_view_of():
    c = {"cams": [{"name": "1", "view": [1, 2, 60]}, {"name": "1+2", "view": [3, 4, 80]}], "view": [1, 2, 60]}
    assert aim.view_of(c) == [1, 2, 60] and aim.view_of({**c, "pick": "1+2"}) == [3, 4, 80]


def test_again_follows_the_user(tmp_path):
    job = {"cuts": [{"id": "A", "src": "nas:/x/VID_1_2_00_004.insv", "a": 100, "b": 110, "base": [[95, 0]], "by": "자리", "cams": [], "bake": {"path": "p", "f0": 1, "f1": 9}, "view": [0, 0, 60]}, {"id": "B", "src": "nas:/x/VID_1_2_00_004.insv", "a": 200, "b": 210, "ref": 95.0, "base": [[195, 7]], "by": "카메라", "cams": [], "view": [0, 0, 60]}]}
    g = lambda s, d, v: {"k": "360_1_2_00_004", "src0": s, "d": d, "t": 0, "id": "x", "who": "", "view": v}
    spec = tmp_path / "s.json"; spec.write_text(json.dumps({"questions": [{"seg": [g(198, 3, [9, 0, 50]), {"k": "보통", "src0": 0, "d": 1}, g(99, 5, [0, 0, 60]), g(104, 6, [5, 5, 70])]}]}))
    cuts = aim.again(job, spec)["cuts"]
    assert [(c["a"], c["b"], c["view"], c["base"][0][1]) for c in cuts] == [(198, 201, [9, 0, 50], 7), (99, 104, [0, 0, 60], 0), (104, 110, [5, 5, 70], 0)]
    assert cuts[0]["ref"] == 95.0
    assert len({c["id"] for c in cuts}) == 3 and [c.get("bake", {}).get("path") for c in cuts] == [None, "p", "p"]


def test_sound_starting_first_adds_no_frame(tmp_path):
    """소리가 영상보다 20ms 먼저 시작하는 구간. ffmpeg의 기본값은 첫 장을 한 번 더 넣어 자세와 한 장씩 밀린다"""
    import subprocess
    from multicam360.track import frame_motion
    p = str(tmp_path / "a.mkv")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-itsoffset", "0.02", "-f", "lavfi", "-i", "testsrc=s=320x320:r=30000/1001:d=1", "-f", "lavfi", "-i", "sine=d=1", "-map", "0", "-map", "1", "-c:v", "libx264", "-bf", "0", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", p], check=True)
    assert len(frame_motion(p, None, None)) == 29


def test_note_keeps_every_frame(tmp_path):
    """미리보기의 장수와 순서가 컷과 똑같다. 밝기가 프레임 번호인 파노라마로 확인한다"""
    import subprocess
    pano = str(tmp_path / "p.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=black:s=1024x512:r=30000/1001:d=2,geq=lum='30+3*N':cb=128:cr=128,format=yuv420p", "-f", "lavfi", "-i", "sine=d=2", "-c:v", "libx264", "-qp", "4", "-c:a", "aac", pano], check=True)
    cut = lambda i, a, b: {"id": i, "src": "nas:/x/VID_1_2_00_004.insv", "a": a / aim.F, "b": b / aim.F, "cams": [], "view": [10, 0, 60], "bake": {"path": pano, "f0": 1000, "f1": 1059}}
    spec = json.load(open(aim.note({"cuts": [cut("A", 1010, 1031), cut("B", 1030, 1058), cut("C", 1007, 1020)]}, str(tmp_path / "j.json"), str(tmp_path))))
    def light(p):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-vf", "scale=8:8,format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(-1, 64).mean(1)
    old, new = light(pano), light(str(tmp_path / "j.note.mp4"))
    assert len(old) == 60 and min(np.diff(old)) > 2
    off = np.abs(new - old[[*range(10, 31), *range(30, 58), *range(7, 20)]])      # 한 장 밀리면 모두 3 이상 벌어진다. 압축기에 따라 한두 장은 2까지 다르다
    assert off.max() < 2.5 and off.mean() < .5
    assert round(spec["questions"][0]["dur"] * aim.F) == 62


def test_ref_keeps_one_zero_across_ranges(tmp_path, monkeypatch):
    """같은 파일의 훑기, 굽기, 최종본은 시작 순간이 다르다. 기준 시각(ref)을 주면 같은 프레임의 방향이 셋 다 같아야 한다"""
    from multicam360 import track
    from multicam360.stabilize import IMU_TO_CAM
    M, t = IMU_TO_CAM["Insta360 X6"], np.arange(0, 60, .005)
    gyr = np.stack([4 * np.sin(t), 25 * np.sin(t / 5), 6 * np.cos(t * .7)], 1) * (t > 2)[:, None]      # 앞 2초는 가만히(바이어스 재는 구간)
    monkeypatch.setattr(track, "read_imu", lambda m: {"t": t, "gyr": gyr @ M, "acc": np.tile([0, -1.0, 0], (len(t), 1)) @ M})
    monkeypatch.setattr(track.subprocess, "check_output", lambda *a, **k: b"60")
    monkeypatch.setattr(track, "frame_motion", lambda *a, **k: np.zeros(59))
    def pose(f0, ref):
        track.build_imu("x", "x", str(tmp_path / "a.npz"), start=f0 / aim.F, ref=ref); return np.load(tmp_path / "a.npz")["R"]
    yaw = lambda A, B: abs(math.degrees(math.atan2((D := A @ B.T)[0, 2], D[2, 2])))
    a, b = pose(900, 10.0), pose(930, 10.0)
    assert len(a) == 60 and max(yaw(a[30 + i], b[i]) for i in range(30)) < .05
    assert yaw(pose(900, None)[30], pose(930, None)[0]) > 3      # 기준이 없으면 실제로 이만큼 어긋난다


def test_four_sides_when_faces_are_missing():
    """얼굴이 없거나 한 사람뿐이면 네 방향도 후보로 준다. 두 사람 이상이면 후보를 늘리지 않는다"""
    p = lambda y: {"yaw": y, "pitch": 0, "tall": 14, "on": 1}
    names = lambda ps: [c["name"] for c in aim.cams(ps)]
    assert names([]) == ["넓게", "앞", "오른쪽", "뒤", "왼쪽"] and names([p(0)]) == ["1", "넓게", "앞", "오른쪽", "뒤", "왼쪽"]
    assert names([p(0), p(50)])[-1] == "넓게"


def tok(x, a, b, who): return {"text": x, "start_ms": a * 1000, "end_ms": b * 1000, "speaker": who}


def test_lines_split_by_voice_and_sentence():
    from multicam360 import talk
    t = [tok(" 가", 0, .3, "1"), tok("요.", .3, .6, "1"), tok(" 네", .7, 1.1, "1"), tok("?", 5, 5.1, "1"), tok(" 어", 1.2, 1.6, "2"), tok(" 왜", 3, 3.4, "2")]
    got = talk.lines(t, 100, 100, 110)
    assert [(x["a"], x["b"], x["text"], x["voice"]) for x in got] == [(100, 100.6, "가요.", "1"), (100.7, 101.1, "네?", "1"), (101.2, 101.6, "어", "2"), (103, 103.4, "왜", "2")]      # 늦게 찍힌 물음표는 시각을 늘리지 않는다
    assert [x["text"] for x in talk.lines(t, 100, 102, 110)] == ["왜"]


def test_judge_pools_one_voice_in_a_row():
    from multicam360 import talk
    S = np.full((2, 100), -2.); S[0, 0:10] = 0; S[1, 10:50] = 0; S[0, 60:100] = 0      # 처음 0.4초만 1번 점수가 높고 나머지는 2번
    say = [{"a": 0, "b": .4, "voice": "1"}, {"a": .4, "b": 2, "voice": "1"}, {"a": 2.4, "b": 4, "voice": "2"}]
    talk.judge(say, S, 0); assert [x["who"] for x in say] == ["2", "2", "1"] and all(x["sure"] > 0 for x in say)


def test_shots_follow_the_speaker():
    from multicam360 import talk
    x = lambda a, b, w: {"a": a, "b": b, "who": w, "text": f"t{a}"}
    c = {"id": "차", "a": 10, "b": 30, "view": [0, 0, 60], "bake": {"path": "p"}, "say": [x(11, 14, "1"), x(14.5, 15, "2"), x(15.5, 18, "1"), x(20, 24, "2"), x(24, 26, "3")]}
    c["shots"] = talk.shots(c); assert c["shots"] == [[10, "1"], [19.8, "2"], [23.8, "3"]]      # 0.5초 맞장구에는 넘기지 않는다
    s = talk.expand(c)
    assert [(q["id"], q["a"], q["b"], q["pick"]) for q in s] == [("차_1", 10, 19.8, "1"), ("차_2", 19.8, 23.8, "2"), ("차_3", 23.8, 30, "3")]
    assert s[1]["text"] == "t20" and all(q["bake"] == {"path": "p"} and "view" not in q and "shots" not in q for q in s)
    assert talk.expand({"id": "x", "a": 0, "b": 1}) == [{"id": "x", "a": 0, "b": 1}]


def test_follow_bridges_missing_faces():
    from multicam360 import talk
    at = talk.follow([[(0, 179, 5, 10), (1, 179, 5, 10), (3, -177, 5, 10), (4, -177, 5, 10)], [(2, 60, 5, 10)]], [person(180)], lambda t: 0)[0]
    assert 179 <= at(2)[0] <= 183      # 뒤쪽 경계를 넘어도 한 바퀴 돌지 않고, 옆 사람 얼굴은 섞지 않는다


def test_flow_is_reused_between_frames():
    """파노라마 미리보기의 이음새 플로우는 몇 장에 한 번만 재고, 고리의 끝 열을 이어 붙인다"""
    from multicam360 import engine
    pj = engine.DynamicProjector.__new__(engine.DynamicProjector); pj.early = True
    class Strip:
        W, n = 360, 0
        def update(self, pair, cols, trust=True, steps=1): self.n += 1; return np.full((4, len(cols), 2), self.n, np.float32), None
        def near(self, F, cols): self.G = F[0, :, 1] / 2
        def spread(self): return self.G
    pj.strip = Strip(); got = [pj.flow(None)[0][0, 0, 0] for _ in range(2 * engine.FLOW_EVERY)]
    F, G = pj.flow(None)
    assert got == [1] * engine.FLOW_EVERY + [2] * engine.FLOW_EVERY and F.shape == (4, 361, 2) and G.shape == (360,) and G[0] == 1.5


def test_render_cache_key_includes_version(tmp_path):
    """엔진 판 번호(RENDER_VER)와 튜닝 설정이 캐시 키에 들어가 옛 캐시를 오적중하지 않는다"""
    assert aim.RENDER_VER >= 2
    assert aim._render_sig("bake", 16) != aim._render_sig("bake", 8)
    assert aim._render_sig("flat", 16) != aim._render_sig("bake", 16)


def test_again_picks_right_parent_when_handles_overlap(tmp_path):
    """같은 원본의 인접 컷 A[10,15]·B[15,20]은 앞뒤 3초 여유가 겹친다. B를 [15,18]로 잘라도 A가 아니라 B의 base를 집어야 한다"""
    f = aim.F
    job = {"cuts": [
        {"id": "A", "src": "nas:/x/VID_1_2_00_004.insv", "a": 10, "b": 15, "ref": 0.0, "base": [[7, 0], [18, 0]], "cams": [], "bake": {"path": "a.mp4", "f0": round(7 * f), "f1": round(18 * f)}},
        {"id": "B", "src": "nas:/x/VID_1_2_00_004.insv", "a": 15, "b": 20, "ref": 10.0, "base": [[12, 90], [23, 90]], "cams": [], "bake": {"path": "b.mp4", "f0": round(12 * f), "f1": round(23 * f)}},
    ]}
    # 구 spec(cut 필드 없음·id도 다름)에서도 겹침이 큰 B를 고른다
    spec = tmp_path / "legacy.json"
    spec.write_text(json.dumps({"questions": [{"seg": [{"k": "360_1_2_00_004", "src0": 15.0, "d": 3.0, "id": "other", "view": [5, 0, 70]}]}]}))
    cuts = aim.again(job, spec)["cuts"]
    assert cuts[0]["base"][0][1] == 90 and cuts[0]["bake"]["path"] == "b.mp4"
    # cut 필드가 있으면 여유 구간으로 밀려도 지정 부모를 고르고, ID 앞에 순번을 붙이지 않는다
    spec2 = tmp_path / "with_cut.json"
    spec2.write_text(json.dumps({"questions": [{"seg": [
        {"k": "360_1_2_00_004", "src0": 13.0, "d": 2.0, "id": "B_1", "cut": "B", "view": [1, 0, 70]},
        {"k": "360_1_2_00_004", "src0": 10.0, "d": 4.0, "id": "A", "cut": "A", "view": [2, 0, 70]},
    ]}]}))
    cuts2 = aim.again(job, spec2)["cuts"]
    assert [c["id"] for c in cuts2] == ["B_1", "A"]
    assert [c["base"][0][1] for c in cuts2] == [90, 0]
    # bake 범위를 넘어가면 명시적 오류
    bad = tmp_path / "oob.json"
    bad.write_text(json.dumps({"questions": [{"seg": [{"k": "360_1_2_00_004", "src0": 24.0, "d": 2.0, "id": "B", "view": [0, 0, 70]}]}]}))
    with pytest.raises(ValueError):
        aim.again(job, bad)


def test_note_handles_zero_offset_and_wraps_yaw(tmp_path):
    """a == f0(0초 시작)이어도 음수 -ss가 나지 않고, 180도 밖 yaw도 v360에 맞게 접히며 부모 cut id가 seg에 남는다"""
    import subprocess
    pano = str(tmp_path / "p.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=black:s=512x256:r=30000/1001:d=1,format=yuv420p", "-f", "lavfi", "-i", "sine=d=1", "-c:v", "libx264", "-qp", "4", "-c:a", "aac", pano], check=True)
    c = {"id": "start0", "src": "nas:/x/VID_1_2_00_004.insv", "a": 0.0, "b": 15 / aim.F, "cams": [], "view": [190, 0, 70], "bake": {"path": pano, "f0": 0, "f1": 30}}
    spec = json.load(open(aim.note({"cuts": [c]}, str(tmp_path / "j.json"), str(tmp_path))))
    seg = spec["questions"][0]["seg"][0]
    assert seg["cut"] == "start0" and seg["view"][0] == -170


def test_steer():
    assert aim.steer(None)(5) == aim.steer([])(5) == (0, 0, 0)
    w = aim.steer([[10, 0, 0], [20, 30, -4]])
    assert w(0) == (0, 0, 0) and w(15) == (15, -2, 0) and w(99) == (30, -4, 0)      # 적힌 곳 밖은 끝의 값 그대로
    z = aim.steer([[10, 0, 0], [20, 30, -4, -40], [30, 30, -4]])      # 화각이 있는 점과 없는 점이 섞여 온다. 없으면 0
    assert z(10) == (0, 0, 0) and z(15) == (15, -2, -20) and z(25) == (30, -4, -20) and z(40) == (30, -4, 0)
    assert aim.wide(90, -80) == 30 and aim.wide(90, 50) == 120 and aim.wide(90, -20) == 70


def test_glide_leaves_and_arrives_slowly():
    g = aim.glide([170, 0, 90], [-150, 10, 60], 100, 160)
    assert g[0] == [100, 0, 0, 0] and g[-1] == [160, 40, 10, -30]      # 170에서 -150은 뒤로 40도 도는 쪽이 가깝다
    yaw = [x[1] for x in g]
    assert all(q >= p for p, q in zip(yaw, yaw[1:])) and yaw[1] - yaw[0] < yaw[7] - yaw[6] > yaw[-1] - yaw[-2]
    w = aim.steer(g)
    assert w(90) == (0, 0, 0) and w(200) == (40, 10, -30) and abs(w(130)[0] - 20) < .01


def test_note_and_final_follow_the_path(tmp_path, monkeypatch):
    """앱의 따라가기가 미리보기와 최종본에 같은 각도로 들어간다. 밝기가 가로 방향인 파노라마의 가운데를 잰다"""
    import subprocess
    pano, f = str(tmp_path / "p.mp4"), aim.F
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=black:s=1024x512:r=30000/1001:d=1,geq=lum='20+200*X/W':cb='100+50*X/W':cr=128,format=yuv420p", "-f", "lavfi", "-i", "sine=d=1", "-c:v", "libx264", "-qp", "4", "-c:a", "aac", pano], check=True)
    way = [[1002, 0, 0], [1012, 50, 0]]
    c = {"id": "A", "src": "nas:/x/VID_1_2_00_004.insv", "a": 1002 / f, "b": 1022 / f, "ref": 0, "base": [[0, 0], [99, 0]], "cams": [], "view": [-20, 0, 60], "follow": way, "bake": {"path": pano, "f0": 1000, "f1": 1029}}
    job = {"cuts": [c, {**{k: v for k, v in c.items() if k != "follow"}, "id": "B"}]}
    p = aim.note(job, str(tmp_path / "j.json"), str(tmp_path)); seg = json.load(open(p))["questions"][0]["seg"]
    assert [g.get("follow") for g in seg] == [way, None]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "j.note.mp4"), "-vf", "crop=16:16,format=yuv420p", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    raw = np.frombuffer(raw, np.uint8).reshape(-1, 384); assert len(raw) == 40
    want = np.array([-20 + min(5 * i, 50) for i in range(20)] + [-20] * 20) / 360 + .5
    assert np.abs(raw[:, :256].mean(1) - 20 - 200 * want).max() < 2 and np.abs(raw[:, 256:320].mean(1) - 100 - 50 * want).max() < 4      # 압축기가 옅은 색은 몇 장씩 그대로 둔다
    back = aim.again(job, p)["cuts"]
    assert [x.get("follow") for x in back] == [way, None]

    seen = []
    class Stop(Exception): pass
    def fake(mkv, outs, *a, **k): seen.append(outs[0][3]); raise Stop
    for n, v in {"grab": lambda *a: ("m.mkv", 994), "src_layout": lambda m: (0, 64), "load_lenses": lambda p: None, "DynamicProjector": lambda *a, **k: None, "rot_lookup": lambda p: None, "render_dynamic": fake}.items(): monkeypatch.setattr(aim, n, v)
    for x in back:
        with pytest.raises(Stop): aim.render(x, str(tmp_path), "flat", 640)
    aims = lambda fn, k: math.degrees(math.atan2(*(fn((k - 994) / f) @ np.array([0, 0, 1.]))[[0, 2]]))
    assert [round(aims(seen[0], k)) for k in (1002, 1007, 1012, 1021)] == [-20, 5, 30, 30] and round(aims(seen[1], 1012)) == -20
