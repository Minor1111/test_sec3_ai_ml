# scripts/f7_demo.py
#
# 최종 모델 데모: 영상을 재생하면서 "지금 이 순간 모델이 어떤 단어로 보는지" 를 화면에 띄움.
#   모델 = f3_train_all.py 가 공개 영상으로 학습한 최종 모델 (final_public_seed*.pth + final_public_config.json)
#   왼쪽  : 원본 영상 + 몸 관절(노랑) + 손 관절(초록)
#   오른쪽: 정답, 예측 단어와 6개 단어의 확률 막대 (시드 3개 모델의 확률 평균)
#           매 프레임, 그 프레임까지의 최근 30프레임(1초) 조각을 모델에 넣어 예측. 깜빡임을 줄이려고 최근 0.3초 평균.
#   정답  : 단어 클립은 그 단어, 단 손을 내리고 쉬는 구간(최근 1초 동안 손 올린 프레임 20% 미만)은 "쉬는 동작"
#           (f6/f3 평가 기준과 같음). 전체 촬영은 test_segments/word_map.json 기준.
#
# 실행 예 (scripts 폴더에서):
#   python f7_demo.py me_front                       # 평가용 전체 촬영(test_raw_takes)
#   python f7_demo.py test:good_A_front              # 평가 test12 클립 (test_clips)
#   python f7_demo.py dev:know_me_left               # 평가 dev35 클립 (clips)
#   python f7_demo.py cut:good_me_left               # 최종 테스트 30클립 (raw_takes/{사람}_{각도}_{단어}.mp4)
#   python f7_demo.py --eval-reel --save             # 최종 테스트 클립 20개를 이어 붙인 약 2분 데모 mp4
#   python f7_demo.py a b c --save --out demo.mp4    # 여러 개를 이어서 하나로 저장
#
# 키: space 일시정지/재생   d / s 한 프레임 앞/뒤   h 관절 보이기/숨기기   n 다음 영상   q / Esc 종료

import os
import sys
import json
import argparse
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from f2_baseline import CLASSES, CLASS_KO, ROOT
from f6_experiments import (body_sequence, with_hands, align_body, select_joints, hands_up, predict, IDLE_MAX_UP_RATIO,
                            hand_features,
                            OUT_DIR)
from f3_train_all import load_final_models
from f5_play import draw_overlay
from p2_create_dataset import SEQ_LENGTH

FINAL = os.path.join(ROOT, "data", "final")
FONT = "C:/Windows/Fonts/malgunbd.ttf" if os.path.exists("C:/Windows/Fonts/malgunbd.ttf") else "C:/Windows/Fonts/malgun.ttf"
BAR_COLORS = [(74, 111, 165), (23, 190, 207), (214, 39, 40), (255, 127, 14), (44, 160, 44), (140, 140, 140)]  # RGB
SMOOTH_S = 0.3
# 3D 패널: 모델에 들어가는 관절(후처리 + 손 + 몸 방향 정렬, 어깨너비 = 1)을 그대로 그림
BODY_BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
              (24, 26), (26, 28), (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32), (0, 11), (0, 12)]
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
BONES3D = BODY_BONES + [(33 + a, 33 + b) for a, b in HAND_BONES] + [(54 + a, 54 + b) for a, b in HAND_BONES]
TRAIL_S = 1.0
# --eval-reel: 최종 테스트 세트(직접 자른 30클립, f10_eval_cut.py) 중 정면 10개 + 옆모습 10개 (모두 학습에 안 쓴 영상)
#   정면은 단어마다 본인·A 둘 다, 옆모습은 단어마다 한 사람씩 left / right 번갈아
REEL = [f"cut:{w}_{p}_front" for w in ("know", "dontknow", "good", "dislike", "thanks") for p in ("me", "A")] + \
       ["cut:know_me_left", "cut:dontknow_A_left", "cut:good_me_left", "cut:dislike_A_left", "cut:thanks_me_left",
        "cut:know_A_right", "cut:dontknow_me_right", "cut:good_A_right", "cut:dislike_me_right", "cut:thanks_A_right"]
REEL_MAX_S = 10.0  # 정면 클립(동작 4회, 12~19초)은 앞 10초만 -> 전체 약 2분 15초
CUT_WORD = {"know": "know", "dontknow": "dontknow", "good": "like", "dislike": "dislike", "thanks": "thank you"}


def locate(spec):
    """이름 -> (영상 경로, 관절 폴더, 관절 하위 폴더 이름, 정답 class 또는 None(전체 촬영), 표시 이름)"""
    where, _, name = spec.rpartition(":")
    take = os.path.join(FINAL, "test_raw_takes", f"{name}.mp4")
    if not where and os.path.exists(take):
        return take, os.path.join(FINAL, "test_takes_keypoints"), name, None, name
    cls = name.split("_")[0]
    if where == "cut":       # 최종 테스트 세트: raw_takes/{사람}_{각도}_{단어}.mp4, 키포인트 eval_cut/orig
        _, person, angle = name.split("_")
        p = os.path.join(FINAL, "raw_takes", f"{person}_{angle}_{CUT_WORD[cls]}.mp4")
        if not os.path.exists(p):
            raise SystemExit(f"영상을 찾지 못함: {p}")
        return p, os.path.join(FINAL, "eval_cut", "orig"), cls, cls, f"test30 · {name}"
    places = {"test": ("test_clips", "test_keypoints"), "dev": ("clips", "keypoints")}
    for key in ([where] if where else ["test", "dev"]):
        clip_dir, kp = places[key]
        p = os.path.join(FINAL, clip_dir, cls, f"{name}.mp4")
        if os.path.exists(p):
            return p, os.path.join(FINAL, kp), cls, cls, f"{key}35 · {name}" if key == "dev" else f"test12 · {name}"
    raise SystemExit(f"영상을 찾지 못함: {spec} (test_raw_takes / test_clips / clips 에서 찾음)")


def take_truth(name, n_frames):
    """전체 촬영의 프레임별 정답: test_segments/word_map.json 의 단어 구간 = 그 단어,
    제외 구간(no_rest_seconds) = None(평가 제외), 나머지 = 쉬는 동작"""
    import f1_segment_takes as f1
    f1.use_test_dirs()
    tr = json.load(open(os.path.join(f1.TRACK_DIR, f"{name}_reps.json")))
    fps, reps = tr["fps"], tr["reps"]
    spans, _ = f1.word_spans(name, reps, fps, n_frames)
    truth = ["rest"] * n_frames
    wm = json.load(open(f1.WORD_MAP, encoding="utf-8"))[name]
    for a, b in wm.get("no_rest_seconds", []):
        for f in range(int(a * fps), min(n_frames, int(b * fps))):
            truth[f] = None
    for w, (a, b, _) in spans.items():
        for f in range(a, min(n_frames, b)):
            truth[f] = w
    return truth


def load_overlay(kp, sub, name, n_frames):
    d = np.load(os.path.join(kp, "raw_pose2d", sub, f"{name}.npz"))["data"]
    P2 = np.full((n_frames, 33, 2), np.nan)
    ok = d[:, 0] < n_frames
    P2[d[ok, 0].astype(int), d[ok, 1].astype(int)] = d[ok, 2:4]
    hands = {}
    for row in np.load(os.path.join(kp, "raw_hands", sub, f"{name}.npz"))["data"]:
        hands.setdefault(int(row[0]), {}).setdefault(int(row[1]), np.zeros((21, 2)))[int(row[2])] = row[9:11]
    return P2, hands


def predict_per_frame(c, models, kp, sub, name, n_frames, fps):
    """프레임마다 [최근 30프레임] 조각의 6개 단어 확률 (앞 29프레임은 NaN) + 그 조각이 대기 조각인지"""
    seq, frames = body_sequence(sub, name, c["pp"] == "pp", kp)     # 최종 모델과 같은 입력
    raw = seq if c["pp"] == "raw" else body_sequence(sub, name, False, kp)[0]
    if c["hands"]:
        seq = with_hands(seq, sub, name, frames, kp)
    if c["align"]:
        seq = align_body(seq)
    seq = select_joints(seq, c.get("upper", False))
    X = np.stack([seq[t - SEQ_LENGTH + 1:t + 1].reshape(SEQ_LENGTH, -1)
                  for t in range(SEQ_LENGTH - 1, len(seq))]).astype(np.float32)
    if c.get("handfeat"):
        X = hand_features(X)
    up = hands_up(raw).astype(float)
    idle = np.array([up[t - SEQ_LENGTH + 1:t + 1].mean() < IDLE_MAX_UP_RATIO for t in range(SEQ_LENGTH - 1, len(seq))])
    probs = predict(models, X)
    full = seq                                          # 3D 패널용 (모델 입력과 같은 좌표)
    k = max(1, int(SMOOTH_S * fps))
    smooth = np.stack([probs[max(0, i - k + 1):i + 1].mean(0) for i in range(len(probs))])
    out = np.full((n_frames, len(CLASSES)), np.nan)
    out_idle = np.zeros(n_frames, bool)
    idx = frames[SEQ_LENGTH - 1:]
    keep = idx < n_frames
    out[idx[keep]] = smooth[keep]
    out_idle[idx[keep]] = idle[keep]
    S3 = np.full((n_frames, seq.shape[1], 3), np.nan)
    ok = frames < n_frames
    S3[frames[ok]] = full[ok]
    return out, out_idle, S3


def panel(H, W, prob, truth, f, fps, title, fonts):
    font_big, font, font_small = fonts
    img = Image.new("RGB", (W, H), (28, 30, 34))
    d = ImageDraw.Draw(img)
    y = 16
    d.text((20, y), title, font=font_small, fill=(150, 170, 200)); y += 34
    d.text((20, y), f"{f / fps:5.1f} 초", font=font_small, fill=(170, 170, 170)); y += 40
    if truth == "excluded":
        d.text((20, y), "정답: (평가 제외 구간)", font=font, fill=(150, 150, 150)); y += 50
        truth = None
    elif truth is not None:
        d.text((20, y), f"정답: {CLASS_KO[CLASSES.index(truth)]}", font=font, fill=(200, 200, 200)); y += 50
    if prob is None or np.isnan(prob).any():
        d.text((20, y), "준비 중… (1초 필요)", font=font, fill=(200, 200, 200))
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    k = int(np.argmax(prob))
    ok = truth is None or CLASSES[k] == truth
    d.text((20, y), "예측", font=font_small, fill=(170, 170, 170)); y += 34
    d.text((20, y), CLASS_KO[k], font=font_big, fill=(255, 255, 255) if ok else (255, 120, 110)); y += 80
    d.text((20, y), f"{prob[k] * 100:.0f}%", font=font, fill=(200, 200, 200)); y += 60
    bw = W - 40
    for i, (ko, p) in enumerate(zip(CLASS_KO, prob)):
        d.text((20, y), ko, font=font_small, fill=(220, 220, 220))
        d.rectangle([20, y + 34, 20 + bw, y + 54], fill=(55, 58, 64))
        d.rectangle([20, y + 34, 20 + int(bw * p), y + 54], fill=BAR_COLORS[i])
        d.text((20 + bw - 60, y), f"{p * 100:3.0f}%", font=font_small, fill=(170, 170, 170))
        y += 68
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


class Clip:
    """영상 하나의 예측·관절·정답을 미리 계산해 두고 프레임을 그림"""
    def __init__(self, spec, c, models, height, max_s=None):
        self.video, kp, sub, truth, self.title = locate(spec)
        name = spec.rpartition(":")[2]
        cap = cv2.VideoCapture(self.video)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30
        cap.release()
        self.size = tuple(int(v) for v in np.load(os.path.join(kp, "raw_pose2d", sub, f"{name}.npz"))["size"])
        print(f"{spec}: {n} frames, {self.fps:.0f} fps — 예측 계산 중...", flush=True)
        self.probs, idle, self.S3 = predict_per_frame(c, models, kp, sub, name, n, self.fps)
        low = self.S3[:, 23:33, 1]                          # 바닥 높이: 엉덩이~발 중 가장 낮은 점의 중앙값
        self.floor = float(np.nanmedian(np.nanmin(low, axis=1))) if np.isfinite(low).any() else -3.0
        self.P2, self.hands = load_overlay(kp, sub, name, n)
        if truth is None:                                   # 전체 촬영: word_map 으로 프레임별 정답
            self.truth = [t if t else "excluded" for t in take_truth(name, n)]
        else:                                               # 단어 클립: 쉬는 구간은 쉬는 동작
            self.truth = ["rest" if (idle[f] and truth != "rest") else truth for f in range(n)]
        self.n = n if max_s is None else min(n, int(max_s * self.fps))
        s = height / self.size[1]
        self.vw, self.vh = int(self.size[0] * s), height
        valid = [(t, int(np.argmax(p))) for t, p in zip(self.truth[:self.n], self.probs[:self.n])
                 if t not in (None, "excluded") and not np.isnan(p).any()]
        self.frame_acc = np.mean([CLASSES[p] == t for t, p in valid]) if valid else float("nan")

    def render(self, f, frame, show, pw, fonts, w3=0):
        img = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        if show and f < len(self.P2):
            draw_overlay(img, self.P2[f], self.hands.get(f), True)
        img = cv2.resize(img, (self.vw, self.vh), interpolation=cv2.INTER_AREA)
        parts = [img]
        if w3:
            parts.append(panel3d(self, f, w3, fonts))
        parts.append(panel(self.vh, pw, self.probs[f], self.truth[f], f, self.fps, self.title, fonts))
        return np.hstack(parts)


def panel3d(cl, f, W, fonts):
    """모델 입력 관절을 천천히 도는 3D 시점으로 그림. 색 = 지금 예측 단어, 노란 선 = 최근 1초 손목 궤적"""
    _, font, font_small = fonts
    H = cl.vh
    img = np.full((H, W, 3), (34, 30, 28), np.uint8)
    t = f / cl.fps
    yaw, pitch = np.radians(25 + 20 * np.sin(2 * np.pi * t / 10)), np.radians(12)
    cy_, sy_, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    scale = W * 0.23
    ox, oy = W / 2, H * 0.30

    def proj(P):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]
        x1, z1 = x * cy_ + z * sy_, -x * sy_ + z * cy_
        y1 = y * cp - z1 * sp
        return np.stack([ox + x1 * scale, oy - y1 * scale], -1)

    g = np.arange(-2.0, 2.01, 0.5)                              # 바닥 격자
    for a in g:
        for P in (np.array([[a, cl.floor, -2.0], [a, cl.floor, 2.0]]), np.array([[-2.0, cl.floor, a], [2.0, cl.floor, a]])):
            q = proj(P).astype(int)
            cv2.line(img, tuple(q[0]), tuple(q[1]), (70, 64, 60), 1, cv2.LINE_AA)
    P = cl.S3[min(f, len(cl.S3) - 1)]
    prob = cl.probs[min(f, len(cl.probs) - 1)]
    if np.isfinite(P).all():
        k = None if np.isnan(prob).any() else int(np.argmax(prob))
        col = (200, 200, 200) if k is None else tuple(int(v) for v in BAR_COLORS[k][::-1])
        a = max(0, f - int(TRAIL_S * cl.fps))
        for j in (15, 16):                                      # 손목 궤적
            tr = cl.S3[a:f + 1, j]
            tr = proj(tr[np.isfinite(tr).all(1)]).astype(int)
            for i in range(1, len(tr)):
                w = i / len(tr)
                cv2.line(img, tuple(tr[i - 1]), tuple(tr[i]), (int(40 + 20 * w), int(150 + 70 * w), int(170 + 85 * w)), 2, cv2.LINE_AA)
        q = proj(P).astype(int)
        for a_, b_ in BONES3D:
            if a_ < len(q) and b_ < len(q):
                cv2.line(img, tuple(q[a_]), tuple(q[b_]), col, 2 if a_ < 33 else 1, cv2.LINE_AA)
        for j in list(range(11, 17)) + [0, 23, 24]:
            cv2.circle(img, tuple(q[j]), 4, (245, 245, 245), -1, cv2.LINE_AA)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    d.text((16, 16), "3D 관절", font=font, fill=(235, 235, 235))
    d.text((16, 16 + int(H * 0.05)), "모델 입력 (몸 방향 정렬)", font=font_small, fill=(150, 160, 175))
    d.text((16, H - int(H * 0.09)), "노란 선: 최근 1초 손목 궤적", font=font_small, fill=(240, 210, 90))
    d.text((16, H - int(H * 0.05)), "뼈대 색: 지금 예측한 단어", font=font_small, fill=(170, 170, 170))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def fit(img, W):
    """너비가 다른 영상(가로/세로)을 같은 크기 화면에 놓기: 오른쪽을 어둡게 채움"""
    if img.shape[1] >= W:
        return img[:, :W]
    return np.hstack([img, np.full((img.shape[0], W - img.shape[1], 3), 20, np.uint8)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="영상 이름 (예: me_front, test:good_A_front, dev:know_me_left)")
    ap.add_argument("--eval-reel", action="store_true", help="평가 클립 12개를 이어 붙인 데모")
    ap.add_argument("--save", action="store_true", help="재생하지 않고 mp4 로 저장")
    ap.add_argument("--out", default=None, help="저장 파일 이름 (data/final/results/public/ 아래)")
    ap.add_argument("--height", type=int, default=720, help="화면 높이 (px)")
    ap.add_argument("--no-3d", action="store_true", help="가운데 3D 관절 패널 빼기")
    args = ap.parse_args()
    specs = REEL if args.eval_reel else (args.names or ["me_front"])

    c, models = load_final_models()
    print(f"최종 모델: {c['name']} ({c['desc']})")
    clips = [Clip(s, c, models, args.height, REEL_MAX_S if args.eval_reel and s.endswith("_front") else None)
             for s in specs]
    pw = max(380, int(args.height * 0.5))
    w3 = 0 if args.no_3d else int(args.height * 0.62)
    W = max(cl.vw for cl in clips) + w3 + pw
    fonts = (ImageFont.truetype(FONT, int(args.height * 0.07)), ImageFont.truetype(FONT, int(args.height * 0.036)),
             ImageFont.truetype(FONT, int(args.height * 0.026)))
    total = sum(cl.n / cl.fps for cl in clips)
    print(f"총 길이 {total:.1f}초 | 프레임 정답률: " +
          ", ".join(f"{cl.title.split(' · ')[-1]} {cl.frame_acc*100:.0f}%" for cl in clips))

    if args.save:
        out_name = args.out or ("demo_eval_reel.mp4" if args.eval_reel else f"demo_{'_'.join(s.replace(':', '-') for s in specs)}.mp4")
        os.makedirs(OUT_DIR, exist_ok=True)
        out = os.path.join(OUT_DIR, out_name)
        fps = clips[0].fps
        writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, args.height))
        for cl in clips:
            cap = cv2.VideoCapture(cl.video)
            for f in range(cl.n):
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(fit(cl.render(f, frame, True, pw, fonts, w3), W))
            cap.release()
        writer.release()
        print(f"saved {out} ({total:.1f}초)")
        return

    win = "demo"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    ci, quit_ = 0, False
    while not quit_:
        cl = clips[ci % len(clips)]
        cap = cv2.VideoCapture(cl.video)
        f, paused, show, frame = 0, False, True, None
        while True:
            if frame is None or not paused:
                ok, frame = cap.read()
                if not ok or f >= cl.n:
                    break
            cv2.imshow(win, fit(cl.render(f, frame, show, pw, fonts, w3), W))
            key = cv2.waitKey(0 if paused else max(1, int(1000 / cl.fps))) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                quit_ = True
                break
            if key == ord("n"):
                break
            if key == ord(" "):
                paused = not paused
            elif key == ord("h"):
                show = not show
            elif key in (ord("d"), ord("s")):
                paused = True
                f = min(cl.n - 1, f + 1) if key == ord("d") else max(0, f - 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, frame = cap.read()
                continue
            if not paused:
                f += 1
        cap.release()
        ci += 1
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
