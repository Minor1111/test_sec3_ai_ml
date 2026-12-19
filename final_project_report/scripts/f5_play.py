# scripts/f5_play.py
#
# 추출한 키포인트를 영상 위에 겹쳐서 "움직이는 모습"으로 재생하는 뷰어.
#   왼쪽  : 원본 영상 + 몸 관절 33개(노랑) + 손 관절 21개(초록)  (raw_pose2d, raw_hands 의 화면 좌표)
#   오른쪽: 모델이 실제로 입력받는 3D 몸 좌표(raw_keypoints, world, 미터)
#           위 = 앞에서 본 모습, 아래 = 위에서 내려다본 모습(빨강 = 어깨선)
#           [a] 키로 "몸 방향 정렬"(어깨선을 정면으로 돌림) 켜고 끄기 -> 다음 실험이 하는 일
#
# 실행 예 (scripts 폴더에서):
#   python f5_play.py                        # 기본: good_me_front
#   python f5_play.py dislike_me_front
#   python f5_play.py know_A_right
#
# 키:  space 일시정지/재생   d / → 한 프레임 앞   s / ← 한 프레임 뒤   (일시정지 중)
#      h 손 관절 보이기/숨기기   a 몸 방향 정렬 켜기/끄기   + / - 재생 속도   q / Esc 종료

import os
import sys
import argparse
import numpy as np
import cv2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from p2_create_dataset import load_raw_keypoints

ROOT = os.path.dirname(SCRIPT_DIR)
KP = os.path.join(ROOT, "data", "final", "keypoints")
CLIPS = os.path.join(ROOT, "data", "final", "clips")

# BlazePose / MediaPipe Hands 연결선 (mediapipe 를 import 하지 않아도 되게 직접 적음)
POSE_CONN = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
             (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
             (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
             (11, 23), (12, 24), (23, 24)]
HAND_CONN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
             (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
YELLOW, ORANGE, GREEN, RED, GRAY, WHITE = (15, 196, 241), (18, 156, 243), (113, 204, 46), (43, 57, 192), (140, 140, 140), (235, 235, 235)


def load_all(name):
    cls = name.split("_")[0]
    z = np.load(os.path.join(KP, "raw_pose2d", cls, f"{name}.npz"))
    d, size = z["data"], tuple(int(v) for v in z["size"])
    n2 = int(d[:, 0].max()) + 1
    P2 = np.full((n2, 33, 2), np.nan)
    P2[d[:, 0].astype(int), d[:, 1].astype(int)] = d[:, 2:4]

    hands = {}
    for row in np.load(os.path.join(KP, "raw_hands", cls, f"{name}.npz"))["data"]:
        hands.setdefault(int(row[0]), {}).setdefault(int(row[1]), np.zeros((21, 2)))[int(row[2])] = row[9:11]

    # 3D world: 포즈가 잡힌 프레임만 저장돼 있으므로 프레임 번호로 다시 펼침
    raw = np.load(os.path.join(KP, "raw_keypoints", cls, f"{name}.npz"), allow_pickle=True)["data"]
    frames = np.unique(raw[:, 0].astype(int))
    X = load_raw_keypoints(os.path.join(KP, "raw_keypoints", cls, f"{name}.npz"))   # (T,33,3), 모델 입력과 같은 함수
    W3 = np.full((max(n2, frames.max() + 1), 33, 3), np.nan)
    W3[frames] = X
    return cls, size, P2, hands, W3


def align(p):
    """몸 방향 정렬: 어깨선(오른어깨12 -> 왼어깨11)이 x 축과 평행하도록 세로축(y) 기준으로 회전"""
    v = p[11] - p[12]
    t = np.arctan2(v[2], v[0])
    c, s = np.cos(t), np.sin(t)
    q = p.copy()
    q[:, 0] = p[:, 0] * c + p[:, 2] * s
    q[:, 2] = -p[:, 0] * s + p[:, 2] * c
    return q, np.degrees(t)


def draw_overlay(img, p2, hd, show_hands):
    for a, b in POSE_CONN:
        if not np.isnan(p2[[a, b]]).any():
            cv2.line(img, tuple(int(v) for v in p2[a]), tuple(int(v) for v in p2[b]), YELLOW, 2, cv2.LINE_AA)
    for k in range(25):
        if not np.isnan(p2[k]).any():
            cv2.circle(img, tuple(int(v) for v in p2[k]), 3, ORANGE, -1, cv2.LINE_AA)
    if show_hands and hd:
        for h in hd.values():
            for a, b in HAND_CONN:
                cv2.line(img, tuple(int(v) for v in h[a]), tuple(int(v) for v in h[b]), GREEN, 1, cv2.LINE_AA)
            for k in range(21):
                cv2.circle(img, tuple(int(v) for v in h[k]), 2, GREEN, -1, cv2.LINE_AA)


def draw_world(p, H, aligned):
    """오른쪽 패널: 위 = 앞에서 본 (x, y), 아래 = 위에서 본 (x, z)"""
    Wp = int(H * 0.62)
    panel = np.full((H, Wp, 3), 30, np.uint8)
    half = H // 2
    if p is None or np.isnan(p).any():
        cv2.putText(panel, "no pose", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 1, cv2.LINE_AA)
        return panel
    deg = 0.0
    if aligned:
        p, deg = align(p)
    sc = half * 0.75   # 1 m 당 픽셀
    # 위: 앞에서 본 모습 (엉덩이 중심이 원점, y 위쪽 +)
    cx, cy = Wp // 2, int(half * 0.72)
    pts = np.stack([cx + p[:, 0] * sc, cy - p[:, 1] * sc], 1)
    for a, b in POSE_CONN:
        cv2.line(panel, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), (200, 150, 90), 2, cv2.LINE_AA)
    for k in range(25):
        cv2.circle(panel, tuple(pts[k].astype(int)), 3, WHITE, -1, cv2.LINE_AA)
    # 아래: 위에서 본 모습 (x 오른쪽, 카메라 쪽 z- 가 위)
    cy2 = half + half // 2
    cv2.line(panel, (0, cy2), (Wp, cy2), (60, 60, 60), 1)
    cv2.line(panel, (cx, half), (cx, H), (60, 60, 60), 1)
    tz = lambda k: (int(cx + p[k, 0] * sc), int(cy2 + p[k, 2] * sc))
    cv2.line(panel, tz(23), tz(24), GRAY, 3, cv2.LINE_AA)
    cv2.line(panel, tz(11), tz(12), RED, 3, cv2.LINE_AA)
    cv2.circle(panel, tz(0), 5, WHITE, -1, cv2.LINE_AA)
    for k in (15, 16):
        cv2.circle(panel, tz(k), 4, YELLOW, -1, cv2.LINE_AA)
    cv2.line(panel, (0, half), (Wp, half), (90, 90, 90), 1)
    put = lambda s, y: cv2.putText(panel, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    put("3D world (model input) - front", 18)
    put("top view  (red=shoulders, gray=hips)", half + 18)
    put(f"align [a]: {'ON  rotated ' + format(-deg, '+.0f') + ' deg' if aligned else 'OFF'}", H - 12)
    return panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="good_me_front", help="<class>_<person>_<angle>, 예: dislike_A_left")
    args = ap.parse_args()
    cls, size, P2, hands, W3 = load_all(args.name)
    cap = cv2.VideoCapture(os.path.join(CLIPS, cls, f"{args.name}.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    print(f"{args.name}: {n} frames, {fps:.0f} fps, overlay size {size}")
    print("keys: space pause | d/s step | h hands | a align | +/- speed | q quit")

    f, paused, show_hands, aligned, speed, need_seek = 0, False, True, False, 1.0, False
    frame = None
    win = f"keypoints - {args.name}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        if frame is None or not paused or need_seek:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f) if (paused or frame is None) else None
            ok, frame = cap.read()
            if not ok:
                f, frame = 0, None
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        need_seek = False
        img = frame.copy()
        if f < len(P2):
            draw_overlay(img, P2[f], hands.get(f), show_hands)
        n_hands = len(hands.get(f, {}))
        cv2.putText(img, f"{args.name}  frame {f}/{n}  t={f / fps:5.1f}s  hands:{n_hands}  x{speed:g}"
                    f"{'  [PAUSED]' if paused else ''}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2, cv2.LINE_AA)
        p3 = W3[f] if f < len(W3) else None
        cv2.imshow(win, np.hstack([img, draw_world(p3, size[1], aligned)]))

        key = cv2.waitKeyEx(0 if paused else max(1, int(1000 / fps / speed)))
        k = key & 0xFF
        if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        elif k == ord(" "):
            paused = not paused
        elif k == ord("h"):
            show_hands = not show_hands
        elif k == ord("a"):
            aligned = not aligned
        elif k in (ord("+"), ord("=")):
            speed = min(8, speed * 2)
        elif k == ord("-"):
            speed = max(0.125, speed / 2)
        elif k == ord("d") or key == 2555904:      # →
            paused, need_seek, f = True, True, min(n - 1, f + 1)
            continue
        elif k == ord("s") or key == 2424832:      # ←
            paused, need_seek, f = True, True, max(0, f - 1)
            continue
        if not paused:
            f += 1
            if f >= n:
                f = 0
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
