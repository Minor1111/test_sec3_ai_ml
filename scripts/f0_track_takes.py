# scripts/f0_track_takes.py
#
# 파이널 촬영 원본(data/final/raw_takes/*.mp4)에서 단어 구간을 찾기 위한 빠른 추적.
# 한 영상에 5단어 × 10회가 이어서 찍혀 있으므로, 먼저 프레임마다 손·얼굴·어깨 위치만 뽑아 둔다.
# (구간 나누기 전용이라 해상도를 줄이고 가벼운 모델을 씀. 학습용 키포인트는 나중에 따로 뽑음)
#
# 결과: data/final/track/<영상이름>.npz
#   img  (T,33,3) 화면 좌표 x, y (0~1), visibility
#   fps, size

import os
import sys
from glob import glob
import cv2
import numpy as np
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAKE_DIR = os.path.join(ROOT, "data", "final", "raw_takes")
OUT_DIR = os.path.join(ROOT, "data", "final", "track")
if "--test" in sys.argv:   # 평가용 촬영: data/final/test_raw_takes -> data/final/test_track
    sys.argv.remove("--test")
    TAKE_DIR = os.path.join(ROOT, "data", "final", "test_raw_takes")
    OUT_DIR = os.path.join(ROOT, "data", "final", "test_track")
WIDTH = 960


def track(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    pose = mp.solutions.pose.Pose(model_complexity=1, smooth_landmarks=True,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    rows = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (WIDTH, int(WIDTH * H / W)))
        res = pose.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        if res.pose_landmarks:
            rows.append([[l.x, l.y, l.visibility] for l in res.pose_landmarks.landmark])
        else:
            rows.append(np.full((33, 3), np.nan).tolist())
    cap.release()
    pose.close()
    return np.array(rows, dtype=np.float32), fps, (W, H)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    names = sys.argv[1:] or [os.path.splitext(os.path.basename(p))[0] for p in sorted(glob(os.path.join(TAKE_DIR, "*.mp4")))]
    for n in names:
        out = os.path.join(OUT_DIR, f"{n}.npz")
        if os.path.exists(out):
            print(f"[skip] {n} (already tracked)")
            continue
        img, fps, size = track(os.path.join(TAKE_DIR, f"{n}.mp4"))
        np.savez(out, img=img, fps=fps, size=np.array(size))
        missing = np.isnan(img[:, 0, 0]).mean() * 100
        print(f"[ok] {n}: {len(img)} frames, no person in {missing:.1f}%", flush=True)


if __name__ == "__main__":
    main()
