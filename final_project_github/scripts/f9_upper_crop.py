# scripts/f9_upper_crop.py
#
# 실험 E9: 평가 영상을 "상반신만 보이게" 잘라서 키포인트를 다시 뽑으면, 학습 영상(유튜브·사전, 상반신 구도)과
# 비슷해져서 정확도가 오르는지 확인.  (E8 은 좌표에서 하반신 관절만 지운 것, 이건 영상 자체를 자름)
#
#   대상   : dev35 의 정면 클립 12개 (앞 600프레임 = 20초만, 시간 절약) + test12 전부 (짧음)
#   자르기 : 원래 추출한 2D 관절의 클립 중앙값 기준.  위 = 코 - 어깨너비 x 0.8, 아래 = 엉덩이 - 어깨너비 x 0.1 (허리),
#            가로 = 어깨 중심에서 세로 길이 x 16/9 (유튜브 영상 비율), 화면 밖으로 나가면 안쪽으로 밀거나 줄임
#   추출   : p1_create_raw_keypoints_local 그대로 (width 960)
#   평가   : 이미 학습한 최종 모델(f3)로, "같은 프레임 구간의 원본 키포인트" vs "자른 영상의 키포인트" 비교.
#            재학습 없음. 학습 데이터와 설정 선택에는 영향 없음.
#
#   python f9_upper_crop.py            # 자르기 + 추출 + 평가 (약 25분)
#   python f9_upper_crop.py --eval     # 평가만
#
# 결과: data/final/upper_crop/  (clips/, dev35/, test12/, orig_dev35/, crop_examples.jpg, result.json)

import os
import sys
import json
import argparse
from glob import glob

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f2_baseline import CLASSES, ROOT
from f6_experiments import KP, TEST_KP, load_videos, apply_mode, select_joints, evaluate, drop_lower_windows

OUT = os.path.join(ROOT, "data", "final", "upper_crop")
MAX_DEV_FRAMES = 600
SUBS = ("raw_keypoints", "raw_hands", "raw_pose2d")


def targets():
    """(set, cls, name, 원본 영상, 원본 키포인트 폴더, 최대 프레임)"""
    out = []
    for cls in CLASSES:
        for p in sorted(glob(os.path.join(ROOT, "data", "final", "clips", cls, "*_front.mp4"))):
            out.append(("dev35", cls, os.path.splitext(os.path.basename(p))[0], p, KP, MAX_DEV_FRAMES))
        for p in sorted(glob(os.path.join(ROOT, "data", "final", "test_clips", cls, "*.mp4"))):
            out.append(("test12", cls, os.path.splitext(os.path.basename(p))[0], p, TEST_KP, None))
    return out


def crop_box(kp, cls, name, W, H):
    z = np.load(os.path.join(kp, "raw_pose2d", cls, f"{name}.npz"))
    d, (sw_, sh_) = z["data"], z["size"]
    med = {j: np.median(d[d[:, 1] == j][:, 2:4], axis=0) * [W / sw_, H / sh_] for j in (0, 11, 12, 23, 24)}
    sh_w = np.linalg.norm(med[11] - med[12])
    top = med[0][1] - 0.8 * sh_w
    bottom = (med[23][1] + med[24][1]) / 2 - 0.1 * sh_w      # 허리 (앉은 무릎이 안 들어가게)
    h = bottom - top
    w = min(h * 16 / 9, W)
    cx = (med[11][0] + med[12][0]) / 2
    x0 = int(np.clip(cx - w / 2, 0, W - w))
    y0, y1 = int(max(0, top)), int(min(H, bottom))
    return x0, y0, int(x0 + w), y1


def cut(items):
    examples = []
    for st, cls, name, src, kp, nmax in items:
        cap = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        x0, y0, x1, y1 = crop_box(kp, cls, name, W, H)
        dst = os.path.join(OUT, "clips", st, cls, f"{name}.mp4")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        wr = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (x1 - x0, y1 - y0))
        n = 0
        while nmax is None or n < nmax:
            ok, f = cap.read()
            if not ok:
                break
            if n == 15:
                ex = f.copy()
                cv2.rectangle(ex, (x0, y0), (x1, y1), (0, 255, 255), 6)
                s = 240 / max(W, H) * 1.0
                ex = cv2.resize(ex, (int(W * s * 1.5), int(H * s * 1.5)))
                pad = np.zeros((360, 360, 3), np.uint8)
                pad[:ex.shape[0], :ex.shape[1]] = ex
                examples.append(pad)
            wr.write(f[y0:y1, x0:x1])
            n += 1
        wr.release()
        cap.release()
        print(f"  {st:6s} {name:20s} {W}x{H} -> crop ({x0},{y0})-({x1},{y1})  {n} frames", flush=True)
    rows = [np.hstack(examples[i:i + 6]) for i in range(0, len(examples), 6) if len(examples[i:i + 6]) == 6]
    if rows:
        cv2.imwrite(os.path.join(OUT, "crop_examples.jpg"), np.vstack(rows))


def extract(items):
    import mediapipe as mp
    import p1_create_raw_keypoints_local as p1
    for st, cls, name, _, _, _ in items:
        dirs = [os.path.join(OUT, st, s, cls) for s in SUBS]
        for d in dirs:
            os.makedirs(d, exist_ok=True)
        if os.path.exists(os.path.join(dirs[0], f"{name}.npz")):
            continue
        p1.pose_model = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2,
                                               smooth_landmarks=True, enable_segmentation=False,
                                               min_detection_confidence=0.5, min_tracking_confidence=0.5)
        print(f"[{st}] {name}", flush=True)
        p1.extract_pose_and_hands(os.path.join(OUT, "clips", st, cls, f"{name}.mp4"), *dirs, name, width=960)


def truncated_originals(items):
    """비교용: 원본 키포인트를 자른 영상과 같은 프레임 구간(앞 600프레임)으로 줄여서 orig_dev35/ 에 저장"""
    for st, cls, name, _, kp, nmax in items:
        if st != "dev35":
            continue
        for s in SUBS:
            z = np.load(os.path.join(kp, s, cls, f"{name}.npz"))
            d = z["data"]
            extra = {k: z[k] for k in z.files if k != "data"}
            os.makedirs(os.path.join(OUT, "orig_dev35", s, cls), exist_ok=True)
            np.savez(os.path.join(OUT, "orig_dev35", s, cls, f"{name}.npz"), data=d[d[:, 0] < nmax], **extra)


def run_eval():
    from f3_train_all import load_final_models
    c, models = load_final_models()
    res = {}
    for label, sets in [("원본", [("dev35", os.path.join(OUT, "orig_dev35")), ("test12", TEST_KP)]),
                        ("상반신 자름", [("dev35", os.path.join(OUT, "dev35")), ("test12", os.path.join(OUT, "test12"))])]:
        vids = []
        for tag, kp in sets:
            vids += load_videos(c["pp"], c["align"], c["hands"], kp=kp, tag=tag, upper=c.get("upper", False))
        vids = apply_mode(vids, "rest")
        r = evaluate(models, vids)
        res[label] = {k: r[k] for k in ("all", "dev35", "test12")}
        res[label]["clips"] = r["clips"]
        print(f"{label:8s} " + " | ".join(f"{k} 조각 {r[k]['window']*100:5.1f} 수어 {r[k]['sign']*100:5.1f} "
                                           f"클립 {r[k]['video']*100:5.1f} ({r[k]['n_clips']}개)"
                                           for k in ("dev35", "test12")), flush=True)
    json.dump(res, open(os.path.join(OUT, "result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", os.path.join(OUT, "result.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true", help="평가만")
    args = ap.parse_args()
    items = targets()
    print(f"대상 {len(items)}개 (dev35 정면 {sum(i[0] == 'dev35' for i in items)}, test12 {sum(i[0] == 'test12' for i in items)})")
    if not args.eval:
        cut(items)
        truncated_originals(items)
        extract(items)
    run_eval()


if __name__ == "__main__":
    main()
