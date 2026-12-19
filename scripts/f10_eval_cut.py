# scripts/f10_eval_cut.py
#
# 새 평가 세트: 사용자가 긴 촬영(data/final/raw_takes/{me,A}_{front,left,right}.mp4)에서 직접 잘라 낸 30클립
#   파일: data/final/raw_takes/{me|A}_{front|left|right}_{know|dontknow|like|dislike|thank you}.mp4
#   front = 동작 4번, left/right = 동작 1번. 클립 안의 손 내린 구간은 기존 규칙(대기 조각)으로 rest 정답.
#
# 두 가지로 키포인트를 뽑아 최종 모델(f3)로 평가하고 front / left / right 로 나눠 봄.
#   orig : 클립 그대로
#   crop : 학습 영상(유튜브·사전) 구도에 맞춰 아래쪽만 "가슴 밑"까지 자름. 위쪽·좌우는 그대로.
#          학습 영상 29개에서 화면 아래 끝 = 어깨 + 어깨너비 x 0.96 (중앙값), 엉덩이 = 어깨 + 어깨너비 x 1.5
#          -> 옆모습은 화면상 어깨너비가 줄어드므로 몸통 세로 길이로 잼: 아래 끝 = 어깨 + (엉덩이-어깨) x 0.64
#          (어깨·엉덩이 위치는 orig 추출 결과의 클립 중앙값)
#
#   python f10_eval_cut.py            # 추출(orig -> crop) + 평가
#   python f10_eval_cut.py --eval     # 평가만
#
# 결과: data/final/eval_cut/{orig,crop}/raw_*/<class>/<class>_<사람>_<각도>.npz, clips_crop/, result.json,
#       eval_cut_confusion.png, crop_examples.jpg

import os
import sys
import json
import argparse
from glob import glob

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f2_baseline import CLASSES, CLASS_KO, ROOT
from f6_experiments import load_videos, apply_mode, predict, REST

SRC = os.path.join(ROOT, "data", "final", "raw_takes")
OUT = os.path.join(ROOT, "data", "final", "eval_cut")
WORD = {"know": "know", "dontknow": "dontknow", "like": "good", "dislike": "dislike", "thank you": "thanks"}
ANGLES = ("front", "left", "right")
SUBS = ("raw_keypoints", "raw_hands", "raw_pose2d")
TORSO_RATIO = 0.64      # 아래 끝 = 어깨 + (엉덩이 - 어깨) x 0.64  (학습 영상 0.96 / 1.5)


def clips():
    """-> [(원본 경로, class, 이름)]"""
    out = []
    for p in sorted(glob(os.path.join(SRC, "*_*_*.mp4"))):
        person, angle, word = os.path.splitext(os.path.basename(p))[0].split("_", 2)
        if word in WORD and angle in ANGLES:
            cls = WORD[word]
            out.append((p, cls, f"{cls}_{person}_{angle}"))
    return out


def extract(items, which):
    import mediapipe as mp
    import p1_create_raw_keypoints_local as p1
    for src, cls, name in items:
        video = src if which == "orig" else os.path.join(OUT, "clips_crop", cls, f"{name}.mp4")
        dirs = [os.path.join(OUT, which, s, cls) for s in SUBS]
        for d in dirs:
            os.makedirs(d, exist_ok=True)
        if os.path.exists(os.path.join(dirs[0], f"{name}.npz")):
            continue
        p1.pose_model = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2,
                                               smooth_landmarks=True, enable_segmentation=False,
                                               min_detection_confidence=0.5, min_tracking_confidence=0.5)
        print(f"[{which}] {name}", flush=True)
        p1.extract_pose_and_hands(video, *dirs, name, width=960)


def crop_bottom(cls, name, H):
    z = np.load(os.path.join(OUT, "orig", "raw_pose2d", cls, f"{name}.npz"))
    d, (_, sh_) = z["data"], z["size"]
    y = lambda j: np.median(d[d[:, 1] == j][:, 3]) * H / sh_
    sh, hip = (y(11) + y(12)) / 2, (y(23) + y(24)) / 2
    return int(min(H, sh + TORSO_RATIO * (hip - sh)))


def cut(items):
    ex = []
    for src, cls, name in items:
        cap = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        y1 = crop_bottom(cls, name, H)
        dst = os.path.join(OUT, "clips_crop", cls, f"{name}.mp4")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        wr = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, y1))
        n = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if n == 10:
                e = f.copy()
                cv2.line(e, (0, y1), (W, y1), (0, 255, 255), 8)
                ex.append(cv2.resize(e, (320, 180)))
            wr.write(f[:y1])
            n += 1
        wr.release()
        cap.release()
        print(f"  {name:22s} {W}x{H} -> 아래 {y1}px 까지 ({y1 / H * 100:.0f}%)  {n} frames", flush=True)
    rows = [np.hstack(ex[i:i + 6]) for i in range(0, len(ex) - len(ex) % 6, 6)]
    cv2.imwrite(os.path.join(OUT, "crop_examples.jpg"), np.vstack(rows))


def run_eval():
    from f3_train_all import load_final_models
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    c, models = load_final_models()
    res, cms = {}, {}
    for which in ("orig", "crop"):
        vids = apply_mode(load_videos(c["pp"], c["align"], c["hands"], kp=os.path.join(OUT, which), tag=which,
                                      upper=c.get("upper", False), handfeat=c.get("handfeat", False)), "rest")
        res[which] = {}
        for angle in ANGLES + ("all",):
            vs = [v for v in vids if angle == "all" or v["name"].endswith("_" + angle)]
            t, p, a, clip_ok = [], [], [], []
            for v in vs:
                prob = predict(models, v["X"])
                pred = prob.argmax(1)
                active = ~v["idle"]
                t += list(v["y"]); p += list(pred); a += list(active)
                use = active if active.any() else np.ones(len(pred), bool)
                clip_ok.append({"name": v["name"], "true": CLASSES[v["cls"]],
                                "pred": CLASSES[int(prob[use].mean(0).argmax())]})
            t, p, a = map(np.array, (t, p, a))
            cm = np.zeros((len(CLASSES), len(CLASSES)), int)
            np.add.at(cm, (t, p), 1)
            cms[(which, angle)] = cm
            res[which][angle] = {"window": float((t == p).mean()), "sign": float((t[a] == p[a]).mean()),
                                 "video": float(np.mean([x["true"] == x["pred"] for x in clip_ok])),
                                 "n_windows": int(len(t)), "n_rest_windows": int((t == REST).sum()),
                                 "n_clips": len(clip_ok), "confusion": cm.tolist(), "clips": clip_ok}
            r = res[which][angle]
            print(f"{which:4s} {angle:5s} 조각 {r['window']*100:5.1f}  수어 {r['sign']*100:5.1f}  클립 {r['video']*100:5.1f}"
                  f"  ({r['n_clips']}클립, 조각 {r['n_windows']}, rest {r['n_rest_windows']})", flush=True)
    json.dump(res, open(os.path.join(OUT, "result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    names = list(CLASS_KO)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for i, which in enumerate(("orig", "crop")):
        for j, angle in enumerate(ANGLES):
            cm, ax = cms[(which, angle)], axes[i, j]
            pct = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
            ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
            for a_ in range(len(CLASSES)):
                for b_ in range(len(CLASSES)):
                    if cm[a_].sum():
                        ax.text(b_, a_, f"{pct[a_, b_]:.0f}\n({cm[a_, b_]})", ha="center", va="center", fontsize=8,
                                color="white" if pct[a_, b_] > 60 else "black")
            ax.set_xticks(range(len(CLASSES)), names, rotation=30, fontsize=9)
            ax.set_yticks(range(len(CLASSES)), names, fontsize=9)
            r = res[which][angle]
            ax.set_title(f"{'원본' if which == 'orig' else '가슴 밑까지 자름'} · {angle}\n"
                         f"조각 {r['window']*100:.0f}% / 수어 {r['sign']*100:.0f}% / 클립 {r['video']*100:.0f}%", fontsize=11)
            if j == 0:
                ax.set_ylabel("정답")
            if i == 1:
                ax.set_xlabel("예측")
    fig.suptitle(f"최종 모델 ({c['name']}) · 직접 자른 평가 30클립 · 조각 단위 %, (개수)", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "eval_cut_confusion.png"), dpi=110)
    print("saved", os.path.join(OUT, "result.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    items = clips()
    print(f"평가 클립 {len(items)}개", flush=True)
    if not args.eval:
        extract(items, "orig")
        cut(items)
        extract(items, "crop")
    run_eval()


if __name__ == "__main__":
    main()
