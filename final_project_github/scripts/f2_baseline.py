# scripts/f2_baseline.py
#
# 파이널 기본선(baseline): 수업에서 준 ActionMLP + 원본 몸 관절 33개 그대로.
# p2_create_dataset.py / p3_train_mlp.py 는 건드리지 않고, 같은 모델·같은 설정을 가져다 씀.
#
#   입력   : data/final/keypoints/raw_keypoints/<class>/<class>_<사람>_<각도>.npz  (후처리 없음, (T,33,3))
#   조각   : 30프레임(1초), 15프레임 간격  (p2 와 같음)
#   모델   : p3 의 ActionMLP(30*99 -> 128 -> 64 -> 클래스 수), Adam lr 1e-3, batch 16, 30 epoch
#
#   나누기 (모두 영상 단위, 같은 영상의 조각이 학습/평가에 섞이지 않음)
#     split_class : 수업 방식. 클래스마다 영상 1개(20%)를 검증용으로 무작위 선택
#     me_to_A     : 본인 영상 전부로 학습 -> 친구 A 영상으로 평가 (처음 보는 사람)
#     A_to_me     : 반대
#
#   보고 : 마지막 epoch 의 평가 정확도 (검증 결과를 보고 epoch 를 고르지 않음),
#          시드 3개 평균 ± 표준편차, 조각 단위 / 영상 단위(조각 확률 평균) 정확도, 혼동행렬
#
# 결과 : data/final/results/baseline.json, baseline_confusion.png

import os
import sys
import json
from glob import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
from p2_create_dataset import load_raw_keypoints, create_sequences, SEQ_LENGTH
from p3_train_mlp import ActionMLP, BATCH_SIZE, EPOCHS, LEARNING_RATE

KP_DIR = os.path.join(ROOT, "data", "final", "keypoints", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "final", "results")
CLASSES = ["know", "dontknow", "good", "dislike", "thanks", "rest"]
CLASS_KO = ["알다", "모르다", "좋다", "싫다", "감사합니다", "쉬는 동작"]
SEEDS = [0, 1, 2]


def load_videos():
    vids = []
    for c, cls in enumerate(CLASSES):
        for p in sorted(glob(os.path.join(KP_DIR, cls, "*.npz"))):
            _, person, angle = os.path.splitext(os.path.basename(p))[0].split("_")
            seqs = create_sequences(load_raw_keypoints(p))
            vids.append({"cls": c, "person": person, "angle": angle, "name": os.path.basename(p),
                         "X": np.asarray(seqs, dtype=np.float32)})
    return vids


def splits(vids, seed):
    rng = np.random.default_rng(seed)
    out = {}
    val = set()
    for c in range(len(CLASSES)):
        idx = [i for i, v in enumerate(vids) if v["cls"] == c]
        rng.shuffle(idx)
        val.update(idx[:max(1, round(len(idx) * 0.2))])
    out["split_class"] = ([i for i in range(len(vids)) if i not in val], sorted(val))
    me = [i for i, v in enumerate(vids) if v["person"] == "me"]
    A = [i for i, v in enumerate(vids) if v["person"] == "A"]
    out["me_to_A"] = (me, A)
    out["A_to_me"] = (A, me)
    return out


def stack(vids, idx):
    X = np.concatenate([vids[i]["X"] for i in idx])
    y = np.concatenate([np.full(len(vids[i]["X"]), vids[i]["cls"]) for i in idx])
    return X, y


def train_eval(vids, tr, te, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ytr = stack(vids, tr)
    model = ActionMLP(input_size=SEQ_LENGTH * 99, num_classes=len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    crit = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.long)),
                        batch_size=BATCH_SIZE, shuffle=True, generator=g)
    for _ in range(EPOCHS):
        model.train()
        for X, y in loader:
            opt.zero_grad()
            crit(model(X), y).backward()
            opt.step()
    model.eval()
    win_true, win_pred, vid_true, vid_pred = [], [], [], []
    with torch.no_grad():
        for i in te:
            prob = torch.softmax(model(torch.tensor(vids[i]["X"])), dim=1).numpy()
            win_true += [vids[i]["cls"]] * len(prob)
            win_pred += list(prob.argmax(1))
            vid_true.append(vids[i]["cls"])
            vid_pred.append(int(prob.mean(0).argmax()))
    wt, wp = np.array(win_true), np.array(win_pred)
    return {"win_acc": float((wt == wp).mean()), "vid_acc": float(np.mean(np.array(vid_true) == np.array(vid_pred))),
            "win_true": wt.tolist(), "win_pred": wp.tolist(), "n_train_windows": int(len(ytr)), "n_test_windows": int(len(wt))}


def confusion(true, pred):
    k = len(CLASSES)
    m = np.zeros((k, k), dtype=int)
    for t, p in zip(true, pred):
        m[t, p] += 1
    return m


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    vids = load_videos()
    print("videos per class:", {CLASSES[c]: sum(v["cls"] == c for v in vids) for c in range(len(CLASSES))})
    print("windows per class:", {CLASSES[c]: int(sum(len(v["X"]) for v in vids if v["cls"] == c)) for c in range(len(CLASSES))})

    results = {}
    for seed in SEEDS:
        for name, (tr, te) in splits(vids, seed).items():
            r = train_eval(vids, tr, te, seed)
            results.setdefault(name, []).append(r)
            print(f"[seed {seed}] {name:12s} window acc {r['win_acc']:.3f}  video acc {r['vid_acc']:.3f}", flush=True)

    summary = {}
    for name, rs in results.items():
        w = np.array([r["win_acc"] for r in rs])
        v = np.array([r["vid_acc"] for r in rs])
        summary[name] = {"window_acc_mean": float(w.mean()), "window_acc_std": float(w.std()),
                         "video_acc_mean": float(v.mean()), "video_acc_std": float(v.std()),
                         "n_train_windows": rs[0]["n_train_windows"], "n_test_windows": rs[0]["n_test_windows"]}
    print("\n=== baseline (ActionMLP, raw Pose 33, 3 seeds) ===")
    for name, s in summary.items():
        print(f"{name:12s} window {s['window_acc_mean']*100:5.1f} ± {s['window_acc_std']*100:.1f}%   "
              f"video {s['video_acc_mean']*100:5.1f} ± {s['video_acc_std']*100:.1f}%")

    # 사람 교차 두 방향을 합친 혼동행렬 (시드 3개 합)
    true = sum((r["win_true"] for n in ("me_to_A", "A_to_me") for r in results[n]), [])
    pred = sum((r["win_pred"] for n in ("me_to_A", "A_to_me") for r in results[n]), [])
    cm = confusion(true, pred)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    summary["person_cross_confusion"] = cm.tolist()
    json.dump(summary, open(os.path.join(OUT_DIR, "baseline.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    plt.rcParams["font.family"] = "Malgun Gothic"
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cmn[i, j] * 100:.0f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "#1e2933", fontsize=10)
    ax.set_xticks(range(len(CLASSES)), CLASS_KO, rotation=30)
    ax.set_yticks(range(len(CLASSES)), CLASS_KO)
    ax.set_xlabel("예측")
    ax.set_ylabel("정답")
    ax.set_title("기본 MLP · 사람 교차 (조각 단위, %)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "baseline_confusion.png"), dpi=130)
    print("saved", os.path.join(OUT_DIR, "baseline.json"))


if __name__ == "__main__":
    main()
