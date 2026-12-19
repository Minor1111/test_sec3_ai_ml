# scripts/f3_train_all.py
#
# 최종 모델: 공개 수어 영상 "전부" 로 학습하고, 본인/A 가 찍은 47개 클립으로 평가.
#   설정 = f6_experiments.py 의 FINAL_NAME (dev35 정확도로 고른 것). 설정 내용은 모델과 함께 json 으로 저장해서
#   f7_demo.py 가 같은 입력을 만들 수 있게 함.
#   평가 47클립 = dev35 (data/final/keypoints) + test12 (data/final/test_keypoints), 학습에 한 번도 안 씀.
#   평가 기준은 f6 과 같음: 30프레임/15간격 조각, 단어 클립의 대기 조각 정답 = 쉬는 동작.
#
# 사용법 (scripts 폴더)
#   python f3_train_all.py                 # 학습 + 평가
#       -> data/final/models/final_public_seed{0,1,2}.pth, final_public_config.json
#       -> data/final/results/public/final_eval.json, final_confusion.png (47개), final_confusion_dev_test.png
#   python f3_train_all.py --eval-only     # 저장된 모델로 평가만
#   python f3_train_all.py --config "E5 idle rest"   # 다른 설정으로 (비교용)

import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from f2_baseline import confusion, CLASSES, CLASS_KO, SEEDS, ROOT
from f6_experiments import (CONFIG_BY_NAME, FINAL_NAME, OUT_DIR, load_train, load_eval, train_model, evaluate,
                            make_model)

MODEL_DIR = os.path.join(ROOT, "data", "final", "models")
CONFIG_PATH = os.path.join(MODEL_DIR, "final_public_config.json")


def model_path(seed):
    return os.path.join(MODEL_DIR, f"final_public_seed{seed}.pth")


def load_final_models():
    """-> (설정 dict, 시드별 모델 리스트). f7_demo.py 도 씀"""
    info = json.load(open(CONFIG_PATH, encoding="utf-8"))
    c = info["config"]
    models = []
    for seed in SEEDS:
        m = make_model(c["model"], info["input_per_frame"])
        m.load_state_dict(torch.load(model_path(seed), map_location="cpu"))
        m.eval()
        models.append(m)
    return c, models


def plot_cm(ax, cm, title):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cmn[i, j] * 100:.0f}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.5 else "#1e2933")
    ax.set_xticks(range(len(CLASSES)), CLASS_KO, rotation=30)
    ax.set_yticks(range(len(CLASSES)), CLASS_KO)
    ax.set_xlabel("예측")
    ax.set_ylabel("정답")
    ax.set_title(title, fontsize=10)


def run_eval():
    c, models = load_final_models()
    ev = load_eval(c)
    print("평가 클립:", {tag: sum(v["set"] == tag for v in ev) for tag in ("dev35", "test12")})
    runs = [evaluate(m, ev) for m in models]
    ens = evaluate(models, ev)          # 시드 3개 확률 평균 (데모와 같은 방식)
    out = {"config": c}
    for sub in ("all", "dev35", "test12"):
        for k in ("window", "sign", "video"):
            a = np.array([r[sub][k] for r in runs])
            out[f"{sub}_{k}_mean"], out[f"{sub}_{k}_std"] = float(a.mean()), float(a.std())
            out[f"{sub}_{k}_ensemble"] = ens[sub][k]
        print(f"{sub:6s} window {out[f'{sub}_window_mean']*100:5.1f} ± {out[f'{sub}_window_std']*100:4.1f}%  "
              f"sign {out[f'{sub}_sign_mean']*100:5.1f} ± {out[f'{sub}_sign_std']*100:4.1f}%  "
              f"video {out[f'{sub}_video_mean']*100:5.1f} ± {out[f'{sub}_video_std']*100:4.1f}%   "
              f"(앙상블 {ens[sub]['window']*100:.1f} / {ens[sub]['sign']*100:.1f} / {ens[sub]['video']*100:.1f})")
    cms = {}
    for sub in ("all", "dev35", "test12"):
        t = sum(([x for x, s in zip(r["win_true"], r["win_set"]) if sub == "all" or s == sub] for r in runs), [])
        p = sum(([x for x, s in zip(r["win_pred"], r["win_set"]) if sub == "all" or s == sub] for r in runs), [])
        cms[sub] = confusion(t, p)
        out[f"confusion_{sub}"] = cms[sub].tolist()
    out["clips_ensemble"] = [{"name": x["name"], "set": x["set"], "true": CLASSES[x["true"]],
                              "pred": CLASSES[x["pred"]]} for x in ens["clips"]]
    wrong = [x for x in out["clips_ensemble"] if x["true"] != x["pred"]]
    print(f"클립 단위 틀린 것 (앙상블) {len(wrong)}/{len(ens['clips'])}:",
          ", ".join(f"{x['name']}@{x['set']}->{x['pred']}" for x in wrong))
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(out, open(os.path.join(OUT_DIR, "final_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    plt.rcParams["font.family"] = "Malgun Gothic"
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    plot_cm(ax, cms["all"], f"최종 모델 ({c['name']}) · 본인/A 47클립\n조각 단위 %, (개수), 시드 3개 합")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "final_confusion.png"), dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6))
    plot_cm(axes[0], cms["dev35"], "dev35 (반복 10회 · 정면/옆)")
    plot_cm(axes[1], cms["test12"], "test12 (다른 날·장소·옷, 1회)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "final_confusion_dev_test.png"), dpi=120)
    plt.close(fig)
    print("saved", os.path.join(OUT_DIR, "final_eval.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true", help="학습 없이 저장된 모델로 평가만")
    ap.add_argument("--config", default=FINAL_NAME, help=f"f6 설정 이름 (기본 {FINAL_NAME})")
    args = ap.parse_args()

    if not args.eval_only:
        c = CONFIG_BY_NAME[args.config]
        tr = load_train(c)
        X = np.concatenate([v["X"] for v in tr])
        y = np.concatenate([v["y"] for v in tr])
        print(f"설정 {c['name']}: {c['desc']}")
        print(f"공개 영상 {len({v['name'] for v in tr})}개 전부로 학습, 조각 {len(y)}개:",
              dict(zip(CLASSES, np.bincount(y, minlength=len(CLASSES)).tolist())))
        os.makedirs(MODEL_DIR, exist_ok=True)
        info = {"config": c, "input_per_frame": int(X.shape[2]), "train_videos": sorted({v["name"] for v in tr})}
        for seed in SEEDS:
            model, train_acc = train_model(X, y, seed, c["model"], c["aug"], c["align"], balance=c.get("balance", 0.0))
            torch.save(model.state_dict(), model_path(seed))
            info[f"seed{seed}_train_acc"] = train_acc
            print(f"[seed {seed}] train acc {train_acc:.3f} -> {model_path(seed)}", flush=True)
        json.dump(info, open(CONFIG_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    run_eval()


if __name__ == "__main__":
    main()
