# scripts/p1_3_compare_local.py
#
# A3 "Results & Analysis" 용: 후처리 전/후를 비교하는 그래프와 수치를 만든다.
# 먼저 p1_2_post_processing_local.py 를 실행해서 data/processed_local 을 만들어 둘 것.
#
# 결과: data/figures/<이름>_compare.png, data/figures/summary.csv
#
# 비교 지표
#   hip_range_m    : 엉덩이 높이가 오르내린 폭(m). 서 있는 사람이면 0 에 가까워야 함 → 몸이 뜨는 문제
#   wrist_jitter   : 손목의 프레임 간 가속도 크기 평균(m/frame^2). 작을수록 떨림이 적음
#   low_vis_ratio  : 수어 구간에서 손목 visibility < 0.5 인 프레임 비율 → 추측값 비율

import os
import sys
from glob import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from p1_2_post_processing_local import VIS_THRESHOLD, L_HIP, R_HIP, R_WRIST, L_WRIST

PROC_DIR = os.path.join(ROOT, "data", "processed_local")
FIG_DIR = os.path.join(ROOT, "data", "figures")

BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (15, 19), (16, 20),
         (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (0, 11), (0, 12)]


def hip_height(seq):
    return seq[:, [L_HIP, R_HIP], 1].mean(axis=1)


def jitter(seq, joints):
    acc = np.diff(seq[:, joints], n=2, axis=0)          # (T-2, J, 3)
    return float(np.linalg.norm(acc, axis=-1).mean())


def draw_skeleton(ax, pts, color, label):
    for a, b in BONES:
        ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]], color=color, lw=2)
    ax.scatter(pts[:, 0], pts[:, 1], s=8, color=color, label=label)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    rows = []
    for raw_path in sorted(glob(os.path.join(PROC_DIR, "*_raw.npy"))):
        base = os.path.basename(raw_path)[:-len("_raw.npy")]
        raw = np.load(raw_path)
        vis = np.load(os.path.join(PROC_DIR, f"{base}_vis.npy"))
        provided = np.load(os.path.join(PROC_DIR, f"{base}_target.npy"))
        improved = np.load(os.path.join(PROC_DIR, f"{base}_improved.npy"))
        s, e = np.load(os.path.join(PROC_DIR, f"{base}_range.npy"))
        prov_seg = provided[s:e]   # 같은 구간끼리 비교
        wrists = [L_WRIST, R_WRIST]

        rows.append({
            "clip": base,
            "frames_raw": len(raw),
            "frames_kept": int(e - s),
            "hip_range_m_provided": round(float(np.ptp(hip_height(prov_seg))), 4),
            "hip_range_m_improved": round(float(np.ptp(hip_height(improved))), 4),
            "wrist_jitter_provided": round(jitter(prov_seg, wrists), 5),
            "wrist_jitter_improved": round(jitter(improved, wrists), 5),
            "low_vis_ratio_in_segment": round(float((vis[s:e][:, wrists].max(axis=1) < VIS_THRESHOLD).mean()), 3),
        })

        # ---------- figure ----------
        t_all = np.arange(len(raw))
        t_seg = np.arange(s, e)
        low = vis[:, R_WRIST] < VIS_THRESHOLD

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        fig.suptitle(f"{base}: before vs after post-processing")

        ax = axes[0]
        ax.plot(t_all, hip_height(provided), label="provided (foot-based ground)")
        ax.plot(t_seg, hip_height(improved), label="improved (fixed ground)", lw=2)
        ax.axvspan(s, e - 1, color="tab:green", alpha=0.08, label="kept signing range")
        ax.set_title("Hip height (should stay flat)")
        ax.set_xlabel("frame"); ax.set_ylabel("y (m)"); ax.legend(fontsize=8)

        ax = axes[1]
        ax.plot(t_all, provided[:, R_WRIST, 1] - provided[:, [L_HIP, R_HIP], 1].mean(1), label="provided", alpha=0.8)
        ax.plot(t_seg, improved[:, R_WRIST, 1] - improved[:, [L_HIP, R_HIP], 1].mean(1), label="improved", lw=2)
        for i in np.where(low)[0]:
            ax.axvspan(i - 0.5, i + 0.5, color="tab:red", alpha=0.06, lw=0)
        ax.set_title("Right wrist height above hip (red = low visibility)")
        ax.set_xlabel("frame"); ax.set_ylabel("m"); ax.legend(fontsize=8)

        ax = axes[2]
        mid = (e - s) // 2
        shift = np.array([0.6, 0.0, 0.0])   # 나란히 보이도록 improved 를 오른쪽으로 옮김
        draw_skeleton(ax, raw[s + mid] - raw[s + mid, [L_HIP, R_HIP]].mean(0), "tab:gray", "raw")
        draw_skeleton(ax, improved[mid] - improved[mid, [L_HIP, R_HIP]].mean(0) + shift, "tab:orange", "improved")
        ax.set_aspect("equal"); ax.set_title(f"Front view at frame {s + mid} (left: raw, right: improved)")
        ax.legend(fontsize=8)

        fig.tight_layout()
        out = os.path.join(FIG_DIR, f"{base}_compare.png")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        print(f"saved {out}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(FIG_DIR, "summary.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
