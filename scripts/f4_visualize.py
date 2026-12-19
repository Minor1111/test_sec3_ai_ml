# scripts/f4_visualize.py
#
# 다음 실험(몸 방향 정렬, 손 관절 추가, 시간 모델) 전에 "왜 필요한지" 눈으로 확인하는 그림 3장.
#
#   vis1_angle_rotation.png  : 같은 사람·같은 단어를 정면/왼쪽 45°/오른쪽 45° 에서 찍은 몸 관절(world 좌표) 비교.
#                              위에서 내려다본 어깨선이 각도마다 돌아가 있음 -> 몸 방향 정렬이 필요한 이유
#   vis2_good_vs_dislike.png : 좋다 / 싫다 의 실제 영상 프레임 위에 Pose 33 만 vs Pose + 손 21 관절을 겹쳐 그림
#                              -> 손 관절 추가가 필요한 이유 (코 vs 턱, 손가락 모양)
#   vis3_know_vs_dontknow.png: 알다 / 모르다 에서 움직이는 손목의 화면 높이를 시간에 따라 그림
#                              -> 내려가는 방향 vs 올라가는 방향 = 순서(시간) 정보가 필요한 이유
#
# 결과: data/final/results/vis/

import os
import sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from p2_create_dataset import load_raw_keypoints

ROOT = os.path.dirname(SCRIPT_DIR)
KP = os.path.join(ROOT, "data", "final", "keypoints")
CLIPS = os.path.join(ROOT, "data", "final", "clips")
OUT = os.path.join(ROOT, "data", "final", "results", "vis")
POSE_CONN = [c for c in mp.solutions.pose.POSE_CONNECTIONS if max(c) <= 24]   # 다리 제외 (앉아서 찍음)
HAND_CONN = list(mp.solutions.hands.HAND_CONNECTIONS)
ANGLE_KO = {"front": "정면", "left": "왼쪽 45°", "right": "오른쪽 45°"}
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def load_pose2d(cls, name):
    z = np.load(os.path.join(KP, "raw_pose2d", cls, f"{name}.npz"))
    d = z["data"]
    T = int(d[:, 0].max()) + 1
    P = np.full((T, 33, 2), np.nan)
    P[d[:, 0].astype(int), d[:, 1].astype(int)] = d[:, 2:4]
    return P, tuple(z["size"])


def load_hands2d(cls, name):
    d = np.load(os.path.join(KP, "raw_hands", cls, f"{name}.npz"))["data"]
    out = {}
    for row in d:
        out.setdefault(int(row[0]), {}).setdefault(int(row[1]), np.zeros((21, 2)))[int(row[2])] = row[9:11]
    return out


def read_frame(cls, name, idx, size):
    cap = cv2.VideoCapture(os.path.join(CLIPS, cls, f"{name}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    return cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- 1. 각도별 몸 방향
def vis_angle(person="me", cls="good"):
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.2))
    ref = None
    for j, ang in enumerate(["front", "left", "right"]):
        X = load_raw_keypoints(os.path.join(KP, "raw_keypoints", cls, f"{cls}_{person}_{ang}.npz"))
        m = np.median(X, axis=0)                       # (33,3) 영상 전체 중앙값 자세
        ls, rs = m[11], m[12]
        yaw = np.degrees(np.arctan2(rs[2] - ls[2], rs[0] - ls[0]))
        ref = yaw if ref is None else ref
        rel = (yaw - ref + 180) % 360 - 180            # 정면 영상 대비 몸이 돌아간 각도
        # 위: 앞에서 본 모습 (x, y)
        ax = axes[0, j]
        for a, b in POSE_CONN:
            ax.plot([m[a, 0], m[b, 0]], [m[a, 1], m[b, 1]], color="#4a6fa5", lw=2)
        ax.scatter(m[:25, 0], m[:25, 1], s=10, color="#1e2933", zorder=3)
        ax.set_title(f"{ANGLE_KO[ang]} 영상 (전체 프레임 중앙값 자세)", fontsize=11)
        ax.set_aspect("equal"); ax.set_xlim(-0.5, 0.5); ax.set_ylim(-0.3, 0.8)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)" if j == 0 else "")
        # 아래: 위에서 내려다본 어깨선·엉덩이선 (x, z)
        ax = axes[1, j]
        ax.plot([ls[0], rs[0]], [ls[2], rs[2]], color="#c0392b", lw=3, label="어깨선")
        ax.plot([m[23, 0], m[24, 0]], [m[23, 2], m[24, 2]], color="#7f8c8d", lw=3, label="엉덩이선")
        ax.scatter([m[0, 0]], [m[0, 2]], color="#1e2933", s=30, zorder=3, label="코")
        ax.axhline(0, color="#ccc", lw=0.8); ax.axvline(0, color="#ccc", lw=0.8)
        ax.set_aspect("equal"); ax.set_xlim(-0.35, 0.35); ax.set_ylim(-0.35, 0.35)
        ax.invert_yaxis()
        ax.set_title(f"위에서 본 어깨선 · 정면 대비 {rel:+.0f}° 회전", fontsize=11)
        ax.set_xlabel("x (m)"); ax.set_ylabel("z (m, 카메라 쪽 -)" if j == 0 else "")
        if j == 0:
            ax.legend(fontsize=8, loc="lower left")
    fig.suptitle(f"같은 사람·같은 단어(좋다)인데 촬영 각도에 따라 몸 좌표가 돌아가 있음 → 몸 방향 정렬 필요",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "vis1_angle_rotation.png"), dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- 2. 좋다 vs 싫다
def pick_sign_frame(P, hands):
    """손이 얼굴 가까이 올라간 프레임: 더 높이 올라간 손목 쪽 손이 검출된 프레임 중,
    가장 높은 5% 프레임들의 시간상 가운데 프레임"""
    side = 0 if np.nanmin(P[:, 15, 1]) < np.nanmin(P[:, 16, 1]) else 1      # 0=왼손(15), 1=오른손(16)
    wrist_y = P[:, 15 + side, 1]
    cand = [f for f in range(len(P)) if side in hands.get(f, {}) and not np.isnan(wrist_y[f])]
    cand = sorted(sorted(cand, key=lambda f: wrist_y[f])[:max(5, len(cand) // 20)])
    return cand[len(cand) // 2]


def draw(ax, img, P, hands, f, with_hands, crop):
    x0, y0, x1, y1 = crop
    ax.imshow(img[y0:y1, x0:x1])
    p = P[f] - [x0, y0]
    for a, b in POSE_CONN:
        ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color="#f1c40f", lw=2)
    ax.scatter(p[:25, 0], p[:25, 1], s=14, color="#f39c12", zorder=3)
    if with_hands and f in hands:
        for h in hands[f].values():
            h = h - [x0, y0]
            for a, b in HAND_CONN:
                ax.plot([h[a, 0], h[b, 0]], [h[a, 1], h[b, 1]], color="#2ecc71", lw=1.5)
            ax.scatter(h[:, 0], h[:, 1], s=8, color="#27ae60", zorder=4)
    ax.set_xlim(0, x1 - x0); ax.set_ylim(y1 - y0, 0)
    ax.axis("off")


def vis_good_dislike(person="me", ang="front"):
    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    for i, (cls, ko) in enumerate([("good", "좋다 (코 앞)"), ("dislike", "싫다 (턱 앞)")]):
        name = f"{cls}_{person}_{ang}"
        P, size = load_pose2d(cls, name)
        hands = load_hands2d(cls, name)
        f = pick_sign_frame(P, hands)
        img = read_frame(cls, name, f, size)
        # 얼굴 + 어깨 중심으로 자르기
        cx = np.nanmean(P[f, [0, 11, 12], 0]); cy = P[f, 0, 1]
        half = int(abs(P[f, 11, 0] - P[f, 12, 0]) * 0.9)
        crop = (max(0, int(cx - half)), max(0, int(cy - half * 0.9)),
                min(size[0], int(cx + half)), min(size[1], int(cy + half * 1.1)))
        draw(axes[i, 0], img, P, hands, f, False, crop)
        draw(axes[i, 1], img, P, hands, f, True, crop)
        axes[i, 0].set_title(f"{ko} · 몸 관절 33개만", fontsize=11)
        axes[i, 1].set_title(f"{ko} · 몸 33 + 손 21×2", fontsize=11)
    fig.suptitle("몸 관절만으로는 손이 점 몇 개(손목·엄지·검지·새끼)라 손가락 모양과 코/턱 위치 구분이 약함",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "vis2_good_vs_dislike.png"), dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- 3. 알다 vs 모르다
def vis_know_dontknow(person="me", ang="front", seconds=12):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, (cls, ko, desc) in zip(axes, [("know", "알다", "손바닥으로 가슴을 쓸어내림"),
                                         ("dontknow", "모르다", "손끝으로 가슴을 쓸어올림")]):
        P, size = load_pose2d(cls, f"{cls}_{person}_{ang}")
        n = min(len(P), seconds * 30)
        w = 15 if np.nanstd(P[:n, 15, 1]) > np.nanstd(P[:n, 16, 1]) else 16   # 더 많이 움직이는 손목
        t = np.arange(n) / 30
        y = P[:n, w, 1]
        sh = np.nanmean(P[:n, [11, 12], 1])
        ax.plot(t, y, color="#4a6fa5", lw=1.6, label="움직이는 손목 높이")
        ax.axhline(sh, color="#c0392b", ls="--", lw=1, label="어깨 높이")
        ax.invert_yaxis()
        ax.set_ylabel("화면 y (px, 위가 위쪽)")
        ax.set_title(f"{ko}: {desc}", fontsize=11)
        ax.legend(fontsize=8, loc="lower right")
    axes[-1].set_xlabel("시간 (초)")
    fig.suptitle("같은 가슴 위치, 방향만 반대 — 한 장면(자세)만 보면 비슷하고 '순서'를 봐야 구분됨", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "vis3_know_vs_dontknow.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    vis_angle()
    vis_good_dislike()
    vis_know_dontknow()
    print("saved ->", OUT)
