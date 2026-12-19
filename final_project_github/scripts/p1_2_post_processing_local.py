# scripts/p1_2_post_processing_local.py
#
# p1_2_post_processing.py 의 "직접 녹화한 수어 영상" 버전.
# data/raw_keypoints/<클래스>/*.npz 를 읽어서 두 가지 결과를 만든다.
#
#   1) 제공된 방법 (provided) : 원본 p1_2 의 create_height_corrected_target() 그대로
#   2) 내 방법 (improved)     : 상반신 수어 영상에 맞춘 후처리
#        (0) 2D 보정             : 상체 x,y 를 화면에 실제로 보이는 위치(raw_pose2d)로 맞춤, z 는 3D 추정 유지
#        (1) 수어 구간만 자르기   : 손이 보이고 올라가 있는 구간 + 앞뒤 여유만 남김
#        (2) 손 좌표 보간         : visibility 가 낮은 팔/손 관절은 믿을 만한 프레임 값으로 선형 보간
#        (3) 하체 고정 + 바닥 맞춤 : 화면 밖이라 추측값인 다리를 곧게 선 자세(엉덩이 바로 아래)로 다시 만들고,
#                                    바닥 높이를 프레임마다가 아니라 한 번만 정해서 몸이 뜨지 않게 함
#        (4) 스무딩               : Savitzky-Golay 필터로 떨림 제거
#        (5) 손가락 합치기        : data/raw_hands 의 MediaPipe Hands 손가락(손당 21개)을
#                                    빈 프레임 보간 + 스무딩 후 후처리된 손목 위치에 붙임.
#                                    Pose 의 검지/새끼/엄지 점(17~22)도 더 정확한 Hands 값으로 교체
#
# 결과는 data/processed_local/ 에 저장한다.
#   <이름>_raw.npy                       : 후처리 전 (T,33,3)
#   <이름>_target.npy / _target.csv     : 제공된 방법 (33개)
#   <이름>_improved.npy                 : 내 방법, 몸 33개 (T,33,3)  ← 학습(p2)에 쓰는 형식
#   <이름>_hands.npy                    : 내 방법, 손가락 (T,2,21,3)  [0]=왼손, [1]=오른손
#   <이름>_improved.csv                 : 내 방법, 몸 33 + 왼손 21 + 오른손 21 = 75개 ← Unity 에서 고를 파일
#
# raw_keypoints 바로 아래의 REDRED .npz 파일들은 건드리지 않는다 (하위 폴더만 처리).
#
# 사용법:
#   python p1_2_post_processing_local.py                    # 처리만
#   python p1_2_post_processing_local.py --view Okay        # 처리 후 내 방법 결과를 Viser 로 재생
#   python p1_2_post_processing_local.py --view Okay --raw  # 후처리 전 원본을 재생

import os
import sys
import argparse
from glob import glob
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
for p in (ROOT, SCRIPT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from p1_2_post_processing import (
    create_height_corrected_target,
    export_unity_csv,
    RAW_KEYPOINTS_DIR,
)

OUT_DIR = os.path.join(ROOT, "data", "processed_local")
RAW_HANDS_DIR = os.path.join(ROOT, "data", "raw_hands")
RAW_POSE2D_DIR = os.path.join(ROOT, "data", "raw_pose2d")

# BlazePose landmark index
L_HIP, R_HIP = 23, 24
L_WRIST, R_WRIST = 15, 16
ARM_JOINTS = list(range(13, 23))   # 팔꿈치(13,14), 손목(15,16), 손가락 끝(17~22)
UPPER_BODY = list(range(0, 23))    # 얼굴, 어깨, 팔, 손 (2D 보정 대상)
LEG_JOINTS = list(range(25, 33))   # 무릎, 발목, 뒤꿈치, 발끝
FEET = [27, 28, 29, 30, 31, 32]

# 파라미터 (보고서에 그대로 적을 값들)
VIS_THRESHOLD = 0.5      # 이보다 낮으면 "추측값" 으로 보고 버림
RAISE_THRESHOLD = 0.15   # 손목이 엉덩이보다 이만큼(m) 위에 있으면 "수어 중"
PAD_FRAMES = 10          # 수어 구간 앞뒤로 남길 여유 프레임
MIN_FRAMES = 30          # 학습 창 길이(SEQ_LENGTH) 이상은 남기기
SMOOTH_WINDOW = 9        # Savitzky-Golay 창 길이 (홀수)
SMOOTH_POLY = 2
MIN_HAND_FRAMES = 10     # 손가락이 이보다 적게 잡힌 손은 쓰지 않음

# Hands(21개) 중 Pose 의 손 점과 같은 위치: Pose 17/18=새끼 MCP, 19/20=검지 MCP, 21/22=엄지 MCP
HAND_TO_POSE = {17: (0, 17), 18: (1, 17), 19: (0, 5), 20: (1, 5), 21: (0, 2), 22: (1, 2)}


def load_raw_keypoints_with_vis(npz_path):
    """원본 loader 와 같지만 visibility 와 프레임 번호도 같이 돌려준다.
    -> pts (T,33,3), vis (T,33), frames (T,)"""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    pts_seq, vis_seq, frames = [], [], []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts_seq.append(group[["x", "y", "z"]].values.astype(float))
        vis_seq.append(group["visibility"].values.astype(float))
        frames.append(int(f))
    return np.array(pts_seq), np.array(vis_seq), np.array(frames)


def load_pose2d(npz_path, frames):
    """raw_pose2d npz -> img (T,33,2) 화면 px 좌표 (없는 프레임은 NaN). 파일이 없으면 None"""
    if not os.path.exists(npz_path):
        return None
    data = np.load(npz_path)["data"]
    img = np.full((len(frames), 33, 2), np.nan)
    pos = {f: i for i, f in enumerate(frames)}
    for frame, lm, x, y, _ in data:
        i = pos.get(int(frame))
        if i is not None:
            img[i, int(lm)] = (x, y)
    return img


def correct_xy_with_image(seq, img):
    """(0) 상체 x,y 를 화면에 실제로 보이는 위치로 보정 (z 는 3D 추정값 유지).
    3D world 좌표는 엉덩이가 화면 밖이면 몸통 기울기까지 추측이라 팔이 실제보다 낮게 나온다.
    화면 2D 좌표는 직접 보이는 값이므로, 어깨 중심을 기준점으로 px -> m 로 바꿔 x,y 를 덮어쓴다.
    px/m 비율은 어깨 너비(화면 px / 3D m)의 전체 중앙값 하나로 고정 (프레임마다 바뀌면 떨림)."""
    if img is None:
        return seq
    out = seq.copy()
    ok = ~np.isnan(img[:, :, 0]).any(axis=1)
    if not ok.any():
        return seq
    sw = np.linalg.norm(seq[:, 11] - seq[:, 12], axis=1)
    si = np.linalg.norm(img[:, 11] - img[:, 12], axis=1)
    scale = np.median(si[ok] / np.maximum(sw[ok], 1e-6))      # px per m
    a_w = (seq[:, 11] + seq[:, 12]) / 2
    a_i = (img[:, 11] + img[:, 12]) / 2
    dx = (img[:, UPPER_BODY, 0] - a_i[:, None, 0]) / scale
    dy = -(img[:, UPPER_BODY, 1] - a_i[:, None, 1]) / scale   # 화면 y 는 아래가 +, world y 는 위가 +
    for t in np.where(ok)[0]:
        out[t, UPPER_BODY, 0] = a_w[t, 0] + dx[t]
        out[t, UPPER_BODY, 1] = a_w[t, 1] + dy[t]
    return out


def load_hands(npz_path, frames):
    """raw_hands npz -> rel (T,2,21,3) 손목 기준 상대좌표 (없는 프레임은 NaN), found (T,2)"""
    T = len(frames)
    rel = np.full((T, 2, 21, 3), np.nan)
    if not os.path.exists(npz_path):
        return rel, np.zeros((T, 2), dtype=bool)
    data = np.load(npz_path)["data"]
    pos = {f: i for i, f in enumerate(frames)}
    for row in data:
        i = pos.get(int(row[0]))
        if i is not None:
            rel[i, int(row[1]), int(row[2])] = row[3:6]
    return rel, ~np.isnan(rel[:, :, 0, 0])


def fill_and_smooth_hands(rel, found):
    """(5) 손가락: 처음~마지막으로 잡힌 프레임 사이의 빈 프레임만 보간하고 스무딩.
    그 바깥(손이 화면 밖으로 내려간 차렷 구간 등)은 데이터 없음으로 둔다.
    -> out (T,2,21,3), valid (T,2) 프레임별로 손가락 데이터가 있는지"""
    out = np.zeros_like(rel)
    valid = np.zeros(found.shape, dtype=bool)
    t = np.arange(len(rel))
    for s in range(2):
        good = found[:, s]
        if good.sum() < MIN_HAND_FRAMES:
            continue   # 몇 프레임만 잡힌 손은 오검출일 가능성이 커서 쓰지 않음
        first, last = np.where(good)[0][[0, -1]]
        inner = slice(first, last + 1)
        for k in range(21):
            for a in range(3):
                out[inner, s, k, a] = np.interp(t[inner], t[good], rel[good, s, k, a])
        out[inner, s] = smooth(out[inner, s])
        valid[inner, s] = True
    return out, valid


def find_signing_range(seq, vis):
    """(1) 손이 보이고(vis) 엉덩이보다 올라가 있는(height) 프레임의 처음~끝 + 여유."""
    T = len(seq)
    hip_y = seq[:, [L_HIP, R_HIP], 1].mean(axis=1)
    active = np.zeros(T, dtype=bool)
    for w in (L_WRIST, R_WRIST):
        active |= (vis[:, w] > VIS_THRESHOLD) & (seq[:, w, 1] - hip_y > RAISE_THRESHOLD)

    if not active.any():
        return 0, T  # 수어 구간을 못 찾으면 자르지 않음

    idx = np.where(active)[0]
    start, end = max(0, idx[0] - PAD_FRAMES), min(T, idx[-1] + 1 + PAD_FRAMES)

    # 너무 짧으면 양쪽으로 늘려서 최소 MIN_FRAMES 확보
    while end - start < min(MIN_FRAMES, T):
        if start > 0:
            start -= 1
        if end - start < MIN_FRAMES and end < T:
            end += 1
    return start, end


def interpolate_low_visibility(seq, vis, joints):
    """(2) visibility 낮은 관절 좌표를 믿을 만한 프레임 사이 선형 보간으로 대체.
    처음/마지막 믿을 만한 프레임 바깥은 보간하지 않는다
    (그렇게 하면 손이 올라오기 전부터 손이 떠 있는 것처럼 값이 늘어진다)."""
    out = seq.copy()
    t = np.arange(len(seq))
    for j in joints:
        good = vis[:, j] > VIS_THRESHOLD
        if good.sum() < 2:
            continue  # 믿을 만한 값이 거의 없으면 그대로 둠
        first, last = np.where(good)[0][[0, -1]]
        inner = slice(first, last + 1)
        for axis in range(3):
            out[inner, j, axis] = np.interp(t[inner], t[good], seq[good, j, axis])
    return out


def fix_lower_body_and_ground(seq):
    """(3) 다리를 곧게 선 자세로 다시 만들고, 바닥을 한 번만 맞춘다.
    상반신 영상에서는 다리가 화면 밖이라 MediaPipe 가 다리를 추측한다(무릎이 굽거나 몸이 기울어 보임).
    수어는 서서 하는 동작이므로 엉덩이 바로 아래로 무릎·발목을 놓고, 발끝은 몸 앞쪽을 향하게 한다.
    또 제공된 방법은 매 프레임 발 높이로 바닥을 맞춰서 몸이 위아래로 뛰므로, 바닥은 한 번만 정한다."""
    out = seq.copy()

    # 다리 길이: 추측값이지만 비율 정도는 쓸 만하므로 중앙값을 쓰고 사람 범위로 제한 (m)
    thigh = float(np.clip(np.median(np.linalg.norm(seq[:, [25, 26]] - seq[:, [23, 24]], axis=-1)), 0.35, 0.50))
    shin = float(np.clip(np.median(np.linalg.norm(seq[:, [27, 28]] - seq[:, [25, 26]], axis=-1)), 0.33, 0.48))

    down = np.array([0.0, -1.0, 0.0])
    hip_c = seq[:, [L_HIP, R_HIP]].mean(axis=1)
    fwd = seq[:, 0] - hip_c                          # 코 쪽 = 몸 앞
    fwd[:, 1] = 0.0                                  # 수평 성분만
    fwd /= np.maximum(np.linalg.norm(fwd, axis=1, keepdims=True), 1e-6)
    fwd = np.median(fwd, axis=0)                     # 앞 방향은 한 번만 (프레임마다 흔들리지 않게)
    fwd /= max(np.linalg.norm(fwd), 1e-6)

    for hip, knee, ankle, heel, toe in ((23, 25, 27, 29, 31), (24, 26, 28, 30, 32)):
        out[:, knee] = seq[:, hip] + down * thigh
        out[:, ankle] = out[:, knee] + down * shin
        out[:, heel] = out[:, ankle] + down * 0.05 - fwd * 0.05
        out[:, toe] = out[:, ankle] + down * 0.07 + fwd * 0.15

    ground = np.median(out[:, FEET, 1].min(axis=1))  # 바닥 높이 하나로 고정
    out[:, :, 1] -= ground
    return out


def smooth(seq):
    """(4) 시간 축 Savitzky-Golay 스무딩."""
    win = min(SMOOTH_WINDOW, len(seq) if len(seq) % 2 else len(seq) - 1)
    if win <= SMOOTH_POLY:
        return seq
    return savgol_filter(seq, window_length=win, polyorder=SMOOTH_POLY, axis=0)


def improve_sign_motion(raw_seq, vis):
    start, end = find_signing_range(raw_seq, vis)
    seq, v = raw_seq[start:end], vis[start:end]
    seq = interpolate_low_visibility(seq, v, ARM_JOINTS)
    seq = fix_lower_body_and_ground(seq)
    seq = smooth(seq)
    return seq, (start, end)


def attach_hands(body, hand_rel, valid):
    """(5) 손가락 상대좌표를 후처리된 손목 위치에 붙이고, Pose 의 손 점(17~22)을 교체.
    body (T,33,3), hand_rel (T,2,21,3), valid (T,2) -> body (T,33,3), hands (T,2,21,3)
    손가락 데이터가 없는 프레임은 모든 점을 손목에 겹쳐 둔다
    (Unity 에서 길이 0 이면 손가락을 기본 모양으로 둠), Pose 손 점도 원래 값을 유지."""
    body = body.copy()
    hands = body[:, [L_WRIST, R_WRIST]][:, :, None, :] + hand_rel * valid[:, :, None, None]
    for pose_j, (s, k) in HAND_TO_POSE.items():
        m = valid[:, s]
        body[m, pose_j] = hands[m, s, k]
    return body, hands


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", help="처리 후 Viser 로 재생할 영상 이름 (예: Okay)")
    parser.add_argument("--raw", action="store_true", help="--view 와 함께 쓰면 후처리 전 원본을 재생")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    paths = sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "*", "*.npz")))
    print(f"Found {len(paths)} keypoint files in class folders of {RAW_KEYPOINTS_DIR}")

    for path in paths:
        class_name = os.path.basename(os.path.dirname(path))
        base = os.path.splitext(os.path.basename(path))[0]

        raw_seq, vis, frames = load_raw_keypoints_with_vis(path)  # (T,33,3), (T,33), (T,)
        if raw_seq.ndim != 3 or len(raw_seq) == 0:
            print(f"[SKIP] [{class_name}] {base}: 사람이 검출된 프레임이 없어 건너뜀")
            continue

        provided = create_height_corrected_target(raw_seq)
        img = load_pose2d(os.path.join(RAW_POSE2D_DIR, class_name, f"{base}.npz"), frames)
        corrected = correct_xy_with_image(raw_seq, img)
        improved, (s, e) = improve_sign_motion(corrected, vis)

        hand_rel, found = load_hands(os.path.join(RAW_HANDS_DIR, class_name, f"{base}.npz"), frames)
        hand_rel, valid = fill_and_smooth_hands(hand_rel, found)
        improved, hands = attach_hands(improved, hand_rel[s:e], valid[s:e])

        np.save(os.path.join(OUT_DIR, f"{base}_raw.npy"), raw_seq)
        np.save(os.path.join(OUT_DIR, f"{base}_vis.npy"), vis)
        np.save(os.path.join(OUT_DIR, f"{base}_target.npy"), provided)
        np.save(os.path.join(OUT_DIR, f"{base}_improved.npy"), improved)
        np.save(os.path.join(OUT_DIR, f"{base}_hands.npy"), hands)
        np.save(os.path.join(OUT_DIR, f"{base}_range.npy"), np.array([s, e]))
        export_unity_csv(provided, os.path.join(OUT_DIR, f"{base}_target.csv"))
        # Unity 용: 몸 33 + 왼손 21 + 오른손 21 = 75개
        export_unity_csv(np.concatenate([improved, hands[:, 0], hands[:, 1]], axis=1),
                         os.path.join(OUT_DIR, f"{base}_improved.csv"))

        note = "" if e - s >= MIN_FRAMES else f"  (주의: {MIN_FRAMES}프레임보다 짧음)"
        seg_found = found[s:e]
        print(f"[OK] [{class_name}] {base}: {len(raw_seq)} frames -> 수어 구간 {s}~{e - 1} ({e - s} frames){note}")
        print(f"     손가락 검출 (구간 안): 왼손 {seg_found[:, 0].sum()}, 오른손 {seg_found[:, 1].sum()} frames\n")

    print(f"Done. Unity 에서 이 폴더를 고르고 *_improved.csv 를 선택하세요 → {OUT_DIR}")

    if args.view:
        from utils.viser_test import PoseViser
        suffix = "raw" if args.raw else "improved"
        motion = np.load(os.path.join(OUT_DIR, f"{args.view}_{suffix}.npy"))
        PoseViser(fps=30).play_sequence(motion)


if __name__ == "__main__":
    main()
