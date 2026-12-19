# scripts/p1_create_raw_keypoints_local.py
#
# p1_create_raw_keypoints.py 의 "직접 녹화한 영상" 버전.
# YouTube 다운로드 대신 data/my_videos 안의 영상 파일을 읽어서
#   1) BlazePose 3D 키포인트 (33개)   -> data/raw_keypoints/<클래스>/<영상이름>.npz   (원본과 같은 형식)
#   2) MediaPipe Hands 손가락 (손당 21개) -> data/raw_hands/<클래스>/<영상이름>.npz
#   3) Pose 의 화면상 2D 위치 (px)        -> data/raw_pose2d/<클래스>/<영상이름>.npz
# 를 같은 프레임에서 함께 뽑는다.
#
# 손가락을 따로 저장하는 이유: p2_create_dataset.py 등 기존 코드는 (T,33,3) 을 가정하므로
# raw_keypoints 형식은 그대로 두고, 손가락은 후처리 단계에서 합친다.
#
# 영상 넣는 방법 (둘 중 편한 쪽):
#   1) data/my_videos/Okay.mp4           -> 파일 이름이 곧 클래스  -> raw_keypoints/Okay/Okay.npz
#   2) data/my_videos/Okay/okay_01.mp4   -> 폴더 이름이 클래스     -> raw_keypoints/Okay/okay_01.npz
#
# Pose 모델 설정은 원본 p1 의 pose_model 을 그대로 가져다 쓴다. (원본 파일은 수정하지 않음)

import os
import sys
from glob import glob
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from p1_create_raw_keypoints import pose_model, RAW_KEYPOINT_DIR

MY_VIDEO_DIR = os.path.join(ROOT, "data", "my_videos")
RAW_HANDS_DIR = os.path.join(ROOT, "data", "raw_hands")
RAW_POSE2D_DIR = os.path.join(ROOT, "data", "raw_pose2d")
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")
EDGE_MARGIN = 0.02   # 손 점이 화면 끝 2% 안에 있으면 잘린 손으로 보고 버림

POSE_WRIST = {0: 15, 1: 16}   # side 0 = 사람의 왼손, 1 = 오른손 (BlazePose 기준)


def find_videos(video_dir):
    """Return [(video_path, class_name, name), ...]"""
    items = []
    for path in sorted(glob(os.path.join(video_dir, "**", "*"), recursive=True)):
        if not path.lower().endswith(VIDEO_EXTS):
            continue
        name = os.path.splitext(os.path.basename(path))[0]
        parent = os.path.dirname(path)
        # my_videos 바로 아래 파일이면 파일 이름을, 하위 폴더 안이면 폴더 이름을 클래스로 쓴다
        class_name = name if os.path.samefile(parent, video_dir) else os.path.basename(parent)
        items.append((path, class_name, name))
    return items


def assign_hands_to_sides(pose_img, hand_imgs):
    """검출된 손들을 Pose 의 왼/오른 손목과 화면상 거리로 짝지음.
    (Hands 의 Left/Right 라벨은 셀카(좌우반전) 영상 기준이라 그대로 쓰면 뒤바뀔 수 있음)
    return {side: hand_index}"""
    result = {}
    used = set()
    pairs = []
    for side, pw in POSE_WRIST.items():
        p = np.array([pose_img[pw].x, pose_img[pw].y])
        for h, lm in enumerate(hand_imgs):
            w = np.array([lm.landmark[0].x, lm.landmark[0].y])
            pairs.append((np.linalg.norm(p - w), side, h))
    for _, side, h in sorted(pairs):
        if side not in result and h not in used:
            result[side] = h
            used.add(h)
    return result


def palm_facing_2d(img, side):
    """화면 2D 로 본 손바닥 방향.
    (검지 첫마디 - 손목) x (새끼 첫마디 - 손목) 의 부호로 손바닥이 보이는지 손등이 보이는지 알 수 있다
    (왼손/오른손이 정해져 있을 때). Hands 3D 는 이걸 가끔 반대로 알기 때문에 후처리에서 바로잡는 데 쓴다.
    return: (sin 값: 0 에 가까울수록 손이 옆면이라 판단이 애매함, 손바닥이 카메라 쪽이면 1 아니면 0)"""
    v1, v2 = img[5] - img[0], img[17] - img[0]
    cross2 = v1[0] * v2[1] - v1[1] * v2[0]
    sin2 = cross2 / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-9)
    palm_to_cam = (cross2 < 0) if side == 1 else (cross2 > 0)
    return float(sin2), float(palm_to_cam)


def extract_pose_and_hands(video_path, pose_dir, hands_dir, pose2d_dir, name, width=None):
    cap = cv2.VideoCapture(video_path)
    hands_model = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width and W > width:
        W, H = width, int(round(H * width / W))
    pose_rows, hand_rows, pose2d_rows = [], [], []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame.shape[1] != W:
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            # ---- Pose: 원본 p1 과 완전히 같은 형식 ----
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx, "landmark": i,
                    "x": lm.x, "y": -lm.y, "z": lm.z,   # flip for unity-like coords
                    "visibility": lm.visibility,
                })

            # ---- Pose 2D: 화면에 실제로 보이는 위치 (px). 후처리에서 팔 높이 보정에 사용 ----
            if res.pose_landmarks:
                for i, lm in enumerate(res.pose_landmarks.landmark):
                    pose2d_rows.append([frame_idx, i, lm.x * W, lm.y * H, lm.visibility])

            # ---- Hands: 손목 기준 상대 좌표 (m) ----
            hres = hands_model.process(rgb)
            if hres.multi_hand_world_landmarks and res.pose_landmarks:
                sides = assign_hands_to_sides(res.pose_landmarks.landmark, hres.multi_hand_landmarks)
                for side, h in sides.items():
                    # 화면 가장자리에 걸려 잘린 손은 손가락 모양이 틀어지므로 버림
                    img = hres.multi_hand_landmarks[h].landmark
                    xs, ys = [l.x for l in img], [l.y for l in img]
                    if min(xs) < EDGE_MARGIN or max(xs) > 1 - EDGE_MARGIN or \
                       min(ys) < EDGE_MARGIN or max(ys) > 1 - EDGE_MARGIN:
                        continue
                    score = hres.multi_handedness[h].classification[0].score
                    img_xy = np.array([[l.x, l.y] for l in img])
                    world = np.array([[l.x, l.y, l.z] for l in hres.multi_hand_world_landmarks[h].landmark])
                    sin2, palm2d = palm_facing_2d(img_xy, side)
                    rel = world - world[0]
                    for k in range(21):
                        hand_rows.append([frame_idx, side, k,
                                          rel[k, 0], -rel[k, 1], rel[k, 2], score, sin2, palm2d,
                                          img_xy[k, 0] * W, img_xy[k, 1] * H])

        frame_idx += 1

    cap.release()
    hands_model.close()

    np.savez(os.path.join(pose_dir, f"{name}.npz"), data=pd.DataFrame(pose_rows).to_numpy())
    np.savez(os.path.join(hands_dir, f"{name}.npz"),
             # frame, side, k, x, y, z, score, sin2(2D 손바닥 판단 확신도), palm2d(2D 로 본 손바닥이 카메라 쪽이면 1),
             # x_px, y_px (화면 2D 위치: 손가락이 펴졌는지 판단에 사용)
             data=np.array(hand_rows, dtype=float).reshape(-1, 11))
    np.savez(os.path.join(pose2d_dir, f"{name}.npz"),
             data=np.array(pose2d_rows, dtype=float).reshape(-1, 5),  # frame, landmark, x_px, y_px, vis
             size=np.array([W, H]))

    pose_frames = len({r["frame"] for r in pose_rows})
    hand_frames = {s: len({int(r[0]) for r in hand_rows if r[1] == s}) for s in (0, 1)}
    print(f"   pose frames: {pose_frames} / {frame_idx}, "
          f"hand frames: left {hand_frames[0]}, right {hand_frames[1]}")


def main():
    """기본: data/my_videos -> data/raw_keypoints, raw_hands, raw_pose2d (A3 와 같음)
    파이널:  --video-dir data/final/clips --out data/final/keypoints --width 960
             -> data/final/keypoints/{raw_keypoints, raw_hands, raw_pose2d}/<class>/"""
    import argparse
    global pose_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", default=MY_VIDEO_DIR)
    ap.add_argument("--out", default=None, help="결과 폴더 (안에 raw_keypoints, raw_hands, raw_pose2d 를 만듦)")
    ap.add_argument("--width", type=int, default=None, help="이 너비로 줄여서 처리 (속도용)")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    if args.out:
        kp_root = os.path.join(args.out, "raw_keypoints")
        hd_root = os.path.join(args.out, "raw_hands")
        p2_root = os.path.join(args.out, "raw_pose2d")
    else:
        kp_root, hd_root, p2_root = RAW_KEYPOINT_DIR, RAW_HANDS_DIR, RAW_POSE2D_DIR

    os.makedirs(args.video_dir, exist_ok=True)
    videos = find_videos(args.video_dir)
    if not videos:
        print(f"No videos found in {args.video_dir}")
        return

    print(f"Found {len(videos)} videos in {args.video_dir}", flush=True)
    for video_path, class_name, name in videos:
        pose_dir = os.path.join(kp_root, class_name)
        hands_dir = os.path.join(hd_root, class_name)
        pose2d_dir = os.path.join(p2_root, class_name)
        for d in (pose_dir, hands_dir, pose2d_dir):
            os.makedirs(d, exist_ok=True)
        if args.skip_existing and os.path.exists(os.path.join(pose_dir, f"{name}.npz")):
            print(f"[{class_name}] {name}: skip (exists)", flush=True)
            continue
        if args.out:
            # 영상마다 Pose 추적 상태를 새로 시작 (앞 영상의 추적이 다음 영상 첫 프레임에 남지 않게)
            pose_model = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2,
                                                smooth_landmarks=True, enable_segmentation=False,
                                                min_detection_confidence=0.5, min_tracking_confidence=0.5)
        print(f"[{class_name}] {os.path.basename(video_path)}", flush=True)
        extract_pose_and_hands(video_path, pose_dir, hands_dir, pose2d_dir, name, width=args.width)

    print(f"Saved pose  -> {kp_root}\\<class>\\")
    print(f"Saved hands -> {hd_root}\\<class>\\")


if __name__ == "__main__":
    main()
