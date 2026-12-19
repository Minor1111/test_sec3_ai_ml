# scripts/f8_public_clips.py
#
# 공개 수어 영상(한국수어사전, 유튜브 등)을 학습 데이터로 만든다.
#   1) --check   : data/public/sources.csv 를 읽고 빠진 영상·잘못된 구간·클래스별 영상 수(5개 이상) 확인
#   2) --cut     : csv 구간대로 잘라서 data/public/clips/<class>/<이름>.mp4 (30fps 로 맞춤) + manifest.csv
#   3) --extract : 잘린 클립에서 p1 방식 그대로 Pose 3D 33 / Hands 21x2 / Pose 2D 추출
#                  -> data/public/keypoints/{raw_keypoints, raw_hands, raw_pose2d}/<class>/<이름>.npz
#   (셋 다 한 번에: python f8_public_clips.py --cut --extract)
#
# sources.csv 열: file,class,source,url,signer,start_s,end_s,note
#   file    : data/public/videos/ 아래 경로 (예: know/dict_know.mp4)
#   class   : know, dontknow, good, dislike, thanks, rest
#   signer  : 수어자 (같은 사람 영상이 몇 개인지 보기 위해, 비워도 됨)
#   start_s / end_s : 자를 구간(초). 비우면 영상 처음 / 끝까지. 한 영상에서 여러 구간이면 줄을 여러 개.
#   mirror  : (선택 열) 1 이면 좌우를 뒤집어서 저장. 유튜브 "거울모드" 영상(강사가 왼손으로 하는 것처럼 보임)을
#             원래 방향으로 되돌릴 때 씀. 열이 없어도 note 에 "거울" 이 있으면 뒤집음.
#   crop    : (선택 열) "x0 x1 y0 y1" 화면 비율(0~1)로 그 영역만 잘라 씀. 화면 녹화(가운데 영상만)나
#             한 화면에 두 사람이 나오는 영상에서 한 사람만 남길 때 씀. 비우면 화면 전체.
#   "(예시" 로 시작하는 note 의 줄은 건너뜀.
#
# 클립 이름: <class>_<영상 파일 이름>[_<구간 번호>]  (한 영상에서 구간이 여러 개일 때만 번호)
# 영상과 클립(mp4)은 .gitignore 로 레포에 올라가지 않음. 키포인트(npz)와 manifest.csv 만 올림.

import os
import sys
import csv
import argparse
from collections import defaultdict
import numpy as np
import cv2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
from f2_baseline import CLASSES

PUB = os.path.join(ROOT, "data", "public")
SOURCES = os.path.join(PUB, "sources.csv")
VIDEO_DIR = os.path.join(PUB, "videos")
CLIP_DIR = os.path.join(PUB, "clips")
KP_DIR = os.path.join(PUB, "keypoints")
MANIFEST = os.path.join(PUB, "manifest.csv")
TARGET_FPS = 30.0          # 본인/A 평가 영상과 같은 30fps 로 맞춤 (조각 30프레임 = 1초 가 같은 의미가 되게)
MIN_VIDEOS_PER_CLASS = 5   # 과제 조건: 클래스당 서로 다른 영상 5개 이상
WIDTH = 960                # 추출할 때 줄일 너비 (본인/A 영상과 같은 값)


def _num(s):
    s = (s or "").strip()
    return float(s) if s else None


def read_sources():
    rows = []
    with open(SOURCES, encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f), start=2):        # 2 = 머리줄 다음 줄 번호
            r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
            if not r.get("file") or r.get("note", "").startswith("(예시"):
                continue
            r["line"] = i
            r["start"], r["end"] = _num(r.get("start_s")), _num(r.get("end_s"))
            r["mirror"] = r.get("mirror", "") in ("1", "y", "yes", "true") or "거울" in r.get("note", "")
            r["crop"] = [float(v) for v in r.get("crop", "").split()] or None
            rows.append(r)
    # 이름 붙이기: 한 영상에 구간이 여러 개면 _1, _2 ...
    per_file = defaultdict(list)
    for r in rows:
        per_file[(r["file"], r["class"])].append(r)
    for (file, cls), rs in per_file.items():
        stem = os.path.splitext(os.path.basename(file))[0].replace(" ", "_")
        base = stem if stem.startswith(cls + "_") else f"{cls}_{stem}"
        for k, r in enumerate(rs, start=1):
            r["name"] = base if len(rs) == 1 else f"{base}_{k}"
    return rows


def video_info(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return fps, n, size


def check(rows):
    ok = True
    for r in rows:
        path = os.path.join(VIDEO_DIR, r["file"])
        msg = []
        if r["class"] not in CLASSES:
            msg.append(f"class '{r['class']}' 는 {CLASSES} 중 하나여야 함")
        if not os.path.exists(path):
            msg.append(f"영상 없음: {path}")
        else:
            fps, n, size = video_info(path)
            r["fps"], r["dur"] = fps, (n / fps if fps else 0)
            if fps <= 0 or n <= 0:
                msg.append("영상을 열 수 없음 (코덱?)")
            s, e = r["start"] or 0.0, r["end"] if r["end"] is not None else r["dur"]
            if e <= s or e > r["dur"] + 0.5:
                msg.append(f"구간 {s}~{e}초 가 영상 길이 {r['dur']:.1f}초 와 맞지 않음")
            elif e - s < 1.0:
                msg.append(f"구간이 {e - s:.2f}초 로 1초(조각 1개) 보다 짧음 -> 앞뒤를 반복해서 30프레임으로 채움")
        if msg:
            ok = ok and not all("채움" in m for m in msg)
            print(f"  [줄 {r['line']}] {r['file']}: " + " / ".join(msg))

    print("\n클래스별 (서로 다른 영상 수 / 구간 수 / 수어자):")
    for cls in CLASSES:
        rs = [r for r in rows if r["class"] == cls and os.path.exists(os.path.join(VIDEO_DIR, r["file"]))]
        files = {r["file"] for r in rs}
        signers = sorted({r.get("signer") or "?" for r in rs})
        flag = "" if len(files) >= MIN_VIDEOS_PER_CLASS else f"   <- {MIN_VIDEOS_PER_CLASS}개 미만"
        print(f"  {cls:9s} 영상 {len(files):2d}  구간 {len(rs):2d}  수어자 {', '.join(signers)}{flag}")
    if not any(r["class"] == "rest" for r in rows):
        print("  (rest 영상이 없으면 단어 클립 앞뒤의 '손 내린 구간' 조각만 쉬는 동작 학습에 쓰임)")
    return ok


def cut(rows):
    """구간을 잘라 30fps 로 저장. 원본 fps 가 다르면 시각 기준으로 가장 가까운 프레임을 골라 씀."""
    out_rows = []
    for r in rows:
        src = os.path.join(VIDEO_DIR, r["file"])
        if r["class"] not in CLASSES or not os.path.exists(src):
            continue
        cap = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        s = r["start"] or 0.0
        e = r["end"] if r["end"] is not None else n / fps
        a, b = int(round(s * fps)), min(n, int(round(e * fps)))
        if r["crop"]:
            x0, x1, y0, y1 = r["crop"]
            cx0, cx1, cy0, cy1 = int(x0 * W), int(x1 * W), int(y0 * H), int(y1 * H)
            W, H = cx1 - cx0, cy1 - cy0
        frames = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        for _ in range(a, b):
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr[cy0:cy1, cx0:cx1].copy() if r["crop"] else fr)
        cap.release()
        if not frames:
            print(f"  [줄 {r['line']}] {r['file']}: 프레임을 읽지 못함")
            continue
        # 30fps 로 시간 맞추기
        n_out = max(1, int(round(len(frames) / fps * TARGET_FPS)))
        pick = np.minimum(np.round(np.arange(n_out) * fps / TARGET_FPS).astype(int), len(frames) - 1)
        os.makedirs(os.path.join(CLIP_DIR, r["class"]), exist_ok=True)
        out = os.path.join(CLIP_DIR, r["class"], f"{r['name']}.mp4")
        vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), TARGET_FPS, (W, H))
        for i in pick:
            vw.write(cv2.flip(frames[i], 1) if r["mirror"] else frames[i])
        vw.release()
        print(f"  {r['class']:9s} {r['name']:40s} {s:6.2f}~{e:6.2f}s  {fps:4.1f}fps -> {n_out} frames @30{'  (좌우 반전)' if r['mirror'] else ''}")
        out_rows.append({"name": r["name"], "class": r["class"], "signer": r.get("signer", ""),
                         "source": r.get("source", ""), "file": r["file"], "url": r.get("url", ""),
                         "start_s": f"{s:.2f}", "end_s": f"{e:.2f}", "src_fps": f"{fps:.2f}", "mirrored": int(r["mirror"]),
                         "crop": " ".join(f"{v:g}" for v in r["crop"]) if r["crop"] else "",
                         "frames": n_out})
    with open(MANIFEST, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]) if out_rows else ["name"])
        w.writeheader()
        w.writerows(out_rows)
    print(f"saved {len(out_rows)} clips -> {CLIP_DIR}, manifest -> {MANIFEST}")


def extract(skip_existing=True):
    """p1_create_raw_keypoints_local 과 같은 추출 (영상마다 Pose 추적 상태 새로 시작)"""
    import mediapipe as mp
    import p1_create_raw_keypoints_local as p1
    names = None
    if os.path.exists(MANIFEST):     # manifest 에 있는 클립만 (csv 에서 지운 줄의 옛 클립은 무시)
        with open(MANIFEST, encoding="utf-8") as f:
            names = {r["name"] for r in csv.DictReader(f)}
    videos = [v for v in p1.find_videos(CLIP_DIR) if names is None or v[2] in names]
    print(f"Found {len(videos)} clips in {CLIP_DIR}", flush=True)
    for path, cls, name in videos:
        dirs = [os.path.join(KP_DIR, sub, cls) for sub in ("raw_keypoints", "raw_hands", "raw_pose2d")]
        for d in dirs:
            os.makedirs(d, exist_ok=True)
        if skip_existing and os.path.exists(os.path.join(dirs[0], f"{name}.npz")):
            continue
        p1.pose_model = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2,
                                               smooth_landmarks=True, enable_segmentation=False,
                                               min_detection_confidence=0.5, min_tracking_confidence=0.5)
        print(f"[{cls}] {name}", flush=True)
        p1.extract_pose_and_hands(path, *dirs, name, width=WIDTH)
    # 키포인트는 있는데 manifest 에 없는 파일 (csv 에서 지운 줄) 알려 주기
    if names is not None:
        for cls in CLASSES:
            d = os.path.join(KP_DIR, "raw_keypoints", cls)
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if os.path.splitext(f)[0] not in names:
                    print(f"  (manifest 에 없는 옛 키포인트: {cls}/{f} -> 학습에서 제외됨)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", action="store_true")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--redo", action="store_true", help="이미 추출한 클립도 다시 추출")
    args = ap.parse_args()
    rows = read_sources()
    print(f"sources.csv: {len(rows)} 구간")
    ok = check(rows)
    if args.cut:
        if not ok:
            print("\n위 문제를 먼저 고치세요 (문제 없는 줄만 자름).")
        cut(rows)
    if args.extract:
        extract(skip_existing=not args.redo)


if __name__ == "__main__":
    main()
