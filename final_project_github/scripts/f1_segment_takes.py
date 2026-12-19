# scripts/f1_segment_takes.py
#
# 한 영상(5단어 × 10회 연속 촬영)을 단어별 클립으로 나눈다.  (f0_track_takes.py 다음 단계)
#
#   1) 반복 찾기 : 손목이 엉덩이→어깨 사이에서 얼마나 올라왔는지(raise)를 재고,
#                 사람·각도마다 다른 "쉬는 자세 높이"(6초 구간의 하위 10%)를 빼서 손을 든 구간을 반복 1회로 셈
#   2) 단어 배정 : 반복마다 동작 프레임을 눈으로 확인해서 data/final/segments/word_map.json 에 적어 둠
#                 (손 높이만으로는 사람·각도마다 달라 자동 구분이 틀렸음)
#   3) 자르기    : 단어마다 [첫 반복 시작 - 0.4초, 마지막 반복 끝 + 0.4초] 를 한 클립으로 저장
#                 쉬는 동작(rest) = 손을 내리고 있던 구간 + 수어가 아닌 동작(팔 뻗기, 머리 만지기 등)
#
# 사용법:
#   python f1_segment_takes.py --reps    # 반복 찾기 + 반복별 프레임 모음 이미지 (word_map 작성용)
#   python f1_segment_takes.py           # word_map 대로 타임라인 그림 (확인용)
#   python f1_segment_takes.py --cut     # 실제로 잘라서 data/final/clips/<class>/<class>_<사람>_<각도>.mp4

import os
import json
import argparse
from glob import glob
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d, percentile_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAKE_DIR = os.path.join(ROOT, "data", "final", "raw_takes")
TRACK_DIR = os.path.join(ROOT, "data", "final", "track")
SEG_DIR = os.path.join(ROOT, "data", "final", "segments")
CLIP_DIR = os.path.join(ROOT, "data", "final", "clips")
WORD_MAP = os.path.join(SEG_DIR, "word_map.json")


def use_test_dirs():
    """--test: 평가용 촬영 (test_raw_takes -> test_track, test_segments/word_map.json, test_clips)"""
    global TAKE_DIR, TRACK_DIR, SEG_DIR, CLIP_DIR, WORD_MAP
    TAKE_DIR = os.path.join(ROOT, "data", "final", "test_raw_takes")
    TRACK_DIR = os.path.join(ROOT, "data", "final", "test_track")
    SEG_DIR = os.path.join(ROOT, "data", "final", "test_segments")
    CLIP_DIR = os.path.join(ROOT, "data", "final", "test_clips")
    WORD_MAP = os.path.join(SEG_DIR, "word_map.json")

WORDS = ["know", "dontknow", "good", "dislike", "thanks"]          # 촬영 순서
WORDS_KO = {"know": "알다", "dontknow": "모르다", "good": "좋다", "dislike": "싫다", "thanks": "감사합니다", "rest": "쉬는 동작"}
COLORS = {"know": "#1f77b4", "dontknow": "#17becf", "good": "#d62728", "dislike": "#ff7f0e", "thanks": "#2ca02c"}

ON_LEVEL = 0.25       # 쉬는 자세보다 이만큼(몸통 길이 비율) 손이 올라가면 동작 중
MIN_REP_S = 0.30      # 이보다 짧은 구간은 무시
MERGE_GAP_S = 0.25    # 이보다 짧게 손이 내려갔다 올라오면 같은 반복 (두 번 쓸어내리기 등)
REST_LEVEL = 0.08     # 쉬는 자세 + 이 값보다 낮으면 쉬는 중
REST_MIN_S = 0.6      # 쉬는 동작으로 쓸 최소 길이
PAD_S = 0.4           # 단어 클립 앞뒤 여유


def activity(name):
    tr = np.load(os.path.join(TRACK_DIR, f"{name}.npz"))
    img, fps = tr["img"], float(tr["fps"])
    y = lambda i: img[:, i, 1]
    sh, hip = (y(11) + y(12)) / 2, (y(23) + y(24)) / 2
    torso, href = np.nanmedian(hip - sh), np.nanmedian(hip)
    act = np.maximum((href - y(16)) / torso, (href - y(15)) / torso)   # 두 손 중 높은 쪽
    act = gaussian_filter1d(np.nan_to_num(act, nan=np.nanmedian(act)), 0.12 * fps)
    rel = act - percentile_filter(act, 10, size=int(6 * fps))         # 쉬는 자세 높이를 뺌
    return img, fps, act, rel


def intervals(mask, min_len):
    out, s = [], None
    for t, v in enumerate(np.append(mask, False)):
        if v and s is None:
            s = t
        elif not v and s is not None:
            if t - s >= min_len:
                out.append([s, t])
            s = None
    return out


def find_reps(rel, fps):
    reps = intervals(rel > ON_LEVEL, MIN_REP_S * fps)
    merged = []
    for a, b in reps:
        if merged and a - merged[-1][1] < MERGE_GAP_S * fps:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged


def rep_sheet(name, reps, img, act):
    """반복마다 손이 가장 높이 올라간 순간 프레임을 모은 이미지 (word_map 작성용)."""
    cap = cv2.VideoCapture(os.path.join(TAKE_DIR, f"{name}.mp4"))
    W, H = int(cap.get(3)), int(cap.get(4))
    cx, ny = np.nanmedian(img[:, 0, 0]) * W, np.nanmedian(img[:, 0, 1]) * H
    hy = np.nanmedian((img[:, 23, 1] + img[:, 24, 1]) / 2) * H
    y0, y1 = int(max(0, ny - 0.22 * H)), int(min(H, hy + 0.04 * H))
    x0, x1 = int(max(0, cx - 0.21 * W)), int(min(W, cx + 0.21 * W))
    fps = cap.get(5)
    tiles = []
    for i, (a, b) in enumerate(reps):
        cap.set(1, int(a + np.argmax(act[a:b])))
        ok, fr = cap.read()
        t = cv2.resize(fr[y0:y1, x0:x1], (150, int(150 * (y1 - y0) / (x1 - x0))))
        cv2.rectangle(t, (0, 0), (150, 16), (255, 255, 255), -1)
        cv2.putText(t, f"{i} {a / fps:.0f}s", (2, 12), 0, 0.42, (0, 0, 0), 1)
        tiles.append(t)
    while len(tiles) % 10:
        tiles.append(np.full_like(tiles[0], 255))
    sheet = np.vstack([np.hstack(tiles[k:k + 10]) for k in range(0, len(tiles), 10)])
    cv2.imwrite(os.path.join(SEG_DIR, f"{name}_reps.jpg"), sheet)


def word_spans(name, reps, fps, total):
    """word_map -> {단어: (시작 프레임, 끝 프레임, 반복 수)}, 수어 아닌 반복 목록"""
    wm = json.load(open(WORD_MAP, encoding="utf-8"))[name]
    pad = int(PAD_S * fps)
    spans = {}
    for w in WORDS:
        spec = wm.get(w)
        if spec is None:
            continue
        if isinstance(spec, dict):                       # 초 단위로 지정
            a, b = int(spec["seconds"][0] * fps), int(spec["seconds"][1] * fps)
            n = sum(1 for s, e in reps if s >= a and e <= b)
            spans[w] = (a, b, n)
        else:
            i0, i1 = spec
            spans[w] = (max(0, reps[i0][0] - pad), min(total, reps[i1][1] + pad), i1 - i0 + 1)
    non_sign = [reps[i] for i in wm.get("non_sign", [])]
    return spans, non_sign


def rest_spans(name, rel, fps):
    """손을 내리고 있던 구간. 단어 클립과 겹쳐도 됨 (반복 사이 차렷도 쉬는 동작이므로).
    word_map 의 no_rest_seconds(손을 안 내리고 수어를 이어 하던 구간)는 뺌."""
    wm = json.load(open(WORD_MAP, encoding="utf-8"))[name]
    banned = [(int(a * fps), int(b * fps)) for a, b in wm.get("no_rest_seconds", [])]
    edge = int(0.15 * fps)
    out = []
    for a, b in intervals(rel < REST_LEVEL, REST_MIN_S * fps):
        a, b = a + edge, b - edge
        if not any(a < bb and b > ba for ba, bb in banned):
            out.append([a, b])
    return out


def plot(name, fps, act, spans, rests, non_sign):
    t = np.arange(len(act)) / fps
    fig, ax = plt.subplots(figsize=(18, 3.0))
    ax.plot(t, act, color="#333", lw=0.8)
    for w, (a, b, n) in spans.items():
        ax.axvspan(a / fps, b / fps, color=COLORS[w], alpha=0.3, lw=0)
        ax.text((a + b) / 2 / fps, act.max() * 1.02, f"{WORDS_KO[w]} {n}회", ha="center",
                color=COLORS[w], fontsize=11, fontweight="bold")
    for a, b in rests:
        ax.plot([a / fps, b / fps], [act.min() - 0.15] * 2, color="#8c564b", lw=3)
    for a, b in non_sign:
        ax.axvspan(a / fps, b / fps, color="#999", alpha=0.5, lw=0, hatch="///")
    ax.set_xlim(0, t[-1])
    ax.set_ylim(act.min() - 0.3, act.max() * 1.15)
    ax.set_xlabel("초")
    ax.set_title(f"{name}  (색: 단어 클립, 회색 빗금: 수어 아닌 동작 → 쉬는 동작, 갈색 선: 쉬는 동작)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(SEG_DIR, f"{name}_timeline.png"), dpi=85)
    plt.close(fig)


def write_clip(cap, ranges, out, fps, size):
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n = 0
    for a, b in ranges:
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        for _ in range(b - a):
            ok, fr = cap.read()
            if not ok:
                break
            vw.write(fr)
            n += 1
    vw.release()
    return n


def cut(name, fps, spans, rests, non_sign):
    person, angle = name.split("_")
    cap = cv2.VideoCapture(os.path.join(TAKE_DIR, f"{name}.mp4"))
    size = (int(cap.get(3)), int(cap.get(4)))
    jobs = [(w, [[a, b]]) for w, (a, b, _) in spans.items()]
    jobs.append(("rest", sorted(rests + non_sign)))
    for cls, ranges in jobs:
        os.makedirs(os.path.join(CLIP_DIR, cls), exist_ok=True)
        out = os.path.join(CLIP_DIR, cls, f"{cls}_{person}_{angle}.mp4")
        n = write_clip(cap, ranges, out, fps, size)
        print(f"   {cls:9s} {n / fps:6.1f}s -> {os.path.relpath(out, ROOT)}")
    cap.release()


def main():
    plt.rcParams["font.family"] = "Malgun Gothic"
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", action="store_true", help="반복 찾기 + 프레임 모음 이미지만")
    ap.add_argument("--cut", action="store_true", help="word_map 대로 클립 저장")
    ap.add_argument("--test", action="store_true", help="평가용 촬영 폴더(test_*)를 처리")
    ap.add_argument("names", nargs="*")
    args = ap.parse_args()
    if args.test:
        use_test_dirs()
    os.makedirs(SEG_DIR, exist_ok=True)
    names = args.names or [os.path.splitext(os.path.basename(p))[0]
                           for p in sorted(glob(os.path.join(TRACK_DIR, "*.npz")))]
    for n in names:
        img, fps, act, rel = activity(n)
        reps = find_reps(rel, fps)
        json.dump({"fps": fps, "reps": reps}, open(os.path.join(TRACK_DIR, f"{n}_reps.json"), "w"))
        if args.reps:
            rep_sheet(n, reps, img, act)
            print(f"[{n}] {len(reps)} reps -> segments/{n}_reps.jpg")
            continue
        spans, non_sign = word_spans(n, reps, fps, len(act))
        rests = rest_spans(n, rel, fps)
        plot(n, fps, act, spans, rests, non_sign)
        rest_s = sum(b - a for a, b in rests + non_sign) / fps
        print(f"[{n}] " + ", ".join(f"{WORDS_KO[w]} {s[2]}회" for w, s in spans.items()) + f", 쉬는 동작 {rest_s:.0f}초")
        if args.cut:
            cut(n, fps, spans, rests, non_sign)


if __name__ == "__main__":
    main()
