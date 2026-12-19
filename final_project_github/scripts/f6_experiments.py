# scripts/f6_experiments.py
#
# 개선 실험: 학습 = 공개 수어 영상 (data/public/keypoints, f8_public_clips.py 로 만듦)
#            평가 = 본인/A 가 찍은 47개 클립 (학습에 한 번도 안 씀)
#                   dev35  = data/final/keypoints       (본인·A × 정면·왼쪽·오른쪽, 단어당 10회 반복)
#                   test12 = data/final/test_keypoints  (다른 날·장소·옷, 단어당 1회)
#
# 실험 고르기 규칙: 설정 비교는 dev35 정확도로 하고, test12 는 마지막에 확인만 함
#                   (47개 전부로 고르면 평가 데이터에 맞춰 고르는 셈이라 점수가 부풀려짐).
#
# 학습 설정 기본값은 수업 코드 그대로: 30프레임 조각 / 15 간격 (p2), Adam lr 1e-3, batch 16, 30 epoch (p3),
# 시드 3개, 마지막 epoch 모델로 평가 (검증 점수로 epoch 를 고르지 않음).
#
# 평가 기준 (모든 실험에 같게 고정):
#   - 평가 조각은 항상 30프레임 / 15 간격
#   - 단어 클립 안의 "대기 조각" (30프레임 중 손목이 어깨-25cm 보다 위인 프레임이 20% 미만 = 손 내리고 쉬는 중)
#     은 정답을 "쉬는 동작" 으로 둠 (실제로 그렇게 보이므로). 예전 E5 에서 찾은 문제.
#   - window : 모든 조각 정확도
#   - sign   : 단어 클립의 동작 중 조각만 (단어를 맞히는 능력)
#   - video  : 클립마다 동작 중 조각 확률 평균 -> 한 단어 (rest 클립은 모든 조각)
#
# 실험 (한 번에 하나씩 바꿈, 앞 단계에서 좋았던 것을 이어받음):
#   E0 기본선   : 수업 ActionMLP + 원본 몸 33관절
#   E1 pp       : A3 후처리 (2D 보정 + 팔·손 저신뢰 보간 + 스무딩)
#   E2 align    : + 몸 방향 정렬 (어깨선 정면, 어깨 중심 원점, 어깨 너비로 크기) — 촬영 각도·체격 차이 제거
#   E3 hands    : + 손 관절 21×2 (75관절)
#   E4 LSTM     : 모델 MLP -> LSTM
#   E5 idle     : 학습 클립의 대기 조각 이름표를 "쉬는 동작"으로 (rest) / 학습에서 빼기 (drop)
#   E6 stride   : 학습 조각 간격 15 -> 5 / 3 (적은 데이터 대응: 같은 영상에서 조각 3~5배)
#   E7 aug      : 학습 데이터 증강 (적은 데이터 대응)
#                   geo   = 세로축 회전 ±15°, 크기 0.9~1.1배, 좌표 잡음
#                   speed = 영상을 0.8배 / 1.25배 속도로 늘이고 줄인 복사본 추가 (사람마다 빠르기 다름)
#                   mirror= 좌우 반전 (왼손잡이처럼) 50%
#
# 사용법 (scripts 폴더):
#   python f6_experiments.py                  # 전체
#   python f6_experiments.py --only E0 E1     # 일부 (기존 experiments.json 에 합침)
#   python f6_experiments.py --list           # 실험 목록만
#
# 결과: data/final/results/public/experiments.json, experiments_summary.png, experiments_confusion.png

import os
import sys
import csv
import json
import time
import argparse
from glob import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from p2_create_dataset import SEQ_LENGTH, STRIDE
from p3_train_mlp import ActionMLP, BATCH_SIZE, EPOCHS, LEARNING_RATE
from p1_2_post_processing_local import (load_raw_keypoints_with_vis, load_pose2d, correct_xy_with_image,
                                         interpolate_low_visibility, smooth, load_hands, fill_and_smooth_hands,
                                         attach_hands, ARM_JOINTS)
from f2_baseline import CLASSES, CLASS_KO, SEEDS, confusion

ROOT = os.path.dirname(SCRIPT_DIR)
KP = os.path.join(ROOT, "data", "final", "keypoints")             # 평가 dev35
TEST_KP = os.path.join(ROOT, "data", "final", "test_keypoints")   # 평가 test12
PUBLIC_KP = os.path.join(ROOT, "data", "public", "keypoints")     # 학습
PUBLIC_MANIFEST = os.path.join(ROOT, "data", "public", "manifest.csv")
OUT_DIR = os.path.join(ROOT, "data", "final", "results", "public")
EVAL_SETS = [("dev35", KP), ("test12", TEST_KP)]
CACHE_DIR = os.path.join(ROOT, "data", "final", "cache")

REST = CLASSES.index("rest")
IDLE_BELOW_SHOULDER = 0.25   # m: 손목이 어깨보다 이만큼 아래보다 낮으면 "손 내림"
IDLE_MAX_UP_RATIO = 0.2      # 조각 30프레임 중 손 올린 프레임이 이 비율 미만이면 대기 조각


def cfg(name, desc, pp="raw", align=False, hands=False, model="mlp", idle="none", stride=STRIDE, aug=(), upper=False,
        balance=0.0, handfeat=False):
    return dict(name=name, desc=desc, pp=pp, align=align, hands=hands, model=model, idle=idle,
                stride=stride, aug=tuple(aug), upper=upper, balance=balance, handfeat=handfeat)


_L = dict(pp="pp", align=True, hands=True, model="lstm")   # E4 까지 쌓은 입력 + LSTM
CONFIGS = [
    cfg("E0 baseline",   "수업 MLP + 원본 몸 33관절"),
    cfg("E1 pp",         "+ A3 후처리", pp="pp"),
    cfg("E2 align",      "+ 몸 방향 정렬", pp="pp", align=True),
    cfg("E3 hands",      "+ 손 관절 (75)", pp="pp", align=True, hands=True),
    cfg("E4 LSTM",       "모델 MLP -> LSTM", **_L),
    cfg("E5 idle drop",  "학습 대기 조각 빼기", **_L, idle="drop"),
    cfg("E5 idle rest",  "학습 대기 조각 -> 쉬는 동작", **_L, idle="rest"),
    cfg("E6 stride5",    "학습 조각 간격 15 -> 5", **_L, idle="rest", stride=5),
    cfg("E6 stride3",    "학습 조각 간격 15 -> 3", **_L, idle="rest", stride=3),
    cfg("E7 geo",        "+ 회전·크기·잡음 증강", **_L, idle="rest", stride=5, aug=["geo"]),
    cfg("E7 speed",      "+ 속도 0.8/1.25배 복사본", **_L, idle="rest", stride=5, aug=["speed"]),
    cfg("E7 geo+speed",  "+ 회전·크기·잡음 + 속도", **_L, idle="rest", stride=5, aug=["geo", "speed"]),
    cfg("E7 +mirror",    "+ 좌우 반전 50%", **_L, idle="rest", stride=5, aug=["geo", "speed", "mirror"]),
    cfg("E8 upper",      "E6 stride5 + 하반신 관절(23~32) 빼기", **_L, idle="rest", stride=5, upper=True),
    cfg("E8 upper+speed", "E8 upper + 속도 복사본", **_L, idle="rest", stride=5, aug=["speed"], upper=True),
    cfg("E10 bal0.5",    "E6 stride5 + 클래스 가중치 (1/개수)^0.5", **_L, idle="rest", stride=5, balance=0.5),
    cfg("E10 bal1",      "E6 stride5 + 클래스 가중치 1/개수", **_L, idle="rest", stride=5, balance=1.0),
    cfg("E12 handshape", "E11 + 손 모양(손목 기준 손끝·손바닥 방향·손가락 펴짐) + 손목 움직임 특징", **_L, idle="rest", stride=5,
        handfeat=True),
    cfg("E11 data+",     "E6 stride5 설정 그대로, 학습 데이터 보충 (알다·모르다 +4영상, rest 영상 15구간)", **_L, idle="rest", stride=5),
]
CONFIG_BY_NAME = {c["name"]: c for c in CONFIGS}
FINAL_NAME = "E6 stride5"   # dev35 에서 수어 조각·클립 정확도가 높고 시드 편차가 작음 (조각 정확도는 rest 가 59% 라 기준에서 뺌)
SPEEDS = (0.8, 1.0, 1.25)


# ------------------------------------------------------------------ features
def body_sequence(cls, name, use_pp, kp=KP):
    raw, vis, frames = load_raw_keypoints_with_vis(os.path.join(kp, "raw_keypoints", cls, f"{name}.npz"))
    if not use_pp:
        return raw, frames
    img = load_pose2d(os.path.join(kp, "raw_pose2d", cls, f"{name}.npz"), frames)
    seq = correct_xy_with_image(raw, img)
    seq = interpolate_low_visibility(seq, vis, ARM_JOINTS)
    return smooth(seq), frames


def with_hands(body, cls, name, frames, kp=KP):
    rel, found = load_hands(os.path.join(kp, "raw_hands", cls, f"{name}.npz"), frames)
    rel, valid = fill_and_smooth_hands(rel, found)
    body, hands = attach_hands(body, rel, valid)          # 손가락 없는 프레임은 손목에 겹쳐 둠
    return np.concatenate([body, hands[:, 0], hands[:, 1]], axis=1)   # (T,75,3)


def align_body(seq):
    """어깨선(12 -> 11)이 x 축과 평행하도록 세로축 회전 (영상 전체 중앙값 각도 하나),
    어깨 중심 원점, 어깨 너비로 크기 정규화. 관절 수와 무관 (33 또는 75)."""
    v = seq[:, 11] - seq[:, 12]
    t = np.median(np.arctan2(v[:, 2], v[:, 0]))
    c, s = np.cos(t), np.sin(t)
    out = seq - (seq[:, 11:12] + seq[:, 12:13]) / 2
    x, z = out[..., 0].copy(), out[..., 2].copy()
    out[..., 0] = x * c + z * s
    out[..., 2] = -x * s + z * c
    width = np.median(np.linalg.norm(v, axis=1))
    return out / max(width, 1e-6)


def hands_up(raw):
    """프레임마다 손(높은 쪽 손목)이 어깨-25cm 보다 위인지 (원본 3D 좌표 기준)"""
    return (np.maximum(raw[:, 15, 1], raw[:, 16, 1]) - raw[:, [11, 12], 1].mean(1)) > -IDLE_BELOW_SHOULDER


def pad_to(seq, n=SEQ_LENGTH):
    """조각 하나(30프레임)보다 짧은 클립은 앞뒤 프레임을 반복해서 채움"""
    if len(seq) >= n:
        return seq
    a = (n - len(seq)) // 2
    return np.concatenate([np.repeat(seq[:1], a, 0), seq, np.repeat(seq[-1:], n - len(seq) - a, 0)])


def resample(seq, speed):
    """속도 speed 배로 재생한 것처럼 시간축을 선형 보간 (speed > 1 이면 짧아짐)"""
    if speed == 1.0:
        return seq
    T = len(seq)
    n = max(2, int(round(T / speed)))
    t = np.linspace(0, T - 1, n)
    i = np.minimum(np.floor(t).astype(int), T - 2)
    w = (t - i).reshape(-1, *([1] * (seq.ndim - 1)))
    return seq[i] * (1 - w) + seq[i + 1] * w


def windows(seq, stride=STRIDE):
    T, J, _ = seq.shape
    return np.asarray([seq[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, J * 3)
                       for s in range(0, T - SEQ_LENGTH + 1, stride)], dtype=np.float32)


def idle_flags(raw, stride=STRIDE):
    up = hands_up(raw)
    return np.array([up[s:s + SEQ_LENGTH].mean() < IDLE_MAX_UP_RATIO
                     for s in range(0, len(raw) - SEQ_LENGTH + 1, stride)], dtype=bool)


def public_meta():
    """manifest.csv -> {이름: {signer, source}}. 없으면 None (폴더의 npz 전부 사용)"""
    if not os.path.exists(PUBLIC_MANIFEST):
        return None
    with open(PUBLIC_MANIFEST, encoding="utf-8") as f:
        return {r["name"]: r for r in csv.DictReader(f)}


LOWER_BODY = range(23, 33)   # 엉덩이·무릎·발목·발 (학습 영상은 상반신만 찍혀서 이 관절은 추측값)


def select_joints(seq, upper):
    """upper=True 면 몸 관절 23~32 를 뺌. (T,33,3)->(T,23,3), (T,75,3)->(T,65,3)"""
    if not upper:
        return seq
    keep = [j for j in range(seq.shape[1]) if j not in LOWER_BODY]
    return seq[:, keep]


HAND_L, HAND_R = 33, 54          # 75관절에서 왼손/오른손 21점이 시작하는 번호
TIPS, MCPS = [4, 8, 12, 16, 20], [2, 5, 9, 13, 17]


def hand_features(X):
    """조각 (N,30,75*3) 뒤에 손 모양·움직임 특징 52개를 붙임 -> (N,30,277).
    손마다: 손끝 5개의 손목 기준 위치를 손 크기(손목~가운데손가락 뿌리)로 나눈 값 15, 손바닥 방향 3,
    손가락 펴짐 정도(손끝-손목 / 뿌리-손목) 5 = 23 x 2손. 그리고 양 손목의 프레임 간 이동 6.
    손가락이 안 잡힌 프레임(모든 점이 손목에 겹침)은 0."""
    N, T, F = X.shape
    J = X.reshape(N, T, F // 3, 3)
    feats = []
    for h0 in (HAND_L, HAND_R):
        hand = J[:, :, h0:h0 + 21]
        rel = hand - hand[:, :, :1]
        size = np.linalg.norm(rel[:, :, 9], axis=-1, keepdims=True)
        ok = size > 1e-4
        size = np.where(ok, size, 1.0)
        tips = rel[:, :, TIPS] / size[..., None]
        normal = np.cross(rel[:, :, 5], rel[:, :, 17])
        normal = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
        ext = np.linalg.norm(rel[:, :, TIPS], axis=-1) / np.maximum(np.linalg.norm(rel[:, :, MCPS], axis=-1), 1e-4)
        f = np.concatenate([tips.reshape(N, T, 15), normal, ext], axis=-1) * ok
        feats.append(f)
    wr = J[:, :, [15, 16]].reshape(N, T, 6)
    vel = np.diff(wr, axis=1, prepend=wr[:, :1]) * 10.0
    feats.append(vel)
    return np.concatenate([X] + feats, axis=-1).astype(np.float32)


def drop_lower_windows(X):
    """조각 (N,30,J*3) 에서 하반신 관절 빼기 (select_joints 와 같은 결과)"""
    N, T, F = X.shape
    return select_joints(X.reshape(N * T, F // 3, 3), True).reshape(N, T, -1)


def load_videos(pp, align, hands, kp=KP, stride=STRIDE, speeds=(1.0,), tag="", meta=None, upper=False, handfeat=False):
    """kp/raw_keypoints/<class>/*.npz -> 영상마다 {X (조각), y, idle (대기 조각 표시), ...}"""
    vids = []
    for c, cls in enumerate(CLASSES):
        for p in sorted(glob(os.path.join(kp, "raw_keypoints", cls, "*.npz"))):
            name = os.path.splitext(os.path.basename(p))[0]
            if meta is not None and name not in meta:
                continue
            if meta is not None:
                person, angle = meta[name].get("signer") or "?", meta[name].get("source") or "?"
            else:
                parts = name.split("_")
                person, angle = (parts[1], parts[2]) if len(parts) >= 3 else ("?", "?")
            seq, frames = body_sequence(cls, name, pp == "pp", kp)
            if len(seq) == 0:
                print(f"  (관절이 하나도 안 잡힘: {cls}/{name} -> 제외)")
                continue
            raw = seq if pp == "raw" else body_sequence(cls, name, False, kp)[0]
            if hands:
                seq = with_hands(seq, cls, name, frames, kp)
            if align:
                seq = align_body(seq)
            seq = select_joints(seq, upper)
            assert np.isfinite(seq).all(), name
            for sp in speeds:
                s2, r2 = pad_to(resample(seq, sp)), pad_to(resample(raw, sp))
                X, idle = windows(s2, stride), idle_flags(r2, stride)
                if handfeat:
                    X = hand_features(X)
                assert len(X) == len(idle), name
                vids.append({"cls": c, "person": person, "angle": angle, "name": name, "set": tag,
                             "speed": sp, "X": X, "y": np.full(len(X), c),
                             "idle": idle if c != REST else np.zeros(len(X), bool)})
    return vids


def apply_mode(vids, mode, for_train=True):
    """대기 조각 처리. drop = 빼기, rest = 이름표를 쉬는 동작으로, none = 그대로"""
    out = []
    for v in vids:
        X, y, idle = v["X"], v["y"].copy(), v["idle"]
        if mode == "drop":
            keep = ~idle
            X, y, idle = X[keep], y[keep], idle[keep]
        elif mode == "rest":
            y[idle] = REST
        out.append({**v, "X": X, "y": y, "idle": idle})
    return out


def load_train(c):
    speeds = SPEEDS if "speed" in c["aug"] else (1.0,)
    vids = load_videos(c["pp"], c["align"], c["hands"], kp=PUBLIC_KP, stride=c["stride"], speeds=speeds,
                       tag="public", meta=public_meta(), upper=c.get("upper", False), handfeat=c.get("handfeat", False))
    return apply_mode(vids, c["idle"])


def load_eval(c):
    """평가 47클립. 평가 기준 고정: 30프레임/15간격, 단어 클립의 대기 조각 정답 = 쉬는 동작.
    계산이 오래 걸려서 data/final/cache/ 에 저장해 두고, 키포인트 파일이 바뀌면 다시 만듦 (레포에 안 올림)"""
    import pickle
    if c.get("handfeat"):         # 손 모양 특징은 캐시된 조각에서 바로 계산
        return [{**v, "X": hand_features(v["X"])} for v in load_eval({**c, "handfeat": False})]
    if c.get("upper"):            # 전체 관절 캐시에서 하반신 관절만 잘라 냄 (다시 계산하지 않게)
        return [{**v, "X": drop_lower_windows(v["X"])} for v in load_eval({**c, "upper": False})]
    key = f"eval_{c['pp']}_{int(c['align'])}_{int(c['hands'])}_{IDLE_BELOW_SHOULDER}_{IDLE_MAX_UP_RATIO}.pkl"
    path = os.path.join(CACHE_DIR, key)
    files = [p for _, kp in EVAL_SETS for p in glob(os.path.join(kp, "raw_*", "*", "*.npz"))]
    newest = max(os.path.getmtime(p) for p in files)
    if os.path.exists(path) and os.path.getmtime(path) > newest:
        with open(path, "rb") as f:
            cached = pickle.load(f)
        if cached["n_files"] == len(files):
            return cached["vids"]
    vids = []
    for tag, kp in EVAL_SETS:
        vids += load_videos(c["pp"], c["align"], c["hands"], kp=kp, tag=tag)
    vids = apply_mode(vids, "rest")
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"n_files": len(files), "vids": vids}, f)
    return vids


# ------------------------------------------------------------------ models
class ActionLSTM(nn.Module):
    """조각(30프레임)을 시간 순서대로 읽는 LSTM. hidden 64, 1층 (파라미터 74,886개, 같은 입력의 MLP 872,774개보다 훨씬 작음)."""
    def __init__(self, input_size, num_classes, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, batch_first=True)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])


def make_model(model_type, feat):
    if model_type == "mlp":
        return ActionMLP(input_size=SEQ_LENGTH * feat, num_classes=len(CLASSES))
    return ActionLSTM(feat, len(CLASSES))


# BlazePose 좌우 짝 (좌우 반전 증강용)
_POSE_SWAP = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21,
              24, 23, 26, 25, 28, 27, 30, 29, 32, 31]


def mirror_perm(J):
    body = 33 if J in (33, 75) else 23            # 23 = 하반신 뺀 몸
    perm = _POSE_SWAP[:body]
    if J > body:                                  # 왼손 21 <-> 오른손 21
        perm = perm + list(range(body + 21, body + 42)) + list(range(body, body + 21))
    return perm


def augment(X, aug, g, aligned):
    """X (B,30,J*3) 텐서 -> 증강한 복사본. aug 에 geo / mirror 가 있을 때만 바뀜 (speed 는 미리 만듦)"""
    if not ({"geo", "mirror"} & set(aug)):
        return X
    B, T, F = X.shape
    P = X.view(B, T, F // 3, 3).clone()
    if "mirror" in aug:
        m = torch.rand(B, generator=g) < 0.5
        if m.any():
            Pm = P[m][:, :, mirror_perm(F // 3)]
            Pm[..., 0] *= -1
            P[m] = Pm
    if "geo" in aug:
        ang = (torch.rand(B, generator=g) * 2 - 1) * np.deg2rad(15)
        c, s = torch.cos(ang).view(B, 1, 1), torch.sin(ang).view(B, 1, 1)
        x, z = P[..., 0].clone(), P[..., 2].clone()
        P[..., 0] = x * c + z * s
        P[..., 2] = -x * s + z * c
        P = P * (0.9 + 0.2 * torch.rand(B, 1, 1, 1, generator=g))
        sigma = 0.03 if aligned else 0.01        # 약 1cm (정렬하면 단위가 어깨 너비 ~0.35m)
        P = P + torch.randn(P.shape, generator=g) * sigma
    return P.view(B, T, F)


def train_model(X, y, seed, model_type, aug=(), aligned=False, epochs=EPOCHS, balance=0.0):
    """balance > 0: 조각 수가 많은 클래스(예: 감사합니다)의 손실 가중치를 낮춤. 가중치 = (전체/(클래스수 x 개수))^balance"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model(model_type, X.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    weight = None
    if balance > 0:
        cnt = np.bincount(y, minlength=len(CLASSES)).astype(float)
        w = np.where(cnt > 0, (len(y) / (len(CLASSES) * np.maximum(cnt, 1))) ** balance, 0.0)
        weight = torch.tensor(w, dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=weight)
    g = torch.Generator().manual_seed(seed)
    ga = torch.Generator().manual_seed(1000 + seed)
    loader = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y, dtype=torch.long)),
                        batch_size=BATCH_SIZE, shuffle=True, generator=g)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            crit(model(augment(xb, aug, ga, aligned)), yb).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        train_acc = float((model(torch.tensor(X)).argmax(1).numpy() == y).mean())
    return model, train_acc


def predict(models, X):
    """시드별 모델 하나 또는 여러 개의 확률 평균"""
    models = models if isinstance(models, (list, tuple)) else [models]
    with torch.no_grad():
        return np.mean([torch.softmax(m(torch.tensor(X)), dim=1).numpy() for m in models], axis=0)


def evaluate(models, vids):
    """평가 클립 -> {all/dev35/test12: window, sign, video 정확도}, 조각 정답·예측, 클립별 예측"""
    rec = {"true": [], "pred": [], "set": [], "active_sign": []}
    clips = []
    for v in vids:
        prob = predict(models, v["X"])
        pred = prob.argmax(1)
        active = ~v["idle"]
        rec["true"] += list(v["y"]); rec["pred"] += list(pred)
        rec["set"] += [v["set"]] * len(pred)
        rec["active_sign"] += list(active & (v["cls"] != REST))
        use = active if active.any() else np.ones(len(prob), bool)
        clips.append({"name": v["name"], "set": v["set"], "true": v["cls"], "pred": int(prob[use].mean(0).argmax())})
    t, p, st, a = (np.array(rec[k]) for k in ("true", "pred", "set", "active_sign"))
    out = {}
    for sub in ("all", "dev35", "test12"):
        m = np.ones(len(t), bool) if sub == "all" else st == sub
        cs = [c for c in clips if sub == "all" or c["set"] == sub]
        out[sub] = {"window": float((t[m] == p[m]).mean()),
                    "sign": float((t[m & a] == p[m & a]).mean()) if (m & a).any() else float("nan"),
                    "video": float(np.mean([c["true"] == c["pred"] for c in cs])),
                    "n_windows": int(m.sum()), "n_clips": len(cs)}
    out["win_true"], out["win_pred"], out["win_set"] = t.tolist(), p.tolist(), st.tolist()
    out["clips"] = clips
    return out


def pair_rates(cm):
    """노린 헷갈림: 행(정답) 기준 비율"""
    r = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    i = {c: k for k, c in enumerate(CLASSES)}
    return {"know_correct": r[i["know"], i["know"]], "know->dontknow": r[i["know"], i["dontknow"]],
            "dontknow_correct": r[i["dontknow"], i["dontknow"]], "dontknow->know": r[i["dontknow"], i["know"]],
            "good_correct": r[i["good"], i["good"]], "good->dislike": r[i["good"], i["dislike"]],
            "dislike_correct": r[i["dislike"], i["dislike"]], "dislike->good": r[i["dislike"], i["good"]]}


def run_config(c, seeds, train_cache, eval_cache):
    tkey = (c["pp"], c["align"], c["hands"], c["stride"], "speed" in c["aug"], c["idle"], c.get("upper", False),
            c.get("handfeat", False))
    ekey = (c["pp"], c["align"], c["hands"], c.get("upper", False), c.get("handfeat", False))
    if tkey not in train_cache:
        train_cache[tkey] = load_train(c)
    if ekey not in eval_cache:
        eval_cache[ekey] = load_eval(c)
    tr, ev = train_cache[tkey], eval_cache[ekey]
    X = np.concatenate([v["X"] for v in tr])
    y = np.concatenate([v["y"] for v in tr])
    runs = []
    for seed in seeds:
        model, train_acc = train_model(X, y, seed, c["model"], c["aug"], c["align"], balance=c.get("balance", 0.0))
        r = evaluate(model, ev)
        r["train_acc"] = train_acc
        runs.append(r)
    s = {"config": c, "n_train_videos": len({v["name"] for v in tr}), "n_train_windows": int(len(y)),
         "train_windows_per_class": np.bincount(y, minlength=len(CLASSES)).tolist(),
         "train_mean": float(np.mean([r["train_acc"] for r in runs]))}
    for sub in ("all", "dev35", "test12"):
        for k in ("window", "sign", "video"):
            a = np.array([r[sub][k] for r in runs])
            s[f"{sub}_{k}_mean"], s[f"{sub}_{k}_std"] = float(a.mean()), float(a.std())
    for sub in ("all", "dev35", "test12"):
        t = sum(([x for x, st in zip(r["win_true"], r["win_set"]) if sub == "all" or st == sub] for r in runs), [])
        p = sum(([x for x, st in zip(r["win_pred"], r["win_set"]) if sub == "all" or st == sub] for r in runs), [])
        s[f"confusion_{sub}"] = confusion(t, p).tolist()
    s["pairs_dev35"] = {k: float(v) for k, v in pair_rates(np.array(s["confusion_dev35"])).items()}
    s["clip_pred_by_seed"] = [{c_["name"] + "@" + c_["set"]: CLASSES[c_["pred"]] for c_ in r["clips"]} for r in runs]
    return s


# ------------------------------------------------------------------ plots
def plot(summary):
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    names = list(summary)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(11, 1.05 * len(names)), 5))
    bars = [(-0.27, "dev35_window", "#4a6fa5", "dev35 조각"), (0, "dev35_sign", "#7fa7d9", "dev35 동작 중 조각"),
            (0.27, "test12_window", "#e08e45", "test12 조각")]
    for off, key, col, lab in bars:
        m = [summary[n][f"{key}_mean"] * 100 for n in names]
        e = [summary[n][f"{key}_std"] * 100 for n in names]
        ax.bar(x + off, m, 0.27, yerr=e, capsize=2, color=col, label=lab)
        for xi, mi in zip(x + off, m):
            ax.text(xi, mi + 2, f"{mi:.0f}", ha="center", fontsize=7)
    ax.axhline(100 / len(CLASSES), color="#999", ls="--", lw=1, label="찍기 (16.7%)")
    ax.set_xticks(x, [n.replace(" ", "\n", 1) for n in names], fontsize=8)
    ax.set_ylabel("정확도 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("공개 영상으로 학습 → 본인/A 영상 평가 (시드 3개 평균 ± 표준편차)", fontsize=11)
    ax.legend(fontsize=8, loc="upper left", ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "experiments_summary.png"), dpi=130)
    plt.close(fig)

    cols = 4
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows), squeeze=False)
    for ax, n in zip(axes.ravel(), names):
        cm = np.array(summary[n]["confusion_dev35"])
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, f"{cmn[i, j]*100:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.5 else "#1e2933")
        ax.set_xticks(range(len(CLASSES)), CLASS_KO, rotation=45, fontsize=7)
        ax.set_yticks(range(len(CLASSES)), CLASS_KO, fontsize=7)
        ax.set_title(n, fontsize=9)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.suptitle("dev35 혼동행렬 (행 = 정답, 열 = 예측, 조각 단위 %, 시드 3개 합)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "experiments_confusion.png"), dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="이름 앞부분으로 일부 실험만 (예: E0 E1)")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for c in CONFIGS:
            print(f"{c['name']:16s} {c['desc']}")
        return
    configs = [c for c in CONFIGS if not args.only or any(c["name"].startswith(o) for o in args.only)]
    if not glob(os.path.join(PUBLIC_KP, "raw_keypoints", "*", "*.npz")):
        raise SystemExit(f"학습 키포인트 없음: {PUBLIC_KP}  (먼저 python f8_public_clips.py --cut --extract)")

    os.makedirs(OUT_DIR, exist_ok=True)
    train_cache, eval_cache, summary = {}, {}, {}
    for c in configs:
        t0 = time.time()
        s = run_config(c, args.seeds, train_cache, eval_cache)
        summary[c["name"]] = s
        print(f"{c['name']:14s} dev35 win {s['dev35_window_mean']*100:5.1f}±{s['dev35_window_std']*100:4.1f}"
              f" sign {s['dev35_sign_mean']*100:5.1f} vid {s['dev35_video_mean']*100:5.1f}"
              f" | test12 win {s['test12_window_mean']*100:5.1f} sign {s['test12_sign_mean']*100:5.1f}"
              f" vid {s['test12_video_mean']*100:5.1f} | train {s['train_mean']*100:5.1f}"
              f" ({s['n_train_windows']} win) ({time.time()-t0:.0f}s)", flush=True)
        if len(args.seeds) == len(SEEDS):
            merged = save_summary(summary)      # 실험 하나 끝날 때마다 저장 (중간에 끊겨도 남게)
    if len(args.seeds) != len(SEEDS):
        print("(시드 일부만 돌려서 저장하지 않음)")
        return
    plot(merged)
    print("saved", os.path.join(OUT_DIR, "experiments.json"))


def save_summary(summary):
    """기존 experiments.json 에 합쳐서 CONFIGS 순서로 저장"""
    path = os.path.join(OUT_DIR, "experiments.json")
    old = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    old.update(summary)
    order = [c["name"] for c in CONFIGS]
    merged = {n: old[n] for n in sorted(old, key=lambda n: order.index(n) if n in order else 99) if n in order}
    json.dump(merged, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return merged


if __name__ == "__main__":
    main()
