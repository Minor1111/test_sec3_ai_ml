# checkpoints — 최종 학습 모델

보고서의 최종 모델(E11)입니다. `data/final/models/`에 있는 파일과 같은 복사본입니다.
코드(`f3_train_all.py`, `f10_eval_cut.py`, `f7_demo.py`)는 `data/final/models/`에서 읽습니다.

| 파일 | 내용 |
|---|---|
| `final_public_seed0.pth` | 최종 LSTM 모델, 시드 0 (PyTorch `state_dict`) |
| `final_public_seed1.pth` | 같은 설정, 시드 1 |
| `final_public_seed2.pth` | 같은 설정, 시드 2 |
| `final_public_config.json` | 학습 설정과 학습에 쓴 영상 목록 |

- 모델: LSTM(입력 225 = 75관절 × xyz, 은닉 64, 1층) → Linear(64 → 6). 파라미터 74,886개
- 입력: 30프레임(1초) 조각, shape `(배치, 30, 225)`
- 출력 6클래스: 알다, 모르다, 좋다, 싫다, 감사합니다, 쉬는 동작
- 학습: Adam lr 1e-3, batch 16, 30 epoch, 마지막 epoch 저장. 공개 수어 영상 54구간(조각 1,364개)
- 예측: 시드 3개 모델의 softmax 확률 평균

보충 전 모델(v1)은 `data/final/models/v1_before_data/`에 있습니다.
