# results — 보고서에 쓴 결과

코드가 만든 결과 파일을 한곳에 모은 복사본입니다. 원본 위치는 표의 오른쪽 열에 있습니다.

| 파일 | 내용 | 원본 |
|---|---|---|
| `test30_result.json` | **최종 테스트** test30 정확도 (정면/왼쪽 45°/오른쪽 45°별 조각·수어·클립, 혼동행렬, 클립별 예측). `orig` = 원본 영상, `crop` = 가슴 밑까지 자른 비교 실험(E9) | `data/final/eval_cut/result.json` |
| `test30_confusion.png` | test30 혼동행렬 (원본/자름 × 각도) | `data/final/eval_cut/eval_cut_confusion.png` |
| `dev35_final_eval.json` | 최종 모델의 dev35 정확도 (시드별, 시드 평균, 3시드 앙상블) | `data/final/results/public/final_eval.json` |
| `dev35_confusion.png` | 최종 모델 혼동행렬. **왼쪽 dev35가 보고서에 쓴 것**이고, 오른쪽 test12는 이전에 쓰다가 평가에서 뺀 세트 | `data/final/results/public/final_confusion_dev_test.png` |
| `experiments_E0-E12.json` | 개선 실험 E0~E12 전체 결과 (설정, 시드별 정확도, 클래스별 정확도) | `data/final/results/public/experiments.json` |
| `experiments_summary.png` | 실험별 dev35 정확도 막대그래프 | `data/final/results/public/experiments_summary.png` |
| `experiments_confusion.png` | 실험별 혼동행렬 | `data/final/results/public/experiments_confusion.png` |

## 주요 숫자

| 평가 | 조각 | 수어 | 클립 |
|---|---|---|---|
| dev35 (설정 선택용, 3시드 앙상블) | 80.0% | 55.4% | 74.3% (26/35) |
| test30 전체 (최종 테스트) | 79.6% | 70.2% | 66.7% (20/30) |
| test30 정면 / 왼쪽 / 오른쪽 | 83.4 / 66.7 / 72.7% | 74.3 / 60.0 / 62.5% | 90 / 50 / 60% |

- 조각: 30프레임 조각 하나하나의 정확도
- 수어: 단어 영상에서 손을 든 조각만의 정확도
- 클립: 영상마다 손을 든 조각들의 softmax 확률을 평균해 답 하나를 낸 정확도

다시 만드는 방법은 레포 맨 위 `README.md`의 "실행 순서"를 보세요.
