# CIFAR-10 CNN Robustness Study

CIFAR-10 이미지 분류에서 MLP와 CNN의 성능을 비교하고, 입력 이미지에 가우시안 노이즈를 가했을 때 데이터 증강이 모델의 강건성에 어떤 영향을 미치는지 분석하는 개인 학습 프로젝트.

**진행 상태:** 2026-12-21 Colab GPU에서 첫 전체 실험 완료. 단일 seed 탐색 실험이며 후속 가설 검증은 예정되어 있다. AI 보조로 초기 코드·설계를 작성하고 학생이 학습을 실행했다.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sjdud49/cifar10-cnn-robustness/blob/main/experiment.ipynb)

## 연구 질문

1. 동일한 데이터 분할에서 CNN은 픽셀을 평탄화하는 MLP보다 좋은 분류 성능을 보일까?
2. 가우시안 노이즈의 표준편차가 증가할수록 정확도가 어떻게 변할까?
3. Random Crop과 Horizontal Flip을 적용한 CNN은 증강하지 않은 CNN보다 노이즈에 강할까? 이는 가설이며, 공간 증강이 노이즈 강건성 개선을 보장하지는 않는다.

## 실험 설계

| 조건 | 모델 | 학습 데이터 증강 |
|---|---|---|
| mlp | Flatten → FC → ReLU → FC → logits | 없음 |
| cnn | Conv → BatchNorm → ReLU → MaxPool × 3 → FC | 없음 |
| cnn_aug | 동일 CNN | Random Crop, Horizontal Flip |

- CIFAR-10: 10개 클래스, RGB 32×32 이미지. 공식 학습 데이터 50,000개를 고정 seed로 학습 45,000 / 검증 5,000으로 분할하고 공식 테스트 10,000개는 모델 선택에 사용하지 않는다.
- 학습: Cross Entropy, Adam, batch size 128, learning rate 0.001, 10 epochs (설정 변경 가능).
- 검증 정확도가 가장 높은 checkpoint를 선택한 다음 테스트한다.
- 테스트 노이즈: 원래 [0,1] 픽셀에 Gaussian noise sigma = 0, 0.05, 0.10, 0.20, 0.30을 추가하고 클리핑 후 동일하게 정규화한다. 각 모델에 동일한 노이즈를 사용한다.
- 단일 seed 기본 실험은 탐색적 비교다. 여러 seed에서 반복해야 성능 차이의 변동성을 평가할 수 있다. MLP와 CNN의 구조뿐 아니라 파라미터 수도 다르므로 차이를 합성곱 하나의 인과효과로 해석하지 않는다.

## 실행

Colab에서 GPU 런타임을 선택하고 위 배지를 눌러 노트북을 연다. 또는 터미널에서:

```bash
git clone https://github.com/sjdud49/cifar10-cnn-robustness.git
cd cifar10-cnn-robustness
pip install -r requirements.txt
python verify_results.py  # 저장된 결과 CSV 정합성 검증 (PyTorch 불필요)
python -m unittest test_smoke
python experiment.py --quick --epochs 1 --out results_quick
python experiment.py --epochs 10 --out results
```

빠른 실행은 코드 확인용 작은 부분표본 실험이다. 최종 결과로 사용하지 않는다. GPU 사용 가능 여부에 따라 실행 시간은 다르다.

## 산출물

학습 완료 후 자동 생성:
- `history.csv`, `learning_curves.png`: epoch별 train/validation loss와 accuracy
- `test_metrics.csv`, `noise_robustness.png`: 모델별 노이즈 강도와 테스트 accuracy/loss
- `confusion_*.csv/png`: 깨끗한 테스트 이미지의 혼동행렬
- `*.pt`: 검증 기준 최적 모델 가중치
- `config.json`: 실험 설정 및 환경

## 실제 실험 결과 (2026-12-21, seed 42)

Colab GPU에서 10 epochs, Adam(learning rate 0.001), batch size 128로 학습했다. 학습 45,000장 / 검증 5,000장 / 독립 테스트 10,000장, 총 60,000장. 검증 정확도 기준 최적 checkpoint는 세 모델 모두 epoch 10이었다. 테스트 시 원본 [0,1] 픽셀에 동일한 Gaussian noise를 더한 뒤 clipping 및 정규화를 적용했다.

| Gaussian σ | MLP (%) | CNN (%) | CNN + Crop/Flip (%) |
|---:|---:|---:|---:|
| 0.00 | 53.56 | 77.24 | 76.59 |
| 0.05 | 53.39 | 61.69 | 53.08 |
| 0.10 | 53.09 | 38.07 | 35.37 |
| 0.20 | 51.35 | 17.37 | 23.61 |
| 0.30 | 48.45 | 11.96 | 19.15 |
| 0→0.30 하락폭 (%p) | 5.11 | 65.28 | 57.44 |

### 결론 및 해석

1. **정상 이미지 정확도와 강건성은 구분해야 한다.** CNN은 정상 이미지에서 MLP보다 23.68%p 높은 정확도를 보였으나, σ≥0.10에서는 MLP가 더 높은 정확도를 유지했다. σ=0.30에서 CNN은 무작위 균등 추측의 기준(10%)에 가까워졌다. 이 결과는 해당 모델·설정에서 관찰된 것으로 모든 CNN/MLP의 일반적 우열을 의미하지 않는다.
2. **공간적 데이터 증강의 효과는 노이즈 강도에 따라 달랐다.** CNN_aug의 CNN 대비 정확도 차이는 σ=0, 0.05, 0.10, 0.20, 0.30에서 각각 −0.65, −8.61, −2.70, +6.24, +7.19%p였다. 강한 노이즈에서 일부 개선되었으나 약한 노이즈에서는 악화되었다. Crop/Flip은 가우시안 노이즈를 직접 학습시키는 방법이 아니므로 전 강도에서의 개선을 보장하지 않는다.
3. **학습·검증 곡선:** 마지막 epoch의 train/validation accuracy는 MLP 59.33/54.08%, CNN 85.67/78.94%, CNN_aug 73.54/77.64%였다. CNN에서 학습-검증 격차가 나타났으나 검증 loss는 전반적으로 감소해 심각한 과적합으로 단정하기 어렵다. 증강 CNN의 train 정확도가 낮은 것은 학습 시 증강과 Dropout을 사용하고 검증 시 사용하지 않는 조건 차이와 관련될 수 있다.
4. **클래스별 오분류:** 정상 테스트셋에서 개→고양이 오분류는 MLP 236, CNN 150, CNN_aug 259건이었다. 고양이→개는 197, 170, 81건이었다. CNN_aug는 고양이 recall을 60.8→70.7%로 높였지만 개 recall은 70.4→58.5%로 낮췄다. 증강 효과가 클래스별로 균일하지 않음을 확인했다.

### 가능한 원인과 한계

- CNN의 지역 특징 및 MaxPooling이 노이즈에 영향을 받을 수 있으며, BatchNorm의 학습 통계와 훼손된 입력의 활성값 분포 차이도 가능한 가설이다. 다만 이번 실험으로 원인을 분리하거나 입증하지 않았다.
- 단일 seed, 단일 아키텍처와 학습 설정, 인위적 Gaussian noise에 한정된다. 모델별 파라미터 수와 BatchNorm 등 구조 차이 때문에 합성곱 단독 효과로 해석할 수 없다.
- 혼동행렬은 clean 조건만 저장했다. 노이즈 조건별 클래스 편향은 아직 확인하지 않았다.
- 후속 연구: 각각의 seed에서 동일 분할·노이즈로 반복하고 평균/표준편차 보고; Gaussian noise augmentation을 추가해 공간 증강과 비교; BatchNorm 제거 또는 별도 훼손 검증 데이터로 통계 보정 비교. 새 설정은 검증셋에서 결정하고 테스트셋은 최종 평가에만 사용한다. 후속 실험 결과는 아직 미측정이다.

## 결과 자료
![노이즈 강건성](artifacts/baseline_seed42/noise_robustness.webp)

![학습 곡선](artifacts/baseline_seed42/learning_curves.webp)

### 정상 이미지 혼동행렬
| MLP | CNN | CNN + Augmentation |
|---|---|---|
| ![MLP](artifacts/baseline_seed42/confusion_mlp.webp) | ![CNN](artifacts/baseline_seed42/confusion_cnn.webp) | ![CNN_aug](artifacts/baseline_seed42/confusion_cnn_aug.webp) |

- [정확도 및 loss 원본](artifacts/baseline_seed42/test_metrics.csv)
- [epoch별 학습 기록](artifacts/baseline_seed42/history.csv)
- [실험 설정](artifacts/baseline_seed42/config.json)
- [혼동행렬 CSV: MLP](artifacts/baseline_seed42/confusion_mlp.csv), [CNN](artifacts/baseline_seed42/confusion_cnn.csv), [CNN_aug](artifacts/baseline_seed42/confusion_cnn_aug.csv)

**기여도:** AI 보조로 초기 코드와 실험 설계를 작성하고 학생이 Colab에서 직접 실행하여 결과 파일을 생성했다. 결과 정리 및 해석에도 AI 보조를 활용했다.

## 파일 구조

- `artifacts/baseline_seed42/` — 실제 실행 CSV, 설정 및 그래프 (가중치 제외)

- `models.py` — MLP/CNN 모델
- `experiment.py` — 데이터셋, 학습, 평가, 그래프 생성
- `experiment.ipynb` — Colab 실행 가이드
- `test_smoke.py` — 합성 데이터 기반 최소 실행 테스트
- `verify_results.py` — 실제 CSV의 표본 수, 혼동행렬 대각합, 정확도 및 epoch 정합성 검사 (표준 라이브러리만 사용)
- `requirements.txt` — 의존성
- `STUDY.md` — 실험 및 면접 학습 질문

Dataset: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). Dataset 원본은 저장소에 포함하지 않는다.

### 제출 전 점검

`python verify_results.py`를 실행해 세 모델 모두 clean 혼동행렬 계산값과 정확도가 일치하고, 15개 노이즈 조건 및 10 epoch 기록이 존재함을 확인했다. 이는 보관 결과 검증이며 별도의 GPU 재학습은 아니다.
