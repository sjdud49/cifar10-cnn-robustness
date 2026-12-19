# CIFAR-10 CNN Robustness Study

CIFAR-10 이미지 분류에서 MLP와 CNN의 성능을 비교하고, 입력 이미지에 가우시안 노이즈를 가했을 때 데이터 증강이 모델의 강건성에 어떤 영향을 미치는지 분석하는 개인 학습 프로젝트.

**진행 상태:** AI 보조로 초기 실험 코드 및 설계를 작성했다. 실제 CIFAR-10 학습과 결과 해석은 아직 진행하지 않았으며, 측정되지 않은 정확도나 결론을 제시하지 않는다.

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

## 분석 기록

| 모델 | Clean test accuracy | sigma 0.10 | sigma 0.30 |
|---|---|---|---|
| MLP | 미측정 | 미측정 | 미측정 |
| CNN | 미측정 | 미측정 | 미측정 |
| CNN + augmentation | 미측정 | 미측정 | 미측정 |

실제 결과가 생성된 뒤, 노이즈에 따른 정확도 하락폭과 데이터 증강의 영향, 혼동행렬에서 자주 혼동된 클래스, 한계점을 기록한다.

## 파일 구조

- `models.py` — MLP/CNN 모델
- `experiment.py` — 데이터셋, 학습, 평가, 그래프 생성
- `experiment.ipynb` — Colab 실행 가이드
- `test_smoke.py` — 합성 데이터 기반 최소 실행 테스트
- `requirements.txt` — 의존성
- `STUDY.md` — 실험 및 면접 학습 질문

Dataset: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). Dataset 원본은 저장소에 포함하지 않는다.
