# D-Fire 화재·연기 검출 (YOLO26n)

[D-Fire 데이터셋](https://www.kaggle.com/datasets/shubhamkarande13/d-fire)으로 YOLO26n을 전이학습해 화재(fire)와 연기(smoke)를 검출하고,
**mAP만으로는 보이지 않는 오류 원인**(작은 불, 오경보, 라벨 노이즈)을 분석했습니다.

## 결과 요약

| test (4,302장) | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| **전체** | **0.779** | **0.449** | 0.777 | 0.728 |
| smoke | 0.836 | 0.521 | 0.829 | 0.799 |
| fire | 0.722 | 0.378 | 0.725 | 0.657 |

- 모델: YOLO26n (2.4M 파라미터, 5.4 GFLOPs), COCO 사전학습 가중치에서 시작
- 학습: 50 epoch, imgsz 640, batch 16, RTX 3060 Ti 기준 1.7시간
- best epoch 44 (val mAP50-95 0.466)
- 추론 속도: 이미지당 약 1.5ms (RTX 3060 Ti)

## 데이터 분할

| split | 이미지 수 | 비고 |
|---|---|---|
| train | 15,499 | 원본 train의 90% |
| val | 1,722 | 원본 train에서 10% 무작위 분리 (seed 0) |
| test | 4,306 | 최종 평가 전용. 좌표가 1을 넘는 라벨 4장은 자동 제외 |

원본에 val이 없어서 train에서 떼어냈고, test는 하이퍼파라미터 결정에 쓰지 않았습니다.

## 학습 곡선

![results](report_files/results.png)

- val mAP50은 epoch 31 이후 0.78 부근에서 수렴했고, val loss도 epoch 37 이후 평탄합니다.
- epoch 41부터 train cls_loss가 꺾이는 것은 마지막 10 epoch에 mosaic 증강이 꺼지기 때문입니다(`close_mosaic`).
- 조기 종료(`patience=10`)는 걸리지 않았습니다. mAP50-95가 epoch 44까지 조금씩 갱신됐기 때문입니다.

## 오류 분석

### 1. fire 성능이 낮은 원인: 작은 불

fire 정답 박스를 이미지 대비 면적으로 나눠 recall을 측정했습니다 (IoU ≥ 0.5, conf 0.25).

| 박스 면적 (이미지 대비) | 개수 | Recall |
|---|---|---|
| < 0.1% | 490 | **0.44** |
| 0.1 ~ 0.5% | 910 | 0.69 |
| 0.5 ~ 2% | 801 | 0.76 |
| ≥ 2% | 677 | 0.78 |

아주 작은 불은 절반 이상 놓칩니다. 화재 초기 감지에서 가장 중요한 구간이라 개선 1순위입니다.

| 야간 원거리 불 미검출 | 연기 아래 작은 불 미검출 |
|---|---|
| ![](report_files/fail_1_small_night_PublicDataset01060.jpg) | ![](report_files/fail_2_small_in_smoke_WEB11207.jpg) |

초록 = 정답, 파랑 = smoke 예측, 빨강 = fire 예측

### 2. 오경보 (false alarm)

불·연기가 없는 test 배경 이미지 2,005장 중 **33장(1.6%)** 에서 오검출이 발생했습니다.
주된 패턴은 먹구름이나 노을 진 안개를 연기로 판단하는 경우입니다.

![](report_files/fail_3_false_alarm_cloud_WEB10398.jpg)

### 3. 라벨 노이즈와 박스 단위 차이

"큰 불을 놓친" 사례를 확인해 보니 일부는 모델이 아니라 라벨 쪽 문제였습니다.

| 연기인데 fire로 라벨됨 (모델은 smoke로 예측) | 불은 찾았지만 정답과 박스 단위가 다름 |
|---|---|
| ![](report_files/ref_label_error_WEB10976.jpg) | ![](report_files/ref_box_mismatch_WEB10522.jpg) |

따라서 fire의 실제 성능은 지표보다 다소 높을 수 있습니다. 확인한 것은 일부 사례이고, 전체 비율은 측정하지 않았습니다.

## 성공 사례

| 야간 건물 화재 (연기 1, 불 3 모두 검출) | CCTV 야간 소형 화재 |
|---|---|
| ![](report_files/success_1_WEB10565.jpg) | ![](report_files/success_2_AoF07880.jpg) |

## 개선 방향

- **입력 해상도 상향** (`imgsz` 960~1280) 또는 타일링(SAHI) 추론: 작은 불 recall 개선
- **더 큰 모델** (YOLO26s): 속도와 성능 트레이드오프 비교
- **hard negative 추가**: 구름, 노을, 안개 이미지를 배경으로 보강해 오경보 감소
- **라벨 정제**: fire/smoke 오라벨 비율 측정 및 수정

## 실행 방법

```bash
python -m venv .venv
.venv\Scripts\activate                     # Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

1. [D-Fire 데이터셋](https://www.kaggle.com/datasets/shubhamkarande13/d-fire)을 받아 `archive.zip`으로 프로젝트 폴더에 둡니다 (`train/`, `test/` 구조).
2. `python cv_task_local.py`: 압축 해제 → train/val 분할 → 학습 → test 평가 → 오류 분석
   - 학습된 가중치로 평가만 하려면 `TRAIN = False`로 두고 `weights/best.pt`를 `runs/fire_y26n_e50/weights/`에 복사합니다.
3. `python find_failures.py`: 실패 사례 후보를 정답/예측 박스와 함께 `failure_candidates/`에 저장

## 파일 구성

| 파일 | 설명 |
|---|---|
| `cv_task_local.py` | 전체 파이프라인 (로컬 실행용) |
| `cv_task_fin.py` | 원본 Colab 노트북 버전 |
| `eval_test.py` | test셋 평가만 실행 |
| `find_failures.py` | 실패 사례 추출 및 시각화 |
| `weights/best.pt` | 학습된 가중치 (5.4MB) |
| `report_files/` | 학습 곡선, 혼동 행렬, 성공·실패 사례 이미지, results.csv |

## 데이터셋 출처 및 라이선스

- **데이터셋**:[D-Fire](https://www.kaggle.com/datasets/shubhamkarande13/d-fire). 데이터셋 이미지는 이 저장소에 포함하지 않았고, `report_files/`의 예시 이미지 몇 장만 결과 설명용으로 포함했습니다.
- `PublicDataset` 접두어가 붙은 이미지는 원 제공처(HPWREN/FIgLib, FESB Wildfire Observers and Smoke Recognition, FireNet)의 조건을 따릅니다. FESB의 요청에 따라 Center for Wildfire Research에 출처를 밝힙니다.
- 데이터셋 인용:
  > P. V. A. B. de Venâncio, A. C. Lisboa, A. V. Barbosa, "An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices," *Neural Computing and Applications*, 2022. [link](https://link.springer.com/article/10.1007/s00521-022-07467-z)
- **모델·학습 코드**: [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26 (AGPL-3.0). `weights/best.pt`는 Ultralytics 사전학습 가중치에서 파인튜닝한 것이므로 AGPL-3.0 조건을 따릅니다.
