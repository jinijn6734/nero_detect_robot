# MuJoCo 인식·학습 근거와 중간보고 자료

12/12 발표용 진행 흐름·데이터 구성·parameter 비교·결과와 발표 문장은 [12.12 중간보고용.md](../../12.12%20중간보고용.md)에 별도로 정리했다.

## 랩미팅 연구보고

### WSL 형상 추가 학습 평가

12월 11일 WSL에서 수행한 두 YOLO26n-seg 학습을 비교했다. 짧은 실행 이후 추가로 학습한 모델이 같은 합성 장면 분포의 미사용 물체를 얼마나 찾는지, 저장된 실물 RGB에서도 출력이 나오는지를 따로 확인했다. 두 실행은 같은 사전학습 가중치에서 각각 시작했다. `yolo26n-shape-1epoch-2`의 [학습 기록](../runs/shape-training/yolo26n-shape-1epoch-2/results.csv)에는 301 epoch가 있다. 상한은 500 epoch, 조기 종료 대기는 100 epoch였다. 첫 실행의 batch는 4, 두 번째는 자동 선택이어서 차이를 학습 길이만의 효과로 해석하지 않았다.

합성 100장 중 train 80장과 val 10장을 제외하고 남긴 test 10장에 두 실행의 완료된 `best.pt`를 적용했다. 두 평가의 test SHA가 같고, 각 학습·검증 입력과 겹치는 RGB는 0장이었다. test는 5개 장면 그룹에서 나온 B 20개, C 16개, H 18개다. CPU에서 입력 크기 640으로 AP를 계산할 때는 conf 하한 0.001을 썼다. 실제 미리보기 문턱인 conf 0.7에서는 같은 클래스끼리 마스크 IoU 0.5 이상을 일대일로 대응시켰다.

| 실행 | 박스 mAP50–95 | 마스크 mAP50–95 | TP / FP / FN (conf 0.7) |
|---|---:|---:|---:|
| [1 epoch](../runs/shape-training/yolo26n-shape-1epoch/evaluation.yaml) | 0.0505 | 0.1167 | 0 / 0 / 54 |
| [301 epoch](../runs/shape-training/yolo26n-shape-1epoch-2/evaluation.yaml) | 0.9125 | 0.8325 | 52 / 1 / 2 |

추가 학습 모델의 정밀도는 52/53(98.11%), 재현율은 52/54(96.30%)였다. 빈 장면은 없어 빈 작업대의 오검출률은 측정하지 못했다. [기존 실물 비교 입력](../runs/perception/model-comparison-20261212/comparison.yaml) 14장 중 원본 SHA와 일치하는 11장에 같은 conf 0.7을 적용했다. [프레임별 출력](../runs/shape-training/yolo26n-shape-1epoch-2/real-frames.yaml)은 6장에 총 11개였고 5장에서는 검출이 없었다. 이 표본은 측면과 카메라 이동 장면도 포함한다. 독립 실물 정답이 없어 배포 모델은 유지했다. 다음 비교에서는 공급 상부의 별도 세션에서 빈 장면과 검정 물체를 포함해 같은 문턱의 누락과 오검출을 센다.

### 연구 목적과 현재 판단

본 연구는 시뮬레이션에서 생성한 RGB 영상과 정답을 이용해 물체 인식 모델을 학습하고, 이를 실제 Intel RealSense D435 계열 카메라 영상에 적용하는 것을 목적으로 한다. 인식 대상은 공급 영역의 직육면체 B, 원기둥 C, 육각기둥 H이며, 각 물체의 클래스와 영상 내 가시 영역을 개별적으로 추정한다. 인식 결과를 확보한 뒤 깊이와 보정 정보를 결합하고, NERO 제어는 후속 단계에서 다룬다.

2026-12-10 보고 기준으로 합성 데이터 정리, 정답 생성 오류 수정, 학습 진입점 및 실행 환경 검증을 완료하였다. 신규 데이터로 학습한 모델의 D435 성능은 아직 측정하지 않았다. 따라서 이번 보고의 성과는 학습·비교 실험을 수행할 수 있는 조건의 확보이며, sim-to-real 성능 개선 여부는 다음 실험의 검증 대상이다.

검증 수치는 2026-12-09 23:35 KST의 로컬 작업트리에서 확보한 기록을 기준으로 한다. 당시 Git 기준 commit은 `0e40c078d9807277322006037ccfb8dccf160694`이며, 아래에 설명한 수정 코드와 데이터는 그 이후의 로컬 변경을 포함한다. 이번 문서 반영 범위는 연구보고와 보고 지침이다. 원격 저장소의 코드 배포 상태 및 데이터·가중치 전달 범위는 별도로 확인한다.

### 실물 미검출 이후의 라벨 분리 실험

후속 D435i 세션 `shape-camera-20261210-225946-1pfn0e`에서는 USB 3.2 연결, RGB 640×480@30 발행, archive train-5 로드와 연속 추론이 확인됐다. 저장된 첫 화면에는 검정 물체와 흰 물체가 있으나 검출은 0개였다. 이후 갱신된 session에는 다른 위치의 예측도 있으므로 세션 전체를 항상 0개였다고 해석하지 않는다. 해당 후속 예측은 정답과 대조하지 않았다.

첫 화면의 54px 상태 띠를 제거한 동일 RGB를 CPU에서 재추론했다. 전체 영상과 작업대 ROI `[175,135,550,420]`에 대해 confidence 0.25와 0.05를 각각 적용한 네 조건 모두 예측 0개였다. 원본 픽셀을 보존한 한 장의 진단이며 정확도 평가는 아니다. 근거는 `output/runs/migration/real-first-frame-diagnostic.yaml`이다. 이 장면에서 threshold와 ROI 변경만으로 검출이 회복되지 않았다는 관측이므로, 다음 학습에서는 입력 분포와 현재 데이터의 학습 여부를 확인한다.

형상 train-5는 최근 workshop 합성 자료를 학습하지 않았지만, 완료 라벨 모델은 해당 자료의 물체 crop을 이미 학습했다. 따라서 두 모델을 동일한 데이터 미반영 문제로 취급하지 않는다. 기존 라벨 추론은 형상 검출 loop 안에서만 실행돼 형상이 누락되면 라벨 성능을 측정할 수 없었다. 이를 분리하기 위해 preview에 `--label-only`를 추가했다. 마우스로 물체 전체 ROI를 지정하거나 `--label-roi X0 Y0 X1 Y1`로 원본 좌표를 주면 형상 모델 없이 N/H/F를 추론한다. crop은 기존 합성 export와 같은 8px padding 및 원본 RGB를 사용한다. 물체 mask가 없는 수동 진단이므로 소속 검증은 수행하지 않으며 결과는 별도 `latest_label_diagnostics`에 기록한다.

다음 비교의 가설은 정확한 합성 GT crop에만 학습된 모델이 실제 후보 영역의 위치·크기 오차에 민감할 수 있다는 것이다. 기존 snapshot과 완료 가중치를 고정하고 `translate=0.05`, `scale=0.20`을 추가한 준비 명령을 확인했다. 이는 객체·정답 위치를 함께 변환해 crop 변화에 대한 민감도를 줄이려는 시험이며 실제로 잘린 스티커의 정답 생성 규칙을 대신하지 않는다. `epochs=100`, `patience=15`는 이 비교의 상한이다. dry-run은 통과했으며 실제 학습·실물 개선 측정은 아직 수행하지 않았다. 실행 명령은 README의 ‘형상 검출 없이 라벨 단독 시험’에 있다.

실제 완료 N/H/F 모델로 합성 validation crop 한 장을 실행한 라벨 단독 경로는 F, confidence 0.95611을 반환했고, 기존 직접 crop 추론의 모든 후보와 일치했다. 입력 픽셀 보존·잘못된 ROI 거절·형상 모델 미사용도 확인했다(`output/runs/migration/label-roi-check.yaml`). 한 장의 기능 확인이므로 라벨 정확도나 실물 GUI 검증으로 확대하지 않는다. source의 label 모드 환경 확인도 통과했다.

Depth 경로는 현재 실행기가 RGB 전용이고 완전한 실측 native-depth 프로필이 없어 미연결 상태다. 먼저 실제 K·왜곡·depth scale·depth→color 변환을 확보해 canonical RGB-D를 만든 뒤 기존 빈 보드 차분 후보를 확인한다. 후보는 B/C/H 분류나 기하 중심이 확인될 때까지 UNKNOWN이다. 현재 수동 라벨 진단을 Depth 자동 후보 또는 실물 파지 성공으로 보고하지 않는다.

### 남아 있는 형상 가중치의 동일 실물 영상 비교

사용자가 라벨보다 실물 B/C/H 분류와 마스크 확인을 우선하고 나머지 모델도 시험하도록 요청했다. 따라서 모델 교체만으로 개선되는지 확인하기 위해 중복 archive를 제외한 형상 best 10종을 저장된 실물 두 장에 적용했다. 완료 B/C/H 모델뿐 아니라 중단 가중치와 과거 13클래스 모델도 오프라인 비교에 포함하되, 원래 모델의 클래스 이름을 그대로 기록했다. 이들을 현행 완료 B/C/H 모델로 승격하지 않았다.

입력640, square letterbox, NMS IoU0.45, confidence floor0.05, CPU4threads를 고정하고0.25 이상 예측도 별도 집계했다. 첫 입력은 최신 카메라 첫 화면의 상태 띠54px를 제거한640×480 RGB이고, 두 번째는12/05 저장된 원본 실물 RGB다. 정답이 없는 두 장의 진단이며 분포 전체의 성능 평가가 아니다.

| 가중치 | 학습 상태 | 최신 실물 영상 예측 수 conf0.25 /0.05 | 확인 내용 |
| --- | --- | ---: | --- |
| train-3 | interrupted | 1 /6 | 0.25 예측은 왼쪽 주변 장치 |
| train-4 | in_progress, 완료 미확인 | 4 /7 | 0.25 예측은 주변 장치·프레임 |
| train-5 | completed | 0 /0 | 공급판 물체 미검출 |
| train-7 | failed | 0 /1 | 0.05 후보는 주변 장치 위치 |
| train-8 | completed | 0 /0 | 공급판 물체 미검출 |
| 과거13클래스5종 | 현행 분류 계약과 다름 | 각각0 / 0–10 | 낮은 threshold 후보를 B/C/H 성공으로 해석하지 않음 |

과거13클래스는 d435i_nominal/train_24e640, mujoco/train_16e640, mujoco/train_smoke_4e640, train_pilot, train_smoke다. 두 번째 영상에서는 train-5/8이 각각 confidence0.465/0.542로 왼쪽 프레임 일부를 B로 예측했으나 공급판의 세 물체는 놓쳤다. 예측 수만으로 모델을 선택하면 오탐이 많은 train-4를 우수하다고 오판할 수 있다. 전체 후보 좌표·마스크 픽셀 수·SHA와20개 비교 그림은 `output/runs/perception/remaining-shape-comparison/`에 있다.

source 실행기에 NERO_SHAPE_MODEL을 추가해 완료 train-8을 직접 선택할 수 있게 했다. shape-only 화면에는 계산된 원본 격자 mask를35% alpha와윤곽으로표시한다. 기존 표시가bbox에그쳤던점을보완한것이며추론값은바꾸지않는다. 실제train-8과합성validation한장에서8개예측의class/conf/bbox/mask면적이표시변경전과같고입력픽셀이보존됨을확인했다. 또한train-8파일검사통과와train-4거절을확인했다. 실시간카메라모델교체는사용자데스크톱실행으로남아있으며새학습은수행하지않았다.

### 실물 RGB 자동 수집 도구

사용자는 D435i가 실행 중일 때 실제 이미지를 자동으로 축적하도록 요청했다. 현재 모델이 놓치는 물체도 수집해야 하므로 YOLO 추론과 분리된 RGB subscriber로 구성했다. source의 capture 모드는 기존 카메라를 재사용하며, RGB publisher가 없으면 드라이버를 시작해 원본 PNG를 수집한다. 모델 검사와 GPU는 필요 없다. 새 드라이버를 시작할 때는 기존 실행기와 같은 시작 잠금을 사용하고 ROS 발행자를 다시 조회한다. 종료 시 직접 시작한 드라이버만 정리한다. 모델 예측을 정답으로 채택하거나 실물 학습을 자동으로 시작하지 않는다.

기본 2초 간격·최대 300장으로 저장 후보를 검사한다. 센서의 작은 노이즈만 다른 연속 사진을 줄이기 위해 마지막 저장 영상과 현재 영상의 축소 grayscale 평균 절대차를 사용한다. 기본 기준 2.0은 독립 장면 판정이나 최적값이 아닌 운영상 조정값이다. 같은 실물 원본을 비교하면 0이고, 실제 영상을 60px 이동한 검사 입력은 기준을 넘는 것을 확인했다. 미세한 물체 변화가 누락될 때는 기준을 낮추거나 수동 저장을 사용한다. 원본은 축소하지 않고 화면 주석도 저장하지 않는다.

모델 파일이 없는 조건의 source capture --check와 Torch/Ultralytics 미import를 확인했다. 기존 실물 PNG를 이용한 인라인 검사에서 저장 픽셀 일치, 정확 중복 제외, 오래된 수신 프레임 거절, 잘못된 timestamp 거절, manifest 쓰기 실패 전후 PNG 정리, session split 유지를 확인했다. 생성한 임시 파일은 제거했다. 실제 카메라에 대한 headless 1장 수집 시도는 도구 환경의 ROS UDP 권한 거절로 실패해 저장 0장이며, 카메라나 모델을 시작하지 않았다. 현장 촬영 성공은 사용자 터미널 실행으로 확인해야 한다. 검사 근거는 `output/runs/migration/automatic-real-capture-check.yaml`과 실패 실행 로그에 있다.

후속 사용자 실행은 수집 시작 23초 전에 형상 preview와 카메라 드라이버가 종료돼 실패했다. 23:54:19 수집의 discovery.log는 publisher 0개를 기록했다. 카메라를 켜 둬야만 시작하는 기존 source 경로를 보완해, source 한 번으로 RGB 드라이버 시작과 수집까지 연결했다. 이미 실행 중인 카메라는 기존 설정으로 재사용한다. 직접 `learning.py capture` 명령은 계속 구독 전용이다. 이번 수정의 현장 촬영 성공은 아직 확인하지 않았다.

촬영 session은 단일 예정 split으로 보존하고 프레임을 무작위 train/val/test로 나누지 않는다. 사진과 촬영 메타데이터는 무라벨 상태로 저장되며, B/C/H polygon 정답을 작성한 뒤 별도의 불변 학습 snapshot을 구성한다. 수집만으로 미검출이 해결됐다고 평가하지 않으며, 이후 실물 보류 세션에서 기존 합성 모델과 추가 학습 모델을 비교한다. 실행·설정·라벨링 연결은 README와 기존 dataset 문서에 통합했다.

### 실물 주석과 YOLO26n-seg 전환

12/11 후속 요청은 수집한 실물 RGB의 증강, 정답 마스크 작성, YOLO26n 계열 학습이다. 형상 B/C/H와 마스크가 목적이므로 YOLO26n-seg를 선택했다. 기존 YOLO11 완료 모델의 성능과 새 구조의 효과를 혼동하지 않도록, 새 학습의 완료 후보는 실제 Segment26 head·nano scale·reg_max=1인 모델만 선택한다. 최초에는 공식 COCO 사전학습 가중치를 초기화 전용으로 쓰고 출력 클래스를 세 가지로 학습한다. 기존 YOLO11 가중치로 자동 대체하지 않는다. label(N/H/F) 설정과 사용자의 batch12는 유지했다.

수집 session capture-20261210-235928-162271의181개 PNG는 manifest 기록과 파일 SHA·decoded RGB SHA·640×480 격자가 모두 일치했다. TXT 정답은 없었다. 자동 라벨 제안을 그대로 정답으로 사용하면 기존 인식 오류가 학습 정답으로 고정될 수 있으므로, 학습 모델과 독립된 색 분리 초안을 만들고 GPT로 전체 화면과 확대 영상을 검토했다. HSV에서 청록 배경과 흑백 물체의 채도·명도 차이를 이용하고, local GrabCut에서 RGB 색 분포와 경계 연결을 이용해 윤곽을 정리했다. HSV는 마스크 작성에 사용했으며 YOLO 입력은 RGB로 유지한다.

초기 contour 초안에는 격자·그림자·금속 홈의 돌출부와 B/C/H 혼동이 있었다. 같은 배치의 원본을 비교해 분류를 수정하고, RGB 기반 전경 정리와 가는 돌출부 제거를 적용했다. 흑백 물체는 별도로 분리해 접촉한 물체의 색이 다르면 합침을 줄였다. 같은 색으로 맞닿아 개별 경계를 결정할 수 없는 영상, 손에 가려진 영상, 작은 검정 C/H를 확대해도 확정하기 어려운 영상은 프레임 전체를 보류했다. 의심 물체만 라벨에서 빼고 그 사진을 학습에 넣으면 거짓 배경 정답이 생기기 때문이다.

최종 검토에서는112번 프레임의 작은 B 마스크 하단에 보드 배경이 포함된 것을 추가로 확인해 해당 프레임도 보류했다. 최종 산출물은86장·756인스턴스(B392/C162/H202)이며95장 보류다. 모든 초안의 보존과 확정 여부를 annotations.yaml에서 추적한다. 이는 AI-reviewed CV-derived annotations이며 독립된 현물 정답이나 사람이 검수한 자료라고 표시하지 않았다. 특히 불분명한 소형 검정 C/H는 GPT 확대 검토에서도 물리적 정답을 확정하지 않았다.

각 승인 이미지에는 원본 PNG 복사본, YOLO 정규화 polygon TXT, 인스턴스 ID를 저장한 uint16 PNG를 만들었다. 원본 SHA와 복사본은 모두 일치했다. TXT를 역변환해 그린 mask와 저장 mask의 최소 IoU는1.0이었다. 이 값은 같은 주석을 두 포맷으로 저장한 인코딩 정합성이며, 실제 정답과의 IoU나 주석 정확도100%를 뜻하지 않는다. 검토 도구의 split 보존 문제도 수정해 val/test 자료를 train으로 이동시키지 않도록 확인했다.

증강은 학습 위험도에 맞춰 색 변동HSV(.005/.20/.25), 회전±10도, 위치±5%, 배율약0.8–1.2로 시작한다. 영상과 polygon에는 같은 affine 행렬을 적용하고, HSV는 영상의 색에만 적용한다. 기대 효과는 기존의 정확한 위치·규모·명암에 대한 의존을 줄이는 것이며 증강만으로 새로운 실물 형상 정보를 얻는 것은 아니다. 원본8장×3개 변화의 RGB 미리보기와, 승인된 polygon을 함께 변환한8장×3개 변화의 미리보기를 만들고 직접 표시를 확인했다. 완전한 학습 배치 파이프라인이나 학습 개선 효과를 검증한 결과로 확대하지 않는다.

설치된 Ultralytics8.4.216에서 YOLO26n-seg YAML 모델을 실제로 구성해 nano/Segment26/reg_max1/tasksegment를 확인했다. YOLO11 후보가 새 학습에 선택되지 않는 것도 확인했다. 공식 PT 다운로드는 도구 환경의 DNS 실패로 종료돼 사전학습 파일이 없으며, 새 model-family를 적용한 dry-run은 해당 파일 경로를 명시하며 종료한다. 실제 학습은 아직 시작하지 않았다. 새 구조 자체의 효과를 비교할 수치도 아직 없다. 이전 shape 증강 dry-run 성공은 모델 계열 변경 전 합성 데이터·YOLO11 입력 검사의 기록이다.

후속 사용자 실행도 데이터 검사 후 같은 초기화 파일 부재로 중단됐다. COCO 사전학습 모델의 가중치로 시작하는 전이학습을 선택했으므로, 구조 YAML만 준비한 상태로는 이 학습 설정을 실행할 수 없다. `learning.py fetch-model`을 추가해 [공식 배포 가중치](https://github.com/ultralytics/assets/releases/tag/v8.4.0)를 명시적으로 준비한다. 다운로드 임시 PT를 실제로 열어 nano/Segment26/reg_max1/80클래스를 확인하고 기존 파일을 덮어쓰지 않는 방식으로 게시한다. 이는 모델 구조·파일 준비 검사이며 B/C/H 성능 검증이 아니다. 기존 PT가 있으면 같은 검사만 수행하고 학습이나 best 갱신은 하지 않는다. 최초 import의 settings.json 쓰기 경고는 프로젝트 JSON 차단 정책에서 발생하며 이후 설정은 YAML로 저장한다. 가중치 파일 누락과 구분해 해석한다.

12/11 01:08 KST 이후 사용자 실행에서는 `downloaded_verified`가 출력됐다. 저장된 PT는6,719,965바이트이며 직접 계산한 SHA-256도 사용자 출력의 `361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f`와 일치했다. 따라서 초기 파일 부재는 해소됐다. `classes: 80`은 COCO 초기화 모델의 클래스 수이고, 실제 학습 목표는 계속 B/C/H 3클래스다. `actual_training_started: false`는 fetch가 학습을 실행하지 않았다는 표시다. 사용자 후속 로그는 완료 가중치 선택 단계까지이며 아직 `status: dry_run`이나 준비 완료가 나오지 않았다. 같은 시점의 실행 잠금이 사용 중이어서 중복 검사·학습은 시작하지 않았다. 반복된 JSON 경고와 별개로 settings.yaml 저장은 확인했다.

이번 오류의 accumulated-shape-4eef2c8c8c98911f9257은 train8,625/val976/test1,028장이고 출처는 MuJoCo 합성 수집본이다. AI 주석을 작성한 실물86장은 아직 이 snapshot에 포함되지 않았다. 사전학습 파일을 준비하면 이 합성 학습의 dry-run을 재개할 수 있으며, 실물 fine-tuning은 아래의 독립 세션 준비와 별도 --data 선택으로 이어간다. 앞선 도구 환경의 공식 URL 재접속은 DNS 실패였고, 이후 사용자 실행에서 초기 파일 준비가 확인됐다. 새 모델 학습·실물 개선은 아직 확인되지 않았다.

현재 승인 자료는 같은 촬영 session의 train split이다. 독립 val/test 세션을 만들지 않고 프레임이나 증강본을 무작위 분할해 평가 수치를 내지 않는다. 별도 촬영과 주석이 준비되면 YOLO26n-seg 사전학습 파일을 확인하고, 실물 학습 snapshot의 --data를 명시한 dry-run을 거쳐 학습한다. 원본·주석·가중치·진행 중 run은 보존했고, 추가한 준비 도구는 기존 learning.py 명령으로 연결했다. 산출물과 재현 명령은 README 및 dataset 문서에 있다.

### 실물 AI 주석 편입과 조명 증강 구현

12/11 후속 요청은 검토한 실물 AI 주석을 실제 학습 입력에 포함하고, 조명·밝기 변화에 대응할 방법까지 구현하는 것이다. 이번에는 데이터 편입과 추가 광학 증강을 구현·확인했다. 기존 train-10은 이전 합성 snapshot을 사용하며, 새 구성의 실제 학습과 실물 성능 평가는 사용자가 다음 단계에서 진행한다.

#### 실물 주석을 train에 포함한 이유와 검토

합성 자료만으로 학습한 모델은 실제 배경·재질·촬영 응답을 직접 학습하지 못했다. 따라서 기존 합성 자료를 보존하면서 검토된 실물 사례를 train에 추가했다. 자동 주석 오류의 재학습을 줄이기 위해 승인된 전체 프레임만 사용한다. 86장 전체에서 원본 PNG SHA·decoded RGB SHA·클래스·polygon·uint16 인스턴스 mask를 대조했고, 10개 검토 sheet도 다시 확인했다. 756개의 polygon을 래스터화한 결과는 저장 mask와 같았다. 이는 인코딩 정합성 검사이며 독립 주석 정확도 측정과 구분한다.

새 `prepare-real` 명령은 draft·val/test 세션·잘못된 클래스·마스크 불일치를 거절한다. 실물 export는 원본과 별도로 복사해 이후 원본 주석 편집이 이전 snapshot을 바꾸지 않도록 했다. AI 검토 출처, human_verified=false, independent_ground_truth_available=false를 그대로 저장하고 95장 보류는 제외했다. 원래 주석의 standalone training_ready=false도 보존했다. 합성 validation과 결합한 train 기여분의 준비 상태를 별도로 표시하므로 실물 평가 준비와 혼동하지 않는다.

`training_data.py`의 기존 등록·누적 builder를 재사용하고 실물에만 capture session/scene 출처 분기를 추가했다. 시뮬레이션 seed를 가정하지 않고 이번 실물은 한 session/scene 그룹으로 기록했다. 명시적으로 재검토한 주석판은 승인 장수가 줄어들어도 이전판을 대체할 수 있다. 다음 기본 누적 준비에서도 등록된 실물은 유지된다.

| split | 이미지 | 인스턴스 | 이번 변화 |
| --- | ---: | ---: | --- |
| train | 8,711 | 35,097 | 합성 8,625장에 실물 86장·756개 추가 |
| val | 976 | 4,111 | 기존 합성 자료의 파일명·RGB SHA·라벨 SHA 모두 보존 |
| test | 1,028 | 4,100 | 기존 합성 자료의 파일명·RGB SHA·라벨 SHA 모두 보존 |

혼합 snapshot은 `accumulated-shape-6474dd9976d909ecf3d6`이며 `current`가 이를 가리킨다. 총 10,715장·43,308개다. 실물 86장의 클래스는 B392/C162/H202이며 train 이미지의 약 0.99%다. 별도 복제나 가중 표집은 하지 않았다. 이후 효과가 작으면 실물 비중을 별도 실험 변수로 비교해야 한다. 현재 구성에서 validation/test 성적은 계속 합성 성능이다.

#### 밝기 관측과 방법의 선택

밝기 문제를 전부 조도 부족으로 해석하지 않고, 승인된 86장의 객체 내부와 주변 배경을 비교했다. OpenCV의 8-bit grayscale 영상에서 객체 내부 평균을 구하고, 객체 mask를 11×11 커널로 확장한 영역에서 모든 객체를 제외한 주변 띠를 배경으로 삼았다. 객체와 해당 배경 평균의 절대차를 국소 대비로 정의했다.

| 본체 색 | 객체 수 | 객체 평균 gray의 중위값 | 국소 평균 대비의 중위값 |
| --- | ---: | ---: | ---: |
| 검정 | 474 | 29.99 | 9.79 |
| 흰색 | 282 | 208.53 | 153.30 |

선별된 영상에서는 검정 물체와 주변 배경의 평균 밝기 차이가 작다. 따라서 전체 V 배율 외에 암부의 비선형 변화와 대비 변화를 학습시키는 방법을 선택했다. 위 수치는 보류한 95장을 포함하지 않으며, 실패 원인이 조명 하나라고 확정하는 근거도 아니다. 단위는 0–255 디지털 영상 코드값이다. 보정된 광도계·카메라 응답이 없으므로 lux나 cd/m²로 환산하지 않는다.

추가 광학 증강은 정규화 영상의 Gamma `I'=I^gamma`, 채널별 평균 기준 대비 `I'=alpha*(I-mu)+mu`, 위치별 완만한 Gaussian 투과율장을 구현했다. Gamma<1은 암부를 밝게 하고 >1은 어둡게 하며, 0으로 소실된 신호를 복원하지는 않는다. 국소 암부는 고정 위치에만 생기는 조명 편차를 근사한다. 8-bit RGB Gaussian noise도 선택 가능하지만 실측 센서 노이즈 모델이 아니므로 기본 선택에서 제외했다.

설정은 `learning.py` 상단 `SHAPE_TRAIN_PARAMS["photometric"]`에 모았다. 기본은 oneof, 확률 0.70으로 한 종류만 선택하며 Gamma 0.70–1.40, 대비 0.80–1.20, 국소 암부 중심 투과율 0.55–0.85, 폭은 영상 짧은 변의 0.20–0.50이다. 각 선택 weight는 Gamma·대비·국소 암부가 1, noise가 0이다. 여러 열화를 강하게 중첩하지 않기 위한 초기값이며 실물 최적화 결과가 아니다. 추가 증강을 건너뛰는 30%에도 기존 HSV는 적용된다. 단독 비교에는 mode와 p를 바꾸고, 추가 증강 기준선은 mode=off로 선택한다.

이 방법은 같은 형상 정답에 여러 외관을 연결해 검출·분할 손실의 기대값을 줄이는 학습이다. 손실 함수·클래스·YOLO26 구조를 바꾸거나 형상·조명 특징의 분리를 직접 강제하지 않았다. 강건성의 개선 여부는 아래 독립 실물 평가 계획으로 검증한다.

#### 실행 경로와 확인한 범위

새 `photometric.py`는 이미지 배열만 바꾸고 instances·클래스·좌표는 보존한다. 기존 SegmentationTrainer의 dataset builder를 호출한 다음 train의 RandomHSV 직전에 삽입한다. 데이터로더 worker 생성 전에 연결하고, mosaic 종료로 transforms가 재생성되면 다시 넣는다. validation/test 및 실제 RGB 추론에는 추가 변환이 없고 handling 설정도 유지했다. 선택 라이브러리의 기본 CLAHE/Blur가 섞이지 않도록 shape의 augmentations=[]를 명시했다. 추가 패키지는 설치하지 않았다.

실제 86장의 YOLODataset에서 영상의 픽셀은 달라지고 mask·class·bbox·batch index는 같음을 확인했다. 중복 삽입 방지, HSV 직전 위치, validation 미삽입, 기본 workers=0의 실제 두 장 배치와 mosaic 재구축 이후 배치를 확인했다. workers=2 실행은 도구 환경의 Unix socket setsockopt PermissionError로 중단해 성공으로 기록하지 않았다. 상단 기본 workers=0은 유지한다. 학습 전체·GPU 학습·실물 예측 강건성의 검증은 아직 수행하지 않았다.

`photometric-preview`로 원본 86장·756개의 디지털 통계와 8개 비교 화면을 만들었다. 원본·Gamma·대비·국소 암부에 같은 윤곽을 표시한 개별 변환 진단이며, 실제 학습의 기하 변환과 후속 HSV까지 포함한 전체 분포는 아니다. [첫 배치 비교](../runs/perception/real-augmentation/photometric/capture-20261210-235928-162271-frame-000001-photometric.jpg)와 [다른 배치 비교](../runs/perception/real-augmentation/photometric/capture-20261210-235928-162271-frame-000117-photometric.jpg)를 직접 확인했다. 전체 통계·샘플 파라미터·데이터로더 확인 범위는 같은 폴더의 photometric.yaml에 있다.

기존 train-10은 이전 고정 data.yaml을 계속 가리키고, shape/handling best와 handling_current도 유지됨을 확인했다. 전체 학습 `--dry-run`은 다른 실행이 가진 .training.lock 때문에 시작 단계에서 거절됐다. 잠금을 제거하거나 실행 중인 학습을 중단하지 않았다. 데이터 전수 검사와 실제 데이터로더 확인은 위 범위에서 완료했다. 기존 학습 종료 후 `--dry-run`을 다시 확인하고 사용자가 새 학습을 시작한다. [등록·미리보기·학습 명령](dataset.md#실물-ai-주석을-학습에-등록하고-조명-증강-사용)에 실행 순서를 모았다.

### 광학 증강의 타당성 검토와 비교 실험 설계

아래는 실물 편입과 추가 증강 구현 전인 12/11 03:02의 설계 검토 기록이다. 이후 구현·선택된 입력과 확인 결과는 바로 위 절을 따른다.

이번 단계의 연구 질문은 ‘같은 B/C/H 형상의 명암·색·국소 조명을 변화시키면 실제 D435i 영상에서 검출과 마스크의 안정성이 향상되는가’이다. 사용자는 설계 검토를 선택했으므로 아래 내용은 비교 실험 계획이다. 학습 코드·증강 설정·실행 중인 학습은 변경하지 않았다. 형상 인식이 우선이며 N/H/F 및 로봇 제어 평가는 후속 단계로 둔다.

#### 현재 적용 상태와 해석 범위

2026-12-11 02:55 KST에 읽은 `train-10/training.yaml`은 `in_progress`이며 YOLO26n-seg와 공식 초기 가중치 SHA `361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f`를 기록했다. `results.csv`에는 4 epoch까지 기록돼 있고, 해당 행의 mask mAP50은 0.99025, mask mAP50–95는 0.90225다. **두 값은 합성 validation 성적**이다. 이전 절의 초기 파일 누락·학습 시작 미확인 기록 이후 실제 학습이 시작된 근거이며, 정상 완료나 실물 인식 성공의 근거로 사용하지 않는다. 실행 중 생성된 best 파일도 완료 모델로 승격하지 않는다.

| 항목 | 이번에 읽은 코드·환경·산출물 | 실험 설계에 주는 의미 |
| --- | --- | --- |
| 형상 입력과 모델 | RGB, YOLO26n-seg, B/C/H 3클래스 | YOLO11과의 구조 비교는 별도 실험으로 분리한다. |
| 학습 자료 | accumulated-shape-4eef2c8c8c98911f9257, 합성 train 8,625 / val 976 / test 1,028장 | 실물 fine-tuning 효과가 섞이지 않은 합성 학습 기준선이다. |
| 명시된 광학 증강 | HSV H/S/V = 0.005 / 0.20 / 0.25 | 현재 밝기 배율 범위는 0.75–1.25다. |
| 기하 증강 | 회전 ±10도, 이동 ±5%, 배율 약 0.8–1.2 | 모든 광학 비교군에서 동일하게 유지한다. |
| 추가 광학 증강 | Gamma·대비·국소 조명·노이즈·consistency 미구현 | 제안값을 현재 학습에 적용된 값으로 보고하지 않는다. |
| 선택 라이브러리 | /usr/bin/python3의 Ultralytics 8.4.216, Albumentations 미설치 | 현재 `augmentations=None`에서 선택적 Albumentations 단계는 건너뛴다. |
| 실물 주석 | 181장 중 AI 검토 86장·756인스턴스, 95장 보류 | train 전용이며 현재 합성 snapshot에 포함되지 않았다. 독립 평가용 정답을 별도로 확보한다. |

설치된 상류 `RandomHSV.apply_image`는 내부 BGR 영상을 HSV로 바꾼 뒤 색상 LUT를 적용하고 BGR로 되돌린다. V에는 `clip(V * (1 + r_v), 0, 255)`, `r_v ~ U(-hsv_v, hsv_v)`가 적용된다. 모델 입력 전체를 HSV 채널로 바꾸는 구성은 아니다. 별도의 0.6–1.4 밝기 배율과 `hsv_v=0.4`를 함께 사용하면 밝기 변화가 중첩되므로 처음에는 하나만 조정한다.

`augmentations=None`은 언제나 ‘추가 증강 없음’을 뜻하지 않는다. 설치된 Ultralytics 소스는 Albumentations가 있으면 Blur·MedianBlur·ToGray·CLAHE를 각각 확률 0.01로 구성하고 Gamma·BrightnessContrast는 확률 0으로 둔다. 현재는 해당 패키지가 없지만, 향후 설치하면 환경 변경만으로 기준선이 달라질 수 있다. 비교 실험에서는 사용할 목록을 명시하고, 추가 변환이 없는 군은 `augmentations=[]`로 고정해 이 차이를 제거한다.

#### 방법을 선택하는 이유와 이론적 범위

광학 증강은 좌표가 같은 영상에 다른 외관을 부여하는 지도학습이다. 학습 영상 `x`, 정답 `y`, 광학 변환 `T_phi`, 변환 파라미터 분포 `q`에 대해 다음 손실의 기댓값을 줄인다.

\[
\min_\theta \mathbb E_{(x,y)\sim P_{\mathrm{train}},\,\phi\sim q}
\left[\mathcal L_{\mathrm{det+seg}}(f_\theta(T_\phi(x)),y)\right].
\]

같은 정답을 여러 외관과 연결하면 특정 명암에 의존하는 예측을 줄일 수 있다. 다만 이 목적함수에는 형상 표현과 조명 표현을 직접 분리하는 항이 없다. 이번 단계의 목표는 **조명 조건별 예측 강건성의 향상**으로 쓰며, 잠재 공간의 분리나 조명 불변성이 확보됐다는 결론은 별도 측정 전에는 사용하지 않는다. 좌표를 유지하는 변환이라도 암부·포화로 식별 정보가 없어지면 유효한 학습 사례가 아니므로 증강 미리보기에서 이를 확인한다.

`I = R * L`과 Lambertian 반사는 외관 변화의 원인을 설명하는 근사다. 이미 ISP를 거친 8-bit RGB의 V 배율이나 Gamma는 실제 광량·노출의 변화를 완전히 재현하지 않는다. Gamma는 정규화 영상에 `I' = I^gamma`로 정의하며, 이 규약에서는 gamma < 1이 밝게 한다. 원본 값이 0으로 소실된 영역은 이 변환으로 복원되지 않는다. 대비는 `clip(alpha * (I - mu) + mu)`로 정의하고 `mu`의 계산 영역·채널 규약을 고정한다.

국소 조명은 영상 위치별 완만한 배율장으로 근사할 수 있다. 실제 물체의 접촉 그림자·재질별 정반사는 렌더러의 광원·재질을 바꾸는 별도 실험이 적합하다. RGB Gaussian noise는 센서 열화에 대한 간단한 강건성 시험으로 부르고, 실측 noise 계수가 없으면 물리적 D435i 센서 모델이라고 부르지 않는다. CLAHE·Retinex의 상시 추론 전처리와 광학 증강도 별도 실험 요인으로 분리한다.

#### 한 번에 한 요인을 바꾸는 1차 비교

다음 표의 범위·확률은 초기 탐색 제안이며 D435i에서 산출한 최적값이 아니다. P2–P5는 각각 P1에 한 종류만 추가하고 P1과 비교한다. P0에도 공통 기하 증강은 유지하므로 ‘모든 증강을 끈 군’으로 부르지 않는다.

| 실험군 | 광학 변환 | 직접 비교와 연구 질문 |
| --- | --- | --- |
| P0 | HSV H/S/V = 0/0/0, 추가 변환 없음 | P1과 비교해 현재 HSV 증강의 효과를 분리한다. |
| P1 | 현재 HSV = 0.005/0.20/0.25, 추가 변환 없음 | YOLO26의 광학 비교 기준선이다. |
| P2 | P1 + Gamma, gamma 0.6–1.5, 적용 확률 0.3 | 암부의 비선형 변화가 검정 물체의 인식을 개선하는가. |
| P3 | P1 + 대비, alpha 0.7–1.3, 적용 확률 0.3 | 물체와 배경의 대비 변화에 대응하는가. |
| P4 | P1 + 완만한 국소 암부, 중심 투과율 0.35–0.85, 적용 확률 0.3 | 좌우·위치별 조명 편차에 대응하는가. 마스크의 중심·폭 분포도 기록한다. |
| P5 | P1 + RGB Gaussian noise, 표준편차 1–5/255, 적용 확률 0.3 | 후처리 RGB 노이즈에 대한 민감도가 줄어드는가. |

P1의 HSV는 현재처럼 매 학습 호출에 적용하고, P2–P5의 추가 변환 확률만 0.3으로 둔다. 변환 순서는 공통 기하 변환 → 해당 군의 추가 광학 변환 → HSV → 모델 입력 정규화로 고정한다. 이는 현행 상류에서 선택적 Albumentations가 HSV보다 먼저 오는 순서와 맞춘 설계다. 변환 파라미터는 표의 범위에서 균등 표집하는 안으로 시작하고 적용 순서·clipping 비율을 함께 기록한다. ‘완전히 원본인 광학 입력을 30% 유지’하는 조건과 여러 변환의 `OneOf` 조합은 그다음 실험으로 분리한다. 이를 1차 비교에 동시에 도입하면 추가 기법과 적용 확률의 효과가 섞인다. 물리 기반 재렌더링, 실물 fine-tuning, feature consistency 역시 각자 별도 단계로 비교한다.

가장 먼저 P1의 실물 기준 성능을 확보하고 P0·P2·P3를 비교한다. 검정 물체의 실패가 실제 국소 암부와 함께 증가할 때 P4를 우선하며, 노이즈가 주요 열화로 확인되면 P5를 앞당긴다. 원본과 증강 영상 모두에서 물체·스티커가 판독 가능한지 먼저 검토하고, 여러 강한 변환의 중첩으로 실패를 만드는 설정은 제외한다.

#### 초기 가중치·학습 예산을 고정하는 방법

현재 실행기는 새 run 이름이나 `project`를 주더라도 기본적으로 task 공통 경로에서 최신 완료 가중치를 검색한다. 따라서 P1 완료 후 P2를 기본 명령으로 시작하면 P1의 학습 결과를 이어받아 공정한 비교가 깨질 수 있다. `initial_model`만 같은 값으로 지정해도 완료 후보가 있으면 이 문제를 해결하지 못한다.

현행 코드로 가능한 방법은 **같은 정상 완료 B/C/H YOLO26 checkpoint의 절대 경로를 모든 군의 `model`에 명시**하고 그 SHA를 고정하는 것이다. 공통 출발점으로 train-10을 사용할 경우 정상 완료와 checkpoint 계약 검사를 먼저 통과해야 한다. 이 비교가 답하는 질문은 ‘동일한 합성 학습 모델에 추가 학습할 때 증강이 주는 효과’이며, COCO에서 처음부터 학습한 증강 효과와 구분한다. 공식 80클래스 PT를 `model`에 바로 지정하면 현행 완료 B/C/H 검사에 걸린다. COCO 출발의 독립 반복 실험에는 명시적 초기화 선택 경로의 추가 설계가 필요하며 이번에는 구현하지 않았다.

모든 군은 동일한 불변 data.yaml과 export의 내용 SHA `46811c81f07a8d2c8c5a60669e4009d9ebe96f9918f3798fdfab5c90cd6a09bb`, 이미지 해상도 640, 기하 증강, 데이터 비율, optimizer·실효 학습률, AMP 설정을 공유한다. `batch=-1`은 자동 배치이므로 비교 시에는 공통으로 수용되는 양의 배치를 정하고 고정한다. `optimizer=auto`에서는 지정한 lr0가 실효 학습률과 다를 수 있으므로, optimizer를 한 번 정한 후 모든 군에서 종류와 학습률을 동일하게 적용한다. 같은 시드와 데이터 순서를 사용하고 확률 변환의 독립 난수까지 완전히 동일하다고 가정하지 않는다.

초기 선별은 같은 20 epoch·`patience=0`의 예산을 제안한다. seed 20261205로 비교한 뒤 상위 후보와 기준선은 같은 세 seed에서 다시 비교하고 평균·편차를 보고한다. 이는 학습 수렴을 보장하는 epoch 수가 아니라 비용을 제한하는 예비 실험이다. 당시 첫 4 epoch의 누적 시간 약 2,065초를 단순 비례하면 20 epoch는 군당 약 2.9시간, 여섯 군은 약 17시간이다. 실행 초반 비용과 장치 부하가 포함된 거친 예산 추정이므로 다음 실제 실행에서 갱신한다. 최종 비교에서는 모든 군의 예산과 checkpoint 선택 규칙을 다시 고정한다.

#### 독립 실물 평가와 수치 산출 규칙

실물 AI 주석 86장·756개는 train 전용 출발점이다. `human_verified=false`, `independent_ground_truth_available=false`, `training_ready=false`이며, 같은 주석의 polygon–PNG 역변환 IoU 1.0은 주석 정확도를 평가한 값이 아니다. 불명확한 검정 C/H를 Gamma로 보기 좋게 만든 결과만으로 확정하지 않고, 실물 형상·다른 시점 등의 독립 근거로 정답을 결정한다. 보류 영상을 무주석 배경으로 학습에 넣지 않는다.

새 평가의 초기 수집안은 validation 8개 배치와 test 12개 배치에 각각 기준 조명·저조도·밝은 조명·좌측 암부·우측 암부의 다섯 조건을 적용한 총 100장이다. 제안된 수집량이며 현재 확보한 독립 평가 데이터의 수가 아니다. 같은 배치의 다섯 영상과 연속 촬영본은 반드시 같은 split에 둔다. 물체 종류·흑백·위치를 가능한 한 균형 있게 배치한다. 같은 실물을 재사용하면 새로운 배치·조명에 대한 일반화를 평가하는 것이며 새 물리 개체에 대한 일반화와 구분한다. 빈 보드는 별도 음성 장면으로 추가하고 분모를 기록한다.

한 배치를 고정한 조명 비교는 조명 효과를, 새로운 배치의 비교는 일반화를 확인한다. 통제 촬영은 exposure·gain·white balance를 고정하고, 실제 자동 노출 운용은 별도 조건으로 평가한다. lux가 없으면 조명 장치·위치·설정과 RGB 통계를 기록하고 lux로 환산하지 않는다. 센서 설정과 조도 메타데이터는 촬영 시 별도로 확보해야 하며 현재 capture가 모두 자동 기록한다고 가정하지 않는다. 물체 내부·주변의 밝기 차이, 암부·명부 끝값 비율, 물체 픽셀 크기를 비교해 단순 밝기 부족과 크기·위치 편향을 구분한다.

| 평가량 | 계산 규칙 |
| --- | --- |
| 운용 Recall | 모든 비교군에 공통인 confidence와 최대 검출 수를 validation에서 정한 뒤 고정한다. GT와 예측 mask의 IoU ≥ 0.5를 기준으로 일대일 대응시키고, 클래스까지 맞은 TP / 전체 GT를 계산한다. 미검출과 오분류는 성공 분자에서 제외한다. |
| 평균·최악 조건 Recall | 전체 GT를 합친 micro Recall과 조명별 Recall의 macro 평균을 함께 보고한다. Worst-group은 GT가 있는 사전 정의 조명군 Recall의 최솟값이며 각 군의 TP/GT도 적는다. |
| 마스크 품질 | 공통 AP 평가 규약의 mask mAP50·mAP50–95와 대응 객체의 mask IoU를 보고한다. 대응 IoU에는 대응 수/전체 GT를 함께 붙여 미검출이 많은 모델의 평균이 좋아 보이는 문제를 막는다. |
| C/H 혼동 | 클래스와 무관한 공간 대응에서 C→H와 H→C 개수 / 대응된 실제 C·H 수를 계산한다. C·H 전체 GT 수와 미검출 수도 함께 기록한다. |
| 오탐 | 미대응·오분류 예측을 포함한 FP/프레임과 빈 보드에서 1개 이상 검출한 프레임/전체 빈 보드 프레임을 보고한다. 정의가 불분명한 FPR 하나로 합치지 않는다. |
| 중심점 오차 | 이번 RGB 단계는 대응 마스크 중심의 원본 영상 좌표 오차(px)다. mm 단위 3D 중심점은 실측 RGB-D 보정과 독립 3D 정답 확보 후 평가한다. |

confidence는 우선 0.25를 출발값으로 비교할 수 있으나 test를 보며 바꾸지 않는다. AP용 후보 confidence floor와 운용 Recall 문턱을 구분한다. 조명별 성능 편차는 각 군의 표본 수와 함께 보고하고, 신뢰구간을 계산하면 연속 프레임이 아니라 독립 배치를 표집 단위로 사용한다. 각 run의 best epoch는 같은 합성 validation fitness 규칙으로 선택한다. 증강 실험군·범위와 운용 문턱은 별도 실물 validation에서 정한 뒤 고정 test에 적용한다. 이 설계는 실물 학습 0장과 실물 validation을 이용한 모델 선택을 구분해 기록한다. 선택 시 최악 조건 Recall을 주 지표로 두고 정상 조명 Recall·오탐의 허용 범위를 validation 평가 전에 정한다.

이번 검토로 광학 증강의 비교 대상, 공정한 초기화 조건과 실물 평가 규칙을 정리했다. 조명 변화가 기존 미검출의 주원인인지, 어떤 증강이 실제로 개선하는지는 아직 실험 결과가 없다. 다음 행동은 진행 중인 기준 학습 결과를 보존하고 독립 실물 정답을 확보한 뒤, 동일 출발점의 P0/P1/P2/P3 비교를 수행하는 것이다.

### 완료 가중치 비교와 수치 해석

2026-12-10 후속 비교에서는 저장된 가중치 중 실물 카메라 시험에 사용할 후보를 확인하였다. 정상 완료 기록과 실제 checkpoint의 task·클래스가 일치하는 후보는 형상 `train-5`, `train-8`과 라벨 `handling/train`이다. 중단·실패·완료 미확인 run 및 과거 13개 자산 분류 모델은 현행 B/C/H·N/H/F 후보에서 제외하였다. 이번에는 가중치를 갱신하는 학습을 실행하지 않고 저장된 모델을 평가하였다.

라벨 모델의 `best.pt`는 정상 저장돼 있다. `handling/train`은 73 epoch에서 종료됐으며, 최고 validation 성적에 대응하는 가중치는 43 epoch의 모델이다. `weights/best.pt`와 마지막 epoch의 `weights/last.pt`가 각각 존재한다. 완료 기록의 SHA-256과 실제 best 파일이 일치하며, 파일 크기는 5,460,954바이트다. 사용자가 학습 화면에서 본 0.9 이상의 수치와 비교할 기록은 다음 라벨 모델의 행이다.

| 모델·평가 자료 | Precision | Recall | bbox mAP50 | bbox mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| N/H/F best, 학습 당시 validation 1,494 crop·439개 스티커 | 0.97709 | 0.94934 | 0.99010 | 0.93293 |
| 같은 best, 이번 test 1,343 crop·344개 스티커 | 0.98144 | 0.97825 | 0.99408 | 0.97153 |

Precision은 검출 중 올바른 검출의 비율, Recall은 정답 중 검출한 비율이다. 위 표의 P/R은 Ultralytics의 평균 F1 최대 지점이며 실제 운용 confidence 0.5의 판독률과 구분한다. IoU는 예측 영역과 정답 영역의 교집합 면적을 합집합 면적으로 나눈 값이다. mAP50은 IoU 0.5에서 클래스별 precision–recall 곡선의 면적을 평균한다. mAP50–95는 IoU 0.50부터 0.95까지 0.05 간격의 열 기준에서 다시 평균한다. N/H/F 세 클래스에서는 총 30개 AP의 평균이다. 따라서 0.93293을 곧바로 ‘전체 이미지의 93.293%를 맞혔다’고 해석하지 않는다.

실제 운용에 가까운 별도 판정에서는 confidence 0.5와 NMS IoU 0.45를 고정하고 기존 `resolve_handling`을 적용했다. 스티커가 있는 344개 정답 crop 중 **336개 정답, 5개 오분류, 3개 UNKNOWN**이어서 클래스 정답률은 336/344=97.67%다. 스티커가 없는 999개 crop에서 N/H/F로 잘못 수용한 사례는 0개였다. 이 결과는 GT 물체 bbox로 잘라 준 입력에 대한 결과이며, 앞단 형상 미검출·예측 crop 오차·물체 소속 거절을 포함한 전체 파이프라인 성능은 아니다.

형상 모델 비교는 별도의 B/C/H 마스크 과제다. 과거 각자의 validation 성적을 직접 비교하지 않고, 현재 누적 자료의 동일 validation **976프레임·92개 seed/scene 그룹·4,111개 물체**를 두 모델에 입력했다. 입력 640, AP 후보 confidence 0.001, NMS IoU 0.7, `rect=False`, batch 4, CPU 4 threads를 공통으로 사용했다.

| 형상 가중치 | 공통 validation bbox mAP50–95 | 공통 validation mask mAP50–95 |
| --- | ---: | ---: |
| `mujoco/train-5/weights/best.pt` | 0.29327 | **0.27429** |
| `mujoco/train-8/weights/best.pt` | 0.27590 | 0.25815 |

마스크 mAP50–95를 기준으로 `train-5`를 우선 시험 후보로 선정했다. 차이는 0.01614, 즉 1.61 percentage points이며 반복 학습 간 변동이나 통계적 유의성을 측정한 값은 아니다. 두 형상 모델은 workshop 6,500장이 추가되기 전 자료로 학습됐다. 현재 validation에는 과거 380장과 새 장면 596장이 함께 들어 있어, 과거 own-validation의 mask mAP50–95 0.65514/0.63429와 평가 분포가 다르다. **라벨 모델의 0.93과 형상 모델의 0.27은 모델·정답·데이터가 모두 다른 수치**다. 현재 형상 결과는 새 합성 장면까지 포함했을 때의 일반화가 부족함을 보여준다.

후보 선정에는 validation만 사용했다. 선정된 `train-5`의 현재 test **1,028프레임·98개 seed/scene 그룹·4,100개 물체**에서 mask mAP50–95는 **0.28910**이었다. confidence 0.25, NMS IoU 0.45에서 클래스가 맞고 mask IoU≥0.5인 예측을 정답과 일대일 대응시키면 1,760/4,100=**42.93%**를 검출했다. 빈판 26프레임의 오탐 프레임은 0개였다. 라벨 판독률이 높아도 앞단에서 누락된 물체에는 라벨 crop을 만들지 못하므로, 현재 전체 인식의 우선 개선 대상은 형상 검출·분할이다. 실물 시험에는 train-5와 완료 라벨 모델을 명시적으로 지정하되, 이 조합의 전체 성공률은 별도로 측정해야 한다.

기록된 train-5/8 학습 snapshot의 train과 현재 val/test 사이에는 원본 sample 및 seed/scene 그룹 교집합이 없었다. 과거 val은 현재 val에, 과거 test는 현재 test에 유지돼 있다. 초기화 계보 `train_smoke → train_pilot → mujoco/train_smoke_4e640 → train_16e640 → train-5 → train-8`의 조상 train/val과 현재 test도 scene 기준으로 분리돼 있다. 라벨 모델은 train_16e640에서 초기화됐다. 원본 메타데이터와 export split을 대조했으며 두 직접 학습 snapshot의 RGB에 대해서는 기존 evaluate가 동일 픽셀 중복 0건을 확인했다. 단, 현재 shape test의 58프레임·5scene과 handling test의 48crop·5scene은 과거 평가에서 사용한 조상 test scene을 보존한 것이다. 따라서 이번 결과를 프로젝트에서 한 번도 사용하지 않은 완전 신규 test 성능이라고 표현하지 않는다.

기본 경로 `output/runs/handling/best.pt`가 없었던 것은 자동 갱신 코드 적용 전에 시작한 run이어서 연결 단계가 실행되지 않았기 때문이다. 완료 가중치를 기존 게시 함수로 검증한 후 `train/weights/best.pt`를 가리키는 상대 링크를 생성했다. 원본 가중치는 그대로이며 `selection.yaml`의 `real_evaluation_verified`는 false다. 형상 기본 링크는 기존 train-8을 유지하고, 비교에서 선정한 train-5는 명시적 가중치 경로로 시험한다.

재현 근거는 `output/runs/migration/train-5-current-sim-val.yaml`, `train-8-current-sim-val.yaml`, `train-5-current-sim-test.yaml`, `handling-train-current-sim-test.yaml`, `sim-model-comparison.yaml` 및 각 run의 `training.yaml`, `results.csv`다. test 실행은 `learning.py evaluate --target shape|handling --weights <완료 best.pt> --data <해당 current/data.yaml> --out <새 YAML> --device cpu --threads 4`를 사용했으며 shape의 data 경로에는 `current/segment/data.yaml`을 지정했다. 실물 정답 성능과 카메라 실시간 처리는 이번 비교에 포함하지 않았다.

### 연구 질문과 검증 가설

기존 train-8 모델은 신규 workshop 자료 6,500장이 추가되기 전 데이터로 학습되었다. 기존 실물 영상 한 장의 기록에서는 보드 위 물체 세 개를 검출하지 못하고 배경에서 한 개의 오탐이 발생하였다. 이는 추가 검토가 필요한 실패 사례이며, 전체 실물 성능의 추정치로 사용하지 않는다.

| 연구 질문 | 현재 가설 | 검증할 관측량 |
| --- | --- | --- |
| 합성 데이터에서 학습한 특징이 실제 영상에서도 유효한가 | 실제 작업대와 유사한 배경·구도 및 조명·외관 변동을 포함하면 실물 물체 누락이 감소할 수 있다 | 동일한 실물 평가 자료에서 train-8과 신규 후보의 클래스별 재현율·마스크 성능 |
| 물체가 없는 장면의 오탐을 줄일 수 있는가 | 빈 보드 음성 영상이 배경을 물체로 예측하는 경향을 줄일 수 있다 | 고정 confidence에서 빈 보드 오탐 프레임 수/전체 빈 보드 프레임 수 |
| 모델 전이가 부족할 때 물체 후보를 확보할 수 있는가 | 고정 카메라에서는 빈 보드와 현재 깊이의 차이로 돌출 표면 후보를 추출할 수 있다 | 실제 물체 대비 후보 검출 비율, 병합·분할 오류, 깊이 누락에 따른 실패 |

가설 검증에서는 학습자료 변경과 모델 구조 변경을 동시에 수행하지 않는다. 우선 기존 구조를 유지한 후보를 비교하고, 실패 조건을 확인한 뒤 다음 변경을 선택한다.

### 방법 선택과 이론적 근거

형상 인식에는 YOLO11n-seg를 사용한다. 단일 RGB 영상에서 B/C/H 클래스, 바운딩 박스, 물체별 마스크와 신뢰도 점수를 출력한다. 같은 클래스가 여러 개 존재하더라도 서로 다른 인스턴스로 분리한다. 마스크는 영상에서 보이는 물체 영역을 대상으로 하며 가려진 전체 형상이나 3차원 CAD 모델을 복원하는 정답은 아니다.

마스크를 사용하는 이유는 후속 깊이 처리에서 배경과 인접 물체의 픽셀을 제외하기 위해서다. 바운딩 박스만 사용할 경우 사각 영역 내부에 여러 표면이 포함될 수 있다. 경량 n 모델은 현재 장비에서 학습과 추론을 비교하기 위한 기준 모델로 선정하였다. 다른 모델 크기에 대한 정확도·지연 비교는 아직 수행하지 않아 최적 구조로 확정하지 않았다.

학습은 합성 RGB와 정답의 쌍을 이용한 지도학습이다. 정규화 polygon 라벨을 학습용 마스크와 박스 정답으로 변환하고, 예측과 정답 사이의 손실을 역전파해 가중치를 갱신한다. 현재 설치된 Ultralytics 8.4.216의 YOLO11 경로에서 확인한 주요 손실은 다음과 같다.

| 손실 항목 | 적용 방법 | 줄이려는 오류 |
| --- | --- | --- |
| 클래스 손실 | Binary Cross-Entropy | B/C/H 분류 오류 |
| 박스 손실 | Complete IoU, CIoU | 박스 겹침, 중심 거리, 종횡비의 불일치 |
| 박스 거리 분포 손실 | Distribution Focal Loss, DFL | 박스 경계까지의 거리 분포 예측 오류 |
| 인스턴스 마스크 손실 | 픽셀 단위 Binary Cross-Entropy | 물체와 배경 픽셀의 구분 오류 |

다음 가중합은 기존 YOLO11 baseline의 손실을 설명한 것이다. 새 YOLO26n-seg는 reg_max=1로 DFL을 사용하지 않아 SHAPE_TRAIN_PARAMS에서 dfl=0으로 두며, 실제 head와 학습 기록에 맞춰 해석한다.

$$
L = \lambda_{\mathrm{cls}}L_{\mathrm{cls}} + \lambda_{\mathrm{box}}L_{\mathrm{CIoU}} + \lambda_{\mathrm{dfl}}L_{\mathrm{DFL}} + \lambda_{\mathrm{mask}}L_{\mathrm{mask}}.
$$

이전 YOLO11 실험에서는 완료 모델 train-8을 초기화 대상으로 선택했다. 현재 형상 학습은 YOLO26n-seg 완료 후보 또는 공식 COCO26n-seg 초기화 가중치를 선택한다. 기존 시각 특징을 초기값으로 이용하되 `resume=False`로 새 학습 실행을 시작한다. 학습 완료 시 생성되는 각 run의 `weights/best.pt`는 비교 후보이며, 최신 사용자 요청에 따라 정상 완료 후 task 기본 best.pt 링크도 해당 후보로 자동 갱신한다. 실물 독립 평가의 확인 상태는 자동 선택과 별도로 기록한다.

MuJoCo는 물체의 안정 자세와 합성 영상을 생성하는 데 사용한다. 물리 엔진의 상태로부터 정답을 얻지만, YOLO 학습이 물리 엔진을 통과해 역전파하거나 동작 보상을 최적화하는 구조는 아니다. 이 방법의 범위는 물리 기반 합성 자료를 이용한 시각 지도학습이다.

합성 장면은 실제 D435 사진을 참고해 작업대 배경과 구도를 조정하고, 조명·노출·물체 외관·카메라 조건·영상 노이즈를 변화시킨다. 전자는 실제 환경과 합성 환경의 외관 차이를 줄이기 위한 조정이며, 후자는 특정 합성 조건에 대한 의존을 줄이기 위한 domain randomization에 해당한다. 현재 카메라 구도에는 예제 내부 파라미터와 명목 치수를 사용하므로 사진 기반 조정을 실측 보정 완료로 해석하지 않는다.

### 데이터 구성과 학습 조건

형상 클래스는 B/C/H 세 개다. B1–B6, C1–C4, H1–H3은 크기가 다른 13개 합성 자산 ID이며 별도의 예측 클래스가 아니다. RGB와 함께 보존한 깊이 및 3차원 정답은 후속 기하 검증에 사용하며, 현재 YOLO의 입력은 RGB 3채널이다.

| 분할 | 형상 RGB 수 | seed/scene 그룹 수 | 역할 |
| --- | ---: | ---: | --- |
| Train | 8,625 | 784 | 가중치 갱신 |
| Validation | 976 | 92 | 학습 상태 확인과 설정 비교 |
| Test | 1,028 | 98 | 고정한 후보의 최종 합성 평가 |
| 전체 | 10,629 | 974 | 42,552개 물체 정답 포함 |

그룹 수는 seed와 scene ID를 이용한 보수적 집계이며, 모든 그룹이 실측한 독립 배치임을 확인한 수치는 아니다. workshop 6,500장은 500개 배치와 배치당 13개 외관 변형으로 구성된다. 빈 보드 200장은 100개 배치와 배치당 두 개 변형으로 생성하였다. 같은 배치의 외관 변형은 같은 분할에 두어 유사 장면이 학습과 평가 양쪽에 포함되는 것을 방지한다.

빈 보드의 정답은 물체 0개다. 별도 배경 클래스를 추가하지 않고 음성 영상으로 학습에 포함하였다. 빈 보드의 분할은 train 152장, validation 22장, test 26장이다. 기존 10,429장의 이미지·정답·분할을 보존한 상태에서 추가하였다.

| 설정 | 현재 값 | 선택 이유 또는 확인할 사항 |
| --- | --- | --- |
| 입력 크기 | 640 | 기존 모델·추론 경로와 조건을 맞춘 기준값 |
| Batch | 12 | 현재 사용자 설정값; 이전 완료 run은8이었으며 새 GPU 사용량은 기록 필요 |
| 학습 상한 | 500 epoch | 조기 종료와 함께 사용하는 최대 반복 수 |
| Patience | 30 epoch | validation fitness의 개선이 지속되지 않으면 종료 |
| Seed | 20261205 | 비교 실험의 난수 조건 고정 |
| Mask ratio | 1 | 학습 정답 마스크의 축소를 줄이기 위한 설정 |
| Optimizer | auto | 실제 선택된 optimizer·학습률을 run 기록에서 확인 |
| Resume | false | 기존 완료 가중치를 초기값으로 사용하는 새 run |

설정 원본은 `src/robot1/robot1/learning.py`의 `TRAIN_PARAMS`다. 수치는 현재 실행 조건이며 최적값을 입증한 결과가 아니다. 같은 seed만으로 실행 간 결과의 완전한 동일성을 보장하지 않으므로 라이브러리 버전, 장비, 실제 선택 모델과 데이터 snapshot을 함께 기록한다.

N/H/F는 물체 crop에서 취급 스티커를 찾는 별도 detection 작업이다. 형상 모델의 정답 체계와 분리하며, 첫 모델이 놓친 물체는 두 번째 모델의 입력 crop에 포함되지 않는다. 현재 누적 handling 자료는 15,488개 crop으로 양성 4,681개와 무스티커 음성 10,807개를 포함한다. 분할은 train 12,651개, validation 1,494개, test 1,343개이며 모든 분할에 N/H/F 양성이 있다. `UNKNOWN`은 학습 클래스가 아니라 모델 부재·미검출·판독 불확실을 표시하는 운영 상태다.

### Shape part와 Label part의 학습·실행 절차

현재 실행 예시의 운영 confidence는 2026-12-12 요청에 따라0.7 이상으로 갱신했다. 앞선0.25/0.5 평가 수치는 당시 저장 결과이며 아래 새 운영점의 재측정 수치로 옮겨 쓰지 않는다. 이 절의 N/H/F crop 경로는 legacy이며, 현재 Label15 자체 사전학습은 뒤의 추가 절을 따른다.

이 절은 2026-12-10의 로컬 소스를 기준으로 두 모델의 학습 목적과 실행 방법을 정리한 연구·실행 문서다. 사용자의 최신 결정에 따라 **label 학습 → GT crop에서 라벨 성능 확인 → shape 학습 및 D435 형상 확인 → 두 모델 결합 평가** 순으로 진행한다. 신규 합성 모델의 실물 성능과 아래 실제 학습 예시의 결과는 아직 확보하지 않았다. 저장소에 문서를 반영하는 것과 해당 로컬 소스·학습 데이터·가중치를 배포하는 것은 별도 작업이다.

#### 두 모델을 분리한 목적과 학습 순서의 근거

여기서 label은 물체에 붙은 N/H/F 취급 스티커를 뜻한다. 학습용 정답 파일 자체를 별도 모델에 입력한다는 의미는 아니다. 두 모델 모두 RGB를 입력받고, 각 정답과 예측의 차이를 줄이는 지도학습으로 서로 다른 가중치를 갱신한다.

| 항목 | Shape part | Label part |
| --- | --- | --- |
| CLI 학습 target | `shape` | `handling` |
| 모델 | YOLO11n-seg | YOLO11n detection |
| 입력 | 전체 장면 또는 지정 작업 영역의 RGB | 물체 하나의 원본 RGB crop |
| 정답 | B/C/H 클래스와 물체별 가시 영역 polygon | N/H/F 스티커 클래스와 crop 내부 bbox |
| 출력 | 물체 클래스·bbox·인스턴스 마스크 | 스티커 클래스·bbox |
| 기본 데이터 진입점 | `output/datasets/current/segment/data.yaml` | `output/datasets/handling_current/data.yaml` |
| run 저장 위치 | `output/runs/mujoco/` | `output/runs/handling/` |
| 완료 후보 가중치 | 각 run의 `weights/best.pt` | 각 run의 `weights/best.pt` |

형상 마스크는 깊이를 사용할 때 배경과 인접 물체의 픽셀을 구분하는 근거가 된다. 라벨 모델은 물체 crop을 입력 크기로 변환하므로 전체 영상에 비해 작은 스티커가 차지하는 비율을 높일 수 있다. 확대가 원본에 없는 세부 정보를 복원하지는 않으므로 실제 촬영에서 스티커의 픽셀 크기·흐림·가림을 함께 확인해야 한다. 분리 설계가 단일 모델보다 우수한지는 아직 비교하지 않았으며, 현재는 두 과제의 오류를 각각 측정할 수 있는 구성을 사용한다.

학습에서는 합성 정답의 물체 bbox로 label crop을 생성한다. 따라서 label 학습은 shape 학습 완료와 독립적으로 시작할 수 있다. 반면 추론에서는 shape의 **예측 bbox**를 사용한다. 코드에서는 bbox에 8픽셀 여유를 주고 원본 RGB를 자르며, crop 안의 배경을 검게 지우지 않는다. 형상 마스크는 검출한 스티커가 어느 물체에 속하는지 확인하는 데 사용한다.

```text
D435 RGB → shape: B/C/H 검출·분할 → 원본 RGB 물체 crop
         → label: N/H/F 스티커 검출 → 마스크로 물체 소속 확인 → 결과 연결
```

이 직렬 구조에서는 shape가 놓친 물체를 label 단계가 복구할 수 없다. 유효한 물체 검출을 S, 해당 물체에 올바른 라벨을 연결한 사건을 L이라고 하면 전체 성공 확률은 `P(S ∩ L) = P(S) × P(L | S)`다. 이는 두 모델의 오류가 독립이라는 가정 없이 성립한다. 이 때문에 초기 검토에서는 shape 선행을 권했으나, 사용자는 label부터 확인하기로 결정하였다. 우선 GT crop으로 라벨 학습과 판독 성능을 분리해 확인하고, 전체 과정의 검증에서는 shape 미검출도 포함한다. shape 학습 완료는 label 학습의 기술적 선행 조건이 아니다.

#### 코드 상단의 하이퍼파라미터 설정

형상 설정과 직접 실행/F5는 `src/robot1/robot1/learning.py`, 라벨 설정과 직접 실행/F5는 별도 `learning_label.py`다. 기존 N/H/F crop 재현은 명시 --target handling을 사용한다. 최신 Label 기본값은 아래 15종 full-RGB 절을 따른다. 기존 `train.sh --target handling`도 같은 라벨 설정을 사용한다. 데이터 준비 함수의 기본값은 shape를 유지해 수집 종료 후 shape와 handling을 모두 준비하며, `evaluate`·`select-model`의 기본 target은 별개다.

각 파일의 `AUTO_UPDATE_BEST=True`는 정상 학습 완료 후 해당 작업의 기본 가중치 링크를 자동 갱신한다. 실행 제어용 Python 설정이며 Ultralytics 학습 인자로 전달하지 않는다.

두 파일의 `TRAIN_PARAMS`는 독립적이다. 라벨의 batch를4로 줄이려면 `learning_label.py`의 `"batch": 4`를 수정한다. 형상용 설정은 그 변경의 영향을 받지 않는다. 데이터·모델 검사와 학습 완료 처리는 기존 공통 엔진을 재사용한다. 분할·클래스·완료 기록을 보호하는 계약값은 일반 튜닝 항목과 구분한다. [터미널 복사 실행 안내](../../데이터셋_and_yolo_train.md)에 합성·실물 생성부터 학습까지 연결했다.

| 설정 영역 | 상단에서 조정하는 항목 | 효과와 확인 사항 |
| --- | --- | --- |
| 학습 길이·입력 | `epochs`, `time`, `patience`, `batch`, `imgsz`, `fraction` | 반복·조기 종료·메모리·입력 크기. `time`이 있으면 epoch 상한보다 우선 |
| 장치·재현성 | `device`, `workers`, `cache`, `seed`, `deterministic` | 장치와 로더, RAM·디스크 캐시, 난수 조건 |
| 초기화·정밀도 | `pretrained`, `cls_remap`, `freeze`, `amp`, `compile`, `channels_last`, `multi_scale` | 초기 가중치·고정 층·정밀도와 계산 경로 |
| 최적화 | `optimizer`, `lr0`, `lrf`, `momentum`, `weight_decay`, `cos_lr`, `warmup_epochs`, `warmup_momentum`, `warmup_bias_lr`, `nbs` | 학습률·감쇠·워밍업·누적 배치. `optimizer="auto"`는 일부 수동 학습률 설정을 다시 선택 |
| 손실 | `box`, `cls`, `cls_pw`, `dfl`, `overlap_mask`, `mask_ratio` | bbox·클래스·거리 분포·마스크. 뒤 두 항목은 shape 전용 |
| 색·기하 증강 | `hsv_h/s/v`, `degrees`, `translate`, `scale`, `shear`, `perspective`, `flipud`, `fliplr`, `bgr` | 영상 외관·좌표 변형. 스티커 외관과 위치 정답의 일치도 확인 |
| 복합 증강 | `mosaic`, `close_mosaic`, `mixup`, `cutmix`, `copy_paste`, `copy_paste_mode`, `augmentations`, `rect` | 장면 혼합·붙여넣기·배치 구성. task와 설치 버전이 지원하는 경로만 사용 |
| 학습 중 검증·기록 | `conf`, `iou`, `max_det`, `nms`, `tile`, `agnostic_nms`, `augment`, `plots`, `visualize`, `show_labels`, `show_conf`, `save_txt`, `save_conf`, `save_period`, `verbose` | validation 판정·시각화·저장. 별도 `evaluate`/`predict`/`preview`의 CLI 설정과 구분 |
| 선택 기능 | `profile`, `quantize`, `distill_model`, `dis` | 프로파일·QAT·증류. 추가 의존성이나 teacher가 필요한 설정은 기본 비활성 |
| 경로·고정 계약 | `model`, `initial_model`, `data`, `project`, `name` 및 블록 끝의 task 계약 | 자동 데이터·가중치 선택 경로. `resume=False`, `split=val`, 기존 run 보존 등은 유지 |

수정 후에는 먼저 아래 dry-run으로 **실제로 적용된 options, target, data, 초기 모델**을 확인한다. 설정 편집만으로 학습이 시작되지는 않는다. 별도 YAML 기본값 사본을 만들지 않고 이 Python 파일을 원본으로 유지한다.

```bash
# 이전 native 장비의 형상 입력 예시. 현재 WSL의 기본 대상은 handling이다.
bash src/robot1/scripts/train.sh --target shape --dry-run
```

#### 시뮬레이션 데이터 수집과 자동 연결

현재 실물 참조 장면은 `config/scene_realsim.yaml`의 `workshop_panel_v3`다. 기존 MuJoCo 환경이 준비된 상태에서 아래 명령으로 3D 창을 보며 RGB·정답을 저장한다. `--scene`을 생략하면 종전 `scene_mujoco.yaml`을 사용하므로 현재 장면을 명시한다. 이 예시는 새 수집 경로와 seed로 **50개 배치 × 외관 2종 = RGB 100장**을 수집한다. `--frame-seconds 3`은 화면에서 관찰할 시간이며 저장 장수를 늘리는 인자가 아니다.

```bash
cd /home/polar/nero_system/nero_detect_robot
bash src/robot1/scripts/prepare_mujoco.sh live \
  --camera config/example_camera.yaml --scene config/scene_realsim.yaml \
  --seed 20261210 --trials 50 --variants 2 --frame-seconds 3 \
  --out output/datasets/mujoco/workshop_panel_v3_additional
```

이 명령은 `config/example_camera.yaml`의 예제 K를 사용하며 실측 카메라 보정 완료를 뜻하지 않는다. 현재 장면의 스티커 부착 확률은 0.5다. 수집량은 `config/generation.yaml`의 trials/variants로 관리할 수도 있으며 위 CLI 값이 우선한다. 창 없이 같은 자료를 생성하려면 위 live 명령에 `--no-viewer`를 추가한다. 기존 README의 NVIDIA/XWayland 환경변수는 해당 디스플레이 구성이 필요할 때만 사용한다. MuJoCo 환경이 없다면 기존 설치 절차를 먼저 따르며 이 수집 명령 자체가 자동 설치하지는 않는다.

새 수집 경로에는 live가 원본 shard와 RGB PNG·B/C/H polygon·bbox를 저장한다. label 학습용 crop과 N/H/F bbox는 수집 종료 후 handling export에서 생성한다. 같은 root를 재개할 때는 seed·camera·scene·variants와 생성 코드를 유지하고, 추가 수집은 누적 `--trials` 목표만 늘린다. 예를 들어 50을 100으로 바꾸면 총 200장이 목표다. 기존 `workshop_panel_collection`은 500배치×13변형이므로 위 50×2 설정을 그 경로에 적용하지 않는다.

자동 연결은 다음 순서로 동작한다.

```text
live/generate 종료 → 커밋된 원본 확인 → shape·handling 정답 export
→ collections.yaml 등록 → 기존 자료와 합친 불변 snapshot 준비
→ 검증을 통과한 current / handling_current 갱신 → 다음 학습에서 선택
```

`learning.py`의 소스 문자열을 수집마다 수정하는 방식은 아니다. 고정된 `data` 진입점이 가리키는 실제 데이터 경로를 바꾼다. shape는 `output/datasets/current/segment/data.yaml`, label은 `output/datasets/handling_current/data.yaml`을 읽는다. 이미 준비한 자료와 새 수집본을 누적하며, 같은 root의 이전 snapshot을 중복 합산하지 않는다.

| 수집 상태 | 새 학습 데이터 반영 |
| --- | --- |
| 정상 완료 | 커밋된 원본으로 두 task 준비를 시도 |
| 창 닫기·첫 Ctrl+C | 저장을 마친 원본으로 준비를 시도; 종료 코드 130이 남을 수 있음 |
| 아직 수집 중 | 저장 중인 프레임이 current에 즉시 추가되지는 않음 |
| 일반 예외·강제 종료 | 자동 준비를 보장하지 않음. 원인 해결 후 재개 또는 준비만 재실행 |
| handling export 실패·양성 자료 부족 | shape만 갱신될 수 있으므로 handling의 `promoted`와 data를 별도로 확인 |

종료 출력의 최상위 `promoted`는 shape 결과이고, label은 **`handling.promoted: true`와 해당 data 경로**를 확인한다. 단순히 종료 코드가 0이라는 이유로 두 task 모두 갱신됐다고 판단하지 않는다. 수집이 끝난 뒤 준비만 다시 해야 한다면 아래처럼 target을 shape로 명시한다. 이 준비 경로가 두 task를 차례로 처리한다.

```bash
bash src/robot1/scripts/train.sh --target shape \
  --prepare output/datasets/mujoco/workshop_panel_v3_additional --prepare-only
```

수집 종료 후 최신 라벨 데이터를 확인하고 학습하는 기본 경로는 다음과 같다. 이 명령은 새 수집분을 반영하기 위해 `--data`를 생략한다. 실제 학습은 사용자가 실행한다.

```bash
readlink -f output/datasets/handling_current
bash src/robot1/scripts/train.sh --target handling --dry-run
nvidia-smi && bash src/robot1/scripts/train.sh --target handling
```

`--data`로 과거 snapshot을 지정하거나 아래 재현 예시처럼 경로를 변수에 저장한 경우에는 그 데이터가 고정된다. 이미 진행 중인 학습도 시작할 때 확정한 snapshot을 계속 사용한다. `--dry-run`은 현재 연결 상태를 검사하며 raw를 새로 export하지 않는다. 기본 실학습은 등록된 export를 누적하므로 raw 수집의 종료·준비가 먼저 완료되어야 한다. 학습용 파일의 생성·형식 검증과 영상에 대한 정답 정확성은 구분하며, crop·가림·무스티커 판정의 정합 검증을 별도로 수행한다.

#### 공통 실행 환경과 경로 지정

아래 명령은 현재 native Ubuntu 작업 경로 기준이다. 학습과 파일 추론은 ROS 없이 사용할 수 있고, D435 미리보기에는 기존 ROS 카메라 드라이버가 필요하다. 기본 Python은 `/usr/bin/python3`이며 형상 설정은 `learning.py`, 라벨 설정은 별도 `learning_label.py`의 `TRAIN_PARAMS`다. 이전 native 장비의 형상·N/H/F 기본값은 `epochs=500`, `time=null`, `patience=30`, `batch=-1`, `imgsz=640`, `device=cuda`다. 이 WSL의 형상·N/H/F는 `patience=100`, Label15는 `patience=30`이다. 학습 호스트의 CUDA 환경은 시작 전에 확인한다.

아래 shape/label의 상세 비교 예시는 현재 준비된 두 데이터 링크를 절대 경로로 해석하여 **동일한 불변 snapshot을 학습과 평가에 사용**한다. `--data`를 지정하면 등록된 수집본의 자동 누적 선택을 건너뛰고 그 snapshot을 사용한다. 새 자료를 계속 반영할 일반 실행에는 바로 위의 `--data` 없는 명령을 사용하고, 아래 고정 경로 예시는 비교 실험을 재현할 때 사용한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
NERO_SHAPE_DATA="$(readlink -f output/datasets/current/segment/data.yaml)"
NERO_LABEL_DATA="$(readlink -f output/datasets/handling_current/data.yaml)"
```

이하의 변수는 같은 터미널에서 이어서 사용한다. 터미널을 새로 열면 작업 경로와 필요한 변수를 다시 지정한다. `/실제/...`는 설명용 자리표시자이며, 실행 전에 존재하는 경로로 바꾼다. 평가·파일 추론 예시는 CPU 기준이고 CUDA 사용을 확인한 경우 `--device 0`으로 바꿀 수 있다. 후보와 기준 모델은 같은 장치·입력 크기·판정 문턱으로 비교한다.

#### Shape part: 데이터 확인과 형상 모델 학습

1. 아래 dry-run으로 데이터 경로, B/C/H 클래스 순서, train/val/test 수, 초기 가중치, 최종 설정을 확인한다. dry-run은 optimizer 학습을 수행하지 않는다.

```bash
bash src/robot1/scripts/train.sh --target shape \
  --data "$NERO_SHAPE_DATA" --dry-run
```

2. 확인한 데이터로 실제 학습을 시작한다. 초기 가중치는 같은 task의 최신 정상 완료 후보에서 선택하며, `resume=False`로 새 run을 만든다. 신규 데이터로 학습한 후보를 기존 train-8과 비교한다.

```bash
bash src/robot1/scripts/train.sh --target shape \
  --data "$NERO_SHAPE_DATA"
```

3. 종료 출력의 실제 run 경로를 기록한다. 새 실행에서는 `training.yaml`의 `status: completed`, 클래스 schema와 가중치 해시를 확인한다. 기본 `name=train`에서 이름이 충돌하면 새 이름이 배정되므로 다음 번호를 미리 가정하지 않는다. 파일이 존재한다는 이유만으로 중단된 run을 완료 모델로 사용하지 않는다.

```bash
# 실제 완료 run의 가중치 경로로 교체
NERO_SHAPE_WEIGHTS='/실제/완료된/shape_run/weights/best.pt'
```

4. 합성 test를 평가한다. 학습 중 검증은 val을 사용하고, 이 명령은 test를 사용한다. `--out`은 새 YAML 파일이어야 하며 기존 파일을 덮어쓰지 않는다. 반복할 때 출력 이름을 바꾼다.

```bash
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py evaluate \
  --target shape --weights "$NERO_SHAPE_WEIGHTS" --data "$NERO_SHAPE_DATA" \
  --imgsz 640 --device cpu --deployment-conf 0.7 \
  --out output/runs/mujoco/shape-synthetic-evaluation-01.yaml
```

이 결과에서 bbox·mask AP와 고정 문턱의 물체 coverage, 빈판 오탐률을 구분해 읽는다. 합성 test 결과와 D435 실물 성능은 각각 보고한다. 다음 단계의 실물 파일 추론 및 미리보기로 누락·형상 혼동·경계 오류를 확인하고, 정량 비교에는 별도의 실물 정답 자료를 사용한다.

#### Label part: 데이터 확인과 스티커 모델 학습

label의 실행 target은 `handling`이다. 형상 클래스 H와 취급 라벨 H는 서로 다른 정답 체계에 속한다. 학습 입력은 스티커만 잘라낸 그림이 아니라 **물체 전체를 포함한 RGB crop**이며, crop 안의 스티커 위치와 N/H/F를 학습한다. 스티커가 없는 물체는 빈 정답 파일을 가진 음성 자료다. `UNKNOWN`을 네 번째 클래스로 추가하거나 N으로 바꾸지 않는다.

##### 새 N/H/F 학습 데이터 형식

현재 WSL clone의 새 데이터는 사용자가 준비한다. 로컬 `output/datasets/` 아래 원하는 폴더에 `images/{train,val,test}`와 `labels/{train,val,test}`를 같은 이름으로 배치한다. 각 이미지에 같은 stem의 TXT가 필요하다. 정답 한 줄은 `class_id x_center y_center width height`이고 좌표·크기는 **crop 너비와 높이 기준으로 0~1 정규화**한다. 클래스 ID는 `0=N, 1=H, 2=F`다. 스티커가 확실히 없는 crop은 빈 TXT를 쓰고, 판독 불확실한 crop은 음성으로 넣지 않는다. 같은 물체 배치나 촬영 세션의 연속 프레임은 같은 split에 둔다.

데이터셋 루트의 `data.yaml`은 아래처럼 작성한다. `path`를 생략하면 YAML 파일의 폴더를 기준으로 읽어 다른 PC의 절대 경로에 묶이지 않는다.

```yaml
train: images/train
val: images/val
test: images/test
names: [N, H, F]
```

`bash src/robot1/scripts/train.sh --data "$NERO_LABEL_DATA" --dry-run`에서 `NERO_LABEL_DATA`에 실제 YAML 경로를 넣는다. 명시 입력은 이전 장비의 누적 registry를 사용하지 않는다. 이전 완료 best가 복원돼 있으면 그 모델에서 새 학습을 시작한다. 독립 평가에는 별도 촬영 세션의 test를 사용하며 일반 YOLO 폴더만 제공하면 장면 분리의 출처는 별도로 관리한다.

2026-12-10 label 선행 준비에서는 `accumulated-handling-5428dd7c4217eb802f25`를 명시한 dry-run이 6.48초, 종료 코드 0으로 통과했다. Train은 12,651 crop/3,898 스티커(N 1,289, H 1,255, F 1,354), val은 1,494 crop/439 스티커, test는 1,343 crop/344 스티커다. 전체 15,488 crop 중 양성 4,681개, 무스티커 음성 10,807개이며 모든 분할에 N/H/F가 존재한다. 첫 초기화는 기존 로컬 `train_16e640/weights/best.pt`의 호환 가중치를 새 `yolo11n.yaml` detect 구조로 옮기는 경로로 확인하였다. 기록은 로컬 `output/runs/migration/label-first-dry-run.log`에 남겼다. `live_bw`와 빈 보드 수집본에는 handling export가 없다는 안내가 있으나, 선택한 라벨 snapshot의 입력 검사는 통과했다. 이 결과는 GPU 학습이나 모델 정확도 확인을 포함하지 않는다. 현재 도구 환경의 `nvidia-smi`는 드라이버와 통신하지 못했으므로 실제 학습 터미널에서 GPU 상태를 확인한다.

1. 별도의 라벨 데이터와 초기화를 확인한다.

```bash
bash src/robot1/scripts/train.sh --target handling \
  --data "$NERO_LABEL_DATA" --dry-run
```

첫 label 학습에서는 YOLO11n detection 구조를 만들고 기존 로컬 checkpoint의 호환 가중치를 초기값으로 사용한다. 이 초기화 파일이 이미 N/H/F를 학습했다는 의미는 아니다. 이후에는 완료된 handling 후보가 초기값으로 선택된다. shape 학습이 끝날 때마다 그 가중치를 label 모델로 자동 넘기는 구조는 아니다.

2. label 학습을 시작한다. 현재 장비에서는 두 실제 학습을 한 GPU에서 동시에 실행하지 않고 순차 실행한다. task별 lock은 같은 task의 중복 실행을 막으며 서로 다른 task 사이의 GPU 메모리를 예약하지 않는다.

```bash
bash src/robot1/scripts/train.sh --target handling \
  --data "$NERO_LABEL_DATA"
```

3. `output/runs/handling/` 아래 평가할 완료 run의 기록과 `weights/best.pt`를 확인한 뒤 경로를 지정한다. 이 clone에서는 이전 완료 모델을 먼저 쓸 수 있고, 새 학습을 마치면 새 run을 명시할 수 있다.

```bash
# 실제 완료 run의 가중치 경로로 교체
NERO_LABEL_WEIGHTS='/실제/완료된/label_run/weights/best.pt'
```

4. GT 물체 crop으로 구성된 합성 test에서 라벨 모델 자체를 평가한다.

```bash
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py evaluate \
  --target handling --weights "$NERO_LABEL_WEIGHTS" --data "$NERO_LABEL_DATA" \
  --imgsz 640 --device cpu --label-conf 0.7 \
  --out output/runs/handling/label-synthetic-evaluation-01.yaml
```

box AP와 함께 N/H/F 오분류, UNKNOWN 비율, 무스티커 crop의 오탐을 확인한다. 이 평가는 정답 bbox로 만든 crop을 사용하므로 앞단 shape의 누락·crop 오차와 물체 소속 판정 오류를 포함하지 않는다. 전체 성능은 아래 결합 경로에서 별도로 확인한다.

학습 설정을 명령에서 바꿀 때는 `epochs=100`, `batch=8`처럼 `key=value`를 사용한다. 설정 우선순위는 `TRAIN_PARAMS` → handling 전용 차이 → 명시 `--config` → `key=value`이며 `--data`도 명시 데이터 선택으로 작동한다. 예를 들어 초기 가중치를 고정하는 학습 인자는 `model=/실제/완료가중치.pt`다. `train.sh`에는 `--model` 옵션이 없으며, 명시 모델은 해당 task의 완료 조건을 충족해야 한다.

#### 저장된 RGB 파일: shape 단독과 두 모델 결합

실제 D435 원본 RGB 파일과 새 결과 디렉터리를 사용한다. 모델 결과가 덧그려진 화면 캡처를 평가 입력으로 사용하지 않는다. 다음 두 명령은 같은 RGB에서 형상 결과와 라벨 결합 결과를 비교한다.

```bash
NERO_RGB_IMAGE='/실제/D435/원본_RGB.png'

# shape 단독: label은 UNKNOWN/model_not_ready로 표시
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py predict \
  --image "$NERO_RGB_IMAGE" --shape-model "$NERO_SHAPE_WEIGHTS" \
  --imgsz 640 --conf 0.7 --device cpu \
  --out output/runs/perception/shape-file-01

# shape와 label 결합: 두 모델을 모두 학습한 뒤 실행
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py predict \
  --image "$NERO_RGB_IMAGE" --shape-model "$NERO_SHAPE_WEIGHTS" \
  --label-model "$NERO_LABEL_WEIGHTS" \
  --imgsz 640 --label-imgsz 640 --conf 0.7 --label-conf 0.7 --device cpu \
  --out output/runs/perception/shape-label-file-01
```

각 결과 디렉터리에 `annotated.png`와 `predictions.yaml`이 생성된다. 예를 들어 `B | label: F`는 직육면체 물체에 F 스티커를 연결한 결과다. 라벨 모델 부재·미검출·낮은 신뢰도·복수 후보·다른 물체에 속한 후보는 코드의 판정에 따라 UNKNOWN과 원인을 남긴다. `predict`는 모델 task와 클래스 호환성을 검사하지만 학습 완료 기록은 강제하지 않는 진단 경로다. 이 문서의 비교에는 앞에서 확인한 완료 가중치를 사용한다. `evaluate`도 미완료 호환 모델을 진단할 수 있으므로 출력의 `completion`과 `diagnostic_only`를 함께 읽는다.

현재 `predict`에는 label만 실행하는 `--target handling` 옵션이 없다. label 단독 성능은 앞의 `evaluate --target handling`으로 GT crop에서 확인하며, 전체 RGB의 시각적 판독은 두 모델을 결합한 `predict`로 확인한다.

#### D435 미리보기: 기존 카메라 입력과 연결

현재 실물 시험은 train-5의 보관본으로 형상만 실행한다. 가중치를 고정하는 이유는 추가 학습으로 기본 best 링크가 바뀌어도 같은 모델·해상도·문턱으로 카메라 장면을 비교하기 위해서다. 보관 경로는 `output/runs/perception/archive/shape-train5-2dab8e2e5b36/weights/best.pt`이며 SHA-256은 `2dab8e2e5b360cf6feb90692ada1d85f8d43630f2bd2f6b7b2ba41acde6a5665`다. 완료 기록·args·results도 함께 독립 복사해 출처를 유지한다.

사용자 요청에 따라 카메라와 모델의 실행을 한 명령으로 연결했다. 기본 D435를 새로 시작하는 경우 RGB 640×480@30을 사용하고, 기존 publisher가 있으면 그 입력과 장치 설정을 그대로 재사용한다. D435i·serial·토픽·device·confidence는 실행기 상단에서 설정한다.

```bash
source /home/polar/nero_system/nero_detect_robot/src/robot1/scripts/run-shape-camera.sh
```

이 실행기는 보관 파일 해시·ROS 환경 확인 → publisher 조회 → 필요할 때 RGB 드라이버 시작 → 새 RGB 프레임 확인 → 보관본 `preview --shape-only` 순으로 동작한다. `--shape-only`에서는 N/H/F 모델을 선택하거나 불러오지 않으며 라벨 추론도 수행하지 않는다. 화면 캡션은 형상과 신뢰도이고 기록의 라벨 상태는 `disabled`다. 종료 시 자신이 시작한 드라이버만 정리한다. 직접 관리 중인 카메라의 RGB를 사용하려면 아래 수동 preview 경로도 가능하다.

기존 `realsense_ws` 드라이버가 RGB를 발행하는 상태에서 실행한다. 이 명령은 장치를 직접 여는 드라이버를 추가로 시작하지 않는다. GUI 데스크톱이 필요하고 드라이버와 같은 `ROS_DOMAIN_ID`를 사용한다. 현재 단일 카메라 토픽은 `/camera/camera/color/image_raw`이며, 다른 launch를 사용한 경우 실제 토픽을 `--topic`에 지정한다.

```bash
source /opt/ros/humble/setup.bash
source /home/polar/nero_system/realsense_ws/install/local_setup.bash
ros2 topic list

# 형상 후보만 확인: 선택된 label 모델이 있어도 사용하지 않음
env -u PYTHONHOME -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py preview \
  --topic /camera/camera/color/image_raw --shape-model "$NERO_SHAPE_WEIGHTS" \
  --shape-only --imgsz 640 --conf 0.7 --device cpu

# 앞 창을 닫은 뒤, 두 완료 모델을 함께 확인
env -u PYTHONHOME -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py preview \
  --topic /camera/camera/color/image_raw --shape-model "$NERO_SHAPE_WEIGHTS" \
  --label-model "$NERO_LABEL_WEIGHTS" \
  --imgsz 640 --label-imgsz 640 --conf 0.7 --label-conf 0.7 --device cpu
```

`preview`는 명시한 후보에도 학습 완료 기록 검사를 적용한다. `--label-model`만 생략하면 선택된 handling 모델을 찾아 사용하므로, 형상 단독 실행에는 `--shape-only`를 명시한다. 두 옵션은 함께 사용할 수 없다. 수동 preview에서 Q·Esc·창 닫기는 인식 창을 종료하고, S는 표시 영상을 저장한다. 수동 실행의 기본 결과는 `output/runs/perception/d435-<시각>/session.yaml`과 화면 PNG다. 이 화면의 범위는 RGB 인식이며 깊이·3차원 중심·로봇 동작을 실행하지 않는다.

이번 확인에서는 archive 파일·완료 상태·B/C/H 클래스와 source 호출자의 환경 보존을 확인했다. 보관한 실가중치로 기존 합성 validation 영상 한 장을 처리해 형상 예측은 기존 경로와 같고, 라벨 상태·timing은 disabled임을 확인했다. source 기본 실행은 현재 도구 환경의 UDP socket 권한 오류에서 종료했으며 드라이버를 시작하지 않았다. 이는 카메라 미연결을 실측한 결과가 아니라 실행 환경의 접근 제한이다. 실제 성공 판정에는 `preview/session.yaml`의 archive 경로·SHA, `label_model: null`, `frames_processed > 0`, `rgb_status: ready`가 필요하다.

#### 비교 결과의 해석과 기본 모델 선택

실물 shape 평가는 물체 누락, B/C/H 혼동, 마스크 경계, 빈판 오탐을 나눠 확인한다. label 평가는 정답 crop의 판독 성능과 shape 예측 crop을 통한 전체 판독 성능을 나눠 확인한다. 현재 실물 정답이 없으므로 화면 관찰 결과를 mAP나 전체 성공률로 보고하지 않는다. 정량 평가에는 촬영 session을 분리한 실물 정답을 확보하고, 조정용 val과 최종 test를 구분한다.

학습 후 생성된 `weights/best.pt`는 해당 run의 후보이고, task 루트의 `output/runs/mujoco/best.pt`와 `output/runs/handling/best.pt`는 기본 모델 링크다. 최신 사용자 요청에 따라 코드 상단의 `AUTO_UPDATE_BEST=True`에서 **정상 완료한 task의 링크를 새 run으로 자동 갱신**한다. 클래스·최종화 상태·완료 기록을 확인한 뒤 링크만 바꾸며 이전 run의 파일은 보존한다. 중단·실패한 run은 링크를 바꾸지 않는다. 자동 선택 기록은 `training_completed_auto_selected`, `real_evaluation_verified: false`이며 최신 완료와 실물 성능 최고를 구분한다. `False`이면 자동 갱신을 끈다. 실물 평가에 근거한 선택은 기존 `evaluate` → `select-model`로 별도 기록할 수 있다.

수집 종료 후 데이터 링크 갱신과 학습 종료 후 가중치 링크 갱신은 서로 다른 단계다. 실행 중인 학습과 이미 열린 preview는 모델을 자동 재로딩하지 않는다. 변경 전에 시작된 현재 handling/train은 이전 코드를 사용하므로 새 자동 갱신 동작이 소급 적용되지 않으며, 완료 후 별도 반영 확인이 필요하다. 새 코드로 시작하는 다음 run부터 자동 갱신된다.

근거 소스는 [학습 설정·CLI·완료 판정](../../src/robot1/robot1/learning.py), [GT crop과 스티커 정답 export](../../src/robot1/robot1/export.py), [crop 좌표 정의](../../src/robot1/robot1/handling.py), [두 모델의 파일 추론](../../src/robot1/robot1/recognition.py), [카메라 미리보기](../../src/robot1/robot1/camera_preview.py), [학습 실행 스크립트](../../src/robot1/scripts/train.sh)다. 이 절은 해당 로컬 소스와 명령 형식을 대조한 결과이며, 새 학습·실물 성능 측정의 실행 기록은 아니다.

#### 정답·crop 생성 정확성 검토

사용자의 추가 검토 요청에 따라 현재 누적 label snapshot의 정답 생성과 crop 추출을 학습 준비 검사와 별도로 확인하였다. 검사 대상은 `accumulated-handling-5428dd7c4217eb802f25`이며 진행 중인 학습 데이터는 변경하지 않았다. 정답 파일의 존재뿐 아니라 원본 RGB와 내보낸 crop, 클래스와 원본 스티커 ID, 투영·가림 판정의 대응을 확인했다.

| 검사 범위 | 관측 결과 |
| --- | --- |
| 누적 crop 15,488개와 원본 6,128프레임의 대응 | 모든 crop이 원본 RGB의 지정 사각 영역과 픽셀 단위 일치 |
| YOLO bbox 범위·정규화 좌표·클래스·provenance | 대응 오류 0건; 누적본과 개별 export의 PNG·TXT도 일치 |
| 무스티커 음성 10,807개 | 모두 원본에 `label_design_id: null`이 명시됨 |
| 103개 원본·356개 객체의 투영·가림 복구 | 내보낸 236개 crop과 정답·제외 사유 불일치 0건 |
| 기존 물체 소속 판정에 정확한 GT bbox와 GT mask 입력 | 양성 4,681개 중 586개 거절; 학습 정답과 추론 연결 규칙의 충돌 확인 |
| 수정된 소속 판정, 같은 79개 원본의 선택 표본 | 올바른 정답 118/118 통과, 다른 물체 할당 0/378 통과 |

기존 소속 판정은 스티커의 축 정렬 사각 bbox 전체 중 80% 이상이 물체 마스크에 들어가야 했다. 회전된 스티커는 bbox 모서리에 실제 스티커가 아닌 배경이 포함되므로, 정확한 정답도 거절될 수 있었다. 수정 후에는 bbox 중심이 해당 물체에만 속하는지 확인하고, bbox 안의 **물체 마스크 합집합 중 해당 물체에만 속하는 픽셀 비율**을 비교한다. 배경을 분모에서 제외하고 서로 겹친 마스크 픽셀은 소유 물체의 분자에서 제외한다. 판정 버전 `exclusive_foreground_share_v2`와 비율을 결과에 기록한다.

118개 표본에는 얇은 측면 사례를 의도적으로 포함하였다. 이 표본의 통과율을 전체 분포의 성능으로 사용하지 않으며, 실제 YOLO bbox·mask의 오차나 D435 판독률은 아직 검증하지 않았다. 586/4,681 역시 정확한 정답 입력에 대한 기존 규칙의 거절 수이지 모델 전체 재현율의 상한은 아니다.

좌표 정합과 별개로 판독 난도에 관한 품질 한계가 남아 있다. workshop 양성 4,217개 중 투영 quad의 최소 면적 회전 사각형 단변이 8px 미만인 사례가 619개(train 527/val 63/test 29)다. 현재 최소 크기 검사는 축 정렬 bbox의 짧은 변을 사용하므로 이러한 가는 투영도 통과한다. sample 171/instance 2는 bbox 22×33px지만 실제 투영 두께가 약 1.32px다. 이 수치는 정답 위치 오류가 아니라 시각 정보가 적은 학습 사례를 보여준다.

반대로 스티커 완전 가시 조건은 엄격하다. 부분 손실로 제외된 716개 중 209개는 가시율이 99% 이상이며, sample 5123/instance 4는 1,601픽셀 중 한 픽셀 부족으로 제외됐다. 임의로 기준을 완화하거나 진행 중인 snapshot을 바꾸지 않고, 완료 후보를 투영 두께·자세·가림별로 나눠 평가해 필터 조정 여부를 판단한다. 현재 확인 범위에서는 좌표·crop 오염을 이유로 진행 중인 학습을 중단할 근거는 발견하지 않았다. 상세 검사 범위와 수치는 로컬 `output/runs/migration/handling-label-integrity-review.yaml`에 기록한다.

### 이번 단계에서 확인한 결과

| 작업 | 관측 결과 | 해석 범위 |
| --- | --- | --- |
| 데이터 경로 이전 | 이전 immutable export의 원본 해시와 기존 이미지·정답·분할 보존 확인 | 경로 이동 후 데이터 준비 경로 복구 |
| 빈 보드 생성 | 200장 생성·정합 검사 및 선택 표본 재생성 통과 | 음성 학습·평가 자료 확보 |
| NHF 정답 생성 수정 | MuJoCo 정착 후 실제 가시 면·깊이를 반영한 workshop v2에서 14,894개 crop과 양성 4,217개 확보 | 누락되던 정답 복구; 판독 정확도 측정은 아님 |
| 학습 dry-run | shape·handling 모두 종료 코드 0 | 데이터·모델 선택과 설정 확인; optimizer 학습 미실행 |
| 소프트웨어 환경 | RealSense 11개 및 자체 5개 패키지 빌드, ROS·학습·MuJoCo 진단 통과 | 확인한 소프트웨어 의존성과 패키지 연결 |
| CV·depth 계산 | ROS 메시지 형식·좌표 계산과 오류 입력 10종 거절 확인 | 입력 계약과 계산 경로 검증; 실물 창 실행 미확인 |

NHF 수정 전 workshop export는 허용한 upright 자세의 높이를 지나치게 엄격하게 판정해 실제 보이는 스티커를 제외하였다. 수정 후에는 렌더러의 면 방향과 깊이 가시성을 사용하였다. 기존 realsim 자료의 음성 130개는 원본에서도 스티커 ID가 명시적으로 없음을 확인해 유지하였다. 이전 원본과 실패 export는 보존하였다.

신규 가중치 학습, 독립 실물 정답 평가, NERO 동작은 이번 단계에서 수행하지 않았다. 도구 실행 환경에서는 GPU와 USB 카메라가 노출되지 않았고, SDK 프로필 캡처에 필요한 `pyrealsense2` 바인딩과 실제 native RGB-D 프로필도 준비가 남아 있다. ROS C++ 드라이버의 빌드 성공과 실제 카메라 입력 검증을 구분한다.

### CV·depth 대안의 조건과 한계

대안 경로는 카메라와 보드를 고정한 상태에서 사용자가 빈 보드를 확인하고 배경 깊이를 저장한 뒤, 현재 깊이와의 차이를 계산한다.

$$
\Delta Z(u,v) = Z_{\mathrm{empty}}(u,v) - Z_{\mathrm{current}}(u,v).
$$

현재 구현은 4–300 mm의 RGB 광축 Z 차이를 기본 범위로 사용하고 OpenCV 연결 영역 분석으로 후보를 묶는다. 이는 보드 법선 방향 높이가 아니므로 설치 기울기를 고려해 실물 조건에서 문턱을 확인해야 한다. 입력은 기존 camera adapter가 native depth를 변환한 보정 RGB 격자의 32FC1 깊이(m)와 CameraInfo이다. 보정된 K로 유효 깊이 픽셀을 역투영하고 관측 표면점들의 좌표별 중앙값을 카메라 optical 좌표로 출력한다.

이 경로는 학습 가중치 없이 물체 후보를 찾는 데 사용할 수 있다. 서로 붙은 물체의 병합, 깊이 누락에 의한 미검출, 카메라 이동에 의한 배경 불일치가 주요 확인 항목이다. 출력은 `UNKNOWN` 후보와 관측 표면 위치이며, B/C/H 분류·물체 기하 중심·파지점은 별도로 검증한다.

### 다음 실험과 판단 기준

사용자가 먼저 진행할 실험은 위 Label part의 N/H/F 학습과 GT crop 평가다. 이후 형상 실험에서는 기존 YOLO11n-seg 구조와 초기 가중치를 고정하고, 현재 누적 합성 자료로 새 후보를 학습한다. 그다음 동일한 D435 장면과 추론 조건에서 train-8과 신규 후보를 비교한다. 비교 항목은 클래스별 재현율, 마스크 mAP, 빈 보드 오탐률, 처리 지연이다. 검정·흰색 물체, 단일·복수 물체, 접촉·가림 조건을 구분해 실패 사례를 남긴다.

실물 자료는 촬영 session 단위로 분리하고 B/C/H polygon 정답과 빈 보드를 확보한다. 설정 조정은 validation 자료에서 수행하며, 최종 test와 합격 문턱은 비교 전에 고정한다. 같은 test를 반복 확인하며 설정을 바꾸지 않는다. 현재 문서의 예시 문턱은 실제 합격 기준으로 확정한 값이 아니다.

빈 보드 추가의 효과를 분리해 확인하려면 같은 초기 가중치·seed·학습 설정에서 빈 보드 포함 여부만 바꾼 비교가 필요하다. 조명 변동의 효과를 확인할 때도 데이터 수와 배치 분할을 맞추고 조명 조건만 변경한다. 이러한 비교 실험은 아직 수행하지 않았다.

RGB 검출이 부족한 장면에서는 같은 배치의 CV·depth 결과를 확인한다. RGB 외관 차이에 따른 누락과 깊이 센서의 유효 픽셀 부족을 구분하고, 후보가 확보되는 조건을 먼저 정리한다. 이후 합성 조건 보강, 실물 자료를 이용한 추가 학습, CV·depth 우선 사용 중 다음 조치를 선택한다. N/H/F는 GT crop의 판독 성능과 앞단 물체 누락을 포함한 전체 과정의 성능을 각각 보고한다.

### 재현 기준과 근거 위치

| 항목 | 식별값 또는 로컬 근거 |
| --- | --- |
| 형상 데이터 snapshot | `accumulated-shape-4eef2c8c8c98911f9257` |
| NHF 데이터 snapshot | `accumulated-handling-5428dd7c4217eb802f25` |
| 기존 비교 가중치 | `output/runs/mujoco/train-8/weights/best.pt` |
| 가중치 SHA-256 | `46c326d7577249650c4f4739212fec73e0ea2440f8f219fdc1ff2a44ed587b2d` |
| 상태·데이터 검증 | `output/runs/migration/sim2real-readiness.yaml`, `dataset-relocation.yaml`, `empty-qa.yaml` |
| NHF 수정 확인 | 같은 경로의 `handling-workshop-v2-check.yaml`, `handling-realsim-negative-check.yaml` |
| 학습·환경 확인 | 같은 경로의 `sim2real-shape-dry-run.log`, `sim2real-handling-dry-run.log`, `sim2real-dependencies.yaml` |
| 깊이 대안 확인 | 같은 경로의 `cv-depth-check.log` |

위 로컬 근거 파일과 데이터·가중치는 이번 문서 commit의 첨부 범위에 포함하지 않는다. 재현 시 담당자가 해당 산출물과 검증 시점의 소스를 함께 제공해야 한다. 데이터셋은 저장소 정책에 따라 별도로 전달한다.

이론 설명의 기존 참고 자료는 [YOLO11 공식 모델 설명](https://docs.ultralytics.com/models/yolo11/), [학습 설정](https://docs.ultralytics.com/modes/train/), [Tobin 등(2017)의 domain randomization 연구](https://arxiv.org/abs/1703.06907)다. 손실 구현 설명은 보고 시점의 설치 버전과 대조하였다.

이하의 기존 실행 절차·설정·수치는 작성 당시의 기록으로 보존하며, 이번 로컬 검증 상태나 최신 실행 명령으로 간주하지 않는다. 현행 수량·학습 설정·모델 선택·완료 범위는 위 연구보고와 해당 검증 시점의 소스를 기준으로 한다. 과거 실험 수치를 신규 모델의 성능으로 사용하지 않는다.


실제 D435 미검출 보완은 [발표 피드백 반영 절차](dataset.md#발표-피드백-반영-합성-개선-우선)를 따른다. 실제 환경 재현·안정 자세 합성을 먼저 개선하고 소규모 사용자 학습 후 독립 실물 validation으로 비교한다. 실물 fine-tuning은 그 결과가 부족할 때 추가한다. 기존 train-5와 완료 train-8은 비교 기준으로 보존한다.

현재 `workshop_panel_v3`은 매트 표면과 카메라 구도를 D435 사진에 맞추고, 실시간 조명과 데이터셋 셔터에 같은 광원 모델을 사용한다. 새 수집 경로는 `workshop_panel_collection`이다. 창에서 P로 배치를 유지하고 0으로 저장 당시의 조명을 볼 수 있다. 정확한 스티커·노출·센서 응답이 적용된 학습 영상은 우상단 PNG다. [실행 명령과 실물 대조 방법](dataset.md#재질조명화각-확인)

## Sim-to-real 실행 순서

2026-12-09 사용자 확정 목표는 **합성 데이터 학습 → D435 실물 비교 → 부족하면 CV·depth 대안 사용**이다. NERO 제어는 검출 결과를 확보한 뒤 진행한다. D435는 RGB-D 입력을 제공하며 YOLO는 연결된 PC에서 실행한다.

1. `bash src/robot1/scripts/train.sh --target shape --dry-run`으로 현재 누적 데이터와 초기화 모델을 확인한다. 실제 학습은 사용자가 `--dry-run`을 제거해 시작한다. 신규 workshop 6,500장과 독립 빈 보드 200장을 포함하며 동일 배치의 외관 변형은 같은 split에 둔다.
2. 새 run의 `weights/best.pt`를 `learning.py preview --shape-model <새 run의 weights/best.pt>`로 명시해 기존 train-8과 같은 D435 장면·해상도·confidence에서 비교한다. 한 개/여러 개, B/C/H, 검정/흰색, 가림, 빈 보드를 포함한다. 완료 시각만으로 기본 모델을 바꾸지 않는다.
3. 현재 실물 정답 마스크는 없다. 첫 비교 영상을 보존하고, 독립 촬영 session에 B/C/H polygon 정답과 빈 보드 음성을 준비한다. 학습에 사용한 실물 session과 분리한다. 합성 test는 합성 성능이고 실물 배포 판단은 별도다.
4. 실물 test가 준비되면 같은 데이터·설정으로 후보와 기존 모델을 각각 `evaluate`한다. mask mAP와 정해진 confidence에서의 물체 coverage, 빈 보드 오탐률을 비교한다. `select-model`은 사용자가 정한 문턱과 기존 모델 대비 비회귀를 통과해야 `best.pt`를 변경한다. test로 반복 튜닝하지 않고 조정에는 val을 쓴다.
5. YOLO가 계속 물체를 놓치면 고정 카메라·명시 ROI에서 빈 보드와 현재 프레임의 깊이 차이로 UNKNOWN 후보를 찾는 CV·depth 경로를 사용한다. 이 경로의 위치는 관측 표면의 카메라 optical 좌표이며, B/C/H 판정·기하 중심·로봇 파지점은 별도로 확인해야 한다. 검정 표면의 깊이가 비면 후보도 놓칠 수 있으므로 실제 물체별 확인이 필요하다.

실물 YOLO `data.yaml`에는 실제 자료를 확인한 뒤 다음 선언을 둔다. 선언만 추가해 합성 자료를 실물 평가로 바꾸지 않는다.

```yaml
evaluation:
  domain: real
  annotation_status: human_verified
  split_unit: session
```

```bash
# DATA는 실물 test가 포함된 YOLO data.yaml, CANDIDATE는 새 run의 완료 가중치다.
/usr/bin/python3 src/robot1/robot1/learning.py evaluate --target shape \
  --weights "$CANDIDATE" --data "$DATA" --device cpu --out candidate-real.yaml
/usr/bin/python3 src/robot1/robot1/learning.py evaluate --target shape \
  --weights output/runs/mujoco/best.pt --data "$DATA" --device cpu --out baseline-real.yaml
# 문턱은 실제 사용 요구에 맞춰 먼저 정한다. 아래 값은 예시이며 실측 합격 기준이 아니다.
/usr/bin/python3 src/robot1/robot1/learning.py select-model --target shape \
  --evaluation candidate-real.yaml --baseline-evaluation baseline-real.yaml \
  --min-map .5 --min-coverage .8 --max-negative-fp-rate .05
```

새 학습은 후보 receipt를 남기고 `best.pt`는 유지한다. preview의 기존 train-8은 `legacy_selection_unverified`이며 실물 검증 완료로 표시하지 않는다. `evaluate`는 입력 이미지·정답과 모델 SHA, train/val 중복 여부를 기록한다. 학습 초기화 선택과 배포 선택은 별개다. 합성/실물 비교 모두 실패 사례를 보존해 다음 합성 조명·구도·배치 조정에 사용한다. [Ultralytics 증강 옵션](https://docs.ultralytics.com/guides/yolo-data-augmentation/)

## 학습 시작 전 대기와 Ctrl+C

`train.sh`는 epoch를 시작하기 전에 등록된 수집본과 누적 데이터의 이미지·정답·해시를 확인하고 장면별 분할을 집계한다. 이때 Ctrl+C를 누르면 `yaml` 파서 또는 `scene_coverage`에서 `KeyboardInterrupt`가 출력될 수 있다. 이 로그는 그 위치에서 사용자가 실행을 중단했다는 의미다.

현재는 `[학습 준비]`와 `[데이터 준비]`로 단계를 즉시 표시하고 이미지 500개마다 검사 개수를 갱신한다. YAML은 설치된 `CSafeLoader`를 우선 사용하며 C 로더가 없으면 기존 `SafeLoader`로 읽는다. 이미 검증한 동일 export의 중복 YAML 읽기만 줄였고 이미지·정답·분할·무결성 검사와 같은 수집본의 새 snapshot 탐색은 유지한다. 출력은 stderr로 보내 기존 stdout YAML 형식을 유지한다.

이 장비의 같은 입력/cProfile 비교에서 수집본 선택은 84.477→44.4초, 별도 장면 집계는 8.836→2.077초였다. 수정 후 프로파일러 없이 전체 누적 준비는 형상 76.98초·라벨 4.59초에 끝났다. 형상 기본 실행은 이 데이터 검사를 거치므로 1분 이상 걸릴 수 있으며 표시되는 검사 개수가 늘어나면 진행 중이다. 이는 학습 epoch 속도 측정이 아니다. 기록은 [수정 전](../runs/migration/native-startup-before.log)·[수정 후](../runs/migration/native-startup-after.log)에 있다. `--dry-run`은 현재 선택본을 읽으며 일반 학습의 누적 준비 전체를 실행하지 않는다.

## 물체 학습부터 라벨 통합까지 진행 순서

사용자 확정 순서는 **물체 학습 → 물체 결과 확인 → 라벨 데이터 보강·학습 → 같은 RGB에서 두 모델 통합 확인 → 고정 test 평가**다. 두 모델은 각각 정답으로 따로 학습하고, 추론할 때 물체→원본 crop→라벨 순서로 연결한다. 라벨 학습 crop은 검증된 합성 정답에서 만들며 앞단 모델의 오검출을 정답으로 쓰지 않는다. 학습은 모두 기본 Python으로 사용자가 직접 시작하고 ROS source/build는 필요 없다.

| 단계 | 실행·산출물 | 다음 단계 전에 확인할 내용 |
| --- | --- | --- |
| 물체 B/C/H 학습 | `train.sh --target shape --dry-run` 후 같은 명령의 --dry-run을 제거. YOLO11n-seg, 새 run의 `weights/best.pt` 후보 | 현재 누적 snapshot의 수량·분할과 B/C/H 3클래스 선택, time=null |
| 물체 결과 확인 | 해당 run의 results.csv·학습 곡선·val_batch*_labels.jpg/val_batch*_pred.jpg | B/C/H별 누락·혼동, 물체 전체 mask 경계, 근접/동형 복수 분리, 작은 물체·검정 표면 실패 |
| 라벨 데이터 보강 | 현재 handling_current의 export.yaml 확인. MuJoCo settling/가시성을 반영한 새 NHF export 사용 | 양성·음성 수와 미부착·가림·작은 표시 확인. 불확실한 정답을 추정해 붙이지 않음 |
| 라벨 N/H/F 학습 | `train.sh --target handling --dry-run` 후 학습. 별도YOLO11n detect, 새 run의 `weights/best.pt` 후보 | 스티커 위치와N/H/F, 미판독/오분류. UNKNOWN은학습클래스가아닌추론상태 |
| 두 모델 연결 | 기존 learning.py predict에 --shape-model과 --label-model을 함께 지정 | 같은RGB의물체mask→원본crop→스티커소유권→bbox상태. 물체누락도최종실패분모에포함 |
| 최종 평가 | 모델·입력크기·문턱을정한뒤 evaluate --target shape/handling | evaluate는test전용. 튜닝은학습val을사용하고test결과로반복선택하지않음 |

첫 학습은 현재 기본 640입력·mask_ratio1(물체)·최대500epoch/timeNone/patience30·batch8로 시작한다. 완료 train-8도 batch8을 사용했으며, AutoBatch(-1)를 사용한 train-7은 GPU 메모리 부족으로 실패했다. 형태와 라벨의 weights/run은 분리된다. 라벨320/224입력 비교는640 baseline의 판독 결과를 확인한 뒤 val로 수행한다. 윗면 데이터만으로 아랫면 회전 영상까지 검증됐다고 하지 않는다.

추가수집뒤current가이동할수있으므로실제로학습한run의`training.yaml`에있는`data`와`best`경로를보관한다. 최종평가는그불변snapshot과고정weights로실행한다. 기존예시의current/best링크는그실행의선택이그대로일때사용한다. 기하중심·치수는YOLO의추가학습class가아니라예측mask+depth+보정+지지평면으로계산하며,라벨과별개로해당깊이경로를확인한다.

## 선택한 구성의 로컬 구현 상태

사용자가 물체 segmentation → 원본 물체 영역 crop → N/H/F detection을 선택했다. bbox에는 `B | label: F (0.92)`처럼 형상과 취급 라벨을 함께 표시하며, 라벨 모델 부재·미검출·낮은 신뢰도·복수 후보·다른 물체의 라벨은 `UNKNOWN`으로 표시한다. 원인은 YAML의 `label_status`와 `label_reason`에 구분한다. UNKNOWN을 N으로 기본 처리하지 않는다.

현재 구현은 `robot1.learning predict`의 파일 추론이다. [실제 bbox UNKNOWN 표시](../runs/mujoco/recognition-3/annotated.png)는 기존 미완료 3클래스 모델로 실제 물체 6개를 추론하고, N/H/F 모델 부재를 표시한 결과다. GT 그림이 아니다. N/H/F 양성 인식 성능·ROS 실시간 통합·실물 성공으로 발표하지 않는다. 아래 이전 설계 제안 이미지는 학습된 라벨 모델이 아직 없다는 의미를 유지한다.

| 단계 | 실제 구현 | 상태 |
| --- | --- | --- |
| 물체 데이터 누적 | training_data.py, 수집 종료/learning.py에서 호출 | 현재10,629장; train8,625/val976/test1,028; 빈 보드200장 포함 |
| 라벨 정답 준비 | export.py의 export_handling, handling.py 공용 crop 계약 | 현재15,488crop; 양성4,681/음성10,807; train12,651/val1,494/test1,343 |
| 학습 | learning.py의 형상 설정 / learning_label.py의 라벨 설정 | 독립 기본값·task·schema·완료 best. 학습은 사용자 실행 |
| 파일 추론·화면 표시 | recognition.py, learning.py predict 진입점 | 실제 shape 추론과 UNKNOWN 표시 확인. N/H/F 모델을 연결할 경로 구현 |
| ROS/공정 연결 | 기존 pbl_perception·pbl_interfaces 유지 | 새 라벨 모델/ONNX 이후 별도 검증. 외부 메시지 class_name을 취급 라벨로 덮지 않음 |

누적 선택은 수집 root별 최신 snapshot을 합치고 RGB·정답이 같은 중복만 제거한다. 같은 `seed+scene_id`의 보수적 그룹과 기존 split을 유지한다. 현재 shape 그룹은974개이며 서로 다른 root에서 배치 생성 정책이 달라질 수 있으므로 실측한 고유 배치 수라고 단정하지 않는다. 독립 eval/QA는 자동 등록하지 않는다. 새 수집 root는 수집 종료 또는 명시 prepare에서 자동 등록된다. 누적 데이터가 준비되기 전에는 current를 작은 중간 snapshot으로 바꾸지 않는다.

라벨 정답은 실제 스티커 합성 규칙의35mm 투영 영역을 원본 instance mask로 잘라 복원한다. 초기100장의 sample5개에서 `_sticker` painted pixel과 계산 영역을 대조했고506개 물체 중 잘림20·다른 스티커22개를 제외해 양성464개를 얻었다. 12/09의 v2는 MuJoCo settling 이후 실제 보이는 면과 깊이를 반영해 workshop의 양성4,217개·음성10,677개를 추가했다. realsim의130개 음성은 원본에서도 명시적 무스티커임을 확인해 유지했다. 기존3,731장은 이전 renderer 원본을 확인하기 전 라벨 GT로 추정하지 않으며 **물체 학습에는 전부 포함**한다. 실물 미부착·가림의 판독 성능은 별도로 확인한다.

학습 기본값은 `epochs=500, time=None, patience=30, seed=20261205`다. 최대500epoch 및 검증 fitness 기반 조기 종료를 사용하며, 이전12시간 무조건 반복 설정을 그대로 물려받지 않는다. label task는 설치된 YOLO11n detect 구조에 호환 가중치493/499항목을 옮기는 초기화만 dry-run으로 확인했다. 이 초기화가 N/H/F 학습 완료를 의미하지 않는다. 새 학습·라벨 모델 가중치 생성은 실행하지 않았다.

실제 실행 명령은 [README의 학습·추론 안내](../../README.md#물체-bbox에-라벨-상태-표시)에 있다. [준비 로그](../runs/migration/two-stage-prepare.log), [물체 dry-run](../runs/migration/two-stage-shape-dry-run.log), [라벨 dry-run](../runs/migration/two-stage-handling-dry-run.log), [인라인 계약 확인](../runs/migration/two-stage-contracts.log), [빌드 로그](../runs/migration/two-stage-build.log)에 로컬 증거를 남겼다. 아래 학습 진단 그림은 수정 전 train-4의 이력이며, 수정 후 성능 측정으로 옮겨 쓰지 않는다.

## 현재 개선과 사용자 실행 순서

현재 기본값은 `epochs=500, time=None, patience=30, imgsz=640, mask_ratio=1, batch=8, workers=0, seed=20261205`다. 현재 학습 Ultralytics는8.4.216이다. `time=None`이 epoch 모드이며, 시간 모드가 필요할 때만 `time=12`처럼 명시한다. 두 모드 모두 patience가 적용되며 patience=0은 조기 종료를 끈다. [공식 train 설정](https://docs.ultralytics.com/modes/train/)을 참고하며 모델은 YOLO11n 계열을 유지한다.

이전 누적 물체3,829장에는 B8,753/C6,327/H4,351 인스턴스가 있었다. 당시 보수적 seed/scene 그룹은 전체374개(train296/val37/test41), 클래스별 B368/C344/H292개였고 val은 B37/C33/H27개 그룹이었다. 현재는 신규 workshop과 빈 보드를 포함하므로 dry-run의 수량·분할을 사용한다. 13개 자산을 동일 확률로 선택하면 자산 수가6/4/3인 세 형태의 빈도가 같지 않은 것은 예상되는 결과다. 이를 이유로 기존 데이터를 삭제하거나 적은 클래스에 맞춰 버리지 않는다. 신규 데이터에서는 실제 운영의 클래스 구성과 검증셋 coverage를 확인한다.

```bash
# 불변 baseline을 명시. --dry-run은 선택과 설정 확인만 한다.
bash src/robot1/scripts/train.sh --target shape --data output/datasets/prepared/accumulated-shape-b204a58951b3f304eafe/segment/data.yaml --dry-run
# 누적 데이터를 사용한 사용자 학습
bash src/robot1/scripts/train.sh --target shape
```

비교는 데이터·초기 가중치·seed·나머지 설정을 고정하고 한 변수만 바꾼다. 완료 best 자동선택은 평상시 warm start용이다. 비교 실험에서는 같은 완료 checkpoint를 `model=절대경로`로 명시한다. `initial_model`은 정상 완료 best가 없을 때만 사용되므로 완료 best가 생긴 뒤 비교 초기화를 강제하는 옵션으로 해석하지 않는다. 실행 중인 학습은 그대로 두고 다음 새 run부터 적용한다.

| 비교 | 고정 조건 | 사용자가 바꿀 값 |
| --- | --- | --- |
| 학습 정답 mask 해상도 | data·initial weight·640입력·나머지 설정 | `mask_ratio=1`, `2`, `4` |
| 입력 해상도 | data·initial weight·mask_ratio1·나머지 설정 | `imgsz=640`, `960` 등32배수 |
| 전체 영상/작업대 ROI | 같은 저장 프레임·같은 모델·입력 크기 | predict의 `--roi X0 Y0 X1 Y1` |
| 라벨 입력 해상도 | 같은 crop·같은 라벨 모델·threshold | predict의 `--label-imgsz 640`/`320`/`224` |

AutoBatch는 입력 해상도에 따라 실제 batch도 달라질 수 있다. 입력크기만 비교하려면 두 크기 모두 메모리에 들어가는 같은 양의 batch를 명시하고 실효 batch를 기록한다. ROI 기능은 현재 파일 추론의 좌표 복원 비교용이며 학습 데이터의 ROI 재export나 ROS 카메라 crop을 자동 수행하지 않는다. 이전 mask_ratio별0.8760/0.9184/0.9559 IoU는 정답 전처리 손실 기록으로, 이번 모델의 예측 성능으로 사용하지 않는다.

기존464crop의 최장변은64–128px(중앙90), 스티커 bbox 짧은변은30–58px(중앙43)이다. 320 입력으로 letterbox하면 이 스티커 짧은변은 면적 비율 기준 최소112.7px/중앙146.6px에 해당한다. 따라서 별도 YOLO11n detection을 재사용하고320을 우선 비교한다. 확대는 원본 정보를 늘리지 않으므로640 기본값을 검증 없이 최적값으로 보지 않는다. 현행 기본640은 유지하고, 실제 N/H/F 모델의 작은 표시 판독·미판독·시간을 비교한 뒤 선택한다.

학습이 끝난 사용자가 실행할 합성 평가 예시다. `SHAPE_WEIGHTS`, `HANDLING_WEIGHTS`에는 각 새 run의 `weights/best.pt`를 지정한다. 기본 best.pt 링크는 AUTO_UPDATE_BEST=True에서 정상 학습 완료로 갱신된다. 실물 평가 확인은 별도 evaluate → select-model로 기록한다. `SHAPE_DATA`, `HANDLING_DATA`는 해당 run의 training.yaml에 기록된 불변 data.yaml로 지정한다. 고정 test는 모델/문턱 선택 뒤 사용하며 test를 보며 반복 조정하지 않는다.

```bash
/usr/bin/python3 -B src/robot1/robot1/learning.py evaluate --target shape \
  --weights "$SHAPE_WEIGHTS" --data "$SHAPE_DATA" \
  --imgsz 640 --out output/runs/mujoco/shape-evaluation.yaml
/usr/bin/python3 -B src/robot1/robot1/learning.py evaluate --target handling \
  --weights "$HANDLING_WEIGHTS" --data "$HANDLING_DATA" \
  --imgsz 320 --out output/runs/handling/handling-evaluation.yaml
/usr/bin/python3 -B src/robot1/robot1/learning.py predict \
  --image output/datasets/mujoco/collection/images/000000006.png \
  --shape-model "$SHAPE_WEIGHTS" --label-model "$HANDLING_WEIGHTS" \
  --label-imgsz 320 --out output/runs/mujoco/perception-output
```

예측 결과 YAML에는 모델별 preprocessing/inference/postprocessing(ms)와 호출 wall time을 구분해 남긴다. 첫 호출의 모델 준비 비용과 이후 정상상태 FPS를 같은 숫자로 취급하지 않는다. 평가의 클래스별 P/R·AP는 YOLO 지표이고, 기하의 Mask IoU·축별 중심/치수 오차·GT 대비 유효 비율은 [기하 평가](CENTER.md)·[ROS 예측 평가](perception-ros.md)에서 확인한다. 라벨 crop 평가의 미판독/오분류는 앞단 물체 누락을 제외한 조건부 수치다. 전체 셀 평가는 별도로 누락된 물체까지 분모에 포함해야 한다.

## 같은 물체의 최초 윗면·아랫면 연결

파일 추론은 `--object-id`, `--object-detection-index`, `--face`, `--capture-context`, `--observation-ledger`를 모두 지정할 때만 외부에서 확인한 물체에 관측을 연결한다. bbox 순서나 형상 이름으로 object_id를 만들어내지 않는다. `original_top`과 `original_bottom`은 최초 배치 때의 면으로 고정하며 카메라 방향이나 물체 회전으로 이름을 바꾸지 않는다. ledger는 고정 YAML 경로를 사용한다. 기존 NERO custody 원장과 별개인 **오프라인 인식 증거**이며 팔 동작·촬영 완료 신호를 발행하지 않는다.

| 관측 상태 | 의미 | 취급 라벨 |
| --- | --- | --- |
| not_observed | 해당 면의 기록 자체가 없음 | UNKNOWN |
| recognized | 해당 물체 mask에 속한 단일 N/H/F 후보가 문턱 통과 | N/H/F |
| unreadable | 모델 부재·미검출·낮은 신뢰도·애매한 후보 등 | UNKNOWN |
| not_present | 사람이 해당 면을 확인한 미부착 증거를 명시 | UNKNOWN |
| occluded | 사람이 가림 증거를 명시 | UNKNOWN |
| conflict | 같은 면의 판독 모순 또는 양면의 서로 다른 N/H/F | UNKNOWN |

0검출만으로 미부착이나 가림을 자동 판단하지 않는다. 한 면에서 라벨을 읽으면 잠정 통합 라벨이 생길 수 있으나 `both_faces_observed=false`이면 양면 관측이 끝난 상태가 아니다. unreadable/occluded도 관측 기록은 있으므로 `both_faces_observed=true`만으로 판독 합격을 판단하지 않는다. 각 face 상태와 conflict를 함께 읽는다. 충돌은 낮은 confidence 쪽을 버려 덮지 않고 보존하며 수동 재확인 대상으로 남긴다. 이전에 읽은 라벨은 다음 영상에서 가려져도 원장에 보존된다.

capture context의 필수 필드는 `object_instance_id`, `task_id`, `capture_request_id`, 양의 `attempt_seq`, `coordinator_epoch`, `coordinator_boot_id`, `participant_boot_id`, `calibration_id`, `view_role`, `image_frame_id`, 실제 파일의 `image_sha256`, 따옴표로 싼 UTC ISO 시각 `observed_at_utc`, 외부 연결 근거 `association_evidence`다. epoch/boot/task가 바뀌면 자동 병합하지 않고 재동기화를 요구한다. 같은 capture ID는 추론 전에 저장 결과를 조회하고, `status: replayed`인 `predictions.yaml`만 반환한다. 이 재전송에는 새 objects·timings·annotated.png를 만들지 않는다. `observation`은 최초 저장 결과이며 불변이고, 별도 `current_object`는 이후 다른 면의 관측까지 합친 최신 원장 상태다. 따라서 이전 촬영을 재전송해도 새로 발생한 충돌 상태를 함께 확인할 수 있다. 새 capture의 원장 저장이 성공한 뒤에만 completed 예측 결과를 저장한다. 저장이 중단됐다면 같은 ID로 원장 결과를 조회할 수 있다.  새 촬영은 새 ID·증가한 해당 면의 attempt·더 늦은 관측시각을 요구한다. 새로운 모델이나 다른 이미지/면/물체를 같은 capture ID로 바꾸면 충돌이다.

선택 키 `face_observation`은 `status: not_present|occluded|unreadable`, `source: manual_review`, `manually_confirmed: true`, 구체적 `evidence`를 가진다. 이는 자동 가시성 모델의 출력이 아니라 수동 검토 증거다. 실제 촬영 문맥을 준비한 뒤 실행할 명령 형태는 다음과 같다. 아래 변수는 실제 파일/선택 결과로 지정하며 예제용 공정 ID를 실제 ID로 저장하지 않는다.

```bash
/usr/bin/python3 -B src/robot1/robot1/learning.py predict \
  --image "$OBSERVED_RGB" --shape-model "$SHAPE_WEIGHTS" --label-model "$LABEL_WEIGHTS" \
  --object-id "$OBJECT_ID" --object-detection-index "$DETECTION_INDEX" \
  --face original_top --capture-context "$CAPTURE_CONTEXT_YAML" \
  --observation-ledger "$PWD/output/runs/mujoco/face-observations.yaml" \
  --out "$NEW_PREDICTION_DIRECTORY"
```

아랫면도 같은 OBJECT_ID에 `--face original_bottom`을 쓰되 새 RGB·시각·capture ID·확인된 detection 연결을 제공한다. 같은 그림을 면 이름만 바꿔 두 면의 실측 근거로 사용하지 않는다. 현재 segmentation은 공급 상부 영상 조건이며, 회전 영상에서 물체 연결이 실패하면 자동 ID 연결을 수행하지 않는다.

현행464crop은 모두 upright 물체의 최초 윗면 스티커다. 아랫면·파지한 상태의 기울임 영상은 준비되지 않았다. 후속 생성은 기존 MuJoCo mesh/렌더 경로를 재사용하되 별도 데이터 root와 view_role에서 원래 물체 좌표의 top/bottom 면·면별 label_design_id·가시 polygon을 유지하고, 관측 카메라 또는 물체의 강체변환을 따로 기록해야 한다. 같은 실물 배치의 여러 관측 자세는 같은 split으로 묶는다. 현재 upright 공급 생성기의 X/Y/Yaw 정책과35mm 윗면 스티커 함수를 억지로 바꾸어 아랫면 정답인 것처럼 재사용하지 않는다. 이번에는 로봇 회전 제어·촬영 서버·다중자세 데이터 생성기를 추가하지 않았다.

## 현재 논의 범위와 발표용 이미지

아래는 2026-12-05 최초 논의 시점의 근거와 설계 비교다. 이후 선택한 안의 구현·누적 데이터·학습 설정 변경은 위 절에 반영했다. 팀 발표의 전체 분량과 다른 담당자 부분은 정하지 않았다.

| PPT에 사용할 자료 | 설명과 근거 |
| --- | --- |
| [합성 환경·정답·depth·라벨 확대](perception-evidence.png) | 실제 collection의 train sample 6. RGB, B/C/H 물체 정답 윤곽·상자, 이상적 광축 depth, 원본 물체 영역 확대. YOLO 예측이나 실물 사진으로 소개하지 않는다. |
| [통합 인식 구성 제안](perception-system-proposal.png) | 물체 segmentation, 물체별 원본 영역의 라벨 검출, RGB-D 기하 중심 계산을 같은 물체에 연결한다. 점선의 라벨 모델은 미구현이다. |
| [학습 기록 진단](training-diagnostics.png) | train-4의 저장된 4,829epoch CSV. 100장 데이터에서 시간 기준 반복 학습과 훈련·검증 손실 차이를 보여준다. |

이미지는 2880px 폭 PNG다. [출처·해시·관측 수치 YAML](../runs/migration/presentation-evidence.yaml)에 원본 archive와 CSV를 연결했다. sample 6은 세 형상과 세 취급 표시를 함께 설명하려고 고른 train 사례이며 성능 대표 표본이 아니다. 그림의 #번호는 합성 instance ID이고 공정 object_id가 아니다. 시뮬레이션 원본·데이터셋·가중치·과거 실행 기록은 보존했다.

## YOLO에서 무엇을 선택하는가

YOLO는 이미지와 **학습 정답으로 지정한 대상** 사이의 관계를 학습한다. 모델 버전, 수행 작업, 학습 설정은 서로 다른 선택이다. 현재 로컬 초기 가중치는 YOLO11n-seg이며, 라이브러리 버전 8.4.x나 파일 이름 best.pt가 모델 세대를 뜻하지 않는다.

| 개념 | 결과 | 이 프로젝트에서의 용도 |
| --- | --- | --- |
| Detection | 대상의 클래스·confidence·직사각형 bbox | N/H/F 스티커 위치와 취급 종류를 함께 검출하는 후보 |
| Instance segmentation | 개별 물체의 클래스·bbox·픽셀 mask | B/C/H 물체 영역을 분리하고 depth를 물체별로 선택 |
| Image classification | 입력 이미지/잘라낸 영역의 클래스 | 스티커 영역이 이미 확보된 경우 N/H/F 판독 후보. 위치나 부착 유무를 별도로 확인해야 함 |
| Pose/keypoint | 정의해 학습한 특징점 | 실제로 필요한 특징점과 정답이 있을 때 검토. 3차원 기하 중심이 자동으로 생기지는 않음 |
| Depth | 카메라 또는 시뮬레이터가 제공한 거리 | 현재 RGB-only YOLO의 학습 설정이 아닌 별도 입력 |
| 3차원 중심 | mask + 올바른 depth + K/TF + 지지평면의 계산 결과 | 기존 center.py의 기하 추정. 파지 TCP는 추가 그리퍼 보정 필요 |

segmentation은 물체의 **형상 분류·상자·mask를 함께 학습하고 추론**한다. `cls` loss는 현재 B/C/H 구분에 대한 항이며 스티커 판독을 의미하지 않는다. N/H/F 정답을 주지 않은 모델이 추론 단계에서 그 판독을 자동으로 수행하지 않는다. 공식 근거: [segmentation 출력과 사용법](https://docs.ultralytics.com/tasks/segment/), [YOLO11 작업별 모델](https://docs.ultralytics.com/models/yolo11/).

## 라벨까지 포함한 통합안 비교

공유 모델에서 서로 다른 작업을 함께 학습하면 한 작업의 가중치 수정 방향이 다른 작업의 성능을 떨어뜨리는 간섭이 생길 수 있다. 어느 쪽이 지배하는지는 단순히 “더 잘 학습됐는지”보다 손실 가중치·gradient 크기와 방향·배치 구성에 영향을 받는다. [Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782)은 이런 gradient 충돌을 다룬다. 현재 구현은 물체 모델과 라벨 모델을 별도 train 호출·optimizer·checkpoint로 학습한다. 같은 learning.py를 쓰거나 초기 가중치 값을 복사해도 학습 중 파라미터를 공유하지 않는다. YOLO-seg 내부의 동일 물체 bbox·형상 분류·mask 공동 학습은 유지한다.

PPT의 설계 이유 문장: “물체 형상 분할과 작은 취급 스티커 검출을 독립 모델로 학습하고, 추론 시 물체별 crop으로 연결하여 작업 간 가중치 간섭을 분리하고 각 작업을 개별 조정하도록 구성했다.” 단일 모델 대비 성능 우위를 측정한 결과로 소개하지 않는다. 두 단계에서는 앞단 물체 누락이 라벨 검사 누락으로 이어지므로, 물체 재현율·검출된 물체의 라벨 판독률·전체 물체 기준 최종 판독률을 함께 평가한다.

**현재 추천은 물체 segmentation과 취급 라벨 detection을 연결하는 구조다.** 라벨은 필수 기능으로 설계에 포함하고, 각 모델의 입력·정답·평가를 구분한다. 동일 물체가 B이면서 F일 수 있다. 형상 H(육각기둥)와 취급 H도 별개다.

| 안 | 필요한 학습 정답 | 장점과 비용 | 판단 |
| --- | --- | --- | --- |
| 물체 seg + 물체 영역의 라벨 detect | 물체 polygon B/C/H, 스티커 bbox N/H/F | 기존 물체 경로 재사용, 작은 스티커에 집중, 어느 물체의 라벨인지 연결하기 쉬움. 물체 누락이 라벨 검사 누락으로 이어질 수 있고 추론 단계가 늘어남 | 우선 추천, 실제 crop 크기·미검출·지연을 검증 |
| 한 영상에서 물체와 스티커를 함께 검출/분할 | 두 대상 모두의 정답, 겹치는 영역 처리와 물체–라벨 연결 | 한 모델 실행 가능. 작은 스티커와 큰 물체를 같은 입력에서 다루며 겹치는 mask 계약을 재설계해야 함 | 비교 후보. 단순히 names에 N/H/F를 추가해서 완성할 수 없음 |
| 물체 영역 전체를 N/H/F로 classification | crop별 취급 정답과 부착/가시성 처리 | 구현이 단순할 수 있음. 라벨 위치 증거가 없고 미부착·가림에서 세 종류 중 하나로 억지 분류할 위험 | 스티커 영역·가시성이 확보된 조건에서만 후보 |

예시 흐름은 RGB→B/C/H segmentation→**축소 전 원본 RGB**에서 물체 영역 추출→N/H/F 검출이다. 별도로 mask와 depth를 같은 원본 격자에서 결합해 중심을 계산한다. ROI 좌표를 원본으로 되돌리고 해당 물체 mask와 겹침을 확인한다. 이웃 물체의 라벨이나 두 물체에 걸친 후보는 임의로 결합하지 않는다. 의도한 물체를 고정한 뒤 공정 object_id·관측 시각·카메라 역할과 연결하며 촬영 전환에도 ID를 유지한다.

미검출은 N으로 기본 처리하지 않는다. `handling_label=UNKNOWN`과 라벨 미부착/가림/미판독의 관측 상태를 구분하고 필요하면 정지 후 새 촬영을 요청한다. 먼저 윗면에서 읽고, 가림 등으로 부족할 때 다른 관측을 쓰는 시점은 팀 workflow와 합의한다. 공급 상부용 모델로 기울인 바닥 영상의 성능이 확보됐다고 하지 않는다.

## 기존 시뮬레이션에서 재사용할 것과 추가할 정답

카메라 한 대의 RGB 한 프레임을 두 모델이 재사용할 수 있다. 드라이버는 한 번 영상을 받고 물체 모델의 bbox로 원본 RGB를 잘라 라벨 모델에 전달한다. D435i의 depth도 같은 장치의 별도 스트림이다. 라벨이 가려지거나 반대 면에 있으면 카메라 수와 무관하게 UNKNOWN 또는 새 관측이 필요하다.

자원 사용은 모델 수뿐 아니라 crop 수와 입력 크기에 달려 있다. 현재 파일 추론은 전체 영상 segmentation 1회 후 물체별 라벨 추론을 순차 실행하고, 두 입력 크기 기본값은640이다. 물체6개라면 라벨 모델이 연결됐을 때 최대7회 network forward가 필요하다. 원본 crop이 작아도640으로 확대하면 연산이 자동으로 크게 줄지는 않는다. 공식 YOLO11 COCO 모델의640 기준은 n-seg9.8GFLOPs, n-detect6.5GFLOPs다. 따라서 설명용 정사각 입력 추산은9.8+6×6.5≈48.8GFLOPs이며, 라벨320 가정은 면적 비례 근사로9.8+6×6.5×(320/640)^2≈19.6GFLOPs다. 실제3클래스 구조·rect padding·전후처리·장치·batch에 따라 달라지며 시간/VRAM 실측값이 아니다. [공식 모델 비교표](https://docs.ultralytics.com/models/yolo11/).

자원 운영의 추천안은 물체640을 기준으로 라벨320/224의 판독률을 비교하고, 공급판 정지 후 새 배치·물체 이동·집기 직전 등 필요한 시점에 추론하는 것이다. 모든 bbox 라벨을 갱신할 때는 전체 crop을 처리하고, 공정상 선택한 한 물체만 확인할 때는 그 crop만 처리하는 방안을 검토한다. 추후 재사용하는 라벨 결과는 같은 실물 ID·유효한 관측 문맥에만 연결한다. 현재 CLI에는 label-imgsz 조정이 있지만 이벤트 실행·대상 선택·추적 캐시는 구현하지 않았다. 모델의학습은사용자가각각실행하며이번질문에서실제추론크기/학습설정/스케줄러를변경하지않았다.

원본 archive에는 RGB·depth·물체 instance mask, B/C/H, 크기별 asset_id, 물체 자세, `label_design_id`(N1–N5/H1–H5/F1–F5)가 있다. 현재 segment export는 **물체 polygon만** 내보내며 N/H/F 라벨 검출용 정답은 없다. 스티커는 현재 외관 변형이다. 기존 13개 STL은 계속 재사용하고 모델의 형상 클래스는 3개로 유지한다.

라벨 모델을 정하면 실제 스티커 합성 함수 `render.py::_sticker`의 35mm 윗면 투영·물체 mask clipping과 일치하는 라벨 위치/가시성 정답을 기존 export 경로에 추가하는 방안을 검토한다. 단순히 물체 bbox를 스티커 bbox로 복사하거나 파일 이름만 바꾸지 않는다. N1–N5 등의 외관 ID 15개는 N/H/F 3가지 취급 종류와 구분한다. 실물에서 사용할 스티커 외관과 실제 부착 면을 확인해야 한다.

기존 수집본을 읽어 재사용할 수 있지만 신규 정답 export는 별도 결과로 만들고 원본/기존 학습 snapshot을 덮어쓰지 않는다. crop·색상 변형도 원본 물리 배치와 같은 split을 유지한다. 미부착·부분가림·회전·흑백 본체·조명·실물 사례가 필요하다. 원본 crop 확대는 전체 영상을 축소할 때 잃는 정보를 줄일 수 있지만 이미 없는 세부를 복구하지는 못한다.

모델 선택 근거는 현재 검증할 수 있는 범위로 설명한다. YOLO11n-seg는 물체 mask와 bbox가 함께 필요하고 기존 학습/ONNX/ROS 경로를 재사용할 수 있어 기준 모델 후보로 적합하다. `n`의 적은 모델 규모는 시작점이며 실물 속도 우위를 측정한 결과는 아니다. YOLO26 등 다른 모델은 같은 데이터·장치·입력 크기에서 mask 품질, 유효 중심 비율, 라벨별 재현율, 단계별 지연을 비교한 뒤 선택한다. 공개 COCO 수치를 우리 셀 성능으로 쓰지 않는다.

## 현재 학습 코드에서 확인한 수정 대상

| 확인 사항 | 현재 증거 | 합의 후 수정 방향 |
| --- | --- | --- |
| epoch 종료가 직관과 다름 | learning.py의 epochs=500/time=12/patience=0, CSV 4,829epoch | epoch 기준이면 time=None. 시간 기준은 의도적으로 선택하고 시작 요약에 표시 |
| 최신 데이터 크기가 작음 | current는 collection 100장: train80/val10/test10, 506개 인스턴스 | 자동 최신 선택은 유지하면서 경로·장수·물리 배치·형상별 정답 수를 분명하게 표시 |
| 검증 성능 저하 | train-4 mask mAP50–95 최고0.31263(epoch911)→마지막0.17051, train seg loss0.00165/val52.1621 | 과적합 양상이 있어 종료·데이터 구성·증강을 검토. 더 오래 학습하는 것부터 시작하지 않음 |
| 명시 모델 경로 계약 차이 | 자동 best는 완료 receipt 검사, 직접 model= 경로는 클래스 검사 위주 | 의도한 초기화/완료 모델 의미를 명확히 하고 같은 검증 적용 검토 |
| 설명 오류 | mask_ratio=1 옆 주석에 640/2=320 잔존 | 학습 mask 정답 축소율과 모델 출력 해상도를 구분해 설명 |

`time`은 epoch 설정보다 우선하는 시간 모드이며 `patience=0`은 조기 종료를 비활성화한다. [공식 학습 설정](https://docs.ultralytics.com/modes/train/)과 설치된 trainer 구현을 함께 확인했다. train-4 receipt는 in_progress이고 완료 모델로 승격하지 않았다. 실제 사용자 학습 프로세스의 현재 상태는 미확인이다. train-3은 다른 데이터셋을 사용했으므로 AP를 직접 비교해 모델 우열을 주장하지 않는다. 현재 CSV를 읽었을 뿐 학습·모델 추론·독립 test 재평가를 실행하지 않았다. sample 6의 GT mask와 이상적 depth를 기존 중심 함수에 넣은 6/6 유효 반환은 그림 출처 YAML에 기록했으며, 예측 mask나 실물 중심 성능으로 집계하지 않는다.

발표 설명 문장 후보: “합성 RGB-D와 물체별 정답을 생성하고 B/C/H 형상 분할을 학습하는 경로를 구성했다. 물체 mask와 깊이·보정을 이용해 중심을 계산하며, 취급 라벨 N/H/F를 같은 물체 이력에 연결하는 인식 구성을 설계 중이다. 현재는 작은 합성 데이터의 과적합과 라벨 정답 부재를 확인해 개선 범위를 구체화했다.”

## 이전 다색(COLOR legacy) 실행 기록

**이 절 아래의 데이터·모델·QA·평가 수치는 이전 다색(COLOR legacy) 실행 기록**이다. 아래의 “13종 클래스”는 당시 모델의 클래스이며 현재 B/C/H 계약과 구분한다. 새 흑백 3클래스 학습 시도는 위에 기록했고, 새 완료 모델·ONNX·ROS 결과는 확인되지 않았다. 새 수집은 [MuJoCo live 안내](mujoco.md)를 따른다.

경로는 저장소 루트 기준이다. 일반 Python 예시는 `PYTHONPATH="$PWD/src/robot1"`를 사용하고, ROS 예시는 underlay·overlay를 source한 뒤 이 소스 경로를 기존 `PYTHONPATH`에 추가한다. `기존 실행 발췌`는 보존된 결과를 설명하는 명령이며, 새 실행에서는 출력 경로를 새로 정한다. 이미 존재하는 YOLO export·bag 경로는 재사용하지 않는다.

실제 MuJoCo 4.0.1 엔진으로 렌더링하고 QA를 통과한 v2 합성 데이터 `output/datasets/mujoco/qa100`을 사용한다. RGB·미터 광축 깊이·인스턴스 마스크는 1280×720 nominal D435i 격자다. 카메라 프로필은 미실측 pinhole 가정이며 실물 D435i 성능이나 로봇 안전성을 검증한 데이터가 아니다. 기존 CPU 실행과 체크포인트는 보존한다.

## 데이터와 학습 설정

manifest SHA-256은 `19e269f2d4f1374f7cbeee5f76a72b7e99f8023bd89a41dc48b5e5a1410ec675`이다. master seed `20261202`, 물리 장면 50개 각각에 외관을 두 가지씩 적용해 총 100장·506개 인스턴스다. 같은 물리 장면의 두 외관은 같은 split에 들어간다. YOLO polygon export의 원본 격자 재구성 IoU 최솟값과 평균은 모두 1.0이었다.

| split | 이미지 | 물리 장면 | 정답 인스턴스 | 포함된 기하 클래스 |
| --- | ---: | ---: | ---: | --- |
| train | 80 | 40 | 404 | B1–B6, C1–C4, H1–H3 전체 |
| val | 10 | 5 | 48 | 11종; B2·H3 없음 |
| test | 10 | 5 | 54 | 11종; B2·B4 없음 |

모델의 출력 클래스는 B1–B6, C1–C4, H1–H3 순서의 13종이다. 취급 라벨 N/H/F는 학습하지 않는다. warm start는 기존 `output/runs/train_pilot/weights/best.pt`이며 이 모델의 데이터 master seed는 `20261201`이다. 새 데이터와 물리 장면 seed 교집합은 0이다. 시작 체크포인트 SHA-256은 `d57b4c8a233d6d52f6c0b72dba52ef434788b415ae197302543f4275fb66298a`이다.

모델은 RGB만 사용한다. 원본을 비율 유지한 640×360으로 줄이고 상하 140px을 채운 640×640으로 입력한다. RGB-D 저장 격자는 유지하며 예측 상자·마스크는 원본 격자로 되돌린다. CPU, batch 8, 4 epoch, seed `20261202`의 smoke 학습이다. `--threads 4` 요청은 설치된 Ultralytics의 CPU device 선택에서 PyTorch 8 threads로 바뀌며 Python ORT와 C++ ORT는 4 threads를 쓴다.

저장소 루트에서 실행했다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
LEARN_PY=/home/jelly/workspace/avsim-assignment/.venv-yolo/bin/python
export YOLO_CONFIG_DIR="$PWD/output/runs/mujoco/learning_settings"
export MPLCONFIGDIR="$PWD/output/runs/mujoco/learning_mpl"
python3 -m robot1.export --data output/datasets/mujoco/qa100 --out output/datasets/mujoco/yolo
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning train \
  --model output/runs/train_pilot/weights/best.pt \
  --data output/datasets/mujoco/yolo/segment/data.yaml \
  --out output/runs/mujoco/train_smoke_4e640 \
  --epochs 4 --batch 8 --imgsz 640 --device cpu --threads 4 --seed 20261202
```

## 완료한 4 epoch smoke 결과

Python 3.10.12, PyTorch 2.14.1+cu130, Ultralytics 8.4.208, ONNX 1.20.1, Python ORT CPU 1.23.2를 사용했다. 학습 CSV 경과 시간은 102.965초였다. 학습 중 val loader의 직사각 batching과 배포 입력 평가를 구분하기 위해, 고정한 `best.pt`를 val/test에서 `imgsz=640`, `rect=False`, batch 1로 다시 평가했다. AP confidence floor는 0.001, NMS IoU는 0.7이다.

| 고정 smoke 모델·정사각 640 | 이미지 / 정답 수 | box mAP50 | mask mAP50 | box mAP50–95 | mask mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| val | 10 / 48 | 0.085520 | 0.089949 | 0.029904 | 0.028288 |
| 기존 test | 10 / 54 | 0.052027 | 0.057345 | 0.018374 | 0.018230 |

이 작은 test에는 11종만 정답이 있으므로 표를 13종 전체 성능으로 해석하지 않는다. 클래스별 수치와 설정은 `smoke_val640.json`, `smoke_test640.json`에 있다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning evaluate \
  --weights output/runs/mujoco/train_smoke_4e640/weights/best.pt \
  --data output/datasets/mujoco/yolo/segment/data.yaml \
  --out output/runs/mujoco/smoke_test640.json --threads 4
```

val은 같은 체크포인트로 다음 호출을 실행해 결과·클래스별 정답 수·체크포인트 해시를 저장했다.

```python
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
import torch
from ultralytics import YOLO
torch.set_num_threads(4)
result = YOLO("output/runs/mujoco/train_smoke_4e640/weights/best.pt").val(
    data="output/datasets/mujoco/yolo/segment/data.yaml", split="val",
    imgsz=640, rect=False, batch=1, device="cpu", conf=.001, iou=.7,
    plots=False, workers=0, project="output/runs/mujoco", name="smoke_val640")
```

실제 val RGB `000000010.png`를 양쪽 엔진에 동일한 RGB letterbox·FP32 `[0,1]` NCHW 텐서로 넣어 ONNX 원시 출력을 비교했다. ONNX checker, 13종 메타데이터, 유한값과 모든 원소의 `rtol=0.0002`, `atol=0.0005` 검사를 통과했다. 정적 입력은 `[1,3,640,640]`, 출력은 `[1,49,8400]`과 `[1,32,160,160]`, opset 12다. 최대 절대오차는 head 0.000640869140625, prototype 0.0000431537628이었다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning export \
  --weights output/runs/mujoco/train_smoke_4e640/weights/best.pt \
  --image output/datasets/mujoco/yolo/segment/images/val/000000010.png --threads 4
```

| smoke 모델 | SHA-256 |
| --- | --- |
| `best.pt` | `d4b1d8fb0c4c73cd0499543027761b18f4d54f44a3da18f7cdae4120c3858997` |
| `best.onnx` | `5b8df3fd6eaad961820277b3bef6932d0c99bf67910b74d48c3716eb5814de1b` |

## 기본 0.25 문턱의 C++ ROS와 GT 평가

기존 test 10프레임 전체, ID `0,1,14,15,20,21,54,55,82,83`을 2 fps bag으로 만들었다. RGB·미터 깊이·CameraInfo·해당 시각 TF를 프레임마다 기록해 총 40개 메시지다. ROS 2 Humble, 기존에 빌드한 `pbl_replay`, 설치된 yolo_ros와 vendor ORT CPU 1.28.0을 사용했다. 이 절의 학습·replay는 기존 학습 도구와 검사기 빌드를 사용했다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
source /opt/ros/humble/setup.bash
source /home/jelly/workspace/avsim-assignment/ros2_ws/install/setup.bash
source output/colcon/install/setup.bash
export PYTHONPATH="$PWD/src/robot1${PYTHONPATH:+:$PYTHONPATH}"
/usr/bin/python3 -m robot1.replay bag --data output/datasets/mujoco/qa100 \
  --out output/runs/mujoco/replay_test10 --limit 10 --split test
/usr/bin/python3 -m robot1.replay config \
  --model output/runs/mujoco/train_smoke_4e640/weights/best.onnx \
  --out output/runs/mujoco/replay_production.yaml --threshold 0.25
ROS_DOMAIN_ID=88 ROS_LOCALHOST_ONLY=1 ROS_LOG_DIR="$PWD/output/runs/mujoco/ros_log" \
  ros2 run pbl_replay check_replay output/runs/mujoco/replay_test10 \
  output/runs/mujoco/replay_production.yaml output/runs/mujoco/ros_production_receipts.yaml
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.compare_ros \
  --weights output/runs/mujoco/train_smoke_4e640/weights/best.pt \
  --bag output/runs/mujoco/replay_test10 --receipts output/runs/mujoco/ros_production_receipts.yaml \
  --images output/datasets/mujoco/yolo/segment/images/test \
  --config output/runs/mujoco/replay_production.yaml --out output/runs/mujoco/comparison_production.json
/usr/bin/python3 -m robot1.score_centers \
  --data output/datasets/mujoco/qa100 --bag output/runs/mujoco/replay_test10 \
  --receipts output/runs/mujoco/ros_production_receipts.yaml --config output/runs/mujoco/replay_production.yaml \
  --profile src/pbl_perception/config/source_stl_dimensions.yaml \
  --out output/runs/mujoco/gt_centers_production.json
```

| smoke 실행 검증 | 실제 결과 |
| --- | --- |
| 기본 confidence / NMS IoU | 0.25 / 0.45 |
| 수신 DetectionArray / PT 예측 / C++ 예측 | 10 / 4 / 4 |
| 같은 클래스·box IoU ≥ 0.5의 PT–C++ 대응 | 4 |
| C++ 비어 있지 않은 마스크 | 4, 모두 원본 720×1280 격자에서 양의 raster 면적 |
| C++ 최소 confidence | 0.304155 |
| 대응 PT–C++ 평균 box / 윤곽 mask IoU | 0.9999842422 / 0.9224587268 |
| 최대 confidence 차 | 0.00000358953 |
| GT 54개와 같은 클래스·mask IoU ≥ 0.5 대응 | 0 |
| 유효 예측 중심 / GT 전체 대비 유효 중심 | 0 / 0/54 |
| 조건부 중심 오차 | 유효 GT 대응 0개이므로 평균·중앙값·p95·최대 모두 null |

네 예측의 중심은 높이 규격 불일치 2개, 불완전·불일치 윤곽 1개, 윤곽 규격 불일치 1개로 거절됐다. **이 smoke 모델로 예측 중심 정확도를 주장할 수 없다.** PT–C++ IoU는 엔진 사이의 일치도이며 정답에 대한 정확도와 별도다. 낮은 문턱 진단은 기본 0.25에서 마스크가 없을 경우에만 첫 test 3장·0.05로 실행하도록 미리 정했으며, 실제로 네 마스크가 나와 실행하지 않았다.

GT 중심 평가는 실제 C++ `DetectionArray` 영수증과 replay bag의 depth/K/TF, 미실측 source-STL 치수 프로필로 중심 추정 함수를 실행한 **오프라인 평가**다. GT mask·ID·중심·yaw는 fitting 입력에 넣지 않고, fitting 후 일대일 same-class mask IoU≥0.5 연결과 오차 계산에만 사용했다. 치수 프로필 SHA-256은 `dc5fbb24d3133d42039cfacab3a5eb18ed9ce7ad97465fda0d0ede39c5fe3c58`이다.

C++ 노드 검사는 같은 프로세스의 ROS publisher/subscriber와 shared executor에서 실행했다. sandbox의 interface·UDP socket 제한 경고가 기록됐으므로 별도 프로세스 간 DDS 통신은 미검증이다. 실물 카메라·실측 보정·실물 중심 성능·로봇 동작·안전성도 검증하지 않았다. 대량 생성은 이 학습 실행에 포함하지 않았다.

smoke 증거는 `learning-experiment.json`, `train_smoke_4e640.log`, `train_smoke_4e640/weights/best.parity.json`, `smoke_{val,test}640.json`, `ros_production.log`, `ros_production_receipts.yaml`, `ros_masks_production.json`, `comparison_production.json`, `gt_centers_production.json`이며 모두 `output/runs/mujoco/`에 보존한다. 이전 CPU manifest·pilot/nominal 모델의 기록한 해시도 변경 없음을 확인했다.

## 고정 16 epoch 추가 검증

smoke 증거를 보존한 채, 처리량 측정 중단 후 재개 신호를 받아 같은 train 80장·original val 10장으로 **고정 16 epoch 추가 학습**을 한 번 실행했다. 위 smoke best에서 가중치만 warm start한 별도 실행으로, 새 optimizer/schedule을 사용하며 출력은 `train_16e640`이다. 학습 CSV 경과 시간은 388.580초였다. 가중치는 original val로 선택하고 confidence/NMS 0.25/0.45를 유지했다. 실행 설정과 이전 산출물 보호 해시는 `learning16-experiment.json`에 기록했다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning train \
  --model output/runs/mujoco/train_smoke_4e640/weights/best.pt \
  --data output/datasets/mujoco/yolo/segment/data.yaml --out output/runs/mujoco/train_16e640 \
  --epochs 16 --batch 8 --imgsz 640 --device cpu --threads 4 --seed 20261202
```

새 독립 seed `20261203`의 이미지·예측을 읽기 전에 original-val `best.pt`의 SHA와 선택 시각을 `weights-selected-16e640.json`에 기록했다. 이후 QA 완료 신호와 이 고정 가중치를 확인한 뒤 최종 평가를 시작했다. `output/datasets/mujoco/final_eval_seed20261203/data`는 다른 물리 장면 100개·외관 1개로 생성해 QA와 export를 통과한 별도 데이터다. 정상 `test` split의 ID `2,5,12,52,83,86,94,99` 8개 독립 장면·43개 GT가 13종을 모두 포함한다. seed 선택은 GT class/scene key로만 사전 확인했으며, 기존 warm start·원래 학습/선택 데이터와 물리 scene seed·정확한 layout 교집합은 모두 0이다. 근거는 해당 경로의 `split-audit.json`이며 fresh manifest SHA-256은 `05b30060243a0aa35ecbecf057f9554d838eb7b4ff23832b2caa05f68bd62d9e`다. 최종 모델 입력은 정상 test 8장으로 고정했다.

고정 가중치를 다시 동일한 정적 640×640 FP32 ONNX 계약으로 export하고 실제 original val `000000010.png`에서 원시 출력·메타데이터·유한값 검사를 통과했다. 허용 오차는 앞 절과 같고 최대 절대오차는 head 0.000335693359375, prototype 0.00000953674316이다.

| 최종 고정 모델 | SHA-256 |
| --- | --- |
| `train_16e640/weights/best.pt` | `fd1ac0312331895a31b5b2cca824d66348addc2cf449ab718c6c9cead0a81bb4` |
| `train_16e640/weights/best.onnx` | `912c0d2830629d0da4f177dd892457715cf053bf89aed979c31b9bf3e295ef61` |

다음은 고정 모델의 `rect=False`, batch 1, 640×640 평가다. AP confidence floor 0.001, NMS IoU 0.7이며 실제 ROS operating point와 구분한다.

| 고정 16 epoch 모델 | 이미지 / GT | box mAP50 | mask mAP50 | box mAP50–95 | mask mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| original val | 10 / 48 | 0.213816 | 0.220593 | 0.111808 | 0.104041 |
| 새 독립 13종 test | 8 / 43 | 0.161293 | 0.165997 | 0.070101 | 0.077388 |

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning export \
  --weights output/runs/mujoco/train_16e640/weights/best.pt \
  --image output/datasets/mujoco/yolo/segment/images/val/000000010.png --threads 4
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning evaluate \
  --weights output/runs/mujoco/train_16e640/weights/best.pt \
  --data output/datasets/mujoco/final_eval_seed20261203/yolo/segment/data.yaml \
  --out output/runs/mujoco/final_eval_seed20261203/test640.json --threads 4
```

original val의 정사각 재평가는 앞 절과 같은 `.val(..., split="val", imgsz=640, rect=False, batch=1, conf=.001, iou=.7)` 호출로 `continued_val640.json`에 저장했다. 이 평가는 선택 후의 보고용이며 고정 가중치를 바꾸지 않았다.

## 독립 test의 최종 C++·GT 결과

위 고정 모델과 confidence/NMS 0.25/0.45로 독립 test 8장을 모두 replay했다. 같은 프로세스의 실제 C++ 노드에서 DetectionArray 8개를 수신했다. 입력은 프레임별 RGB·깊이·CameraInfo·TF, 총 32개 bag 메시지다.

| 최종 operating point 검증 | 결과 |
| --- | --- |
| PT / C++ 예측 수 | 36 / 36 |
| 동일 클래스·box IoU ≥ 0.5의 PT–C++ 대응 | 36 |
| C++ 비어 있지 않은 원본 격자 마스크 | 36, 최소 면적 3036px |
| C++ 최소 confidence | 0.253670 |
| 대응 PT–C++ 평균 box / 윤곽 mask IoU | 0.9999863000 / 0.9279183844 |
| 최대 confidence 차 | 0.00000386379 |
| 같은 클래스·GT mask IoU ≥ 0.5 대응 | 4 / GT 43 |
| 형상 fitting의 valid 출력 | 5 / 예측 36; 이 중 GT 연결은 4 |
| GT 연결과 valid를 모두 통과한 중심 coverage | **4/43 = 9.3023%** |
| 해당 4개의 중심 오차 | 평균 0.12725mm, 중앙값 0.11311mm, p95 0.23472mm, 최대 0.25500mm |

GT에 연결된 네 중심은 B6 2개, B4 1개, C3 1개다. 나머지 GT 39개는 연결되지 않았고 예측 32개가 미대응이었다. 예측 fitting 거절은 높이 규격 불일치 30개, 불완전·불일치 윤곽 1개였다. **13종을 포함한 독립 평가에서도 전체 GT 대비 유효 중심 coverage는 낮다.** 위 작은 네 대응에 한정한 이상적 합성 중심 오차는 13종 전체나 실물 정확도를 대표하지 않는다. 최종 결과를 본 뒤 추가 학습이나 문턱 조정은 하지 않았다. 기본 문턱에서 마스크가 나와 낮은 문턱 진단도 실행하지 않았다.

앞 절의 ROS setup을 source한 셸에서 다음 명령을 실행했다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1${PYTHONPATH:+:$PYTHONPATH}"
/usr/bin/python3 -m robot1.replay bag --data output/datasets/mujoco/final_eval_seed20261203/data \
  --out output/runs/mujoco/final_eval_seed20261203/replay_test8 --limit 8 --split test
/usr/bin/python3 -m robot1.replay config --model output/runs/mujoco/train_16e640/weights/best.onnx \
  --out output/runs/mujoco/final_eval_seed20261203/replay.yaml --threshold 0.25
ROS_DOMAIN_ID=88 ROS_LOCALHOST_ONLY=1 \
ROS_LOG_DIR="$PWD/output/runs/mujoco/final_eval_seed20261203/ros_log" \
  ros2 run pbl_replay check_replay output/runs/mujoco/final_eval_seed20261203/replay_test8 \
  output/runs/mujoco/final_eval_seed20261203/replay.yaml \
  output/runs/mujoco/final_eval_seed20261203/ros_receipts.yaml
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.compare_ros --weights output/runs/mujoco/train_16e640/weights/best.pt \
  --bag output/runs/mujoco/final_eval_seed20261203/replay_test8 \
  --receipts output/runs/mujoco/final_eval_seed20261203/ros_receipts.yaml \
  --images output/datasets/mujoco/final_eval_seed20261203/yolo/segment/images/test \
  --config output/runs/mujoco/final_eval_seed20261203/replay.yaml \
  --out output/runs/mujoco/final_eval_seed20261203/comparison.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /usr/bin/python3 -m robot1.score_centers \
  --data output/datasets/mujoco/final_eval_seed20261203/data \
  --bag output/runs/mujoco/final_eval_seed20261203/replay_test8 \
  --receipts output/runs/mujoco/final_eval_seed20261203/ros_receipts.yaml \
  --config output/runs/mujoco/final_eval_seed20261203/replay.yaml \
  --profile src/pbl_perception/config/source_stl_dimensions.yaml \
  --out output/runs/mujoco/final_eval_seed20261203/gt_centers.json
```

최종 근거는 `output/runs/mujoco/final_eval_seed20261203/`의 `experiment.json`, `test640.json`, `ros_replay.log`, `ros_receipts.yaml`, `ros_masks.json`, `comparison.json`, `gt_centers.json`, `gt_per_class.json`, `verification.json`에 있다. 클래스별 GT 수는 B1의 1개부터 C1의 6개까지로 작은 표본이다. 이 결과도 이상적 합성 깊이·미실측 보정/치수·오프라인 중심 scoring을 사용했으며, 별도 프로세스 DDS·실물 카메라·로봇 성능/안전성은 미검증이다.

단계별 근거와 현재 완료 상태의 색인은 `output/runs/mujoco/learning-verification.json`이다. `smoke-verification.json`은 추가 학습 전 시점의 원본 스냅샷으로 보존했다.


## Label 15종 full-RGB 데이터셋 구축

이 절은 2026-12-12 17:01까지의 최초 prototype 기록이다. 이후 COCO 없는 YOLO26 자체 사전학습은 아래 추가 절과 시행착오의 후속 기록에서 구분한다.


이번 단계의 질문은 형상 모델이 물체를 놓쳐도 별도의 Label 모델이 원본 RGB에서 스티커를 찾을 수 있는지, 그리고 합성 영상과 실물 영상의 차이를 학습 전에 드러낼 수 있는지다. 기존 N/H/F 모델은 물체 crop마다 스티커의 의미를 바로 예측했다. 새 데이터 계약은 스티커 디자인 15종을 검출·연결 단계까지 유지하고, Robot Decision에서만 Normal/Heavy/Fragile로 바꾼다. 미검출과 낮은 confidence는 UNKNOWN을 유지한다. 두 모델의 입력 의존성을 없애기 위해 Label은 형상 bbox crop을 입력으로 쓰지 않는다.

```mermaid
flowchart LR
  RGB[원본 전체 RGB] --> Shape[Shape B/C/H segmentation]
  RGB --> Label[Label 15종 detection]
  Shape --> Association[Object Association]
  Label --> Association
  Association --> Decision[Robot Decision: N/H/F 또는 UNKNOWN]
```

새 Label schema는 `robot1-label15-full-rgb-v1`이다. 클래스 순서는 `label_N1..N5`, `label_H1..H5`, `label_F1..F5`이며 ID0~14를 사용한다. 형상의 육각기둥 asset H1~H3와 이름·의미·ID를 공유하지 않는다. 새로운 `label_current`와 `output/runs/label`을 사용하고 기존 shape/handling source, prepared, best.pt 링크와 가중치는 보존했다. Label 완료 가중치는 아직 없다.

### 원본과 합성 정답의 관계

기존 MuJoCo 4.0.1의 STL 로딩, stable-pose/settling, 작업대, 흑·백 물체 재질, 조명과 RGB-D 샤드 저장을 재사용했다. 새로운 시뮬레이터는 만들지 않았다. PDF의 첫 인쇄본15종을 물리 좌표로 추출해 512×512 텍스처와 원본 PDF·추출 PNG SHA를 저장했다. [원본 텍스처 대조표](../runs/label/dataset-build/original-textures.png)에서 클래스와 디자인을 확인했다. MuJoCo의 mesh/texture 설정은 [4.0.1 XML reference](https://mujoco.readthedocs.io/en/4.0.1/XMLreference.html#asset-mesh)를 기준으로 실제 설치 버전에서 컴파일했다.

스티커는35×35mm 종이 표면 mesh로 렌더링한다. 평면에서는 STL 면 내부에 회전한 정사각형 전체가 들어가는지 검사하고, 원기둥 측면에서는 실제 STL 단면 둘레를 따라35mm 폭으로 감싼다. 클래스는 물체 asset과 독립적으로 뽑는다. 부착 위치·회전·면, 원래 상부/바닥/측면, camera 거리0.52~0.78m와 기울기0~32도, 물체 재질·조명·노출을 변형한다. 바닥 관찰은 물체의 stable-pose 반전을 이용하며 작업대를 투과해서 관찰하지 않는다. 재질·광원은 측정된 반사율·lux·색온도로 간주하지 않는다.

비충돌·질량0인 스티커 geom의 가시 segmentation을 읽어 스티커 자체 bbox를 만든다. 스티커 geom도 소유 물체의 instance mask에 합쳐 물체 마스크에 구멍이 생기지 않게 했다. 기존 top-plane RGB composite는 이 모드에서 끈다. bbox는 보이는 스티커 픽셀의 tight xyxy이고 끝점은 exclusive다. 완전히 보이지 않는 스티커는 주석하지 않는다. 가시 픽셀32 미만, 짧은 변5px 미만, 투영 면적 대비 가시 비율35% 미만은 프레임 전체를 보류한다. 부분 가림의 정답 일부만 누락한 채 전체 RGB를 학습에 넣지 않는다. 빈 작업대·미부착 물체·완전히 숨겨진 스티커 장면은 관측 RGB의 음성으로 남긴다.

### 실물 검토와 분할

기존 real/handling 7세션929장에는 15종 정답과 실측 내부 파라미터가 없었다. 검사대 한 세션의 원본 1·151·300번을 직접 열어 PDF15종과 비교하고, 전체 프레임에서 보이는9개를 주석했다. 세부 클래스는 H1/H2/H3/H4/F1/F3/F5의7종이다. 이는 AI 시각 검토이며 human_verified=false다. 나머지297장은 보류했고 pseudo label 모델로 자동 확정하지 않았다. 크기별 shape asset은 확인되지 않아 null로 남겼다.

새 실물 수집은 기존 ROS RGB 수집기를 재사용하고 label 목적·camera profile·view role·acquisition group을 기록하도록 확장했다. 실제 이미지와 profile 해상도가 다르면 저장을 거절한다. 주석기는 전체 프레임의 모든 스티커·정확한15종 ID·bbox를 확인해야 complete가 되며, 명시적 confirmed_empty와 held를 구분한다. 이번에 신규 카메라 촬영과 수동 GUI 조작은 실행하지 않았다.

합성은 master seed+scene 그룹, 실물은 session과 공통 acquisition group을 기준으로 분할한다. 같은 작업대 배치를 세션만 바꿔 촬영한 경우에도 그룹을 공유한다. 모든 이미지의 출처·클래스·shape(확인될 때)·camera/촬영조건·split·scene/session·원본/주석 SHA를 보존한다. 같은 그룹·session 또는 같은 decoded RGB가 서로 다른 split에 나오면 병합을 거절한다. 혼합 비율은 기본 null이며 확정 자료 전체를 사용한다. 목표 train 실물 비율은 그룹 단위 subsampling으로 바꿀 수 있고, 이미지를 복제해 맞추지 않는다. 실제 달성 비율을 따로 기록한다.

### 최초 v7 prototype 생성·통합 결과

최초 v7 prototype의 data.yaml과 전수 검사는 [label_current](../../output/datasets/prepared/label15-combined-v7/data.yaml), [quality.yaml](../../output/datasets/prepared/label15-combined-v7/quality.yaml)에 있다. native 원본120장·60scene에서 완결 주석110장을 얻었고10장은 가림/작은 스티커 정책으로 보류했다. 합성 source의 train82/val18/test10은 보존한다. 최종 혼합 test를 독립 실물로 한정하기 위해 합성 test10장은 source에 남기고 혼합본에는 포함하지 않았다.

| 최종 split | Simulation 이미지/스티커 | Real 이미지/스티커 | 합계 이미지/스티커 |
|---|---:|---:|---:|
| Train | 82 / 32 | 3 / 9 | 85 / 41 |
| Validation | 18 / 17 | 0 / 0 | 18 / 17 |
| Test | 0 / 0 | 0 / 0 | 0 / 0 |
| 합계 | 100 / 49 | 3 / 9 | 103 / 58 |

실물은 train 이미지의3.53%이며 이 비율을 권장값으로 확정하지 않았다. 동일 촬영 그룹의3장을 val/test에 복사하지 않았다. 현재 test는 미확보이고 val은 합성뿐이다. YOLO loader는 train85장/41개, val18장/17개를 그대로 읽고 실제 `[3,640,640]` 입력 tensor를 만들었다. source별 그룹·session 교차와 exact decoded RGB 중복은0이었다. 이는 존재하는 자료의 누출 검사 결과이며 독립 실물 test 확보를 대신하지 않는다.

[클래스 instance 분포](../../output/datasets/prepared/label15-combined-v7/class-balance.png)와 [분할별15종 CSV](../../output/datasets/prepared/label15-combined-v7/class-balance.csv)는 이미지 장수가 아닌 bbox instance를 센다. 합성 선택본49개는 N32.65%/H44.90%/F22.45%, 실물9개는 N0%/H66.67%/F33.33%다. 전체15종은 등장하지만 train에 label_N4가 없고 합성 val도5종이 없다. 실물은8종이 미확보다. 균형 목표인 개별6.67%·family33.33%는 아직 달성되지 않았다. 합성 수량으로 실물 부족분이 해결됐다고 표시하지 않는다.

### Sim-to-Real 차이와 다음 조정

QA는 같은 원본 해상도에서 이미지별 RGB/HSV histogram, grayscale 밝기·대비, Canny edge 비율, Laplacian sharpness, 스티커 bbox 크기를 계산한다. histogram은32bin으로 정규화하며 H는OpenCV0~179, RGB/S/V/밝기는0~255다. [출처별 영상 분포](../../output/datasets/prepared/label15-combined-v7/domain-comparison.png)와 quality.yaml의 분위수·histogram L1을 함께 읽는다. 이 값은 인식 AP가 아니다. 실물3장은 한 촬영 그룹이므로 카메라 환경 전체의 분포로 일반화하지 않는다.

현재 합성 train82장은 실물3장보다 밝고 선명하다. 아래는 전체 RGB의 이미지별 측정값 median이다. 밝기는8bit gray code이며 lux 측정이 아니다. bbox는 해당 split의 모든 스티커 instance를 센다.

| 지표 | Simulation train | Real train |
|---|---:|---:|
| 이미지 수 | 82 | 3 |
| 평균 grayscale 밝기의 median | 143.11 | 99.16 |
| grayscale 표준편차(대비) median | 78.25 | 74.54 |
| Laplacian 분산(선명도) median | 4345.08 | 997.70 |
| 스티커 짧은 변 median, imgsz640 환산 | 35px (32개) | 38px (9개) |

합성 train에는 짧은 변6px의 작은 스티커도 있다. 읽을 수 있는15종 패턴의 최소 크기를 실물로 확인한 뒤 현재5px 하한을 다시 정해야 한다. source별 RGB/HSV·밝기 histogram L1도 남겼다(밝기0.89968, 범위0~2). 통계상 차이가 남아 있어 대량 생성을 진행하지 않았다. 다음 비교는 같은 검사대 시야·가시 물체 배치·camera K를 맞춘 뒤 노출과 optical blur를 조절하는 것이다. 일반 작업대 시야와 작은 회전 검사대 시야의 차이가 밝기·edge 통계에도 섞여 있으므로 train 증강만 강하게 해서 해결됐다고 주장하지 않는다.

train 전용 초기 기하/색 증강은 설정 한 원본 `config/label_dataset.yaml`에 모았다. 회전±15도·이동±5%·scale±20%·perspective0.0002·HSV(.005/.15/.20)를 보수적인 비교 시작값으로 두며 최적값으로 검증하지 않았다. horizontal/vertical flip, mosaic, mixup, cutmix, copy-paste는0이고 optional Albumentations가 설치돼도 추가 필터가 생기지 않게 []를 명시한다. 합성의 조명·센서 noise·Gaussian blur는 렌더링 조건이며 train augmentation과 구분한다. 추가 motion blur·강한 WB/노이즈는 아직 켜지 않았다. 실제 영상 분포와 클래스 가독성을 확인한 뒤 범위를 결정한다.

### 구현·검증 범위와 다음 단계

기존 generator와 renderer에 opt-in 모드를 넣고, `label_data.py` 운영 명령을 `learning_label.py dataset`과 ROS 패키지 console entry로 연결했다. `generate`, `export-sim`, `init-real`, `annotate-real`, `export-real`, `merge`, `qa`, `approve`를 제공한다. 원본·prepared를 덮어쓰지 않고 새 dataset snapshot을 만든다. 기존 shape/handling 수집·학습·완료 가중치는 그대로 보존한다. 설치 자원은 기존 package resource 경로로 찾는다.

파일 추론과 preview의 새15종 경로는 Label 모델에 원본 전체 RGB를 한 번 넣고, 형상 결과가0개여도 Label 결과를 보존하도록 연결했다. 이후 mask 소속으로 객체에 연결하고15종 ID를 유지한다. `decision_label`에서만 N/H/F 의미로 변환하며 미검출·낮은 신뢰도는 UNKNOWN이다. 기존3종 checkpoint는 명시적 호환 경로로 읽고 기존 `--label-only` 물체 ROI 진단도 보존한다. 학습된15종 가중치가 없으므로 새15종 모델의 실제 추론 정확도·지연·실시간 ROS 성능은 미검증이다. 두 모델 입력의 독립성과 GPU의 실제 동시 실행 성능은 구분한다.

검사 과정에서는 XML texture 속성·C1의35mm 면 적합성·숨겨진 geom group·isolated silhouette의 스티커 픽셀 누락·원통 shell 방향·PNG UV 방향을 순서대로 수정했다. 이전 생성본과 실패 로그는 보존하고 최종 링크는v7만 선택했다. 특히 N4의 sample9를 역투영해 원본과 비교한 NCC는0.805, 상하반전 비교는0.330이었다. 이는 해당 텍스처 방향 확인이며 모델 정확도가 아니다. 최종 contact sheet9장의103프레임과 실물3원본을 검토했다. sample45의 흰H3 끝면에는 checker/stripe 모양의 렌더링 패턴이 남아 원인을 확인해야 한다. 해당 물체의 옆면 스티커는 depth상 보이지 않아 이 패턴을 미주석 스티커로 단정하지 않았다. [시각 검토와 미해결 항목](../runs/label/dataset-build/visual-review.yaml)에 관측과 추정을 구분했다.

협조 관리자 사전 검토 후 구현하고 비판 관리자에게 수정본·v7 실제 픽셀·출처·loader를 읽기 검토받았다. wrapped mesh 전체 winding, 설치 자원 경로, source annotation 재검사, QA/export SHA 결합과 camera 격자·legacy checkpoint 호환 지적을 반영했다. 최종 읽기 검토에서 추가 차단 결함은 없었다. `--real-fraction 0.5` 임시 운영 실행은 전체 그룹을 보존해 실제42.86%를 달성했고, 다른 split에 같은 session을 넣는 병합·미검토121장 생성·준비 전 학습 gate는 거절했다. 검사 입력/사본은 작업용 /tmp에서만 사용했다. source 실행기의 label 수집 `--check`와 기존3종 모델 파일 추론도 확인했다. 새 ROS console entry는 설정했지만 colcon 재빌드·새 카메라 촬영·실시간15종 인식은 실행하지 않았다.

`learning_label.py --dry-run device=cpu workers=0`은 공통 준비 엔진에서 로컬 YOLO11n detect 초기 구조·호환 가중치 전달·15종 데이터 설정까지 확인했다. 15종 출력층 학습·새 checkpoint·ONNX·ROS perception 메시지 변경·로봇 제어는 실행하지 않았다. 기존3종 모델을15종 완료 모델로 재명명하지 않았다.

대량 생성과 실제 학습은 false gate를 유지한다. 실제 camera K/왜곡 모델·serial/mode, train label_N4를 포함한 클래스 분포,15종 실물 촬영과 독립 val/test, source 간 장면·밝기·sharpness 차이를 보완한 뒤 contact sheet/near-duplicate 후보/loader를 검토한다. QA는 해당 export SHA에 연결되며 자료가 바뀌면 재검사한다. `approve`는 부족한 자료를 승인하지 않고 실제 학습도 호출하지 않는다. [복사 실행 절차](../../데이터셋_and_yolo_train.md#4-label-15종-full-rgb-데이터셋)와 [원시 실행 로그](../runs/label/dataset-build/)로 이어간다.

## Label YOLO26 자체 사전학습

2026-12-12 후속 요청에 따라 추가 합성 데이터를 생성하고 검토된 실물과 병합해 공동 사전학습을 진행했다. 최근 Shape train10/11/12는 공식 COCO `yolo26n-seg.pt`에서 시작했다. [train11 receipt](../runs/mujoco/train-11/training.yaml)의 초기 파일·SHA와 `pretrained:true`가 근거다. 이번 Label은 **YOLO26n detection YAML의 무작위 초기화**이며 COCO·Shape·legacy handling `.pt`를 초기화 또는 teacher로 불러오지 않는다. 여기서 자체 사전학습은 프로젝트15종 정답으로 처음부터 학습해 후속 미세조정에 사용할 프로젝트 가중치를 만드는 과정이다.

### 추가 합성과 통합 입력

기존 MuJoCo·STL·settling·불변 shard 경로를 재사용했다. 새 master seed2026121201,300개 scene의 외관2개씩으로600장을 생성했다. [raw collection](../datasets/mujoco/label15-pretrain-20261212/)은 공칭/example K 기반 연구 수집으로 기록했다. 같은 scene의 두 외관은 같은 split에 둔다. 작은 bbox/심한 가림으로 주석을 완결할 수 없는86장은 전체 프레임을 보류하고514장을 export했다. 합성 source test41장은 별도로 보존하고 최종 test는 독립 실물만 사용하는 정책을 유지했다.

| 통합 split | Simulation 이미지/스티커 | Real 이미지/스티커 | 합계 이미지/스티커 |
|---|---:|---:|---:|
| Train | 420 / 709 | 3 / 9 | 423 / 718 |
| Validation | 53 / 96 | 0 / 0 | 53 / 96 |
| Test | 0 / 0 | 0 / 0 | 0 / 0 |
| 합계 | 473 / 805 | 3 / 9 | 476 / 814 |

[새 통합 data.yaml](../datasets/prepared/label15-pretrain-combined/data.yaml)과 [QA](../datasets/prepared/label15-pretrain-combined/quality.yaml)를 `label_current`로 선택했다. 합성 train과 val에15종이 모두 존재하며, train의 클래스별 instance 수는30~56개다. 실물은 같은 촬영 그룹의3장·9개·7종으로 train 이미지의0.71%다. 실물 부족분이나 실물 class imbalance가 합성으로 해소됐다고 해석하지 않는다. 전체 그룹·session 교차, 정확 RGB 중복과 근접 중복 후보는 모두0이다. YOLO loader는 train423장/718개·val53장/96개를 그대로 읽고 `[3,640,640]` tensor를 생성했다. Test는 없는 상태를 명시했다.

[분포 그림](../datasets/prepared/label15-pretrain-combined/class-balance.png)과 [instance CSV](../datasets/prepared/label15-pretrain-combined/class-balance.csv), contact sheet10장의120프레임을 검토했다. source texture와 실제 bbox의 대응, 평면/원통의 투영, 부분 가림, 무스티커·빈 작업대,15종 prefix와 실물3장을 확인했다. 이는 sample 시각 검토이며476장 전체의 수동 정답 검수를 뜻하지 않는다. 기존 v7·pilot40·모든 실물 원본은 보존했다. v7의 renderer artifact와 pilot의 중복 seed 때문에 두 원본은 이번 입력에 추가하지 않았다.

### Shape 개선의 재사용과 남은 영상 차이

Shape의 광학 증강 구현을 detection trainer에서도 그대로 사용한다. train에만 Photometric oneof를 확률0.7로 설치하고 gamma0.7–1.4,대비0.8–1.2,완만한 암부 투과율0.55–0.85 중 하나를 적용한다. HSV(.005/.20/.25),회전±10도·이동±5%·scale±20%를 사용하며 flip·mosaic·mixup·cutmix·copy-paste는0이다. YOLO26의 `reg_max=1`에 맞춰 dfl=0으로 설정했다. Validation에는 train의 무작위 증강을 넣지 않는다.

동일 sample45의 camera·geometry·seed를 고정한 [5조건 렌더 비교](../runs/label/sim-real/shadow-comparison.png)에서 흰H3의 checker는 얇은 paper 그림자만 꺼도 남고, ambient를 그림자 없는 fill 광원으로 옮기면 사라졌다. Label opt-in 설정에서 이 조치를 적용해 물체 그림자를 유지했다. 노출 범위0.62–0.82와 optical blur sigma0.35–0.85px도 새 수집에 기록했다. 스티커 bbox는64가시픽셀·짧은 변8px·가시율35% 이상을 요구한다.

| 이미지별 측정값의 median | 최초 v7 합성 train | 새 합성 train | 실물 train |
|---|---:|---:|---:|
| Grayscale 밝기 | 143.11 | 105.21 | 99.16 |
| Grayscale 표준편차 | 78.25 | 51.71 | 74.54 |
| Laplacian 분산 | 4345.08 | 319.19 | 997.70 |
| 스티커 짧은 변,640 입력 환산 | 35px | 33px | 38px |

밝기 median 차이는43.95→6.05로 줄었지만 새 합성의 대비와 sharpness는 실물보다 낮다. 렌더 artifact 제거와 blur·노출 변경을 함께 적용했으므로 각 변경의 효과를 분리한 수치로 해석하지 않는다. 실제 검사대와 합성 공급판의 구도도 달라 [RGB/HSV·밝기 분포 비교](../datasets/prepared/label15-pretrain-combined/domain-comparison.png)를 계속 확인해야 한다. 실물3장으로 장치 전체의 영상 특성을 확정하지 않았다.

### 초기화·운영 confidence·실행 범위

`learning_label.py`의 기본값은 `initialization_mode=scratch`, `initial_model=null`, `pretrained=False`, `distill_model=null`, `initial_architecture=yolo26n.yaml`이다. 이 분기는 완료 `.pt` 자동 선택과 특징 전달을 거치지 않는다. [실제 입력 dry-run](../runs/label/sim-real/pretrain-dry-run.log)은 `coco_weights_loaded:false`, transferred tensors0, random architecture, auto_update_bestfalse를 기록했다. 실측 K·독립 실물 val/test가 없는 상태에서는 `--experimental`만 사용하며 production quality flag는 false로 유지한다. 실험 모델은 자동 best 게시·자동 모델 선택에서 제외한다.

첫 실행은 GPU가 노출되지 않아 CPU·batch4·nbs16·imgsz640·최대20epoch·patience0으로 시작했다. [pretrain.log](../runs/label/sim-real/pretrain.log)는12epoch 저장 후13번째 도중SIGTERM으로 끝났다. 종료 신호의 원인은 확인되지 않았다. 중단 가중치·CSV·receipt를 보존했고 완료 상태로 바꾸지 않았다. 첫 실행의 명시thread 설정을 상류CPU 선택이 덮는 문제는 준비 callback에서 재적용하고 실효값을 기록하도록 고쳤다. 상류가 만든 새 loader cache만 학습 종료 시 정리해 불변 입력 inventory를 유지한다.

실제 Shape·Label 검출 confidence는0.7 이상으로 고정하며 파일/preview/ROI/replay와 고정 운영점 평가에서 하한을 검사한다. AP 곡선 평가의 후보 floor .001과 구분한다. 낮은 confidence·미검출은 UNKNOWN이다.

### 기존 실물929장의 재검토와286장 확대

사용자가 약500장 수집한 실물이 있는데 왜3장만 사용했는지 지적했다. 원본은7세션929장으로 실제 존재했다(2+2+2+300+23+300+300). 마지막031611 세션만15종 주석 worksheet가 있었고 complete3/held297의 보류 사유는 `not_reviewed`였다. **3장만 사용한 원인은 초기 prototype 검토분을 그대로 학습에 연결한 것이며 원본 수량 부족이나 혼합 비율 제한이 아니었다.**

이후 두300장 상부 검사대 세션의 모든 review page를 확인했다. 모델(conf0.7) 및 회전PDF template의 종류 예측에는 오분류·미검출이 많아 이를 정답으로 채택하지 않았다. HSV/edge bbox는 초안으로만 사용하고, 프레임별 전체RGB·확대 스티커·bbox·변한 배경을 원본15종과 대조했다. [원본 디자인 비교](../runs/label/sim-real/real-design-reference.png), [전체 프레임을 완결한 예](../runs/label/sim-real/real-completion-page-01.jpg), [배경F4 확대 검토](../runs/label/sim-real/real-extra-background-f4-review.jpg)가 근거다.

검사대3개 외에도 배경에 놓인F4와 화면 끝에 잘린H4를 주석했다. 종류를 식별할 수 있는 부분 스티커는 가시 영역의 bbox로 표시했다. 025213의52번처럼 추가 배경 스티커가 케이블에 가려 종류를 확정하지 못하면 프레임 전체를 보류했다. 208~220번도 화면 끝에 매우 작은 붉은 조각이 남아3개 검사대만 주석한 채 편입하지 않았다. 손·전환 중의 물체, bbox가 글자/테두리를 자른 프레임과 주석이 미완결인 나머지 자료는 보존했다.

| 확정 real source | 원본 이미지 | 편입 이미지 | 스티커 instance |
|---|---:|---:|---:|
| capture-20261212-025213-795692 | 300 | 51 | 206 |
| capture-20261212-031611-647553 | 300 | 235 | 705 |
| 나머지5개 capture | 329 | 0 | 0 |
| 합계 | **929** | **286** | **911** |

실물 편입은3→286장,정답은9→911개로 증가했다. 미편입643장은 주석 미완결·미검토와 가림/읽기 불가를 구분하며 삭제하지 않았다. 기존3장 주석·bbox·PNG·export와 첫 학습 입력을 보존하고, 새 `label_annotations-expanded-20261212.yaml` 두 개로 누적 real export를 만들었다. AI 검토이며 사람 검수·독립 GT로 표시하지 않는다. [확정 수량·원본/주석 SHA·동결 메모 정정](../runs/label/sim-real/real-expansion.yaml)에 세부 근거가 있다. 동결된 초안 evidence의 과거 “025213 승인 없음” 문구는 이 최종 기록에서 당시 메모로 명시했다.

### 확대 통합본과 COCO 없는 프로젝트 가중치 사용

[확대 data.yaml](../datasets/prepared/label15-expanded-combined-20261212/data.yaml)을 현재 `label_current`로 선택했다. 기존 real3장 export는 새 누적 real286장으로 교체해 같은 원본을 중복 편입하지 않았다. 합성 source와 분할은 그대로 유지했다.

| 최종 split | Simulation 이미지/스티커 | Real 이미지/스티커 | 합계 이미지/스티커 |
|---|---:|---:|---:|
| Train | 420 / 709 | 286 / 911 | **706 / 1,620** |
| Validation | 53 / 96 | 0 / 0 | **53 / 96** |
| Test | 0 / 0 | 0 / 0 | 0 / 0 |
| 합계 | 473 / 805 | 286 / 911 | **759 / 1,716** |

[최신 QA](../datasets/prepared/label15-expanded-combined-20261212/quality.yaml)에서 group/session 교차·정확RGB 중복·근접 중복 후보는 모두0이다. Loader는 train706장/1,620개,val53장/96개와 `[3,640,640]` tensor를 확인했다. 실물은 train 이미지의40.51%로 실제 확보된 확정분 전체를 사용한 결과다. 고정 권장 혼합 비율이 아니다. 실제 train 파일 수를 별도로 센 Shape8,711장과 혼동하지 않는다.

실물H/F10종은 각각H1=102,H2=109,H3=125,H4=105,H5=48,F1=147,F2=58,F3=65,F4=109,F5=43개다. **실물N1~N5는0개**이며 독립 real val/test와 실측camera K도 여전히 없다. [클래스 분포](../datasets/prepared/label15-expanded-combined-20261212/class-balance.png)·[영상 분포](../datasets/prepared/label15-expanded-combined-20261212/domain-comparison.png)를 유지하고 production training/bulk ready는 false로 둔다.

새 학습은 첫 프로젝트 자체 사전학습의 **best11epoch**를 명시 초기값으로 읽고 새 optimizer로8epoch를 실행한다. 첫 실행의 CSV12epoch와 선택best11epoch를 구분하며, 두 실행을 단일20epoch 연속 학습으로 합산하지 않는다. `pretrained=True`는 이 명시 프로젝트15종 checkpoint의 재사용이고 COCO 파일을 선택하는 의미가 아니다. [실제 dry-run](../runs/label/sim-real/expanded-dry-run.log)에 donor epoch·SHA·원래 불변 data/export SHA·중단 source 상태·COCO 없는 계보를 기록했다.

이 초기화는 명시 `--experimental`,Label15,YOLO26n,검증된 프로젝트 receipt,teacher=null일 때만 허용한다. 기존 production 완료검사·자동 선택·best 게시 계약은 유지한다. 첫 중단 run의 파일을 덮지 않고 별도 `pretrain-expanded-real` run을 사용한다. Simulation 자동 labeling의 복사 실행 순서는 [실행 안내4-1절](../../데이터셋_and_yolo_train.md#4-1-원본-texture와-simulation-자동-labeling)에 정리했다.

### 추가 학습 완료와 conf0.7 실제 결과

새8epoch는 정상 종료했다. [완료 receipt](../runs/label/pretrain-expanded-real/training.yaml)와 [CSV](../runs/label/pretrain-expanded-real/results.csv)에 head=Detect/nc15/reg_max1,실효CPU threads4,train 전용 Photometric,COCOFalse와 자동best게시false가 남았다. [새 best.pt](../runs/label/pretrain-expanded-real/weights/best.pt)의 SHA는 `9390463833579019d43ab72643700ee86486847712baadefc228c4b589fb361f`이며 최종화된 epoch=-1/optimizer=null을 실제 로드로 확인했다. 기존 donor SHA와13개 기존가중치·원본929/181PNG·texture15개는 유지됐다. 새 cache 정리 후 전체 dataset 원본/정답/hash 검사를 다시 통과했다.

| 같은 합성 validation53장·96개, 학습 CSV 기준 | 프로젝트 사전학습 best11epoch | 실물 확대 후 별도8epoch | 차이 |
|---|---:|---:|---:|
| bbox mAP50 | 0.41484 | 0.50764 | +9.28%p |
| bbox mAP50–95 | 0.22269 | 0.30764 | +8.50%p |

이는15종 Label의 합성 평가이며 Shape의3종 mask AP와 직접 비교하지 않는다. 추가 데이터와 계속된 학습을 함께 적용했으므로 실물 장수 증가 하나만의 효과로 분리하지 않는다. AP의 낮은 후보 floor와 실제 conf0.7 성능은 별도로 확인했다.

| 저장 모델의 conf0.7 고정 추론, 같은 val53장 전체 | best11epoch | 확대8epoch |
|---|---:|---:|
| 전체 예측 | 1 | 14 |
| 올바른 class·bbox IoU≥0.5 일대일 TP | 1 | 9 |
| FP / FN | 0 / 95 | 5 / 87 |
| Recall(TP/정답96개) | 1.04% | **9.38%** |
| 빈 영상7장 중 오탐 영상 | 0 | 0 |

conf0.7에서는 미검출이 여전히 많다. **초기 연구 모델이며 운영 준비가 완료된 것으로 보지 않는다.** 입력의 실물N5종·독립 real val/test와 학습량을 보완해야 한다. [고정 운영점 원시 결과](../runs/label/sim-real/expanded-operating-point.yaml)에 전체수량·매칭규칙·모델SHA를 저장했다.

예측 전에 정해 둔 합성val3장과 기존 real train3장에 두 모델을 같은 conf0.7로 실행했다. 합성3장에서는 두 모델 모두0검출인 실패가 남았다. [실물3장 비교 그림](../runs/label/sim-real/label-comparison-real.jpg)에서는0→5개 출력이 나타났지만9개 스티커 중4개는 놓쳤다. 이3장은 학습에 포함된 진단 영상으로 독립 실물 정확도가 아니다.

[원본 RGB 독립 입력 결과](../runs/label/sim-real/independent-full-rgb.png)와 [기록](../runs/label/sim-real/independent-full-rgb.yaml)에서는 Shape0개여도 Label2개(H2/H3)가 보존됐다. 실제 `learning.py predict` 파일 명령도 같은 결과로 종료했다. 이 결과는 저장 RGB의 오프라인 추론이며 실시간 카메라/ROS·동시GPU 처리나 로봇 운전 확인은 포함하지 않는다. 새 모델은 후보로만 보관하고 production best 링크는 만들지 않았다.
