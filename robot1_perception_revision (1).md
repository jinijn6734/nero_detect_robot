# Robot1 인식·파지 시스템 개선 설계서

- 기준일: 2026-12-05 (KST), 중간발표 피드백 반영
- 범위: NERO가 공급대의 물체를 식별·파지하여 검사대 투입 받침으로 이송하는 구간, 공급 D435i 보정, MuJoCo 합성 데이터 및 YOLO 학습.
- 상태: 설계 방향 합의 및 자료 검토 완료. 구현·학습·실물 보정·파지 성공은 아직 확인되지 않음.
- 기존 ROS2 Humble Workspace, NERO 제어 인터페이스 및 팀의 회전대/검사/인계 프로토콜을 유지한다. 기존 코드와 AGENTS.md를 우선 확인한다.

## 1. 발표에서 나온 문제 및 대응

| ID | 발표 지적 / 관찰 | 개선 방향 | 완료 근거 |
|---|---|---|---|
| F1 | 육각기둥이 옆으로 누우면 상부 RGB 외곽이 박스와 유사 | STL 안정 자세 생성, 13종 ID 불변, RGB-D 치수 및 자세 후보 검증 | 세움/눕힘/뒤집힘별 real recall 및 혼동행렬, 누운 물체 파지 후보 검증 |
| F2 | 합성 학습 모델로 실제 블록이 전혀 검출되지 않았다고 사용자 보고 | 모델/ONNX/ROS 진단 후 실제 작업대를 Real-to-Sim으로 재현, Domain Randomization 적용, synthetic 중심 학습 | 동일한 독립 실물 평가에서 기존/개선 모델 비교, 미검출 포함 |
| F3 | 카메라와 물체가 수직이 아닐 때 높이·중심 좌표 오차 | A: ChArUco/solvePnP + TF2, B: RANSAC 공급판 평면 추정, 3D 표면과 CAD를 이용한 중심·파지 자세 산출 | 독립 위치와 두 높이 이상에서 XY/Z 및 각도 오차, 실제 파지/이송 성공률 |

기존 방식을 폐기하지 않는다. 주 인식은 YOLO Instance Segmentation, 3D 추정은 yolo_ros의 기존 기능을 활용하고, 물리적 검증 및 파지 의사결정만 사용자 패키지에서 보강한다. HSV 및 깊이 기반 독립 검출은 보조 경로이며 별도 YOLO classification 모델은 현재 필수가 아니다. 실제 사진의 대량 라벨링은 피한다. 실물 데이터는 우선 환경 재현용과 독립 검증용으로만 사용하고, 합성 개선 후 성능이 부족할 경우에만 소량 fine-tuning을 추가한다.

## 2. 근거 및 반드시 해결할 데이터 정합성 문제

- `final_layout_v1.pdf` p.2: 공급판 상면 Z=10 mm, 공급 RGB 광학 중심 Z=635 mm, 공급판 390×230 mm, 물체 중심 허용 영역 280×120 mm, NERO 베이스 (-450, 120.7, 15) mm, 투입 받침 중심 (-142.9, 67.5, 130) mm. 모델값이며 설치 전 실측 필요. 카메라-공급판 높이차 625 mm는 RGB 기준 명목값이다.
- `cell_workflow 1.txt` §2~5: 상판 중심 원점, +X Panda 쪽, +Y 뒤쪽, +Z 위쪽. ROS는 m/rad. NERO의 물체 파지·바닥 관측·세워서 투입·퇴피 후 회전대 검사 및 인계. 요청 ID, 물체 ID, timestamp, frame_id, 보정 버전 및 완료 상태 유지.
- `IC-PBL_기말팀프로젝트.pdf` p.6~8: 박스 6종, 원통 4종, 육각기둥 3종. 취급 라벨 N/H/F와 형상·크기는 독립. 적재 시 원통과 육각기둥 세움 조건. 초기 공급 자세 허용 범위는 교수자 확인 필요. 누운 자세는 강건성 시험에 포함하되, 불안정/구르기/겹침은 실제 운용 조건에 맞게 제한한다.
- 제공 ZIP `IC-PBL_출력파일_물품.zip` 내부 `objects/*.stl` 13개를 이번 문서화 시 직접 읽어 정점 범위를 산출했다. **안내서 치수와 일부 STL 치수가 다르다.** STL 단위가 mm라는 가정 하에 비교하면 다음과 같다. STL 자체는 단위 정보를 포함하지 않는다.

| ID | 안내서 (mm; B=L×W×H, C=지름×H, H=대변×H) | 첨부 STL 정점 AABB X×Y×Z (mm 가정) |
|---|---|---|
| B1 | 70×45×40 | 70×45×40 |
| B2 | 110×65×45 | 80×42×45 |
| B3 | 130×90×55 | 72×58×55 |
| B4 | 160×95×70 | 66×66×70 |
| B5 | 210×100×45 | 76×56×45 |
| B6 | 85×85×110 | 60×60×110 |
| C1 | 50×80 | 50×50×80 |
| C2 | 75×60 | 64×64×60 |
| C3 | 90×110 | 72×72×110 |
| C4 | 100×45 | 80×80×45 |
| H1 | 60×70 | 52×60.044×70 |
| H2 | 85×50 | 62×71.591×50 |
| H3 | 100×90 | 69×79.674×90 |

H1~H3의 XY 볼록 외곽선에서 각 모서리의 법선으로 정점들을 투영하여 평행 대변 폭을 추가 산출했다. H1/H2/H3의 대변은 각각 52/62/69 mm(가정 단위), 최대 대각은 60.044/71.591/79.674 mm이다. 안내서와 비교하면 B1/C1을 제외한 11종이 불일치한다. AABB와 대변/대각의 차이를 유지한다. 제공 STL은 각 물체에서 min Z=0, XY 범위가 원점 대칭이다. STL 원점이 기하 중심이라고 가정하지 않는다. 실제 출력물의 치수를 캘리퍼로 확인하고, 현재 repo의 STL SHA 및 mesh scale과 대조한다. 안내서와 STL과 실물 중 무엇이 현재 미션 형상인지 확인하여 하나의 버전 관리된 catalog를 확정한다. 그 이전에는 실제 로봇으로 CAD 기반 파지 폭/자세를 확정하지 않는다. 현 repo의 파일이 다를 수 있으므로 첨부 ZIP 값으로 조용히 덮어쓰지 않는다.

## 3. Real-to-Sim 환경 및 데이터 생성

### 3.1 사진에서 확인한 특징

첨부 5장 `KakaoTalk_20261205_220843487*.webp` (2048×1153). 자료 위치 권장: `assets/reference/real_workcell_20261205/`. 청록색 공급판, 알루미늄 홈, 흑·백 출력물, 명암과 그림자, 긁힘 및 반사 얼룩, 주변 고정물. 같은 세 물체의 여러 시점 중심으로 촬영되어 독립적인 학습/평가 장면으로 세지 않는다. D435i 고정 시점 촬영 여부는 미확인. 물체 ID/실측 크기/조도/lux/렌즈 높이는 사진만으로 확정하지 않는다.

이번 문서화에서 실제 원본 파일을 대상으로 수동 선택한 21×21 px 정사각형 표본의 채널 중앙값을 구하고, 표본별 중앙값의 중앙값을 계산했다. 공급판 25개 RGB=(39,89,103) #275967, 백색 윗면 10개=(222,222,226) #DEDEE2, 흑색 윗면 5개=(41,43,51) #292B33. 앞선 대화의 근사 색상(#245A67/#E0DFE3/#2A2C33)과 유사하나 이번의 재표본값을 렌더링 외관 참고로 사용한다. 색상은 노출·화이트밸런스·조명 결과이며 고유 반사율이나 MJCF rgba 확정값이 아니다.

표본 재현: 파일 순서는 기본 파일, `_01`, `_02`, `_03`, `_04`. 아래 각 행은 1648×928 표시 기준 (x,y)로, 원본의 W/1648, H/928을 곱하고 반올림한 좌표 중심의 ±10 px 영역이다. 순서: 공급판 5개 / 백색 2개 / 흑색 1개.

```
(800,190) (650,450) (700,600) (820,700) (1020,400) / (760,285) (846,435) / (815,581)
(760,150) (600,400) (540,600) (830,740) (1035,343) / (714,233) (837,372) / (820,550)
(444,390) (360,545) (650,710) (950,530) (705,810) / (397,711) (591,548) / (790,545)
(600,190) (925,210) (620,525) (600,700) (965,730) / (605,322) (793,393) / (882,562)
(530,220) (840,320) (440,585) (770,640) (1000,550) / (430,360) (696,300) / (910,400)
```

이전 대화에서 보고된 HSV 후보 분리 15/15(5장 각 3개)는 동일 참고사진에 임계값을 조정한 탐색 결과라는 설명이며, 원시 결과/코드/독립 평가가 없어 이번 문서화에서 재검증하지 않았다. 정확한 segmentation 또는 13종 분류 성능으로 사용하지 않는다.

### 3.2 명목값과 실측값 분리

| 항목 | 초기 가정/설계값 | 적용 원칙 |
|---|---|---|
| 카메라 높이 | RGB 광학 중심-공급판 0.625 m, 초기 ±0.020 m | 실측 중심값 및 설치 변동 범위로 교체 |
| 기울기 | 실측 R/P 기준 ±3° 초기안 | 아직 기준값 미확정, 실제 설치 자세를 추측하여 고정하지 않음 |
| 카메라 intrinsics | 실제 CameraInfo(K,D,P, 해상도) | rectified 또는 distortion 일관성 확인, 실카메라 aspect ratio 유지; YOLO letterbox는 별도 |
| 광원 세기/방향 | 초기 상대 강도 70~130%, 방향 ±20° | 렌더링 파라미터의 상대값이며 lux 아님. 실제 D435i 이미지로 조정 |
| 재질 | 청록 공급판, 알루미늄, 흑/백 출력물 | 명암·반사·흠집은 실제와 유사한 범위, 불필요한 다색 배경 금지 |
| 스티커 | N/H/F 독립 배정, 미부착 포함 | 정해진 물체 면에 부착하고 자세에 따라 가려지도록 처리; label로 class shortcut 방지 |
| RGB noise | 노출/대비/블러/센서 노이즈 | RGB 입력 및 실물 비교 |
| Depth noise | 결측/경계 오차/거리별 변동 | 별도 noisy depth, 이상적인 GT 보존; RGB-only YOLO 입력이 아님 |

MuJoCo 버전 및 카메라 XML 지원 여부 확인. `focalpixel`/`principalpixel`/`sensorsize`/`resolution` 등은 설치 버전에서 확인한 조합만 적용한다. MuJoCo 좌표계와 ROS optical frame의 축 부호를 명시적으로 검증한다. 카메라 높이/기울기/광원 초기 randomization 수치는 실험안이며 확정값이 아니다. 실제 D435i의 빈 판 및 물체 배치 RGB-D/CameraInfo를 확보하고, 사진에서 관측된 외관과 비교한다. 실제 D435i 고정 운용을 가정한 crop/ROI를 시뮬에도 일관되게 적용한다.

### 3.3 Stable Pose Randomization

- 박스: 지지 가능한 면을 기준으로 기본·측면·뒤집힌 자세. 축 길이·정사각형 대칭으로 중복 후보를 제거한다.
- 육각기둥: 육각 단면 위/아래 지지 및 6개 측면의 지지 자세(대칭 및 스티커 면 고려). 누워도 H1/H2/H3 class 유지.
- 원통: 양 끝면 지지, 옆으로 누운 정지 상태. 원통의 측면 지지는 중립적으로 굴러갈 수 있으므로 평면/정지 조건 및 실제 공급 허용 여부를 확인한다. 가상의 지지대나 억지 고정으로 부자연스러운 동역학을 만들지 않는다.
- 무작정 Roll/Pitch 난수 대신 지지면을 선택하고 월드 Z축 yaw를 랜덤화한다. 정점의 최저 높이를 바탕으로 공급판과 접촉하도록 translation을 계산한다. 물리 settling 후 접촉, 속도/각속도, 관통/겹침, 경계와 시야를 확인한다. 클래스·자세·흑백 비율의 실제 인스턴스 집계를 남긴다.
- 도면의 중심 허용 영역만으로 충분하지 않다. 물체 footprint가 공급판 내부에 들어가고 그리퍼 접근 간격이 확보되는지 확인한다. 실제 미션의 공급 수량(과제 안내는 4~6개, 팀 최신 운영 확인)과 간격에 맞춘다.
- 자세 metadata와 STL pose를 저장. 2D 회전 증강으로 3D 눕힘을 대체하지 않는다.

### 3.4 데이터셋 규격 및 QA

기존 데이터셋/가중치 삭제 금지, baseline 보존. 신규 version 하나를 기존 output/datasets 구조에 추가한다(이름은 repo 규칙 따름). YOLO segmentation 표준 `images/{train,val,test}`, `labels/{train,val,test}`, `data.yaml` 형식을 따르며 13종의 이름/순서/ID는 현재 repo와 대조하고 고정한다. 동일 물리 배치/seed의 appearance 변형 및 동일 촬영 세션은 같은 split에 포함. 서로 다른 scene group 단위 분할. 시뮬 학습/검증과 real reference/val/test의 목적을 분리한다. 실물 test를 튜닝에 사용하지 않는다.

동일 렌더링 상태의 RGB, visible instance mask, BBox(마스크 기반), metric depth(유효 단위·정의 명시), object ID, world pose/quaternion, CAD 기하 중심, 카메라 K/T, scene ID/seed, stable pose 및 가림 비율 등 기존 metadata 규격에 추가한다. Depth GT와 noise depth는 구분; image/label/mask 좌표의 resize/letterbox 및 visibility를 검증한다. 시뮬 정답 좌표는 검증 전용이며 실물 추론에서 사용하지 않는다. Detection BBox 라벨만으로 segmentation 학습을 완료했다고 간주하지 않는다.

대량 생성 전에 약 100장의 QA(인스턴스 수, ID/폴리곤, RGB-D 정렬, 접촉/겹침, depth 단위·GT center, split leakage). 이후 작은 학습, 실제 RGB에서 recall 확인, ONNX parity, ROS replay. 통과 기준은 실측/안전 허용오차에 따라 정한 뒤 대량 학습을 별도 승인한다. 불필요한 debug/test 폴더나 임시 파일은 프로젝트에 남기지 않는다.

## 4. Camera Calibration A/B 및 좌표 규약

### A. 외부 파라미터 + TF2

1. 카메라 고정, RealSense RGB/Depth 해상도와 stream 프로파일, CameraInfo, depth scale 확보. RGB와 depth를 동일 픽셀 격자로 정렬하고, aligned depth의 camera_info 및 frame_id를 검증한다. RAW와 rectified 데이터/내부 파라미터를 혼용하지 않는다.
2. 실제 치수를 확인한 ChArUco 또는 알려진 기준점 보정판을 공급판에 고정한다. 보정판 좌표와 작업대 원점의 관계를 측정한다. OpenCV solvePnP로 board→RGB optical 변환을 얻고 역변환하여 카메라→보정판→작업대 변환에 사용한다. 체스보드/마커 검출의 재투영 오차만으로 3D 정확도를 보장하지 않는다.
3. `T_workcell_camera`는 camera optical frame의 좌표를 workcell로 변환하는 변환으로 정의한다. `T_nero_workcell`을 NERO base의 실측 기준점 및 TCP 지그로 독립 보정한다. `p_nero = T_nero_workcell @ T_workcell_camera @ p_camera`. TF tree의 기존 parent/child와 중복 브로드캐스트 여부 확인; 고정 카메라에 static TF 사용. 로봇 FK의 TCP offset 및 base/link 이름 확인. Panda 쪽 팀 좌표와 일관성 유지.
4. 보정 계산에 사용하지 않은 기준점에서 중앙/모서리, 최소 두 높이로 3D XY/Z 오차를 확인한다. camera reposition, 충격, 보정 버전 변경 시 재검증. ROS pose는 m, orientation quaternion, angle rad, frame_id 및 timestamp 포함. 두 transform 및 보정판 단위/크기/CameraInfo와 품질 지표 기록.

### B. RANSAC Plane Estimation

빈 공급판(청록 ROI 내부)에서 유효 depth를 3D로 역투영해 공급판 평면 `n·p+d=0`, ||n||=1을 추정한다. 법선은 위쪽 양수; supply 판이 아닌 알루미늄 바닥·물체 윗면이 fit에 들어가지 않도록 ROI를 제한한다. Open3D segment_plane 등 기존 구현 사용. 평면 inlier 비율, residual 및 법선 방향을 기록하고 A와 비교. plane 검증 실패 시 실행 보류. RANSAC은 X/Y 원점, yaw, 로봇 base transform을 결정하지 못하며 A를 대체하지 않는다.

3D 역투영: 왜곡 보정된 픽셀 (u,v), 해당 광학계 depth Z를 사용하여 X=(u-cx)Z/fx, Y=(v-cy)Z/fy. SDK `rs2_deproject_pixel_to_point()` 또는 검증된 camera model 사용. 실제 표면점 높이 h_i=n·p_i+d. 물체가 지지면 위에 놓였을 때 관측 표면 중 상단을 robust하게 추정(평면 fit 또는 상위 분위수; 곡면은 CAD 비교). 누운 자세나 기울어진 물체는 CAD의 support pose 및 접촉을 고려한다. 이상적인 평면에 대해 기울기 방향 길이 L의 camera-Z 차이는 L sin(theta); L=280 mm, theta=5°면 24.4 mm. 이는 raw Z 차이의 예시이지 측정 오차 실측값이 아니다.

## 5. yolo_ros 재사용 및 Grasp Pose Estimation

확인한 upstream main 소스는 C++/ONNX Runtime 기반. segmentation, polygon mask 기반 depth 샘플링, robust depth bounds, PCA 방향 및 3D bbox, TF2 변환 제공. `mask` 메시지는 내부 모든 픽셀이 아니라 polygon 경계. 포인트 클라우드 자체가 외부 토픽으로 나오는지는 설치 버전에서 확인; 필요 시 aligned depth + mask로 동일 timestamp의 object cloud만 산출한다. 별도 YOLO inference 파이프라인을 중복 구현하지 않는다.

확인한 main 예시(그대로 복사해 덮어쓰지 말 것):

```yaml
detection:
  model:
    type: segment
    path: /actual/path/to/custom-seg.onnx
# 외부 모델 repo/filename 설정이 custom 모델보다 우선하지 않도록 기존 설정 확인
detection3d:
  plugin: yolo_ros/Detect3DPlugin
  target_frame: workcell_frame
  orientation:
    enable: true
    min_seg_points: 20
```

현재 main의 `orientation.enable` 기본값 false, `min_seg_points` 기본값 20. 20은 최소 연산점 수 기본값이며 파지 안전 기준이 아니다. `cam0.rgb.topic`, `cam0.depth.topic`, `cam0.depth.info_topic`, namespace, QoS 및 ONNX 입력 크기를 실제 설치 버전/config로 확인한다. 12주차 자료의 flat key와 현재 main의 nested key가 다를 수 있다. 실제 repo commit/branch, README 및 msg/config를 먼저 확인; 의존성 업그레이드나 upstream 소스 수정은 최소화한다. `best.pt`와 ONNX 동일 실물 RGB 비교, 클래스 이름 순서, RGB/BGR, resize/letterbox, conf/NMS, model path/provider/ROS topic 확인. conf 0.05~0.5 탐색은 진단용이며 로봇 실행 임계값은 별도로 검증한다.

### 5.1 데이터 흐름 및 계산 책임

| 단계 | 기존 기능 | 추가 구현 |
|---|---|---|
| 1 Instance Segmentation | yolo_ros detection, mask, class, score, tracking | 13종 segmentation ONNX, 실물 QA |
| 2 Mask + Depth Fusion | RealSense aligned depth + yolo_ros detection3d | 동기화, 단위/유효점/경계 품질, 필요 시 object cloud 접근 |
| 3 Geometry Estimation | bbox3d, PCA, TF2, Open3D | support plane 기준 높이, STL catalog 비교, CAD 중심/자세 후보 및 신뢰도 |
| 4 Grasp Candidate | 기하 연산, 기존 gripper/IK | 물체별 접촉 가능한 평행면 또는 원통 접선, width, approach, pregrasp, TCP 및 놓기 자세 검증 |
| 5 NERO Execution | 기존 ROS2 제어 및 계획/TF | 작업 승인, 접근-파지-들기-바닥 관측-수직 복귀-투입-퇴피 결과 확인 |

`bbox3d.center`와 `size`는 관측 표면으로부터 계산된 값이며 가려진 하부나 기하/질량 중심을 보장하지 않는다. PCA의 surface normal·주방향도 물체의 full pose와 같지 않으며 대칭 물체/관측점 부족/가림에서 방향 불안정 가능. 회전 대칭을 고려한 후보 집합을 사용하고, 모호하면 UNKNOWN. 단순 visible point mean이나 BBox 중심으로 실제 TCP를 정하지 않는다. 대칭형 안정 자세라면 공급판에서 높이 h의 절반을 기하 중심 후보로 사용하되 CAD, 지지 상태, gripper 접근 가능성을 검증한다. 중량물 내부 추로 인해 mass center와 geometric center가 다를 수 있다.

초기에는 known stable poses + XY/yaw + CAD 치수 및 깊이 profile 검증을 권장. OBB/PCA는 초기 추정, 정밀 ICP는 필요한 경우에 한정. ICP에는 초기값, 대칭, 가려진 면, 적합도/잔차 및 다른 후보와의 차이를 점검할 것. 추정 pose로 object geometry와 grasp pose를 분리해 저장한다. NERO의 실제 그리퍼 폭/팁/TCP/파지력·실물 치수에 맞춘 candidate만 허용. grasp output에는 class hypotheses, object_id, detection score, measurement timestamp, frame_id, calibration_version, pose(quaternion), dimensions, valid-depth fraction/plane residual 등 품질, grasp pose/width/approach 및 상태/실패 이유를 포함하되 기존 메시지를 우선 사용한다. 불필요한 custom msg 또는 topic 생성 금지. 실행 전에 TF 유효성과 freshness, reachability, 충돌, 그리퍼 개방 여유, 안정성, 작업대 접촉 및 운반/세우기/놓기/퇴피 경로를 검증한다. NERO 매뉴얼의 안전 설정 및 실제 제어 인터페이스 유지. 보정 또는 실측이 완료되지 않은 상태에서 자동 로봇 동작 금지.

### 5.2 Fallback

HSV는 청록 ROI 내 흑·백 물체 후보 검출용. 흠집/반사/스티커/그림자 또는 접촉물체 때문에 잘못 나뉠 수 있다. 별도 학습 모델을 우선 추가하지 않는다. Depth 독립 검출은 RANSAC plane 제거 + clustering을 사용하며 YOLO 결과와 무관하게 실행 가능한 경로로 설계. 접촉 물체의 클러스터 merge와 depth hole/검은 표면의 신호 품질에 유의. HSV/Depth 후보에서 기존 segmentation 모델 재추론 시 crop↔원본 좌표 복원; 독립 CAD 후보 검증. 안전한 파지와 식별이 불가능하면 보류한다. 팀의 검사대 다면 관측으로 ID/label을 재검증할 수 있지만, 초기 파지에 필요한 geometry와 안전 조건이 먼저 확보되어야 한다. tracking ID와 팀 workflow의 지속 object_id를 동일시하지 않는다.

## 6. 실행 순서, 검증 및 보고

| Gate | 수행 | 종료 조건 / 상태 |
|---|---|---|
| G0 | repo/AGENTS/시행착오/패키지·가중치·STL/실물 상태 확인 | 변경 범위, 기준 모델, 치수 불일치, 미실측 항목 기록 |
| G1 | 현재 모델 진단 + 실카메라 A/B 보정 준비/실행 | 실패 단계 분리, 보정 독립 오차 및 frame 확인. 장비 없으면 BLOCKED |
| G2 | 실제 환경 재현 + 안정 자세 생성 | 100장 QA, label/depth/GT, scene split 검증. 대량 생성 보류 |
| G3 | 작은 segmentation 학습 및 ONNX/ROS replay | 동일 실물 val로 개선 확인, 모델·전처리 parity. real test는 최종에 사용 |
| G4 | yolo_ros 3D + Geometry/Grasp 구현 | sim GT 오차, 실물 독립 치수/좌표 오차, 안전 후보 및 UNKNOWN 동작 확인 |
| G5 | 제한된 실물 파지 및 팀 통합 | 지도자 승인·안전 확보, 대표 B/C/H 이후 13종/자세, 투입·퇴피 및 실패 상태 확인 |

비교 실험 M0 기존 합성 모델 / M1 Real-to-Sim / M2 M1 + domain randomization + stable pose / M3 M2 + RGB-D geometry/HSV fallback. M0~M2는 AI 검출·분류 기준 비교, M3는 파이프라인 결과(검출 범위, 최종 판정, 보류율, 파지 성공)로 별도 구분한다. 모델 효과와 geometry 효과를 혼동하지 않는다. 가능한 경우 동일 모델/입력 해상도/학습 예산을 유지하고 M0 원래 모델과 구조 차이(Detect vs Seg)가 있으면 기록. Stable pose와 appearance 효과를 분리하려면 M1a/M2a 같은 추가 실험을 필요한 경우에만 한다. 동일 독립 실물 test에서 평가하고, 누운/세운 자세별 표본수를 남긴다.

초기 제안 KPI(검증된 장비 사양이 아님): 실제 instance recall ≥95%, 검출된 물체의 13종 분류 정확도 ≥95% 및 end-to-end 정답률 별도, 세운 자세 recall ≥95%, 누운 자세 recall ≥90%, XY 중심 평균 위치오차 ≤3 mm, 높이 MAE ≤3 mm, 파지 방향 오차 ≤5°(대칭 반영), 파지 성공률 ≥95%. 자세/클래스/표본수, P95·최대 오차, depth invalid, UNKNOWN/보류/오파지, 사이클 시간을 함께 보고한다. 실제 허용오차는 그리퍼와 물체의 여유를 실측한 후 확정. recall = TP/(TP+FN), 클래스별 누락 포함; IoU 및 confidence 기준 기록. 파지 성공률은 실제 시도 분모로 산출하고, 전체 공급 물체 대비 이송 완료율도 별도 보고(보류 제외로 성능 과대평가 금지). 실측 없는 값은 NOT MEASURED로 표시.

## 7. 프로젝트 유지보수 규칙

- 기존 `AGENTS.md`와 `시행착오.md`, ROS2 package.xml/CMakeLists.txt/launch/config 및 워크스페이스 규칙 준수. 기존 자료와 결정의 충돌이 있으면 명시. 원본 STL, 기존 datasets/weights, 사용자 변경사항 삭제/덮어쓰기 금지.
- `git status`와 필요한 소스만 조사. 기존 파일과 모듈을 최대한 재사용. ROS 패키지·노드·토픽·의존성을 불필요하게 늘리지 않는다. 학습 환경과 ROS 실행 환경의 의존성 분리 유지.
- 검증에 필요한 신규 test 파일/디렉터리 마구 생성 금지. 기존 실행/검증 경로 사용, 필요하면 메모리 또는 시스템 임시 디렉터리에서 일회성 확인 후 정리. 사용자 승인 없이 구조 재편·대량 학습·실물 로봇 실행 금지. 새 영구 파일은 기능상 필요한 최소한만 생성한다.
- `시행착오.md`에 KST 시각, 대상 gate, 변경 파일, 근거, 실제 실행 명령·결과·측정 수치, 실패 원인, 미확인 사항, 후속 행동 기록. 완료·실패·미실행·BLOCKED를 구분한다.

## 8. 참조 자료

내부 자료: 위 §2 및 `협동로봇설계(2026)_11 (1).pdf` pp.5,12 (RGB-depth 정렬, optical Z), `협동로봇설계(2026)_12.pdf` pp.17–21 (yolo_ros/ONNX, 검출 임계값 및 3D), `NERO_USER_MANUAL.pdf` pp.4–6,8–9,31–32 (안전·구동 제약·툴 설정), `cell_layout.pdf` p.1, `label_stickers.pdf`, `VIsion_Test_Worktable_ASM.STL`, 실제 사진 5장. 현재 설치본·실물 데이터·사용자 로컬 시행착오 로그는 접근하지 못했으므로 Codex에서 확인 필요.

외부 참조(앞선 세션의 upstream 확인 및 구현 참고):
- https://github.com/mgonzs13/yolo_ros (README, main; 실제 repo commit 확인)
- https://github.com/mgonzs13/yolo_ros/blob/main/yolo_ros/src/3d/depth_utils.cpp
- https://github.com/mgonzs13/yolo_ros/blob/main/yolo_ros/src/plugins/detect_3d_plugin.cpp
- https://github.com/mgonzs13/yolo_ros/blob/main/yolo_bringup/config/yolo_segment.yaml
- https://github.com/mgonzs13/yolo_ros/blob/main/yolo_msgs/msg/Detection.msg
- https://github.com/mgonzs13/yolo_ros/blob/main/yolo_msgs/msg/BoundingBox3D.msg
- https://github.com/IntelRealSense/librealsense/wiki/Projection-in-RealSense-SDK-2.0
- https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html
- https://www.open3d.org/docs/latest/tutorial/geometry/pointcloud.html
- https://mujoco.readthedocs.io/en/stable/XMLreference.html
- Tobin et al., Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World (2017), https://arxiv.org/abs/1703.06907
