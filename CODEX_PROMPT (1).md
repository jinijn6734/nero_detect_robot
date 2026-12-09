# Codex 실행 프롬프트 | Robot1 중간발표 피드백 반영

아래 내용을 현재 Robot1 프로젝트 루트에서 실행하는 Codex에 전달한다. `docs/robot1_perception_revision.md`와 실제 사진을 기존 repo 규칙에 맞게 먼저 배치한다. 이 프롬프트 파일 자체는 repo에 추가할 필요가 없다.

---

현재 협동로봇설계 IC-PBL Robot1 프로젝트의 기존 코드를 기반으로 중간발표 피드백에 대응하는 구현을 단계별로 진행하라. Robot1(NERO) 담당 범위는 공급판의 흩어진 13종 물체 인식, 파지, 바닥 관측 및 검사대 투입·퇴피, D435i 보정과 YOLO 모델 학습이다. 전체 팀의 Panda 및 회전대 프로토콜은 임의로 변경하지 않는다.

**먼저 읽을 자료**: 기존 AGENTS.md(하위 지침 포함), 시행착오.md, 현재 launch/config/패키지/데이터 생성 및 학습 코드, `docs/robot1_perception_revision.md`, final_layout_v1, cell_layout, cell_workflow 1, IC-PBL 과제 안내, STL 및 label_stickers, 강의 11·12주차, NERO 매뉴얼, `assets/reference/real_workcell_20261205/`의 사진. 경로가 다르면 기존 구조에서 찾고 중복 파일을 만들지 마라. 현재 repo의 상태를 먼저 확인한다. 사용자 변경사항을 보존한다.

## 핵심 요구사항

1. 물체 자세: STL별 물리적 안정 자세를 생성한다. X/Y/yaw뿐 아니라 세움·눕힘·뒤집힘을 포함하고 관통/겹침/불안정/구르는 상태를 거부한다. class ID B1~B6/C1~C4/H1~H3는 자세·스티커와 독립. 물체 색상은 흑/백 유지.
2. 실제 환경: 청록 공급판, 알루미늄 주변, 흑·백 출력물, 조명·반사·흠집을 실제 사진 기준으로 Real-to-Sim 재구성. 명목 카메라 높이 625 mm와 도면은 초기값, 실제 CameraInfo와 설치 실측으로 교체한다. 조도 및 재질의 확정값은 사진으로 단정하지 말 것. 제한된 범위의 domain randomization을 설정에 명시한다. 실제 데이터는 환경 참조와 검증 우선, fine-tuning은 개선 모델 성능이 부족할 때만 검토.
3. 필수 사전 검증: 제공 ZIP과 안내서 치수가 서로 다르다. handoff 문서 §2를 읽고 현재 repo mesh scale·STL 정점 범위·catalog와 실제 물체 치수의 관계를 확인한다. STL/실물 치수 확인 전 실제 파지 폭을 결정하지 마라. 기존 자료를 무단 덮어쓰지 않는다.
4. Camera calibration A(ChArUco/solvePnP + 작업대↔NERO base + TCP)와 B(RANSAC 공급판 기준 평면)를 적용한다. 고정 카메라 TF, optical frame, aligned depth CameraInfo, m/rad, timestamp, calibration version을 검증한다. 보정에 쓰지 않은 지점 및 최소 두 높이에서 독립 검증한다. 장비가 없으면 구현/준비까지만 수행하고 BLOCKED 기록.
5. yolo_ros 적극 재사용: 현재 checkout의 commit, segment 모델 지원, 실제 config/msg 및 detection3d 구현을 확인. segmentation ONNX, mask+depth fusion, bbox3d, PCA orientation, TF2 기존 기능을 활용. upstream 수정 및 중복 YOLO 구현 금지. `bbox3d.center`/PCA를 실제 기하 중심 또는 full pose로 취급하지 않는다. 필요한 geometry만 기존 사용자 패키지 내에 구현.
6. Geometry/Grasp: 공급판 법선 기준 height, 13종 CAD 치수·안정 자세 후보 비교, geometry center, 접촉 가능한 면, width, approach, pregrasp 및 TCP 자세 산출. 대칭/깊이 결측/불일치·낮은 신뢰도는 UNKNOWN 및 보류. HSV는 ROI 후보 검출 보조, Depth는 YOLO와 독립적인 fallback. 별도 classification/ICP는 필요성이 검증된 경우만 추가. 안전한 초기 파지 후 검사대 다면 관측으로 ID와 라벨 보완. 실제 로봇의 파지·이송·세우기·퇴피 경로 및 안전 조건 확인 전 실행 금지.
7. 데이터셋: 기존 버전 보존, 신규 한 버전. RGB·visible mask·bbox·metric depth·pose/center GT·카메라 파라미터·scene ID를 기존 규격에 맞춰 저장. 동일 물리 배치/appearance 변형과 실물 촬영 세션은 split leakage 금지. 100장 수준 QA → 소규모 학습 → 실물 val → ONNX parity → ROS replay. 대량 생성/학습은 별도 승인. RGB-only YOLO 입력과 depth geometry 검증용 데이터를 구분한다.

## 진행 방법

- 이번 실행에서 먼저 G0를 완수한다. 현재 git 상태, 실제 package 구조, 데이터 생성 코드, yolo_ros 버전/설정, 모델 파일/클래스 맵, calibration 상태, STL/catalog의 차이를 정리하고 수정할 기존 파일 및 근거를 제시한다. 로컬 자료가 없으면 없는 것을 명시하고 추측하지 마라.
- 현재 코드에서 실행 가능한 범위의 G1 진단 및 G2 개선을 우선 진행한다. 사용자 입력·실측·장비 또는 승인이 필요한 단계는 건너뛰어 독립적으로 가능한 작업을 수행하되 완료로 표시하지 마라. 이미 구현된 기능은 검증 후 재사용한다. 단계마다 결과를 확인하고 문서의 G0~G5 gate에 맞춰 상태를 기록한다.
- G1의 `best.pt`/ONNX/ROS 동일 이미지 비교는 실제 데이터가 있으면 수행하고, 없으면 수집/검증 절차만 준비한다. 사진 5장은 독립 실물 테스트 성능으로 과대평가하지 않는다. 임계값 탐색은 진단 전용이다.
- 변경은 최소 단위로 진행한다. 기존 ROS2 표준 구조와 의존성, config 방식, 팀 인터페이스를 보존한다. 신규 폴더/테스트 파일/문서를 마구 만들지 말 것. 기존 실행 파일과 검증 방식 사용. 임시 산출물은 시스템 임시 경로에서 사용 후 제거. 기존 데이터/가중치/원본/사용자 변경을 보존하며 무단 clean/reset/삭제 금지.
- 실물 NERO 동작, 새로운 장비 의존성의 대규모 설치, 무단 repo 구조 재편, 대량 데이터 생성/학습은 이 프롬프트만으로 승인된 것으로 간주하지 마라. 안전한 검증·설정 구현과 분석까지만 진행 가능하며 해당 단계는 사용자 승인 후 실행한다.
- `시행착오.md`에 KST 기준 작업별 변경·실행 명령·실제 결과·실패 원인·미검증 항목을 기록한다. 기존 문서에 추가하고 같은 목적의 새 로그 파일을 생성하지 않는다.

## 응답 형식

1. 현재 repo 상태와 실제 확인한 근거(파일/라인/commit, 실행 결과).
2. F1/F2/F3별 원인 및 기존 코드의 변경 지점.
3. 변경한 파일과 변경 이유, 재사용한 라이브러리 기능.
4. 실제 검증 결과 및 G0~G5 상태: PASS / FAIL / NOT RUN / BLOCKED. 측정하지 않은 결과를 숫자로 만들지 않는다.
5. 남은 위험: STL-실물 치수, calibration, Sim-to-Real 성능, 보조 검출, 그리퍼 및 팀 인계.
6. 사용자에게 필요한 실측/승인 사항과 다음에 실행할 정확한 기존 명령.

목표는 복잡한 코드를 늘리는 것이 아니라 실제 환경에서 13종 물체의 인식·기하 추정·안전한 파지와 이송을 검증 가능하게 만드는 것이다.
