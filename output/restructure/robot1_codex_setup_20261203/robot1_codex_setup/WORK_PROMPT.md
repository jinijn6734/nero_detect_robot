# Robot 1 ROS 통합 구현 프롬프트

이 파일은 APPLY_PROMPT.md로 Codex 설정을 적용한 뒤, 사용자가 별도 작업으로 전달할 때 실행하는 ROS 통합 구현 지시다. 실제 Robot 1 프로젝트 루트에서 사용하며, 같은 배포본의 reference/Robot1_시스템설계_검토.md를 근거로 읽는다. 설정 적용 완료만으로 이 작업을 자동 시작하지 않는다. 기존 AGENTS.md 전문을 대신하지 않으며, 이미 병합한 지속 규칙을 중복 추가하지 않는다.

---

## 1. 이번 작업의 목표와 권한

현재 프로젝트를 읽고, 이미 동작하는 구현을 보존하면서 NERO의 공급 물체 집기부터 검사대 투입까지 연결할 수 있는 ROS 2 구조로 정리하라. 사용자는 Robot 1=NERO 측 공급·투입, 카메라 보정, YOLO 학습을 담당한다. 메인 노트북·회전대·MIO/Panda 담당자와 주고받을 인터페이스까지 설계해야 한다.

계획만 제시하고 끝내지 말고, 확인 가능한 프로젝트 지침·설정·기존 코드·ROS 인터페이스·launch를 필요한 범위에서 실제로 수정하고 검증하라. 이 요청은 새로운 전체 공정 제어기를 처음부터 작성하거나 다른 팀원의 코드를 대체하라는 요청이 아니다.

첫 실행에서는 다음을 완료한다.

1. 현재 구조·시행착오·자료 간 차이를 확인한다.
2. 적용된 AGENTS 지침과 파일 생성 규칙을 확인하고 이번 변경에 따른다.
3. 기존 패키지의 책임과 팀 통신 계약을 정리해 반영하되, 로컬 확인 사항과 상대 담당자 확인이 필요한 제안을 구분한다.
4. 기존 구현에서 이번 연결을 막는 확정된 문제를 우선 수정한다.
5. 실제 실행 가능한 기존 기능의 명령·설정·launch를 정리한다.
6. 협조적 관리자, 비판적 관리자 순서로 검토한 후 필요한 수정을 반영한다.

첫 실행의 최소 완료물은 기존 실행·데이터 보존 확인, 실제 소스에서 확인한 depth 좌표 결함 수정 또는 필수 입력 부재 시 해당 실물 경로 차단, 메인↔NERO 예약·촬영·놓기·퇴피 계약과 접근 가능한 로컬 구현의 연결, 실행 가능한 명령·외부 의존성 표다. 이번 완료 범위는 로컬 수정·빌드·기존 검증·실행 경로 문서화다. 대표 한 물체의 전체 셀 통합은 후속 현장 인수 단계이며, 없는 외부 서버를 대신 만들어 완료 기준을 맞추지 않는다. 그 밖의 개선은 이 연결을 실제로 막을 때만 같은 실행에서 수정하고, 나머지는 시행착오의 후속 항목으로 남긴다.

실물에 없는 보정값·그리퍼 규격·펌웨어/API를 추측해 동작 코드를 완성한 척하지 마라. 그 항목만 NOT_READY로 남기고 나머지 승인된 작업은 계속하라. 학습·대량 생성은 사용자가 직접 실행한다는 기존 합의를 유지한다. 이번 구현 작업으로 학습, 실제 팔 동작, 자동 영점 설정, 펌웨어 갱신, 네트워크 주소 변경을 시작하지 마라.

## 2. 먼저 읽을 자료와 현재 상태

작업 시작 시 실제 루트를 확인하라. 기록상 루트는 /home/jelly/workspace/robot이지만 현재 디렉터리를 먼저 확인하고 경로를 하드코딩하지 마라.

먼저 시행착오.md의 최신 상태·미완료 항목을 읽고, 실제 소스와 산출물을 대조하라. 그다음 AGENTS.md와 agents.md의 파일 종류·링크 관계·내용을 확인하라. 기록에는 AGENTS.md → agents.md 링크라고 되어 있다. 두 독립 파일이라고 단정하여 삭제하거나 두 군데를 따로 고치지 마라.

다음 원본을 assets/reference 또는 실제 기존 위치에서 찾아 읽어라.

- final_layout_v1.pdf
- cell_layout.pdf
- cell_workflow 1.txt
- NERO_USER_MANUAL.pdf
- IC-PBL 기말팀프로젝트 과제표, 협동로봇설계 11·12, label_stickers.pdf
- 기존 IC_PBL_Robot1_Design_20261201.pdf 및 실제 구현 인수인계 자료

파일명 변형은 rg --files로 찾되 원본을 복사·재생성하지 마라. workflow가 참조하는 process_management.txt, turntable_firmware.txt, 팔레트 STL은 실제로 접근할 수 있을 때만 읽었다고 기록하라.

제공받은 시행착오의 기준 상태는 다음과 같다. 현재 파일에서 바뀌었으면 실제 증거로 갱신하라.

- 기존 자체 패키지: robot1, pbl_interfaces, pbl_perception, pbl_replay, pbl_handoff.
- 흑백 원본: output/datasets/mujoco/live_bw, 3,731장, 374개 물리 배치, 18,935개 인스턴스.
- 학습본: output/datasets/mujoco/train_bw_20261203, train/val/test 2,951/370/410장.
- YOLO11n-seg, 13종, 640 입력, mask_ratio=2, batch=8, 100 epoch, 기존 로컬 가중치 warm start, resume=false.
- 명령: bash src/robot1/scripts/train.sh. 새 흑백 학습·새 ONNX·새 ROS replay는 기록상 미실행.
- 기존 중심 노드와 ReserveInput.srv, PickToInspection.action, HandoffRecord.msg 및 메모리 내 HandoffMachine이 있다.
- 기존 20/20 중심 계약 검사·17/17 인계 검사는 실물 이송 성공이나 별도 프로세스 DDS 성공을 뜻하지 않는다.
- 실제 D435i 보정, 실제 로봇 인계, 영속 재시작 복구는 미검증이다.
- source STL과 과제표의 평면 치수가 13종 중 11종에서 다르다. measured 프로필은 미확정이다.
- aligned depth의 native depth Z를 RGB optical Z로 해석하는 adapter 문제가 미해결로 기록되어 있다.
- seed/split 정책 지문, 물체 수 4–6 고정 validator, live 종료 snapshot 경쟁도 미해결로 기록되어 있다.
- 이력상 Git 저장소가 아니었다. 지금 git status 결과를 확인하고 Git이 없으면 commit/diff를 했다고 쓰지 마라.

자료 우선순위는 분야별로 판단한다. 현행 사용자 지시가 담당 범위·작업 선호를 정하고, 최신 팀 workflow와 final layout은 팀 구현안을 정한다. 과제 공지의 평가 규칙은 팀 도면이 자동으로 변경하지 않는다. 실물 측정은 모델 좌표보다 우선하되 원본 수치를 고쳐 쓰지 않는다.

## 3. AGENTS와 파일 생성 규칙

사용자의 첫 문구와 기존 의사결정·소통 지침 10개를 보존하라. 사랑한다는 문구를 과장된 칭찬으로 반복하지 말고, 정확한 상태 설명과 정갈한 작업으로 반영하라.

다음 지속 규칙을 작업에 적용하라. APPLY 단계에서 이미 반영했다면 지침에 중복 추가하지 말고, 현재 규칙에서 누락된 관련 내용만 병합하라.

- 새 테스트 소스 파일, tests/·test/·smoke/·scratch/·debug/·demo/·validation/ 같은 검증용 프로젝트 디렉터리를 만들지 않는다. 다른 이름으로 바꾼 임시 검사 프레임워크도 금지한다.
- 이미 존재하는 검사·replay·상류 패키지의 test 자산은 필요에 따라 재사용하고, 보기 싫다는 이유로 삭제하지 않는다.
- 표준 패키지 생성 도구가 test 템플릿을 자동 생성하는지 먼저 확인한다. 필요하면 필수 ament 파일만 작성한다. 존재 여부를 모르는 --skip-test 옵션을 만들어 쓰지 않는다.
- 검증은 기존 명령, colcon build, ROS CLI, 인라인 Python 또는 셸로 수행한다. 임시 입력·출력이 꼭 필요하면 작업당 한 개의 /tmp 디렉터리를 쓰고 종료 시 자신이 만든 것만 정리한다. 별도 테스트 스크립트를 파일로 저장하지 않는다.
- 운영용 코드와 검증 코드를 구별한다. 새 노드·모듈은 실제 실행 경로에서 사용할 때만 추가한다. 단순 성공 응답을 내는 가짜 드라이버·mock 서버·dummy 모델을 만들지 않는다.
- 새 파일마다 책임, 위치, 실제 소비 코드를 설명할 수 있어야 한다. 실제 용도 없는 빈 폴더, TODO-only 클래스, 추상 팩토리, 범용 플러그인 프레임워크를 만들지 않는다.
- README_FINAL.md, PLAN_v2.md, *_fixed.py, *_new.py, 날짜별 설계문서, 중복 requirements와 설정 사본을 추가하지 않는다. 기존 문서를 갱신한다.
- 소스·원본·기존 학습 가중치·데이터·실패 기록은 보존한다. 광범위한 rm, git clean, 폴더 전체 재작성으로 구조를 맞추지 않는다.
- 작업 시작에 변경할 위치와 필요한 새 파일만 간단히 알리고, 통상적인 가역 수정은 다시 허락을 묻지 않고 진행한다. 작업 범위가 달라지면 이유를 알린다.
- 시행착오.md에 중요 조사·결정·변경·실패·수정·실제 명령·증거·미완료를 한국 시간으로 누적한다. 원시 로그는 output/runs 안에 두고 본문에는 핵심과 링크만 남긴다.
- 하위 에이전트 결과는 주 에이전트가 한 번 통합한다. 각 에이전트가 문서·폴더·테스트를 따로 늘리지 않는다.
- ultra 작업에서 하위 에이전트는 기존 지시대로 gpt-6.1-sol/xhigh를 사용한다. 실제 spawn 도구가 fork_turns를 지원할 때만 none을 명시하고, 이 이름을 TOML 키로 만들지 않는다. 해당 기능·모델이 없으면 임의 대체하거나 실행한 척하지 않고 주 에이전트가 동일한 두 관점으로 순차 검토했음을 밝힌다.

AGENTS.md는 실제 내용 또는 정상 링크를 통해 한 벌의 지침을 제공하게 유지한다. 소문자 agents.md만 있으면 자동으로 발견된다고 가정하지 마라. AGENTS.override.md 또는 상위 지침과 충돌하는지도 확인한다. 현재 루트에서 Codex를 실행하는 방법을 README에 적는다.

이 프롬프트 전체와 시행착오 전문을 AGENTS에 복사하지 마라. AGENTS에는 지속 규칙·읽을 문서·작업 경계를 둔다. 이번 구현 계획과 검토 결과는 기존 설계 문서와 시행착오에 둔다. ~/.codex 전역 설정, 승인 정책, 샌드박스 설정, 무관한 프로젝트 설정을 바꾸지 마라.

## 4. ROS 패키지와 디렉터리 구조

현재 표준 ROS 2 구조를 유지한다.

| 위치 | 책임 |
|---|---|
| src/robot1/ | 기존 MuJoCo 생성·export·보정 입력 도구·학습 도구 |
| src/pbl_interfaces/ | 팀 공용 msg/srv/action, 의미·단위·호환성 문서 |
| src/pbl_perception/ | 실제 영상 adapter, 검출 결과 소비, 깊이·기하 중심·자세 추정 |
| src/pbl_handoff/ | 기존 인계 상태 기계, 예약·Robot1 작업 실행과 메인 협업 연결 |
| src/pbl_replay/ | 기존 기록 재생·예측 평가. 검증용 새 패키지를 추가하지 않음 |
| config/ | 공용 실행 설정, 장면·학습 설정, 현장 설정 및 보정 프로필 참조 |
| assets/ | 원본 reference·STL·스티커 자산 |
| output/datasets/ | 합성·실물 데이터와 export |
| output/runs/ | 학습·실행·bag·관측 기록 |
| output/docs/ | 기존 보고서·인수인계 문서 |
| output/colcon/ | 현재 설정의 build/install/log |

이 표는 책임 기준이다. 실제 코드의 안정된 책임을 무리하게 옮기지 않는다. 상류 yolo_ros, RealSense, AgileX 드라이버가 기존 workspace 또는 설치 환경에 있으면 재사용한다. 같은 의존성을 두 번 clone하거나 자체 패키지로 복제하지 않는다. 불가피하게 추가하는 상류 소스는 한 위치에 두고 commit/submodule 버전을 기록한다.

순수 Python 패키지는 package.xml, setup.py, setup.cfg, resource/<package>, <package>/__init__.py와 console_scripts 등 ament_python의 정상 형태를 유지한다. C++와 인터페이스 패키지는 package.xml·CMakeLists.txt·필요한 src/include/msg/srv/action만 둔다. 인터페이스 생성은 pbl_interfaces의 ament_cmake에서 수행한다. 모든 패키지에 같은 하위 폴더를 기계적으로 만들지 않는다.

새 자체 패키지는 기본적으로 추가하지 않는다. 이미 launch를 맡는 패키지가 있으면 재사용한다. 여러 PC의 시작 구성이 실제로 필요한데 적절한 기존 위치가 없을 때만 pbl_bringup 하나를 추가할 수 있으며, 코드보다 launch가 책임이라는 이유를 기록한다. 카메라별·물체별·상태별 패키지는 만들지 않는다.

공용값은 config/의 한 원본에서 읽는다. 패키지 내부 config와 같은 값을 수작업으로 중복 관리하지 않는다. 패키지 고유 설정은 해당 패키지가 소유한다. 루트 config가 런타임 외부 설정이라면 launch의 명시적인 config 경로 인자로 전달하고 시작 CWD에 의존하지 않게 한다. 패키지 설치 파일은 ament package share로 찾는다. 절대경로 /home/jelly와 sys.path 임의 삽입을 ROS 런타임의 기본 해결책으로 쓰지 않는다.

현재 colcon_defaults.yaml 링크, output/COLCON_IGNORE, output/colcon 경로가 실제로 적용되는지 확인한다. source setup 경로도 실제 install 위치에 맞춘다. 겉모양 때문에 build/install/log를 다시 루트로 옮기지 않는다.

## 5. 전체 셀의 책임과 공정

사용자 담당 기술과 그 코드가 실행되는 PC는 구별한다. 사용자가 카메라 보정·YOLO를 맡아도 모든 카메라 드라이버를 NERO 노트북에서 실행해야 하는 것은 아니다.

| 실행 주체 | 변경 권한 |
|---|---|
| NERO 노트북 | NERO와 말단구의 유일한 제어 주체. 집기·기울임·복귀·놓기·퇴피 실행 |
| 메인 노트북 | 물체 이력, 받침 예약·점유, 원판 위치·검사 상태를 갱신하는 유일한 공정 주체 |
| 카메라 소유 PC | 시리얼별 RealSense 드라이버 하나, 해당 영상의 YOLO·깊이 처리 |
| 메인 노트북의 MKS 노드 | 회전대 직렬 포트의 유일한 소유자 |
| MIO | Panda의 유일한 제어 주체. 인계 이후 버퍼·팔레트 이송 |
| 예비 노트북 | 실제 영상 처리 지연이 확인될 때 일부 카메라·추론만 분산 |

최신 workflow 기준 정상 흐름을 구현 계약으로 만든다.

1. 현재 물체·작업대 상태와 투입 받침의 사용 가능 여부 확인.
2. 선택한 관측을 고정하고 NERO가 해당 물체의 object_id를 부여하여 집기.
3. NERO가 바닥 관측 자세에서 정지한 후 같은 object_id로 촬영 요청.
4. 메인이 정지·안정화 이후의 새 영상을 확보해 저장 여부·바닥 가시성·라벨 결과를 응답.
5. NERO가 촬영 문맥 일치·새 프레임·저장 성공·바닥 가시성 합격을 확인한 뒤 물체를 세워 투입 받침에 놓고 placed를 보고. 응답 수신만으로 다음 동작을 허용하지 않음.
6. NERO가 지정 공유영역 밖으로 퇴피하고 arm_clear를 별도로 보고.
7. 메인이 받침 점유를 확인하고 예약을 OCCUPIED로 확정.
8. 해당 정지 회차의 Panda 인계, 검사 정지, NERO 투입이 완료되고 양팔 퇴피·인계 받침 비움이 확인되면 120° 회전.
9. 보드의 센서 정지 확인 후에만 slot과 station 대응을 갱신.
10. 검사 위치에서 윗면·측면 검사. 인계 위치에서 최신 밑면 중심·수직축 방향·판정·ID를 MIO에 전달.
11. Panda 놓기·퇴피 후 적재 상부 카메라의 관측으로 점유·실측 윗면을 확정.
12. 배치 공급이 끝나거나 최종 공급이 끝나면 각 신호의 의미에 맞춰 다음 공급 또는 셀 배출을 진행.

순환 운전의 한 정지 회차는 기존 workflow대로 Panda 인계 → 측면 검사 → NERO 투입 순서를 기본으로 둔다. 동시에 세 작업을 실행하는 최적화는 초기 구현에 넣지 않는다.

일시적 0검출은 공급 종료 신호가 아니다. 빈 공급판 관측, 배치 완료, 다음 배치 공급 요청, 최종 supply_complete를 구별한다. 작업자의 재공급 뒤 시작 신호가 필요한 과제 운영을 유지한다.

NERO는 원판을 직접 돌리거나 전역 slot 점유를 변경하지 않는다. 메인은 NERO의 관절 명령을 직접 발행하지 않는다. 다른 담당자의 MKS/Panda 코드는 계약·예시 payload·오류 응답을 합의할 수 있게 정리하되 대신 구현했다고 보고하지 않는다.

## 6. ID·좌표·관측 계약

현재 타입을 먼저 ros2 interface show와 소스로 읽고 수정한다. 다음 이름은 필드 의미이며, 기존 의미가 같은 필드를 무조건 rename하지 않는다.

- geometry_class_id: B1–B6, C1–C4, H1–H3의 13종. 클래스 순서는 학습 data.yaml·가중치 metadata·ROS decoder에서 같아야 한다.
- handling_label: N/H/F/UNKNOWN. 형상 H1–H3과 별개다.
- tracking_id: 검출·추적기 내부 ID.
- object_id: 실제 물건 한 개의 공정 ID. 같은 클래스 두 개도 별개. 카메라 전환·회전·재촬영으로 새 ID를 발급하지 않는다.
- request_id 또는 task_id: 한 논리 작업 식별자. 같은 작업 재전송은 같은 ID.
- slot_id: 원판에 붙은 물리 받침 번호. station_id: 투입·검사·인계라는 고정 작업 위치.
- index_seq: 센서로 확인한 큰 원판 위치 변경 번호.
- 작은 검사 받침의 회전은 별도 view_seq 또는 angle로 기록한다. 이것이 object yaw를 바꿀 수 있으므로 큰 원판 index_seq만으로 최신 자세를 보장하지 않는다.
- reservation_id: 실제 접근을 허용한 예약 식별자.
- coordinator_epoch: 공정 주체의 현재 실행 세대. 이전 실행의 명령·clear·snapshot과 구별.
- participant_boot_id: NERO·보드 등 실행 주체의 기동 세대. 메인이 그대로여도 NERO만 재시작한 경우를 식별.
- capture_request_id/attempt_seq: 한 촬영 시도의 ID와 순서. 부모 task_id는 유지하며 의도적인 재촬영마다 새 시도 ID 사용.
- header.stamp/frame_id: 원본 촬영 시각·좌표 기준.
- calibration_id: 해당 관측·TF·TCP 설치 조건을 구별할 수 있는 보정 버전.
- pose_valid 및 reason: 유효/불가 사유. 미측정 오차를 0으로 표기하지 않는다.

모든 메시지에 모든 필드를 복제하지 말고, 관측 메시지에는 촬영·보정 문맥, 작업 메시지에는 예약·물체·회전 문맥을 넣어 ID로 연결한다. 팀 공용 pbl_interfaces의 문서 한 곳에 필수성·enum·단위·publisher/subscriber·호환성을 명시한다. 상대 코드가 없으면 기존 필드 의미를 바꾸는 변경을 확정된 팀 계약으로 보고하지 않는다. msg/srv/action 변경 시 현재 workspace의 해당 타입 소비 패키지도 함께 빌드·확인하고, 팀이 동일하게 설치할 인터페이스 버전을 기록한다.

객체 좌표의 기준점을 명확히 분리한다.

- 표면 관측점
- 기하 중심
- 밑면 중심
- 파지 접촉 위치
- 로봇 TCP 목표

기존 ObjectEstimate의 center가 기하 중심이었다면 밑면 중심으로 의미만 바꾸지 마라. 밑면 중심이 필요한 인계 필드는 이름과 의미를 별도로 명시한다. 물체→grasp/TCP 변환에는 실제 그리퍼와 물체 형상·높이가 들어간다. 원통 yaw처럼 관측할 수 없는 자유도와 대칭각을 드러내고 임의로 정확한 6D pose처럼 내보내지 않는다.

공통 작업대 frame은 cell, +X Panda 쪽, +Y 뒤쪽, +Z 위로 두는 안을 기본으로 검토한다. 기존 work_surface가 공급판 로컬 frame이라면 이름만 cell로 바꾸지 말고 명시적 변환으로 연결한다. 단위는 m/rad, 자세 교환은 quaternion을 기본으로 한다. SDK가 다른 단위를 쓰면 드라이버 경계에서 한 번만 변환한다. 회전 순서를 모르는 RPY를 직접 보내지 않는다.

TF의 각 parent-child 변환은 한 publisher만 소유한다. RGB optical, depth optical, camera body, robot base, TCP를 구별한다. static 설치 TF와 원판·소형 받침·로봇의 dynamic TF를 구별한다. 동적 변환은 원본 관측 시각으로 조회하고, 최신 TF가 있다는 이유로 이전 영상을 재사용하지 않는다.

## 7. ROS 통신과 완료·복구 계약

아래는 권장 API다. 기존 인터페이스가 같은 역할을 하면 그대로 쓰고, 새 이름은 실제 팀 계약과 함께 확정한다.

| 기능 | 방식·기존 타입 | 주체와 완료 의미 |
|---|---|---|
| RGB·depth·CameraInfo·검출 | topic, 기존 sensor_msgs/yolo_msgs 유지 | 원본 stamp, 실제 encoding·frame·QoS 보존 |
| 물체 기하 추정 | topic, 기존 ObjectEstimate/Array | 유효한 관측·보정·기하 계약을 통과한 결과 |
| 투입 예약 | service, 기존 ReserveInput | NERO client → 메인 server. 즉시 승인/거절 |
| 공급→투입 작업 | action, 기존 PickToInspection | 메인 client → NERO server. goal 접수와 실제 완료 분리 |
| 바닥 촬영 | 짧은 단일 capture는 service 또는 기존 요청/응답; 반복촬영은 action | NERO client → 메인 server. 정지 이후 새 영상·저장·관측 상태 |
| 놓기·퇴피·인계 확정 | 기존 HandoffRecord와 action feedback/result | placed, arm_clear, 점유 확인을 분리 |
| 현재 셀 상태 | topic + 필요시 조회 service | 메인의 현재 epoch·예약·점유·원판 상태 |
| 회전/Panda 작업 | 기존 팀 인터페이스, 긴 작업은 action | 요청 접수와 센서/실행 완료를 분리 |

호출 순서는 메인 PickToInspection client → NERO server로 고정한다. goal에는 논리 task_id와 선택한 관측의 ID·시각·frame·보정 문맥을 넣는다. NERO는 관측을 검증한 뒤 task_id→object_id를 한 번 기록하고 ReserveInput client로 메인 server에 예약을 요청한다. 동일 논리 작업의 재전송·예약 재시도·새 action UUID 때문에 object_id를 재발급하지 않는다. 다른 물건을 선택해야 하면 기존 task의 물체 위치와 예약을 정리한 뒤 새 task로 처리한다.

action 실행 중 예약·촬영·상태 응답은 비동기로 기다린다. service 응답·cancel·feedback 처리가 동기 대기에 막히지 않도록 기존 rclpy/rclcpp executor와 callback group을 구성한다. 외부 action/service/future를 기다릴 때 공정 상태 mutex를 잡고 있지 않는다. 상태 확인·전이만 짧게 잠그고 lock 밖에서 기다리며, 응답 복귀 시 token·epoch·phase를 다시 확인한다. NERO는 초기에는 유효한 물체 작업을 한 개만 실행하고 새 goal로 진행 중 작업을 대체하거나 병렬화하지 않는다. 임의 sleep으로 응답 순서를 맞추지 않는다.

검출 인터페이스가 이미 yolo_msgs라면 단지 표준처럼 보이게 하려고 vision_msgs로 전면 교체하지 마라. 새 표준 타입이 필요한 경계에서만 geometry_msgs, sensor_msgs, vision_msgs 등을 활용하고, 공정 정보만 pbl_interfaces에 둔다.

예약 상태는 FREE → RESERVED → TRANSFERRING → OCCUPIED를 기본으로 하며, 관측과 실물이 불명확하면 UNKNOWN/HOLD로 보낸다.

필수 규칙:

1. reserve 승인 전에 물체 접근·파지와 공유 투입 영역 진입을 시작하지 않는다. token은 coordinator_epoch·participant_boot_id·task_id·object_id·slot_id·station_id·index_seq에 묶는다. 메인이 RESERVED/TRANSFERRING을 기록할 때 같은 원자적 상태 전이에서 큰 원판 회전 허가를 잠근다. NERO는 공유영역 진입 직전에 token 유효성을 확인한다. 예약 취소는 NERO의 미진입 또는 안전 후퇴 확인과 메인의 해제 확정이 끝나야 회전 허가를 풀 수 있다. 회전 허가와 진입 허가를 동시에 발급하지 않는다. 예약은 현재 NERO 투입 단계이고 원판·작은 받침이 정지했으며 Panda가 해당 공유영역을 비운 경우에만 승인한다. 완료·해제된 token의 진입 권한은 회수하고 후속 재전송에는 결과 조회만 허용한다. 예약 대기 뒤 원본 관측의 유효시간이 지났으면 새 관측으로 동일 대상을 확인한 후 진행한다.
2. 동일 request_id·동일 내용이면 진행 상태/저장 결과를 반환하고, 동일 ID·다른 내용은 충돌로 거절한다.
3. action UUID·reliable QoS만으로 물리 동작의 한 번 실행이 보장된다고 가정하지 않는다.
4. placed만으로 회전·Panda 진입을 허용하지 않는다. arm_clear는 실제 관절·퇴피 구역 조건으로 판단하고 단순 명령 발행으로 만들지 않는다.
5. clear는 현재 epoch·작업·index 문맥과 최신 상태에 유효해야 한다. 이후 재진입이나 통신 단절은 clear 효력을 없앤다.
6. 받침 점유는 센서 또는 보정된 비전 관측으로 확인한다. 확인 수단이 없거나 팔에 가리면 UNKNOWN을 유지한다.
7. 접촉·이송 시작 후 timeout은 예약 자동 해제 사유가 아니다. 재접속 시 같은 물체를 다시 집거나 원판을 한 번 더 돌리지 않는다.
8. 큰 원판 위치는 센서 완료 이후 확정한다. 센서 실패/보드 재부팅/응답 유실은 mapping을 추측하지 않고 HOLD한다.
9. coordinator 재시작은 새 epoch와 HOLD로 시작한다. NERO 단독 재시작도 새 participant_boot_id와 HOLD로 시작하고 메인과 재동기화한다. 현재 물체 위치·슬롯·팔 상태·원판 센서를 대조하기 전 이전 명령을 재생하지 않는다. 메인 epoch가 유지됐다는 이유로 재시작한 NERO에 이전 권한을 인정하지 않는다.
10. 전역 점유·epoch·원판 상태의 영속 기록은 메인 coordinator가 소유한다. 현재 저장소에 메인 구현이 없으면 NERO에 대체 coordinator를 만들지 말고 계약·미구현 상태를 남긴다. NERO는 task_id→object_id, reservation/context, 현재 phase, 물체 위치 custody(SUPPLY/GRIPPER/SLOT/UNKNOWN), 마지막 확인 상태·시각, 로컬 결과를 자신의 책임 안에서 기록한다. 물리 동작 전에 intent/in_progress를 원자 저장하고 파지·해제 확인 뒤 상태를 갱신한다. 저장과 물리 동작 사이에 중단될 수 있으므로, 재시작 때 미완료 intent가 있으면 명령을 재실행하지 않고 복구 필요 상태를 반환한다. 각 소유자는 설정된 고정 경로의 상태 파일 또는 기존 저장 방식을 사용한다. 매 실행마다 다른 경로에 상태를 만들어 재시작 기록을 잃지 않는다. 기존 output/runs 하위의 런타임 상태는 build 산출물 정리 대상과 구별한다. 새 DB·브로커·이벤트 소싱 시스템은 도입하지 않는다.
11. cancel은 취소 요청이다. 실제 정지/유지/퇴피 완료와 파지 상태를 확인하여 결과를 낸다. 통신 timeout을 팔 전원 차단으로 연결하지 않는다.
12. 소형 받침 회전도 request_id·slot_id·index_seq·view_seq/angle로 요청, 접수, 센서 또는 제어 완료를 구분한다. 완료 전 해당 물체 pose는 invalid다. 완료 후 새 관측 또는 검증된 변환으로 갱신한다. 소형 받침 정지 확인을 큰 원판 회전 허가 조건에 포함한다. 실제 완료 확인 수단이 없으면 NOT_READY/HOLD로 둔다. 미끄럼 가능성을 확인하지 않고 이전 자세에 회전각만 더하지 않는다.
13. 촬영은 부모 task_id와 개별 capture_request_id를 구별한다. 같은 촬영 재전송은 같은 ID로 저장 결과를 반환하고 의도적인 재촬영은 새 ID/attempt_seq로 새 프레임을 확보한다. 놓기 전 조건은 요청 문맥 일치, 정지·안정화 이후 새 영상, 저장 성공, 바닥 가시성 합격이다. NOT_PRESENT 라벨은 관측 성공일 수 있으나 저장 실패·가림은 성공이 아니다. 이전 attempt의 지연 응답은 진행 조건으로 쓰지 않는다. 실패하면 물체를 유지하며 설정된 횟수만 재촬영하고 이후 HOLD로 전환한다.

QoS 시작안은 센서 best_effort/volatile/작은 큐, 작업 요청·결과 reliable/volatile, 상태 snapshot reliable/transient_local/depth1이다. 실제 publisher와의 호환성을 먼저 확인한다. snapshot은 상태 확인 자료이며 재실행할 명령이 아니다. 명령을 transient_local로 보관하지 않는다.

기존 동기화 ±20ms·대기 0.5초 같은 설정은 유지 가능한 출발값으로 다루되 실물 지연을 측정한다. heartbeat는 예를 들어 5Hz·미수신 2초부터 평가할 수 있으나 안전정격이나 검증된 공정값이라고 쓰지 않는다. timeout은 각 주체의 monotonic clock으로 계산한다. 분산 관측 시각은 호스트/장치 타임스탬프 관계와 시각 동기화를 확인한다. 실제 운전과 bag 재생의 use_sim_time을 혼합하지 않는다.

업무망은 최신 workflow의 별도 스위치 구성을 기준으로 확인하고, Panda FCI는 MIO 전용 NIC 직결안을 유지한다. 제안 IP를 현장에 자동 적용하지 마라. ROS_DOMAIN_ID·RMW·NIC 선택·멀티캐스트·방화벽·QoS·인터페이스 패키지 버전을 실제 양방향 메시지로 확인한다. ping이나 같은 프로세스 callback만으로 DDS 완료 판정을 하지 않는다.

## 8. NERO 구동·파지 설계

NERO를 UR5e/Piper 모델로 대체하지 마라. 첨부 매뉴얼은 7DOF, 작업반경 580mm, payload 3kg을 제시한다. 이 값만으로 공급대→바닥 촬영→투입 전 경로가 가능하다고 판정하지 않는다.

공식 pyAgxArm README는 agx_arm_ros의 ros2 브랜치를 연결하며 Humble, Nero, URDF 및 MoveIt 구성을 안내한다. 기본 방침은 이를 현재 설치와 대조해 재사용하는 것이다.

- https://github.com/agilexrobotics/pyAgxArm
- https://github.com/agilexrobotics/agx_arm_ros/tree/ros2

설치된 commit·SDK·NERO firmware·말단구·7개 joint names·TCP·관절 제한·feedback·cancel/stop 동작을 확인한다. 무조건 최신 master로 업데이트하지 않는다. 문서의 예시 arm_type=piper를 복사하지 않는다. 현재 공식 README에는 auto_enable=true, control_enabled=true 기본값이 있으므로, 단순 점검용 launch가 실제 enable/제어를 시작하지 않게 설치 버전의 동작을 확인한다. 이번 설정 단계는 실물 명령을 보내지 않는다.

유효한 NERO MoveIt 구성과 경로 실행 연결이 존재하면 우선 사용한다. trajectory 도착 성공, 그리퍼 명령 접수, 실제 파지 성공은 별도다. 물체를 집은 뒤에는 attached collision object와 실제 tool envelope를 경로에 반영한다. 새 IK solver, OMPL wrapper, ros2_control hardware interface, CAN 프로토콜을 이유 없이 직접 만들지 않는다.

실물 말단구가 평행 그리퍼인지 다지손인지 확인되지 않았다면 그 부분의 동작을 준비 완료로 보고하지 않는다. 웹 수동 제어와 ROS가 동시에 명령을 내보내지 않게 control owner와 mode를 확인한다.

도면의 바닥 촬영 TCP (-275,-125,225)mm, RPY (+46.2°,0°,-48.7°), 약133.8° 기울임은 모델 후보다. IK 19자세와 최소 관절 여유 약6°는 물체를 든 전 경로 검증과 다르다. 공급 파지→상승→기울임→복귀→투입→퇴피에 대해 충돌·관절 여유·시야·손가락 간섭·파지 유지 조건을 별도로 확인한다.

공정의 취소·timeout은 정상 제어 정지와 물체 유지 방식으로 설계한다. 매뉴얼 p37은 전원 제거 후 팔 낙하 가능성을 명시한다. 소프트웨어 일시정지, driver disable, 실제 비상정지의 기능을 혼동하지 않는다.

final layout의 받침 간 최소 2.49mm와 팔레트까지 4mm는 모델상 간격이다. 실측 물체·말단구 envelope, 보정 오차, 로봇 반복·놓기 오차, 필요한 이탈 여유를 포함해 물체별 최소 여유와 지지 조건을 판단한다. 원판 받침 Z130mm, 공급판·버퍼 Z10mm, 팔레트 상면 Z40mm와 각각의 지지 크기를 구별한다. 수치가 없으면 해당 형상·구간의 실물 readiness만 제한하고 모델값을 운전 승인값으로 만들지 않는다.

13종 모두 실제 폭·질량·파지 방향·접근 여유를 측정한다. 과제 규격상 파지 폭은 45–100mm이고 cell_layout의 Panda 총 개방행정 가정은80mm이므로 후단도 모든 형상을 바로 집는다고 간주하지 않는다. Robot1의 놓는 방향·위치는 Panda의 가능한 접근과 함께 정한다.

## 9. 카메라 보정과 깊이 좌표 수정

카메라 역할은 supply, inspection_top, inspection_side, stack_top으로 구분한다. 바닥 촬영은 supply 카메라의 별도 관측 모드다. 물리 카메라를 다섯 대라고 추가하지 않는다. 도면에는 D435, 사용자 조건에는 D435i가 있으므로 실제 serial/model/활성 프로필을 저장한다.

사용자가 담당하는 보정은 다음 네 단계다.

1. 실제 활성 RGB/depth intrinsics, 왜곡 모델, depth scale, depth→color extrinsics 수집.
2. RGB 영상·깊이·CameraInfo를 같은 좌표 계약으로 변환.
3. camera optical→cell 및 cell→NERO/Panda base 변환 등록.
4. tool/TCP와 물체 기준점의 관계 측정 및 검증.

calibration_id에는 카메라 serial, 해상도/FPS, K/D/R/P, depth scale/extrinsics, 설치 TF와 출처·날짜·파일 hash 또는 이에 상응하는 식별 정보를 연결한다. 카메라 내부보정, 눈-손/눈-세계 보정, TCP 보정, NERO 관절 영점 설정을 한 절차라고 섞지 않는다. 고정 카메라의 위치 보정 방법과 재장착 확인 절차를 구분한다.

최소4개 이상 공간에 퍼진 기준점을 사용하고, 계산에 쓰지 않은 위치와 두 높이에서 XY/Z·방향 오차를 측정한다. 실제 수용 기준은 그리퍼 여유·받침 지지·경로 여유로부터 정하고, 임의의 1mm 합격선을 사실처럼 넣지 않는다. 재장착·프로필·TCP 변경 시 영향을 받는 보정을 다시 검증한다.

현재 알려진 depth 문제를 먼저 소스로 확인하고 수정하라.

librealsense v2.56.5 align.cpp는 native depth 3D를 color로 투영해 픽셀 위치를 정하지만 aligned Z16에는 native depth 샘플을 복사한다. 따라서 이 데이터와 RGB K를 단순 결합해 RGB optical Z로 간주하면 안 된다.

정확한 기준 경로는 다음과 같다.

native depth pixel + native K/D + depth scale
→ depth optical XYZ
→ depth_to_color extrinsics로 color XYZ
→ 사용 중인 보정 RGB 격자로 재투영
→ RGB 격자의 color optical Z(m), 또는 동등하게 정합된 3D 점군
→ 관측시각 TF
→ cell/robot 좌표

raw depth K/D·scale·depth_to_color extrinsics를 실제 입력 경로에서 확보할 수 없으면 해당 실물 경로는 NOT_READY로 차단한다. null extrinsics를 항등변환으로 채우거나 aligned native Z를 RGB Z로 다시 이름 붙여 우회하지 않는다.

프로젝트가 이미 RGB 격자의 float32 광축 Z 계약을 사용하면 그 계약을 유지하는 방향으로 adapter를 수정한다. 가림의 z-buffer 처리, 0/NaN/hole, 경계 픽셀, 왜곡/보정 격자, CameraInfo 일치를 함께 처리한다. 지금 생성된 합성 깊이는 애초 RGB optical Z이므로 버그 수정 때문에 기존 합성 데이터를 다시 만들지 않는다.

1280×720 원본과 YOLO640 letterbox를 구분한다. 검출 mask·box를 원본 격자로 복원한 뒤 깊이·K와 결합한다. bbox 중심 한 점 또는 보이는 mask 평균만으로 물체 중심이나 TCP를 만들지 않는다.

final layout의 공급 RGB Z635mm와 공급면 Z10mm의 차이는625mm다. 기존 합성 높이850–1250mm와 다르다. 이것은 도면값 차이이며 실측값은 아니다. 기존 자료·실행 결과는 보존하고, 도면 기반 또는 실측 신규 프로필의 데이터는 새 dataset root에 생성하게 설정한다. cell_layout의 depth 기준 좌표와 final layout의 RGB 좌표를 같은 렌즈 기준으로 덮어쓰지 않는다.

## 10. YOLO·데이터 계획

기존 13종 YOLO11n-seg 학습 경로를 유지한다. 현재3,731장은 현재 조건의 baseline 학습에 사용할 수 있다. 새 실물 성능을 확보한 것처럼 보고하지 않는다. 학습을 자동 실행하지 않는다.

개선 우선순위는 실제13종 치수·카메라 작업거리 → 클래스 및 깊이 계약 → 실물 표본·독립 평가 → 필요한 합성 장면 확대다. 장수만 크게 늘리는 일을 우선하지 않는다.

- 형상13종과 취급N/H/F, 스티커15개 외관 ID는 별도 필드로 유지한다.
- 본체는 검정/흰색, 스티커 외관은 형상과 독립, 이전 다색 자료는 보존한다.
- 공급 물체는 안정 자세에서 x/y/yaw만 바꾼다. 도면의 -80°±15° 방향·중심 간격120mm를 사용자의 무작위 공급 조건에 임의로 강제하지 않는다.
- 같은 배치의 외관 변형은 같은 split에 둔다. 새 root는 variants1–2를 우선 검토해 고유 배치를 늘린다. 기존 variants10 root에는 섞어 이어 쓰지 않는다.
- 빈 공급판, 마지막1–3개, 동일 클래스 복수, 근접·부분가림, 검정 깊이 hole, 스티커 미부착/가림을 실제 운영에 맞게 추가한다.
- 물체 수 계약은 generator와 validator에서 일치시킨다. 0개·1개가 필요한 운영을 4–6개 고정 검사로 거절하지 않는다.
- seed/split/장면 정책 버전을 manifest 재개 지문에 포함하고 live 종료 기록은 잠금 안의 snapshot으로 고정한다. 이 변경은 실제 해당 코드가 확인될 때 수행한다.
- 이미 학습 준비된 export와 원본 snapshot은 덮어쓰지 않는다.
- 공급 상부용 모델·기하 추정기를 기울인 바닥 영상에 그대로 적용해 검증됐다고 하지 않는다. 바닥 관측은 별도 view role과 데이터/성능 범위를 가진다.
- 물체의 handling_label은 N/H/F/UNKNOWN만 사용한다. 바닥 가시성 BOTTOM_OBSERVED와 영상별 라벨 관측 상태 DETECTED/NOT_PRESENT/UNREADABLE은 별도 필드다. 바닥이 선명하고 라벨이 없으면 관측은 완료이며 handling_label은 아직 UNKNOWN일 수 있다. 이를 NORMAL이나 촬영 실패로 자동 변환하지 않는다.
- 13종 형상 모델로 N/H/F까지 판독했다고 하지 않는다. 기존 라벨 판독 경로와 검증 결과가 없으면 해당 기능은 NOT_READY로 남긴다. 촬영·인터페이스 연결은 진행할 수 있지만 자동 취급 판정·Panda 적재까지 완료했다고 보고하지 않는다. 새 라벨 모델 학습을 이번 자동 실행 범위에 추가하지 않는다.
- 최종 N/H/F 판독이 unknown인 물체를 N으로 기본 처리하여 Panda에 보내지 않는다.
- 실물 train/val/test는 물리 배치·촬영 세션으로 분리하고 인접 프레임 누출을 막는다. test 결과를 보며 모델이나 임계값을 반복 선택하지 않는다.
- 13종에 다른 프로젝트의 “클래스별20%” 규칙을 적용하지 않는다. 클래스별 인스턴스 수·고유 배치 수·실물 coverage를 각각 확인한다.
- 평가지표에는 클래스별 box/mask 성능, 전체 GT 중 올바르게 식별되고 유효한 중심까지 나온 비율, XY/Z/yaw 오차 분포, 실패 이유, 반복 촬영·실물 집기 성공·소요 시간을 포함한다.
- 일부 성공한 중심의 작은 오차와 전체 성공률을 함께 보고한다. 이전 다색4/43 유효 중심 같은 조건부 결과를 숨기지 않는다.
- ONNX 검증은 PT↔ORT 숫자 일치와 실제 인식 성능을 분리한다. 0검출인데 replay 성공이라는 완료 판정을 하지 않는다. 의도된 빈 프레임은 별도 음성 사례로 정상 처리한다.

ROS Humble Python3.10과 MuJoCo Python3.12 환경을 섞지 않는다. 기존 train interpreter가 다른 프로젝트의 venv를 참조하는 문제는 config에서 경로를 명시해 당장 보존하되, 팀 재현용 환경 요구사항·실제 버전을 남긴다. 현재 작동 환경을 없애거나 numpy/opencv/torch를 일괄 업그레이드하지 않는다.

## 11. 평가 규칙·팀 설계의 충돌 처리

다음 사항은 조용히 덮어쓰지 말고 기존 설계 문서의 한 표로 남긴다.

| 항목 | 과제 또는 이전 자료 | 최신 팀 목표 |
|---|---|---|
| 적재 높이 | 과제150mm 상한 | 팀 문서 고정 상한 없음 |
| 최종 적재 공간 | 과제 내부400×300×150mm | 팀 STL 외곽300×200×40mm 팔레트 |
| 라벨 부착과 관측 범위 | 과제 라벨은 윗면 부착 | 팀 다면 관측은 부착 위치 변경과 다른 요구. 자체 모순으로 분류하지 않음 |
| 바닥 관측 | 기존 시뮬레이션 거울 | NERO 손목 직접 관측 후보 |
| 공급 배치 | 정지한 무작위 공급 | 이전 도면 방향·간격 가정 |
| 좌표 기준 | 이전 도면 depth 광학 중심 | 최종 도면 RGB 광학 중심 |
| 베이스 높이 | NERO/Panda Z10/15mm | 최종 Z15/16mm 모델값 |
| 버퍼 구성 | 기본·보조 총8개 | 최종18개,1–7우선. 사용 순번과 CAD 번호 구분 |

배치 모델은 final_layout_v1의 베이스 높이와 18개 버퍼 표를 쓰고 이전 8개와 섞지 않는다. 이 값은 실측·충돌 검사 전 모델값이다. 라벨은 원 과제의 윗면 부착을 기준으로 하며, 실제 부착 조건이 변경됐다는 근거가 있을 때만 별도 차이를 기록한다.

이 차이 때문에 문서·설정·통신 작업을 중단하지 마라. 공정 옵션으로 분리하고 현재 선택과 확인 필요자를 기록한다. 높이 무제한·팔레트 규격이 평가 규칙으로 승인됐다고 쓰지 않는다. 기존 시뮬레이션 값과 실제 운전·평가 설정을 명시적으로 구분한다.

후속 현장 인수의 첫 목표는 대표 한 물체의 공급→바닥 관측→투입→회전→검사→Panda 인계 기록을 같은 object_id로 연결하는 것이다. 이번 Codex 설정 작업의 완료와 구별한다. 이후 B/C/H 대표,13종,4–6개 반복 공급,18개/22개 순서로 확대한다.

과제 시간은18개/15분,22개/20분이므로 평균 배출 간격의 상한은 각각50초,약54.5초다. 준비·원판 채움/비움·재시도 시간을 포함하면 사용할 수 있는 여유는 더 줄어든다. NERO 집기·바닥 촬영·투입·검사·Panda·회전의 실제 구간 시간을 기록하고 초기부터 병렬 공정을 추가하지 않는다.

## 12. 작업 순서와 완료 조건

### 단계 A — 읽기·경계 확정

실제 패키지 목록, 현재 지침 링크, 실행환경, 기존 API, 현재 데이터와 미완료를 확인한다. 새 파일 제안은 필요한 위치만 제시하고 바로 진행한다. 실제 repository가 없으면 광범위 복사 백업을 만들지 말고 작업 전후 변경 경로·필요한 원본 hash를 기록한다.

### 단계 B — 최소 설정·코드 수정

기존 지침·README·설계문서·공용 config·pbl_interfaces·기존 노드/launch를 수정한다. 현재 source에서 확정한 depth 좌표 문제와 안전한 인계 의미를 먼저 반영한다. 필요시 생성정책/validator/snapshot 문제도 기존 파일 안에서 고친다.

하드웨어가 없으면 보정값·운전값은 미확정으로 두고 실물 명령 경로를 비활성화한다. 소프트웨어 준비는 계속하되 실제 구동 완료라고 쓰지 않는다. 다른 팀 담당 서버가 없다고 임시 서버를 만들어 통합 완료 판정을 하지 않는다.

### 단계 C — 기존 수단으로 검증

변경된 범위와 남은 위험에 필요한 것만 수행한다.

- colcon list로 예상 패키지와 output 제외 확인.
- 변경 패키지와 필요한 의존성만 build. 공용 인터페이스를 바꿨으면 해당 타입을 사용하는 현재 workspace의 소비 패키지도 함께 build·확인. 실제 install의 ros2 pkg executables·interface show·launch 인자 확인.
- 본인 지침·source로부터 새 test 파일/검증 폴더가 늘지 않았는지 작업 전후 목록 대조.
- 기존 데이터·가중치·원본과 train 명령 경로가 보존됐는지 확인.
- depth 변환은 기존 실제 adapter의 진입점부터 canonical RGB depth·CameraInfo 출력까지 통과하는 인라인 입력으로 확인. 비항등 회전+Z 이동, 투영 충돌의 가까운 color Z 선택, 경계·invalid, 누락 extrinsics 거절, 합성 RGB Z 경로 보존을 확인. 독립 helper 검산만으로 실제 adapter 수정 완료라고 하지 않으며 이 결과를 실물 정밀도로 보고하지 않음.
- 인계는 중복 요청, 동일 ID 다른 내용, 오래된 index/보정, 취소, 놓기 후 timeout, 메인·NERO 각각의 재시작 후 HOLD를 확인. 집기 시작·파지 확인·해제 직후의 미완료 intent가 재실행 없이 HOLD가 되는지 기존 상태 기계/인라인 호출로 확인.
- reserve 승인·회전 요청·진입 시작의 순서가 달라져도 회전과 진입이 동시에 허가되지 않는지 확인. 작은 받침의 회전 중 영상·과거 view·다른 slot 완료를 거절하는지 확인.
- 같은 촬영 재전송은 같은 결과, 재촬영은 새 프레임, 과거 attempt 응답은 무시되는지 확인. 외부 응답을 지연해도 상태 조회·예약·촬영·cancel 처리가 계속 가능한지 기존 실행 수단에서 확인.
- 검출과 실제 중심 노드까지 연결한 기존 replay가 가능하면 수행. 실행한 노드·프레임 수·GT 수·유효 중심 비율·거절 이유를 기록.
- 양 PC가 접근 가능하고 실제 통신이 허용된 경우에만 별도 프로세스 양방향 DDS를 확인. 불가하면 한 프로세스 검증과 구별하여 미실행으로 남김.
- 실제 장치 연결·로봇 이송·전체13종·18/22개 운전은 다음 현장 단계로 명시.

문법 확인만으로 기능 검증 완료라고 하지 마라. 검증할 수 없는 외부 의존성 때문에 반복적으로 같은 실패를 실행하거나 대규모 설치를 하지 마라.

### 단계 D — 두 관리자 검토와 수정

구성이 완성된 뒤 cooperative_manager → 주 에이전트 수정 → critical_manager → 주 에이전트 최종 통합 순서로 진행한다. 2차에는 1차 의견을 반영한 실제 수정본을 전달한다. 두 관리자는 읽기와 의견 반환만 하며 파일·설정·장치를 변경하지 않는다.

1. cooperative_manager — 협조적인 관리자: 팀이 바로 구현할 수 있는지, 사용자의 기존 성과를 살렸는지, 책임·순서·인수인계가 쉬운지 검토한다. 좋은 점만 쓰지 말고 가장 적은 수정으로 진행성을 높일 항목을 제시한다.
2. critical_manager — 비판적인 관리자: 물체/slot 혼선, 좌표 오류, 오래된 clear, 재시작·통신 단절·중복 명령, 그리퍼 제약, 데이터 누출, 성능 과장, 불필요한 파일과 추상화를 공격적으로 검토한다.

각 검토에서 문제, 근거, 영향, 수정 제안, 재확인 방법을 적는다. 독립 에이전트를 사용했으면 실제 모델·작업 범위만 기록한다. 한 에이전트의 역할 검토라면 두 사람이 독립 검증했다고 쓰지 않는다.

두 결과를 단순 절충하지 말고 근거가 강한 지적을 채택한다. 필요한 수정 후 해당 위험만 다시 확인한다. 검토용 별도 파일을 만들지 말고 기존 설계 문서·시행착오 안에 통합한다.

### 단계 E — 최종 보고

다음 형식으로 짧고 구체적으로 보고한다.

1. 이번에 실제로 바꾼 것과 그 이유.
2. 변경/추가 파일과 패키지 책임.
3. 기능별 실제 구현 위치·소유자·검증 수단·외부 의존성, 실제 명령·측정 결과 및 미실행 범위. 문서 제안, 로컬 구현, 오프라인 확인, 실제 통신 확인, 실물 확인을 구별하고 이 상태를 위해 새 프레임워크를 만들지 않음.
4. 두 관리자 의견, 채택/미채택 이유, 최종 수정.
5. 사용자가 다음에 실행할 명령과 실제 setup 경로·config·필수 실행 주체·필요 장치·현재 실행 가능 여부. 예시와 실제 실행을 구별.
6. 팀에서 확정할 필수 항목: 실물 말단구·치수, 보정, 인터페이스 소유자, 과제 규칙 충돌.
7. 시행착오.md 최신 표와 실제 산출물의 일치 여부.

최종 응답 전에 불필요하게 만든 파일·빈 폴더·중복 설정·과장된 완료 표현을 확인하고 정리하라. 기존 원본과 이력은 보존한다.

---

## 기술 근거

아래는 이 프롬프트 작성 시 확인한 공식 근거다. 로컬 구현에서는 설치된 버전과 실제 파일을 우선 확인한다.

- Codex 지침 탐색: https://learn.chatgpt.com/docs/agent-configuration/agents-md
- ROS 2 Humble 패키지: https://docs.ros.org/en/humble/How-To-Guides/Ament-CMake-Python-Documentation.html
- ROS 2 Humble 인터페이스: https://docs.ros.org/en/humble/Tutorials/Beginner-Client-Libraries/Custom-ROS2-Interfaces.html
- ROS 2 Humble QoS: https://docs.ros.org/en/humble/Concepts/Intermediate/About-Quality-of-Service-Settings.html
- ROS 좌표·단위 REP103: https://www.ros.org/reps/rep-0103.html
- NERO SDK: https://github.com/agilexrobotics/pyAgxArm
- AgileX ROS 2: https://github.com/agilexrobotics/agx_arm_ros/tree/ros2
- 확인한 depth 정렬 구현: https://github.com/realsenseai/librealsense/blob/v2.56.5/src/proc/align.cpp

