# NERO 인계 계약과 로컬 구현

현재 구현은 **ROS action preflight 서버·메인 상태 구독·예약/촬영 readiness client·NERO 로컬 상태 영속 저장**까지다. 실제 SDK·말단구·TCP·실측 보정·경로가 없어 집기·그리퍼·바닥 자세·놓기·퇴피는 `NOT_READY`로 차단한다. 상대 메인 예약/촬영 서버, 회전대 제어기와 Panda 구현은 만들지 않았다. 실행 노드는 두 service의 읽기 전용 readiness만 요청한다. 실제 바닥 촬영·저장 요청과 물리 단계의 연결은 아직 없으며, 저장·가시성·attempt·물리 관측 검증은 로컬 ledger에서 검사한다.

기존 테스트용 `state.HandoffMachine`은 제거했다. `runtime.NeroLedger`는 실행 노드가 실제 사용하는 NERO task 기록이다. 이 로컬 기록을 메인 전역 slot/회전 상태로 사용하지 않는다.

## 실행과 소유권

| 경로/endpoint | 소유·방향 | 현재 제공 범위 |
| --- | --- | --- |
| `/pbl/robot1/pick_to_inspection` · `PickToInspection` | 메인 client → NERO server | 설치된 `nero_handoff`: 선택 관측 검증, task→object 한 번 저장, 중복/충돌/병행 거절, preflight, NOT_READY result |
| `/pbl/cell/state` · `CellState` | 메인 publisher → NERO subscriber | 실제 구독. 현재 ROS stamp·epoch·main boot·slot/station·index/view 검사. snapshot으로 명령 재실행 안 함 |
| `/pbl/inspection/reserve_input` · `ReserveInput` | NERO client → 메인 server | 노드는 `READINESS_CHECK`만 실제 비동기 호출. 메인 server 외부 의존성 |
| `/pbl/inspection/capture_observation` · `CaptureObservation` | NERO client → 메인 server 제안 계약 | action preflight가 예약 readiness 뒤 촬영 `READINESS_CHECK`를 실제 비동기 호출. 실제 `CAPTURE`·카메라 저장은 외부 의존성과 물리 stop 증거가 필요 |
| `/pbl/robot1/handoff` · `HandoffRecord` | NERO publisher → 메인/운영자 | 5 Hz 상태/현재 boot·phase·custody·intent·마지막 task. 물리 완료 증거를 생성하지 않음 |

운영 코드는 `pbl_handoff/{runtime,node}.py`이며 `setup.py` console_scripts로 `nero_handoff`를 설치한다. 표준 ament_python 구조이며 별도 scripts wrapper·테스트 전용 state.py는 제거했다. 실제 소유자와 실행 경계는 그대로다.

```bash
# 프로젝트 루트에서 사용. 예시이며 실물 동작을 시작하지 않는다.
source /opt/ros/humble/setup.bash
source output/colcon/install/setup.bash
export ROS_LOG_DIR="$PWD/output/runs/handoff/ros_log"
ros2 launch pbl_handoff handoff.launch.py \
  config:="$PWD/config/handoff.yaml" \
  state_path:="$PWD/output/runs/handoff/nero_state.yaml"
```

`config`·`state_path`는 launch 필수 인자다. state 경로는 절대 경로이며 재시작마다 같은 파일을 사용한다. `calibration_id` 기본값은 빈 문자열이다. 실제 측정 카메라/TF/TCP 보정 식별자를 확보하기 전에는 goal이 readiness 조건을 통과하지 않는다. 설정만 채워도 물리 실행은 허용되지 않는다. 노드에는 실제 motion/enable/gripper 호출이 없다. 상태 파일을 삭제하거나 매번 다른 경로를 지정해 HOLD를 해제하는 방법은 사용하지 않는다.

## task와 예약 문맥

메인이 선택 관측의 `task_id`, `observation_id`, `object_center.header`, `calibration_id`, 형태 B/C/H·프로필과 현재 메인 epoch/boot·slot/station·index/view·NERO boot를 보낸다. `object_instance_id`가 비어 있으면 NERO가 UUID를 한 번 정해 task와 함께 기록한다. `publisher_boot_id`는 현재 상태 발행자의 boot이며, 재시작 전 task의 `participant_boot_id`는 원래 값으로 보존한다. 두 boot를 혼동하지 않는다. tracking ID나 클래스 ID를 물리 object ID로 대체하지 않는다.

신규 task의 geometry_id는 B/C/H이며 geometry_profile은 `rgbd_shape_fit_verified_support_plane:`로 시작하는 관측 출처다. B1 등의 자산 ID와 기존 CAD prior는 거절한다.

같은 task ID·같은 goal 내용은 기존 task 결과/진행 상태만 반환한다. 내용이 다르면 `ID_CONFLICT=14`다. 미완료 task 또는 복구 HOLD가 있으면 다른 task는 `BUSY=15`다. action UUID는 중복 제거 키로 사용하지 않는다. 현재 노드는 preflight 결과를 `NOT_READY=13`으로 반환하며, 어느 경우에도 action 성공으로 끝내지 않는다.

`ReserveInput.operation`의 의미는 아래와 같다. 공용 wire 패키지 버전은 `0.4.0`이며 상대와 함께 재생성·재설치해야 한다. `CaptureObservation.operation`, 응답 operation·camera/storage readiness, 초기 취급 라벨 `UNKNOWN`을 추가·정합한 **로컬 제안 버전**이다. 기존 상대 서버가 이를 이미 지원한다고 가정하지 않는다.

- `READINESS_CHECK=2`: 읽기 전용. 예약·점유·회전 허가·슬롯 해제를 변경하지 않는다. 수락 응답은 같은 task/object/관측/보정/epoch/boot/slot/station/index/view를 `handoff`에 돌려주며 `reservation_token=""`, `rotation_locked=false`다. 정지 상태도 응답한다. 실행 노드는 이 작업만 호출한다.
- `RESERVE=0`: 메인이 현재 NERO 투입 단계·큰/작은 받침 정지·Panda 퇴피를 확인하고 예약과 회전 금지를 하나의 원자 전이로 확정한다. token은 task/object/slot/station/index/view/epoch/main boot/NERO boot/보정에 묶인다.
- `VALIDATE_ENTRY=1`: 같은 token·전체 문맥·정지와 회전 금지를 공유영역 진입 직전에 재확인한다. 완료·해제·과거 boot token은 진입 권한이 없다. 로컬 ledger는 만료 token, 다른 문맥, 0.5초 이상 지난 entry 검증을 거절한다. 이 0.5초는 소프트웨어 출발값이며 실물 운전 승인값이 아니다.

같은 `request_id`와 같은 내용은 저장된 같은 결과를 반환하고, 같은 ID에 다른 내용은 서비스 `ID_CONFLICT=7`로 거절해야 한다. 이 메인 측 중복 저장·회전 interlock은 외부 구현 책임이다. 로컬 ledger 검사는 상대 server의 원자성을 입증하지 않는다. 메인 epoch·boot가 바뀌거나 진행 중 slot/station/index/view가 달라지면 로컬 task는 HOLD다. 큰/작은 받침이 움직이거나 예약 중 token 불일치·회전 허용·Panda clear 상실·NERO 투입 단계 이탈이 생겨도 HOLD다. 촬영 응답 대기 중에도 이 조건을 유지한다.

## 놓기·퇴피·점유·촬영

`placed`는 해제/놓기 관측, `arm_clear`는 이번 task의 실제 퇴피 관측, `occupancy_confirmed`는 메인의 별도 점유 관측이다. 로컬 ledger는 세 증거를 순서대로 받으며 최신 arm clear 이후의 메인 점유 확인에서만 `COMMITTED`를 만든다. 명령 수락·trajectory 완료·gripper 수락을 물체 파지/해제/퇴피 증거로 사용하지 않는다. `HandoffRecord.placed_pose_valid=false`인 기본 pose는 좌표로 소비하지 않는다. 현재 노드는 이 증거를 생성하지 않는다.

`CaptureObservation.operation=READINESS_CHECK(1)`는 프레임 획득·파일 저장·예약·점유·회전 상태 변경을 하지 않는다. `attempt_seq=0`, 정지·not_before stamp=0으로 보내고 task/object/token/epoch/boot/slot/station/index/view/보정/capture ID/view role·operation echo를 비교한다. 응답은 camera/storage readiness와 큰/작은 받침 정지를 보고한다. `saved=false`, 빈 URI·image header, `bottom_visible=false`가 필수다. 두 readiness 응답을 모두 통과해도 action은 물리 연동 미완료 `NOT_READY`로 끝난다.

실제 촬영 `CAPTURE(0)` 요청은 부모 task와 별도 `capture_request_id`, 증가하는 `attempt_seq`, 원판/소형 받침 문맥, `view_role=supply_bottom`, 실제 정지 stamp와 안정화 이후 `not_before`를 가진다. 로컬 검사에서는 다음을 모두 요구한다.

- 정확한 task/object/token/epoch/main boot/NERO boot/slot/station/index/view/보정/attempt/view role 일치.
- 정지·안정화 이후, 이전 attempt 영상보다 최신이며 현재 시각보다 미래가 아닌 영상. 과거 attempt의 지연 응답은 거절.
- 저장 성공·비어 있지 않은 저장 URI·바닥 가시성·큰/작은 받침 정지·영상 frame.
- 라벨 관측 `DETECTED/NOT_PRESENT/UNREADABLE`과 물체 취급 `N/H/F/UNKNOWN` 분리. `NOT_PRESENT` 또는 `UNREADABLE`에서 `UNKNOWN`을 유지. 라벨 없음은 유효한 바닥 관측일 수 있다.

동일 attempt 재전송은 저장된 결과를 반환한다. 의도적 재촬영은 새 attempt ID·새 sequence·새 영상이 필요하다. 실패 후 설정한 최대 횟수를 넘으면 물체를 유지한 채 HOLD다. 촬영을 통과해도 취급 UNKNOWN을 N으로 바꾸거나 Panda 자동 적재를 허가하지 않는다. 현재 카메라 저장 사실은 외부 서버 응답의 계약을 검사할 뿐, 이 노드가 파일 저장을 수행하거나 원격 URI를 확인한 것은 아니다.

## 영속 저장·취소·시간·QoS

`NeroLedger`는 task→object, 예약 문맥, phase, `SUPPLY/GRIPPER/SLOT/UNKNOWN` custody, intent, 관측, attempt·결과를 고정 경로 YAML에 저장한다. 같은 stem의 legacy JSON은 읽기만 하며 원문 SHA를 기록하고 가져온다. 3형태 schema가 없는 과거 task는 완료 여부와 무관하게 재동작 없이 복구 필요로 남긴다. 같은 디렉터리 임시 파일의 fsync → atomic replace → 디렉터리 fsync를 사용하며 실제 경로로 정규화한 state 경로별 배타 파일 lock으로 symlink를 통한 중복 소유도 거절한다. 저장 실패는 메모리 상태도 HOLD로 묶고 그 프로세스의 후속 전이를 금지한다. 저장 실패를 성공 결과로 숨기지 않으며 메인 전역 상태를 대신 저장하지 않는다.

물리 호출자는 PICK/BOTTOM_VIEW/PLACE/CLEAR 명령 전에 ROS 시각과 intent 기록을 완료해야 하고, 그 intent보다 엄격히 이후인 실제 관측으로 confirm을 기록해야 한다. 같은 단계·증거 ID·관측 시각의 재전송은 상태를 다시 전이하지 않는다. 증거 ID 재사용·내용 변경·HOLD 뒤 지연 증거는 거절한다. 현재 런타임은 명령 호출자가 없어 해당 전이는 오프라인 검사에서만 사용한다. NERO 재시작은 항상 새 boot와 전역 HOLD로 시작하고 새 작업을 금지한다. 완료 task는 기존 결과 조회만 가능하며 미완료 task는 HOLD다. intent를 재실행하지 않고, PICK/PLACE intent가 중단됐으면 custody는 UNKNOWN이다. 메인 재시작/epoch 변경도 HOLD다. 현재 복구 해제 API는 제공하지 않으며, 실물 물체·팔·slot·원판을 대조하고 메인과 재동기화하는 인수 절차가 남아 있다.

서비스 대기는 ReentrantCallbackGroup·4-thread executor와 비동기 future/timer를 사용한다. 외부 대기 중 ledger lock은 잡지 않는다. cancel·상태 구독·5 Hz 상태 발행은 처리할 수 있다. readiness 두 호출의 총 timeout은 로컬 `time.monotonic()`으로 계산하며 기본 2초와 goal timeout 중 작은 값이다. poll/상태 타이머도 steady clock을 사용해 ROS 시간이 멈춰도 timeout과 상태 발행이 동작한다. timeout/취소는 token 해제나 전원 차단을 하지 않는다. 현재는 물리 호출이 없으므로 취소 결과도 그 범위에서만 낸다.

ROS stamp는 관측 신선도·순서를 비교한다. 0·부울·실수·NaN timestamp를 물리 증거로 수락하지 않는다. 기본 관측 유효시간은 0.5초, main snapshot 유효시간은 2초다. snapshot은 수신 monotonic 나이와 ROS stamp 나이를 모두 검사하며, 같은 stamp 재전송으로 heartbeat 수신시각을 갱신하지 않는다. 역순 stamp·같은 stamp의 다른 내용도 거절한다. PC 시각 동기화와 카메라 clock 대응은 현장 확인 사항이다. 센서 데이터는 기존 producer QoS를 유지하고 작업 service/action은 reliable/volatile, 상태 `CellState/HandoffRecord`는 reliable/transient_local/depth1이다. 저장된 snapshot은 재실행 명령이 아니다. 실물 환경과 bag 재생의 use_sim_time을 섞지 않는다.

## 이번 소스 감사와 검증 범위

이번 감사는 기존 파일을 재사용해 촬영 readiness client의 실제 실행 경로, 취급 라벨 `UNKNOWN`, wire `0.3.0`을 연결했다. ledger에서는 intent 이전의 물리 관측 수락, 촬영 대기 중 interlock 누락, 예약 호출로 물리 단계 되돌리기, 저장 실패 후 후속 진행, symlink 상태 경로의 중복 소유를 차단했다. 완료/NOT_READY task 결과는 NERO 재시작 뒤에도 조회할 수 있지만, 전역 startup HOLD는 유지하며 새 작업은 BUSY다. 저장까지 확정된 완료 task는 늦은 취소·오류로 되돌리지 않는다. 이번 종료 전이 저장이 실패하면 해당 task도 HOLD/RECHECK로 남기며 이전에 저장된 완료 결과는 보존한다. 같은 stamp에 내용이 다른 메인 snapshot은 기존 정지 캐시를 무효화하고 진행 중 task를 HOLD로 둔다.

2026-12-04 00:33 KST, 기존 `src/pbl_handoff/test/check_contract.py`를 source 우선으로 실행해 **34/34, 38.736초, 실패/오류 0**을 확인했다. [소스 검사 결과](../runs/migration/current-handoff-contract-source.json), [로그](../runs/migration/current-handoff-contract-source.log). 이 실행의 generated type/CDR 부분은 당시 설치본을 사용했으므로 새 wire `0.3.0` 생성·설치 확인으로 사용하지 않는다. 새 operation/readiness 필드·`UNKNOWN` 기본값까지 생성한 통합 빌드 후 재실행도 34/34·38.866초 통과했다. [설치 wire 검사](../runs/migration/current-handoff-contract.json), [실제 단일 프로세스 action과 지연 Future 검사](../runs/migration/current-action.json). 이후 관리자 의견으로 저장 실패·snapshot 충돌·최초 저장 실패 action 응답을 보강해 4개 실패주입을 통과했다. [수정 후 검사](../runs/migration/current-review-check-retest.json). Python AST 파싱은 별도로 통과했다. 신규 테스트 파일·검증 디렉터리·가짜 메인 서버는 만들지 않았다.

아래는 과거 검사 이력이며 현재 테스트 소스는 제거되어 있다.

과거 검증의 테스트 소스는 사용자 요청으로 제거했다. 아래 과거 결과 파일은 보존하며 현재 재실행 명령으로 사용하지 않는다.

새 wire 타입은 메인 담당 PC와 함께 맞춰야 한다. NERO 실행 노드는 물리 드라이버·말단구·실측 보정·TCP·경로·관측기가 없는 상태에서 readiness 이후에도 `NOT_READY`를 반환한다. 메인 예약/촬영 서버·CellState heartbeat·다중 PC DDS·실물 구동은 이번 오프라인 검사로 확인하지 않았다.

## 이전 구현의 검증 증거와 남은 외부 의존성

이 절의 수치는 이번 감사 전 보존된 실행이다. 당시 두 패키지 targeted colcon build가 성공했고 기존 계약 검사는 **27/27** 통과했다. 최종 설치본 실행은 28.575초, 실패/오류 0이다. 최종 `pbl_handoff` 단독 재빌드는 30.3초에 끝났고 source와 설치본 `node.py/runtime.py`가 바이트 일치한다. [현재 계약 결과](../runs/migration/handoff-contract.json), [전체 검사 로그](../runs/migration/handoff-contract.log), [빌드 로그](../runs/migration/handoff-build.log)를 보존했다. 중간 빌드와 최종 재빌드를 같은 로그 뒤에 누적했다.

실제 rclpy action server/client를 같은 프로세스에서 연결해 3개 goal을 보냈다. 첫 요청은 main snapshot 부재로 `NOT_READY=13`, 같은 내용 재요청은 같은 object ID·결과, 내용 변경은 `ID_CONFLICT=14`였다. 물리 호출 0회, 실제 메인 service 호출 0회다. [action 결과](../runs/migration/handoff-action.json), [실패와 수정 후 성공을 보존한 로그](../runs/migration/handoff-action.log). 이 확인은 단일 프로세스이며 네트워크 UDP 생성 거절 로그가 있어 다중 PC DDS 증거로 사용하지 않는다.

첫 action 검사에서 NERO 노드 helper `_context`가 rclpy Node 내부 Context 속성과 충돌해 TypeError가 났다. `_check_context`로 변경하고 예기치 않은 action 예외도 명시적인 실패 code를 반환하도록 수정한 뒤 같은 3요청을 재실행해 통과했다. 첫 launch 인자 확인은 기본 `~/.ros/log`가 읽기 전용이라 실패했다. 기존 실행 로그 경로를 `ROS_LOG_DIR`로 지정해 재실행했고 `config`, `state_path` 두 필수 launch 인자를 확인했다. [launch 확인 로그](../runs/migration/handoff-launch.log), [설치 executable](../runs/migration/handoff-executables.log).

실행 수치와 명령은 아래 기존 검증 증거와 이번 `output/runs/migration/handoff-*.log/json`에 연결한다. 새 테스트 소스는 만들지 않고 기존 `src/pbl_handoff/test/check_contract.py`를 확장했다. 생성 wire type/CDR·오프라인 전이·원자 저장·동일ID 충돌·재시작 HOLD·과거 index/view/token·촬영 attempt/저장/가시성·놓기/퇴피/점유 분리를 검사한다. 문법 확인과 기능 검사를 구분하며 실제 실행 결과는 후속 기록에 적는다.

메인 READINESS_CHECK/예약/VALIDATE_ENTRY/촬영 서버, main CellState publisher, 실제 NERO SDK·펌웨어·말단구·보정·TCP·경로·파지 센서/관측, 카메라 serial 소유권·저장 및 N/H/F 판독이 남은 의존성이다. 별도 프로세스 양방향 DDS·다중 PC·실물 이동·전체 셀 공정은 아직 확인하지 않았다. 과거 17/17 결과를 이번 수정본의 결과로 옮겨 쓰지 않는다.

---

# 기존 오프라인 구현과 검증 이력

경로는 저장소 루트 기준이다. 일반 Python 예시는 `PYTHONPATH="$PWD/src/robot1"`를 사용하고, ROS 예시는 underlay·overlay를 source한 뒤 이 소스 경로를 기존 `PYTHONPATH`에 추가한다. `기존 실행 발췌`는 보존된 결과를 설명하는 명령이며, 새 실행에서는 출력 경로를 새로 정한다. 이미 존재하는 YOLO export·bag 경로는 재사용하지 않는다.

과거 메모리 상태 기계의 상세 전이와 17/17 검사 결과는 [시행착오](../../시행착오.md)와 [당시 결과](../runs/handoff/contract.json)에 보존한다. 이 API의 소스는 제거되었으며 현재 실행은 위의 영속 NERO 런타임을 사용한다.
