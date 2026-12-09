# Robot 1 · 작업대 상부 RGB-D 인식

연구 목적·방법 선택 이유·이론적 근거·검증 결과·후속 실험은 [랩미팅 연구보고](output/docs/mujoco-learning.md#랩미팅-연구보고)에 정리한다. 보고 기준은 2026-12-10이며 합성 학습 준비 결과와 실제 D435 성능 평가를 구분한다. 아래 기존 안내는 작성 당시의 기록을 포함하므로 현행 수량·학습 설정·모델 선택·완료 범위는 연구보고의 기준 시점과 대상 소스를 함께 확인한다.

[Shape part·Label part 학습 및 실행 방법](output/docs/mujoco-learning.md#shape-part와-label-part의-학습실행-절차): 두 가중치의 역할과 분리 근거, 각 학습·평가 명령, 파일 추론 및 D435 결합 미리보기, 결과 해석을 정리했다.

현재 사용자 실행 순서는 **label(N/H/F) 먼저**다. 준비된 GT 물체 crop을 사용하므로 신규 shape 학습을 기다릴 필요가 없다. 아래는 이번 dry-run에서 확인한 불변 데이터로 시작하는 명령이다. 학습 입력·초기화 검사는 통과했으며, 도구 실행 환경에서는 NVIDIA 드라이버 통신을 확인하지 못했다. 실제 학습 터미널에서 `nvidia-smi`가 성공하면 학습을 시작한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
nvidia-smi && bash src/robot1/scripts/train.sh --target handling \
  --data output/datasets/prepared/accumulated-handling-5428dd7c4217eb802f25/data.yaml
```

출력은 `output/runs/handling/`의 새 run에 저장된다. 같은 명령에 `--dry-run`을 붙이면 학습 없이 입력을 다시 확인한다. 상세 평가·가중치 지정 방법은 위 문서의 Label part를 따른다.

상부 카메라 아래의 500 × 350 mm 상판에 정지한 물체 4–6개를 놓고 B/C/H 3가지 형태를 인스턴스 분할한다. B1–B6/C1–C4/H1–H3은 크기가 다른 13개 STL 자산이다. 35 mm 스티커 15종은 제공된 스티커 PDF에서 가져와 물체 ID와 독립적으로 윗면에 배정한다. 별도 N/H/F 검출의 학습·파일 추론 경로가 있으며 라벨 모델 학습은 사용자 실행 단계다. [설계 원문](assets/reference/IC_PBL_Robot1_Design_20261201.pdf)

## 처음 사용하는 순서

**clone한 뒤에는 필요한 라이브러리를 각자 설치한다.** 설치 파일을 Git에 함께 올리지 않는다. 다운로드 목록과 실행 순서는 [다운로드·설치 안내](output/docs/dependencies.md#clone-후-다운로드와-설치)에 있다. 기준 환경은 Ubuntu 22.04 x86-64이며, ROS는 Humble/Python 3.10, 학습은 `/usr/bin/python3`, MuJoCo는 별도 Python 3.12 환경을 사용한다.

| 사용할 기능 | 준비할 항목 |
| --- | --- |
| 학습·ONNX export | [learning.txt](config/requirements/learning.txt)의 패키지 다운로드 → 사용자 Python 경로에 설치 |
| MuJoCo 합성 수집 | [mujoco.txt](config/requirements/mujoco.txt), Python 3.12 → 기존 `prepare_mujoco.sh fetch` → `install` |
| ROS 인식·인계·replay | ROS 2 Humble, `package.xml` 의존성, 외부 YOLO C++/ONNX Runtime 설치본 → 직접 colcon 빌드 |
| 실물 카메라·NERO | 실제 장치에 맞는 RealSense·AgileX 드라이버와 보정. 설치 안내에서 별도로 확인 |

`.gitignore`는 `.venv*`, `.runtime`, `.cache`, 설치 라이브러리, wheel/deb, 빌드 결과와 자격증명을 제외한다. **소스·원본 자료·가중치·보정·문서는 포함 대상이며 `output/datasets/`는 Git에서 제외**한다. 원본·prepared·train/val/test·current 링크를 포함한 데이터셋은 로컬에 보존하고 native Ubuntu로 별도 전송한다. 학습/수집/ROS 노드는 설치만으로 시작되지 않으며 사용자가 실행한다. 이미 준비된 다른 장비의 venv나 `install/`을 복사하지 말고 새 장비에서 다시 설치·빌드한다.

업로드 전 프로젝트 루트에서 아래 읽기 명령으로 확인한다.

```bash
git status --short
# 출력이 없으면 현재 추적 파일 중 ignore 대상이 없다.
git ls-files -ci --exclude-standard
```

이미 추적된 데이터셋은 `.gitignore`를 추가하는 것만으로 이전 commit에서 빠지지 않는다. 사용자 최신 결정은 데이터셋을 GitHub에 올리지 않는 것이다. 기존 가중치·bag·이미지 자료의 LFS 설정은 유지하며, 이를 받은 사람은 `git lfs pull`로 해당 원본을 받는다. 데이터셋은 별도 전송 후 기존 prepare 절차로 현재 장비의 절대 경로를 갱신한다.

### 데이터셋 제외와 현재 Git 상태

현재 업로드 정책은 `output/datasets/` 전체 제외다. `.gitignore`에 반영했으며 원본·prepared·학습 분할과 current 링크는 로컬에 보존한다. 이미 추적된 파일은 ignore만으로 index에서 빠지지 않으므로 별도 추적 해제가 필요하다.

2026-12-05 이번 확인 도중 기존 push가 완료되어 GitHub main이 `4330ce9a841b8c55b2f7850e85bda76b490db098`로 갱신됐다. 이제 뒤의4개commit은원격에도있다. 따라서앞서원격이첫commit일때안내했던reset후일반push절차는현재상태에그대로사용하지않는다. 기존이력을보존하고datasets추적만해제할지,첫commit이후이력까지교체할지는사용자확인대상이다. `.git`삭제·reset --hard·git clean은사용하지않는다.

LFS 변환 후 이미지·모델이 pointer로 남은 것을 확인해 로컬cache에서 `git lfs checkout`을 실행했다. 현재HEAD의LFS33,098경로를확인하여잔여pointer0/크기불일치0,대표모델·원본shard·스티커의SHA일치를확인했다. dataset관련LFS경로는32,539개다. 복원은다운로드없는로컬파일복사이며,이세션의`.git`읽기전용으로index갱신및mixedreset은실패했다. 실제관측은 [복원기록](output/runs/migration/git-push-http500.yaml)과 [시행착오](시행착오.md)에남겼다.

HEAD기준dataset제외대상은61,200경로다. 남는일반Git약12.9MiB와고유LFS약478.7MiB는가중치·bag·실행결과등이다. 따라서dataset제외만으로모델전송까지없어지는것은아니다. 기존로컬Git/LFS cache는임의로삭제하지않으며,서버에이미올라간LFS객체의할당량정리도현재작업에서수행하지않았다.

### GitHub 업데이트 방식

로컬파일저장과commit은로컬작업이며 **push가성공한뒤GitHub main에반영**된다. 처음조회에서는첫commit에머물렀지만이번확인도중기존push가완료되어최신commit반영을확인했다. 별도자동push프로그램이나저장시자동업로드hook은추가하지않았다. 이후업데이트는프로젝트루트에서 `git add -A` → `git commit -m "변경 설명"` → `git push` 순서로한다. datasets는ignore로제외되며source/config/model변경중원하는내용을staged목록에서확인한다.

[구현·설정·실행 안내서 PDF](output/docs/robot1-implementation-guide.pdf) · [편집 가능한 Markdown](output/docs/robot1-implementation-guide.md)

[프로젝트 전체 시행착오·작업 이력](시행착오.md)에는 요구사항 변경, 실패와 수정, 실행·검증 결과, 앞으로 진행할 작업을 누적 기록한다.

| 경로 | 내용 |
|---|---|
| `src/` | colcon이 검색하는 ROS 2 패키지. 합성·학습 도구는 `robot1`, 메시지·중심 추정·replay·인계는 `pbl_*` 네 패키지 |
| `config/` | 카메라·장면·생성 횟수 설정, 과제 치수표, MuJoCo 설치용 requirements |
| `assets/` | 제공받은 PDF와 STL 원본은 `reference/`, 스티커 텍스처는 `stickers/` |
| `output/datasets/` | RGB-D shard, manifest, 데이터셋별 QA, YOLO 이미지와 라벨 |
| `output/runs/` · `output/docs/` | 학습 모델·replay·실측 로그와 보고서 |
| `output/colcon/` | 빌드·설치·로그. ROS 환경은 `install/setup.bash`로 불러온다 |

## 프로젝트 Codex 설정과 후속 작업

지속 규칙을 `agents.md`에 병합하고 `AGENTS.md → agents.md` 링크를 유지했다. 설정 작업에서는 **프로젝트 Codex 설정과 지정 Astra 1M 프로필 적용**을 다뤘다. 첫 문구·10개 원칙·설정/구현 분리 규칙을 보존했다. 2026-12-04 사용자가 WORK를 별도 전달하여 ROS 로컬 통합 작업을 시작했다. 설정 미적용 상태와 ROS 구현 상태는 아래에서 구분한다.

현재 프로젝트 `.codex`와 `CODEX_HOME`은 읽기 전용이며 아래 TOML 4파일은 없다. 이전 쓰기 시도의 `Read-only file system (Errno 30)`은 [시행착오](시행착오.md)에 남아 있고, 이번에는 경로·권한을 확인한 뒤 재시도하거나 우회하지 않았다. 준비본의 문법 검사와 실제 설정 로딩을 구분한다.

| 적용 대상 | 준비된 설정 | 상태 |
|---|---|---|
| `agents.md` (`AGENTS.md` 링크) | 기존 원문·추가 규칙 보존, 별도 요청된 Astra 프로필만 예외 허용 | 본문 반영, 새 세션 로딩 미확인 |
| `.codex/config.toml` | `project_doc_fallback_filenames = ["agents.md"]`, `[agents] enabled = true` | 쓰기 차단 |
| `.codex/agents/cooperative_manager.toml` | 1차 협조적 검토, `gpt-6.1-sol/xhigh` | 쓰기 차단 |
| `.codex/agents/critical_manager.toml` | 2차 비판적 검토, `gpt-6.1-sol/xhigh` | 쓰기 차단 |
| `$CODEX_HOME/astra-1m.config.toml` | 정수 `model_context_window = 1000000` 하나, 모델 고정 없음 | 쓰기 차단 |

기존 준비본은 이번 배포본과 바이트가 같다: [프로젝트 config](output/restructure/robot1_codex_setup_20261203/robot1_codex_setup/project/.codex/config.toml) · [협조적 역할](output/restructure/robot1_codex_setup_20261203/robot1_codex_setup/project/.codex/agents/cooperative_manager.toml) · [비판적 역할](output/restructure/robot1_codex_setup_20261203/robot1_codex_setup/project/.codex/agents/critical_manager.toml) · [Astra 프로필](output/restructure/robot1_codex_setup_20261203/robot1_codex_setup/profiles/astra-1m.config.toml). 네 파일의 TOML 문법·필수 필드를 확인했다. 설치된 CLI는 0.173.0이며 `--help`에서 별도 `<name>.config.toml` 프로필 형식을 확인했다. 실제 역할 발견·프로필 로딩은 미확인이다.

남은 네 파일은 해당 경로에 쓰기가 허용된 환경에서 기존 내용을 다시 확인하고 관련 키만 병합한다. 전역 기본 `config.toml`과 권한·신뢰 설정은 바꾸지 않는다. **프로젝트 루트에서 새 Codex 세션 시작 → 지침·설정 발견 상태 확인 → 구현할 때 별도로 WORK 프롬프트 전달** 순서로 사용한다. 별도 협업 도구를 통한 관리자 검토는 프로젝트 역할 파일 로딩 증거가 아니다.

Astra 프로필 적용 후 프로젝트 루트에서 사용할 명령 예시다. 아래 명령은 이번에 실행하지 않았다.

```bash
codex --profile astra-1m --model gpt-6.2-astra
# 또는 현재 계정에서 제공되는 모델 선택
codex --profile astra-1m --model gpt-6-astra
```

두 Astra ID와 `gpt-6.1-sol/xhigh`는 현재 협업 도구에 노출되어 있다. CLI 계정의 가용성과 세션 실효값은 별도로 확인한다. 이 프로필은 선택한 세션에 적용되며 `*-astra` 자동 매칭 정책이 아니다. 1M은 1,000,000 토큰 설정값이며 모델·계정 한도를 늘리지 않는다. 프로젝트·CLI 설정이 우선하므로 충돌 시 해당 실행에만 `-c model_context_window=1000000`을 덧붙일 수 있다. 현재 프로젝트 config는 없어 그 파일의 충돌은 없지만 상위 계층·CLI override와 실효 컨텍스트는 미확인이다. 자동 압축 임계치는 추가하거나 바꾸지 않았으며, 다른 계층의 기존 값이 있으면 실제 압축 시점에 영향을 준다. 두 Sol 검토자의 컨텍스트 상속도 미확인이다.

### 나중에 원하는 작업을 시작할 프롬프트

아래에서 `이번 목표`를 원하는 작업으로 바꿔 전달한다. ZIP 전체 WORK 구현을 원할 때만 그 범위를 목표에 적는다.

```text
이 Robot 1 프로젝트에서 다음 목표를 진행해.
이번 목표: [원하는 작업과 완료 기준]

1. 실제 프로젝트 루트, AGENTS.md의 링크 대상, 시행착오.md의 최신 상태를 먼저 읽어.
   프로젝트 .codex 설정과 두 관리자 역할의 적용 여부도 확인해.
   설정이 미적용이면 전달한 배포본의 project/.codex에서 관련 키만 병합해.
   전역 설정·Astra 프로필·권한 정책은 바꾸지 말고, 쓰기 차단은 우회하지 마.
2. 이번 목표가 설정인지 ROS 구현인지 구분해. 프롬프트/설정 파일이 존재한다는
   이유만으로 전체 WORK를 실행하지 말고, 내가 지정한 범위만 완수해.
   ROS 구현을 요청했다면 전달한 WORK_PROMPT.md와 reference 설계를 읽고
   실제 코드·자료와 대조해 해당 목표에 필요한 부분을 적용해.
3. 기존 다섯 패키지, config/assets/output 구조, 3가지 형태 클래스·13개 치수별 자산과 흑백 정책,
   데이터셋·가중치·학습 명령·원본 자료를 재사용해. 새 테스트 파일을 만들지 마.
   이미 승인한 통상적인 수정은 재확인 없이 진행해.
4. 실물 보정·말단구·외부 서버가 없는 기능은 정확히 표시하고 가능한 로컬 작업은
   계속해. 학습·대량 생성·실물 구동은 내가 해당 실행을 요청했을 때만 시작해.
5. 필요한 기존 검사로 검증하고, 시스템/실행 변경은 협조적 검토 → 수정 →
   비판적 검토 순서로 확인해. 두 검토자는 gpt-6.1-sol/xhigh를 사용해.
6. 실제 변경·명령·결과·실패·미완료를 시행착오.md에 한국 시간으로 누적해.
   마지막에 완료 범위, 남은 의존성, 내가 다음에 실행할 명령을 알려줘.
```

재사용 대상과 이전 미완료 문제는 [시행착오](시행착오.md)에서 확인한다. 최신 배치도·NERO 매뉴얼·팀 workflow 원본은 현재 프로젝트에서 발견하지 못했으므로 ZIP 요약과 실측 자료를 구분해야 한다. 이후 ROS 구현에서는 현재 native depth→RGB Z 변환과 NERO 영속 ledger를 재사용·보강했다. 실제 장치 보정·이송과 메인 서버는 미완료다.

## ROS 통합의 현재 실행 범위

기존 다섯 패키지에서 native 깊이→RGB 광축 Z 변환, 중심 출력 launch, NERO action 사전 확인과 상태 저장을 연결한다. `nero_handoff`는 메인의 상태·예약/촬영 준비를 확인하고 **NOT_READY로 종료**한다. 실제 집기·놓기·퇴피·회전은 현장 드라이버와 보정 연결 이후 단계다. 계약·소유자·실행 조건은 [인계 문서](output/docs/handoff.md), 팀 차이와 인수 순서는 [인수인계서](output/docs/robot1-implementation-guide.md#13-팀-통합-설계와-현장-인수)에 모았다. 최신 운영 기준은 Markdown이며 기존 PDF는 2026-12-03 시점의 배포 기록이다.

ROS는 가상환경 없이 **전역 `/usr/bin/python3` 3.10.12 + Ubuntu 22.04/Humble**로 실행한다. 학습은 기본 `/usr/bin/python3`에서 사용자 site의 학습 라이브러리를 사용하고, ROS는 `PYTHONNOUSERSITE=1`로 시스템 라이브러리를 사용한다. MuJoCo `.venv-mujoco`는 별도3.12 환경이다. venv/conda가 활성화돼 있다면 먼저 `deactivate`/`conda deactivate`로 종료한다.

프로젝트 루트의 ROS 전용 터미널에서 아래 명령을 직접 실행한다. 두 번째 source는 기본적으로 이웃 `avsim-assignment`의 공유 YOLO/ORT 설치본이다. 새 PC에서 위 설치 안내의 `robot1-deps`를 사용했다면 먼저 `export ROBOT1_YOLO_SETUP="$(dirname "$PWD")/robot1-deps/install/setup.bash"`로 지정한다. 기존 설치본을 재사용하며 ROS용 venv를 만들지 않는다.

```bash
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
source /opt/ros/humble/setup.bash
source "${ROBOT1_YOLO_SETUP:-../avsim-assignment/ros2_ws/install/setup.bash}"
/usr/bin/colcon list
PYTHONPATH="/usr/lib/python3/dist-packages:$PYTHONPATH" /usr/bin/colcon build
source output/colcon/install/setup.bash
/usr/bin/python3 -B src/robot1/scripts/check_dependencies.py
ros2 launch pbl_handoff handoff.launch.py \
  config:="$PWD/config/handoff.yaml" \
  state_path:="$PWD/output/runs/handoff/nero_state.yaml"
```

현재 전역 pip의 setuptools80.9.0과 Ubuntu packaging21.3 조합은 colcon에서 충돌했다. 위 빌드 명령의 PYTHONPATH는 해당 프로세스에서만 Ubuntu setuptools59.6.0/packaging21.3을 우선하며 전역 설치나 학습 Python은 바꾸지 않는다.

`config/colcon_defaults.yaml`이 신규/기존 CMake의 Python 변수 둘 다 `/usr/bin/python3`로 지정하고 산출물을 `output/colcon`에 유지한다. `PYTHONNOUSERSITE=1`은 사용자 pip 패키지가 시스템 NumPy/OpenCV를 가리는 것을 막는다. 명령은 현재 터미널에만 적용하며 전역 셸 설정을 변경하지 않는다.

Windows의 `\\wsl.localhost\Ubuntu-22.04\home\jelly\workspace\avsim-assignment`는 WSL의 `/home/jelly/workspace/avsim-assignment`다. 해당 프로젝트도 전역 ROS 환경에서 사용할 수 있다. **[두 프로젝트별 실행·진단·의존성 안내](output/docs/dependencies.md#전역-ros와-avsim을-함께-사용)**에 직접 source/build 명령을 정리했다. 두 프로젝트를 동시에 실행하려면 같은 `/yolo/cam0/detections`가 섞이지 않도록 ROS domain 또는 namespace를 따로 정해야 한다. 이번 작업에서 기존 네트워크/domain 값은 바꾸지 않았다.

첫 source는 Humble 도구·기본 패키지를, 두 번째는 이 장비의 YOLO 의존성을 등록한다. `colcon list`로 패키지를 보고, `colcon build`는 소스를 `output/colcon/build`와 `install`로 빌드·설치한다. 마지막 source로 이번 설치본을 현재 터미널에 등록한다. 새 터미널에서는 source를 다시 실행하고, 소스를 수정했을 때 build 후 overlay를 다시 source한다.

위 launch는 실제 로봇 드라이버를 시작하지 않는 로컬 서버다. 같은 `state_path`를 재사용하며 재시작 HOLD를 파일 삭제로 해제하지 않는다. 상태 파일은 build 산출물과 별개다. 카메라/YOLO 입력 대기는 [인식 launch](output/docs/perception-ros.md#설치-launch로-연결)를 사용한다. `camera_profile`을 지정할 때 native depth K/D·scale·depth→color extrinsics가 필요하고 16UC1은 검증한 `depth_unit_m`도 전달한다. RGB CameraInfo만으로는 실물 adapter를 준비할 수 없다.

## 사용자 담당 파트의 현재 준비

사용자 담당인 공급 인식·카메라 보정·YOLO 준비를 먼저 보완했다. NERO 공급→검사대 투입의 실제 팔·말단구 동작은 장치/펌웨어·TCP·실측 경로가 필요한 다음 단계다. 메인·Panda·회전대 구현을 이 작업에 포함하지 않았다.

| 기능 | 현재 사용 가능 범위 |
| --- | --- |
| 공급 합성 장면 | 빈 판(0개), 마지막1–3개, 같은 형상 복수 인스턴스. CPU/MuJoCo·export·QA 연결. 기본4–6개/고유자산 배치 유지. 클래스는 B/C/H 3개 |
| 카메라 외부보정 | 기존 평면 피팅 + 피팅에 쓰지 않은 독립점의 두 높이별 XY/Z/방향 오차. 사용자가 명시한 수용 기준으로만 판정. 실측 입력이 없으면 NOT_READY |
| 예측 중심 평가 | 정상 빈 장면, 빈 장면 오탐, 물체가 있는데0검출을 분리 집계. 같은 클래스도 instance별1:1 매칭 |
| 학습 연결 | 수집 종료 후 export·current 자동 갱신. train.sh가 최신 준비 데이터와 정상 완료 best.pt 선택. 사용자 직접 실행 |

공급 상태별 새 장면을 3D 창과 PNG로 확인할 때 사용할 명령이다. **새root의30장 동작 확인 예시**이며 자동 실행하지 않았다. 이 소량검사를3가지 형태·13개 자산 전체 성능으로 해석하지 않는다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh live \
  --trials 30 --variants 1 --min-objects 0 --max-objects 6 \
  --asset-sampling with_replacement \
  --out output/datasets/mujoco/supply_boundary
```

같은 정책으로 이어 수집할 때는 목표만 늘린다. 정책을 바꾸면 다른root를 사용한다. 기존3731장root에 새정책을 섞지 않는다. 소량 계약 확인은 `robot1.qa --boundary-only`, 최종 학습본 확인은 기본QA와 `robot1.export --require-complete`로 구분한다. 설치·환경 재준비는 필요 없다. [생성·QA·export 사용법](output/docs/dataset.md)

카메라는 실제 활성 프로필과 측정점을 확보한 뒤 [보정 입력 형식](output/docs/camera.md#장착-높이와-외부보정)에 맞춰 기존 `robot1-mount`를 사용한다. 평면 피팅의 작은 pixel RMS와 독립 검증을 구분하고, 두 높이의 방향 오차가 상쇄돼 합격하지 않도록 각각 확인한다. 이 결과가 NERO/Panda base·TCP 보정을 대신하지 않는다.

## 학습 패키지 다운로드와 native 이전

새 PC의 다운로드·설치는 [다운로드·설치 안내](output/docs/dependencies.md#clone-후-다운로드와-설치)를 따른다. [learning.txt](config/requirements/learning.txt)의 wheel을 먼저 받고 `/usr/bin/python3 -m pip install --user`로 사용자 경로에 설치한다. ROS는 `PYTHONNOUSERSITE=1`로 학습 패키지와 분리한다. MuJoCo만 별도 Python 3.12 환경을 사용한다.

현재 개발 환경은 WSL이며 native Ubuntu에서의 신규 설치·빌드는 별도로 확인해야 한다. `robot`을 clone해도 OS·ROS·공유 YOLO/AVSim 환경은 자동 설치되지 않는다. 기존 PC에서 관측한 라이브러리 버전과 실패·해결 기록은 [시행착오](시행착오.md)에 보존한다. 다운로드 캐시를 Git에 포함하거나 기존 venv를 복사하지 않는다.

`train.sh`의 기본 Python은 `/usr/bin/python3`이며 `LEARN_PY`는 다른 interpreter를 명시할 때만 사용한다. 실제 데이터·초기 가중치가 준비됐는지 먼저 `--dry-run`으로 확인하고 학습은 사용자가 시작한다.

## 학습 코드는 여기서 수정

**[src/robot1/robot1/learning.py](src/robot1/robot1/learning.py) 파일 최상단의 `TRAIN_PARAMS`**가 학습 설정 원본이다. `train.sh`는 이 소스를 직접 실행하므로 값을 고친 뒤 같은 명령을 실행하면 된다. 설치된 `ros2 run robot1 ...` 명령을 사용할 때는 소스 수정 후 직접 `colcon build --packages-select robot1`과 overlay source가 필요하다. 중복 설정이던 `config/train.yaml`은 제거했다.

현재 기본 학습 Python의 Ultralytics는 **8.4.226**이다. 설치 버전의 segmentation 학습·검증 옵션과 초기화 경로를 상단에 모았다. `epochs`, `batch`, `imgsz`, `optimizer`, `lr0`, `lrf`, `momentum`, `weight_decay`, warmup, loss, 증강, mask, 장치와 검증 설정을 설명 주석과 함께 수정할 수 있다. `optimizer="auto"`이면 상류가 학습률을 다시 선택하므로 직접 조절할 때는 `AdamW`나 `SGD` 등 optimizer를 명시한다.

```python
# learning.py 최상단 TRAIN_PARAMS 안의 해당 항목을 수정하는 예
"epochs": 100,
"batch": 8,
"optimizer": "AdamW",
"lr0": 0.001,
"mask_ratio": 2,
```

3클래스·독립 test 분할·완료 best 보존·JSON 금지에 필요한 계약값은 같은 블록에 고정 이유를 적었다. pose/classify/export 전용 옵션은 segmentation 학습 옵션에 섞지 않는다. 추가 증강·QAT는 해당 패키지가 설치되어 있어야 하며 자동 설치하지 않는다. 현재 학습 진입점은 단일 장치를 지원한다.

현재 실제 학습 데이터는 **[output/datasets/current/segment/data.yaml](output/datasets/current/segment/data.yaml)**이며 아래 3개 클래스만 사용한다. 예전 13클래스 export는 과거 자산으로 보존되며 현재 학습에서는 거절된다.

```yaml
train: images/train
val: images/val
test: images/test
names: [B, C, H]
```

**ROS source·colcon build 없이 기본 Python으로 파일을 직접 실행할 수 있다.** VS Code에서 `/usr/bin/python3`을 선택하고 `learning.py`를 열어 F5/파일 실행하면 코드 상단 설정으로 학습이 시작된다. 별도 launch.json은 필요 없다. 실제 학습 시작은 사용자가 실행할 때만 이루어진다.

```bash
cd ~/workspace/robot
# 먼저 설정·데이터·가중치 확인만
/usr/bin/python3 src/robot1/robot1/learning.py --dry-run
# 학습 시작
/usr/bin/python3 src/robot1/robot1/learning.py
```

ROS 터미널의 `PYTHONNOUSERSITE=1`을 물려받으면 사용자 설치 Ultralytics가 보이지 않는다. F5는 해당 환경변수를 상속하지 않은 일반 터미널에서 시작한 VS Code를 사용한다. 같은 ROS 터미널에서 확인하려면 새 학습 프로세스에만 해제한다.

```bash
env -u PYTHONNOUSERSITE /usr/bin/python3 src/robot1/robot1/learning.py --dry-run
# 기존 명령도 지원. 부모 ROS 환경을 건드리지 않고 자식의 Python 환경만 정리한다.
bash src/robot1/scripts/train.sh --dry-run
bash src/robot1/scripts/train.sh
```

파일 실행은 소스 위치로 프로젝트 루트를 찾고 같은 패키지의 상대 import를 연결한다. 임의 sys.path 삽입이나 ROS 설정에 의존하지 않는다. `python -m robot1.learning configured-train ...`과 설치 console 명령도 유지하며, 설치본은 명시 `--project-root`를 받는다. 새 VS Code JSON 설정 파일은 만들지 않았다.

우선순위는 `TRAIN_PARAMS` → `--target handling`일 때만 `HANDLING_TRAIN_PARAMS`의 작업별 차이 → 명시 `--config 경로.yaml` → 명령줄 `key=value`다. 두 설정 블록은 같은 learning.py 상단에 있다. 별도 YAML은 선택 사항이며 프로젝트에 설정 사본을 만들지 않는다. 과거 `robot1.learning train` 진입점도 같은 설정·완료 처리로 연결했다.

## 수집 → 학습 경로 자동 연결

일반 수집은 아래 두 명령으로 이어간다. 수집이 끝나거나 창을 닫으면 커밋된 데이터를 학습용 snapshot으로 준비하고, 학습은 두 번째 명령을 실행할 때 시작한다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh live --trials 50
bash src/robot1/scripts/train.sh
```

| 용도 | 고정 경로와 동작 |
| --- | --- |
| 새 수집 원본 | `output/datasets/mujoco/collection` — RGB-D·mask·GT 보존. `--out`으로 다른 root 지정 가능 |
| 수집본별 export | `output/datasets/prepared/<수집명>-<snapshot지문>/` — 같은 snapshot은 재사용, 새 수집분은 새 snapshot |
| 현재 물체 학습 데이터 | `output/datasets/current/segment/data.yaml` — 등록된 수집본을 모두 합친 불변 snapshot |
| 현재 라벨 학습 데이터 | `output/datasets/handling_current/data.yaml` — 확인된 N/H/F crop 정답의 누적 snapshot |
| 수집본 등록 기록 | `output/datasets/collections.yaml` — 수집 root별 task와 최신 export. 수집 종료/prepare가 자동 갱신 |
| 현재 가중치 | `output/runs/mujoco/best.pt` — B/C/H 학습이 정상 완료된 뒤 생성·갱신. 첫 학습 전에는 없음 |
| 라벨 가중치 | `output/runs/handling/best.pt` — N/H/F detect 학습이 정상 완료된 뒤 갱신 |
| 학습 결과 | 물체 `output/runs/mujoco/train*`, 라벨 `output/runs/handling/train*` — 이전 결과를 덮어쓰지 않음 |

**current는 누적 3,829장(train 3,031 / val 380 / test 418)**이다. 기존 3,731장과 신규 100장을 합치고 같은 RGB·정답 2장을 제거했다. 같은 수집 root의 작은 옛 snapshot으로 후퇴하지 않으며, 새 수집 root가 추가되면 누적한다. 같은 배치의 변형은 기존 split을 유지하고 독립 eval/QA 자료는 자동 편입하지 않는다. train/val이 부족한 새 배치도 기존 누적분에 기여할 수 있으며, 충분성은 합친 결과에서 판단한다. 누적 장수에는 val/test도 포함하며 이들을 train으로 옮기지 않는다.

완료된 3클래스 모델이 없으면 `initial_model`로 출력층을 재구성한다. 정상 학습 완료 후 각 task의 `best.pt`가 자동 갱신된다. 현재 물체 학습 시도는 있지만 완료 승격은 없고, N/H/F 학습은 아직 시작하지 않았다. 라벨용 464개 crop(train 374 / val 42 / test 48)은 현행 renderer를 확인한 100장에서 추출했다. 잘림 20개와 다른 물체의 스티커가 포함된 22개는 제외했다. 이전 3,731장의 라벨 GT는 당시 투영 규칙을 검증하기 전까지 NOT_READY이며, 물체 학습에서는 전부 재사용한다.

학습 시작 시 데이터·가중치의 실제 경로를 확정해 이후 수집의 링크 갱신이 진행 중 학습에 영향을 주지 않는다. 중복 학습은 잠금으로 거절하고 실패·중단된 학습은 `best.pt`를 교체하지 않는다. 수동으로 수정한 설정·override도 검사한다.

```bash
# 학습 없이 실제 선택 경로·라벨 수·설정 확인
bash src/robot1/scripts/train.sh --dry-run
# 이미 수집한 경로를 다시 준비만 하기
bash src/robot1/scripts/train.sh --prepare output/datasets/mujoco/collection --prepare-only
# 사용자가 100 epoch 이내 학습 시작: 시간 모드를 명시적으로 해제
bash src/robot1/scripts/train.sh epochs=100 time=null batch=8 device=0
```

학습 기본값은 **epochs=500, time=None, patience=30, seed=20261202**다. 500epoch 이내에서 검증 fitness가 30epoch 개선되지 않으면 종료한다. 이번 초기 개선값은 batch=-1(AutoBatch), device="cuda", workers=0, cache="ram", mask_ratio=1이다. AutoBatch의 실제 배치·GPU 메모리는 사용자가 학습을 시작할 때 결정된다. 시간 기준 학습은 `time=12`처럼 명시하면 epoch 상한을 대신하므로 시작 요약에서 확인한다. `--dry-run`은 target·누적 데이터 규모·초기화 방식·종료 기준을 출력한다. `LEARN_PY` 기본은 `/usr/bin/python3`이며 ROS source/build는 필요 없다. 실제 학습은 사용자가 시작한다.

```bash
# 학습 없이 두 작업 설정 확인
bash src/robot1/scripts/train.sh --dry-run
bash src/robot1/scripts/train.sh --target handling --dry-run
# 사용자가 각 학습을 시작할 때 실행
bash src/robot1/scripts/train.sh
bash src/robot1/scripts/train.sh --target handling
```

첫 라벨 학습은 설치된 YOLO11n detect 구조에 기존 로컬 checkpoint의 호환 가중치만 옮겨 시작한다. N/H/F 학습 완료 모델이 아니며, 실제 학습 중 N/H/F 출력층을 만든다. 라벨 detection에는 mask_ratio/overlap_mask를 전달하지 않는다. 현재 라벨 crop은 모두 스티커 양성이다. 미부착 사례는 새 수집 root에서 `--sticker-probability`를 낮춰 수집하고 실제 영상에서도 확인해야 한다. 아래 0.7은 수집 비율 예시이며 검증된 최적값이 아니다. 이 수집이나 학습은 자동 실행하지 않았다.

```bash
# 사용자가 미부착 사례를 함께 수집할 때: 기존 root의 정책은 바꾸지 않음
bash src/robot1/scripts/prepare_mujoco.sh live --trials 50 --sticker-probability 0.7 \
  --out output/datasets/mujoco/collection_mixed_labels
```

## 데이터 선택과 한 변수씩 비교

기본 명령은 누적 `current`를 사용한다. `--data`를 명시하면 해당 불변 데이터만 사용하며 current를 바꾸지 않는다. 시작 출력에는 절대경로·세 split 장수·클래스별 인스턴스·장면 그룹·실제 초기 가중치·최종 설정·종료조건이 포함된다. 장면 그룹은 seed/scene ID의 보수적 묶음이며 실측 독립 배치 수로 표시하지 않는다.

```bash
# 학습 없는 선택 확인
bash src/robot1/scripts/train.sh --dry-run
bash src/robot1/scripts/train.sh --data output/datasets/prepared/live_bw-7f287adb009d587a9d0a/segment/data.yaml --dry-run
# 사용자가 위 baseline 학습을 시작할 때
bash src/robot1/scripts/train.sh --data output/datasets/prepared/live_bw-7f287adb009d587a9d0a/segment/data.yaml
# 별도 라벨 학습: 실제 N/H/F 완료 모델은 아직 없음
bash src/robot1/scripts/train.sh --target handling
```

mask_ratio=1/2/4는 같은 데이터·seed·입력640으로 비교하고, 입력크기 비교는 mask_ratio=1을 고정한다. 각 실험에서 기존 run을 덮어쓰지 않는다. 세부 실험·평가·ROI·양면 관측 방법은 [학습 및 인식 문서](output/docs/mujoco-learning.md#현재-개선과-사용자-실행-순서)에 모았다.

## Segmentation·중심점·취급 라벨의 구분

현재 `segment/labels/*.txt`의 class ID는 **0=B 직육면체, 1=C 원기둥, 2=H 육각기둥**이다. B1…H3은 크기·높이가 다른13개STL의`asset_id`다. 별도 handling export는 스티커외관15개를취급N/H/F로연결하고crop 안의라벨bbox를정답으로쓴다. UNKNOWN은추론시판정상태이며네번째학습class가아니다. 알려진미부착crop은빈정답파일로학습하고가려져판정불가능한GT는제외한다.

1. 현재 학습: **3가지 형태 + 물체별 mask**.
2. 중심점: 예측 mask와 보정된 RGB 광축 깊이·치수·TF로 기존 기하 코드를 실행. 3D 중심과 bbox/mask 평균·파지 TCP는 구분한다. 치수를 class에서 조회하지 않고 확인된 지지평면 위의 깊이와 윤곽으로 추정한다.
3. 라벨 학습·파일 추론 경로: 물체와 연결한 스티커 영역의 **N/H/F 판독**. 모델부재·미검출·낮은신뢰도·복수후보·다른물체에속한후보는UNKNOWN이다. 모델부재를미부착으로단정하지않고YAML의label_status/reason으로구분한다.

## 물체 bbox에 라벨 상태 표시

파일 추론은 B/C/H segmentation → 원본 RGB 물체 crop → N/H/F detection → 원본 mask 소유권 검사 순서다. 표시 예시는 `B | label: F (0.92)` 또는 `B | label: UNKNOWN`이다. 결과는 새 출력 경로의 `annotated.png`와 `predictions.yaml`에 저장한다. 아래는 기존 미완료 3클래스 checkpoint로 표시 경로를 확인하는 명령이며, 모델 성능 평가나 실물 승인용이 아니다. 기존 출력 경로는 덮어쓰지 않으므로 새 이름을 쓴다.

```bash
/usr/bin/python3 src/robot1/robot1/learning.py predict \
  --image output/datasets/prepared/collection-c604ce99ae63e2b74829/segment/images/train/000000006.png \
  --shape-model output/runs/mujoco/train-4/weights/best.pt \
  --out output/runs/mujoco/my_prediction --device cpu
```

라벨 모델을 생략하면 모든 물체의 취급 라벨은 UNKNOWN/model_not_ready다. 두 학습 완료 후에는 `--shape-model output/runs/mujoco/best.pt --label-model output/runs/handling/best.pt`로 판독한다. [실제 UNKNOWN 표시](output/runs/mujoco/recognition-3/annotated.png)는 물체 추론 6개·라벨 모델 부재 결과다. 양성 N/H/F 전체 추론은 학습 후 검증한다. ROS 실시간 상태 topic/ONNX 연결은 이번 파일 추론 구현에 포함하지 않았으며 기존 ROS 메시지의 B/C/H 필드는 유지했다.

YOLO26은 `-seg`, `-cls`, `-pose` 등 **작업별 모델**을 제공한다. 기본 segmentation 모델이 임의의 중심 keypoint와 별도 취급 속성을 동시에 출력하지는 않는다. 현 시뮬레이션의 RGB-D·instance mask·중심 GT는 계속 사용할 수 있고, 취급 판독 학습은 별도 목표로 구성한다. 현재 가중치를 자동으로 YOLO26으로 교체하지 않았다. [공식 지원 작업](https://docs.ultralytics.com/models/yolo26) · [segmentation 출력](https://docs.ultralytics.com/tasks/segment)

## 저장·패키지 규칙

새 설정·metadata·보고서·NERO 상태는 YAML로 저장한다. 기존 데이터와 과거 증거의 JSON은 읽기 호환으로 보존한다. 표준 ROS 빌드에 필수인 `output/colcon` 내부 rosidl/CMake 자동 생성 JSON만 사용자 승인 예외로 둔다. 학습 진입점은 상류 라이브러리의 JSON 쓰기도 차단하고 설정을 YAML로 저장한다. 자체 테스트 소스·디렉터리와 대체된 래퍼는 제거했으며 archive를 만들지 않는다. 데이터셋의 `test`는 독립 평가 split이므로 보존한다.

`robot1`, `pbl_perception`, `pbl_handoff`는 표준 `ament_python`, `pbl_interfaces`, `pbl_replay`는 표준 `ament_cmake` 구조다. 관측 계약은 `pbl_interfaces` 0.4.0이며 이전 13클래스 모델·decoder와 섞지 않는다. 새 패키지는 없다. ROS 빌드는 위의 source → colcon build → source 명령을 터미널에서 직접 실행한다. 수집·학습 sh는 ROS 빌드를 수행하지 않는다.

## 시뮬레이션으로 추가 수집

프로젝트 루트에서 환경을 준비한 뒤, **WSLg 3D 창을 보면서 한 프레임씩 PNG를 모으려면 `live`**를 실행한다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh all
bash src/robot1/scripts/prepare_mujoco.sh live --trials 20 --variants 1 --out output/datasets/mujoco/live_bw_new
```

위 예시는 새 경로에 누적 물리 배치 20개·RGB 20장을 `output/datasets/mujoco/live_bw_new/images/000000000.png`부터 저장한다. 현재는 새root에 수집한다. 기존 `live_bw` 재개는 현재환경에서 보존 샘플의 재현을 확인한 뒤에만 검토하며, 그때도 저장된 `variants=10`을 유지한다. `--trials`는 배치 수이며, 한 장의 물체 수는 4–6개다. 더 천천히 보려면 `--frame-seconds 1`을 붙인다. `O`/스페이스로 자유 시점 전환, 마우스 왼쪽 드래그로 회전, 오른쪽 드래그로 이동, 휠로 확대·축소하며 `C`/`R`로 저장 카메라 시점에 돌아온다. 창의 inset은 스티커까지 포함한 **실제 저장 RGB PNG**다. [실제로 저장한 새 흑백 프레임](output/datasets/mujoco/live_bw_demo/images/000000000.png)

`live`는 worker 1개·프레임당 shard 1개로 RGB·미터 깊이·마스크·GT를 함께 보존하고, 완료된 shard의 RGB를 `images/`에 즉시 공개한다. 중단 후 같은 명령으로 재개하면 누락·손상된 PNG도 원본에서 복구한다. 목표가 이미 완료됐으면 PNG를 확인한 뒤 종료하므로 새로 보고 모으려면 같은 설정에서 누적 목표를 늘린다. GUI 없는 환경에서는 명시적으로 `--no-viewer`를 붙인다. 사용자의 실제 데스크톱 실행에서 처음 2,000장 저장·표시를 완료했고, 이후 추가 수집 중 창을 닫아 누적 **3,731장 저장·3,730회 화면 표시**가 확인됐다. 마지막 실행은 `viewer_closed`이며 누적 목표 20,000장에는 도달하지 않았다. [첫 데스크톱 완료](output/datasets/mujoco/live_bw/live-1796230958115737492.json) · [최근 창 종료 기록](output/datasets/mujoco/live_bw/live-1796301802002590345.json)

MuJoCo 엔진 실행도 확인했다. 저장된 5개 장면에서 총 1,250회 `mj_step`을 실행해 각각 0.5초 진행했고, 고정 물체의 변위는 0 m, 깊이와 공개 PNG는 저장 원본과 일치했다. live 창은 이 엔진 시간을 진행하고 배치마다 초기화하며, 데이터셋 EGL 스냅샷은 `mj_forward`로 만든다. [엔진 실행 증거](output/runs/mujoco/black_white/simulation.json)

디스플레이 없이 같은 GLFW·MuJoCo 뷰어를 실행하고 3D 장면·저장 RGB inset을 `OUT/viewer/last.png`로 남기려면 다음 명령을 쓴다. `--offscreen-preview`와 `--no-viewer`는 함께 사용할 수 없다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh live --trials 3 --variants 2 \
  --offscreen-preview --out output/datasets/mujoco/live_bw_preview
```

실제 CLI로 3개 배치·6장을 저장하고 총 1,025 step을 진행했다. 고정 물체의 위치·회전 변화는 0이었다. [실제 뷰어 결과](output/datasets/mujoco/live_bw_verified/viewer/last.png) · [실행 로그](output/runs/mujoco/black_white/live-offscreen.log)

블록 본체는 검정 `[24,24,24]`·흰색 `[230,230,230]` 재질만 사용한다. 실물별 색상표가 없어 각 물체에 ID와 독립적으로 무작위 배정하며, 스티커 색과 배경·조명은 별도로 유지한다. 렌더 픽셀의 밝기는 조명·노출에 따라 달라진다. 이전 다색 데이터는 별도 경로에 보존한다.

창 없이 shard로 묶어 생성하려면 `generate`를 쓴다. 다음은 **누적 배치 3개 × 외관 2종 = 6장**이다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh generate --trials 3 --variants 2
```

`generate`의 기본 경로는 `output/datasets/mujoco/generated_bw`이며 `--out 경로`로 바꾼다. 횟수 옵션을 생략하면 [config/generation.yaml](config/generation.yaml)의 `trials: 50`, `variants: 2`로 100장을 생성한다. `--run-config PATH`로 다른 flat YAML을 선택할 수 있고 CLI의 `--trials`·`--variants`가 설정값보다 우선한다. `--count N`은 정확한 누적 영상 N장을 지정한다. 같은 경로·seed·설정으로 목표만 늘리면 이어 쓰고, `variants`를 바꾸면 새 경로를 쓴다.

`generate`는 소량 실행에 3가지 형태 전체 coverage QA를 강제하지 않는다. `bash src/robot1/scripts/prepare_mujoco.sh qa100`은 새 흑백 경로 `output/datasets/mujoco/qa100_shapes`에서 준비·고정 100장·전체 QA를 수행한다. 이전 다색 `output/datasets/mujoco/generated`의 500장·100개 물리 배치는 수정하지 않았다. [생성 설정과 재개 방법](output/docs/robot1-implementation-guide.md#5-생성-횟수100장-qa저장-구조)

ROS 도구까지 사용할 때는 Humble과 YOLO overlay를 불러오고 프로젝트 루트에서 빌드한다. 두 번째 줄은 이 장비에 설치된 YOLO 경로다. 기본 `colcon build`의 산출물 경로는 워크스페이스 설정에 지정했다. [colcon 설정](config/colcon_defaults.yaml)

```bash
source /opt/ros/humble/setup.bash
source /home/jelly/workspace/avsim-assignment/ros2_ws/install/setup.bash
colcon build
source output/colcon/install/setup.bash
ros2 run robot1 robot1-assets
```

## 현재 시뮬레이션

**카메라 없이 실행할 때는 D435i 공칭 RGB 프로필을 사용한다.** 공개 RGB 화각으로 계산한 1280×720 핀홀 격자에 RGB, 광축 깊이, 마스크, 중심 정답을 정렬한다. YOLO에는 비율을 유지해 640×640으로 패딩한 RGB를 넣는다. 상판 기준 카메라 높이는 장면마다 0.85–1.25 m에서 뽑는다. [카메라 프로필](config/d435i_nominal_1280x720.yaml)

[바로 쓰는 설정과 생성 명령](output/docs/simulation.md) · [종속성 및 다운로드 확인](output/docs/dependencies.md) · [COLOR legacy CPU QA](output/datasets/d435i_nominal/qa100/qa/report.json) · [YOLO 입력 이미지](output/runs/d435i_nominal/letterbox-000000005.png) · [학습과 ROS 결과](output/docs/nominal-learning.md)

**MuJoCo 4.0.1**은 프로젝트의 Python 3.12.16 환경에 설치했다. `qa100`은 로컬 wheel을 재사용해 상자와 흑백 작업대의 EGL 렌더를 검사한 뒤 100장을 생성·검증한다. ROS를 source한 터미널에서도 실행할 수 있다. [MuJoCo 생성·QA](output/docs/mujoco.md) · [새 흑백 작업대 RGB](output/runs/mujoco/check_bw/rgb.png)

새 흑백 100장 QA는 **50개 배치·13종·506개 인스턴스(검정 245·흰색 261)**로 통과했다. split은 80/10/10이며, shard 해시 5개와 0·50·99번 재생성, polygon 복원 최소 IoU 1.0을 확인했다. [흑백 QA 보고서](output/datasets/mujoco/qa100_bw/qa/report.json)

### COLOR legacy · 이전 다색 QA·모델 결과

아래 QA·학습·처리량은 보존된 다색 데이터의 결과다. 새 흑백 데이터의 모델 성능은 아직 측정하지 않았다.

MuJoCo에서 50개 물리 배치 × 외관 2종으로 만든 **100장·13종·506개 인스턴스**가 QA를 통과했다. 원본 마스크의 polygon 왕복 최소 IoU는 1.0이었다. 강제 중단 후 다른 작업자 수로 재개하는 시험도 통과했다. [100장 QA](output/datasets/mujoco/qa100/qa/report.json) · [학습·ONNX·ROS 검증](output/docs/mujoco-learning.md) · [중단 복구 시험](output/runs/mujoco/recovery-check.json)

MuJoCo 학습 이미지 80장으로 4에폭 학습 후 16에폭을 추가했다. 별도 시드의 13종 테스트 8장·정답 43개에서 mask mAP50은 0.166이었다. ROS 2 Humble에서 ONNX로 얻은 마스크 36개 중 4개가 정답 클래스와 마스크 IoU 0.5 조건을 만족했고, 네 물체 모두 중심 추정에 성공했다. [최종 ONNX](output/runs/mujoco/train_16e640/weights/best.onnx) · [독립 테스트](output/runs/mujoco/final_eval_seed20261203/test640.json) · [ROS 중심 평가](output/runs/mujoco/final_eval_seed20261203/gt_centers.json)

MuJoCo/EGL의 Mesa llvmpipe에서 1280×720 원본과 정답을 생성·저장한 속도는 작업자 1개 **1.83장/초**, 3개 **4.06장/초**였다. 압축 원본은 평균 292,277바이트/장이었다. [100장씩 실측한 처리량](output/runs/mujoco/benchmark/benchmark.json)

### COLOR legacy · CPU STL 렌더러의 1280 × 720 검증 결과

| 항목 | 이번 실행 |
|---|---|
| 소규모 학습 | 81장, 기존 프로젝트 체크포인트에서 640×640 크기로 24에폭 추가 학습 |
| 독립 합성 test | 10장, 정답 52개. bbox mAP50 0.1739, mask mAP50 0.1874 |
| FP32 ONNX·ROS | 검증 9장을 C++ yolo_ros에 replay. 신뢰도 0.25에서 36개 예측과 비어 있지 않은 마스크 36개. PT와 ROS의 대응 예측 마스크 평균 IoU 0.9471 |
| 예측에서 3D 중심까지 | 검증 9장의 정답 48개 중 같은 ID·마스크 IoU≥0.5 및 중심 품질 조건을 통과한 물체 4개(8.33%). 이 4개의 평균 중심 오차 0.398 mm |
| 생성 처리량 | 동일 100장 생성·저장, CPU worker 1개 6.28장/초, 3개 11.15장/초. 압축 원본 285,276바이트/장 |

이 수치는 공칭 카메라와 원본 STL을 사용한 CPU 시뮬레이션 결과다. N/H/F 분류와 실물 파지 성능 평가는 후속 단계로 남아 있다. [ONNX 모델](output/runs/d435i_nominal/train_24e640/weights/best.onnx) · [독립 test](output/runs/d435i_nominal/frozen_test640.json) · [ROS·PT 비교](output/runs/d435i_nominal/decoded_comparison.json) · [예측 중심 검증](output/runs/d435i_nominal/predicted_centers.json) · [벤치마크](output/runs/d435i_nominal/benchmark/benchmark.json)

## COLOR legacy · 초기 640×480 smoke 실행 결과

| 검증 | 결과 |
|---|---|
| 합성 QA | 예시 보정 640×480, 50개 물리 장면 × 외관 2종, 100장과 498개 인스턴스. 13종 전체 포함. 분할별 장수 72/18/10, 검증한 4개 shard와 재렌더링한 seed 3개 모두 통과 |
| 카메라 높이 | 상판 기준 설정 0.85–1.25 m, 관측 0.857–1.249 m. 동일 장면의 두 외관은 높이와 배치를 공유 |
| 정답 정합 | 원본 인스턴스 마스크와 YOLO polygon 복원 최소 IoU 1.0. 정답 ID·마스크·이상적 깊이로 검산한 3D 중심 오차 평균 0.175 mm, 95백분위 0.331 mm |
| 소규모 학습 | CPU YOLO11n-seg. 72장으로 4에폭 학습 후 24에폭 추가 학습. 별도 합성 test 10장·54개 인스턴스에서 bbox mAP50 0.00883, mask mAP50 0.00599 |
| ONNX·ROS replay | FP32 opset 12, 배치 1, 640×640. PT와 ORT의 출력을 비교. C++ yolo_ros에서 bag 프레임 3장에 DetectionArray 3개, 신뢰도 0.25에서 마스크가 있는 예측 3개. PT/ROS 간 대응 박스 평균 IoU 0.99996, 윤곽 마스크 IoU 0.82328 |
| 처리량·재개 | 같은 100장으로 CPU worker 1개 9.20장/초, 3개 17.43장/초. 저장된 archive 평균 141,068바이트/장. shard 작성 중 프로세스를 강제 종료한 뒤 worker 수를 바꿔 재개한 결과가 처음부터 생성한 데이터와 일치 |

이 모델의 독립 test에는 물리 배치 5개와 클래스 12종이 들어 있다. 소규모 학습은 모델 형식과 추론 경로를 검증했으며 위 식별 성능으로 실물 파지 여부를 결정할 수 없다. 이 초기 실험은 원본 STL의 정지 삼각형을 CPU z-buffer로 투영했다.

학습과 replay에는 기존 Python·ROS 환경을 사용했다. 실물 카메라 스트리밍, 실측 장착 높이 검증, 로봇 동작, 10만·50만·100만 장 본생성은 수행하지 않았다. 장치 캡처 명령은 pyrealsense2 미설치로 종료됐으며 /dev/video 장치도 보이지 않았다.

[100장 QA](output/datasets/qa100/qa/report.json) · [RGB/깊이/마스크 미리보기](output/datasets/qa100/qa/contact-000.jpg) · [중심 검산](output/runs/center/report.json) · [학습 체크포인트](output/runs/train_pilot/weights/best.pt) · [ONNX](output/runs/train_pilot/weights/best.onnx) · [합성 test](output/runs/pilot_test.json) · [ROS 비교](output/runs/decoded_comparison.json) · [처리량 원자료](output/datasets/qa100/benchmark/benchmark.json)

## 실행

프로젝트 루트에서 실행한다. 아래 CPU STL 예제는 Ubuntu 시스템 Python 3.10, NumPy 1.21.5, OpenCV 4.5.4, C99 컴파일러(cc)로 검증했다. 이 장비의 Ubuntu 22.04용 ROS 2 Humble은 `/usr/bin/python3`(3.10)으로, MuJoCo는 전용 Python 3.12로 실행한다. Ubuntu 24.04용 ROS 2 Jazzy는 Python 3.12를 지원한다. [배포판별 호환성과 실행 방법](output/docs/dependencies.md#ros-2와-python-312)

```bash
export PYTHONPATH="$PWD/src/robot1${PYTHONPATH:+:$PYTHONPATH}"
python3 -m robot1.assets
python3 -m robot1.dataset --camera config/example_camera.yaml --allow-example \
    --scene config/scene.yaml --out output/datasets/cpu_qa100_bw \
    --count 100 --shard-size 25 --workers 3 --variants 2
python3 -m robot1.qa --data output/datasets/cpu_qa100_bw --out output/datasets/cpu_qa100_bw/qa --count 100
```

| 작업 | 안내 |
|---|---|
| 실제 D435i 프로필 캡처, ROS 입력 보정, 상부 카메라 높이 및 외부 파라미터 설정 | [카메라·마운트](output/docs/camera.md) |
| 원본 RGB·깊이·마스크·중심·장면 저장, YOLO export, 단계별 100k/500k/1M 이상 생성과 중단 재개 | [데이터셋](output/docs/dataset.md) |
| 소규모 학습, FP32 ONNX export, PT 비교, rosbag 생성 및 C++ replay | [학습·ROS replay](output/docs/learning-replay.md) |
| 분할 마스크와 깊이로 윗면·윤곽을 맞춰 중심 산출 | [RGB-D 중심 추정](output/docs/CENTER.md) · [ROS 객체 메시지](output/docs/perception-ros.md) |
| 로봇 1의 메시지·상태 전이, 오프라인 인계 시험 | [ROS 인계 계약](output/docs/handoff.md) · [ROS 패키지 4개 빌드 기록](output/runs/dependencies/colcon.log) |

## 실물에 맞출 입력

- **카메라** — 상판 기준 광학 중심 높이를 장면 단위로 바꾼다. 예시 보정은 명시적인 `--allow-example`이 필요하다. 장치에서 캡처한 K와 왜곡 계수로 실제 RGB·정렬 깊이를 함께 보정하고, 합성 시 같은 해상도와 K_rect를 사용한다. [설정 방법](output/docs/camera.md)
- **물체 치수** — 원본 STL과 과제 p.6 규격을 대조하면 높이는 모두 일치하고 평면 치수는 B1·C1만 일치한다. 예를 들어 B5는 STL이 76 × 56 × 45 mm, 과제표가 210 × 100 × 45 mm다. 현재 생성 데이터는 STL을 mm로 가정한 `source_stl`이다. 원본을 보존하고 실제 출력물 측정 후 학습·검증에 사용할 mesh와 치수 프로필을 확정한다. [과제 규격표](config/assignment_dimensions_mm.yaml)
- **작업면** — 전체 작업대 STL은 500 × 1200 × 720 mm, 물체를 놓는 상판은 500 × 350 mm다. 작업면 중심을 원점으로 옮겨 실제 STL을 렌더링한다. 팀 배치도의 1200 × 1050 mm 전체 셀, 검사대, 팔레트는 공급 상판과 별개다.

## COLOR legacy · 구조 이전 검증

새 구조에서 ROS 2 패키지 5개를 빌드했다. MuJoCo에서 작업자 1개와 3개로 생성한 데이터의 일치, 프로세스 강제 종료 뒤 재개, 기존 shard 무결성을 확인했다. 이전한 데이터셋 100장·506개 인스턴스가 QA를 통과했고, 저장한 ONNX로 bag 8프레임을 다시 처리해 마스크 36개를 얻었다. 이전 실행의 로그·영수증에는 당시 절대경로가 보존되어 있다. 현재 실행에는 위 명령과 안내서의 경로를 사용한다. [빌드 로그](output/runs/migration/colcon.log) · [새 경로의 100장 QA](output/runs/migration/qa100/report.json) · [C++ replay 로그](output/runs/migration/replay.log) · [프로세스 검증](output/runs/migration/process-launch-check.json) · [복구 결과](output/runs/migration/recovery-check.json)
