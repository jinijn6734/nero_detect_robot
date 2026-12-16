#!/usr/bin/env bash
# source src/robot1/scripts/run-shape-camera.sh
# --check validates files/configuration without connecting to ROS or starting a camera.
# Keep the caller's directory, environment, shell options and traps unchanged.
# The GUI executes this file directly. Let its foreground subshell finish the
# driver cleanup trap before the outer Bash returns to the GUI.
if [[ "$0" == "${BASH_SOURCE[0]}" && "${NERO_CAMERA_MODE:-}" == monitor ]]; then
    trap 'exit 130' INT
    trap 'exit 143' TERM
fi
(
set -euo pipefail
set +m
nero_project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)"

# ==================== 사용자 카메라·형상 실행 설정 ====================
NERO_CAMERA_MODE="${NERO_CAMERA_MODE:-shape}" # shape / label15 / label / capture / monitor (GUI 전용)
# 빈 수집 설정은 camera_preview.py 상단 CAPTURE_PARAMS 기본값을 사용한다.
NERO_CAPTURE_DIR="${NERO_CAPTURE_DIR:-}"
NERO_CAPTURE_TARGET="${NERO_CAPTURE_TARGET:-shape}" # shape / handling(기존 crop) / label(15종 full RGB)
NERO_CAPTURE_CAMERA_PROFILE="${NERO_CAPTURE_CAMERA_PROFILE:-}"
NERO_CAPTURE_GROUP="${NERO_CAPTURE_GROUP:-}"
NERO_CAPTURE_VIEW_ROLE="${NERO_CAPTURE_VIEW_ROLE:-unconfirmed}"
NERO_CAPTURE_SPLIT="${NERO_CAPTURE_SPLIT:-}"
NERO_CAPTURE_INTERVAL="${NERO_CAPTURE_INTERVAL:-}"
NERO_CAPTURE_MAX_IMAGES="${NERO_CAPTURE_MAX_IMAGES:-}"
NERO_CAPTURE_MIN_CHANGE="${NERO_CAPTURE_MIN_CHANGE:-}"
NERO_CAPTURE_SECONDS="${NERO_CAPTURE_SECONDS:-}"
NERO_CAPTURE_HEADLESS="${NERO_CAPTURE_HEADLESS:-0}" # 1: 화면 없이 수집, Ctrl+C 종료
if [[ "$NERO_CAMERA_MODE" == label15 ]]; then
    # A research checkpoint must be named explicitly. Never follow a production link.
    NERO_LABEL_MODEL="${NERO_LABEL_MODEL:-}"
else
    NERO_LABEL_MODEL="${NERO_LABEL_MODEL:-$nero_project_dir/output/runs/handling/best.pt}"
fi
if [[ -n "$NERO_LABEL_MODEL" && "$NERO_LABEL_MODEL" != /* ]]; then
    NERO_LABEL_MODEL="$nero_project_dir/$NERO_LABEL_MODEL"
fi
NERO_LABEL_CONF="${NERO_LABEL_CONF:-}" # 비워두면 Label15 0.6, 기존 N/H/F 0.7
NERO_LABEL_IMGSZ="${NERO_LABEL_IMGSZ:-640}"
NERO_SHAPE_ARCHIVE="${NERO_SHAPE_ARCHIVE:-$nero_project_dir/output/runs/perception/archive/shape-train5-2dab8e2e5b36}"
NERO_SHAPE_MODEL="${NERO_SHAPE_MODEL:-}" # 빈 값: archive / 예: output/runs/mujoco/train-8/weights/best.pt
NERO_SHAPE_DIAGNOSTIC="${NERO_SHAPE_DIAGNOSTIC:-0}" # 1: 명시한 중단 checkpoint를 진단용으로만 사용
NERO_SHAPE_DEVICE="${NERO_SHAPE_DEVICE:-auto}" # auto: CUDA 가능 시 GPU, 아니면 CPU
NERO_SHAPE_CONF="${NERO_SHAPE_CONF:-0.7}"
NERO_SHAPE_IMGSZ="${NERO_SHAPE_IMGSZ:-640}"
NERO_CAMERA_NAMESPACE="${NERO_CAMERA_NAMESPACE:-camera}"
NERO_CAMERA_NAME="${NERO_CAMERA_NAME:-camera}" # 기존 dual launch는 d435로 지정
NERO_CAMERA_DEVICE_TYPE="${NERO_CAMERA_DEVICE_TYPE:-}" # 미지정 시 camera_preview.py의 CAMERA_MODELS에서 선택
NERO_CAMERA_SERIAL="${NERO_CAMERA_SERIAL:-}" # RealSense SDK serial 사용. sysfs USB serial과 다를 수 있음
NERO_CAMERA_WIDTH="${NERO_CAMERA_WIDTH:-640}"
NERO_CAMERA_HEIGHT="${NERO_CAMERA_HEIGHT:-480}"
NERO_CAMERA_FPS="${NERO_CAMERA_FPS:-30}"
NERO_CAMERA_WAIT_SECONDS="${NERO_CAMERA_WAIT_SECONDS:-30}"
NERO_CAMERA_DOMAIN_ID="${NERO_CAMERA_DOMAIN_ID:-${ROS_DOMAIN_ID:-0}}"
NERO_REALSENSE_WS="${NERO_REALSENSE_WS:-$(dirname -- "$nero_project_dir")/realsense_ws}"
# ================================================================

if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--check" ) ]]; then
    echo "사용법: source ${BASH_SOURCE[0]} [--check]" >&2
    exit 2
fi
if [[ "$NERO_CAMERA_MODE" != shape && "$NERO_CAMERA_MODE" != label15 && "$NERO_CAMERA_MODE" != label && "$NERO_CAMERA_MODE" != capture && "$NERO_CAMERA_MODE" != monitor ]]; then
    echo "NERO_CAMERA_MODE은 shape, label15, label 또는 capture이어야 합니다." >&2
    exit 2
fi
if [[ "$NERO_SHAPE_DIAGNOSTIC" != 0 && "$NERO_SHAPE_DIAGNOSTIC" != 1 ]]; then
    echo "NERO_SHAPE_DIAGNOSTIC은 0 또는 1이어야 합니다." >&2
    exit 2
fi
if [[ "$NERO_SHAPE_DIAGNOSTIC" == 1 && ( "$NERO_CAMERA_MODE" != shape || -z "$NERO_SHAPE_MODEL" ) ]]; then
    echo "중단 모델 진단에는 shape 모드와 명시적인 NERO_SHAPE_MODEL이 필요합니다." >&2
    exit 2
fi
if [[ ( "$NERO_CAMERA_MODE" == label || "$NERO_CAMERA_MODE" == label15 ) && ! -f "$NERO_LABEL_MODEL" ]]; then
    echo "NERO_LABEL_MODEL에 완료된 라벨 가중치를 지정하세요: $NERO_LABEL_MODEL" >&2
    exit 1
fi
nero_topic="/${NERO_CAMERA_NAMESPACE#/}/${NERO_CAMERA_NAME#/}/color/image_raw"
nero_preview="$nero_project_dir/src/robot1/robot1/camera_preview.py"
nero_learning="$nero_project_dir/src/robot1/robot1/learning.py"
nero_model="${NERO_SHAPE_MODEL:-$NERO_SHAPE_ARCHIVE/weights/best.pt}"
[[ "$nero_model" == /* ]] || nero_model="$nero_project_dir/$nero_model"

unset PYTHONHOME PYTHONPATH PYTHONNOUSERSITE
set +u # ROS setup files may read optional unset environment variables.
source /opt/ros/humble/setup.bash || exit $?
source "$NERO_REALSENSE_WS/install/local_setup.bash" || exit $?
set -u
export ROS_DOMAIN_ID="$NERO_CAMERA_DOMAIN_ID"
export PYTHONDONTWRITEBYTECODE=1

if [[ "$NERO_CAMERA_MODE" == monitor ]]; then
    # The monitor owns inference and supplies a local socket on stdin.
    if [[ "${1:-}" != --check && ( ! -S /dev/stdin || ! -d "${NERO_MONITOR_SESSION:-}" ) ]]; then
        echo "learning_label.py gui에서 카메라 연결을 선택하세요." >&2
        exit 2
    fi
    /usr/bin/python3 -s -c 'import rclpy; from realsense2_camera_msgs.srv import DeviceInfo'
elif [[ "$NERO_CAMERA_MODE" == capture ]]; then
    # No model checks. Reuse a publisher, or start an owned RGB driver below.
    nero_capture_args=(capture --project-root "$nero_project_dir" --topic "$nero_topic" --target "$NERO_CAPTURE_TARGET")
    [[ -z "$NERO_CAPTURE_CAMERA_PROFILE" ]] || nero_capture_args+=(--camera-profile "$NERO_CAPTURE_CAMERA_PROFILE")
    [[ -z "$NERO_CAPTURE_GROUP" ]] || nero_capture_args+=(--acquisition-group "$NERO_CAPTURE_GROUP")
    nero_capture_args+=(--view-role "$NERO_CAPTURE_VIEW_ROLE")
    [[ -z "$NERO_CAPTURE_DIR" ]] || nero_capture_args+=(--capture-dir "$NERO_CAPTURE_DIR")
    [[ -z "$NERO_CAPTURE_SPLIT" ]] || nero_capture_args+=(--split "$NERO_CAPTURE_SPLIT")
    [[ -z "$NERO_CAPTURE_INTERVAL" ]] || nero_capture_args+=(--interval "$NERO_CAPTURE_INTERVAL")
    [[ -z "$NERO_CAPTURE_MAX_IMAGES" ]] || nero_capture_args+=(--max-images "$NERO_CAPTURE_MAX_IMAGES")
    [[ -z "$NERO_CAPTURE_MIN_CHANGE" ]] || nero_capture_args+=(--min-change "$NERO_CAPTURE_MIN_CHANGE")
    [[ -z "$NERO_CAPTURE_SECONDS" ]] || nero_capture_args+=(--seconds "$NERO_CAPTURE_SECONDS")
    if [[ "$NERO_CAPTURE_HEADLESS" == 1 ]]; then
        nero_capture_args+=(--headless)
    elif [[ "$NERO_CAPTURE_HEADLESS" != 0 ]]; then
        echo "NERO_CAPTURE_HEADLESS는 0 또는 1이어야 합니다." >&2
        exit 2
    fi
    if [[ "${1:-}" == --check ]]; then
        env -u PYTHONNOUSERSITE /usr/bin/python3 -B "$nero_learning" "${nero_capture_args[@]}" --check
        exit $?
    fi
    # Reject invalid capture settings before starting a driver.
    env -u PYTHONNOUSERSITE /usr/bin/python3 -B "$nero_learning" "${nero_capture_args[@]}" --check >/dev/null || exit $?
else

# Check only the selected source; preview also validates the loaded model contract.
env PYTHONNOUSERSITE=1 PYTHONPATH="$nero_project_dir/src/robot1:${PYTHONPATH:-}" /usr/bin/python3 -s - \
    "$NERO_SHAPE_ARCHIVE" "$nero_model" "$NERO_SHAPE_DIAGNOSTIC" "$NERO_SHAPE_CONF" "$NERO_LABEL_CONF" \
    "$NERO_CAMERA_MODE" "$NERO_LABEL_MODEL" "$NERO_LABEL_IMGSZ" <<'PY' || exit $?
from pathlib import Path
import hashlib
import sys
import yaml
import rclpy
from ament_index_python.packages import get_package_share_directory
from robot1.recognition import inference_confidence

archive = Path(sys.argv[1]).resolve()
shape_conf = inference_confidence(sys.argv[4], "NERO_SHAPE_CONF")
label_conf = inference_confidence(sys.argv[5] or None, "NERO_LABEL_CONF", label15=sys.argv[6] == "label15")
get_package_share_directory("realsense2_camera")
if sys.argv[6] == "label15":
    from robot1.camera_preview import label15_preview_receipt
    from realsense2_camera_msgs.srv import DeviceInfo
    if int(sys.argv[8]) < 1:
        raise ValueError("NERO_LABEL_IMGSZ must be positive")
    weights = Path(sys.argv[7]).resolve(strict=True)
    record = label15_preview_receipt(weights)
    print("Label15 전체 RGB 미리보기:", weights)
    print("Label15 검출 conf:", label_conf)
    print("SHA-256:", record["best_sha256"])
    sys.exit(0)
weights = Path(sys.argv[2]).resolve(strict=True)
diagnostic = sys.argv[3] == "1"
if diagnostic:
    record = yaml.safe_load((weights.parent.parent / "training.yaml").read_text())
    if (record.get("status") != "interrupted" or record.get("target") != "shape"
            or record.get("class_schema") != "robot1-shape-v1" or record.get("classes") != ["B", "C", "H"]):
        raise ValueError("Diagnostic requires an explicitly interrupted B/C/H shape run")
    print("중간 학습 모델 진단: 학습 완료·배포 선택으로 기록하지 않습니다.")
elif weights == (archive / "weights/best.pt").resolve():
    record = yaml.safe_load((archive / "archive.yaml").read_text())
    if record.get("target") != "shape" or record.get("classes") != ["B", "C", "H"]:
        raise ValueError("Expected an archived B/C/H shape model")
    for item in record["files"]:
        if hashlib.sha256((archive / item["path"]).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Archive checksum mismatch: " + item["path"])
else:
    completion = yaml.safe_load((weights.parent.parent / "training.yaml").read_text())
    if (completion.get("status") != "completed" or completion.get("class_schema") != "robot1-shape-v1"
            or completion.get("classes") != ["B", "C", "H"]
            or completion.get("best_sha256") != hashlib.sha256(weights.read_bytes()).hexdigest()):
        raise ValueError("Expected a completed, unchanged B/C/H shape checkpoint")
print("선택 형상 모델:", weights)
if sys.argv[6] == "shape":
    print("Shape 검출 conf:", shape_conf)
print("SHA-256:", hashlib.sha256(weights.read_bytes()).hexdigest())
PY
fi

if [[ "${1:-}" == "--check" ]]; then
    echo "파일·ROS 환경 확인 완료. 카메라·모델 추론은 시작하지 않았습니다."
    exit 0
fi
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" &&
      !( "$NERO_CAMERA_MODE" == capture && "$NERO_CAPTURE_HEADLESS" == 1 ) ]]; then
    echo "데스크톱 터미널에서 실행하세요. 화면 없이 수집하려면 NERO_CAPTURE_HEADLESS=1을 사용하세요." >&2
    exit 1
fi

mkdir -p "$nero_project_dir/output/runs/perception"
if [[ "$NERO_CAMERA_MODE" != capture ]]; then
    exec 9>"$nero_project_dir/output/runs/perception/.shape-camera-launch.lock"
    if ! flock -n 9; then
        echo "이 작업공간의 카메라 실행기가 이미 실행 중입니다." >&2
        exit 1
    fi
fi
nero_session_prefix=shape-camera
[[ "$NERO_CAMERA_MODE" != label15 ]] || nero_session_prefix=label15-camera
[[ "$NERO_CAMERA_MODE" != capture ]] || nero_session_prefix=capture-camera
if [[ "$NERO_CAMERA_MODE" == monitor ]]; then
    nero_session="$NERO_MONITOR_SESSION"
else
    nero_session="$(mktemp -d "$nero_project_dir/output/runs/perception/$nero_session_prefix-$(date +%Y%m%d-%H%M%S)-XXXXXX")"
fi
export ROS_LOG_DIR="$nero_session/ros_log"
nero_camera_pid=""
nero_cleanup_camera() {
    local nero_status=$?
    if [[ -n "$nero_camera_pid" ]]; then
        kill -INT -- "-$nero_camera_pid" 2>/dev/null || true
        for ((nero_i=0; nero_i<30; nero_i++)); do
            kill -0 -- "-$nero_camera_pid" 2>/dev/null || break
            sleep .1
        done
        kill -TERM -- "-$nero_camera_pid" 2>/dev/null || true
        for ((nero_i=0; nero_i<20; nero_i++)); do
            kill -0 -- "-$nero_camera_pid" 2>/dev/null || break
            sleep .1
        done
        kill -KILL -- "-$nero_camera_pid" 2>/dev/null || true
        wait "$nero_camera_pid" 2>/dev/null || true
    fi
    return "$nero_status"
}
trap nero_cleanup_camera EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "RGB 토픽: $nero_topic | 실행 기록: $nero_session"

# Query failure is not treated as an absent camera; never start a second driver then.
if ! nero_publishers="$(timeout --foreground 8s env PYTHONNOUSERSITE=1 /usr/bin/python3 -s "$nero_preview" \
        --probe-rgb "$nero_topic" 2 publishers 2>"$nero_session/discovery.log")"; then
    cat "$nero_session/discovery.log" >&2
    echo "ROS 조회 실패로 카메라 시작을 중단했습니다." >&2
    exit 1
fi
if [[ "$NERO_CAMERA_MODE" == capture && "$nero_publishers" == "0" ]]; then
    # Existing-publisher capture stays independent of the preview lock. Starting
    # a driver uses the same lock, then rechecks discovery to close the race.
    exec 9>"$nero_project_dir/output/runs/perception/.shape-camera-launch.lock"
    if ! flock -n 9; then
        echo "다른 카메라 실행기가 시작 중이거나 종료 중입니다. 카메라가 준비된 뒤 다시 실행하세요." >&2
        exit 1
    fi
    if ! nero_publishers="$(timeout --foreground 8s env PYTHONNOUSERSITE=1 /usr/bin/python3 -s "$nero_preview" \
            --probe-rgb "$nero_topic" 2 publishers 2>"$nero_session/discovery-recheck.log")"; then
        cat "$nero_session/discovery-recheck.log" >&2
        echo "ROS 재조회 실패로 카메라 시작을 중단했습니다." >&2
        exit 1
    fi
    if [[ "$nero_publishers" == "1" ]]; then
        flock -u 9
        exec 9>&-
    fi
fi
if [[ "$nero_publishers" == "0" ]]; then
    if [[ "$NERO_CAMERA_MODE" == label15 || "$NERO_CAMERA_MODE" == monitor || -z "$NERO_CAMERA_DEVICE_TYPE" ]]; then
        nero_selected="$(env PYTHONNOUSERSITE=1 /usr/bin/python3 -s "$nero_preview" \
            --select-camera "$NERO_CAMERA_DEVICE_TYPE" "${NERO_CAMERA_SERIAL#_}")" || exit $?
        read -r NERO_CAMERA_SERIAL NERO_CAMERA_DEVICE_TYPE <<<"$nero_selected" || exit $?
        echo "RealSense SDK serial: $NERO_CAMERA_SERIAL | device_type: $NERO_CAMERA_DEVICE_TYPE"
    fi
    nero_camera_args=(camera_namespace:="$NERO_CAMERA_NAMESPACE" camera_name:="$NERO_CAMERA_NAME"
        device_type:="$NERO_CAMERA_DEVICE_TYPE"
        enable_color:=true enable_depth:=false align_depth.enable:=false
        enable_infra1:=false enable_infra2:=false enable_gyro:=false enable_accel:=false
        rgb_camera.color_profile:="$NERO_CAMERA_WIDTH,$NERO_CAMERA_HEIGHT,$NERO_CAMERA_FPS")
    if [[ -n "$NERO_CAMERA_SERIAL" ]]; then
        nero_camera_args+=(serial_no:="_${NERO_CAMERA_SERIAL#_}")
    fi
    setsid env PYTHONNOUSERSITE=1 /usr/bin/python3 /opt/ros/humble/bin/ros2 \
        launch realsense2_camera rs_launch.py "${nero_camera_args[@]}" \
        >"$nero_session/camera.log" 2>&1 &
    nero_camera_pid=$!
    echo "RGB 카메라 드라이버 시작: PID $nero_camera_pid"
elif [[ "$nero_publishers" == "1" ]]; then
    if [[ -n "$NERO_CAMERA_SERIAL" && "$NERO_CAMERA_MODE" != label15 && "$NERO_CAMERA_MODE" != monitor ]]; then
        echo "기존 RGB publisher의 시리얼을 확인할 수 없어 재사용하지 않습니다. 해당 카메라를 종료하거나 사용하지 않는 NERO_CAMERA_NAMESPACE를 지정하세요." >&2
        exit 1
    fi
    echo "기존 카메라 드라이버를 사용합니다. 종료 시 기존 드라이버는 유지합니다."
else
    echo "해석할 수 없는 ROS 조회 결과: $nero_publishers" >&2
    exit 1
fi

nero_verification=()
if [[ "$NERO_CAMERA_MODE" == label15 || "$NERO_CAMERA_MODE" == monitor ]]; then
    nero_verification=("$NERO_CAMERA_DEVICE_TYPE" "${NERO_CAMERA_SERIAL#_}" "$nero_session/camera.yaml")
fi
if ! timeout --foreground 70s env PYTHONNOUSERSITE=1 /usr/bin/python3 -s "$nero_preview" \
        --probe-rgb "$nero_topic" "$NERO_CAMERA_WAIT_SECONDS" frame "${nero_verification[@]}" \
        >"$nero_session/rgb-ready.log" 2>&1; then
    cat "$nero_session/rgb-ready.log" >&2
    [[ ! -f "$nero_session/camera.log" ]] || tail -n 30 "$nero_session/camera.log" >&2
    echo "RGB 프레임 또는 카메라 정보를 확인하지 못했습니다. 위 실행 기록을 확인하세요." >&2
    exit 1
fi

if [[ "$NERO_CAMERA_MODE" == monitor ]]; then
    /usr/bin/python3 -s "$nero_preview" --ros-reader 0 "$nero_topic" "$nero_session/camera.yaml"
    exit $?
fi
if [[ "$NERO_CAMERA_MODE" == capture ]]; then
    env -u PYTHONNOUSERSITE /usr/bin/python3 -B "$nero_learning" "${nero_capture_args[@]}" \
        2>&1 | tee "$nero_session/capture.log"
    exit $?
fi

nero_model_args=(--shape-model "$nero_model" --shape-only --conf "$NERO_SHAPE_CONF" --imgsz "$NERO_SHAPE_IMGSZ")
if [[ "$NERO_SHAPE_DIAGNOSTIC" == 1 ]]; then
    nero_model_args+=(--diagnostic-checkpoint)
fi
if [[ "$NERO_CAMERA_MODE" == label ]]; then
    nero_model_args=(--label-only --label-model "$NERO_LABEL_MODEL" --label-imgsz "$NERO_LABEL_IMGSZ")
elif [[ "$NERO_CAMERA_MODE" == label15 ]]; then
    cat "$nero_session/camera.yaml"
    nero_model_args=(--label15-only --label-model "$NERO_LABEL_MODEL" --label-imgsz "$NERO_LABEL_IMGSZ")
fi
if [[ -n "$NERO_LABEL_CONF" && ( "$NERO_CAMERA_MODE" == label || "$NERO_CAMERA_MODE" == label15 ) ]]; then
    nero_model_args+=(--label-conf "$NERO_LABEL_CONF")
fi
env -u PYTHONNOUSERSITE /usr/bin/python3 -B "$nero_learning" preview \
    --project-root "$nero_project_dir" --topic "$nero_topic" \
    "${nero_model_args[@]}" --device "$NERO_SHAPE_DEVICE" --out "$nero_session/preview" \
    2>&1 | tee "$nero_session/preview.log"
)
