#!/usr/bin/env bash
# Prepare an isolated Linux/WSL x86-64 MuJoCo environment. Run from any directory.
set -euo pipefail

# Humble setup adds Python 3.10 packages to PYTHONPATH even inside a 3.12 venv.
# Limit this to the script so the caller's ROS shell keeps its overlay.
unset PYTHONPATH PYTHONHOME

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
project_dir="$PWD"
# Keep the source package importable without adding ROS Python packages.
export PYTHONPATH="$project_dir/src/robot1"
wheel_dir="$project_dir/.cache/downloads/mujoco-cp312"
env_dir="$PWD/.venv-mujoco"
export UV_PYTHON_INSTALL_DIR="$PWD/.runtime/python"
export UV_CACHE_DIR="$PWD/.runtime/uv-cache"
core_wheel="mujoco_core-4.0.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
core_hash="efbfb6e8f2bd63c5f19473f8093f01696937ef453d647b3c7a92620f5873b845"
check_core() {
    printf '%s  %s\n' "$core_hash" "$wheel_dir/$core_wheel" | sha256sum --check
}
find_python312() {
    if command -v python3.12 >/dev/null; then
        command -v python3.12
    elif command -v uv >/dev/null; then
        uv python find --no-project --system --offline --no-python-downloads 3.12
    else
        return 1
    fi
}
fetch() {
    mkdir -p "$wheel_dir"
    # Cross-download 3.12 Linux wheels even when the ROS host is Python 3.10.
    local platforms=()
    local minor
    for minor in {35..17}; do platforms+=(--platform "manylinux_2_${minor}_x86_64"); done
    platforms+=(--platform manylinux2014_x86_64 --platform manylinux2010_x86_64 --platform linux_x86_64)
    local pip_download=(python3 -m pip --disable-pip-version-check --retries 1 --timeout 10 download
        --only-binary=:all: --python-version 3.12 --implementation cp --abi cp312
        "${platforms[@]}" --dest "$wheel_dir" -r config/requirements/mujoco.txt)
    if [[ -f "$wheel_dir/$core_wheel" ]] &&
        "${pip_download[@]}" --no-index --find-links "$wheel_dir"; then
        echo "All required wheels are available locally."
    else
        "${pip_download[@]}" --index-url https://pypi.org/simple
    fi
    check_core
    (cd "$wheel_dir" && sha256sum -- *.whl > SHA256SUMS.tmp && mv SHA256SUMS.tmp SHA256SUMS)
    if ! find_python312 >/dev/null 2>&1; then
        if ! command -v uv >/dev/null; then
            echo "Wheels are ready. A Linux Python 3.12 interpreter or uv is needed for the isolated environment." >&2
            return 1
        fi
        uv python install --no-bin 3.12
    fi
    find_python312
}
install_local() {
    check_core
    (cd "$wheel_dir" && sha256sum --check SHA256SUMS)
    local interpreter
    interpreter=$(find_python312)
    "$interpreter" -m venv "$env_dir"
    "$env_dir/bin/python" -m pip --disable-pip-version-check install --no-index \
        --find-links "$wheel_dir" -r config/requirements/mujoco.txt
    "$env_dir/bin/python" -m pip check
}
smoke() {
    MUJOCO_GL="${MUJOCO_GL:-egl}" "$env_dir/bin/python" - <<'PY'
import mujoco
import numpy as np
assert mujoco.__version__ == '4.0.1', mujoco.__version__
model = mujoco.MjModel.from_xml_string("""
<mujoco><worldbody>
    <light pos="0 0 2"/>
    <geom name="box" type="box" size=".1 .1 .1" rgba=".7 .3 .2 1"/>
    <camera name="top" pos="0 0 1" quat="1 0 0 0"/>
</worldbody></mujoco>""")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
with mujoco.Renderer(model, height=64, width=64) as renderer:
    renderer.update_scene(data, camera='top')
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering()
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()
    renderer.enable_segmentation_rendering()
    seg = renderer.render().copy()
assert rgb.shape == (64,64,3) and rgb[32,32].max() > 0
assert np.isclose(depth[32,32], .9, atol=.002), depth[32,32]
assert tuple(seg[32,32]) == (model.geom('box').id, int(mujoco.mjtObj.mjOBJ_GEOM))
print('MuJoCo', mujoco.__version__, 'RGB/depth/geom-ID smoke passed:', depth[32,32], 'm')
PY
    "$env_dir/bin/python" -m robot1.mj_backend --camera config/d435i_nominal_1280x720.yaml \
        --scene config/scene_mujoco.yaml --reference assets/reference --allow-example \
        --out output/runs/mujoco/check_bw
}
qa100() {
    local output=output/datasets/mujoco/qa100_shapes
    "$env_dir/bin/python" -m robot1.dataset --camera config/d435i_nominal_1280x720.yaml \
        --scene config/scene_mujoco.yaml --reference assets/reference --allow-example --count 100 --variants 2 \
        --shard-size 20 --workers 1 --seed 20261202 --verify-existing --out "$output"
    "$env_dir/bin/python" -m robot1.qa --data "$output" --out "$output/qa" --count 100
}
generate() {
    local module="$1" output="$2"
    shift 2
    if [[ ! -x "$env_dir/bin/python" ]]; then
        echo "Prepare MuJoCo first: bash src/robot1/scripts/prepare_mujoco.sh all" >&2
        return 1
    fi
    "$env_dir/bin/python" -m "$module" \
        --camera config/d435i_nominal_1280x720.yaml --scene config/scene_mujoco.yaml \
        --allow-example --run-config config/generation.yaml --seed 20261202 \
        --workers 1 --verify-existing --training-project "$project_dir" --out "$output" "$@"
}
usage() {
    cat <<'EOF'
Usage: bash src/robot1/scripts/prepare_mujoco.sh [fetch|install|check|all|qa100]
       bash src/robot1/scripts/prepare_mujoco.sh live [--trials N | --count N] [--variants N] [--out DIR]
       bash src/robot1/scripts/prepare_mujoco.sh generate [--trials N | --count N] [--variants N] [--out DIR]
       bash src/robot1/scripts/prepare_mujoco.sh annotate --data DIR

live opens the 3D worktable. generate renders batches offscreen. Both read config/generation.yaml.
Each committed frame gets images/ID.png, labels/ID.txt (B/C/H polygons), and labels_bbox/ID.txt (boxes).
annotate restores these files from saved shards without rendering or starting training.
On completion or a normal viewer close, committed data is exported for train.sh.
Training starts only when you explicitly run train.sh. ROS source/build is manual.
--trials counts physical layouts;
--variants sets images per layout. --count sets the exact cumulative image target.
EOF
}
action=${1:-all}
if (( $# )); then shift; fi
if [[ "$action" != generate && "$action" != live && "$action" != annotate && $# -gt 0 ]]; then
    usage >&2
    exit 2
fi
case "$action" in
    fetch) fetch ;;
    install) install_local ;;
    check) smoke ;;
    all) fetch; install_local; smoke ;;
    qa100) fetch; install_local; smoke; qa100 ;;
    live) generate robot1.live output/datasets/mujoco/collection "$@" ;;
    annotate) "$env_dir/bin/python" -m robot1.export --annotate "$@" ;;
    generate)
        echo "MuJoCo offscreen dataset generation. For the 3D window, use the live command." >&2
        generate robot1.dataset output/datasets/mujoco/collection --shard-size 20 "$@" ;;
    -h|--help) usage ;;
    *) usage >&2; exit 2 ;;
esac
