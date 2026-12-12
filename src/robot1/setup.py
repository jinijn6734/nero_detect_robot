from pathlib import Path
import os

from setuptools import find_packages, setup


PACKAGE_NAME = "robot1"
PACKAGE_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PACKAGE_ROOT.parents[1]


def shared_resources():
    """Install the same config/assets used by the source-only Python runtime."""
    entries = []
    for folder in ("config", "assets"):
        for directory in sorted((WORKSPACE_ROOT / folder).rglob("*")):
            if directory.is_dir():
                files = sorted(path for path in directory.iterdir() if path.is_file())
                if files:
                    destination = Path("share") / PACKAGE_NAME / directory.relative_to(WORKSPACE_ROOT)
                    entries.append((str(destination), [os.path.relpath(path, PACKAGE_ROOT) for path in files]))
        files = sorted(path for path in (WORKSPACE_ROOT / folder).glob("*") if path.is_file())
        if files:
            entries.append((f"share/{PACKAGE_NAME}/{folder}",
                            [os.path.relpath(path, PACKAGE_ROOT) for path in files]))
    return entries


CLI_MODULES = (
    "assets", "benchmark", "camera", "camera_adapter", "center", "compare_ros", "cv_depth",
    "dataset", "export", "import_camera_info", "label_data", "learning", "live", "mj_backend", "mount",
    "qa", "replay", "score_centers",
)

setup(
    name=PACKAGE_NAME,
    version="0.1.0",
    packages=find_packages(),
    package_data={PACKAGE_NAME: ["raster.c"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/robot1"]),
        ("share/robot1", ["package.xml"]),
    ] + shared_resources(),
    # ROS supplies numerical packages via rosdep, including Ubuntu's python3-opencv.
    # The isolated MuJoCo interpreter has its own wheel requirements.
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="Robot 1 project",
    maintainer_email="robot1@example.org",
    description="Synthetic RGB-D generation, calibration, learning, and replay for Robot 1.",
    license="Proprietary",
    entry_points={"console_scripts": [
        f"robot1-{module.replace('_', '-')} = robot1.{module}:main" for module in CLI_MODULES
    ]},
)
