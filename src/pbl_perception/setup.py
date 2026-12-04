from glob import glob

from setuptools import find_packages, setup


PACKAGE_NAME = "pbl_perception"

setup(
    name=PACKAGE_NAME,
    version="0.4.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + PACKAGE_NAME]),
        ("share/" + PACKAGE_NAME, ["package.xml"]),
        ("share/" + PACKAGE_NAME + "/launch", glob("launch/*.launch.py")),
        ("share/" + PACKAGE_NAME + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="Robot 1 project",
    maintainer_email="robot1@example.org",
    description="Calibrated RGB-D geometry centers from three-shape B/C/H YOLO masks.",
    license="Proprietary",
    entry_points={"console_scripts": [
        "center_node = pbl_perception.node:main",
        "make_dimensions_profile = pbl_perception.profiles:main",
    ]},
)
