from glob import glob

from setuptools import find_packages, setup


PACKAGE_NAME = "pbl_handoff"

setup(
    name=PACKAGE_NAME,
    version="0.4.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + PACKAGE_NAME]),
        ("share/" + PACKAGE_NAME, ["package.xml"]),
        ("share/" + PACKAGE_NAME + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="Robot 1 project",
    maintainer_email="robot1@example.org",
    description="NERO durable B/C/H shape preflight; no actuator commands.",
    license="Proprietary",
    entry_points={"console_scripts": ["nero_handoff = pbl_handoff.node:main"]},
)
