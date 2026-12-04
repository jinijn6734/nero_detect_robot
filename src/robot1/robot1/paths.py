"""Find repository resources in a source checkout or an installed ROS package."""
from pathlib import Path
import sys


def resource_root():
    """Return the root containing ``config`` and ``assets`` for this package."""
    checkout = Path(__file__).resolve().parents[3]
    if (checkout / "src" / "robot1" / "package.xml").is_file():
        return checkout
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("robot1"))
    except (ImportError, LookupError):
        return Path(sys.prefix) / "share" / "robot1"


def resource_path(relative):
    return resource_root() / relative


def package_resource_path(package, relative):
    checkout = resource_root() / "src" / package
    if (checkout / "package.xml").is_file():
        return checkout / relative
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory(package)) / relative
    except (ImportError, LookupError):
        return Path(sys.prefix) / "share" / package / relative
