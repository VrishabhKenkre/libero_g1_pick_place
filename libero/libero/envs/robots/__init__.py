from .mounted_panda import MountedPanda
from .on_the_ground_panda import OnTheGroundPanda

from .mounted_ur5e import MountedUR5e
from .g1_arms_only import MountedG1ArmsOnly, OnTheGroundG1ArmsOnly
from robosuite.robots.single_arm import SingleArm
from robosuite.robots import ROBOT_CLASS_MAPPING

ROBOT_CLASS_MAPPING.update(
    {
        "MountedPanda": SingleArm,
        "OnTheGroundPanda": SingleArm,
        "MountedUR5e": SingleArm,
        "MountedG1ArmsOnly": SingleArm,
        "OnTheGroundG1ArmsOnly": SingleArm,
    }
)
