import os
import numpy as np
from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel

G1_XML_PATH = os.path.join(os.path.dirname(__file__), "g1", "robot_armsonly.xml")

class MountedG1ArmsOnly(ManipulatorModel):
    def __init__(self, idn=0):
        super().__init__(G1_XML_PATH, idn=idn)
        self.set_joint_attribute(
            attrib="damping",
            values=np.array((0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05))
        )

    @property
    def default_mount(self):
        return "RethinkMount"

    @property
    def default_gripper(self):
        return "JacoThreeFingerGripper"

    @property
    def default_controller_config(self):
        return "default_panda"

    @property
    def init_qpos(self):
        return np.array([-2.2, -0.25, 2.618, 1.3, 0.0, 0.0, 0.0])

    @property
    def base_xpos_offset(self):
        return {
            "bins": (-0.5, -0.1, 0),
            "empty": (-0.6, 0, 0),
            "table": lambda table_length: (-0.16 - table_length / 2, 0, 0),
            "study_table": lambda table_length: (-0.25 - table_length / 2, 0, 0),
            "kitchen_table": lambda table_length: (-0.13 - table_length / 2, 0, 0),  # was -0.16
            # "kitchen_table": lambda table_length: (-0.02 - table_length / 2, 0, 0),  # was -0.16
            "coffee_table": lambda table_length: (-0.16 - table_length / 2, 0, 0.41),
            "living_room_table": lambda table_length: (-0.16 - table_length / 2, 0, 0.42),
        }

    @property
    def top_offset(self):
        return np.array((0, 0, 1.0))

    @property
    def _horizontal_radius(self):
        return 0.5

    @property
    def arm_type(self):
        return "single"

class OnTheGroundG1ArmsOnly(MountedG1ArmsOnly):
    @property
    def default_mount(self):
        return None

    @property
    def base_xpos_offset(self):
        return {
            "bins": (-0.5, -0.1, 0),
            "empty": (-0.6, 0, 0),
            "table": lambda table_length: (-0.16 - table_length / 2, 0, 0),
            "coffee_table": lambda table_length: (-0.16 - table_length / 2, 0, 0.41),
            "living_room_table": lambda table_length: (-0.16 - table_length / 2, 0, 0.42),
        }