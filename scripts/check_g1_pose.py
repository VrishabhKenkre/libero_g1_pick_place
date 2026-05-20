import os
import numpy as np
import cv2
os.environ["MUJOCO_GL"] = "egl"

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs.robots import g1_arms_only

# edit this and re-run until the pose looks right
QPOS = [-2.2, 0.0, 2.618, 1.0, 0.0, 0.0, 0.0]

# patch init_qpos at runtime so we don't have to edit the file each time
g1_arms_only.MountedG1ArmsOnly.init_qpos = property(lambda self: np.array(QPOS))

task_suite = benchmark.get_benchmark_dict()["libero_10"]()
task = task_suite.get_task(0)
task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

env = OffScreenRenderEnv(
    bddl_file_name=task_bddl_file,
    robots=["G1ArmsOnly"],
    camera_heights=512,
    camera_widths=512,
    camera_names=["agentview"],
)
env.seed(0)
obs = env.reset()

print(f"QPOS:     {QPOS}")
print(f"EEF pos:  {obs['robot0_eef_pos']}")
print(f"EEF quat: {obs['robot0_eef_quat']}")

frame = obs["agentview_image"]
frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
frame = cv2.flip(frame, 0)
os.makedirs("images", exist_ok=True)
cv2.imwrite("images/g1_pose_check.png", frame)
print("Saved images/g1_pose_check.png")

env.close()