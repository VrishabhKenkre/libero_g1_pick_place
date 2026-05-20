import os
import numpy as np
os.environ["MUJOCO_GL"] = "egl"
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

task_suite = benchmark.get_benchmark_dict()["libero_90"]()
task = task_suite.get_task(0)
task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

action = np.zeros(7)
action[0] = 1.0
action[6] = -1.0

for robot in ["Panda", "G1ArmsOnly"]:
    print(f"\n=== {robot} | input={action[:6]} ===")
    env = OffScreenRenderEnv(bddl_file_name=task_bddl_file, robots=[robot],
        camera_heights=256, camera_widths=256, camera_names=["agentview"])
    env.seed(0)
    obs = env.reset()
    prev = obs["robot0_eef_pos"].copy()
    for step in range(40):
        obs, _, _, _ = env.step(action)
        curr = obs["robot0_eef_pos"]
        delta = curr - prev
        print(f"step {step:2d}: eef delta = {delta.round(4)}")
        prev = curr.copy()
    env.close()