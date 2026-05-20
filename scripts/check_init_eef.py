import os
import cv2
import h5py
import numpy as np
from datetime import datetime
os.environ["MUJOCO_GL"] = "egl"
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
os.makedirs(f"images/{timestamp}", exist_ok=True)

task_suite_name = "libero_90"
task_id = 0
benchmark_dict = benchmark.get_benchmark_dict()
task_suite = benchmark_dict[task_suite_name]()
task = task_suite.get_task(task_id)
task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

demo_path = os.path.join(get_libero_path("datasets"), "libero_90",
    task.bddl_file.replace(".bddl", "_demo.hdf5"))
with h5py.File(demo_path, "r") as f:
    actions = f["data/demo_0/actions"][:]

# panda
env_panda = OffScreenRenderEnv(
    bddl_file_name=task_bddl_file,
    robots=["Panda"],
    camera_heights=256,
    camera_widths=256,
    camera_names=["agentview"],
)
env_panda.seed(0)
obs_panda = env_panda.reset()
print("=== PANDA INITIAL STATE ===")
print(f"EEF pos:   {obs_panda['robot0_eef_pos']}")
print(f"EEF quat:  {obs_panda['robot0_eef_quat']}")
print(f"Joint pos: {obs_panda['robot0_joint_pos']}")
frame = obs_panda["agentview_image"]
frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
frame = cv2.flip(frame, 0)
cv2.imwrite(f"images/{timestamp}/panda_init.png", frame)
print(f"Saved images/{timestamp}/panda_init.png")

print("\n=== FIRST 10 STEPS (PANDA) ===")
print(f"{'step':>4} | {'action xyz':>30} | {'eef_pos':>40} | {'eef delta':>30}")
prev_pos = obs_panda["robot0_eef_pos"].copy()
for step, action in enumerate(actions[:10]):
    obs_panda, reward, done, info = env_panda.step(action)
    curr_pos = obs_panda["robot0_eef_pos"]
    delta = curr_pos - prev_pos
    print(f"{step:>4} | {str(action[:3].round(4)):>30} | {str(curr_pos.round(4)):>40} | {str(delta.round(4)):>30}")
    prev_pos = curr_pos.copy()
env_panda.close()

# g1
env_g1 = OffScreenRenderEnv(
    bddl_file_name=task_bddl_file,
    robots=["G1ArmsOnly"],
    camera_heights=256,
    camera_widths=256,
    camera_names=["agentview"],
)
env_g1.seed(0)
obs_g1 = env_g1.reset()
print("\n=== G1 INITIAL STATE ===")
print(f"EEF pos:   {obs_g1['robot0_eef_pos']}")
print(f"EEF quat:  {obs_g1['robot0_eef_quat']}")
print(f"Joint pos: {obs_g1['robot0_joint_pos']}")

frame = obs_g1["agentview_image"]
frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
frame = cv2.flip(frame, 0)
cv2.imwrite(f"images/{timestamp}/g1_init.png", frame)
print(f"Saved images/{timestamp}/g1_init.png")

print("\n=== FIRST 10 STEPS (G1) ===")
print(f"{'step':>4} | {'action xyz':>30} | {'eef_pos':>40} | {'eef delta':>30}")
prev_pos = obs_g1["robot0_eef_pos"].copy()
for step, action in enumerate(actions[:10]):
    adapted = action.copy()
    adapted[:6] = action[:6] * 2.0
    obs_g1, reward, done, info = env_g1.step(adapted)
    # obs_g1, reward, done, info = env_g1.step(action)
    curr_pos = obs_g1["robot0_eef_pos"]
    delta = curr_pos - prev_pos
    print(f"{step:>4} | {str(action[:3].round(4)):>30} | {str(curr_pos.round(4)):>40} | {str(delta.round(4)):>30}")
    prev_pos = curr_pos.copy()

env_g1.close()