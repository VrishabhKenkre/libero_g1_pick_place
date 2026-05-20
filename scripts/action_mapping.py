import os
import cv2
import h5py
import numpy as np
os.environ["MUJOCO_GL"] = "egl"
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

os.makedirs("videos", exist_ok=True)

task_suite_name = "libero_spatial"
task_id = 0

benchmark_dict = benchmark.get_benchmark_dict()
task_suite = benchmark_dict[task_suite_name]()
task = task_suite.get_task(task_id)
task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
print(f"Task: {task.language}")

# load panda demo actions
demo_path = os.path.join(get_libero_path("datasets"), "libero_spatial",
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5")
with h5py.File(demo_path, "r") as f:
    actions = f["data/demo_0/actions"][:]

# get panda start position
panda_env = OffScreenRenderEnv(bddl_file_name=task_bddl_file, robots=["Panda"], camera_heights=256, camera_widths=256)
panda_env.seed(0)
panda_obs = panda_env.reset()
panda_eef_pos = panda_obs["robot0_eef_pos"].copy()
print(f"Panda EEF start: {np.round(panda_eef_pos, 3)}")
panda_env.close()

# get g1 start position
g1_env = OffScreenRenderEnv(bddl_file_name=task_bddl_file, robots=["G1ArmsOnly"], camera_heights=256, camera_widths=256, camera_names=["agentview"])
g1_env.seed(0)
g1_obs = g1_env.reset()
g1_eef_pos = g1_obs["robot0_eef_pos"].copy()
print(f"G1 EEF start:    {np.round(g1_eef_pos, 3)}")

# position offset
offset = panda_eef_pos - g1_eef_pos
print(f"Offset:          {np.round(offset, 3)}")

out = cv2.VideoWriter("videos/g1_mapped_actions.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (256, 256))

for step, action in enumerate(actions):
    mapped_action = action.copy()
    mapped_action[:3] += offset  # apply position offset
    g1_obs, reward, done, info = g1_env.step(mapped_action)
    frame = g1_obs["agentview_image"]
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    frame = cv2.flip(frame, 0)
    cv2.putText(frame, f"G1 mapped step {step}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    if reward > 0:
        cv2.putText(frame, "SUCCESS", (90, 128), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    out.write(frame)
    if done:
        print(f"Task completed at step {step}!")
        break

out.release()
g1_env.close()
print("Saved videos/g1_mapped_actions.mp4")
