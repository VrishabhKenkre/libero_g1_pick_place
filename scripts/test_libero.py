import os
import cv2
import h5py
import numpy as np
os.environ["MUJOCO_GL"] = "egl"
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from datetime import datetime

os.makedirs("videos", exist_ok=True)

task_suite_name = "libero_90"
task_id = 0
benchmark_dict = benchmark.get_benchmark_dict()
task_suite = benchmark_dict[task_suite_name]()
task = task_suite.get_task(task_id)
task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
print(f"Task: {task.language}")

demo_path = os.path.join(get_libero_path("datasets"), task_suite_name,
    task.bddl_file.replace(".bddl", "_demo.hdf5"))
print(f"Loading demo actions from {demo_path}")
with h5py.File(demo_path, "r") as f:
    actions = f["data/demo_0/actions"][:]
print(f"Loaded {len(actions)} actions from Panda demo")

env = OffScreenRenderEnv(
    bddl_file_name=task_bddl_file,
    robots=["Panda"],
    camera_heights=256,
    camera_widths=256,
    camera_names=["agentview"],
)
env.seed(0)
obs = env.reset()

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
out = cv2.VideoWriter(f"videos/g1_{timestamp}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (256, 256))
for step, action in enumerate(actions):
    obs, reward, done, info = env.step(action)
    print(f"step {step:3d} | eef={obs['robot0_eef_pos'].round(4)}")
    frame = obs["agentview_image"]
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    frame = cv2.flip(frame, 0)
    cv2.putText(frame, f"G1+PandaActions step {step}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    out.write(frame)
    if done:
        print(f"Task completed at step {step}!")
        break


out.release()
env.close()
print(f"Saved videos/g1_{timestamp}.mp4")