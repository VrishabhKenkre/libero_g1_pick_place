import os
import cv2
import h5py
import numpy as np
os.environ["MUJOCO_GL"] = "egl"
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

os.makedirs("videos", exist_ok=True)

# change these to explore different tasks
TASK_SUITE = "libero_90"  # options: libero_spatial, libero_object, libero_goal, libero_10
START_TASK = 0
NUM_TASKS = 10

benchmark_dict = benchmark.get_benchmark_dict()
task_suite = benchmark_dict[TASK_SUITE]()

for task_id in range(START_TASK, START_TASK + NUM_TASKS):
    task = task_suite.get_task(task_id)
    print(f"\nTask {task_id}: {task.language}")

    task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

    # find demo file
    demo_path = os.path.join(get_libero_path("datasets"), TASK_SUITE,
        task.bddl_file.replace(".bddl", "_demo.hdf5"))
    
    if not os.path.exists(demo_path):
        print(f"  No demo file found at {demo_path}, skipping")
        continue

    with h5py.File(demo_path, "r") as f:
        actions = f["data/demo_0/actions"][:]
        eef_pos = f["data/demo_0/obs/ee_pos"][:]
    print(f"  Loaded {len(actions)} actions")
    print(f"  EEF start: {eef_pos[0]}")
    print(f"  EEF end:   {eef_pos[-1]}")

    env = OffScreenRenderEnv(
        bddl_file_name=task_bddl_file,
        robots=["Panda"],
        camera_heights=256,
        camera_widths=256,
        camera_names=["agentview"],
    )
    env.seed(0)
    obs = env.reset()

    video_path = f"videos/panda_{TASK_SUITE}_t{task_id}.mp4"
    out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (256, 256))

    for step, action in enumerate(actions):
        obs, reward, done, info = env.step(action)
        frame = obs["agentview_image"]
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        frame = cv2.flip(frame, 0)
        cv2.putText(frame, f"t{task_id} step {step}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv2.putText(frame, task.language[:40], (10, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)
        out.write(frame)
        if done:
            print(f"  Completed at step {step}")
            break

    out.release()
    env.close()
    print(f"  Saved {video_path}")

print("\nDone. Check videos/ folder.")