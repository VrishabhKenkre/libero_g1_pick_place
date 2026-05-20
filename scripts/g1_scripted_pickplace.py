import os, numpy as np, cv2
from datetime import datetime
os.environ["MUJOCO_GL"] = "egl"

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

# ---- task ----
ts = benchmark.get_benchmark_dict()["libero_90"]()
task = ts.get_task(9)
task_bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
print(f"Task: {task.language}")

# ---- env ----
env = OffScreenRenderEnv(
    bddl_file_name=task_bddl,
    robots=["G1ArmsOnly"],
    camera_heights=128, camera_widths=128,
    camera_names=["agentview"],
)
env.seed(0)
obs = env.reset()

bowl  = obs["akita_black_bowl_1_pos"].copy()
plate = obs["plate_1_pos"].copy()
print(f"Bowl  : {bowl.round(3)}")
print(f"Plate : {plate.round(3)}")
print(f"EE    : {obs['robot0_eef_pos'].round(3)}")

# ---- waypoints (world frame) ----
LIFT = 0.15            # transport altitude above objects
GRASP_DZ = 0.005       # slight overshoot below bowl rim to grip

PLAN = [
    # (label,       target,                                            gripper, n_steps)
    ("pregrasp",   bowl  + np.array([0, 0,  LIFT]),                    -1.0,    35),
    ("descend",    bowl  + np.array([0, 0,  GRASP_DZ]),                -1.0,    25),
    ("close",      bowl  + np.array([0, 0,  GRASP_DZ]),                +1.0,    20),
    ("lift",       bowl  + np.array([0, 0,  LIFT]),                    +1.0,    25),
    ("preplace",   plate + np.array([0, 0,  LIFT]),                    +1.0,    35),
    ("place",      plate + np.array([0, 0,  0.04]),                    +1.0,    25),
    ("release",    plate + np.array([0, 0,  0.04]),                    -1.0,    15),
    ("retreat",    plate + np.array([0, 0,  LIFT]),                    -1.0,    20),
]

SCALE = 8.0   # action gain — turn position error into [-1,1] action

ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
os.makedirs("videos", exist_ok=True)
vid_path = f"videos/g1_scripted_{ts_str}.mp4"
out = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (128, 128))

total_steps = 0
success_at = None
for label, target, gripper, n_steps in PLAN:
    print(f"\n=== {label}: target={target.round(3)}  gripper={gripper:+.0f}  steps={n_steps} ===")
    for k in range(n_steps):
        ee = obs["robot0_eef_pos"]
        delta = target - ee
        act_xyz = np.clip(delta * SCALE, -1.0, 1.0)
        action = np.zeros(7)
        action[:3] = act_xyz
        action[6] = gripper
        obs, reward, done, info = env.step(action)
        if k % 5 == 0:
            err = np.linalg.norm(target - ee)
            print(f"  step {total_steps:3d}: ee={ee.round(3)}  err={err:.3f}  r={reward:.0f}")
        frame = cv2.cvtColor(obs["agentview_image"], cv2.COLOR_RGB2BGR)
        frame = cv2.flip(frame, 0)
        cv2.putText(frame, label, (5, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,0), 1)
        if reward > 0:
            cv2.putText(frame, "SUCCESS", (25, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            if success_at is None:
                success_at = total_steps
        out.write(frame)
        total_steps += 1

out.release()
print(f"\n--- summary ---")
print(f"total_steps     = {total_steps}")
print(f"success_at_step = {success_at}")
print(f"final bowl pos  = {obs['akita_black_bowl_1_pos'].round(3)}")
print(f"final plate pos = {obs['plate_1_pos'].round(3)}")
print(f"bowl-plate dist = {np.linalg.norm(obs['akita_black_bowl_1_pos'][:2] - obs['plate_1_pos'][:2]):.3f}")
print(f"video           = {vid_path}")
env.close()
