import os, numpy as np
os.environ["MUJOCO_GL"] = "egl"
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

ts = benchmark.get_benchmark_dict()["libero_90"]()
task = ts.get_task(9)   # KITCHEN_SCENE1_put_the_black_bowl_on_the_plate
task_bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
print(f"Task: {task.language}")
print(f"BDDL: {task.bddl_file}\n")

env = OffScreenRenderEnv(
    bddl_file_name=task_bddl,
    robots=["G1ArmsOnly"],
    camera_heights=128, camera_widths=128,
    camera_names=["agentview", "robot0_eye_in_hand"],
)
env.seed(0)
obs = env.reset()

# 1. obs keys
print("=== obs keys ===")
for k in sorted(obs.keys()):
    v = obs[k]
    shape = v.shape if hasattr(v, "shape") else "scalar"
    print(f"  {k:40s} {shape}")

# 2. bowl + plate body positions
print("\n=== body poses (bowl / plate / cabinet / table) ===")
for nm in env.sim.model.body_names:
    if any(k in nm.lower() for k in ["bowl", "plate", "cabinet", "table", "ramekin"]):
        bid = env.sim.model.body_name2id(nm)
        pos = env.sim.data.body_xpos[bid]
        print(f"  {nm:50s} {pos.round(4)}")

# 3. EE start
print(f"\nEE start: {obs['robot0_eef_pos'].round(4)}")
print(f"EE quat:  {obs['robot0_eef_quat'].round(4)}")
print(f"Gripper qpos: {obs.get('robot0_gripper_qpos', 'NA')}")

# 4. Action scale probe — full saturation in each direction for 30 steps
print("\n=== action saturation: x+ / z- / gripper ===")
test_actions = [
    ("x_pos",     np.array([+1, 0, 0, 0, 0, 0, -1.0])),
    ("z_neg",     np.array([0, 0, -1, 0, 0, 0, -1.0])),
    ("gripper",   np.array([0, 0, 0, 0, 0, 0, +1.0])),
]
for label, action in test_actions:
    env.seed(0); obs = env.reset()
    start_ee = obs["robot0_eef_pos"].copy()
    start_grip = obs.get("robot0_gripper_qpos", np.zeros(2)).copy()
    for _ in range(30):
        obs, _, _, _ = env.step(action)
    end_ee = obs["robot0_eef_pos"]
    end_grip = obs.get("robot0_gripper_qpos", np.zeros(2))
    print(f"  [{label}] dEE={ (end_ee-start_ee).round(4) }, dGrip={ (end_grip-start_grip).round(4) }")

env.close()
print("\nDone.")
