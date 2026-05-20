import os
import numpy as np
os.environ["MUJOCO_GL"] = "egl"

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

task_suite = benchmark.get_benchmark_dict()["libero_spatial"]()
task = task_suite.get_task(0)
task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

env = OffScreenRenderEnv(
    bddl_file_name=task_bddl_file,
    robots=["G1ArmsOnly"],
    camera_heights=256,
    camera_widths=256,
    camera_names=["agentview"],
)
env.seed(0)
obs = env.reset()

target_pos = np.array([-0.208, 0.0, 1.173])  # panda's EEF start

print(f"G1 start:  {obs['robot0_eef_pos']}")
print(f"Target:    {target_pos}")
print(f"Initial error: {np.linalg.norm(target_pos - obs['robot0_eef_pos']):.4f}m")
print("\nDriving to target...")

for i in range(1000):
    delta = target_pos - obs["robot0_eef_pos"]
    error = np.linalg.norm(delta)
    if error < 0.002:
        print(f"Converged at step {i}, error={error:.4f}m")
        break
    action = np.zeros(7)
    action[:3] = np.clip(delta * 20, -1, 1)
    action[6] = -1  # gripper open
    obs, _, _, _ = env.step(action)
    if i % 100 == 0:
        print(f"  step {i:4d} | eef={obs['robot0_eef_pos'].round(4)} | error={error:.4f}m")

print("\n=== RESULT ===")
print(f"Final EEF:    {obs['robot0_eef_pos']}")
print(f"Final error:  {np.linalg.norm(target_pos - obs['robot0_eef_pos']):.4f}m")
print(f"Joint angles: {obs['robot0_joint_pos']}")
print(f"\nPaste this into g1_arms_only.py as init_qpos:")
print(f"return np.array({list(obs['robot0_joint_pos'].round(6))})")

env.close()