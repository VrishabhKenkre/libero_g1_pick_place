import os
os.environ["MUJOCO_GL"] = "egl"
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

task_suite = benchmark.get_benchmark_dict()["libero_90"]()
task = task_suite.get_task(0)
task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

env = OffScreenRenderEnv(
    bddl_file_name=task_bddl_file,
    robots=["Panda"],
    camera_heights=256,
    camera_widths=256,
    camera_names=["agentview"],
)
env.seed(0)
obs = env.reset()

print("Panda joint names:", env.robots[0].robot_model.actuators)
print("Panda init joints:", obs["robot0_joint_pos"])

env2 = OffScreenRenderEnv(
    bddl_file_name=task_bddl_file,
    robots=["G1ArmsOnly"],
    camera_heights=256,
    camera_widths=256,
    camera_names=["agentview"],
)
env2.seed(0)
obs2 = env2.reset()
print("G1 joint names:", env2.robots[0].robot_model.actuators)
print("G1 init joints:", obs2["robot0_joint_pos"])

env.close()
env2.close()