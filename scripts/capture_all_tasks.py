import os
import cv2
os.environ["MUJOCO_GL"] = "egl"
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

os.makedirs("screenshots", exist_ok=True)

benchmark_dict = benchmark.get_benchmark_dict()

suites = ["libero_spatial", "libero_goal", "libero_object", "libero_10", "libero_90"]

for suite_name in suites:
    task_suite = benchmark_dict[suite_name]()
    for task_id in range(len(task_suite.tasks)):
        task = task_suite.get_task(task_id)
        task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        print(f"[{suite_name}] task {task_id}: {task.language}")

        try:
            env = OffScreenRenderEnv(
                bddl_file_name=task_bddl_file,
                robots=["G1ArmsOnly"],
                camera_heights=256,
                camera_widths=256,
                camera_names=["agentview"],
            )
            env.seed(0)
            obs = env.reset()

            frame = obs["agentview_image"]
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            frame = cv2.flip(frame, 0)
            cv2.putText(frame, f"{suite_name} t{task_id}", (80, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

            fname = f"screenshots/{suite_name}_task{task_id:03d}.png"
            cv2.imwrite(fname, frame)
            env.close()
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

print("Done. Screenshots saved to screenshots/")