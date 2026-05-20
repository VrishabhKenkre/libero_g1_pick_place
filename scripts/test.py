import os, h5py, numpy as np
os.environ["MUJOCO_GL"] = "egl"
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

# ── Check Panda init_state structure ─────────────────────────────────────────
demo_path = os.path.join(get_libero_path("datasets"), "libero_spatial",
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5")
with h5py.File(demo_path, "r") as f:
    init_state = f["data/demo_0"].attrs["init_state"]
    states     = f["data/demo_0/states"][:]   # (T, ?)

print(f"init_state shape : {init_state.shape}  → {len(init_state)} dims")
print(f"states shape     : {states.shape}")
print(f"states[0] == init_state? {np.allclose(states[0], init_state)}")

# ── Check G1 sim structure ────────────────────────────────────────────────────
benchmark_dict = benchmark.get_benchmark_dict()
task_suite     = benchmark_dict["libero_spatial"]()
task           = task_suite.get_task(0)
task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

env = OffScreenRenderEnv(
    bddl_file_name=task_bddl_file,
    robots=["G1ArmsOnly"],
    camera_heights=128, camera_widths=128,
    camera_names=["agentview"],
)
env.seed(0)
env.reset()

def get_sim(env):
    for e in [env, getattr(env,'env',None), getattr(getattr(env,'env',None),'env',None)]:
        if e is not None and hasattr(e, 'sim'):
            return e.sim
    raise RuntimeError("sim not found")

sim = get_sim(env)
print(f"\nG1 sim.data.qpos shape : {sim.data.qpos.shape}  → {len(sim.data.qpos)} dims")
print(f"G1 sim.data.qvel shape : {sim.data.qvel.shape}  → {len(sim.data.qvel)} dims")
print(f"G1 qpos + qvel         : {len(sim.data.qpos) + len(sim.data.qvel)} dims")

# Does set_state_from_flattened exist?
print(f"\nhas set_state_from_flattened: {hasattr(sim, 'set_state_from_flattened')}")

# Try using it with init_state directly
try:
    sim.set_state_from_flattened(init_state)
    sim.forward()
    print("set_state_from_flattened(init_state) WORKED")
except Exception as e:
    print(f"set_state_from_flattened failed: {e}")

env.close()