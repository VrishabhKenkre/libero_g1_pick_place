import h5py
import numpy as np

path = "/home/vlakbnn/aditya/LIBERO/datasets/libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5"

with h5py.File(path, "r") as f:
    # --- Top-level structure ---
    print("=== TOP LEVEL ===")
    print(list(f.keys()))
    
    # --- Data-level attrs (env metadata) ---
    print("\n=== DATA ATTRS ===")
    for k, v in f["data"].attrs.items():
        print(f"  {k}: {v}")

    # --- Demo structure ---
    demos = list(f["data"].keys())
    print(f"\n=== DEMOS ({len(demos)} total) ===")
    demo = f[f"data/{demos[0]}"]
    print("Demo keys:", list(demo.keys()))
    print("Demo attrs:", dict(demo.attrs))

    # --- Actions ---
    actions = demo["actions"][:]
    print(f"\n=== ACTIONS ===")
    print("Shape:", actions.shape)        # (T, D)
    print("Min:  ", actions.min(axis=0))
    print("Max:  ", actions.max(axis=0))
    print("Sample[0]:", actions[0])
    print("Sample[1]:", actions[1])

    # --- Observations ---
    print("\n=== OBS KEYS ===")
    if "obs" in demo:
        for k in demo["obs"].keys():
            print(f"  {k}: {demo['obs'][k].shape}")

    # --- States ---
    if "states" in demo:
        states = demo["states"][:]
        print(f"\n=== STATES ===")
        print("Shape:", states.shape)