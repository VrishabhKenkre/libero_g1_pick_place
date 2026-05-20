import h5py
import numpy as np
import argparse
import os

def inspect_demo(hdf5_path, demo_id=0):
    with h5py.File(hdf5_path, 'r') as f:
        demos = list(f['data'].keys())
        print(f"File: {os.path.basename(hdf5_path)}")
        print(f"Total demos: {len(demos)}")
        
        demo = f[f'data/demo_{demo_id}']
        actions = demo['actions'][:]
        rewards = demo['rewards'][:]
        
        print(f"\nDemo {demo_id}: {len(actions)} steps")
        print(f"Keys: {list(demo.keys())}")
        print(f"Action space: {actions.shape}")
        print(f"Obs keys: {list(demo['obs'].keys())}")
        
        print(f"\n{'step':>4} {'x':>7} {'y':>7} {'z':>7} {'roll':>7} {'pitch':>7} {'yaw':>7} {'grip':>5} {'rew':>4}")
        print("-" * 65)
        for i, (a, r) in enumerate(zip(actions, rewards)):
            print(f"{i:4d} {a[0]:7.3f} {a[1]:7.3f} {a[2]:7.3f} {a[3]:7.3f} {a[4]:7.3f} {a[5]:7.3f} {a[6]:+5.1f} {r:4.0f}")
        
        # find grasp and success
        grasp_step = next((i for i, a in enumerate(actions) if a[6] > 0), None)
        success_step = next((i for i, r in enumerate(rewards) if r > 0), None)
        print(f"\nGripper closes at step: {grasp_step}")
        print(f"Task succeeds at step: {success_step}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("hdf5_path", type=str)
    parser.add_argument("--demo", type=int, default=0)
    args = parser.parse_args()
    inspect_demo(args.hdf5_path, args.demo)
