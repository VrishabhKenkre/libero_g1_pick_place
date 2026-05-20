# libero-g1

Unitree G1 humanoid in LIBERO benchmark.

---

## Overview

This repo adapts the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) manipulation benchmark to support the Unitree G1 humanoid robot in place of the default Franka Panda arm. The goal is to evaluate π0.5 VLA policies trained on Panda demonstrations on the G1 robot.

---

## Setup

### 1. Create conda environment

```bash
conda create -n libero python=3.8.13
conda activate libero
```

### 2. Clone and install LIBERO

```bash
git clone https://github.com/adrao1/libero-g1.git
cd libero-g1
pip install -r requirements.txt
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 \
    --extra-index-url https://download.pytorch.org/whl/cu113
pip install -e .
```

### 3. Configure LIBERO paths

On first run LIBERO creates a config file at `~/.libero/config.yaml`. If this file already exists from a previous install pointing to the wrong paths, overwrite it:

```bash
python -c "
from libero.libero import set_libero_default_path
set_libero_default_path('/path/to/libero-g1/libero/libero')
"
```

Then fix the datasets path separately since it lives one level up:

```bash
python -c "
import yaml
with open('/home/USER/.libero/config.yaml', 'r') as f:
    config = yaml.safe_load(f)
config['datasets'] = '/path/to/libero-g1/datasets'
with open('/home/USER/.libero/config.yaml', 'w') as f:
    yaml.dump(config, f)
"
```

Verify:
```bash
cat ~/.libero/config.yaml
```

### 4. Download datasets

```bash
python benchmark_scripts/download_libero_datasets.py \
    --download-dir /path/to/libero-g1/datasets \
    --use-huggingface
```

This downloads `libero_spatial`, `libero_goal`, and `libero_object` (~19GB total). For long downloads on a remote machine run inside tmux:

```bash
tmux new -s libero-download
# run download command inside
# detach: Ctrl+B, D
# reattach: tmux attach -t libero-download
```

### 5. Test environment

```bash
MUJOCO_GL=egl python test_libero.py
```

This runs a Panda demo replay from `libero_spatial` and saves `test_output.mp4`.

---

## How robots work in LIBERO

Understanding the robot stack is essential for adding new robots.

### Architecture

```
OffScreenRenderEnv(robots=["Panda"])
    ↓
Libero_Tabletop_Manipulation
    prepends "Mounted" → robots=["MountedPanda"]
    ↓
ROBOT_CLASS_MAPPING["MountedPanda"] → SingleArm controller
    ↓
MountedPanda (LIBERO wrapper)
    init_qpos, base_xpos_offset, default_gripper
    ↓
robots/panda/robot.xml          grippers/panda_gripper.xml
joints, links, meshes           fingers, grip_site, actuators
                ↑
        attaches at right_hand body
```

### Key files

**robosuite site-packages** (physics layer):
- `robosuite/models/assets/robots/panda/robot.xml` — arm kinematics, joint limits, meshes
- `robosuite/models/assets/grippers/panda_gripper.xml` — gripper fingers, actuators, grip_site
- `robosuite/models/robots/manipulators/panda_robot.py` — robosuite Python class
- `robosuite/models/grippers/panda_gripper.py` — gripper Python class with `_important_geoms`

**LIBERO repo** (benchmark layer):
- `libero/libero/envs/robots/mounted_panda.py` — LIBERO wrapper with tuned `init_qpos` and `base_xpos_offset`
- `libero/libero/envs/robots/__init__.py` — registers `"MountedPanda": SingleArm` in `ROBOT_CLASS_MAPPING`

### The "Mounted" prefix

`Libero_Tabletop_Manipulation.__init__` automatically prepends "Mounted" to whatever robot name you pass in:

```python
kwargs.update({"robots": [f"Mounted{robot_name}" for robot_name in kwargs["robots"]]})
```

So you always pass `robots=["Panda"]` but register `"MountedPanda"` in `ROBOT_CLASS_MAPPING`.

### Gripper attachment

The robot XML ends with a `right_hand` placeholder body (no geometry). At runtime robosuite merges the gripper XML as a child of `right_hand`. The gripper XML root body is `right_gripper` which connects there. This means the arm and gripper are completely independent — any gripper can be attached to any arm.

### Action space

`action_dim = arm_dof + gripper_dof`

- Panda: 7 arm joints + 1 gripper = 8
- G1 arms-only: 7 arm joints + 1 gripper (JacoThreeFingerGripper maps 3 fingers to single open/close) = 7

Saved init states are robot-specific — Panda demos cannot be replayed on G1 due to state dimension mismatch.

---

## G1 integration

### Files added

```
libero/libero/envs/robots/
├── g1_arms_only.py              # LIBERO wrapper for G1
├── g1/
│   ├── robot_armsonly.xml       # G1 right arm only, ends with right_hand
│   └── meshes/                  # STL meshes from unitree_mujoco
│       ├── torso_link.STL
│       ├── right_shoulder_pitch_link.STL
│       ├── right_shoulder_roll_link.STL
│       ├── right_shoulder_yaw_link.STL
│       ├── right_elbow_link.STL
│       ├── right_wrist_roll_link.STL
│       ├── right_wrist_pitch_link.STL
│       └── right_wrist_yaw_link.STL
```

### What was stripped from the 29dof model

The full `g1_29dof.xml` from [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) includes legs, waist, torso, and both arms. For LIBERO manipulation we keep only:

- `torso_link` as a static fixed base (no `floating_base_joint`)
- Right arm: `shoulder_pitch → shoulder_roll → shoulder_yaw → elbow → wrist_roll → wrist_pitch → wrist_yaw`
- `right_hand` placeholder body at end of `right_wrist_yaw_link` (gripper attaches here)

Everything else (left arm, both legs, waist joints, floating base) is removed.

### Gripper

Uses `JacoThreeFingerGripper` — already available in robosuite. 3 fingers (thumb, index, pinky) with tendon coupling. Chosen as the closest available approximation to the G1's physical end effector.

### Using G1 in evaluation

```python
from libero.libero.envs import OffScreenRenderEnv

env = OffScreenRenderEnv(
    bddl_file_name=task_bddl_file,
    robots=["G1ArmsOnly"],
    camera_heights=256,
    camera_widths=256,
)
```

### Registration

In `libero/libero/envs/robots/__init__.py`:

```python
from .g1_arms_only import MountedG1ArmsOnly
ROBOT_CLASS_MAPPING.update({
    "MountedG1ArmsOnly": SingleArm,
})
```

---

## Headless rendering

Always set `MUJOCO_GL=egl` when running on a server without a display:

```bash
MUJOCO_GL=egl python your_script.py
```

Optionally specify GPU:
```bash
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 python your_script.py
```

---

## Available datasets

| Dataset | Tasks | Size | Use |
|---|---|---|---|
| libero_spatial | 10 | 5.9GB | Spatial generalization |
| libero_goal | 10 | 6.0GB | Goal conditioning |
| libero_object | 10 | 7.0GB | Object generalization |
| libero_10 | 10 | — | Lifelong learning (downstream) |
| libero_90 | 90 | — | Lifelong learning (pretraining) |

The first three are the standard cross-embodiment evaluation suites.

---

## Troubleshooting

**Wrong paths after fresh install**
If `get_libero_path("bddl_files")` returns a path from a different installation, `~/.libero/config.yaml` has stale paths from a previous `pip install -e .`. Overwrite it using `set_libero_default_path()` as described in setup step 3.

**Import resolves to wrong libero**
```bash
python -c "import libero.libero; print(libero.libero.__file__)"
pip show libero
cat ~/miniconda3/envs/libero/lib/python3.8/site-packages/libero.egg-link
```
The egg-link should point to your repo. If not, `pip uninstall libero && pip install -e .` from your repo root.

**Mesh not found errors**
The `meshdir` attribute in robot XMLs is resolved by robosuite relative to its own assets directory, not relative to the XML file. Use absolute paths in mesh `file` attributes for XMLs outside robosuite's assets.
