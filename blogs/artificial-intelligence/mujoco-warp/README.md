---
blogpost: true
blog_title: "Robot Reinforcement Learning on AMD GPUs with Warp and MuJoCo Warp"
date: "11 Dec 2026"
author: "Rishi Madduri, Zhihui Du, Mukhil Azhagan Mallaiyan Sathiaseelan, Yao Liu, Phani Vaddadi, Vish Vadlamani"
thumbnail: 'amd-warp-mujoco-warp-robot-rl-blog.png'
tags: "AI/ML"
category: "Applications & models"
target_audience: "Robotics Engineers, Kernel Developers, RL Researchers"
key_value_propositions: "Run Warp and MuJoCo Warp on AMD Instinct GPUs"
language: English
myst:
    html_meta:
        "author": "Rishi Madduri, Zhihui Du, Mukhil Azhagan Mallaiyan Sathiaseelan, Yao Liu, Phani Vaddadi, Vish Vadlamani"
        "description lang=en": "Simulate robots and train RL policies on AMD Instinct GPUs with Warp and MuJoCo Warp, from Docker setup to custom Python kernels and on-GPU training."
        "keywords": "Warp, MuJoCo Warp, MuJoCo, ROCm, AMD Instinct GPUs, Reinforcement Learning, Robotics, Physics Simulation, MI350X, MI355X, Python GPU Kernels, GPU Simulation, Parallel Simulation, PyTorch, HIP, Docker, Robot Learning, PPO"
        "vertical": "Robotics"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Applications and Models"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "AI Training"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Rishi Madduri, Zhihui Du, Mukhil Azhagan Mallaiyan Sathiaseelan, Yao Liu, Phani Vaddadi, Vish Vadlamani"
---

<!---
Copyright (c) 2026 Advanced Micro Devices, Inc. (AMD)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
--->

# Robot Reinforcement Learning on AMD GPUs with Warp and MuJoCo Warp

Training a robot controller with reinforcement learning (RL) takes millions of physics-simulation steps. An effective way to generate those steps is to simulate thousands of copies of the robot at once on a GPU while keeping the rest of the training loop there as well. In this blog, you will do exactly that on AMD Instinct GPUs with two open-source libraries: Warp, a Python framework for writing GPU kernels, and MuJoCo Warp, the MuJoCo physics engine built on top of Warp. You will build a ready-to-use Docker image, write your first Warp kernel, and then train a Unitree Go1 quadruped to walk by simulating 4,096 copies of the robot in parallel under a shared policy. The physics, observations, rewards, resets, and PyTorch policy remain on the GPU. The examples in this blog target AMD Instinct MI350X and MI355X GPUs.

## Introducing Warp and MuJoCo Warp

[Warp](https://github.com/AMD-Ecosystem/warp) is a Python framework for high-performance simulation and graphics code. You write regular Python functions, mark them with `@wp.kernel`, and Warp just-in-time compiles them into GPU kernels. Warp ships with primitives for physics, robotics, and geometry processing, and its arrays can be shared with PyTorch without copying. The ROCm port of Warp adds support for AMD Instinct GPUs through the Heterogeneous-compute Interface for Portability (HIP), so the same Python kernels run on AMD Instinct MI350X and MI355X GPUs, as well as on MI300X and MI325X GPUs.

[MuJoCo Warp](https://github.com/AMD-Ecosystem/mujoco_warp) (MJWarp) is a GPU implementation of the [MuJoCo](https://github.com/google-deepmind/mujoco) physics simulator, written in Warp. Instead of simulating one robot at a time, MJWarp simulates many independent copies of a scene, called *worlds*, in a single batch. This workload pattern is well suited to RL: each world is one environment, and thousands of environments step forward together.

The software stack consists of:

- **Your code**: training loop, policy network (PyTorch), and custom Warp kernels for observations, rewards, and resets
- **MuJoCo Warp**: batched physics simulation
- **Warp**: Python-to-GPU kernel compilation and memory management
- **ROCm and HIP**: AMD GPU runtime and compiler
- **AMD Instinct GPUs**: GPU hardware

## Prerequisites

To follow along, you need:

- An AMD Instinct MI350X or MI355X GPU on a Linux host. The same steps also work on MI300X and MI325X GPUs with the gfx942 Docker target described in the next section.
- The AMD GPU driver and [Docker](https://docs.docker.com/engine/install/) installed on the host.
- Familiarity with Python and basic PyTorch concepts. Knowing the basics of RL helps with the training section but is not required.

## Set Up Warp and MuJoCo Warp with Docker

The MJWarp repository includes a Dockerfile that builds the ROCm port of Warp from source for your GPU architecture and installs MJWarp, MuJoCo, and PyTorch for ROCm on top of it. This blog uses that Dockerfile for reproducibility.

- [Warp for ROCm on GitHub](https://github.com/AMD-Ecosystem/warp)
- [MuJoCo Warp for ROCm on GitHub](https://github.com/AMD-Ecosystem/mujoco_warp)
- [Dockerfile](https://github.com/AMD-Ecosystem/mujoco_warp/blob/amd-integration/docker/rocm/Dockerfile)

Follow these steps to build and launch the container.

1. Clone the MJWarp repository. The Dockerfile copies the repository, including the examples used in this blog, into the image, so run the Docker build from the repository root.

   ```bash
   git clone https://github.com/AMD-Ecosystem/mujoco_warp.git
   cd mujoco_warp
   ```

2. Build the image for your GPU. The Dockerfile has one target per GPU architecture, and the two targets use different ROCm and PyTorch versions:

   | GPU            | Architecture | Docker target       | ROCm   | PyTorch |
   | -------------- | ------------ | ------------------- | ------ | ------- |
   | MI350X, MI355X | gfx950       | `mujocowarp_gfx950` | 10.1.0 | 2.14.0  |
   | MI300X, MI325X | gfx942       | `mujocowarp_gfx942` | 7.2    | 2.9.1   |

   The gfx950 target starts from the `rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0` base image, which comes with PyTorch preinstalled. The gfx942 target starts from the `rocm/dev-ubuntu-24.04:7.2-complete` base image and installs PyTorch for ROCm 7.2 during the build. Both targets build the same Warp release (1.13.0) for their respective GPU architectures and install MuJoCo 3.9.0.

   On an MI350X or MI355X system, run:

   ```bash
   docker build --network=host -f docker/rocm/Dockerfile \
       --target mujocowarp_gfx950 -t mujoco-warp:gfx950 .
   ```

   On an MI300X or MI325X system, use `--target mujocowarp_gfx942` instead. Not sure which GPU you have? Run `amd-smi static --asic` and look for `TARGET_GRAPHICS_VERSION`.

3. Create a working directory on the host and launch the container with access to the GPUs:

   ```bash
   mkdir -p ~/mjwarp-blog && cd ~/mjwarp-blog
   docker run --rm -it \
       --device /dev/kfd \
       --device /dev/dri \
       --group-add video \
       --shm-size 16G \
       -v $PWD:/workspace/output \
       -w /workspace/output \
       mujoco-warp:gfx950
   ```

   The `-v` flag mounts your working directory into the container, so the files you create while following this blog, such as the trained policy and the animation, are saved on the host. On an MI300X or MI325X system, use `mujoco-warp:gfx942` in place of `mujoco-warp:gfx950`.

4. Verify that Warp sees your GPUs:

   ```bash
   python -c "import warp as wp; wp.init(); print(wp.get_devices())"
   ```

   Warp prints a short summary of the ROCm version and your GPUs, followed by the device list—for example, `['cpu', 'cuda:0']` on a single-GPU system. Warp uses the `cuda` device name for GPUs on all backends, so `cuda:0` is your first AMD Instinct GPU. PyTorch for ROCm follows the same convention, which is why the code in this blog uses `"cuda"` as the device name.

```{note}
The examples in this blog run on a single GPU, `cuda:0`. To choose which physical GPU that is on a multi-GPU system, set `HIP_VISIBLE_DEVICES` inside the container, for example, `export HIP_VISIBLE_DEVICES=3`.
```

## Write Your First Warp Kernel

Before simulating robots, get familiar with how Warp works. The following kernel advances one million damped springs by one time step. Each GPU thread handles one spring: `wp.tid()` returns the index of the current thread, and `wp.launch()` runs the kernel over `dim` threads.

Save the following code as `warp_hello.py` in your working directory:

```python
import torch
import warp as wp

wp.init()
print("Warp devices:", wp.get_devices())


@wp.kernel
def damped_spring(
  x: wp.array(dtype=float),
  v: wp.array(dtype=float),
  k: float,
  c: float,
  dt: float,
):
  i = wp.tid()
  a = -k * x[i] - c * v[i]
  v[i] = v[i] + a * dt
  x[i] = x[i] + v[i] * dt


n = 1_000_000

# Launch Warp kernels on PyTorch's stream so the two libraries stay ordered on the same stream.
with wp.ScopedStream(wp.stream_from_torch()):
  # Start from a PyTorch tensor and hand it to Warp without copying.
  x = wp.from_torch(torch.linspace(-1.0, 1.0, n, device="cuda"))
  v = wp.zeros(n, dtype=float, device=x.device)

  for _ in range(1000):
    wp.launch(damped_spring, dim=n, inputs=[x, v, 10.0, 0.5, 0.001])

  # Read the result back in PyTorch, again without copying.
  print("max |x| after 1000 steps:", wp.to_torch(x).abs().max().item())
```

Run it:

```bash
python warp_hello.py
```

```text
Warp devices: ['cpu', 'cuda:0']
max |x| after 1000 steps: 0.7793802618980408
```

Along with this output, Warp logs a line for each module it loads. The first run takes a little longer because Warp compiles the kernel for your GPU and marks it `(compiled)`. Warp caches the compiled kernel; on subsequent runs in the same container, Warp marks it `(cached)`, and the script starts immediately.

Three Warp features from this example appear throughout the rest of the blog:

- `wp.from_torch()` and `wp.to_torch()` share memory between Warp and PyTorch without copying. A PyTorch tensor and a Warp array can point at the same GPU buffer.
- `wp.stream_from_torch()` returns PyTorch's current GPU stream. Launching Warp kernels inside `wp.ScopedStream()` on that stream keeps PyTorch and Warp operations in submission order on that stream, so a PyTorch read is not issued while a Warp kernel on the same stream is still writing the buffer. Call `wp.init()` before `wp.stream_from_torch()`.
- Kernels are typed: `wp.array(dtype=float)` is a 1D array, and `wp.array2d(dtype=float)` is a 2D array indexed as `a[i, j]`.

## Train a Quadruped to Walk with Warp and MuJoCo Warp

Now combine the two libraries to train a robot. In this section, you train the [Unitree Go1](https://www.unitree.com/go1/), a 12-joint quadruped, to move forward, backward, and sideways and to turn at commanded rates. You simulate 4,096 Go1 robots in parallel with MJWarp and train a single policy for all of them with a plain PyTorch implementation of [Proximal Policy Optimization (PPO)](https://arxiv.org/abs/1707.06347), a widely used RL algorithm. The task design follows the Go1 velocity-tracking task of [mjlab](https://github.com/AMD-Ecosystem/mjlab).

The complete example lives in the MJWarp repository under [`examples/`](https://github.com/AMD-Ecosystem/mujoco_warp/tree/amd-integration/examples) and is already inside the Docker image at `/workspace/mujoco_warp/examples`:

- [`train_go1.py`](https://github.com/AMD-Ecosystem/mujoco_warp/blob/amd-integration/examples/train_go1.py) builds the environment and trains the policy.
- [`render_go1.py`](https://github.com/AMD-Ecosystem/mujoco_warp/blob/amd-integration/examples/render_go1.py) runs the trained policy and saves an animation.

The training loop keeps the simulation state and its main tensors on the GPU:

1. MJWarp simulates 4,096 Go1 robots in parallel. Each robot receives its own random velocity command every 3–8 seconds. About 10% of the commands are zero, which teaches the robot to stand still.
2. A Warp kernel writes each robot's observation (trunk linear and angular velocities, projected gravity, joint angles and velocities, the previous action, and the velocity command) into a Warp array. PyTorch reads it through a zero-copy view.
3. The PyTorch policy network computes actions, which are converted to joint position targets and written directly into MJWarp's control array through another zero-copy view.
4. A Warp kernel computes rewards and detects robots that have fallen over. `mjw.reset_data()` and a reset kernel restart only those robots.

The following sections walk through the key parts of `train_go1.py`.

### Load the Robot Model

The Go1 model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), a collection of high-quality MuJoCo robot models. On first use, `load_go1_model()` downloads only the Go1 folder from Menagerie into your working directory. It then loads the scene (the robot, a floor, and lighting) with `mujoco.MjSpec` and adjusts the simulation options before compiling the model:

```python
def load_go1_model() -> mujoco.MjModel:
  """Loads the Unitree Go1 scene from MuJoCo Menagerie, downloading it on first use."""
  if not (MENAGERIE_DIR / "unitree_go1").exists():
    subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", MENAGERIE_URL, MENAGERIE_DIR], check=True)
    subprocess.run(["git", "-C", MENAGERIE_DIR, "sparse-checkout", "set", "unitree_go1"], check=True)
    subprocess.run(["git", "-C", MENAGERIE_DIR, "checkout", "-q", MENAGERIE_REF], check=True)

  spec = mujoco.MjSpec.from_file(str(MENAGERIE_DIR / "unitree_go1" / "scene.xml"))
  # A 5 ms time step with fewer solver iterations keeps thousands of worlds fast and stable.
  spec.option.timestep = 0.005
  spec.option.iterations = 10
  spec.option.ls_iterations = 20
  return spec.compile()
```

The time step sets how much simulated time elapses per physics step. The `iterations` and `ls_iterations` options cap how many iterations the constraint solver and its line search run on each step, down from MuJoCo's defaults of 100 and 50.

### How MuJoCo Simulates the Go1

MuJoCo splits a simulation into two parts. The *model* holds everything that never changes: body masses, collision shapes, joint ranges, and actuator gains. `load_go1_model()` returns it as a CPU `MjModel`, and MJWarp copies it to the GPU as `m`. The *data* holds everything that changes as the simulation runs: positions, velocities, contacts, and motor commands. MJWarp keeps the data for every world on the GPU as `d`.

The simulated Go1 weighs 12.7 kg and has a 5.2 kg trunk and four legs, abbreviated FR, FL, RR, and RL for front-right, front-left, rear-right, and rear-left. Each leg has three hinge joints. The hip joint swings the leg sideways, the thigh joint swings it forward and backward, and the calf joint bends the knee. The trunk is not fixed to the world. A *free joint* lets it move and rotate in any direction, so the robot has 6 + 12 = 18 degrees of freedom.

Each leg joint is driven by a *position actuator*. Instead of choosing a torque, the controller sets a target angle in `d.ctrl`, and the actuator applies a torque of 100 N·m per radian of error between the target and the current angle. The model limits the actuator force to 23.7 N·m, or 35.55 N·m for the knee. The actuator behaves like a stiff spring that pulls the joint toward its target. The policy in this blog only chooses those targets.

Every call to `mjw.step()` advances all worlds by one time step. For each world, MuJoCo:

1. Computes the position of every body from the joint angles.
2. Finds contacts between collision shapes. When the Go1 is walking, only its four spherical feet, each with a radius of 2.3 cm, touch the floor. A fallen robot also touches it with its trunk and legs.
3. Solves for the forces that keep the feet from passing through the floor, reduce sliding, and hold joints inside their limits.
4. Combines those forces with gravity and the actuator torques, and then updates the velocities and positions.

MJWarp stores the state of all worlds in 2D arrays, with the world index first:

| Array         | Shape           | Contents                                                                                                                                                    |
| ------------- | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `d.qpos`      | (nworld, 19)    | `[0:3]` trunk position (m), `[3:7]` trunk orientation as a quaternion `(w, x, y, z)`, `[7:19]` the 12 joint angles (rad)                                    |
| `d.qvel`      | (nworld, 18)    | `[0:3]` trunk linear velocity in the world frame (m/s), `[3:6]` trunk angular velocity in the trunk frame (rad/s), `[6:18]` the 12 joint velocities (rad/s) |
| `d.ctrl`      | (nworld, 12)    | Target angle of each joint (rad)                                                                                                                            |
| `d.site_xpos` | (nworld, nsite) | World position of each *site*, a named point on the robot. The Go1 has a site at the center of each foot.                                                   |

The joints are ordered first by leg (FR, FL, RR, RL) and then by joint (hip, thigh, calf) within each leg. The actuators use the same order, so `d.ctrl[world, j]` drives the joint whose angle is `d.qpos[world, 7 + j]`.

Note that the joint-velocity indices in `qvel` begin at 6 rather than 7: the free joint needs four numbers for its orientation but only three for its angular velocity, so joint velocity `j` lives at `d.qvel[world, 6 + j]`. The two arrays also use different frames for the trunk. MuJoCo stores the free joint's linear velocity in the world frame and its angular velocity in the trunk frame. If you adapt the kernels below to another robot, check both offsets and frames, because an incorrect index silently produces incorrect observations instead of an error.

### Write the Environment Logic as Warp Kernels

Three Warp kernels implement the environment: `observe`, `compute_reward`, and `reset_pose`. A helper function, `base_state`, is shared by `observe` and `compute_reward`. Each kernel launches one GPU thread per world and reads or writes MJWarp's state arrays directly.

The velocity commands are defined relative to the robot's heading, so the kernels need the trunk's velocity in the trunk frame. The `base_state` helper uses the trunk quaternion to rotate the world-frame linear velocity into the trunk frame. The angular velocity is already in the trunk frame, so it is used as is. The helper also rotates the world's "down" direction, `(0, 0, -1)`, into the trunk frame. This *projected-gravity* vector indicates the robot's tilt: the vector is `(0, 0, -1)` when the trunk is level, and its x and y components grow as the trunk pitches or rolls. A function marked with `@wp.func`, such as `base_state`, is not launched on its own. It can be called from any Warp kernel and can return several values:

```python
@wp.func
def base_state(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), world: int):
  """Returns the trunk velocity, angular velocity, and gravity direction in the trunk frame."""
  # MuJoCo stores quaternions as (w, x, y, z) and Warp as (x, y, z, w).
  quat = wp.quat(qpos[world, 4], qpos[world, 5], qpos[world, 6], qpos[world, 3])
  lin_vel = wp.quat_rotate_inv(quat, wp.vec3(qvel[world, 0], qvel[world, 1], qvel[world, 2]))
  ang_vel = wp.vec3(qvel[world, 3], qvel[world, 4], qvel[world, 5])
  gravity = wp.quat_rotate_inv(quat, wp.vec3(0.0, 0.0, -1.0))
  return lin_vel, ang_vel, gravity
```

The `observe` kernel builds the 48-element observation vector for each robot. This is everything the policy knows about the robot and its task:

| `obs` index | Contents                                                         | Source               |
| ----------- | ---------------------------------------------------------------- | -------------------- |
| 0–2         | Trunk linear velocity in the trunk frame                         | `qvel[0:3]`, rotated |
| 3–5         | Trunk angular velocity in the trunk frame                        | `qvel[3:6]`          |
| 6–8         | Projected gravity                                                | `qpos[3:7]`          |
| 9–20        | Joint angles relative to the default standing pose               | `qpos[7:19]`         |
| 21–32       | Joint velocities                                                 | `qvel[6:18]`         |
| 33–44       | The policy's previous action                                     | `last_action`        |
| 45–47       | Velocity command: forward (m/s), sideways (m/s), turning (rad/s) | `command`            |

The default standing pose comes from the model's `home` keyframe, with each leg's hip, thigh, and calf joints at 0, 0.9, and −1.8 radians:

```python
@wp.kernel
def observe(
  qpos: wp.array2d(dtype=float),
  qvel: wp.array2d(dtype=float),
  default_qpos: wp.array(dtype=float),
  last_action: wp.array2d(dtype=float),
  command: wp.array2d(dtype=float),
  obs: wp.array2d(dtype=float),
):
  world = wp.tid()
  lin_vel, ang_vel, gravity = base_state(qpos, qvel, world)
  for i in range(3):
    obs[world, i] = lin_vel[i]
    obs[world, 3 + i] = ang_vel[i]
    obs[world, 6 + i] = gravity[i]
    obs[world, 9 + 3 * NJOINT + i] = command[world, i]
  for j in range(NJOINT):
    obs[world, 9 + j] = qpos[world, 7 + j] - default_qpos[j]
    obs[world, 9 + NJOINT + j] = qvel[world, 6 + j]
    obs[world, 9 + 2 * NJOINT + j] = last_action[world, j]
```

The `compute_reward` kernel is where the walking behavior is defined. The policy receives no description of walking. It only learns to repeat whatever earns more reward, so these terms are the whole specification of the task:

| Term                     | Weight | What it rewards or penalizes                                                                                                              |
| ------------------------ | ------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Linear velocity tracking | +2     | Forward and lateral trunk velocities close to their commanded values, while penalizing vertical motion                                    |
| Turning tracking         | +2     | Turning rate close to the command, while penalizing roll and pitch rates                                                                  |
| Upright                  | +1     | Trunk level, measured by the x and y components of projected gravity                                                                      |
| Default pose             | +1     | Joints near the standing pose, enforced more strictly when the command is to stand still                                                  |
| Joint limits             | −1     | Joints outside the middle 90% of their range                                                                                              |
| Action rate              | −0.1   | Large changes in the action from one policy step to the next, which cause jerky motion                                                    |
| Foot clearance           | −2     | Feet moving horizontally while away from the 10 cm swing height, which encourages lifting rather than dragging them (only when moving)    |
| Foot slip                | −0.1   | Feet that slide while less than 3.5 cm above the ground (only when moving)                                                                |

Each positive term has the form `exp(-error / scale)`. It equals 1 when the error is zero and approaches 0 as the error grows, so the four positive terms add up to at most 6. The kernel multiplies the total by the 0.02-second policy step, so the `reward per second` value printed by the training script has a ceiling of 6.

The kernel reads foot positions from MJWarp's `site_xpos` array and estimates foot velocities from how far each foot moved since the previous step. It also flags robots whose trunk tilts more than 70 degrees as fallen. The z component of projected gravity is −1 when the trunk is level and rises to −cos(70°) ≈ −0.342 at a 70-degree tilt:

```python
@wp.kernel
def compute_reward(
  qpos: wp.array2d(dtype=float),
  qvel: wp.array2d(dtype=float),
  site_xpos: wp.array2d(dtype=wp.vec3),
  feet: wp.vec4i,
  command: wp.array2d(dtype=float),
  action: wp.array2d(dtype=float),
  last_action: wp.array2d(dtype=float),
  default_qpos: wp.array(dtype=float),
  pose_std: wp.array(dtype=float),
  joint_lo: wp.array(dtype=float),
  joint_hi: wp.array(dtype=float),
  just_reset: wp.array(dtype=bool),
  foot_pos_prev: wp.array2d(dtype=wp.vec3),
  reward: wp.array(dtype=float),
  fell: wp.array(dtype=bool),
):
  world = wp.tid()
  lin_vel, ang_vel, gravity = base_state(qpos, qvel, world)
  cmd_x = command[world, 0]
  cmd_y = command[world, 1]
  cmd_yaw = command[world, 2]
  moving = wp.sqrt(cmd_x * cmd_x + cmd_y * cmd_y) + wp.abs(cmd_yaw) > 0.05

  # Track the commanded velocity while keeping the trunk level.
  lin_err = (cmd_x - lin_vel[0]) ** 2.0 + (cmd_y - lin_vel[1]) ** 2.0 + lin_vel[2] ** 2.0
  ang_err = (cmd_yaw - ang_vel[2]) ** 2.0 + ang_vel[0] ** 2.0 + ang_vel[1] ** 2.0
  tilt = gravity[0] ** 2.0 + gravity[1] ** 2.0

  # Stay close to the default pose, more strictly when standing still, and inside the joint limits.
  pose_err = float(0.0)
  limit_err = float(0.0)
  for j in range(NJOINT):
    q = qpos[world, 7 + j]
    std = pose_std[j]
    if not moving:
      std = 0.2 * std
    pose_err += (q - default_qpos[j]) ** 2.0 / (std * std)
    limit_err += wp.max(joint_lo[j] - q, 0.0) + wp.max(q - joint_hi[j], 0.0)

  # Penalize jerky actions.
  action_rate = float(0.0)
  for j in range(NJOINT):
    action_rate += (action[world, j] - last_action[world, j]) ** 2.0

  # Lift swinging feet to 10 cm and don't let feet slide while they're on the ground.
  clearance = float(0.0)
  slip = float(0.0)
  for f in range(NFOOT):
    pos = site_xpos[world, feet[f]]
    speed = float(0.0)
    if not just_reset[world]:
      vel = (pos - foot_pos_prev[world, f]) / POLICY_DT
      speed = wp.sqrt(vel[0] * vel[0] + vel[1] * vel[1])
    clearance += wp.abs(pos[2] - 0.1) * speed
    if pos[2] < 0.035:
      slip += speed * speed
    foot_pos_prev[world, f] = pos

  r = 2.0 * wp.exp(-lin_err / 0.25) + 2.0 * wp.exp(-ang_err / 0.5) + wp.exp(-tilt / 0.2)
  r += wp.exp(-pose_err / float(NJOINT))
  r -= limit_err + 0.1 * action_rate
  if moving:
    r -= 2.0 * clearance + 0.1 * slip
  reward[world] = r * POLICY_DT

  # The robot has fallen once the trunk tilts more than 70 degrees from upright.
  fell[world] = gravity[2] > -0.342
```

Writing the reward as a Warp kernel means each robot's reward is computed by its own GPU thread, directly from the simulation state. Loops over joints and feet, branches, and vector math use Warp's supported subset of Python syntax.

The third kernel, `reset_pose`, puts every robot whose `done` flag is set back into the standing pose. It places the trunk at a height of 30 cm, slightly above the nominal standing height of 27 cm, so the robot drops onto its feet instead of starting inside the floor:

```python
@wp.kernel
def reset_pose(
  done: wp.array(dtype=bool),
  default_qpos: wp.array(dtype=float),
  qpos: wp.array2d(dtype=float),
):
  world = wp.tid()
  if not done[world]:
    return
  qpos[world, 2] = 0.3
  for j in range(NJOINT):
    qpos[world, 7 + j] = default_qpos[j]
```

### Connect MuJoCo Warp to PyTorch

The `Go1Env` class wraps MJWarp in the reset and step interface that RL code expects. When a `Go1Env` instance is created, it loads the model, copies it to the GPU with `mjw.put_model()`, and allocates the state for all worlds with `mjw.make_data()`:

```python
    self.mjm = load_go1_model()
    self.m = mjw.put_model(self.mjm)
    self.d = mjw.make_data(self.mjm, nworld=nworld, nconmax=32, njmax=128)
```

GPU arrays have a fixed size, so `mjw.make_data()` needs to know in advance how many contacts and constraints the simulation can produce:

- `nconmax=32` reserves 32 contacts per world. MJWarp pools these slots across all worlds, so one world can use more than 32 contacts as long as the total stays below `32 × nworld`.
- `njmax=128` is the maximum number of constraint rows in each world. The solver computes one force for each row. The Go1 model uses elliptic friction cones, and its feet use six-dimensional contacts (`condim="6"`) that resist sliding, twisting, and rolling, so each foot contact adds six rows, one for the normal force and five for friction, and each of the 12 leg joints adds one row for its built-in friction. A Go1 standing on four feet therefore needs 4 × 6 + 12 = 36 rows. The trunk and leg collision shapes use frictionless one-dimensional contacts, so each of their contacts with the floor adds one row, and each joint at its limit adds one.

These capacity parameters also affect memory use and performance, so choose the smallest values that do not overflow. In representative runs, each walking Go1 had about three contacts on average and used no more than six contacts or 42 constraint rows. Robots flailing with random actions used no more than 66 rows. When a step exceeds either limit, MJWarp prints a GPU warning, such as `nefc overflow - please increase njmax to 180`. Treat any rollout with an overflow as invalid: increase `nconmax` or `njmax` to at least the suggested value and rerun it. If you omit both arguments, MJWarp estimates them from the model.

It then creates zero-copy PyTorch views of every buffer the training loop needs, including MJWarp's own control array:

```python
    # Zero-copy PyTorch views of Warp and MuJoCo Warp memory.
    self.obs = wp.to_torch(self.obs_wp)
    self.reward = wp.to_torch(self.reward_wp)
    self.fell = wp.to_torch(self.fell_wp)
    self.done = wp.to_torch(self.done_wp)
    self.action = wp.to_torch(self.action_wp)
    self.last_action = wp.to_torch(self.last_action_wp)
    self.command = wp.to_torch(self.command_wp)
    self.ctrl = wp.to_torch(self.d.ctrl)
    self.default_ctrl = wp.to_torch(self.default_qpos_wp)
```

Resetting finished worlds takes one MJWarp call and one Warp kernel. `mjw.reset_data()` restores the default state of every world whose `done` flag is set, and `reset_pose` then stands those robots up again:

```python
  def _reset_done_worlds(self):
    mjw.reset_data(self.m, self.d, self.done_wp)
    wp.launch(reset_pose, dim=self.nworld, inputs=[self.done_wp, self.default_qpos_wp, self.d.qpos])
    self.last_action.masked_fill_(self.done.unsqueeze(-1), 0.0)
    self.episode_steps.masked_fill_(self.done, 0)
```

The `step()` method is where everything comes together. It turns the policy's actions into joint targets in MJWarp's `ctrl` array, advances the physics, runs the reward kernel, decides which worlds are done with PyTorch, resets only those worlds, and computes the next observations:

```python
  def step(self, action: torch.Tensor):
    """Applies actions, steps physics, and resets finished worlds.

    Returns observations, rewards, done flags, and the lengths of the episodes that just finished.
    """
    # The actuators are ordered like the joints, so each action offsets its joint's position target.
    self.action.copy_(action)
    self.ctrl.copy_(self.default_ctrl + ACTION_SCALE * action)
    for _ in range(DECIMATION):
      mjw.step(self.m, self.d)

    wp.launch(
      compute_reward,
      dim=self.nworld,
      inputs=[
        self.d.qpos,
        self.d.qvel,
        self.d.site_xpos,
        self.feet,
        self.command_wp,
        self.action_wp,
        self.last_action_wp,
        self.default_qpos_wp,
        self.pose_std_wp,
        self.joint_lo_wp,
        self.joint_hi_wp,
        self.done_wp,
      ],
      outputs=[self.foot_pos_prev_wp, self.reward_wp, self.fell_wp],
    )
    self.last_action.copy_(action)
    self.episode_steps += 1
    torch.logical_or(self.fell, self.episode_steps >= EPISODE_STEPS, out=self.done)
    finished_lengths = self.episode_steps[self.done].clone()

    self._reset_done_worlds()
    self._update_commands()
    self._observe()
    return self.obs, self.reward, self.done, finished_lengths
```

A few details are worth calling out:

- `mjw.step()` advances all 4,096 worlds by one 5-ms physics step. The policy acts every `DECIMATION = 4` physics steps, so it runs at 50 Hz, a typical control rate for legged robots.
- Each action offsets a joint's target angle from the default standing pose by `ACTION_SCALE = 0.25` radians per unit of action. The policy does not need to learn the standing pose from scratch.
- `compute_reward` reads `done_wp` before it's updated, so it knows which worlds were reset in the previous step and skips their foot velocity estimate for one step.
- `torch.logical_or(..., out=self.done)` writes the done flags into the `done` view, which shares memory with the Warp array `done_wp`. `mjw.reset_data()` then reads that same memory as a per-world mask and resets only the finished worlds, while every other world keeps walking.
- An episode ends when the robot falls or upon reaching 1,000 policy steps (20 seconds of simulated time).

### Train the Policy with PPO

The rest of `train_go1.py` is a standard PPO implementation in PyTorch:

- `ActorCritic` holds two networks with three hidden layers of 512, 256, and 128 units. The actor outputs the mean of a Gaussian distribution over the 12 joint actions, and the critic estimates the expected return from the current state. A running normalizer scales every observation to zero mean and unit variance before either network sees it.
- Each training iteration collects 24 steps from all 4,096 worlds (98,304 samples), computes advantages with generalized advantage estimation (GAE), and runs five epochs of PPO updates with the clipped objective. The learning rate adapts after every update to keep the policy from changing too much at once.
- The script runs 500 iterations, prints progress every 50 iterations, and saves the policy to `go1_policy.pt`.

The whole script runs inside `with wp.ScopedStream(wp.stream_from_torch()):`, so Warp kernels, MJWarp physics, and PyTorch operations all run in order on the same GPU stream.

In our test on a single AMD Instinct MI350X GPU, the complete first run of 500 iterations took approximately 16 minutes 29 seconds, including the first-run model download and Warp kernel compilation.

Start training from your working directory:

```bash
python /workspace/mujoco_warp/examples/train_go1.py
```

The first iteration takes longer than the rest because Warp compiles the MJWarp and environment kernels for your GPU before they run for the first time.

The script prints the reward per second of simulated time, the number of falls during the iteration (summed over all 4,096 robots and the iteration's 24 policy steps), the mean length of the episodes that finished, and the velocity error. This error is the mean Euclidean difference between the robots' actual and commanded x/y linear velocities; it does not include yaw-rate error. At the start, the untrained policy outputs random joint actions, so many robots fall and none follow their commands. Within the first 100 iterations, the robots learn to stay on their feet and start walking. By the end of training, falls are rare, episodes run to the 20-second limit, and the robots track their linear-velocity commands to within about 0.12 m/s. The following output is from a run on a single AMD Instinct MI350X GPU:

```text
iteration    1 | reward per second -1.43 | falls   139 | mean episode length   0.4 s | velocity error 0.62 m/s
iteration   50 | reward per second  2.03 | falls     7 | mean episode length   9.3 s | velocity error 0.18 m/s
iteration  100 | reward per second  2.62 | falls     0 | mean episode length  20.0 s | velocity error 0.13 m/s
iteration  150 | reward per second  2.88 | falls     0 | mean episode length  20.0 s | velocity error 0.13 m/s
iteration  200 | reward per second  2.99 | falls     1 | mean episode length  19.9 s | velocity error 0.12 m/s
iteration  250 | reward per second  3.08 | falls     0 | mean episode length  20.0 s | velocity error 0.12 m/s
iteration  300 | reward per second  3.24 | falls     0 | mean episode length  20.0 s | velocity error 0.12 m/s
iteration  350 | reward per second  3.39 | falls     0 | mean episode length  20.0 s | velocity error 0.12 m/s
iteration  400 | reward per second  3.53 | falls     0 | mean episode length  20.0 s | velocity error 0.11 m/s
iteration  450 | reward per second  3.54 | falls     0 | mean episode length  20.0 s | velocity error 0.11 m/s
iteration  500 | reward per second  3.55 | falls     0 | mean episode length  20.0 s | velocity error 0.12 m/s
Saved policy to go1_policy.pt
```

Your numbers will differ from run to run. In a representative run, falls dropped to nearly zero and the velocity error shrank as the robots learned to walk.

### Watch the Trained Policy

To see the result, run the trained policy in a single world and render it with MuJoCo's built-in renderer:

```bash
python /workspace/mujoco_warp/examples/render_go1.py
```

MuJoCo renders the frames off-screen in software with Off-Screen Mesa (OSMesa). The Docker image already includes OSMesa and selects it by setting `MUJOCO_GL=osmesa`.

`render_go1.py` reuses `Go1Env` with one world and gives the robot a fixed sequence of commands: stand still, walk forward, walk while turning, step sideways, and stop. It uses the policy's mean action without exploration noise, while the physics continues to run on the GPU with MJWarp. To draw a frame, the script copies the GPU state of world 0 back into a regular MuJoCo `MjData` with `mjw.get_data_into()` and renders it with `mujoco.Renderer` from a camera that follows the robot:

```python
  obs = env.reset()
  step = 0
  with torch.no_grad():
    for seconds, *command in COMMANDS:
      env.command[:] = torch.tensor(command, device=env.command.device)
      for _ in range(round(seconds / POLICY_DT)):
        obs, _, _, _ = env.step(policy.act(obs))
        if step % RENDER_EVERY == 0:
          # Copy world 0 back into a CPU MjData and render it with MuJoCo's renderer.
          mjw.get_data_into(mjd, env.mjm, env.d)
          mujoco.mj_forward(env.mjm, mjd)
          renderer.update_scene(mjd, camera=camera)
          frames.append(Image.fromarray(renderer.render()))
        step += 1
```

The script saves the frames as `go1.gif`. Open the file from your working directory on the host to watch the trained Go1 follow its commands. As you can see in the following animation, the trained Go1 walks steadily and changes speed and direction as the velocity commands change.

```{figure} images/go1.gif
:align: center
:width: 800px
:alt: Trained Unitree Go1 policy walking on commanded velocities
```

### Try It Yourself

Because the environment logic lives in a few short Warp kernels, it's easy to experiment. Here are a few ideas:

- Change the commands in `render_go1.py` to steer the robot along a different path, or widen `COMMAND_RANGE` in `train_go1.py` to train a faster robot.
- Change the reward terms in `compute_reward`, for example by adjusting their weights, or by raising the hard-coded foot clearance target of `0.1` m to make the robot step higher.
- Change `NWORLD` to trade off the number of parallel robots against the number of iterations. Because this also changes the rollout and minibatch sizes, retune the PPO settings accordingly.
- Load another compatible free-base robot from MuJoCo Menagerie and adapt the `observe`, `compute_reward`, and `reset_pose` kernels to it. Update the topology, actuator assumptions, `NJOINT`, and the `qpos` and `qvel` offsets for the new robot. Also replace the Go1-specific names in the scripts: the foot site names `FR`, `FL`, `RR`, and `RL`, the `home` keyframe, the `"calf"` match that sets `pose_std`, and the `trunk` body that the camera in `render_go1.py` tracks. Watch for overflow warnings in case it needs larger `nconmax` and `njmax` values.

## Troubleshooting

Here are some common issues and how to resolve them:

- **`wp.get_devices()` lists only `cpu`.** The container cannot see the GPUs. Make sure you passed `--device /dev/kfd --device /dev/dri --group-add video` to `docker run`, and check that `HIP_VISIBLE_DEVICES` is not set to an empty or invalid value.
- **`AttributeError: 'NoneType' object has no attribute 'cuda_devices'` from `wp.stream_from_torch()`.** Warp hasn't been initialized yet. Call `wp.init()` before `wp.stream_from_torch()`.
- **`train_go1.py` fails with a `git clone` error.** On first use, the script downloads the Go1 model from MuJoCo Menagerie on GitHub into `mujoco_menagerie/` in your working directory. Make sure the container has network access. If a download was interrupted, delete the partial `mujoco_menagerie/` folder and run the script again.
- **Results look wrong or change between runs when you mix Warp and PyTorch.** Warp and PyTorch use different GPU streams by default. Wrap code that mixes the two in `with wp.ScopedStream(wp.stream_from_torch()):`, as the examples in this blog do.

## Summary

In this blog, you set up Warp and MuJoCo Warp on AMD Instinct GPUs with a single Docker build, wrote your first Warp kernel, and shared its data with PyTorch without copying. You then trained a Unitree Go1 quadruped to walk at commanded velocities with PPO by simulating 4,096 robots in parallel with MuJoCo Warp on an AMD Instinct MI350X GPU. The observations, rewards, and per-world resets were implemented as Warp kernels that operate directly on the simulation state. The simulation state, environment tensors, and policy remain GPU-resident during training, with Python orchestrating execution and small readbacks used for solver convergence and progress reporting. A future blog will examine simulation and training performance on AMD Instinct GPUs.

Because MuJoCo Warp is implemented with Warp, the ROCm ports of Warp and MuJoCo Warp are what allow that stack to run on AMD Instinct GPUs. Application code written against the MuJoCo Warp API can be run on those ports, and custom logic can be added as Python kernels. Explore the [Warp examples](https://github.com/AMD-Ecosystem/warp/tree/amd-integration/warp/examples) and the [MuJoCo Warp documentation](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html) to continue building and to train your own robots on AMD Instinct GPUs.

## Acknowledgments

The authors wish to acknowledge the following AMD team members who supported this work: Aditya Bhattacharji, Pankaj Gupta, Anisha Sankar, Amit Kumar, Ram Seenivasan, Eliot Li, Ian Dass, Kiran Thumma, Aakash Sudhanwa, Ehud Sharlin, Saad Rahim, Lucia Cao, Jacky Zhao, Zhen Han, Junhua (Richard) Hou, Carlus Huang, Hai Xiao, Wenbo Shao, Marco Grond, and Sriranjani Ramasubramanian.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED “AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED “AS IS” WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

AMD, the AMD Arrow logo, AMD Instinct, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved.
