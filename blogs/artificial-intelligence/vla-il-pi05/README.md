---
blogpost: true
blog_title: "Teaching a Robot Arm to Stack Blocks: Imitation Learning with π0.5 on AMD GPUs"
date: "14 Dec 2026"
author: "Arkojit Ghosh, Mehdi Saeedi, Amey Pore, Lueder Kahrs"
thumbnail: 'pi05-imitation-learning-thumbnail.png'
tags: "Fine-Tuning, AI/ML, PyTorch"
category: "Applications & models"
target_audience: "Physical AI engineers and scientists"
key_value_propositions: "Using AMD GPUs for an end-to-end pipeline for imitation learning for robotics"
language: English
myst:
    html_meta:
        "author": "Arkojit Ghosh, Mehdi Saeedi, Amey Pore, Lueder Kahrs"
        "description lang=en": "Building an imitation learning pipeline with AMD GPUs and using it to fine-tune a π0.5 VLA to teach a robotic arm to stack one block on another"
        "keywords": "robotics,ai,instinct,radeon,vla,pi05,imitation learning,teleoperation,"
        "vertical": "Robotics, AI"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Applications and Models"
        "amd_blog_hardware_platforms": "Instinct GPUs, Radeon Graphics"
        "amd_blog_development_tools": "ROCm Software"
        "amd_blog_applications": "Industrial / Robotics, Edge Computing"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Arkojit Ghosh, Mehdi Saeedi"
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

# Teaching a Robot Arm to Stack Blocks: Imitation Learning with π<sub>0.5</sub> on AMD GPUs

Imitation learning is a well-studied method to train a robot to do tasks. It involves humans using a teleoperation setup to collect a dataset of many demonstrations showing the robot performing different tasks, then training (usually) a deep neural network policy on that data. VLA (vision-language-action) models are a recent advancement in policy architecture and offer major advantages over previous model types. In this blog, we demonstrate an end-to-end imitation learning pipeline for collecting data, training and doing inference with a π<sub>0.5</sub> model [[1]](#ref-1) on a Franka robot for a block stacking task on AMD GPUs.

## Background

VLAs offer a big advantage over previous types of models like ACTs (action chunking transformers) [[2]](#ref-2) and DiTs (diffusion transformers) [[3]](#ref-3) in two ways:

- VLAs are built with VLMs that provide large-scale generalist and reasoning capabilities, enabling robots to learn many complex, long-horizon tasks with the same model.
- Most VLAs come pre-trained with large datasets of real robot data across many different robot platforms [[4]](#ref-4), allowing them to adapt to new robot platforms and task definitions with relatively few demonstrations compared to ACTs and DiTs.

Imitation learning is a popular technique to teach a real robot to do tasks. Most robot learning pipelines usually employ some combination of imitation learning and reinforcement learning. While both have their strengths, imitation learning’s primary advantage over reinforcement learning is that it significantly improves the sample efficiency of the training data. A few expert demonstrations can go a long way, especially for control and manipulation tasks that come naturally to humans.

The Franka Research 3 robot is a 7-DOF manipulator arm and is a widely used platform for physical AI research.

## Task Overview

Below is a picture of the robot workspace.

```{image} images/robot_home.jpg
:alt: Franka Research 3 robot in its starting home position with a red block and a yellow block on the table
:width: 80%
```

The robot starts at a home position that is centered directly in front of its base and at a height that gives it a good view of its work area. Its gripper is always facing straight down at a locked orientation.

The work area is a raised platform roughly 15 cm above the robot base. This is important because this approximate z-height gives the Franka a wide xy-plane reachability while its gripper orientation is locked.

The work area contains one red block and one yellow block, both matching the orientation of the robot base. They are arranged randomly (not too close to have space for the gripper fingers) and always at least partially in view of the wrist camera from the home position.

The task we collect data for is “stack the yellow block on the red block”.

## Workspace Computer Setup

Below is a diagram of the workspace computer setup.

```{image} images/workspace_dataflow.png
:alt: Data flow diagram: Haply Inverse3 and cameras feed the Linux desktop orchestrator, which sends ROS 2 commands over a wired local network (plus a direct administrative/power link to the control box) to the real-time mini-PC, which sends libfranka commands at 1000 Hz to the Franka control box driving the Franka Research 3 arm; robot state flows back.
:width: 100%
```

The setup consists of 3 computers connected through ethernet cables on a local network: The Franka control box, a mini-PC with a real-time Linux kernel, and a Linux desktop with a 32 GB [AMD Radeon™ AI PRO R9700 GPU](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html) and 64 GB of RAM. The desktop and mini-PC communicate using [ROS 2](https://docs.ros.org/) [[5]](#ref-5), while the mini-PC runs a C++ communication API provided by Franka called [libfranka](https://github.com/frankaemika/libfranka) [[6]](#ref-6) that talks to the control box.

The desktop is the “orchestrator” machine. It is responsible for VLA inference, running the human teleoperation device, capturing videos from multiple cameras and synchronizing collection across multiple data streams. The cameras are connected directly to the desktop but all real-time communication between the desktop and the control box goes through the real-time mini-PC. This is because libfranka has very strict timing needs, requiring commands to be sent at 1000 Hz.

Having these on a wired local network setup with low latency is essential as network delays can cause dropped commands that cause the robot to enter its reflex state, i.e. it stops moving abruptly and requires the demonstration to be restarted.

## Data Collection Setup

Below is the teleoperation data collection station, with the Haply Inverse3 controller on the left and a monitor showing the live camera feeds of the red and yellow blocks.

```{image} images/teleop_setup.jpg
:alt: Teleoperation data collection station: Haply Inverse3 controller on the left and a monitor showing the data collection interface with live camera feeds of the red and yellow blocks
:width: 100%
```

### Human Controller Interface

We use a [Haply Inverse3](https://www.haply.co/inverse3) controller. It supports precise 3D haptic feedback for contact-rich tasks, but we primarily use its high-fidelity 3D motion tracking. Intuitively, moving the Haply controller in 3D space moves an invisible target point that the robot “chases” and settles on. The Haply controller produces a stream of absolute target coordinates (x, y, z).

The controller is aligned so the user can operate it as if they were looking through the wrist camera. Its output is scaled so its control space roughly matches the working space of the robot. The VerseGrip, which the user holds to move the controller, has two buttons, which we map to a **clutch** and a **gripper toggle**. The gripper toggle switches the gripper between open and closed. The clutch must be held down for controller motion to be sent to the robot. This avoids unintended motion when the user lets go of the controller, and allows them to reposition the controller before starting a motion.

### Real-Time Robot Control

To provide the smoothed high-frequency trajectory required by the control box, the real-time mini-PC runs an **inverse kinematics controller**. It interpolates the stream of Haply target points into an S-curve trajectory, bounded by Cartesian limits on jerk, acceleration and velocity, and converts that trajectory into joint angle commands for the control box. Setting these limits is a trade-off. If they are too low, the robot moves sluggishly. If they are too high, we risk recording small, unintentional movements by the human operator, which could hurt the final model. We tuned these values to a sweet spot that intuitively felt best for the human operator.

### Cameras

Below, we show how our cameras are positioned and their view of the scene.

```{image} images/cameras.jpg
:alt: Left: photo of the work area with the three cameras circled in red and labelled: wrist - RealSense D405 on the gripper, scene 1 - Luxonis OAK-1 and scene 2 - Luxonis OAK-1 on stands. Right: the live views from the wrist camera (top) and the two scene cameras, cropped from the data collection interface.
:width: 80%
```

We set up one wrist camera and two scene cameras. All 3 cameras are connected to USB 3.0 ports of the desktop for high bandwidth data transfer.

- Two well-placed scene cameras give the best results for block stacking tasks. A lone scene camera would have blind spots where the block to be stacked would occlude the target block. We use [Luxonis OAK-1](https://shop.luxonis.com/products/oak-1) cameras for these.
- The wrist camera, a [RealSense D405](https://www.realsenseai.com/products/stereo-depth-camera-d405/), has been carefully attached to the Franka gripper in a pose where it is able to see its own gripper while still having a good view of the scene.

### Data Schema

**Visual**: We collect the 3 camera observations, scaling and cropping them down to 224×224 RGB videos.

**State**: We collect the 3 **absolute** **Cartesian position** (x,y,z) coordinates of the gripper in the base frame, the 7 **joint angles** of the Franka, and the **gripper closedness** normalized to between 0 and 1.

**Action**: From the recorded state, we generate two different action schemas: **joint angle delta** and **Cartesian delta**. Both are calculated for every frame by finding the delta between the recorded values of the next frame and the current frame. Both schemas also append the **gripper action** as an absolute target calculated from the gripper states, i.e. when the gripper state starts changing from 0 to 1, the gripper action flips to 1 to close the gripper and vice versa.

All recorded data is synchronized to 25 Hz by using the latest available data for every frame. Once the raw data is collected, we convert it into the standardized LeRobot dataset.

### Data Collection Strategy

Defining a good data collection strategy is important for imitation learning. The right strategy can vary between tasks. In general, high-quality and evenly distributed demonstrations matter more than raw volume. A high-quality demonstration avoids unnecessary hesitation and tries to be smooth and consistent, not just quick.

We roughly divided the work area into a 3×3 grid of invisible cells and collected one demonstration for every possible arrangement of the red and yellow blocks in different cells. This created a total of 9×8 = 72 demonstrations. On top of this, we added 40 episodes of random arrangements, giving us a total of 112 demonstrations.

## Training Setup

Training is run on a SLURM cluster node of 8× [AMD Instinct™ MI300X GPUs](https://www.amd.com/en/products/accelerators/instinct/mi300.html) using distributed data parallelism. We use the [LeRobot](https://huggingface.co/lerobot) training framework with PyTorch and the pretrained [pi05_base](https://huggingface.co/lerobot/pi05_base) checkpoint, the LeRobot release of the π<sub>0.5</sub> base model from [openpi](https://github.com/Physical-Intelligence/openpi) [[7]](#ref-7). Training had to use the same LeRobot version as the desktop, which is pinned to an older release for ROS 2 compatibility.

We fine-tune π<sub>0.5</sub> to predict a chunk of 50 actions (2 s of trajectory at 25 Hz). For this dataset, a global batch size of 64 (8 per GPU) and up to 10k training steps gave good results. We held out about 10% of the demonstrations (12 of 112) for evaluation. Validation loss began to rise around 4k–7k steps, but the checkpoints that did best on the real robot came later, around 7k–10k steps.

## Inference Setup

### Model Inference

The desktop’s AMD Radeon™ AI PRO R9700 GPU is used to run inference for the trained π<sub>0.5</sub> model. The ~10 GB model comfortably fits in the 32 GB VRAM available. We use a “latest-available” real-time synchronization method to feed video and state observation streams to the model. While the model predicts a chunk of 50 actions (2 s of trajectory), we only use the first 25 actions to get 1 s of trajectory, a balance between inference delay and reactiveness.

### Inference Robot Control

As in the Haply control setup above, the VLA inference outputs are fed to a **rigid controller** running on the mini-PC that smooths and interpolates them to 1000 Hz before streaming to the control box. If the model was trained in Cartesian space we use an **inverse kinematics** controller and if it was trained in joint-space we use a **direct joint command** controller.

The only difference from the teleoperation collection controller is that it fully executes each action frame delta before moving on to the next. This is a subtle but important difference because the VLA produces action deltas while the Haply controller sends absolute positions. If we simply chased a moving target, the end effector would not faithfully recreate the intended trajectory of the chunk and try to create a shortcut through it.

Below is a visual representation of the difference in trajectory produced by these two controllers.

```{image} images/action_chunk_path.png
:alt: Side-by-side comparison of one 25-frame action chunk. Left: when the controller chases a target that jumps ahead every frame, the arm lags behind and takes a shortcut, deviating from the intended path. Right: when each action delta is fully executed before the next, the arm follows the intended path exactly.
:width: 100%
```

## Results

| Scenario | Scene Blocks | Instruction | 40 demos<br>(36 train + 4 eval)<br>success rate | 112 demos<br>(100 train + 12 eval)<br>success rate |
| --- | --- | --- | --- | --- |
| In-distribution | 1 red, 1 yellow | “stack the yellow block on the red block” | 5/7 | 7/7 |
| Out-of-distribution instruction | 1 red, 1 yellow | “stack the red block on the yellow block” | 1/3 | 2/3 |
| Out-of-distribution scene | 1 red, 1 yellow, 1 green | “stack the yellow block on the red block” | 0/2* | 0/2* |
| In-distribution (joint-space model) | 1 red, 1 yellow | “stack the yellow block on the red block” | not trained | 0/2* |

*\* Partial failures: the yellow block was picked up but dropped in an incorrect location.*

We fine-tuned three models: two Cartesian-space models, one on a 40-demonstration subset and one on the full 112 demonstrations, and a joint-space model on the full 112 demonstrations. We evaluated them on the scenarios in the table above. These are small, qualitative evaluations, with 7, 3, or 2 trials per scenario. On the in-distribution task, the primary failure mode was the gripper hovering around the yellow block without managing to grasp it.

We tried an out-of-distribution instruction that swaps the block order, and both Cartesian-space models did surprisingly well, with failure modes similar to those observed on the in-distribution task.

We also tried an out-of-distribution scene by adding a green distractor block while keeping the original instruction. Neither Cartesian-space model completed the task, but all attempts were partial failures.

Finally, the joint-space model showed the same partial failure on the in-distribution task: the yellow block was picked up but dropped in the wrong location.

## Summary

In this blog, we built an end-to-end imitation learning pipeline for a Franka Research 3 arm. We collected teleoperated demonstrations of stacking two blocks using a Haply Inverse3 controller, used this data to fine-tune the π<sub>0.5</sub> VLA on a node with 8 AMD Instinct MI300X GPUs, then ran inference of the trained VLA on a desktop AMD Radeon AI PRO R9700 GPU to operate the robot arm.

This approach shows how much VLA pretraining can reduce the data burden. With only 40 demonstrations, the model succeeded on 5 of 7 in-distribution trials. With 112 demonstrations, it succeeded on 7 of 7 trials. It also partially generalized to a swapped instruction and to a scene with a distractor block. In our tests, a Cartesian-space model outperformed a joint-space model fine-tuned from the same checkpoint. In our experience, a similar task with ACT policies [[2]](#ref-2) required 100+ demonstrations and failed to generalize as well to out-of-distribution scenarios.

Looking ahead, our next step is to tackle longer-horizon, multi-task, contact-rich tasks that humans naturally excel at, such as plugging into and unplugging from an electrical outlet, cleaning plates, or assembling boxes. A key part of this work is replacing our rigid real-time controller with a compliance controller. That would pair well with the precise haptic feedback of the Haply Inverse3 and let the arm modulate its forces without entering its reflex state. Stay tuned for follow-up posts from our team as we push these tasks forward.

## References

<a id="ref-1">[1]</a> Physical Intelligence, “π0.5: a Vision-Language-Action Model with Open-World Generalization,” *arXiv preprint arXiv:2504.16054*, 2025. [https://arxiv.org/abs/2504.16054](https://arxiv.org/abs/2504.16054)

<a id="ref-2">[2]</a> T. Z. Zhao, V. Kumar, S. Levine, and C. Finn, “Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware,” *Robotics: Science and Systems*, 2023. [https://arxiv.org/abs/2304.13705](https://arxiv.org/abs/2304.13705)

<a id="ref-3">[3]</a> C. Chi, Z. Xu, S. Feng, E. Cousineau, Y. Du, B. Burchfiel, R. Tedrake, and S. Song, “Diffusion Policy: Visuomotor Policy Learning via Action Diffusion,” *Robotics: Science and Systems*, 2023. [https://arxiv.org/abs/2303.04137](https://arxiv.org/abs/2303.04137)

<a id="ref-4">[4]</a> Open X-Embodiment Collaboration, “Open X-Embodiment: Robotic Learning Datasets and RT-X Models,” *arXiv preprint arXiv:2310.08864*, 2023. [https://arxiv.org/abs/2310.08864](https://arxiv.org/abs/2310.08864)

<a id="ref-5">[5]</a> Open Robotics, “ROS 2 Documentation.” [https://docs.ros.org/](https://docs.ros.org/)

<a id="ref-6">[6]</a> Franka Robotics, “libfranka: C++ library for Franka Robotics research robots.” [https://github.com/frankaemika/libfranka](https://github.com/frankaemika/libfranka)

<a id="ref-7">[7]</a> Physical Intelligence, “openpi: Open-Source Models for Robotics,” GitHub, 2024. [https://github.com/Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)

## Third-Party Licenses

[LeRobot](https://github.com/huggingface/lerobot) and [openpi](https://github.com/Physical-Intelligence/openpi) are licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

The π<sub>0.5</sub> weights used in this blog are derived from PaliGemma (a Gemma 2B language backbone and a Gemma 300M action expert) and are subject to the [Gemma Terms of Use](https://gemma.ai/resources/terms/).

## Disclaimers

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information.
However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes.
THIS INFORMATION IS PROVIDED ‘AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.
AMD, the AMD Arrow logo, AMD Instinct™, AMD Radeon™, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies.
Linux® is the registered trademark of Linus Torvalds in the U.S. and other countries.
PyTorch, the PyTorch logo and any related marks are trademarks of The Linux Foundation.
© 2026 Advanced Micro Devices, Inc. All rights reserved
