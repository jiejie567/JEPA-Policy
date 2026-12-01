<div align="center">

# JEPA Policy

**Diffusion-Free Imitation Learning via Paired Action and Future Representation Prediction**

Jie Xu<sup>*</sup>, Kangjin Yu, Ziyi Jin, Junjie Gao, Liqing Chen, Yixian Li, Shuai Tian, Zhongpu Xia

**Anyverse Dynamics, China**

<sup>*</sup> Corresponding author: Jie Xu ([jeff_xu_0503@foxmail.com](mailto:jeff_xu_0503@foxmail.com))

<a href="https://anyverse.com/"><img src="docs/images/anyverse-dynamics-logo.png" width="260" alt="Anyverse Dynamics"></a>

<p>
  <a href="https://arxiv.org/abs/2609.09630"><img src="https://img.shields.io/badge/arXiv-2609.09630-b31b1b.svg" alt="arXiv 2609.09630"></a>
  <a href="https://jiejie567.github.io/JEPA-Policy/"><img src="https://img.shields.io/badge/Project_Page-Live-2563eb.svg" alt="Project Page"></a>
  <a href="https://github.com/jiejie567/JEPA-Policy/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-16a34a.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776ab.svg" alt="Python 3.12">
</p>

[Paper](https://arxiv.org/abs/2609.09630) · [Project Page](https://jiejie567.github.io/JEPA-Policy/) · [Real-Robot Stack](real_robot/README.md) · [Baselines](baselines/README.md)

</div>

English | [中文](./README_CN.md)

JEPA Policy jointly predicts an expert action chunk and a latent future observation representation from the current observation inside one shared bidirectional Transformer. Both targets are paired from the same demonstration segment with stop-gradient applied to the live encoder's future target — requiring no pixel decoder, video pretraining, or EMA target encoder. At inference, it preserves a deterministic two-pass budget (`τ = 0.9` coarse anchor → `1 − τ = 0.1` refinement), adding only `0.29 ms` (`+2.2%`) over action-only [Minimal Iterative Policy (MIP)](https://github.com/simchowitzlabpublic/much-ado-about-noising).

## Highlights

- **Consistent 9-task gain:** Improves mean best-checkpoint success over action-only MIP across **9/9** simulated tasks (`83.0%` vs. `77.4%`, `+5.6 pts`, Wilcoxon `p = 0.0039`), and beats 100-step Diffusion Policy (`75.1%`, `+7.9 pts`).
- **Two-pass diffusion-free speed:** `13.2 ms` (`p95 = 14.5 ms`) model latency on PPU (`batch 1`, `44.0M` params) vs. `12.9 ms` for MIP and `439.5 ms` for 100-step Diffusion Policy (**33× speedup**).
- **Verified shared-stack mechanism:** Outperforms matched heavier Dual-independent (`76.3%`, `48.4M`) and Dual-cross (`77.6%`, `53.7M`) topologies under identical losses via direct future-to-action gradient coupling (`2.9%` early gradient share).
- **Bimanual ARX-5 real-robot stack:** Reaches **`66.9%`** episode-weighted success across **630 unfiltered episodes** (`5` tasks), vs. `54.7%` (MIP), `31.8%` (DP-16), and `18.7%` (DP-100), with `20.1 / 63.3 ms` live RTX 3090 latency fitting a `10 Hz` synchronous loop (`8/8` executable actions per chunk).

## Video

<table align="center"><tr><td width="640">

https://github.com/user-attachments/assets/71be708b-ebd8-4e8f-9317-58a0c748d889

</td></tr></table>

Overview of the method, synchronized Coffee Preparation and Tool Hang rollouts, inference latency, and five ARX-5 physical-robot tasks. Play here or [watch on the project page](https://jiejie567.github.io/JEPA-Policy/#film). The video is silent; full-screen playback is recommended for architecture diagrams.

## Method at a glance

<p align="center">
  <a href="docs/images/method-comparison.jpg"><img src="docs/images/method-comparison.jpg" width="460" alt="Comparison of Diffusion Policy, plain JEPA, ACT-JEPA, and JEPA Policy"></a>
</p>

Architectural comparison across Diffusion Policy, plain JEPA, ACT-JEPA, and JEPA Policy. In JEPA Policy, action tokens and future-latent tokens attend mutually across every Transformer layer (no causal mask), with end-to-end visual encoder training from scratch.

## Results at a glance

<p align="center">
  <a href="docs/images/simulation-radar.png"><img src="docs/images/simulation-radar.png" width="540" alt="Nine-task success-rate comparison including Hammer Cleanup"></a>
</p>

| Benchmark / Metric | DP-100 | DP-16 | Dual-indep. | Dual-cross | MIP (action-only) | **JEPA Policy** |
|---|---:|---:|---:|---:|---:|---:|
| **9-Task Simulation Mean (%)** | 75.1 | — | 76.3 | 77.6 | 77.4 | **83.0** |
| **Model Decision Latency (ms, PPU)** | 439.5 | — | — | — | 12.9 | **13.2** |
| **ARX-5 Real-Robot Pooled (630 ep.)** | 18.7% | 31.8% | — | — | 54.7% | **66.9%** |
| **Live RTX 3090 Median / p95 (ms)** | 316.2 / 373.3 | 79.2 / 130.8 | — | — | 27.6 / 67.5 | **20.1 / 63.3** |

See the [project page](https://jiejie567.github.io/JEPA-Policy/) and [paper](https://arxiv.org/abs/2609.09630) for full per-task tables, 84-checkpoint spectral collapse audits, and 5,200-episode rollout diagnostics.

## What's included

- Joint action and future representation prediction inside MIP's two-pass Transformer
- From-scratch ResNet-18 visual encoder training with stop-gradient future targets
- Image/state observation support and modular Hydra training/evaluation configurations
- Benchmark configs for **robomimic**, **LIBERO**, and **MimicGen** (all 9 tasks)
- Full ARX-5 deployment stack (`real_robot/`), safety interlocks, and baseline recipes (`baselines/`)

## Installation

JEPA Policy requires Python 3.12 and PyTorch. The default environment supports robomimic:

```bash
git clone https://github.com/jiejie567/JEPA-Policy.git
cd JEPA-Policy
uv sync --extra dev
```

For headless MuJoCo rendering:

```bash
export MUJOCO_GL=egl
```

LIBERO and MimicGen use different robosuite versions. Install them in separate environments following their official installation instructions, then install this repository in editable mode in each environment.

## Quick start

Train JEPA Policy on robomimic Square:

```bash
uv run examples/train_robomimic.py \
  -cn exps/jepa_policy.yaml \
  task=square_ph_image
```

Train the matched action-only MIP baseline:

```bash
uv run examples/train_robomimic.py \
  -cn exps/mip_action_only.yaml \
  task=square_ph_image
```

Evaluate a checkpoint:

```bash
uv run examples/train_robomimic.py \
  -cn exps/jepa_policy.yaml \
  task=square_ph_image \
  mode=eval \
  optimization.model_path=/path/to/checkpoint.pt
```

Override any Hydra option from the command line, for example:

```bash
uv run examples/train_robomimic.py \
  -cn exps/jepa_policy.yaml \
  task=tool_hang_ph_image \
  optimization.seed=41 \
  optimization.gradient_steps=300000
```

## Real-robot evaluation

The [`real_robot/`](real_robot/README.md) directory contains the inference stack used for the bimanual ARX-5 experiments (`Cabinet`, `Cup Stack`, `Cup Upright`, `Plate Grape`, `Pen Insert`). It evaluates JEPA Policy, the matched MIP baseline, and Diffusion Policy (`16` and `100` steps) through the same observation, action, safety, recording, and operator-labeling pipeline.

The real-robot release includes:

- the reported deployment source snapshots and pinned ARX5 SDK revision;
- offline and observation-only dry-runs before hardware control is enabled;
- launchers for all five reported tasks and all comparison methods;
- the external checkpoint/statistics layout and a 75-checkpoint artifact manifest; and
- explicit hardware, camera, control-frequency, calibration, and emergency-stop requirements.

Checkpoints, datasets, robot recordings, camera serial numbers, compiled SDK binaries, and internal machine paths are intentionally excluded from Git. Start with the [real-robot installation and safety guide](real_robot/README.md) before running any launcher.

## Paper baselines

The exact action-only MIP preset and the aligned Diffusion Policy recipe used for the main comparison are documented in [`baselines/`](baselines/README.md). The Diffusion Policy material pins the upstream commit and supplies only the task configurations and small protocol overlay needed to reproduce the paper; it does not duplicate the third-party repository.

## Supported benchmarks

The repository includes configurations for the 9 image-based evaluation tasks across three suites:

- **robomimic**: Square, Tool Hang, and four-camera Transport
- **LIBERO**: MokaMoka and MugMug
- **MimicGen**: Coffee Preparation, Kitchen, Three Piece Assembly, and Hammer Cleanup

robomimic datasets are resolved through the dataset repository configured in `examples/configs/task/robomimic_base.yaml`.

For LIBERO, set the installation and dataset paths:

```bash
export LIBERO_ROOT=/path/to/LIBERO
```

For MimicGen, download the four task datasets and set their root:

```bash
bash tools/download_mimicgen_core.sh
export MIMICGEN_DATA_ROOT=$PWD/datasets/mimicgen/core
```

## Method configuration

The public JEPA Policy preset uses:

- action horizon `10` for robomimic/MimicGen and `16` for LIBERO (`8` executed steps per chunk)
- two MIP prediction steps with interpolation time `τ = 0.9`
- one future-representation token (`k = 4` frames ahead, `0.2 s` at `20 Hz`)
- adaptive future-loss ratio `ρ = 0.10`
- shared temporal crop for current and future observations

Task files define environment-specific horizons, observations, action dimensions, and dataset locations. The method configuration remains shared across tasks.

## Tests

```bash
uv run pytest -q \
  tests/test_joint_action_future_mip.py \
  tests/test_future_loss_ratio.py \
  tests/test_temporal_consistent_crop.py
```

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@article{xu2026jepa,
  title={JEPA Policy: Diffusion-Free Imitation Learning via Paired Action and Future Representation Prediction},
  author={Xu, Jie and Yu, Kangjin and Jin, Ziyi and Gao, Junjie and Chen, Liqing and Li, Yixian and Tian, Shuai and Xia, Zhongpu},
  journal={arXiv preprint arXiv:2609.09630},
  year={2026}
}
```

## Acknowledgements

This codebase extends [Much Ado About Noising (Minimal Iterative Policy, MIP)](https://github.com/simchowitzlabpublic/much-ado-about-noising) and uses robomimic, robosuite, LIBERO, and MimicGen.

## License

Released under the MIT License. Third-party benchmarks and datasets retain their own licenses.
