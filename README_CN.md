<div align="center">

# JEPA Policy

**通过动作与未来表征的配对预测，实现无扩散过程的模仿学习**

Jie Xu<sup>*</sup>, Kangjin Yu, Ziyi Jin, Junjie Gao, Liqing Chen, Yixian Li, Shuai Tian, Zhongpu Xia

**无界动力 · Anyverse Dynamics, China**

<sup>*</sup> 通讯作者：Jie Xu（[jeff_xu_0503@foxmail.com](mailto:jeff_xu_0503@foxmail.com)）

<a href="https://anyverse.com/"><img src="docs/images/anyverse-dynamics-logo.png" width="260" alt="无界动力 Anyverse Dynamics"></a>

<p>
  <a href="https://arxiv.org/abs/2609.09630"><img src="https://img.shields.io/badge/arXiv-2609.09630-b31b1b.svg" alt="arXiv 2609.09630"></a>
  <a href="https://jiejie567.github.io/JEPA-Policy/"><img src="https://img.shields.io/badge/Project_Page-Live-2563eb.svg" alt="项目主页"></a>
  <a href="https://github.com/jiejie567/JEPA-Policy/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-16a34a.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776ab.svg" alt="Python 3.12">
</p>

[论文](https://arxiv.org/abs/2609.09630) · [项目主页](https://jiejie567.github.io/JEPA-Policy/) · [真机部署文档](real_robot/README.md) · [基线复现](baselines/README.md)

</div>

[English](./README.md) | 中文

JEPA Policy 在同一个双向共享注意力 Transformer 中，根据当前观测联合预测动作块（action chunk）和未来观测的隐表征。两类监督目标均来自同一专家示范片段，未来目标表征直接由实时训练的视觉编码器经停止梯度（stop-gradient）给出——无需像素解码器、视频预训练或独立 EMA 目标编码器。推理沿用确定性两步预算（`τ = 0.9` 粗预测 → `1 − τ = 0.1` 精修），相比纯动作基线 [Minimal Iterative Policy (MIP)](https://github.com/simchowitzlabpublic/much-ado-about-noising) 仅增加 `0.29 ms`（`+2.2%`）延迟。

## 核心亮点

- **九项仿真基准全面领先**：在 **9/9** 项仿真任务上超越纯动作 MIP（最佳检查点三随机种子均值 `83.0%` vs. `77.4%`，`+5.6` 个百分点，Wilcoxon `p = 0.0039`），并优于 100 步 Diffusion Policy（`75.1%`，`+7.9` 个百分点）。
- **两步无扩散高实时性**：PPU 单步决策模型延迟为 `13.2 ms`（`p95 = 14.5 ms`，`44.0M` 参数），与 MIP（`12.9 ms`）持平，较 100 步 Diffusion Policy（`439.5 ms`）提速 **33×**。
- **共享栈机制消融验证**：相同损失配置下，参数量更小的共享自注意力显著优于 Dual-independent（`76.3%`、`48.4M`）与 Dual-cross（`77.6%`、`53.7M`），训练初期未来监督直接向动作主干注入 `2.9%` 梯度。
- **ARX-5 双臂真机完整部署**：在 **5 项真机任务、630 条无删减轨迹** 上取得 **`66.9%`** 汇总成功率（MIP `54.7%`、DP-16 `31.8%`、DP-100 `18.7%`）；单卡 RTX 3090 端到端帧到动作块延迟 `20.1 / 63.3 ms`，稳定满足 `10 Hz` 同步控制周期（每块完整执行 `8/8` 步动作）。

## 视频演示

<table align="center"><tr><td width="640">

https://github.com/user-attachments/assets/71be708b-ebd8-4e8f-9317-58a0c748d889

</td></tr></table>

展示方法原理、Coffee Preparation 与 Tool Hang 同步仿真对比、推理延迟以及五项 ARX-5 真机任务实测。可在此直接播放，或前往[项目主页](https://jiejie567.github.io/JEPA-Policy/#film)观看；方法架构图建议全屏浏览。

## 方法概览

<p align="center">
  <a href="docs/images/method-comparison.jpg"><img src="docs/images/method-comparison.jpg" width="460" alt="Diffusion Policy、普通 JEPA、ACT-JEPA 与 JEPA Policy 的原理对比"></a>
</p>

图中比较了 Diffusion Policy、普通 JEPA、ACT-JEPA 与 JEPA Policy 的结构差异。JEPA Policy 的动作 token 与未来表征 token 在每层 Transformer 中双向互相可见（无因果掩码），视觉编码器全程从头端到端联合训练。

## 实验结果总览

<p align="center">
  <a href="docs/images/simulation-radar.png"><img src="docs/images/simulation-radar.png" width="540" alt="包含 Hammer Cleanup 的九任务成功率对比"></a>
</p>

| 基准 / 指标 | DP-100 | DP-16 | Dual-indep. | Dual-cross | MIP（纯动作） | **JEPA Policy** |
|---|---:|---:|---:|---:|---:|---:|
| **九项仿真任务均值 (%)** | 75.1 | — | 76.3 | 77.6 | 77.4 | **83.0** |
| **模型单步决策延迟 (ms, PPU)** | 439.5 | — | — | — | 12.9 | **13.2** |
| **ARX-5 真机汇总成功率 (630 局)** | 18.7% | 31.8% | — | — | 54.7% | **66.9%** |
| **RTX 3090 实测中位 / p95 (ms)** | 316.2 / 373.3 | 79.2 / 130.8 | — | — | 27.6 / 67.5 | **20.1 / 63.3** |

完整逐任务明细表、84 检查点谱坍缩审计及 5,200 局在线失败排序诊断请见[项目主页](https://jiejie567.github.io/JEPA-Policy/)与[论文原文](https://arxiv.org/abs/2609.09630)。

## 仓库内容

- 基于 MIP 两步 Transformer 的动作与未来表征联合预测实现
- 从头训练的 ResNet-18 视觉编码器与 stop-gradient 未来监督目标
- 图像与本体状态观测接口及模块化 Hydra 训练/评估配置
- 覆盖 **robomimic**、**LIBERO** 与 **MimicGen** 全 9 项仿真基准的配置文件
- ARX-5 真机推理部署代码（`real_robot/`）、安全互锁检查与基线配置（`baselines/`）

## 安装

JEPA Policy 需要 Python 3.12 与 PyTorch。默认环境直接支持 robomimic：

```bash
git clone https://github.com/jiejie567/JEPA-Policy.git
cd JEPA-Policy
uv sync --extra dev
```

无显示器环境启用 EGL 离屏 MuJoCo 渲染：

```bash
export MUJOCO_GL=egl
```

LIBERO 与 MimicGen 依赖不同版本的 robosuite，请按照各自官方说明搭建独立环境后，再以可编辑模式安装本仓库。

## 快速开始

在 robomimic Square 任务上训练 JEPA Policy：

```bash
uv run examples/train_robomimic.py \
  -cn exps/jepa_policy.yaml \
  task=square_ph_image
```

训练对齐设置的纯动作 MIP 基线：

```bash
uv run examples/train_robomimic.py \
  -cn exps/mip_action_only.yaml \
  task=square_ph_image
```

评估模型检查点：

```bash
uv run examples/train_robomimic.py \
  -cn exps/jepa_policy.yaml \
  task=square_ph_image \
  mode=eval \
  optimization.model_path=/path/to/checkpoint.pt
```

可通过命令行覆盖任意 Hydra 配置项，例如：

```bash
uv run examples/train_robomimic.py \
  -cn exps/jepa_policy.yaml \
  task=tool_hang_ph_image \
  optimization.seed=41 \
  optimization.gradient_steps=300000
```

## 真实机器人评估

[`real_robot/`](real_robot/README.md) 目录包含双臂 ARX-5 五项任务（`Cabinet`、`Cup Stack`、`Cup Upright`、`Plate Grape`、`Pen Insert`）所用的完整部署系统，通过统一观测、动作、安全、录包与操作员标注流水线评测 JEPA Policy、MIP 与 Diffusion Policy（16 步 / 100 步）。

真实机器人发布内容包括：

- 文中实验对应的部署源码快照与固定版本 ARX5 SDK 修订号；
- 下发硬件控制前的离线与仅观测试运行模式（dry-run）；
- 全部五项任务及所有对比方法的启动脚本；
- 外部检查点与统计产物目录结构及 75 个检查点清单；
- 明确的硬件、相机、控制频率、标定与急停规范。

模型权重、数据集、录包视频、相机序列号、编译后 SDK 二进制文件及内网路径均未提交至 Git。运行真机脚本前请务必先阅读[真实机器人安装与安全指南](real_robot/README.md)。

## 论文基线

主对比实验中纯动作 MIP 的精确预设及对齐后的 Diffusion Policy 方案记录在 [`baselines/`](baselines/README.md) 中，仅保留任务配置与协议补丁，不重复收录第三方源码仓库。

## 支持的基准

仓库提供三大基准套件下全部 9 项视觉操作任务配置：

- **robomimic**：Square、Tool Hang 与四相机 Transport
- **LIBERO**：MokaMoka 与 MugMug
- **MimicGen**：Coffee Preparation、Kitchen、Three Piece Assembly 与 Hammer Cleanup

robomimic 数据集路径通过 `examples/configs/task/robomimic_base.yaml` 解析。

配置 LIBERO 安装与数据集目录：

```bash
export LIBERO_ROOT=/path/to/LIBERO
```

下载并配置 MimicGen 四项任务数据集：

```bash
bash tools/download_mimicgen_core.sh
export MIMICGEN_DATA_ROOT=$PWD/datasets/mimicgen/core
```

## 方法配置

公开的 JEPA Policy 默认预设：

- 动作预测长度：robomimic / MimicGen 为 `10`，LIBERO 为 `16`（每块执行 `8` 步）
- 两步 MIP 预测，插值节点 `τ = 0.9`
- 1 个未来表征 token（超前 `k = 4` 帧，对应 `20 Hz` 下 `0.2 s`）
- 自适应未来损失权重比例 `ρ = 0.10`
- 当前与未来观测共享时序一致随机裁剪

## 单元测试

```bash
uv run pytest -q \
  tests/test_joint_action_future_mip.py \
  tests/test_future_loss_ratio.py \
  tests/test_temporal_consistent_crop.py
```

## 引用

如果您认为本项目对研究有所帮助，欢迎引用：

```bibtex
@article{xu2026jepa,
  title={JEPA Policy: Diffusion-Free Imitation Learning via Paired Action and Future Representation Prediction},
  author={Xu, Jie and Yu, Kangjin and Jin, Ziyi and Gao, Junjie and Chen, Liqing and Li, Yixian and Tian, Shuai and Xia, Zhongpu},
  journal={arXiv preprint arXiv:2609.09630},
  year={2026}
}
```

## 致谢

本代码库基于 [Much Ado About Noising (Minimal Iterative Policy, MIP)](https://github.com/simchowitzlabpublic/much-ado-about-noising) 构建，并使用 robomimic、robosuite、LIBERO 与 MimicGen。

## 许可证

本项目基于 MIT License 开源；第三方仿真环境与数据集保留其各自许可协议。
