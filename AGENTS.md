# AGENTS.md — 项目开发与工程指南

本文件面向在本仓库中开展开发、调试、训练与评测工作的 AI Agent 与开发者，定义 `ddsp-auto-trainer` 的项目背景、目录结构、环境命令、核心技术约束与质量标准。

---

## 1. 项目概览

`ddsp-auto-trainer` 是一个面向 **DDSP-SVC 6.3** 的自动化歌声转换（SVC）训练与多维评估项目，核心目标是以**歌曲质量为优先**，以 **Google Colab CLI 为主力后端**调度免费 GPU（优先 L4，回退 T4），并保留 **Kaggle 官方 CLI 作为备用后端**，实现从原始音频准备到训练、断点续训、推理、产物回收与客观/主观对比评估的全链路自动化，且仅需替换数据集与项目配置即可复用到任意新音色（首个目标音色为 DeepSeek TTS `stella`）。

---

## 2. 仓库目录结构

- `pyproject.toml` / `uv.lock` / `.python-version`：UV 管理的本地 Python 3.11 环境与锁定依赖。
- `configs/`：
  - `pretrain_manifest.yaml`：底模、编码器、声码器、RMVPE 的下载源与 SHA-256 清单。
  - `kaggle_requirements.lock.txt`：远端 GPU（Colab / Kaggle）锁定依赖清单。
  - `projects/`：按音色隔离的 YAML 项目配置（`template.yaml`、`smoke_test.yaml`、`stella.yaml`）。
- `src/ddsp_auto_trainer/`：核心业务代码（CLI、配置校验、安全防呆、底模解包校验、音频清洗切片重采样、Colab/Kaggle 双后端调度、CU 预算与孤儿会话防护、续训状态机、远端运行器、本地推理、四维歌声评估）。
- `scripts/`：可重复执行的分阶段与端到端 Shell/Python 脚本。
- `tests/`：单元测试与回归测试套件。
- `docs/`：架构设计（`ARCHITECTURE.md`）、使用手册（`USAGE.md`）与评估方法论（`EVALUATION.md`）。

---

## 3. 本地环境与常用命令

本仓库统一使用 **UV** 管理本地 Python 环境（固定 Python `3.11`）：

```bash
uv sync                              # 安装并同步锁定的本地依赖
uv run pytest                        # 运行单元测试
uv run ruff check src tests          # 代码静态检查
uv run ddsp-trainer --help           # 查看 CLI 子命令
```

---

## 4. 核心技术约束（修改代码时必须遵守）

1. **DDSP-SVC 官方 6.3 分支锁定**：
   - 使用 `https://github.com/yxlllc/DDSP-SVC` 的 `6.3` 分支，并锁定精确 Commit Hash（`6f3baa7f264a38b22ab60389719f1f7432c99964`），禁止浮动追踪 `HEAD`。
2. **底模与兼容性校验**：
   - 优先使用 Hugging Face `SVCFusion/DDSP6.3-Pretrain` 的 `ddsp6.3_6x512_6x1024.sf_dlc`。
   - 加载 `.sf_dlc` 必须先做静态 Pickle Opcode 白名单校验，再以 `weights_only=True` 安全解包提取 `files['model_0.pt']`，并在训练前对官方 DDSP-SVC 6.3 `Unit2Wav` 执行 `strict=True` 权重兼容性校验。
   - 配套预训练组件固定为：`contentvec768l12tta2x`（`lengyue233/content-vec-best/pytorch_model.bin`）、`pc_nsf_hifigan_44.1k_hop512_128bin_2025.02`（`pretrain/nsf_hifigan/model` + `config.json`，128 mel bins，44.1 kHz，hop 512）、`RMVPE`（`pretrain/rmvpe/model.pt`）。
3. **音频预处理硬约束**：
   - 统一重采样至 `44100 Hz` 单声道 16-bit PCM WAV，去直流、40 Hz 零相位高通、集成响度归一化（默认 `-18 LUFS`）与峰值上限保护（`-1.0 dBFS`）。
   - 所有训练/验证切片时长必须严格 `>= 2.5s`（默认切片范围 `[2.5s, 10.0s]`），防止 DDSP-SVC `AudioDataset` 在 `duration=2s` 时因全部样本短于 `crop_len` 触发无限递归。
   - 固定歌声测试集只做采样率/声道一致性规范化，**禁止切片**，保证与源干声逐帧对齐。
   - 训练/验证划分必须按源文件分组且确定性切分，避免数据泄漏。
4. **云后端私有、预算与安全红线**：
   - Colab 为默认后端（项目 YAML `backend: colab`），Kaggle 为备用后端（`backend: kaggle` / `BACKEND=kaggle`）；同一阶段任一后端都必须先校验本地输入与清单、再申请 GPU。
   - Colab 每次 GPU 阶段必须使用受管会话：申请前检查余额、项目累计 CU 与孤儿会话；结束后**必须**证明会话/端点已释放，并把 CU 消耗（含失败运行）持久化到 `state.json`，使其计入 `max_project_cu`；上传/下载使用分块传输并逐块与整体校验 SHA-256。
   - 所有 Kaggle Dataset **默认且强制私有**，严禁传递 `-u` / `--public`。
   - 所有 Kaggle Notebook/Script (`kernel-metadata.json`) 强制 `"is_private": true`，推流前代码级 Fail-Closed 校验。
   - **严禁泄露任何 API Token / 密钥**（`KAGGLE_KEY`、`KAGGLE_API_TOKEN`、`DEEPSEEK_API_KEY`、`HF_TOKEN`、Bearer Token 等）：禁止写入代码、配置、metadata、日志、测试夹具或 Git 历史；所有外部输出日志须经脱敏器过滤。
   - 严禁向 Git 提交 `.env`、`kaggle.json`、`access_token`、原始/处理后音频、模型权重文件（`.pt`/`.ckpt`/`.sf_dlc`/`.bin`）及 `runs/` 目录。
5. **可复现性与断点续训**：
   - 固定本地（`uv.lock`）与远端（`configs/kaggle_requirements.lock.txt`）依赖版本，固定随机种子（`PYTHONHASHSEED`、`random`、`numpy`、`torch`），并记录每次运行的环境与数据 SHA-256 快照。
   - 特征提取默认使用 `--store_dtype fp16` 并缓存为可复用产物，后续训练与续训轮次直接挂载复用。
   - Kaggle T4 (`sm_75`) 训练使用 `amp_dtype: fp16`（禁止强制 `bf16`）；到达步数或时长预算前必须优雅停止并保存含优化器与 RNG 状态的 `resume_latest.pt`，而里程碑评估检查点剥离优化器权重以控制输出体积（< 20 GB 限制）。
   - 跨实例续训：新一轮 GPU 会话必须上传上一轮经 SHA-256 校验的 `resume_latest.pt` 与 `run_manifest.json`，远端训练摘要须断言 `base_model_verified is True` 且 `base_state_dict_sha256` 与本地底模清单一致，之后才允许原子推进续训链。
6. **歌声质量优先与多维评估**：
   - **禁止以 loss 作为唯一模型评价或选优依据**。
   - 必须基于固定歌声测试集对比不同检查点的四项维度：**音色相似度、音准、高音稳定性、自然度**，输出结构化指标报告（Markdown/JSON/CSV）与本地 HTML 音频对比页 + 人工听评表。
   - 从说话语音（如 DeepSeek TTS `stella` 24 kHz 语音）微调歌声模型时，须启用 `use_pitch_aug: true`、将 `f0_max` 设为 `1100` Hz、采用保守学习率并高频保存早中期里程碑检查点，以防止过拟合破坏底模歌唱先验。
7. **先验证后正式训练 & 多音色可复用**：
   - 必须先跑通 GPU 环境探测、底模兼容校验与小规模训练/断点续训/推理/评估冒烟流程，确认无误后再开展正式音色训练。
   - 严禁在业务代码中硬编码音色名（如 `stella`）、本地绝对路径或 Kaggle 用户名；所有音色参数均由 `configs/projects/<voice>.yaml` 驱动。

---

## 5. 代码与测试规范

- 保持模块职责清晰，避免把核心逻辑堆砌到 Shell 脚本或巨型单文件中。
- 新增或修改任何模块必须同步补充/更新对应单元测试，提交前确保 `uv run pytest` 与 `uv run ruff check src tests` 全部通过。
- 涉及 Colab/Kaggle 推流、CU 预算与孤儿会话、底模加载或音频处理的改动，须特别验证失败回退、路径安全（防路径穿越/Zip Slip）、私有性断言与凭证零提交。
