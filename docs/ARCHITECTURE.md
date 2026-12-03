# DDSP-SVC 6.3 自动化训练平台架构设计 (`ARCHITECTURE.md`)

> 目标：构建高可复现、可复用、以**歌声质量优先**的 DDSP-SVC 6.3 自动化训练与多维评估框架，以 **Google Colab CLI 为主力后端**（优先 L4、回退 T4）调度免费 GPU，保留 Kaggle 官方 CLI 作为备用后端，并支持后续一键切换数据集训练 DeepSeek TTS `stella` 及任意目标音色。

---

## 1. 关键技术调研结论（已实证）

### 1.1 官方 DDSP-SVC 6.3 仓库实证
- 仓库：`https://github.com/yxlllc/DDSP-SVC`
- 分支：`6.3`
- 锁定 Commit：`6f3baa7f264a38b22ab60389719f1f7432c99964`
- 核心架构 (`reflow/vocoder.py::Unit2Wav`)：
  - 前端 DDSP 合成器：`CombSubSuperFast` (`ddsp/vocoder.py`) + `Unit2Control` (`ddsp/unit2control.py`, `ConformerNaiveEncoder` with `n_aux_layers`, `n_aux_chans`, `use_norm`, `use_attention`, `use_pitch_aug`)
  - 后端 Rectified Flow：`RectifiedFlow` + `LYNXNet2` (`n_layers`, `n_chans`, `out_dims=128`)
  - 声码器：`PC-NSF-HiFiGAN` (`pc_nsf_hifigan_44.1k_hop512_128bin_2025.02`, 44.1 kHz, hop=512, 128 mel bins)
  - 特征编码器：`contentvec768l12tta2x` (`encoder_sample_rate=16000`, `encoder_hop_size=160`, `encoder_out_channels=768`, 权重 `lengyue233/content-vec-best/pytorch_model.bin`)
  - 音高提取器：`rmvpe` (`yxlllc/RMVPE` `230917/rmvpe.zip` -> `pretrain/rmvpe/model.pt`)
  - 优化器：`Muon_AdamW` (`optimizer/muon.py`)。**关键发现**：`Muon` 自动检测 GPU Compute Capability，Kaggle T4 (`sm_75`, `major=7 < 8`) 自动回退 FP32 Newton-Schulz，且 AMP 必须使用 `fp16`（T4 不支持原生 `bf16` 加速）。
  - 关键边界约束：
    1. `AudioDataset.__getitem__` 当所有切片短于 `duration` (默认 2s，`crop_len=172` 帧) 时会无限递归 `RecursionError` → 本地音频切片**硬性要求 `min_duration_sec >= 2.5`**，且预处理后对全部 6 个特征流（`units`/`mel`/`aug_mel`/`f0`/`volume`/`aug_vol`）逐一校验最短长度 `>= crop_len`，并强制 worker 异常立即失败（禁止静默跳过）。
    2. `preprocess.py` 支持 `--store_dtype fp16`（仅对 `units`/`mel`/`aug_mel` 存 fp16，`f0`/`volume`/`aug_vol` 保持 fp32），磁盘占用减少约 40%。为避免验证集特征因存储量化失真，将 `store_dtype`（训练集）、`train.val_store_dtype`（验证集存储精度，默认 `fp32`）、`cache_fp16` 与 `amp_dtype` 解耦为独立配置项，并在预处理阶段按 `(seed, rel_path)` 对每条音频单独派生随机种子，避免多进程调度顺序影响数据增强结果；同时将 `pitch_aug_dict` 另存为经校验的 JSON（取代不安全的 `np.load(..., allow_pickle=True)`）。
    3. `train_reflow.py` 原生仅按 `epochs` 停止，且断点恢复存在三处精度缺陷：从整 epoch 开头重启、用 `global_step - 2` 重建 `StepLR`、以及在 AMP `GradScaler` 跳过更新时仍推进 `scheduler.step()` → 远端 `train_runner.py` 封装完整确定性续训：保存张量与基础类型组成的 `resume_latest.pt`（含 `model`、完整 `Muon_AdamW` 链式优化器状态、`scheduler`、`scaler`、精确 epoch/batch 游标与 Python/NumPy/Torch CPU+CUDA RNG 状态，兼容 `weights_only=True`），先初始化调度器再恢复优化器状态，仅在优化器实际更新后推进调度器，并在到达步数或时长预算前优雅退出。
    4. 原生 `configs/reflow.yaml` 默认 `save_opt: false` 且 `f0_max: 800` → 续训点 `resume_latest.pt` 保存完整优化器状态，里程碑检查点剥离优化器权重以控制 Kaggle 20 GB 输出限制；说明：`rmvpe` 在该锁定 commit 下内部解码范围不受 `f0_max` 限制，而 `parselmouth`/`dio`/`harvest`/`crepe` 受 `f0_max` 限制，将配置提升至 `1100` Hz 可确保其他提取器与评测路径不截断女声高音，并需在真机 GPU 上实测高音与移调表现。

### 1.2 SVCFusion `DDSP6.3-Pretrain` `6x512_6x1024` 底模实证
- 来源：Hugging Face `SVCFusion/DDSP6.3-Pretrain` 文件 `ddsp6.3_6x512_6x1024.sf_dlc`（219.7 MB）。
- **封装格式（已通过 `xxd` + `zipfile` + `pickletools` 静态验证）**：
  - 标准 PyTorch Zip 归档，仅含 4 个安全 Pickle Global（`collections.OrderedDict`、`torch.FloatStorage`、`torch.LongStorage`、`torch._utils._rebuild_tensor_v2`），完全兼容安全加载（`weights_only=True`）。
  - 顶层字典结构：
    ```python
    {
      "meta": {"version": "v1", "type": "pretrain", "attrs": {"model": "ddsp6.3"}},
      "files": {
        "config.yaml": "model.n_aux_chans: 512\nmodel.n_aux_layers: 6\nmodel.n_chans: 1024\nmodel.n_layers: 6\n",
        "meta.yaml": "official: true\ntitle: ddsp6.3 6x512 6x1024 cvectta2x \nvec: contentvec768l12tta2x\nsize: 6x512 6x1024",
        "model_0.pt": {"global_step": 0, "model": OrderedDict(162 tensors)}
      }
    }
    ```
- **权重兼容性实证**：
  - `sampling_rate=44100`, `block_size=512`, `win_length=2048`
  - `n_unit=768` (`contentvec768l12tta2x`), `n_aux_layers=6`, `n_aux_chans=512`, `n_layers=6`, `n_chans=1024`, `out_dims=128`
  - `use_norm=True`, `use_attention=False`, `use_pitch_aug=True` (`aug_shift_embed.weight` 存在), `n_spk=1`（不含 `spk_embed.weight`）
  - 与官方 `yxlllc/DDSP-SVC` `6.3` `Unit2Wav`（`n_spk=1`）**162 个张量键与形状 100% 匹配（`strict=True`）**！

### 1.3 DeepSeek TTS `stella` 歌声训练专项考量（歌曲质量优先）
- DeepSeek TTS `stella` 原始音频为 **24 kHz 单声道语音**，非真唱语料。直接套用默认从零训练配置容易导致音域窄、高音失真或过拟合说话韵律破坏唱歌先验。
- 核心策略：
  1. **高质量重采样与清洗**：`soxr` 高精度 24 kHz → 44.1 kHz 重采样，去直流偏置、40 Hz 温和低切、响度归一化（-18 LUFS / 峰值上限 -1 dBFS）、严禁削波。
  2. **保留底模歌唱先验**：基于 `SVCFusion/DDSP6.3-Pretrain`（歌唱底模）采用保守学习率微调（例如 `lr: 0.0002`, `gamma: 0.9`, `decay_step: 2500`），开启 `use_pitch_aug: true`（±5 半音音高增强扩展音域覆盖）。
  3. **高频里程碑保存 + 固定歌声测试集选优**：从说话 TTS 微调时，**最佳歌唱听感往往出现在 loss 继续下降之前**（过拟合会摧毁高音泛音与颤音自然度）。因此在训练早中期密集保存检查点（如 1k/2k/4k/6k/8k/10k/12k/15k/20k 步），每个检查点在固定歌声测试集上推理并做四维指标对比 + 人工盲听。

---

## 2. 系统总体架构

```mermaid
flowchart TD
    A[原始目标音色音频 + 固定歌声测试集] --> B[本地音频管道 audio_pipeline.py]
    B --> B1[清洗/去直流/高通/响度归一化]
    B1 --> B2[静音切片 2.5s-10s + 重采样 44.1kHz]
    B2 --> B3[QC 质检过滤 + 分层切分 train/val + Manifest SHA256]
    B3 --> C[本地 staging + 清单校验 state.py]

    P[预训练资产管理器 pretrain.py] --> P1[下载/解包 .sf_dlc + strict=True 兼容校验]
    P1 --> P2[ContentVec + PC-NSF-HiFiGAN + RMVPE 校验]
    P2 --> P3[本地 staging + pretrain_assets_manifest.json]

    C --> K0[Stage 0: 受管 GPU 冒烟 + 续训等价验证]
    P3 --> K0

    C --> K1[Stage 1: 受管 GPU 特征提取 fp16]
    P3 --> K1
    K1 -->|校验后复用 features 产物| K2[Stage 2: 受管 GPU 训练 r01]
    P3 --> K2
    K2 -->|上传已校验 resume_latest.pt 跨实例续训| K3[Stage 2+: 受管 GPU 续训 r02..rN]
    K2 -->|自动对里程碑 ckpt 执行固定歌声测试集推理| D[产物下载 + run_manifest 全量校验]
    K3 -->|自动对里程碑 ckpt 执行固定歌声测试集推理| D
    K0 --> S[Colab 受管会话: 余额/项目 CU/孤儿检查 -> 申请 -> 执行 -> 证明释放 -> CU 入账]
    K1 --> S
    K2 --> S
    K3 --> S

    D --> E[多维歌声质量评估引擎 evaluation.py]
    E --> E1[音色相似度 Speaker Embedding Cosine]
    E --> E2[音准 F0 RMSE/MAE cents, ±25/50c 准确率, VUV F1]
    E --> E3[高音稳定性 High-F0 RMSE/Jitter/Voicing/HNR]
    E --> E4[自然度 HNR/频谱收敛/失真检出 + HTML试听对比页]
```

---

## 3. 仓库目录结构

```text
ddsp-auto-trainer/
├── AGENTS.md                        # 工程治理与开发规范
├── README.md                        # 项目总览与快速上手指南
├── .python-version                  # 3.11
├── .gitignore                       # 严禁提交凭证、大音频、模型权重、runs/
├── pyproject.toml                   # UV 项目定义与精确依赖约束
├── uv.lock                          # UV 锁文件（本地 100% 可复现）
├── configs/
│   ├── kaggle_requirements.lock.txt # 远端 GPU（Colab/Kaggle）锁定依赖清单（实测校准）
│   ├── pretrain_manifest.yaml       # 官方底模/编码器/声码器/RMVPE 来源与 SHA-256
│   └── projects/
│       ├── template.yaml            # 通用音色项目模板（复制改数据路径即可复用）
│       ├── smoke_test.yaml          # Phase 0/1 小规模冒烟 + 续训验证配置
│       └── stella.yaml              # DeepSeek TTS stella 歌声高质量训练配置
├── docs/
│   ├── ARCHITECTURE.md              # 架构设计与技术实证文档（本文件）
│   ├── USAGE.md                     # 完整使用手册（换数据集复用、断点续训、排错）
│   └── EVALUATION.md                # 四维歌声评估方法论与人工听评指南
├── scripts/
│   ├── 00_setup.sh                  # UV 环境同步与自检
│   ├── 01_prepare_pretrain.sh       # 下载、验证 .sf_dlc 及预训练资产并上传私有 Kaggle Dataset
│   ├── 02_prepare_data.sh           # 清洗、切片、重采样、QC 与私有数据集上传
│   ├── 03_smoke_test.sh             # Phase 0/1 GPU 环境、底模兼容性与小规模训练+续训验证
│   ├── 04_preprocess.sh             # Kaggle GPU 特征提取
│   ├── 05_train.sh                  # Kaggle GPU 启动训练轮次
│   ├── 06_resume.sh                 # Kaggle GPU 自动断点续训下一轮
│   ├── 07_infer.sh                  # 远端 Kaggle GPU 或本地推理
│   ├── 08_evaluate.sh               # 下载产物并生成四维歌声评估对比报告
│   ├── run_pipeline.sh              # 一键端到端编排脚本
│   └── synthesize_deepseek_tts.py   # 可选：调用 DeepSeek TTS API 合成 stella 语料（读环境变量，不落盘 Token）
├── src/
│   └── ddsp_auto_trainer/
│       ├── __init__.py
│       ├── cli.py                   # 统一 CLI 入口 (ddsp-trainer)
│       ├── config.py                # Pydantic 配置模型与校验（私有性/路径/音高范围/时长硬校验）
│       ├── security.py              # 日志脱敏器、私有性断言、安全反序列化与路径安全校验
│       ├── pretrain.py              # .sf_dlc 解包、安全校验、Unit2Wav strict=True 兼容验证与打包
│       ├── audio_pipeline.py        # 清洗、重采样(44.1k)、静音切片、响度归一化、QC 过滤、train/val 划分
│       ├── colab_client.py          # Colab CLI 封装（usage/sessions/受管会话/分块 SHA-256 传输/树下载）
│       ├── kaggle_client.py         # Kaggle 官方 CLI 封装（datasets/kernels/quota/轮询/下载/防公开）
│       ├── state.py                 # 运行状态机与断点续训注册表 (runs/<project>/state.json)
│       ├── evaluation.py            # 四维歌声评估（音色/音准/高音稳定性/自然度）+ Markdown/HTML 对比报告
│       ├── local_infer.py           # 本地推理封装（支持长音频 Slicer 分段与交叉淡化）
│       └── remote/
│           ├── __init__.py
│           ├── builder.py           # 将远端运行脚本打包生成可推送的 Kaggle script + kernel-metadata.json
│           ├── common.py            # 远端共享工具（确定性种子、环境快照、DDSP-SVC 6.3 锁定拉取、安全补丁）
│           ├── preprocess_runner.py # Kaggle 特征提取入口（fp16 特征归档 + 校验）
│           ├── train_runner.py      # Kaggle 训练/断点续训入口（优雅时长/步数退出 + 里程碑自动推理）
│           ├── infer_runner.py      # Kaggle 独立推理入口（支持任意歌曲 + 长音频防 OOM 分段）
│           └── smoke_runner.py      # Phase 0/1 环境探针 + .sf_dlc GPU 兼容性 + 小规模训练验证入口
└── tests/
    ├── test_config_security.py      # 私有强制校验、Token 脱敏、路径防穿越测试
    ├── test_pretrain_sfdlc.py       # .sf_dlc 封装解析、安全反序列化、mock/real 权重键兼容性测试
    ├── test_audio_pipeline.py       # 合成音频清洗、24k->44.1k 重采样、切片最小长度>=2.5s、QC 过滤测试
    ├── test_kaggle_client.py        # Kaggle CLI 命令构造、metadata 私有强校验、断点续训链式源测试
    ├── test_state_machine.py        # 训练/续训状态机、CU 账本与跨后端续训链测试
    ├── test_colab_client.py         # Colab CLI 命令构造、分块传输、受管会话释放与树下载安全测试
    ├── test_cli_colab.py            # 双后端 CLI 端到端（mock Colab）工作流测试
    └── test_evaluation.py           # 音色/音准(cents)/高音稳定性/自然度指标与报告生成测试
```

---

## 4. 核心模块设计细节

### 4.1 `.sf_dlc` 解包与兼容性验证 (`pretrain.py`)
1. **静态安全检查**：打开 zip 内的 `*/data.pkl`，通过 `pickletools.genops` 白名单校验所有 `GLOBAL`/`STACK_GLOBAL`（仅允许 `collections.OrderedDict`、`torch.*Storage`、`torch._utils._rebuild_tensor_v2` 等张量重建白名单），拒绝任何非常规反序列化指令。
2. **解包提取**：使用 `torch.load(path, map_location="cpu", weights_only=True)` 加载，校验 `meta.attrs.model == "ddsp6.3"`，提取：
   - `files["config.yaml"]` → 解析架构参数 (`n_aux_layers=6`, `n_aux_chans=512`, `n_layers=6`, `n_chans=1024`)
   - `files["meta.yaml"]` → 校验 `vec == "contentvec768l12tta2x"`
   - `files["model_0.pt"]` → 校验含 `global_step` 与 `model` state_dict，导出为标准 DDSP-SVC 6.3 `model_0.pt`。
3. **权重兼容性验证**：
   - 本地/远端实例化官方 `DDSP-SVC 6.3` `Unit2Wav`，执行 `model.load_state_dict(ckpt["model"], strict=True)`。
   - 断言 `missing_keys == []`、`unexpected_keys == []`，并执行一次虚拟前向计算（验证 `ddsp_loss` 与 `reflow_loss` 均有限且非 NaN）。
   - 输出 `pretrain_compat_report.json` 记录 SHA-256、参数量、键匹配数与前向测试结果。

### 4.2 音频预处理与质量控制 (`audio_pipeline.py`)
- 输入支持：`wav`, `flac`, `mp3`, `m4a`, `ogg`, `opus`（单目录或多级目录）。
- 处理流水线（全过程确定性）：
  1. 解码并转为单声道 float32。
  2. 高精度重采样至 `44100 Hz`（`soxr` HQ 模式，24 kHz TTS 源无混叠）。
  3. 去直流偏置 + 40 Hz 4 阶零相位 Butterworth 高通滤波（`sosfiltfilt`）。
  4. 静音切片（RMS 阈值可配，默认 `-40 dB`，最小静音 `300 ms`，切片目标范围 `[2.5s, 10.0s]`；超长段在能量谷值处二次切分，短于 `2.5s` 的有效片段尝试与相邻段合并或安全丢弃，**硬保证所有输出切片 `>= 2.5s`**）。
  5. 响度归一化：使用 `pyloudnorm` 集成响度对齐至 `-18.0 LUFS`，并施以峰值安全上限 `-1.0 dBFS`（防止响度拉升导致削波）。
  6. 质量过滤（QC）：剔除削波样本比例 > 0.1%、有效发声占比 < 35%、峰值过低（< -35 dBFS）或无基频（纯噪声/静音）的异常片段，记录每个被丢弃片段的原因至 `qc_report.json`。
  7. 确定性 Train/Val 切分（按源文件名哈希/分组切分防止同句泄漏，默认抽取 `val_count=10` 个覆盖不同时长的验证片段）。
  8. 固定歌声测试集处理：验证/重采样至 44.1 kHz 单声道并单独打包至 `test_singing/audio/`（**不对测试集切片**，保持与源干声完全逐帧对齐），同时写入 `dataset_manifest.json`（含全文件 SHA-256 与统计分布）。

### 4.3 双后端调度与断点续训机制 (`colab_client.py` / `kaggle_client.py` + `remote/`)
- **Colab 主力后端（受管会话 + CU 预算）**：
  - 每个 GPU 阶段（smoke/preprocess/train/resume/infer）先完成全部本地输入、staging 清单、底模 sidecar（`pretrain_assets_manifest.json` + `compat_report.json`）与续训血缘校验，**之后**才申请 GPU。
  - 申请前读取实时余额，检查 `min_balance_cu`、项目累计 CU（`max_project_cu`，含失败运行）、单次预算（`max_run_cu`）与孤儿会话；按 GPU 优先级申请（默认 L4，回退 T4）。
  - 申请成功后按余额允许的 wall time 动态截断训练 spec（`min(计划时长, 有效上限)`），再重建 entry bundle；执行前绑定 entry 的 SHA-256，执行后要求远端 receipt 的 `ok: true` 与 `run_manifest_sha256`。
  - 退出路径（含异常）必须验证会话与端点已消失、assignments 掉零（`released=true`），并把 CU 消耗连同 `ok`/`released` 持久化到 `state.json.colab_cu_ledger`。
  - 上传/下载分块并校验 SHA-256；下载先落独占临时目录，逐文件对照 `run_manifest.json` 校验后原子发布到 `artifacts/<role>/colab_v<N>/`。含非 ASCII 文件名的推理产物经远端安全 zip 打包、本地 Zip-Slip 安全解压。
  - 跨实例续训：下一轮上传上一轮已验证的 `resume_latest.pt` 与 `run_manifest.json`；远端训练摘要必须 `base_model_verified is True` 且 `base_state_dict_sha256` 与本地底模清单一致，之后才原子推进本地位于 `output_dir` 内的续训链。
- **Kaggle 备用后端（绝对私有策略，端到端服务端校验）**：
  - `kaggle datasets create` / `version` 永不传递 `-u`/`--public`。
  - **更新已有数据集前强制服务端私有校验**：因 `datasets version` 即使不传 `--public` 仍会覆盖已存在的公开数据集，更新前必须校验当前认证 owner、目标 dataset ID 及远端私有状态，若非私有立即中止。
  - 上传目录按**显式文件白名单**暂存；`datasets create/version` 与 `kernels push` 前把文件复制进全新的隔离临时快照，逐文件计算源/目标 SHA-256 并拒绝白名单外文件、符号链接与目录。Kernel 推送前还固定每个输入 Dataset 的精确版本号，推送后核对服务端 kernel 版本号与 `dataset_sources` 完全一致。
  - `kernel-metadata.json` / `dataset-metadata.json` 禁止 `id_no` 数字选择器；服务端 `ownerUser`/`datasetSlug` 必须与认证 owner 和目标 slug 一致。仅把明确的 404/not-found 视为“数据集不存在”，401/403、5xx 与网络错误原样中止，绝不因此自动创建新 Dataset。
  - **Kaggle 挂载布局与自动解包**：当前平台将 Dataset 挂载到 `/kaggle/input/datasets/<owner>/<slug>`，旧版 `/kaggle/input/<slug>` 作为回退；`dataset.zip` / `features.tar` 上传后还可能被平台自动解包为 `dataset/`、`features/`。Runner 先验证顶层 `dataset_manifest.json` / `preprocess_manifest.json` 的 pinned SHA-256，运行 spec 必须固定 `manifest_sha256`（含携带固定测试集的 `infer`）；压缩包存在时仍按原路径校验归档哈希并安全解包，压缩包缺失时严格核对自动解包目录（精确相对路径、非符号链接、大小与 SHA-256、缺失/多余文件），并验证挂载根目录除已解包子目录外只含已知 sidecar，再以独占临时文件复制到可写工作目录。
  - `kernel-metadata.json` 强制写入 JSON 布尔字面量 `"is_private": true`（禁止字符串 `"true"`），推流前二次解析验证，推流后核对服务端元数据与 CLI 告警（拒绝带 invalid-source 警告的伪成功）。
  - 解压所有 ZIP/TAR 输入时强制执行路径穿越（Zip/Tar Slip）与解压总大小上限校验。
- **代码打包方式**：
  - `remote/builder.py` 将 `remote/*.py`、`configs/kaggle_requirements.lock.txt` 的精确依赖锁与校验后的运行配置打包为自包含的 `kaggle_entry.ipynb` 与标准 `kernel-metadata.json`（`kernel_type: notebook`, `enable_gpu: true`, `is_private: true`）；该 Notebook 固定为 nbformat 4.5、仅含一个 cell（`id: ddsp-runner-cell`，kernelspec `python3`），cell 源码内嵌全部所需模块与运行 spec。Kaggle 的 GPU 调度要求 notebook 形态：实测 `kernel_type: script` 即使设置 `enable_gpu: true` 也会长期停留在 `QUEUED`，而等价的 notebook 可立即启动 2×Tesla T4。Kaggle CLI 2.2.5 还有一个实测死锁：在 notebook 上显式传入 `--accelerator NvidiaTeslaT4` 和/或 `machine_shape: NvidiaTeslaT4` 会让 Kernel 永久停留在 `QUEUED`；只保留 `enable_gpu: true` 时默认 2×Tesla T4 会在约 15 秒内启动。因此默认加速器必须保持隐式，只有显式请求非默认加速器时才写入 `machine_shape` 并传 `--accelerator`。启动时先安装/核对锁定依赖并记录镜像与运行时版本，再导入任何 ML 依赖。推流前检查 `kaggle quota` 并传入显式 `--timeout`。
  - 底模、ContentVec、HiFiGAN、RMVPE 的 SHA-256/大小/安装路径由本地 `configs/pretrain_manifest.yaml` 生成并内嵌到运行 spec；远端挂载 Dataset 的 manifest 只作不可信输入逐项核对，资产只写入 `pretrain/<component>/` 的非代码路径。
- **断点续训（Breakpoint Resume）**：
  - **特征缓存**：`preprocess` Kernel 输出 `features.tar` + `preprocess_manifest.json`（绑定输入数据哈希、有效配置哈希、预训练资产哈希、DDSP-SVC commit、Runner 摘要与环境快照），后续训练与续训 Kernel 通过 `kernel_sources` 挂载复用并核对清单哈希。
  - **精确状态保存与容错**：`train_runner.py` 仅使用张量与基础类型保存 `resume_latest.pt`（含 `global_step`、`model`、完整 Muon+AdamW 优化器、`scheduler`、`scaler`、精确 epoch/batch 采样游标与 Python/NumPy/Torch CPU+CUDA RNG，兼容 `weights_only=True`）；DataLoader 使用独立 generator，避免 mid-epoch 建迭代器推进全局 RNG；墙钟预算从 Runner 导入即开始计时（覆盖 bootstrap）且在取下一 batch 前检查；仅在校验续训点成功导出且哈希完整后才推进本地 `state.json` 链式指针；历史 `pull` 不会覆盖较新的活跃指针（除非显式 `--advance-resume`），下载先写独占临时目录并整体校验后原子发布。训练评估独立可重试，防止评估失败吞掉已训练检查点。
  - **输出预算**：按 `run_manifest.json` 前所有输出文件的总字节数（检查点 + 里程碑评估音频）执行 Kaggle 输出上限，默认 20 GiB，超限直接失败。
  - **里程碑瘦身与全轮次基线**：里程碑检查点 `checkpoints/model_<step>.pt` 仅保存 `global_step` 与 `model`（~220 MB），`step_0` 在每个新训练进程开始时必写；推理收集所有历史训练轮次的已校验里程碑（同 step 取最高版本），因此续训不会丢失早期基线。每个检查点使用同一 per-song 种子。

### 4.4 固定歌声测试集四维评估体系 (`evaluation.py`)
针对固定歌声测试集 `test_singing/` 中每首测试干声、每个候选检查点（**必须包含 `step_0` 底模基线**与各训练里程碑，使用固定推理参数与按曲目固定的随机种子）：
1. **音色相似度（Timbre Similarity）**：
   - 使用固定版本的预训练说话人声纹模型（`microsoft/wavlm-base-plus-sv` via `transformers` `WavLMForXVector`，L2 归一化余弦相似度），优先对比转换后歌声与**留出目标参考集**（held-out target reference）。鉴于 WavLM 主要在说话语音上训练，客观分值作为辅助指标，最终以响度匹配（-18 LUFS）盲听为主裁。
2. **音准（Pitch Accuracy）**：
   - 保留原始清浊音掩码（`uv`），对比源干声 F0（叠加 `key_shift`）与转换歌声 F0：计算 `f0_rmse_cents`、`f0_mae_cents`、`pitch_acc_25c` / `pitch_acc_50c`（将参考有声但预测断声的帧计入错误，防止丢帧刷分）、`vuv_f1`、`octave_error_rate`（专门检测 `±1200 ± 150 cents` 八度跳变）。
3. **高音稳定性（High-Note Stability）**：
   - 仅在满足 `target_f0 >= high_note_hz`（默认 `440.0 Hz` / A4）的参考高音帧上评测；若某测试曲目的高音帧少于 `min_high_note_frames`，整曲严格 `N/A`（无分位数回退；不静默按 0 分或重新归一化混淆跨曲目对比）；ΔF0 只在相邻高音有声帧对上计算。
   - 计算：`high_f0_rmse_cents`、`high_delta_f0_err_std_cents`（**相对源唱 F0 差分 `ΔF0_pred - ΔF0_ref` 的标准差**，避免把正常歌唱颤音误判为抖动）、`high_voicing_retention`（高音未断音保持率）、`high_hnr_db`（Praat 谐噪比）与 `high_spectral_flatness`。
4. **自然度与基础音频质量（Naturalness & Quality）**：
   - 全曲 `hnr_db`、频谱收敛、`spectral_flux_diff`、削波率（归一化前/后分别记录）、达成 LUFS 与真峰值、静音段底噪泄漏；所有评分权重与可选 MOS 开关均在配置中显式锁定，避免可选依赖悄悄改变排名。
5. **非单一 Loss 决策机制**：
   - 预测短于参考时补齐缺失尾部并按断声/错误计分（绝不截断参考来虚高分数）；所有检查点必须覆盖完全相同的歌曲集合，缺歌即失败而不是按检查点重新归一化。
   - 汇总生成 `metrics.json`、`metrics.csv`、`checkpoint_comparison.md`、支持响度匹配与盲听切换的本地离线 `comparison.html` 以及 `human_eval_rubric.csv`，并支持独立终选留出歌曲集防止在固定验证曲目上过拟合选型。盲听模式使用匿名音频文件名与匿名 rubric 标签，客观分数表在点击揭示前隐藏，并报告每个预览实际达成的 LUFS 与真峰值。

---

## 5. 分阶段验证路线（先验证后正式训练）

1. **Phase 0 — 本地环境与单元测试验证**：
   - `uv sync` + `uv run pytest` + `ruff check` 全绿。
   - 本地验证 `ddsp6.3_6x512_6x1024.sf_dlc` 解包、安全反序列化校验、`strict=True` 权重匹配（162/162 张量）与前向测试。
2. **Phase 1 — 受管 GPU 端到端冒烟与断点续训验证（Colab 主力，Kaggle 备用）**：
   - 使用小型合规合成/测试人声数据（约 12–16 条 3–5s 片段 + 2 条固定歌声测试片段，模拟真实人声基频与谐波结构），完整跑通：
     - 清洗/切片/重采样 → 本地 staging 清单校验 → 受管 GPU 环境探针 & `.sf_dlc` GPU 兼容性校验 → 远端特征提取 (`fp16`) → 小规模训练（Run 1，如 15 步，保存里程碑 + `resume_latest.pt`）→ **真实跨实例断点续训**（Run 2，从 Run 1 已验证 `resume_latest.pt` 续训至 30 步，验证 `global_step` 连续、优化器状态恢复、`base_model_verified` 与底模摘要一致、loss 有限）→ 固定测试集推理 → 产物清单校验下载 → 四维评估报告生成；每个阶段都验证 VM 释放与 CU 入账。
3. **Phase 2 — DeepSeek TTS `stella` 正式训练**：
   - 接入用户提供的 `stella` 原始语料（或经用户授权使用 `synthesize_deepseek_tts.py` 合成）与真实固定歌声测试干声，按 `configs/projects/stella.yaml` 启动正式多轮训练、里程碑自动评估与人工听评择优。
