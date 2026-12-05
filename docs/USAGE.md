# 使用手册（USAGE）

本文覆盖从零准备数据、Colab 主力 GPU 调度（Kaggle 备用）、训练/续训、推理与评估的完整流程。所有命令都在仓库根目录执行；`DDSP_CONFIG` 指向具体音色配置（例如 `configs/projects/myvoice.yaml`）。

---

## 1. 环境准备

要求：Python 3.11、[UV](https://docs.astral.sh/uv/)、可用的 Google 账号（Colab 主力）与（备用）Kaggle 账号及 API 凭证、能访问 Hugging Face / GitHub 的网络。

```bash
uv sync --locked
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```

Colab 凭证只由 Colab CLI 的 keyring OAuth 或 Google Application Default Credentials 提供（均不要提交到 Git）：

```bash
# 方式 A（默认，colab.auth: oauth2）：keyring 保存 OAuth，首个命令触发浏览器同意
colab sessions

# 方式 B（colab.auth: adc）：使用 gcloud Application Default Credentials
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

Kaggle 备用后端凭证：

```bash
export KAGGLE_USERNAME="<your-user>"
export KAGGLE_KEY="<your-key>"
# 或者
kaggle auth login
```

`kaggle.owner` 建议在配置中保持 `null`，运行时从 `KAGGLE_USERNAME` 解析，避免在仓库写死用户名。

---

## 2. 项目配置

复制模板并修改：

```bash
cp configs/projects/template.yaml configs/projects/myvoice.yaml
```

关键字段：

| 段 | 说明 |
| --- | --- |
| `paths.raw_audio_dir` | 目标音色原始语料目录（可嵌套；wav/flac/mp3/m4a/ogg/opus）。 |
| `paths.test_singing_dir` | **固定歌声测试集**（干声）。只做采样率/声道规范化，不切片，保证逐帧对齐。 |
| `paths.work_dir` | 输出目录，必须在 `runs/` 下（已 gitignore）。 |
| `ddsp_svc` | 固定 `yxlllc/DDSP-SVC` 6.3 分支 commit `6f3baa7...`，禁止漂浮 HEAD。 |
| `pretrain.base_model` | `pretrain_manifest.yaml` 中的底模 key。 |
| `audio` | 44.1 kHz、单声道、PCM_16；`min_duration_sec >= 2.5`。 |
| `qc` | 削波、峰值、有声帧比例过滤阈值。 |
| `split` | 按源文件分组的确定性 train/val 划分。`val_count` 可设为总切片上限或各语言的切片上限。 |
| `data` | DDSP-SVC 数据块；`f0_max: 1100` 保留高音；`use_pitch_aug: true`。 |
| `model` | 必须与底模架构一致，`prepare-pretrain` 会做 strict=True 校验。 |
| `train` | `amp_dtype: fp16`（T4 sm_75 不支持 bf16）、`store_dtype`（训练集特征存储，默认 fp16）、`val_store_dtype`（验证集特征存储，默认 fp32，独立于 `cache_fp16`/`amp_dtype`）、`max_steps`、里程碑、墙钟预算。 |
| `backend` | 云端后端：`colab`（默认）或 `kaggle`（备用）。CLI `--backend` 可逐命令覆盖。 |
| `colab` | GPU 优先级（`L4` → `T4` 回退）、`high_mem`、会话前缀、`remote_root`、分块大小、执行空闲超时、`pretrain_source`（`download`/`upload`）。 |
| `colab.cu_budget` | `min_balance_cu`、`max_run_cu`、`max_project_cu`、`estimated_rate_cu_per_hr`、`max_alloc_retries`、`fail_on_active_orphans`、`auto_stop_on_exit`。 |
| `kaggle` | 备用后端：私有数据集/kernel slug、`is_private: true`（只接受布尔 true）、T4 加速器。 |
| `evaluation` | 高音阈值、key shift、WavLM 模型、冻结的维度/指标权重、预览响度。 |

**不要**把音色名、绝对路径、Kaggle 用户名硬编码进代码；这些只属于 YAML。

### 2.1 可选：DeepSeek TTS 语料

```bash
export DEEPSEEK_API_KEY="<your-key>"          # 只从环境变量读取
python scripts/synthesize_deepseek_tts.py \
  --text-file data/scripts/myvoice_lines.txt \
  --out-dir data/raw/myvoice \
  --voice "<tts-voice-name>"
```

脚本调用官方 `POST https://api.deepseek.com/v1/tools/tts`（`Authorization: Bearer`，`voice_id` 必须通过 `--voice` 或 `DEEPSEEK_TTS_VOICE` 显式传入，不写死），请求体为 `{"text", "voice_id", "format", "filter_markdown"}`，单条文本上限 10000 字符。默认 `--format pcm` 将 24000 Hz 单声道 16-bit LE 原始 PCM 封装为标准 WAV；`--format wav` 会校验并修复流式响应中占位的 RIFF/data 长度字段。输出始终为 `.wav`，可直接用于 `data/raw/<voice>/`；`--no-filter-markdown` 可关闭 Markdown 过滤。端点仅接受 `api.deepseek.com` 的 HTTPS 443，可用 `DEEPSEEK_TTS_URL` 覆盖但必须同源。凭证不会写入磁盘或日志，错误信息不回显响应体；音色名必须显式传入。合成语料属于原始音频，已被 `.gitignore` 排除。

从说话语音微调歌声时，务必保留 `use_pitch_aug: true`、`f0_max: 1100`、保守学习率，并高频保存早中期里程碑，以免过拟合破坏底模歌唱先验。

---

## 3. 准备本地 staging（Kaggle 备用时上传私有数据集）

### 3.1 底模与组件

```bash
uv run ddsp-trainer prepare-pretrain "$DDSP_CONFIG" --push --backend colab
# Kaggle 备用：--backend kaggle（或 BACKEND=kaggle bash scripts/01_prepare_pretrain.sh）
```

流程：

1. 浅拉取固定 commit 的 DDSP-SVC 到 `.cache/ddsp-svc/<commit>`；
2. 按 `configs/pretrain_manifest.yaml` 下载并校验 `.sf_dlc`、ContentVec、PC-NSF-HiFiGAN、RMVPE 的 SHA-256；
3. 静态 Pickle opcode 白名单审计 → `weights_only=True` 解包 → 导出 `model_0.pt`；
4. 用官方 `Unit2Wav` 做 `strict=True` 键/形状/缓冲区匹配与前向检查；
5. `--push` 在 Colab 后端下只做**本地 staging 校验与登记**（写入 `state.json.local_artifacts`，绝不上传 Kaggle）；Kaggle 备用后端仍扁平化打包为私有 Dataset（带 `pretrain_assets_manifest.json`）并在 `state.json` 记录版本。

本地兼容报告：`runs/<project>/pretrain/pretrain_compat_report.json`。

### 3.2 训练语料

```bash
uv run ddsp-trainer prepare-data "$DDSP_CONFIG" --push --backend colab
# Kaggle 备用：--backend kaggle
```

- 统一重采样 44100 Hz 单声道 PCM_16；
- 去直流 + 40 Hz 零相位高通 + 积分响度归一（默认 -18 LUFS，峰值上限 -1 dBFS）；
- 训练切片严格在 `[2.5s, 10.0s]`，避免 DDSP-SVC `AudioDataset` 在短于 crop 时无限递归；
- 固定测试集不切片，只做格式规范化；
- 按源文件分组确定性划分 train/val；
- 用 `split.val_count: {zh: 5, ja: 4, en: 5}` 时，原始语料按 `zh/`、`ja/` 和 `en/` 放入 `paths.raw_audio_dir`。每种语言都须有经过 QC 的独立训练和验证源，已配置的固定干声目录也须使用相同的语言子目录，每种语言至少一段；
- QC 报告：`runs/<project>/dataset/qc_report.json`；`--push` 在 Colab 后端下只写本地 staging（`dataset.zip` + `dataset_manifest.json` + `qc_report.json`）并登记清单。

Stella 配置使用同一音色的中日英语音。英文合成文本位于 `configs/corpora/stella_en.txt`，使用第 2.1 节的脚本生成到 `data/raw/stella/en/`。训练到 1000 步，在 200、400、600、800、1000 步保存检查点，并保留 `step_0` 作底模基线。

重复构建时默认拒绝覆盖已有目录；确认后使用 `--force`（脚本中 `FORCE_REBUILD=1`）。

---

## 4. 先冒烟后正式训练

主力后端为 Colab：每个 GPU 阶段先校验本地输入/staging 清单/底模 sidecar/续训血缘，再通过受管会话申请 GPU（优先 L4，回退 T4），结束时验证会话与端点已释放并把 CU 计入账本。Kaggle（备用）的 Kernel 以单 cell、nbformat 4.5 的 `kaggle_entry.ipynb` 推送，`kernel-metadata.json` 固定 `kernel_type: notebook`。这是 GPU 调度的硬要求：实测 `kernel_type: script` 即使 `enable_gpu: true` 也会长期停留在 `QUEUED`，等价的 notebook 则可正常启动 2×Tesla T4。Kaggle CLI 2.2.5 还会在显式请求默认 T4 时（`--accelerator NvidiaTeslaT4` 和/或 `machine_shape: NvidiaTeslaT4`）让 Kernel 永久停留在 `QUEUED`；因此默认加速器只依赖 `enable_gpu: true`，`machine_shape` 与 `--accelerator` 仅在显式配置非默认加速器时出现。等待 Kernel 时按 20 秒轮询，短 Kernel 不会在轮询间隔上浪费时间。

```bash
uv run ddsp-trainer smoke-test "$DDSP_CONFIG" --backend colab
uv run ddsp-trainer verify-smoke "$DDSP_CONFIG" --backend colab
uv run ddsp-trainer status "$DDSP_CONFIG"
```

冒烟运行在真实 GPU（L4/T4）上检查：

1. CUDA / GPU capability / 依赖环境；
2. 底模导出的 state-dict 摘要与 `.sf_dlc` 一致；
3. `Unit2Wav`、`Vocoder`、ContentVec、RMVPE 在 GPU 上可加载运行，帧数合理；
4. 880 Hz 高音 F0 提取与 ±12 半音移调算术；
5. 真实 fp16 前向/反向，loss 与梯度有限；
6. 使用生产训练循环做**跨 LR decay、mid-epoch、AMP skip** 的续训等价性检查。

任何一项失败都会写 `smoke_report.json` 并让运行失败；失败运行的 CU 同样记入账本。`verify-smoke --backend colab|kaggle` 只接受与当前后端、底模 staging 清单 SHA-256 和配置指纹完全匹配的回执；`train` 与 `resume` 始终在申请 GPU 前强制执行该校验，并额外拒绝在数据/底模重建后继续使用旧特征。

---

## 5. 特征提取

```bash
uv run ddsp-trainer preprocess "$DDSP_CONFIG"
```

远端 Runner：

- 对每个切片用 `derive_seed(train.seed, split, rel_path)` 派生 per-clip 随机种子；
- train 按 `train.store_dtype`（默认 fp16）存 units/mel/aug_mel，val 按 `train.val_store_dtype`（默认 fp32）独立存储；f0/volume/aug_vol 始终 fp32；
- 校验 6 个流并按上游 `min()` 网格对齐：mel/aug_mel 可比 units/f0/volume 少 0–1 帧（超过即失败），统一截断到公共长度且 `>= crop_len`，同时校验维度、dtype 与有限值；
- 生成每个 split 的 `pitch_aug_dict.npy` 与可读 JSON，val 的 keyshift 恒为 0；
- 输出确定性 `features.tar` + `preprocess_manifest.json`，逐文件 SHA-256；
- 命令行自动校验输出并把 feature 产物登记为本地 staging（Colab），训练/续训直接复用；Kaggle 备用后端发布私有 `features` Dataset。

Kaggle 当前把 Dataset 挂载到 `/kaggle/input/datasets/<owner>/<slug>`（旧 `/kaggle/input/<slug>` 仍兼容），并可能把 `dataset.zip` / `features.tar` 自动解包为 `dataset/`、`features/`。Runner 会先核对顶层 manifest 的 pinned SHA-256（运行 spec 必须固定 `manifest_sha256`，推理携带固定测试集时同样适用），再在归档存在时校验归档哈希并安全解包；归档缺失时逐文件核对自动解包目录（相对路径、大小、SHA-256，拒绝符号链接与多余文件），并检查挂载根目录只包含已解包子目录与已知 sidecar（manifest/QC 报告等），然后复制到 Kernel 的可写工作目录。

---

## 6. 训练与断点续训

所有远端运行器在启动时读取内嵌的 `configs/kaggle_requirements.lock.txt`，安装/核对精确依赖版本并记录镜像与运行时版本；底模资产的 SHA-256、大小与安装目标同样内嵌在运行 spec 中，挂载 Dataset 自带的 manifest 只作为不可信输入核对，绝不据此放行未固定文件，而且资产只安装到 `pretrain/<component>/`，不会覆盖 DDSP-SVC 源码。

### 6.1 首轮

```bash
uv run ddsp-trainer train "$DDSP_CONFIG" --backend colab --max-steps 40000
```

Colab 会话先检查余额、项目累计 CU 与孤儿会话，按 `colab.cu_budget` 收敛单次预算，并把训练 wall time 动态截断为 `min(计划时长, 余额允许上限)`；远端训练摘要必须声明 `base_model_verified: true` 且 `base_state_dict_sha256` 与本地底模清单一致，否则本地拒绝登记产物。远端使用自定义训练循环（官方 `Unit2Wav` / `Muon_AdamW`）：

- 从底模载入，先保存 `model_0.pt` 与 `step_0` 推理基线；
- `resume_latest.pt` 保存 model、完整链式优化器、StepLR、GradScaler、精确 epoch/batch 游标与 Python/NumPy/Torch CPU+CUDA RNG；只含张量与基础类型，兼容 `weights_only=True`；
- 每次 LR 调度只在优化器实际更新时前进（AMP 非有限梯度跳过时调度器不前进）；
- 到达 `max_steps` 或墙钟预算（含 checkout/底模/特征 bootstrap，并预留导出 headroom）时优雅停止并保存最终 resume；
- 里程碑 `model_<step>.pt` 剥离优化器，仅含 model + 元数据（约 220 MB）；达到 Kaggle 输出预算按**字节**计算（检查点 + 里程碑评估音频），超限立即失败而不是静默丢弃；
- 里程碑推理在独立 RNG fork 中执行，先发布 `resume_latest.pt` 再做推理，失败只记录日志，不影响训练。

### 6.2 续训

```bash
# config 的 max_steps 是绝对步数预算；需要更多步时显式提高
MAX_STEPS=40000 bash scripts/06_resume.sh
# 等价于
uv run ddsp-trainer resume "$DDSP_CONFIG" --max-steps 40000
```

续训前会：

1. 从 `state.json` 读取已校验的 `resume_latest.pt` 路径与 SHA-256（Colab 链记录 `local_resume_path`/`output_dir`/`global_step`/`base_state_dict_sha256`/`gpu_tier`，Kaggle 链保持原字段）；
2. 在本地重新哈希并把 checkpoint 与 `run_manifest.json` 一起上传到**新的 GPU 实例**，不匹配则拒绝；
3. Kaggle 备用后端打包为私有 `resume` Dataset 并挂载；
4. 远端按项目/配置指纹/特征哈希校验后恢复，构造优化器前先设置 `initial_lr`，调度器在恢复优化器之前创建，保证 LR 精确一致。

续训链只有在下载产物经完整 `run_manifest.json` 校验、checkpoint 字节哈希匹配、且远端底模校验通过后才会**原子**推进；较旧检查点不会覆盖较新的活跃指针。

### 6.3 查看状态

```bash
uv run ddsp-trainer status "$DDSP_CONFIG"
uv run ddsp-trainer status "$DDSP_CONFIG" --json
uv run ddsp-trainer quota "$DDSP_CONFIG" --backend colab   # 实时余额/燃烧率/项目 CU/活跃会话
uv run ddsp-trainer sessions "$DDSP_CONFIG"                # 活跃会话与孤儿线索
uv run ddsp-trainer stop-session "$DDSP_CONFIG"            # 停止并验证释放
uv run ddsp-trainer recover "$DDSP_CONFIG" --backend colab # 停止命名孤儿 + 报告 [?] + 未决 CU 对账
uv run ddsp-trainer pull "$DDSP_CONFIG" --role train --version 3  # Kaggle 备用后端重新取证
```

`quota`、`prepare-pretrain`、`prepare-data`、`smoke-test`、`verify-smoke`、`preprocess`、`train`、`resume`、`infer`、`recover` 都接受 `--backend colab|kaggle`；非法值直接失败（fail-closed）。

`pull` 用于推送成功但本地下载失败、或需要重新取证时；它不会重复消耗训练配额。下载先进入独占临时目录，只有 `run_manifest.json` 与全部文件 SHA-256 校验通过后才原子发布。历史版本重新校验不会覆盖当前活跃的 resume 指针；确需回滚时显式传 `--advance-resume`。

---

## 7. 推理与评估

```bash
uv run ddsp-trainer infer "$DDSP_CONFIG"
uv run ddsp-trainer evaluate "$DDSP_CONFIG"
```

`infer` 会从 `state.json` 收集**所有已校验训练轮次**中的全部 `model_*.pt`（含最早的 `step_0` 基线，同一 step 取最高版本），在受管 GPU 上以**同一 seed 与每曲固定种子**逐检查点转换固定测试集，输出 `step_<global_step>/*.wav`；任一检查点缺少某首测试曲都会失败。非 ASCII 曲名由远端安全 zip 打包、本地 Zip-Slip 安全解压，兼容 Colab 的 ASCII 路径限制。

`evaluate` 使用本地（CPU 即可）四维评估：

- 音色：WavLM-SV 余弦相似度（留出目标参考集为 val 切片；仅作辅助证据）；
- 音准：cents RMSE/MAE、25/50 cents 准确率（参考有声但预测断声计错误）、VUV F1、八度错误；
- 高音稳定性：严格限制在参考 F0 ≥ `high_note_hz` 的帧；无足够高音帧时显式 N/A；ΔF0 误差标准差避免惩罚正常颤音；
- 自然度：HNR、频谱收敛/通量差、削波率、LUFS、真峰值、静音泄漏。

报告目录默认 `runs/<project>/evaluation/<推理批次>/`，包含 `metrics.json`、`metrics.csv`、`checkpoint_comparison.md`、`comparison.html`、`human_eval_rubric.csv` 和响度匹配预览 WAV。盲听时可点 `Cross out` 划掉候选并移到当前曲目组底，点 `Restore` 恢复原盲听顺序。详细方法见 [EVALUATION.md](EVALUATION.md)。

---

## 8. 复用到新音色

1. 复制 `configs/projects/template.yaml` 为新 YAML；
2. 修改 `paths.raw_audio_dir`、`paths.test_singing_dir`、`paths.work_dir`；
3. 按需修改 `colab.session_prefix` 与 `backend`；使用 Kaggle 备用后端时再修改 `kaggle.dataset_slug`、`kaggle.pretrain_dataset_slug`、`kaggle.kernel_slug_prefix`；
4. 如需调整评估阈值/权重，只改 `evaluation` 段；
5. 保持 `ddsp_svc`、底模与音频契约不变；
6. 执行 `validate-config` 与 `prepare-pretrain`；一切通过后再跑流水线。

不同音色/不同配置使用不同 `paths.work_dir`，`state.json` 会拒绝项目名或配置指纹不匹配的复用。

---

## 9. 常见问题

- **`audio.sampling_rate` 不是 44100 / `min_duration_sec < 2.5`**：配置校验会直接失败，这是硬约束。
- **训练启动即递归/卡死**：说明切片短于 crop；检查 `prepare-data` 的 QC 报告与 `data.duration` 是否满足 `<= min_duration_sec - 0.5`。
- **续训提示不同项目/配置/特征**：`state.json` 指纹与当前 YAML 或 features 哈希不一致；不要强行覆盖，使用一致的配置或新建 work_dir。
- **Colab 余额/预算不足或存在孤儿会话**：`ddsp-trainer quota "$DDSP_CONFIG" --backend colab` 查看余额与项目累计 CU；`sessions` 查看活跃会话；`recover` 停止孤儿会话。
- **Kaggle 配额不足（备用）**：`ddsp-trainer quota "$DDSP_CONFIG" --backend kaggle` 查看剩余 GPU 小时；推流会预留 10 分钟余量。
- **Colab 凭证/登录失效**：重新执行 `colab sessions` 触发 keyring OAuth 浏览器同意；若配置为 `colab.auth: adc`，重新执行 `gcloud auth application-default login`（scopes 见第 1 节）。不要将 token 写入 YAML 或仓库。
- **数据集已存在**：`prepare-data` 默认拒绝覆盖；确认后 `--force`。
- **WavLM 下载失败**：评估需要访问 Hugging Face 获取 `microsoft/wavlm-base-plus-sv`；离线环境可预先缓存到 HF cache。音色维度失败不应被当成 0 分——报告会显式标注 N/A。
- **`evaluation.f0_method`**：本地评估当前支持 `parselmouth`；`rmvpe` 仅用于训练/推理侧。

---

## 10. 安全清单

- 不提交 `.env`、`kaggle.json`、`access_token`、Colab 凭证、音频、模型权重、`runs/`；
- 不在 YAML/代码/日志中写任何 Token（Colab/Kaggle/HF/DeepSeek 均同）；
- 每个 Colab 阶段结束确认 `released=true` 且 CU 已入账，避免孤儿会话持续燃烧余额；
- 不手动给 Kaggle 命令加 `-u/--public`；
- 上传前确认 `kernel-metadata.json` 的 `is_private` 是布尔 `true`；
- 共享 `comparison.html` 前确认其中只包含目标音色与测试曲目。
