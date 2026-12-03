# ddsp-auto-trainer

面向 **DDSP-SVC 6.3** 的自动化歌声转换（SVC）训练与多维评估工具链。以**歌曲质量优先**为目标，以 **Google Colab CLI 为主力后端**（优先 L4、回退 T4）调度免费 GPU，并保留 **Kaggle CLI 作为备用后端**，把「原始音频 → 数据清洗切片 → 特征提取 → 训练 / 断点续训 → 推理 → 四维客观评估 + 盲听」串成可复现流水线。

- **确定性**：DDSP-SVC 固定 6.3 分支精确 commit；所有下载资产校验 SHA-256；远端依赖由 `configs/kaggle_requirements.lock.txt` 精确锁定；底模 manifest 哈希内嵌到运行 spec，挂载数据集自带的清单不被信任；数据划分按源文件分组且确定性；训练 seed、DataLoader 顺序、断点续训 RNG 全部可复现。
- **成本受控**：Colab 每阶段先校验本地输入再申请 GPU；申请前检查实时余额、项目累计 CU 与孤儿会话，按 `max_run_cu` / `max_project_cu` 收敛预算并动态截断 wall time；结束后证明 VM 已释放，CU 消耗（含失败运行）持久化。
- **私有优先**：Kaggle Dataset / Kernel 强制私有，禁止 `-u/--public`；推流前验证服务器侧所有者、slug 与 `isPrivate=true`，且只把明确 404 视为“不存在”；Colab 凭证只从环境或 Colab CLI 存储读取；所有上传/下载分块并校验 SHA-256，凭证零提交。
- **质量优先**：不以 loss 选模型。固定歌声测试集上评估音色相似度、音准、高音稳定性、自然度，输出 `metrics.json/csv`、`checkpoint_comparison.md`、离线 `comparison.html`（响度匹配 + 匿名盲听、分数揭示前隐藏）与人工听评表。
- **可复用**：所有音色参数在 `configs/projects/<voice>.yaml`；代码不硬编码音色、Kaggle 用户名或本地绝对路径。

## 快速开始

```bash
# 1) 本地环境（Python 3.11 + UV）
uv sync --locked

# 2) 新建音色配置
cp configs/projects/template.yaml configs/projects/myvoice.yaml
#    编辑 paths.raw_audio_dir / paths.test_singing_dir 与 kaggle.* slug

# 3) 认证主力后端（凭证仅留在本机，禁止写入仓库）
#    Colab CLI 使用 keyring 保存的 OAuth；首个 `colab sessions` 会触发浏览器同意。
colab sessions
#    或改用 Application Default Credentials（并把项目 YAML 的 colab.auth 设为 adc）：
#    gcloud auth application-default login \
#      --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
#    Kaggle 备用：KAGGLE_USERNAME/KAGGLE_KEY 或 `kaggle auth login`

# 4) 一键流水线（默认 backend: colab；备用后端加 BACKEND=kaggle）
DDSP_CONFIG=configs/projects/myvoice.yaml bash scripts/run_pipeline.sh
DDSP_CONFIG=configs/projects/myvoice.yaml BACKEND=kaggle bash scripts/run_pipeline.sh
```

逐段执行：

```bash
bash scripts/00_setup.sh
bash scripts/01_prepare_pretrain.sh     # 下载/校验底模并做本地 staging（Kaggle 备用时上传私有 Dataset）
bash scripts/02_prepare_data.sh         # 清洗/切片/QC 并做本地 staging（Kaggle 备用时上传私有 Dataset）
bash scripts/03_smoke_test.sh           # GPU 环境 + 底模兼容 + 前向 + 续训等价冒烟（自动申请/释放 VM）
bash scripts/04_preprocess.sh           # GPU 特征提取，校验后落盘 features
bash scripts/05_train.sh                # 首轮训练（step_0 + 里程碑 + resume_latest）
MAX_STEPS=40000 bash scripts/06_resume.sh
bash scripts/07_infer.sh                # 固定测试集逐检查点推理
bash scripts/08_evaluate.sh             # 四维评估与对比报告
```

`run_pipeline.sh` 在训练前要求 `smoke_report.json` 已校验为 `ok: true`，并在训练结束后核对 resume 链中实际达到的 `global_step` 达到目标（`MAX_STEPS` 或配置值），否则不会进入推理。

## CLI 子命令

| 命令 | 作用 |
| --- | --- |
| `ddsp-trainer validate-config <yaml>` | 严格校验配置（私有性、音频契约、DDSP-SVC 锁定、路径） |
| `ddsp-trainer quota [yaml] [--backend colab\|kaggle]` | Colab 实时余额/燃烧率/项目累计 CU，或 Kaggle 实时 GPU 配额 |
| `ddsp-trainer sessions <yaml>` | 查看 Colab 活跃会话、CU 余额与本项目账本 |
| `ddsp-trainer stop-session <yaml> [--session NAME]` | 停止会话并验证已释放 |
| `ddsp-trainer recover <yaml> [--backend colab\|kaggle]` | 报告无法归因的 `[?]` 会话；释放本项目孤儿会话；在服务端确认无 assignment/端点后对账未决 CU |
| `ddsp-trainer status <yaml> [--json]` | 后端、CU、冒烟回执、数据集、已校验输出与续训链 |
| `ddsp-trainer prepare-pretrain <yaml> [--push] [--backend ...]` | 下载、安全解包 `.sf_dlc`、strict 兼容检查、本地 staging（Kaggle 备用时打包私有数据集） |
| `ddsp-trainer prepare-data <yaml> [--push] [--backend ...]` | 清洗、重采样 44.1k、切片 ≥2.5 s、QC、分组划分、本地 staging |
| `ddsp-trainer smoke-test <yaml> [--backend ...] [--timeout-seconds N]` | GPU/CUDA/依赖、底模摘要、提取器、高音 F0、fp16 前后向、续训等价 |
| `ddsp-trainer verify-smoke <yaml> [--backend ...]` | 校验冒烟回执的后端、底模清单哈希与配置指纹绑定 |
| `ddsp-trainer preprocess <yaml> [--backend ...] [--timeout-seconds N]` | 远端特征提取，校验后落盘 features |
| `ddsp-trainer train <yaml> [--max-steps N] [--backend ...]` | 从底模开始新训练（始终强制校验匹配后端的冒烟回执） |
| `ddsp-trainer resume <yaml> [--max-steps N] [--backend ...]` | 上传已校验的 `resume_latest.pt`，跨实例断点续训（始终强制校验匹配后端的冒烟回执） |
| `ddsp-trainer infer <yaml> [--backend ...]` | 对每个里程碑检查点做固定测试集推理 |
| `ddsp-trainer pull <yaml> --role train --version N` | 重新下载并校验已推送 Kaggle Kernel 产物 |
| `ddsp-trainer evaluate <yaml>` | 四维歌声评估与报告 |

所有 GPU 子命令均支持 `--backend colab|kaggle`；省略时读取项目 YAML 的 `backend`（默认 `colab`）。

## 产物布局

```
runs/<project>/
├── state.json                  # 原子状态注册表（后端/CU 账本/本地 staging/输出/续训链）
├── dataset/                    # 清洗切片后的 train/val/test_singing
├── pretrain/                   # 已校验的底模与 ContentVec/HiFiGAN/RMVPE
├── staging/colab/<role>/       # Colab 上传快照与本地特征暂存（后端隔离）
├── staging/kaggle/<role>/      # 私有 Dataset 上传暂存（扁平文件；后端隔离）
├── colab_sessions.json         # Colab 受管会话记录（孤儿检测/恢复）
├── colab/<role>/colab_v<N>/    # Colab bundle 与逐轮只读输入/入口快照
├── kernels/<role>/             # 单 cell kaggle_entry.ipynb + kernel-metadata.json（Kaggle 备用）
├── artifacts/<role>/colab_v<N>/ # Colab 下载并逐文件 SHA-256 校验的输出
├── artifacts/<role>/v<N>/      # Kaggle 下载并 SHA-256 校验的 Kernel 输出
└── evaluation/v<N>/            # metrics.json/csv、对比 Markdown/HTML、听评表、预览 wav
```

`state.json` 只在完整输出清单（`run_manifest.json`）全部校验通过后记录产物；续训链只会在 `resume_latest.pt` 字节哈希匹配且远端 `base_model_verified is True`、底模摘要一致后原子前进。Colab 每个 GPU 阶段在申请前写入 pending CU 预留，只有在证明会话/端点释放且拿到最终余额后，才在同一事务里结算 CU 并发布输出、里程碑与续训链；失败/未证明释放的运行按保守预留计入 `max_project_cu`，并阻塞下一次 GPU 申请直到 `recover` 对账。

## 安全与隐私

- Colab 会话必须受管申请与释放：申请前检查余额/项目累计 CU/孤儿；结束（含异常）后验证会话与端点消失、assignments 掉零；`sessions` 只列出活跃/孤儿会话，`recover` 会停止本项目命名的孤儿并验证释放，无法归因的 `[?]` 分配只会报告出来并要求人工确认后释放。预算上限由 `colab.cu_budget` 控制，动态 wall time 截断到 `min(计划时长, 余额允许时长)`。
- 所有上传/下载分块并校验 SHA-256；远端产物仅经 `run_manifest.json` 全量校验后才注册；训练摘要必须 `base_model_verified is True` 且 `base_state_dict_sha256` 与本地清单一致。
- Kaggle Dataset 默认且强制私有；`kernel-metadata.json` 必须是字面量 JSON 布尔 `"is_private": true`，推流前后都校验服务器状态。
- 数据集上传只接受显式文件白名单；Kernel 输入数据集在推送前验证所有者与私有性。
- 凭证仅来自环境变量 / Colab CLI / Kaggle CLI 配置；日志与异常统一脱敏。仓库禁止提交 `.env`、`kaggle.json`、`access_token`、音频、模型权重与 `runs/`。
- 所有归档解压做路径穿越（Zip/Tar Slip）与总大小限制；`.sf_dlc` 先做 Pickle opcode 白名单审计，再以 `weights_only=True` 解包。

## 文档

- [架构设计](docs/ARCHITECTURE.md)
- [完整使用手册](docs/USAGE.md)
- [四维评估方法论与听评指南](docs/EVALUATION.md)

## 本地检查

```bash
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```
