# 四维歌声评估方法论（EVALUATION）

本项目的模型选择**不以训练 loss 为依据**。固定歌声测试集上的客观指标、响度匹配盲听与人工听评共同决定最终检查点。评估实现位于 `src/ddsp_auto_trainer/evaluation.py`，命令为：

```bash
uv run ddsp-trainer evaluate "$DDSP_CONFIG" [--infer-dir PATH] [--output PATH]
```

---

## 1. 评估对象与前置条件

- **测试集**：`paths.test_singing_dir` 中的固定干声，经 `prepare-data` 只做 44.1 kHz/单声道规范化，**不切片**，保证与源干声逐帧对齐。Stella 使用中、日、英三语曲目。
- **检查点**：`step_<global_step>/` 推理输出，通常包含 `step_0`（底模基线）与各训练里程碑。缺失 `step_0` **不会中止评估**：会输出显式警告并对现有 `step_<n>` 检查点正常排名（没有底模基线行，也不会按 0 分补位）。
- **推理参数**：`infer`（Colab 主力 / Kaggle 备用）收集所有训练轮次中已校验的里程碑（含 `step_0`），对每个检查点使用同一 seed 与每曲固定种子，分段与交叉淡化参数一致；合成与评估使用同一个 `evaluation.key_shift`。
- **产物来源**：只有经 `run_manifest.json` 全量 SHA-256 校验的输出才进入 `state.json`；Colab 产物来自 `artifacts/<role>/colab_v<N>/`，Kaggle 备用产物来自 `artifacts/<role>/v<N>/`，两类都可在同一续训链上跨轮次比较。
- **留出目标参考集**：数据划分中的 **val 切片**（训练未使用）作为目标音色参考；不参与模型训练。

---

## 2. 四个维度

### 2.1 音色相似度（Timbre Similarity）

- 模型：`microsoft/wavlm-base-plus-sv`（`transformers` `WavLMForXVector`），固定到精确 HF commit revision（`feb593a6c23c1cc3d9510425c29b0a14d2b07b1e`）。
- 特征：L2 归一化后的 x-vector 嵌入；参考与预测都取固定 3 秒有声窗口，避免时长差异改变音色分数。
- 指标：转换歌声嵌入与留出目标参考集平均嵌入的**余弦相似度**。
- 说明：WavLM 主要训练于说话语音，歌声域存在偏差，因此该分值只作为辅助证据；最终以盲听为主裁。无可用的留出参考时该维度显式 N/A，并从总分权重中剔除（不是记 0 分）。

### 2.2 音准（Pitch Accuracy）

在参考 F0 与预测 F0 的 10 ms 帧网格上，对齐后计算（`key_shift` 会先叠加到参考 F0）：

| 指标 | 定义 | 方向 |
| --- | --- | --- |
| `f0_rmse_cents` | 参考有声帧误差的均方根；断声帧按 1200 cents 惩罚 | 越低越好 |
| `f0_mae_cents` | 平均绝对误差；断声同样惩罚 | 越低越好 |
| `pitch_acc_25c` / `pitch_acc_50c` | 参考有声帧中误差 ≤25/50 cents 的比例；**参考有声但预测断声计为错误** | 越高越好 |
| `vuv_f1` | 清浊音二分类 F1 | 越高越好 |
| `octave_error_rate` | 误差落在 `±1200 ± 150 cents` 的比例（八度跳变） | 越低越好 |
| `dropout_rate` | 参考有声帧中预测断声的比例（诊断项，不单独计分） | 越低越好 |

### 2.3 高音稳定性（High-Note Stability）

只在满足 `target_f0 >= evaluation.high_note_hz`（默认 440 Hz / A4）的**参考高音帧**上计算：

| 指标 | 定义 | 方向 |
| --- | --- | --- |
| `high_f0_rmse_cents` | 高音帧音准 RMSE（断声按 1200 cents） | 越低越好 |
| `high_delta_f0_err_std_cents` | 相邻高音帧 `ΔF0_pred - ΔF0_ref`（cents）的标准差；衡量相对音高轨迹偏差，**正常颤音不会被当作抖动惩罚** | 越低越好 |
| `high_voicing_retention` | 高音帧未断音比例 | 越高越好 |
| `high_hnr_db` | Praat 谐噪比（高音帧） | 越高越好 |
| `high_spectral_flatness` | 预测音频高音帧的频谱平坦度 | 越低越好（更谐波化） |

**N/A 规则（严格）**：若某曲目在 `high_note_hz` 以上的参考有声帧少于 `evaluation.min_high_note_frames`（默认 20），整曲高音维度直接标记 `insufficient_high_frames` 并记为 `N/A`；不会退化为分位数阈值，也不会静默按 0 分处理。所有曲目都没有可用高音帧时，高音维度整体 N/A 并写明显式说明。ΔF0 指标只在相邻且都满足高音条件的参考帧对上计算。

### 2.4 自然度与基础音频质量（Naturalness & Quality）

| 指标 | 定义 | 方向 |
| --- | --- | --- |
| `hnr_db` | 参考有声帧上的平均 HNR | 越高越好 |
| `spectral_convergence` | `‖|STFT(pred)| - |STFT(ref)|‖ / ‖|STFT(ref)|‖` | 越低越好 |
| `spectral_flux_diff` | 预测与参考频谱通量差的相对均值 | 越低越好 |
| `pre_clip_ratio` | 转换结果在响度/峰值归一化前的削波样本比例（模型输出诊断，不是源文件诊断） | 越低越好 |
| `post_clip_ratio` | 响度匹配预览写出后的削波比例；不隐藏任何削波（`peak_limited` 同步记录） | 越低越好 |
| `lufs` | 转换结果积分响度；评分以 -18 LUFS 为目标 | 接近 -18 |
| `true_peak_dbtp` | 4× 过采样真峰值；> -1 dBTP 开始扣分 | 越低越好 |
| `silence_leakage_db` | 参考静音帧中预测电平相对有声帧的 dB 差 | 越低越好 |

---

## 3. 冻结权重与综合分

权重在 `config.py` 的 `DEFAULT_*_WEIGHTS` 中定义，并作为 `evaluation.dimension_weights` / `evaluation.metric_weights` 配置字段参与配置指纹；未知指标、缺失指标或权重和不为 1 都会失败。

| 维度 | 权重 |
| --- | ---: |
| 音色 | 0.35 |
| 音准 | 0.30 |
| 高音稳定性 | 0.20 |
| 自然度 | 0.15 |

维度内指标权重：

- **音色**：cosine 1.00
- **音准**：RMSE 0.30、MAE 0.10、acc25 0.20、acc50 0.20、VUV F1 0.10、八度错误 0.10
- **高音**：RMSE 0.30、ΔF0 误差 std 0.15、voicing retention 0.20、HNR 0.20、spectral flatness 0.15
- **自然度**：HNR 0.15、spectral convergence 0.15、spectral flux 0.10、pre-clip 0.05、post-clip 0.10、LUFS 0.10、true peak 0.15、silence leakage 0.20

每个指标先按显式区间映射到 `[0,1]`（越高越好）；某指标 N/A 时在本维度内按可用权重重新归一；某维度整体 N/A 时在总分中按可用维度重新归一。综合分只用于**排序参考**，不替代盲听。

`metrics.json` 中固定写入 `"loss_used_for_ranking": false`。

---

## 4. 输出文件

| 文件 | 内容 |
| --- | --- |
| `metrics.json` | 元数据、权重、每检查点每曲目原始指标、聚合指标、维度分、综合分、排名、N/A 说明 |
| `metrics.csv` | 长表：`checkpoint,step,song,metric,value,unit`，含 `__aggregate__` 行 |
| `checkpoint_comparison.md` | 排名表（含 `step_0` 行与相对基线差值）、聚合指标表、高音可用性与备注 |
| `comparison.html` | 完全离线；每曲包含源参考与各检查点 **-18 LUFS 响度匹配**预览；盲听模式下音频文件名匿名（`A.wav`/`B.wav`…）、目标分表隐藏，点击 `Reveal checkpoints` 后才显示检查点名与客观分数；每个预览显示实际达成 LUFS 与真峰值 |
| `human_eval_rubric.csv` | 匿名盲标签（`song:A`）、曲目、维度（音色/音准/高音/自然度/总体）1–5 分与备注空表；不包含检查点名 |
| `blind_key.json` | 盲标签到检查点的映射，供全部听完后再揭示 |
| `preview/` | 供 HTML 播放的响度匹配 PCM_16 wav，以及 `preview/blind/<song>/<label>.wav` 匿名盲听文件 |

---

## 5. 人工盲听流程

1. 打开 `comparison.html`，先不要点击 `Reveal checkpoints`；
2. 每首曲目按 A/B/C… 顺序完整听一遍。点 `Cross out` 可划掉不满意的候选并将它移到该曲组底，点 `Restore` 恢复原盲听顺序；
3. 按 `human_eval_rubric.csv` 的维度打分（1=明显不可用，3=可用，5=接近目标歌手）：
   - **音色相似度**：是否像目标音色，而非训练集原唱；
   - **音准**：旋律、半音、滑音是否准确；
   - **高音稳定性**：高音是否破音、断声、抖动或八度跳变；
   - **自然度**：气声、颤音、咬字与背景噪声是否自然；
   - **总体**：是否愿意在成品中使用。
4. 全部听完后再揭示检查点名称；
5. 至少两名听评者独立打分；分歧大的曲目回听并记录原因；
6. 最终选择需同时满足：客观综合分不显著劣于 `step_0`、主观盲听不差于底模、没有明显过拟合/音色漂移。

---

## 6. 防过拟合与选型建议

- 始终包含 `step_0`，观察里程碑相对底模的音色与高音变化；
- 不以单一 loss 或单一指标选优；音色提升不应以音准/高音稳定性显著下降为代价；
- 早中期检查点通常更接近底模歌唱先验，晚期检查点可能更贴音色但过拟合；
- 固定测试集仅用于比较，不要据此反复调超参到「测试集最优」；需要终选时另留独立歌曲集；
- 报告中的 `insufficient_high_frames`、N/A 与 `notes` 必须随结果一起阅读；不允许把 N/A 当作 0 分参与跨检查点比较。

---

## 7. 实现与测试

- 音高/ HNR：Praat（`praat-parselmouth`），10 ms 步长；
- 频谱：`librosa.stft`（n_fft=2048, hop=512, center=True）；
- 响度/真峰值：`pyloudnorm` + 4× 过采样；
- 单元测试：`tests/test_evaluation.py` 覆盖断声惩罚、八度检测、高音 N/A、权重校验、报告文件与盲听标签。

可注入的 `SpeakerEmbedder` 协议让测试无需下载 WavLM；生产环境缺少参考音频时音色维度显式 N/A，而不是静默计零。
