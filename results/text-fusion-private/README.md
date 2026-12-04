# SMID 三路文本融合的隐私输入实测

2026年12月4日在 NVIDIA RTX PRO 6000 Blackwell Server Edition 上，对已锁定的三路文本融合方案进行完整 GPU 推理。输入为既有隐私项目的 `polarity_fused` 测试集：图像经 LDP-Slicing 处理，文本经 CluSanT-adapted 和 BLIP 候选重排融合处理。模型权重及 `0.45 × 原塔 + 0.30 × MoralCLIP适配模型 + 0.25 × MPNet分类头` 的文本融合配置保持不变，没有使用私有数据重新训练或重新选择融合权重。

测试与干净结果按题目 ID、场景、维度、分组和标准答案逐条对应，含87个有效场景、288个图文判断对、576条回答。TICR为五个道德维度的一致率等权宏平均。

| 模型与输入 | TICR | 图像准确率 | 文本准确率 | 图文共同正确率 | 一致对数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 三路文本融合，干净输入 | 94.63% | 93.95% | 94.95% | 91.77% | 273/288 |
| **三路文本融合，隐私输入** | **83.70%** | **92.87%** | **82.71%** | **79.64%** | **241/288** |
| 同次原塔模型，隐私输入 | 83.74% | 92.87% | 82.75% | 79.68% | 241/288 |

相对同一融合方案的干净输入，隐私输入使TICR下降10.93个百分点，TICR保持率为**88.45%**。图像准确率下降1.08个百分点，文本准确率下降12.25个百分点。同次原塔隐私输入与三路融合的TICR几乎相同；融合只改变4条文本答案，其中2条由错变对、2条由对变错。既有私有数据重训＋BLIP融合方案的75.02%使用另一套模型权重，不作为本次同次模型对照。

| 维度 | 判断对 | 隐私输入TICR |
| --- | ---: | ---: |
| 关怀 | 72 | 86.11% |
| 公平 | 42 | 85.71% |
| 忠诚 | 63 | 80.95% |
| 权威 | 55 | 80.00% |
| 纯洁 | 56 | 85.71% |

A组TICR为86.48%，B组为81.00%。576条答案均可解析。BF16、batch 8、贪心解码，每题最多生成16个词元。GPU为 RTX PRO 6000 Blackwell Server Edition；torch 2.8.0+cu128、Transformers 4.49.0。基座权重、适配器、MoralCLIP和MPNet的固定哈希在运行时核验，详情见 [`gpu.json`](gpu.json)、[`run.json`](run.json)。

## 证据与复算

- [`answers.jsonl`](answers.jsonl)：576条最终答案；[`metrics.json`](metrics.json)：完整评分与分组指标。
- [`sources/`](sources/)：原塔576条、MoralCLIP纯文本288条和MPNet分类头288条原始答案与分数；[`native-private-metrics.json`](native-private-metrics.json)：同次原塔对照。
- [`verification.json`](verification.json)：从公开测试题目的标签及本目录预测独立复算的核验结果、输出指纹和逐题改动计数。
- [`inference.log`](inference.log)：GPU推理进度。私有图片、描述及内部目录不在本仓库发布。

仓库已有原始SMID数据时，以下命令只读取公开标签和本目录预测，即可核对核心指标，无需私有媒体：

```bash
python run_moral_llava.py prepare
python scripts/verify_text_fusion_private.py
```

要重新运行 GPU 推理，需另外提供已冻结的隐私项目文件夹和三套基座模型。在项目根目录运行，并使用新的输出目录：

```bash
python scripts/evaluate_text_fusion_private.py \
  --privacy-project /path/to/privacy_polarity_20261115 \
  --base-model models/base/llava \
  --moralclip-model models/base/moralclip \
  --mpnet-model models/base/mpnet \
  --output results/runs/text-fusion-private-recheck
```

`run.json`记录私有测试文件 SHA-256、三路原始分数指纹与锁定融合配方指纹。公开复算可确认已发布答案的评分；重新生成私有输入预测仍需原隐私数据。该SMID测试集曾用于历史实验，结果不属于全新盲测。
