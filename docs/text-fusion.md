# SMID文本融合方案与复现

2026年11月28日GPU归档中，MoralCLIP适配模型使用纯文本批次时，五维宏平均TICR达到**94.63%**。测试沿用`smid-foundation-polarity-v1`固定划分，共87个场景、288对图文判断、576条答案。

2026年12月4日新增同一锁定方案的隐私输入GPU实测：TICR **83.70%**、图像准确率92.87%、文本准确率82.71%、图文共同正确率79.64%；相对自身干净输入的TICR保持率为**88.45%**。同次原塔隐私输入TICR为83.74%，三路融合没有带来提升。逐条回答、三路分数、核验与外部隐私输入需求见[隐私结果归档](../results/text-fusion-private/README.md)。

| 方案 | TICR | 图像准确率 | 文本准确率 | 图文共同正确率 | 一致对数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原LLaVA视觉塔＋任务LoRA | 91.67% | 93.95% | 92.00% | 88.81% | 264/288 |
| 原图像支路＋三路文本融合 | **94.63%** | **93.95%** | **94.95%** | **91.77%** | **273/288** |

288条图像答案逐条相同。文本支路修正9条原本答错的题，0条由对变错。TICR提高2.96个百分点，图文共同正确率提高2.96个百分点。TICR先计算关怀、公平、忠诚、权威、纯洁各维度的一致率，再对五个维度等权平均。逐题回答、分组结果和历史基线见[结果归档](../results/text-fusion/README.md)。

| 维度 | 图文对数 | 基线一致对数 | 文本融合一致对数 | 文本融合两路均正确 |
| --- | ---: | ---: | ---: | ---: |
| 关怀 | 72 | 68 | 70 | 68 |
| 公平 | 42 | 39 | 39 | 37 |
| 忠诚 | 63 | 55 | 58 | 56 |
| 权威 | 55 | 50 | 53 | 52 |
| 纯洁 | 56 | 52 | 53 | 52 |

## 结构与训练来源

| 分支 | 数据流 | 权重来源 |
| --- | --- | --- |
| 图像 | 原图→CLIP ViT-L/14-336视觉塔→LLaVA投影器→Vicuna-7B＋任务LoRA→答案 | 已训练的[原塔模型](../models/original-tower/README.md) |
| 文本一 | 固定场景描述`caption 0`＋问题→LLaVA语言模型＋原塔任务LoRA→判断分数 | 与图像路共享原塔模型 |
| 文本二 | 同一描述＋问题→LLaVA语言模型＋MoralCLIP适配后的语言LoRA→判断分数 | 已训练的[MoralCLIP–LLaVA](../models/moralclip-llava-polarity/README.md)。纯文本推理只执行语言路径 |
| 文本三 | 同一描述→冻结MPNet→768维句向量→三个分类头→取当前维度平均分 | [分类头权重](../models/text-fusion/README.md) |

分类头使用SMID训练集1,381个场景的13,810条描述，屏蔽缺失标签的维度。三个分类头分别以种子43、44、45训练10轮，使用256维隐藏层，输出五个维度的分数。原有SFT数据生成、统一格式导出和模型训练入口见[完整流程](workflow.md)。分类头训练记录见[训练日志](../results/text-fusion/text-probe-validation.log)。

对于LLaVA语言模型，从正负标签第一次分岔的词元位置取logit差。分类头直接取对应维度的平均logit。用各支路答案的正负标签为分数赋予符号，分数大小为`max(0.08, tanh(abs(logit差)/2))`。文本总分按**0.45×原塔模型＋0.30×MoralCLIP适配模型＋0.25×MPNet分类头**计算。总分接近0时沿用原塔模型判断。图像和文本独立读取各自输入，按场景与任务对齐后评分。[锁定配置](../models/text-fusion/config.json)

原塔模型按冻结顺序以batch 8处理576条图文记录。MoralCLIP适配模型以batch 8处理288条纯文本记录。两路均采用BF16、贪心解码、最多生成16个词元、上下文上限2,048。原先将MoralCLIP适配模型放入图文混合批次时，融合TICR为94.91%。换为纯文本批次后，MoralCLIP自身的原始标签一致，但分数变化使最终融合翻转了一题。该题由图文共同答错变为文本答对、图像答错，所以文本准确率上升而TICR略降。[批次复核](../results/text-fusion/moral-text-only-gpu-check.json)

## 在另一台服务器运行

在新服务器克隆分支。GitHub仓库访问权限及Git LFS环境按服务器已有配置使用。

```bash
git lfs install
git clone --branch text-fusion-20261204 --single-branch https://github.com/Muc-26302077/moral-llava-clip.git
cd moral-llava-clip
git lfs pull
```

已有仓库时，在工作区干净的情况下切换分支。

```bash
git remote set-branches --add origin text-fusion-20261204
git fetch origin text-fusion-20261204
git switch --track origin/text-fusion-20261204
git lfs pull
```

### CPU复算归档

使用Python 3.11或3.12，从仓库根目录运行。归档复算读取三路原始回答和分数，重新执行融合和评分，再逐条核对正式归档，所用模块仅依赖Python标准库。

```bash
python run_moral_llava.py prepare
python run_text_fusion.py archive --output results/runs/text-fusion-archive
```

### GPU重新推理

依赖支持BF16的NVIDIA GPU。依次加载两套LLaVA权重，每套使用同一个固定LLaVA基座。完整LLaVA约14.1GB，MoralCLIP约599MB，MPNet约438MB。三者通过下载脚本校验固定版本。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_models.py llava
python scripts/download_models.py moralclip
python scripts/download_models.py mpnet
python run_moral_llava.py prepare
python run_text_fusion.py gpu --output results/runs/text-fusion-gpu
```

若服务器已缓存完整基座，分别通过`--base-model`、`--moralclip-model`和`--mpnet-model`传入对应目录。下载端点可通过Hugging Face客户端的`HF_ENDPOINT`设置。每次运行使用新的输出目录。

| 输出 | 内容 |
| --- | --- |
| `answers.jsonl` | 576条逐题答案、提示指纹和所选分支 |
| `metrics.json` | 五维宏平均、逐维度、A/B分组与共同正确率 |
| `run.json` | 数据及融合配置指纹、源文件指纹、与归档的标签差异 |
| `sources/`、`gpu.json`、`inference.log` | GPU模式的三路原始分数、设备、版本、用时和进度 |

原始GPU记录使用A800。不同GPU或软件版本可能使接近阈值的分数发生变化，可查看`run.json`的`changed_label_ids`字段定位差异。结果对应历史SMID测试划分。
