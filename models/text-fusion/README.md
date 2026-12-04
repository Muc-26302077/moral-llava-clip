# 文本融合模型文件

| 文件 | 用途 |
| --- | --- |
| `config.json` | 固定融合权重、分数校准参数及数据与检查点SHA-256 |
| `text-probe-43.safetensors`、`text-probe-44.safetensors`、`text-probe-45.safetensors` | 三个文本分类头，Git LFS下载后加载 |

LLaVA两路使用[原视觉塔任务LoRA](../original-tower/README.md)和[MoralCLIP适配LoRA](../moralclip-llava-polarity/README.md)。分类头依赖固定版本的MPNet；各文件指纹见[公开模型来源](../sources.json)。结构、基座下载和复现命令见[文本融合说明](../../docs/text-fusion.md)。
