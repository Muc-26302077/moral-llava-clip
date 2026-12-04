# SMID文本融合归档

纯文本批次GPU试验的宏平均TICR为**94.63%**，图像准确率93.95%，文本准确率94.95%，图文共同正确率91.77%。评测含87个场景、288对图文判断和576条答案。结构和运行方式见[文本融合说明](../../docs/text-fusion.md)。

| 证据 | 内容 |
| --- | --- |
| [逐条回答](answers.jsonl)及[完整指标](metrics.json) | 正式发布的纯文本批次GPU结果 |
| [原塔同次基线指标](native-baseline-test.metrics.json) | 与文本融合使用同一批图像结果的基线 |
| [原塔模型](sources/native-test-center.jsonl)、[MoralCLIP适配模型](sources/moral-text-only-gpu-test.jsonl)、[MPNet分类头](sources/probe-test-center.jsonl) | CPU独立复算所用的三路分数 |
| [验证集选择](selection.json)、[文本支路核验](text-only-verification.json)、[纯文本GPU差异](moral-text-only-gpu-check.json) | 权重选择与94.91%混合批次到94.63%纯文本批次的差异证据 |
| [历史对照汇总](test-summary.json)、[GPU日志](simplification-gpu.log)、[分类头训练日志](text-probe-validation.log) | 历史对照结果与运行记录 |
