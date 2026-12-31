# Name That LLM 公开方案索引

2026 年 12 月 31 日从 Kaggle 拉取 Notebook 原始源码和版本元数据。每个版本目录里的 `kaggle-metadata.json` 保存比赛数据、外部数据集、模型及其他 Notebook 输入。元数据中的部分数据集引用只有名称，复现时应核对 Kaggle 实际挂载的版本。

| 作者和版本 | 本地源码 | 用途 |
| --- | --- | --- |
| Dennis · v9 | [ATLAS Pair Decisions](dennis6886/name-that-llm-atlas-pair-decisions/v9/name-that-llm-atlas-pair-decisions.ipynb) | 公开榜 0.785 的对照方案，在类别分布校正后增加 Kimi 成对复核 |
| Harshita Kumari · v1 | [Equal Class Balance](harshitakumari256/ntl-equal-class-balance-0-783/v1/ntl-equal-class-balance-0-783.ipynb) | 作者记录的公开榜 0.783，用来对照类别分布校正 |
| Harshita Kumari · v2 | [Equal Class Balance 更新版](harshitakumari256/ntl-equal-class-balance-0-783/v2/ntl-equal-class-balance-0-783.ipynb) | 下载时的公开最新版 |
| mizeroluckygall · v23 | [Class Balance + Paired Kimi Review](mizeroluckygall/ntl-class-balance-paired-kimi-review/v23/ntl-class-balance-paired-kimi-review.ipynb) | 类别分布校正与 Kimi 成对复核的变体 |
| areebbb · v47 | [Six Replies, Four Readers](areebbb/0-785-six-replies-four-readers/v47/0-785-six-replies-four-readers.ipynb) | 多模型投票与复核，文档记录作者此前最好分为 0.785 |
| ozertuu · v80 | [Dual-Embedding LoRA + Qwen3.8-27B](ozertuu/llm-dual-embedding-lora-qwen3-8-27b-gsq/v80/llm-dual-embedding-lora-qwen3-8-27b-gsq.ipynb) | 封装并对照依赖方案的预测变化，挂载 Dennis Notebook |
| aikhmelnytskyy · v78 | [Supervised Tiebreak](aikhmelnytskyy/0-783-supervised-tiebreak-lora24-cl5-nohouse-lazy/v78/0-783-supervised-tiebreak-lora24-cl5-nohouse-lazy.ipynb) | 在共享管线上加入监督训练的判别模块 |
| Gatewood · v4 | [Paired Kimi Exact Lab](gatewood/how-to-hit-0-785-ntl-paired-kimi-review-exact-lab/v4/how-to-hit-0-785-ntl-paired-kimi-review-exact-lab.ipynb) | 记录从 0.780、0.783 到 0.785 的配置差异和出处 |

0.783 和 0.785 是原作者记录或公开榜分数。已核对下载文件和输入清单，尚无本工作区的云端复跑成绩。 [Harshita v1](https://www.kaggle.com/code/harshitakumari256/ntl-equal-class-balance-0-783?scriptVersionId=389446806) · [Dennis v9](https://www.kaggle.com/code/dennis6886/name-that-llm-atlas-pair-decisions?scriptVersionId=389783524) · [Gatewood 对照记录](https://www.kaggle.com/code/gatewood/how-to-hit-0-785-ntl-paired-kimi-review-exact-lab)

## 数据和算力

- 官方训练、示例测试和提交样例在 `../data`。本地 CPU 基线用官方 2,699 条训练样本完成了按 `prompt_id` 的五折验证，用时 39.3 秒，balanced accuracy 为 0.3000。 [官方数据页](https://www.kaggle.com/competitions/name-that-llm/data)
- Dennis v9 的清单含 23 个外部数据集、22 个模型条目和 1 个其他 Notebook 输入，模型条目包含权重分片。复现时在 Kaggle 挂载这些资源，D 盘保留源码和清单即可。 [Dennis v9 输入](https://www.kaggle.com/code/dennis6886/name-that-llm-atlas-pair-decisions/input)
- 公开 Open Pool 可以用于自己的训练实验。目录标注 CC BY-SA 4.0。可先抽取按模型和来源平衡的小样本，去除和官方训练数据相同或高度相似的样本，再在同一组按 prompt 划分的验证集上测增益。 [Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) · [讨论区的重复样本检查](https://www.kaggle.com/competitions/name-that-llm/discussion/751941)

## 12 月 31 日公开榜快照

Kaggle 官方公开榜导出有 12,331 支有分数的队伍，按前 5% 计算，第 616 名的分数是 0.785。该分数有 861 支队伍并列。最终名次由私榜决定。 [官方排行榜](https://www.kaggle.com/competitions/name-that-llm/leaderboard) · [奖牌规则](https://www.kaggle.com/progression/competitions)
