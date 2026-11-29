# 学习路线与进度

这里记录我对 [datawhalechina/agentic-rl-lab](https://datawhalechina.github.io/agentic-rl-lab/) 的学习进度。
**已读**的章节链到本地笔记，**未读**的链到上游原文——点开就能对照着看。

> **课程资料**：[Agentic RL Lab](https://datawhalechina.github.io/agentic-rl-lab/)（Datawhale，Apache-2.0）·
> [源码仓库](https://github.com/datawhalechina/agentic-rl-lab)
>
> **我的笔记**：源码 [biociao/agentic-rl-lab · study 分支](https://github.com/biociao/agentic-rl-lab/tree/study/study/notes) ·
> 在线阅读 [biociao.github.io/agentic-rl-lab](https://biociao.github.io/agentic-rl-lab/) ·
> 博客镜像 [biochao.cc · Agentic-RL 专栏](https://biochao.cc/categories/Agentic-RL/) ·
> 许可证 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)

## 进度

| # | 章节 | 笔记 / 原文 | 状态 |
| --- | --- | --- | --- |
| 00 | 环境配置与基础概念 | [笔记](./00-getting-started.md) · [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/getting-started/) | ✅ 已读 |
| 01 | Loss Functions | [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/loss-functions/) | ⏳ 待读（读 GRPO 前必读） |
| 02 | GRPO | [笔记](./02-grpo.md) · [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/grpo/) | ✅ 已读 |
| 03 | Vision GRPO | [笔记](./03-vision-grpo.md) · [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/vision-grpo/) | ✅ 已读 |
| 04 | PyTrio-Jev | [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/pytrio-jev/) | ⏳ |
| 05 | General OPD | [笔记](./05-general-opd.md) · [实战](./05b-general-opd-training.md) · [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/) | ✅ 已读（含十步实测 + 30 步对照） |
| 06 | Medical OPD | [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/medical-opd/) | ⏳ |
| 07 | DAPO | [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/dapo/) | ⏳ |
| 08 | GSPO | [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/gspo/) | ⏳ |
| 09 | OPSD | [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/opsd/) | ⏳ |
| 10 | AgentOPSD | [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/agentopsd/) | ⏳ |
| 11 | Search-R1 | [笔记](./11-search-r1.md) · [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/search-r1/) | ✅ 选读（含本地验证） |
| 12 | ReTool | [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/retool/) | ⏳ |
| 13 | ALFWorld | [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/alfworld/) | ⏳ |
| 14 | TEMPO | [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/tempo/) | ⏳ |
| 15 | Spec-o3 | [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/spec-o3/) | ⏳ |
| 16 | Tournament-GRPO | [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/tournament-grpo/) | ⏳ |

## 组队学习任务

章节进度之外，组队学习按「任务」发作业，任务与章节大体一一对应：

| 任务 | 内容 | 笔记 | 状态 |
| --- | --- | --- | --- |
| Task01 | 环境配置与基础概念（装环境 + 概念表） | [00 章](./00-getting-started.md) | ✅ 已读 |
| Task02 | GRPO：在 GSM8K 上走通采样、奖励与更新，再比较三种损失的训练行为 | [02 章](./02-grpo.md) | ✅ 已读（含三组实测） |
| Task03 | Vision GRPO：图文 prompt 拼装、组内 rollout、boxed 规则奖励与 +16pp 拆账 | [03 章](./03-vision-grpo.md) | ✅ 已读（含本地验证） |
| Task04 | General OPD：学生采样、老师打分与 reverse KL 最小闭环 | [05 章](./05-general-opd.md) | ✅ 已读（含十步实测） |
| Task05 | General OPD 训练实战与对比分析：评测闭环、β / staleness / teacher 三组对照 | [05b 章](./05b-general-opd-training.md) | ✅ 已完成（含 30 步对照） |
| Task06 | 学习复盘与总结 / Search-R1 拓展（选修） | [阶段复盘](./review-01.md) · [11 章](./11-search-r1.md) | ✅ 复盘 + ✅ 选读 |

