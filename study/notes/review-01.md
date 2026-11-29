# 阶段复盘 01 · 四次实验之后：同一套骨架，四种监督信号

> **Datawhale 组队学习 Task06** · 2026-11-29  
> **复盘范围**：[00 环境](./00-getting-started.md) · [02 GRPO](./02-grpo.md) · [03 Vision GRPO](./03-vision-grpo.md) · [05 General OPD](./05-general-opd.md) · 选读 [11 Search-R1](./11-search-r1.md)  
> **我的笔记**：[源码](https://github.com/biociao/agentic-rl-lab/blob/study/study/notes/review-01.md) · [在线阅读](https://biociao.github.io/agentic-rl-lab/notes/review-01) · [博客镜像](https://biochao.cc/agentic-rl/review-01/)

这两周我跑了三个任务的训练：GRPO 的三组损失对照、Vision GRPO 的十步、General OPD 的十步；Search-R1 是选读，只做了本地验证。如果只看章节标题，它们是四个算法；把代码摊开之后，它们更像同一个循环换了四次零件。

一句话结论：

> 所有实验都在围绕同一件事：**用当前策略采样，拿一个比较器给样本排序，把排序变成 token 级梯度**。
> 实验改变的只有两处——谁给分，以及哪些 token 参与 loss。

本次回顾主要想讲三个问题：哪些东西是共通的、哪些坑是重复踩的、下一次拿到一个新算法时应该先看什么。

## 一、四次实验放在一张表里

![四次实验的共同骨架：采样、打分、优势、Datum、更新五个阶段相同；GRPO、OPD、Search-R1 只在打分器和 mask 落点上不同。](./assets/review-01/01-shared-skeleton.svg)

*图 1 · 五个阶段是骨架；“谁给分”和“哪些 token 参与 loss”是每次要重新回答的两个问题。*

| | 02 GRPO | 03 Vision GRPO | 05 General OPD | 11 Search-R1（教程） |
| --- | --- | --- | --- | --- |
| 轨迹 | 单轮 completion | 单轮 completion + 图 | 单轮 completion | 多轮 assistant + tool |
| 谁给分 | 规则 0/1 | 规则 0/1（只认 `\boxed`） | teacher 逐 token logprob | 最终答案 1 / 0 / −0.1 |
| 基线 | 组内平均 reward | 组内平均 reward | teacher 本身，无组内基线 | 组内平均 reward |
| mask | prompt 0，completion A | 图像 + prompt 0，completion A | prompt 0，completion −β(s−t) | system/user/tool 0，assistant A |
| 主要失败 | 全对/全错退化 | 格式门槛、截断 | 截断、tokenizer、teacher 不可靠 | 搜索环境、退化组、格式 |

前三列是我的实测，最后一列是教程的 30 步记录；两者放在一起只比较结构，不比较绝对分数。

这张表里最容易被低估的是最后一行。四个实验的“算法”都能用几十行写完，但真正决定一次训练有没有学到东西的，往往是失败模式：题目太简单导致整组同分、`max_tokens` 太小导致没有 EOS、teacher 与 student 的 tokenizer 不兼容、搜索 API 超时让整组轨迹一起失败。它们不在公式里，却直接决定梯度是不是零。

## 二、五个不变量

### 2.1 训练循环不变，奖励是一个插槽

四份代码的骨架都可以写成：

```text
① 用当前权重采样一批轨迹（保存 old logprob）
② 给每条轨迹打分
③ 减去基线，得到 advantage
④ 把 token / target / old logprob / advantage 对齐成 Datum
⑤ forward_backward + optim_step，再刷新 sampler
```

PyTRIO 把这套骨架拆成 `Datum`、`forward_backward`、`optim_step` 和 sampler 四个对象；算法研究只需要换 ② 和 ④。GRPO 换的是“规则奖励 + 组内均值”，OPD 换的是“teacher logprob + reverse KL”，Search-R1 换的是“最终答案 + 组内均值 + observation mask”。①③⑤ 基本没动。

这带来一个很实用的读代码顺序：**先找 reward 函数，再找 advantage 在哪一行算，最后找哪些 token 的 advantage 被清零。** 这三个位置确定之后，剩下的训练循环大概率是样板代码。

### 2.2 优势是相对量，没有比较就没有梯度

GRPO 的组内均值、Search-R1 的组内均值、OPD 的 teacher，本质上都是“参照线”。奖励的绝对值不重要，**相对于参照线高多少**才产生梯度。

这也解释了三个看起来无关的现象：

- 02 章：四条回答全对（1,1,1,1）和全错（0,0,0,0）的 advantage 全是 0。全对和全错在算法眼里是同一件事。
- 03 章：十步里 step 4 的 `reward`、`format_rate`、`degenerate_fraction` 同时等于 1.0。8 题 64 条全部答对，每个组内部同分，`datums=0`，这一步不产生任何梯度，但 rollout 的费用照付。
- 11 章：如果 8 条轨迹全是 `−0.1`（都没写出合法 `Answer:`），组均值也是 `−0.1`，advantage 仍然全为 0。格式惩罚本身不能把模型从“完全不会写格式”里拉出来。

所以 `degenerate_fraction` / `degenerate_group_rate` 不是一个“顺手记录”的指标，它直接告诉你**这一批昂贵的 rollout 里有多少比例白采了**。题目太简单（全对）和太难（全错）都会退化；适中的退化率才说明题目落在模型当前能力的边缘。

### 2.3 mask 是第二套奖励

reward 决定“往哪个方向推”，mask 决定“梯度落在哪些 token 上”。两者独立，任何一个错了，另一个都救不回来。

四次实验里出现过四种 mask：

| 实验 | 清零的 token | 拿到 advantage 的 token |
| --- | --- | --- |
| GRPO | prompt | completion |
| Vision GRPO | 图像 token + prompt | completion |
| OPD | prompt | completion（每个 token 一个 −β(s−t)） |
| Search-R1 | system / user / tool observation | assistant 的 tool call 与 final answer |

对齐错误往往不报错，只会静默学错。05 章里 `prompt_loss_len` 写成 P 而不是 P−1，四个数组就会差一位；11 章里如果下一轮 prompt 不是上一轮的前缀扩展，token 和 old logprob 就会错位。Search-R1 的 `build_datum` 甚至专门写了一行检查：

```python
elif turn.prompt_tokens[: len(full_tokens)] == full_tokens:
    delta_observation = turn.prompt_tokens[len(full_tokens) :]
else:
    raise ValueError("...不是已有轨迹的前缀扩展，无法安全对齐采样 logprob")
```

这行检查比多跑十步更有价值：它把“静默错位”变成了“立刻报错”。

### 2.4 reward 设计是接口设计

03 章和 11 章都选择了“格式是硬门槛”：

- Vision GRPO：写不出 `\boxed{A-D}` 就是 0 分，哪怕推理过程完全正确。
- Search-R1：没有恰好一行 `Answer:` 就是 −0.1，比“格式合法但答错”的 0.0 还低。

这不是为了惩罚格式本身，而是让 reward 和任务指标同构：**格式不合法时，答案对不对根本无法判定**。代价是训练早期大量 rollout 被浪费——模型还没学会收尾时，八条回答可能都没有合法格式，整组退化。

反过来，一旦给中间步骤加奖励，就要面对 reward hacking。Search-R1 的 readme 明确不给“搜索了几次”奖励，也不给 query 关键词命中奖励：奖励搜索次数，模型可能学会不停搜索；奖励关键词，模型可能只优化 query 的表面形式。这个取舍很清楚：

> 你奖励什么，模型就学什么；你没奖励的，模型不会自己学。

但“只奖励结果”也有代价：信号稀疏，且完全依赖组内有没有差异。所以 reward 设计和题目难度、group size、评测口径是一起决定的，不能单独调。

### 2.5 环境和评测是实验的一部分

这两周踩过的坑，至少一半不在算法里：

- 02 章：`hf-mirror.com` 把下载请求跳回 huggingface.co，新版下载库判定失败；覆盖 `HF_ENDPOINT` 才好。
- 05 章：十步的 completion 全部顶到 512 token，根本没有 EOS，teacher 也就没有机会在 EOS 上给学生信号；KL 曲线在 0.10–0.16 之间抖，看不出趋势。
- 03 章：`format_rate` 会被 `max_tokens` 影响，不是纯粹的能力指标；格式率必须和平均输出长度、截断率一起看。
- 11 章：搜索 API 的成功率、429、超时都会影响轨迹和 reward；如果整组轨迹因为环境错误一起失败，这一组就没有有效梯度。

RL 实验的方差至少来自三处：策略在变、题目在换、环境在抖。只报告一条 reward 曲线，等于把三者混在一起。**训练曲线说明训练在动；任务结论必须回到固定评测集。**

## 三、成绩单：四次实测能说明什么

| 实验 | 规模 | 观察到的 | 能说明 | 不能说明 |
| --- | --- | --- | --- | --- |
| 02 GRPO | 10 步 × 4 题 × 8 条 × 512 token，三组损失 | 三种损失在比值冲高时的梯度行为不同 | 裁剪位置确实改变了更新 | 哪个损失收敛更好 |
| 03 Vision GRPO | 10 步 × 8 题 × 8 条 × 1,024 token | step 4 三项同时到 1.0；条件准确率约 98% | 瓶颈在格式而不是几何 | 模型是否真的用了图、100 步能否到 87% |
| 05 General OPD | 10 步 × 4 题 × 4 条 × 512 token | reverse KL 0.104–0.163，均值 0.129；completion 全部截断 | 学生采样 → 老师打分 → 更新这条链路通了 | KL 是否下降、正确率是否提高 |
| 11 Search-R1 | 30 步 × 8 题 × 8 条；固定 70 题评测 | Macro EM 40.00% → 42.86%，Format 82.86% → 91.43% | 搜索行为变了，这批题上答对更多 | 稳定提升、跨数据集泛化 |

前三次都只跑到 10 步，本来就不该拿来谈趋势。Search-R1 的 30 步 + 70 题看起来更像“结果”，但把数字拆开之后，边界仍然很清楚：

- 70 题里答对从 28 题变成 30 题，净增 2 题；Format 从 58 题变成 64 题，净增 6 题。
- 7 个 benchmark 各 10 题，**每道题在该 benchmark 内就是 10pp**；Macro EM 对 7 项等权，**每道题对总分是 1/70 ≈ 1.43pp**。
- 分项看并不是全面上涨：2Wiki 50% → 40%，Bamboogle 70% → 60%，HotpotQA 持平，NQ 20% → 30%，PopQA 10% → 30%，TriviaQA 50% → 60%。净增 2 题，但至少 6 道题发生了翻转（4 道变对、2 道变错）。
- 按两独立比例的近似 95% 区间，40.00% 与 42.86% 的差异约为 **[−13pp, +19pp]**；这个区间跨过 0。旧 DeepSeek Evidence 的 20 步（44.29% → 50.00%，31 → 35 题）同样只有 4 题变化，区间也跨过 0。

这不是说结果没用。它说明的是：**在这批题上，Step 30 比 Base 好；仅凭一次训练、70 道题，还不能说这个方法稳定更好。** 要把它变成结论，至少需要更大的评测集、多个随机种子，以及同一批题上的配对比较（McNemar），而不是两条独立比例。

## 四、我踩过的坑

| 现象 | 真正的原因 | 下次怎么做 |
| --- | --- | --- |
| GSM8K 下载失败 | HF 镜像跳转，落地地址与配置不一致 | 先试 `HF_ENDPOINT=https://huggingface.co`，数据很小 |
| OPD 十步 KL 不降 | 512 token 全部截断，没有 EOS；单 seed、10 步 | 先统计 `stop_reason`，把 `max_tokens` 设在自然长度 p90 以上 |
| Vision 的 reward 几乎跟着 format_rate 走 | `reward` 同时包含格式与答案，两个量被混在一起 | 看条件准确率 `reward / format_rate`，把格式和答对拆开 |
| 十步曲线“看起来有趋势” | Vision 的单点刻度是 1/64、退化率刻度是 1/8，10 步样本太小 | 至少 20–30 步，固定评测集，别在刻度内解读 |
| Search-R1 某组全错 | 可能不是策略差，而是搜索 API 超时/429 | 先看 `search/error_rate`、`success_rate`，再看 reward |
| 数组长度差一位 | prompt 占位写成 P 而不是 P−1，或 observation 增量算错 | 用 `build_datum` 自带检查；本地先跑一个 toy 轨迹 |

这些坑有一个共同点：**它们都不在公式里，但都会让公式失效。** 所以“先跑通、再看曲线”不够，还要在跑之前把形状、mask、环境三件事检查一遍。

## 五、如果重来一次：一个两天的实验协议

Task06 给了两天。如果重新安排，我会把它压成下面这条流水线，而不是“先跑起来再说”：

| 阶段 | 做什么 | 通过标准 |
| --- | --- | --- |
| ① 读代码 | 找 reward、advantage、mask 三个位置；写下每个数组的形状 | 能画出“哪段 token 拿哪个 A” |
| ② 本地验证 | toy 数据跑 reward / advantage / Datum 对齐；不调用训练服务 | 长度、mask、退化组都能对上 |
| ③ 1 步 smoke | 真实模型、最小 batch；看 `datums`、`loss`、`completion` 长度 | 链路通，且至少有一个非零 advantage |
| ④ 10–30 步 | 只看信号健康：退化率、长度、格式、环境成功率 | 不是“reward 涨了”，而是“信号没坏” |
| ⑤ 固定评测 | Base 与 checkpoint 同口径；配对题目；报告区间 | 能说清“在哪些题上变好/变差” |
| ⑥ 写边界 | 记录规模、seed、评测集、成本、没做到的事 | 结论旁边能看到限制条件 |

对应到检查清单：

```text
[ ] 轨迹确实来自当前 sampler，不是旧 checkpoint
[ ] old logprob 来自采样时，不是更新后重算
[ ] A=0 的 token 是 prompt / 图像 / observation，不是模型动作
[ ] 四个数组等长，右移只做一次
[ ] 退化组比例可见，且不是 100%
[ ] completion 长度、格式率、环境成功率一起看
[ ] 固定评测集 + 同口径 + 配对比较
[ ] 至少两个 seed，或者报告置信区间
```

这份清单里，前四条是“对不对”，后四条是“算不算数”。大部分时间应该花在前四条，因为后四条只有在算法正确的前提下才有意义。

### 5.1 学习方式上的复盘

做得比较好的三件事：

- **先写 toy，再跑真训练**。GRPO 的组内优势、OPD 的 KL 符号、Search-R1 的 mask，都是先在本地用固定数据跑一遍，确认公式和形状，再去花额度。toy 脚本不能证明方法有效，但能很快排除“我理解错了”。
- **把“跑通”和“学到”分开**。1 步 smoke 只证明链路通；10 步只证明信号在动；只有固定评测集能回答“有没有变好”。这三个问题不能用同一条曲线回答。
- **笔记里保留数字和边界**。`0.104–0.163`、`28/70`、`58/70` 这些数字比“效果不错”有用；它们让下一次能判断是复现失败，还是正常波动。

做得不够好的一件事：**太容易被曲线带着走**。十步里某一步 reward 高一点，就会想解释它；但单点刻度可能只是 1/64，题目也换了一批。现在我会先问“这个差异有几个刻度”，再决定要不要解释。

## 六、还没解决的问题

- **中间步骤的信用分配**：Search-R1 只奖励最终答案，搜索 query 的好坏完全靠组内相对优势“回溯”。如果一条轨迹搜了 4 次，哪一次搜索真正决定了答对？现在没有归因工具，只能看整体。
- **过程奖励的验证**：不给中间奖励是为了避免 reward hacking；但如果要给，怎么验证 query 的质量？用检索到的证据是否包含答案，还是用下游 LLM 判断？两种都需要额外的 verifier，成本与误差都会进来。
- **环境成本**：Search-R1 的搜索 API 按次计费，OPD 的 teacher 按 token 计费，GRPO 的 rollout 按 token 计费。三种成本结构对应三种最优 batch 配置，我还没有做过系统的成本对照。
- **多轮长度与截断**：多轮轨迹的 `max_trajectory_tokens` 会同时限制搜索次数、证据长度和回答长度；三者怎么分配，目前只有经验值。
- **评测的统计功效**：70 题、单 seed、每个 benchmark 10 题，能发现“行为变了”，很难发现“稳定提升”。下一步要把评测集扩大，并做配对检验。

## 七、下一站

按“它补上了前面哪个缺口”来排，而不是按章节顺序：

| 章节 | 补什么缺口 | 和已读内容的关系 |
| --- | --- | --- |
| DAPO | 动态采样、clip-higher，处理退化组 | 直接回应 02/03 的 `degenerate_fraction` |
| GSPO | 序列级重要性比，长轨迹更稳 | 回应 Search-R1 的多轮长轨迹 |
| OPSD | 自蒸馏，不需要外部 teacher | 回应 OPD 的 teacher 成本与可靠性 |
| AgentOPSD | 多轮 agent + OPD | 把 05 和 11 接在一起 |
| ReTool / ALFWorld | 另一种工具环境与状态 | 回应 Search-R1 的“环境是变量” |

Search-R1 的详细拆解在 [11 章](./11-search-r1.md)：group rollout 为什么是一棵树、observation 为什么不能进 loss、+2.86pp 应该怎么读。它也是这篇复盘里“只奖励最终答案”的完整例子。

## 八、引用

- **教程**：[Agentic RL Lab](https://datawhalechina.github.io/agentic-rl-lab/)（Datawhale，Apache-2.0）
- **已读章节**：[00 环境](./00-getting-started.md) · [02 GRPO](./02-grpo.md) · [03 Vision GRPO](./03-vision-grpo.md) · [05 General OPD](./05-general-opd.md)
- **选读章节**：[11 Search-R1](./11-search-r1.md) · [原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/search-r1/)
- **训练服务**：[PyTRIO](https://pytrio.cn/) · [SwanLab](https://swanlab.cn/)
- **论文**：[DeepSeekMath（GRPO）](https://arxiv.org/abs/2402.03300) · [GKD](https://arxiv.org/abs/2306.13649) · [MiniLLM](https://arxiv.org/abs/2306.08543) · [Search-R1](https://arxiv.org/abs/2503.09516)
- **验证脚本**：`study/scripts/grpo/` · `study/scripts/vision-grpo/` · `study/scripts/general-opd/` · `study/scripts/search-r1/`

本笔记与示意图采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)。
