# 11 · Search-R1：只奖励最终答案，模型怎么学会搜索

> **Datawhale 组队学习 Task06 选读** · 2026-11-29  
> **课程资料**：[Search-R1 原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/search-r1/) · [Search-R1 论文](https://arxiv.org/abs/2503.09516) · [DeepSeek Search API](https://api-docs.deepseek.com/zh-cn/guides/search/)  
> **我的笔记**：[源码](https://github.com/biociao/agentic-rl-lab/blob/study/study/notes/11-search-r1.md) · [在线阅读](https://biociao.github.io/agentic-rl-lab/notes/11-search-r1) · [博客镜像](https://biochao.cc/agentic-rl/11-search-r1/)

> **这一章我没有跑真实训练。** DeepSeek Search 需要 API Key，PyTRIO 训练需要额度；我先把不花钱的部分做完——用**真实的** `rollout.py`、`reward.py`、`train.py` 驱动 toy 数据，验证多轮状态机、三档 reward、组内 advantage 和 observation mask。文中的 30 步 / 70 题数字来自教程的实测记录，用来讨论“结果怎么读”，不是我的训练结果。

Search-R1 把检索从固定步骤变成轨迹中的动作：模型自己决定何时搜、搜什么、何时停。它最反直觉的地方是中间没有任何奖励，只有最终答案的 1/0/−0.1。

一句话概括：

> Search-R1 的核心不是“接一个搜索引擎”，而是三件事：**只奖励最终答案、同题多条轨迹算相对优势、tool observation 不进 loss**。

## 一、从 RAG 到 Search-R1：检索从步骤变成动作

传统 RAG 是固定流水线：

```text
问题 → 检索一次 → 把结果塞进 prompt → 模型回答
```

对简单事实题够用，但多跳问题往往需要多轮。比如“《小王子》的作者出生在哪个国家？”：

```text
搜 The Little Prince author        → Antoine de Saint-Exupéry
搜 Antoine de Saint-Exupéry 出生地 → France
答 France
```

真正难的不是“能搜到”，而是让模型自己决定：

- 当前信息够不够？
- 下一条 query 写什么？
- 搜索结果里哪个实体是下一跳？
- 继续搜，还是停下来回答？

如果这些决策只写在 prompt 里，模型是在推理时临时照说明书操作。Search-R1 的做法是：**把 `search(query)` 变成轨迹里的一个动作，用最终答案的 reward 训练策略**。搜索引擎、embedding、索引都是固定环境；只有模型的 LoRA 权重在学。

原版 Search-R1 建在 veRL 上，默认下载 Wikipedia corpus + E5 索引，解压后约 160 GB，检索服务还要约 180 GB 内存。教程把这一层换成了在线搜索：

```text
原论文：  本地 Wikipedia corpus + E5 retriever
教程实现：DeepSeek 官方 Search API（默认，Top 3 snippet）
          或 Wikipedia Action API（免密钥）
```

算法只要求存在一个接口：

```text
search(query) → observations
```

只要模型仍然自己生成 query、读 observation、决定继续搜还是回答，最后拿最终答案的 reward，核心闭环就没有变。换检索后端改变的是证据范围和成本，不是算法。

| 搜索后端 | 返回 | 并发 | 超时 | 成本 |
| --- | --- | ---: | ---: | --- |
| DeepSeek 官方 Search API | Top 3 网页短摘要、标题、来源、URL | 16 | 60 s | 每千次有效请求 5 元 |
| Wikipedia Action API | Top 3 英文词条正文片段、URL | 3 | 15 s | 免费 |

## 二、一条轨迹是怎么长出来的

### 2.1 工具协议：不猜 stop word，让模型生成结构化调用

搜索工具在 `protocol.py` 里声明成一个 function：

```python
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the web for evidence. Use a concise English query.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}
```

每一轮都用 Qwen3.5 自己的 chat template 注入工具：

```python
prompt_tokens = tokenizer.apply_chat_template(
    messages,
    tools=[SEARCH_TOOL],
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
)
```

模型生成结构化的 `<tool_call>`，`parse_assistant` 把它解析成 query；环境执行真实搜索后，以 `role="tool"` 把 observation 写回对话。协议是严格的：

- 一轮只能有一个 tool call，且 `</tool_call>` 后面不能有多余文本；
- 不能在同一轮里既调用工具又给最终答案；
- 工具调用格式不对，或者最后没有恰好一行 `Answer: ...`，reward 都是 −0.1。

### 2.2 共享根，搜索后分叉

这是多轮 Search-R1 实现里最容易被忽略的细节。

同一道题第一轮，8 条轨迹拥有完全相同的 prompt，因此可以一次采 8 个分支：

```python
sample_async(prompt=shared_prompt, num_samples=8)
```

但第一轮之后，8 条轨迹可能生成 8 个不同 query，拿到 8 份不同 observation：

```text
query_i 不同 → observation_i 不同 → 下一轮 prompt_i 不同
```

这时已经不能继续对一个 shared prompt 用 `num_samples=8`。代码必须把每条轨迹独立推进，用多个 `num_samples=1` 的请求并发执行。

![group rollout 是一棵树：第一轮 8 条轨迹共享 prompt，搜索后 query/observation 不同，第二轮起每条轨迹各用一个 num_samples=1 的请求；最后按同题组均值算 advantage。](./assets/11-search-r1/01-rollout-tree.svg)

*图 1 · 组只用于算 advantage，不用于生成；搜索之后，8 条轨迹已经是 8 个不同的上下文。*

一条轨迹内部严格串行：

```text
assistant generation → search(query) → tool observation → next assistant generation
```

不同轨迹之间才可以并发。这样既保留每条轨迹的因果顺序，又不会让 64 条轨迹完全串行等待。

### 2.3 本地验证：9 个请求，不是 16 个

`study/scripts/search-r1/02_rollout_fork.py` 用假的 tokenizer / sampler / 搜索客户端，直接调用真实的 `rollout_batch`。它让第一轮生成 8 个不同 query，第二轮从 observation 里读答案，参考答案只匹配 `q3`：

```bash
.venv/bin/python study/scripts/search-r1/02_rollout_fork.py
```

关键输出：

```text
请求  num_samples    prompt_tokens   已有 observation
0     8              852             否
1     1              1049            是
2     1              1051            是
...
8     1              1063            是

第一轮 8 条轨迹的 prompt 是否完全相同：True
第二轮 8 条轨迹的 prompt 是否两两不同：True
第二轮 prompt 长度：[1049, 1051, 1053, 1055, 1057, 1059, 1061, 1063]

轨迹    query        轮数  搜索  reward   advantage   final
3      q3            2     1     1.0      +0.875      Answer: q3
0      q0            2     1     0.0      -0.125      Answer: q0
```

8 条轨迹 × 2 轮 = 16 次 completion，但只发了 **9 个采样请求**：第一轮 1 个请求 × 8 samples，搜索后 8 个请求 × 1 sample。第一轮能合并，是因为它们共享同一个根；搜索之后它们已经是 8 个不同的上下文。

这段输出同时验证了三件事：

1. 第一轮确实用 `num_samples=8`，不是 8 个独立请求；
2. 分支用 `deepcopy` 各自持有 messages，第二轮 prompt 两两不同；
3. 组内 reward 只用于算 advantage，8 条轨迹不是 8 道题。

### 2.4 长度预算与截断

一次轨迹同时受四个上限约束：

| 参数 | 默认 | 作用 |
| --- | ---: | --- |
| `max_search_calls` | 4 | 最多搜几次 |
| `max_assistant_turns` | 6 | 最多生成几轮 assistant |
| `max_assistant_tokens` | 1,024 | 单轮 assistant 最多多少 token |
| `max_trajectory_tokens` | 8,192 | 整条轨迹（含 observation）最多多少 token |

工具返回的内容也要装进预算。`fit_tool_content` 的策略是：

1. 优先按完整条目装入，直到下一条装不下；
2. 如果第一条就超长，二分缩短正文，保留标题和来源，末尾加 `[truncated]`；
3. 如果怎么都装不下，直接结束这条轨迹。

最后一种情况很关键：轨迹结束时 `final_text` 可能是一个 tool call，而不是 `Answer: ...`，于是 reward 是 −0.1。**长证据、搜索次数、格式失败会互相耦合**，不是三个独立问题。

## 三、reward：只看最终答案，三档分数

### 3.1 三档 reward 与 Exact Match

`reward.py` 只做两件事：

```python
answer = extract_answer(text)
if answer is None:
    return RewardResult(-0.1, False, False, None)
exact_match = any(
    normalize_answer(answer) == normalize_answer(reference)
    for reference in references
)
return RewardResult(float(exact_match), True, exact_match, answer)
```

| 最终结果 | Reward |
| --- | ---: |
| 格式合法且答案正确 | `1.0` |
| 格式合法但答案错误 | `0.0` |
| 格式非法，或没有最终答案 | `-0.1` |

`extract_answer` 要求**恰好一行**非空 `Answer:`。多写一行、空答案、没有 `Answer:`，都是 −0.1。`normalize_answer` 会转小写、去掉标点、去掉英文冠词 `a/an/the`、合并空格，再整段比较。

`study/scripts/search-r1/01_reward_and_advantage.py` 直接调用这些真实函数，输出：

```text
输入（截断显示）                      抽出的答案        合法  匹配  reward
Answer: France                        France            是    是      1.0
Answer: france.                       france.           是    是      1.0
answer: The United States             The United States 是    是      1.0
Answer: U.S.                          U.S.              是    是      1.0
Answer: Paris                         Paris             是    否      0.0
The answer is France.                 —                 否    否     -0.1
Answer: France\nAnswer: France        —                 否    否     -0.1
Answer: France because it is ...      France because... 是    否      0.0
```

两个容易忽略的规则：

- **必须恰好一行**：模型如果先写 `Answer: France`，又在下面补一行 `Answer: France`，是格式非法，不是取最后一行。
- **精确匹配**：`France because ...` 不会因为包含 France 而得 1.0。答案必须是短答案。

### 3.2 为什么格式错误是 −0.1，而不是 0

如果格式错误也记 0.0，那么“格式合法但答错”和“格式非法”在 reward 上无法区分。−0.1 让模型有一个明确的方向：**先学会按格式交卷，再谈答对**。

但它不是万能的。`01_reward_and_advantage.py` 里有一组关键对照：

```text
四条全错但格式都合法：reward = [0.0, 0.0, 0.0, 0.0]   advantage 全 0
四条全是格式错误：    reward = [-0.1, -0.1, -0.1, -0.1] advantage 全 0
```

如果 8 条轨迹都没有写出合法 `Answer:`，组均值也是 −0.1，advantage 仍然全为 0。**负 reward 本身不产生学习信号；只有组内相对差异才产生。** 格式分能把“合法但错”和“非法”区分开，但不能把模型从“完全不会写格式”里拉出来。实际能起作用，是因为 base model 在评测集上已经有 82.86% 的格式合规率，组里通常至少有一条合法轨迹。

### 3.3 组内 advantage：一次具体算术

每道题采 8 条轨迹，得到 8 个最终 reward：

```text
A_i = r_i − (1/8) Σ_j r_j
```

例如某一组：

```text
reward = [1.0, 0.0, 0.0, -0.1, 1.0, 0.0, 0.0, -0.1]
组均值 = 0.225

1.0  → +0.775
0.0  → -0.225
-0.1 → -0.325
```

同一道题里，相对更好的轨迹被提高概率，相对更差的被压低。注意 −0.1 的轨迹比 0.0 的轨迹多压 0.1：格式错误在“答错”的基础上再扣一点。

一个反直觉的细节：如果组里只有一条格式错误，它会把组均值拉低，于是“格式合法但答错”的轨迹反而拿到正 advantage。例如：

```text
reward = [0.0, 0.0, 0.0, -0.1]
组均值 = -0.025
advantage = [+0.025, +0.025, +0.025, -0.075]
```

这不是 bug。它表达的是“在这个组里，合法交卷比不合法好”，即使合法的那几条也没答对。

### 3.4 全零组与跳过更新

`assign_group_advantages` 在 `rollout.py` 里：

```python
mean_reward = sum(item.reward for item in group) / len(group)
for item in group:
    item.advantage = item.reward - mean_reward
```

如果一整组 reward 完全一样，所有 advantage 都是 0，这一组不提供策略梯度。`train.py` 在构造完 Datum 后检查：

```python
update_skipped = not any(
    trajectory.advantage != 0.0 for trajectory in trajectories
)
if not update_skipped:
    training_client.forward_backward(datums, loss_fn="importance_sampling").result()
    training_client.optim_step(adam_params).result()
```

整个 rollout batch（8 题 × 8 条 = 64 条）都没有非零 advantage 时，跳过参数更新。**rollout 已经付了钱，但没有梯度。** 这也是为什么搜索环境必须稳定：如果 API 错误让整组轨迹一起失败，这一轮就是纯浪费。

## 四、observation mask：搜索结果留在上下文，但不进 loss

### 4.1 四类 token

一条多轮轨迹里同时存在四类 token：

```text
system + user
assistant search(query)
tool observation
assistant final Answer
```

模型生成的 assistant token 是**动作**，应该参与策略更新；搜索 API 返回的 tool observation 是**环境状态**，它必须留在上下文里影响后面的决策，但不能被当成模型生成的 token 去训练。

![一条两轮轨迹的 token / advantage 对齐：observation 的 target 保留，但 advantage 为 0；assistant 的 tool call 与 final answer 复制轨迹级 advantage。](./assets/11-search-r1/02-token-mask.svg)

*图 2 · 同一个 Datum 里，observation token 有 target、没有 advantage；右移只做一次。*

### 4.2 build_datum：一条轨迹一个 Datum

`train.py` 的 `build_datum` 把多轮轨迹拼成一个 Datum：

```python
for turn_index, turn in enumerate(trajectory.turns):
    if turn_index == 0:
        delta_observation = turn.prompt_tokens
    elif turn.prompt_tokens[: len(full_tokens)] == full_tokens:
        delta_observation = turn.prompt_tokens[len(full_tokens) :]
    else:
        raise ValueError("...不是已有轨迹的前缀扩展...")

    full_tokens.extend(delta_observation)
    full_tokens.extend(turn.completion_tokens)
    old_logprobs_by_token.extend([0.0] * len(delta_observation))
    old_logprobs_by_token.extend(turn.logprobs)
    advantages_by_token.extend([0.0] * len(delta_observation))
    advantages_by_token.extend([trajectory.advantage] * len(turn.completion_tokens))
```

然后对整个序列做一次右移：

```python
input_tokens = full_tokens[:-1]
target_tokens = full_tokens[1:]
old_logprobs = old_logprobs_by_token[1:]
advantages = advantages_by_token[1:]
```

三个要点：

1. **observation 的 old logprob 和 advantage 都填 0**。observation 的 token 仍在 `model_input` 里，也仍是前一个位置的 target；但 advantage 为 0，梯度不在那里产生。
2. **assistant 的每一轮 completion 都复制同一个轨迹级 advantage**。一条轨迹只有一个 reward，所有 assistant token 共享它。
3. **右移只做一次**，在整条拼接好的序列上做；不是每一轮各做一次。

### 4.3 本地验证：逐位置看清哪一段拿梯度

`study/scripts/search-r1/03_observation_mask.py` 用一条两轮轨迹直接调用真实的 `build_datum`：

```text
full_tokens = [1, 2, 3]  [10, 11]  [4, 5, 6, 7]  [20, 21, 22]
              prompt     search     observation    final answer

pos  input  target  old_lp   advantage  target 属于
0    1      2       +0.00    +0.00      prompt
1    2      3       +0.00    +0.00      prompt
2    3      10      -0.10    +0.50      assistant-1
3    10     11      -0.20    +0.50      assistant-1
4    11     4       +0.00    +0.00      observation
5    4      5       +0.00    +0.00      observation
6    5      6       +0.00    +0.00      observation
7    6      7       +0.00    +0.00      observation
8    7      20      -0.30    +0.50      assistant-2
9    20     21      -0.40    +0.50      assistant-2
10   21     22      -0.50    +0.50      assistant-2
```

- pos 2 是 prompt 末位 3 预测 search call 的第一个 token 10；跨过衔接位，advantage 从 0 变成 +0.50。
- pos 4–7 的 target 是 observation 4、5、6、7；target 真实存在，但 advantage 全是 0。
- pos 8 是 observation 最后一个 token 7 预测 assistant 的 20；advantage 回到 +0.50。

脚本还做了一个反事实：把 observation 的 advantage 也填成 +0.50：

```text
原始 advantages = [0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5]
错误 advantages = [0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
非零位置：5 → 9（多出 4 个）
```

多出来的 4 个全是搜索 API 返回的文本。模型会被训练成“自己生成搜索结果”，而不是“读完结果继续推理”。

最后，脚本把第二轮 prompt 改成不是上一轮前缀扩展的序列，`build_datum` 直接报错：

```text
ValueError: 第 2 个 assistant turn 的 prompt 不是已有轨迹的前缀扩展，
无法安全对齐采样 logprob
```

这行检查比多跑十步更有价值：它把“静默错位”变成了“立刻报错”。

### 4.4 为什么 old logprob 必须来自采样时

重要性采样损失用的是**采样时**的策略概率 $q$ 和**训练时**的策略概率 $p$：

```text
loss = −(p / q) · A
```

如果模型更新后重新计算 old logprob，$p/q$ 就永远等于 1，训练等于没做。05 章 OPD 也强调过这一点。Search-R1 的 `old_logprobs_by_token` 来自每一轮 `sequence.logprobs`，不是在 `build_datum` 里重算的。

observation 的 old logprob 填 0 是一个占位符。因为该位置 advantage 为 0，`loss = −(p/q)·0 = 0`，占位符不会影响梯度。但如果有人把 observation 的 advantage 填成非零，这个 0 就不再是“无关紧要的占位符”：它表示旧策略以概率 1 生成该 token，重要性比会变成 $p$ 而不是 $p/q$，梯度被静默地按错误的比例缩放。这也是为什么两个数组必须一起清零。

## 五、训练循环与工程边界

### 5.1 一个 step 做什么

默认一个 step：

```text
8 questions × 8 trajectories = 64 trajectories
```

流程：

```text
① 刷新 sampler（save_weights_and_get_sampling_client）
② rollout_batch：多轮采样 + 搜索 + reward + 组内 advantage
③ build_datum：每条轨迹一个 Datum
④ 一次 forward_backward + optim_step
⑤ 记录指标，按需保存 checkpoint
```

`train.py` 每个 step 都重新导出 sampler 权重，所以本 step 的 rollout 来自当前策略。整个 batch 一次提交，PyTRIO 0.2.9 会自动拆批、归一化并累积梯度。advantage 为零的轨迹也保留在 batch 里，让归一化分母是完整 rollout；但整批都没有信号时跳过更新。

损失用的是 `importance_sampling`，不是 PPO。因为 sampler 每步刷新，rollout 与更新之间只隔一次 `forward_backward`，概率比接近 1；IS 的方差可以接受。换成 PPO 或 CISPO 需要重新考虑 clip 的阈值，教程没有做这个消融。

### 5.2 应该看哪些指标

Search-R1 不能只看一条 reward 曲线。教程列了一组指标，我按“先看什么”重排：

| 指标 | 回答什么问题 | 异常时先怀疑 |
| --- | --- | --- |
| `search/success_rate` | 工具环境是否可靠 | API key、网络、限流 |
| `search/error_rate` | reward 是否被外部错误污染 | 429、超时、空结果 |
| `rollout/degenerate_group_rate` | 多少题没有组内信号 | 题目太难/太简单、环境失败 |
| `reward/correct` | 最终答对率是否变化 | 策略、证据质量 |
| `reward/format` | 是否学会按格式收尾 | 截断、tool call 未结束 |
| `rollout/search_calls` | 平均搜几次 | 过度搜索或不敢搜 |
| `rollout/turns` | 轨迹变长还是变短 | 早停、循环调用 |
| `train/loss_tokens_per_rollout_batch` | 多少 assistant token 真参与 loss | mask 是否漏/多 |
| `search/latency` | 工具是否成为瓶颈 | 并发、超时设置 |

如果 `reward/correct` 下跌，同时 `search/error_rate` 上升，不能立刻得出“模型退化”的结论。先确认环境，再解释策略。这是 Agentic RL 和纯数学 RL 很不一样的地方：数学题的 verifier 通常是确定的，工具环境可能超时、限流、返回空结果，甚至随时间变化。**环境质量本身就是实验变量。**

### 5.3 成本结构

Search-R1 有三笔成本：

- **模型 token**：8 题 × 8 条 × 多轮，每条最多 8,192 token；rollout 和训练都按 token 计费。
- **搜索请求**：DeepSeek 官方 API 按有效请求计费（5 元/千次）。按 30 步 × 8 题 × 8 条 × 2.77 次粗算，约 5,300 次搜索，搜索本身约 27 元；模型 token 另计。
- **等待时间**：搜索和长尾 rollout 会让 GPU 空转。PyTRIO 按实际训练 token 计费，等待搜索的时间不产生训练 token；但如果自己租卡，这段时间仍然要付钱。

这也是教程选择 PyTRIO 的原因：Agentic RL 的“环境交互时间长、有效训练时间短”，按 token 计费比按机器时间计费更贴合。

## 六、结果怎么读：+2.86pp 说明了什么，没说明什么

### 6.1 教程的 30 步结果

固定 70 题（7 个 benchmark × 10 题），Base 与 Step 30 使用相同的搜索后端、Top 3 snippet 和搜索配置：

| 模型 | Macro EM | Format | 2Wiki | Bamboogle | HotpotQA | MuSiQue | NQ | PopQA | TriviaQA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 40.00% | 82.86% | 50% | 70% | 70% | 10% | 20% | 10% | 50% |
| RL Step 30 | 42.86% | 91.43% | 40% | 60% | 70% | 10% | 30% | 30% | 60% |

- Macro EM：28 → 30 题，+2 题，+2.86pp。
- Format：58 → 64 题，+6 题，+8.57pp。
- 平均每条轨迹的搜索次数：1.76 → 2.77。
- 两次评测搜索成功率都是 100%，没有超时或 429。

### 6.2 把 70 题拆开

7 个 benchmark 各 10 题，所以：

- **每道题在单个 benchmark 内是 10pp**。2Wiki 从 50% 到 40%，就是 5 题里少了 1 题；Bamboogle 从 70% 到 60%，也是 7 题里少了 1 题。
- **每道题对 Macro EM 是 1/70 ≈ 1.43pp**。净增 2 题，但分项并不是全面上涨：2Wiki −1、Bamboogle −1、HotpotQA 0、NQ +1、PopQA +2、TriviaQA +1。
- 净增 2 题，至少 6 道题发生了翻转（4 道变对、2 道变错）。在 70 题的规模上，这个翻转量不足以支撑“稳定提升”。

按两独立比例的近似 95% 区间：

```text
Base 40.00% (28/70) → Step 30 42.86% (30/70)
差值 +2.86pp，95% 区间约 [−13pp, +19pp]
```

区间跨过 0。旧 DeepSeek Evidence 的 20 步实验（44.29% → 50.00%，31 → 35 题）也一样：

```text
差值 +5.71pp，95% 区间约 [−11pp, +22pp]
```

这不是说结果没用。它说明的是：**在这批题上，Step 30 比 Base 好；仅凭一次训练、70 道题，还不能说这个方法稳定更好。** 要变成结论，至少需要：

1. 更大的评测集（至少 300 题；若保持 7 个 benchmark，每个 50 题就是 350）；
2. 多个随机种子；
3. 同一批题上的配对比较（McNemar），而不是两条独立比例；
4. 报告每个 benchmark 的分项，而不是只报 Macro EM。

### 6.3 搜索行为变了，但不等于“学会搜索”

平均每条轨迹的搜索次数从 1.76 涨到 2.77，说明训练改变了搜索行为。但“搜得更多”本身不是目标：

- 没有搜索成本时，reward 不会直接惩罚多搜；如果多搜总能提高答对概率，模型会倾向搜到上限。实际只到 2.77，可能是因为格式要求它停下来回答，也可能是因为很多题不需要 4 次。
- 2Wiki 和 Bamboogle 的 EM 反而下降。一种可能是多搜带来的噪声证据把原本能答对的题带偏了；另一种可能是这两类题本来就接近随机波动。没有逐题轨迹，无法区分。
- Format +8.57pp 也可能只是学会了“在合适的时候停下来写 `Answer:`”，而不是“搜到了更好的证据”。这两件事在指标上无法分开。

所以下一步不是“再跑 30 步”，而是做消融：

- 固定搜索次数（1 / 2 / 4），看 EM 怎么变；
- 把 observation 换成随机证据，看 EM 掉多少（模型到底有没有用证据）；
- 抽 20 条轨迹人工看：实体链有没有保留、什么时候停止、query 是否越来越具体。

## 七、我的思考

### 7.1 它和 GRPO、OPD 的关系

| | GRPO | OPD | Search-R1 |
| --- | --- | --- | --- |
| 轨迹 | 单轮 | 单轮 | 多轮 + 工具 |
| 信号 | 规则 0/1 | teacher 逐 token | 最终答案 1/0/−0.1 |
| 基线 | 组内均值 | teacher 本身 | 组内均值 |
| 信号密度 | 一条轨迹一个 reward | 每个 token 一个 | 一条轨迹一个 reward，复制到 assistant token |
| 额外难点 | 退化组 | teacher 可靠性、tokenizer | 轨迹树、observation mask、环境 |

Search-R1 的 advantage 公式和 GRPO 一样，都是 `reward − group_mean`。新增的不是数学，而是**轨迹结构**：同题多条轨迹在搜索后分叉，observation 夹在 assistant 动作之间，一个 Datum 要横跨多轮。算法没变，数据结构和 mask 变复杂了。

和 OPD 相比，Search-R1 的信号更稀疏，但有一个外部锚点：最终答案对不对。OPD 没有这个锚点，它只有 teacher；老师如果在一个错误的方向上更自信，学生会被拉着走。Search-R1 至少可以说“答对了就是对的”，代价是它不知道中间哪一步搜索起了作用。

### 7.2 轨迹级 advantage 是一种粗糙的信用分配

一条轨迹只有一个 reward，这个 reward 被复制给所有 assistant token：搜索 query、观察后的推理、最终答案，全都拿同一个 A。

这意味着：

- 一条轨迹早期搜错了，但后面靠模型先验答对了，早期错误的 query 也会被奖励；
- 一条轨迹搜对了，但最后格式写错，整条轨迹拿 −0.1，正确的搜索也被惩罚；
- 同一组里，8 条轨迹的差异可能来自搜索策略，也可能来自最后的答案措辞，但 advantage 无法区分。

这是 Search-R1 的简化，也是它有效的原因之一：不需要训练一个过程奖励模型，不会引入 reward hacking。但它是上限：如果任务需要精细的信用分配（比如 10 步工具调用，只有第 3 步关键），轨迹级 A 不够。

可行的改进方向：

- **按轮次给 advantage**：用最终 reward 做 baseline，再对每一轮做 leave-one-out 或 counterfactual；
- **过程奖励 + 验证器**：给“query 是否包含关键实体”打分，但需要防止模型优化表面形式；
- **搜索成本**：在 reward 里减一个很小的每次搜索成本，抑制无意义搜索；单位要和 EM 匹配，否则会改变最优策略。

这些都需要额外实验，教程选择了最简单的版本，我认为对第一次学习是对的。

### 7.3 格式是硬门槛，也是信息损失

`Answer:` 必须恰好一行，这对自动评测是必要的：否则无法可靠提取答案。但它也损失了一些信息：如果解释写在同一行，`Answer: France because ...` 会被当成答案的一部分，通常匹配失败（0.0）；如果另起一行解释，格式仍然合法，但 `Answer:` 行必须唯一。

这会让模型学会“短答案 + 严格格式”，而不是“完整表达”。对开放域 QA 可以接受；对需要解释的任务，可能需要更宽松的 parser，或者把格式分和内容分分开。

### 7.4 环境是变量，不是背景

教程把本地 retriever 换成在线搜索，是为了让学习者把注意力放在算法上。这个取舍是对的，但也带来一个新的实验变量：搜索 API 的结果会随时间、地域、账号变化。同一组 Base 和 checkpoint 必须在同一个搜索环境、同一组配置下评测；旧 Evidence 和官方 Search API 的结果不能直接混比。

这也是 Agentic RL 和数学 RL 最大的工程差异：数学题的环境是确定的，工具环境不是。**在解释 reward 之前，先解释环境。**

## 八、本地验证：四个不花钱的脚本

这一章的四个脚本都不调用训练/搜索服务，只依赖仓库里的真实代码和 toy 数据：

| 脚本 | 回答什么问题 | 需要联网 |
| --- | --- | --- |
| `01_reward_and_advantage.py` | 三档 reward 怎么判？组内 advantage 怎么算？ | 否 |
| `02_rollout_fork.py` | 为什么第一轮能 8 采样，之后只能 1 采样？ | 否 |
| `03_observation_mask.py` | observation 的 target/advantage 怎么对齐？ | 否 |
| `04_credit_assignment.py` | 只奖励最终答案，能学会 query 选择吗？ | 否 |

```bash
# 没有 .venv 就先 uv sync
.venv/bin/python study/scripts/search-r1/01_reward_and_advantage.py
.venv/bin/python study/scripts/search-r1/02_rollout_fork.py
.venv/bin/python study/scripts/search-r1/03_observation_mask.py
.venv/bin/python study/scripts/search-r1/04_credit_assignment.py
```

### 8.1 信用分配的极小实验

`04_credit_assignment.py` 把多轮轨迹压成一次搜索决策：

- 题目有隐藏类型 geo / hist；
- 模型选 query：`q_geo` / `q_hist` / `q_generic`；
- 匹配 → 答对概率 1.0，错配 → 0.0，泛化 → 0.5；
- 训练只看最终 0/1，按组内均值算 advantage，用 REINFORCE 更新 query 策略。

400 轮后：

```text
迭代   geo 匹配   geo 其他   geo 泛化   hist 匹配   hist 其他   hist 泛化   近 20 轮 reward
0      0.333      0.333      0.333      0.333       0.333       0.333       —
1      0.365      0.303      0.332      0.303       0.352       0.345       0.625
20     0.776      0.088      0.136      0.093       0.721       0.187       0.681
100    0.956      0.017      0.027      0.012       0.957       0.030       0.984
400    0.994      0.002      0.004      0.003       0.991       0.006       0.997
```

中间没有任何 query 奖励，只有最后答对/答错；但组内相对 advantage 把“哪条轨迹最后答对了”翻译成“这条轨迹里选过的 query 更好”，于是 query 策略自己动了。

这个 toy 只验证了信用分配的方向，不证明大模型一定有效。它把多轮压缩成一次决策，省略了 observation mask、上下文长度和搜索环境；这些正是真实实现里最难的部分。

## 九、待解问题

- [ ] 多 seed、300+ 题、配对 McNemar：+2.86pp 能不能站住？
- [ ] 搜索次数消融：固定 1 / 2 / 4 次，EM 和 Format 怎么变？
- [ ] 证据消融：把 observation 换成随机文本，EM 掉多少？模型到底有没有用证据？
- [ ] query 质量：抽轨迹看实体链是否保留；训练后 query 是否更长、更具体？
- [ ] 过程奖励：用 verifier 给 query 打分，会不会 reward hacking？和轨迹级 A 比哪个好？
- [ ] 搜索成本：在 reward 里减 `c × search_calls`，c 取多少？会不会抑制必要搜索？
- [ ] 格式惩罚：0 vs −0.1，格式率和 EM 各怎么变？
- [ ] group size / questions per batch：固定 token 预算下，8×8 是不是最优？
- [ ] 长上下文：8,192 token 上限下，多少轨迹被截断？截断和格式失败怎么区分？
- [ ] 每轮 advantage：leave-one-out 或 counterfactual，能不能改善早期搜索的信用分配？
- [ ] 本地 retriever vs 在线搜索：换成原论文的 Wikipedia + E5，结论会不会变？

## 十、引用

- **教程**：[Agentic RL Lab](https://datawhalechina.github.io/agentic-rl-lab/)（Datawhale，Apache-2.0）
- **本章原文**：[experiments/search-r1](https://datawhalechina.github.io/agentic-rl-lab/experiments/search-r1/) · 本地 `experiments/search-r1/readme.md` · [快速启动](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/search-r1/start.md)
- **论文**：[Search-R1](https://arxiv.org/abs/2503.09516) · [An Empirical Study on RL for Reasoning-Search Interleaved LLM Agents](https://arxiv.org/abs/2505.15117)
- **代码**：[rollout.py](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/search-r1/rollout.py) · [reward.py](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/search-r1/reward.py) · [train.py](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/search-r1/train.py) · [protocol.py](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/search-r1/protocol.py)
- **数据**：[PeterJinGo/nq_hotpotqa_train](https://huggingface.co/datasets/PeterJinGo/nq_hotpotqa_train)
- **搜索**：[DeepSeek 官方 Search API](https://api-docs.deepseek.com/zh-cn/guides/search/) · [Wikimedia Action API](https://www.mediawiki.org/wiki/API:Main_page)
- **训练服务**：[PyTRIO](https://pytrio.cn/) · [SwanLab](https://swanlab.cn/)
- **验证脚本**：`study/scripts/search-r1/01_reward_and_advantage.py` · `02_rollout_fork.py` · `03_observation_mask.py` · `04_credit_assignment.py`
- **实测记录（教程）**：[30 步训练记录](https://swanlab.cn/@kmno4/agentic-rl-lab-search-r1/runs/2rxzhig0/chart) · [旧 DeepSeek 20 步](https://swanlab.cn/@kmno4/llm-agent-rl-lab-search-r1/runs/06e4gw6a/chart)

本笔记与示意图采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)。
