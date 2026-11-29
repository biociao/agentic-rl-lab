# 05 · General OPD：老师只打分，不写答案

> **Datawhale 组队学习 Task04** · 2026-11-27 ~ 11-29  
> **课程资料**：[General OPD 原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/) · [compute_logprobs 文档](https://docs.pytrio.com/guide/advanced/compute_logprobs) · [PyTRIO 损失函数](https://docs.pytrio.com/guide/loss_fn)  
> **我的笔记**：[源码](https://github.com/biociao/agentic-rl-lab/blob/study/study/notes/05-general-opd.md) · [在线阅读](https://biociao.github.io/agentic-rl-lab/notes/05-general-opd) · [博客镜像](https://biochao.cc/agentic-rl/05-general-opd/)

## 一、这一章教了什么

02 和 03 章都是 GRPO：模型自己采样，规则给一个 0/1 的奖励，组内减均值得到优势。这一章把奖励整个拿掉了，换成另一个模型来打分——**老师不写答案，只对学生已经写下的那串 token 计算 logprob**。

一句话概括：

```text
学生采样
  → 老师给同一条轨迹逐 token 打分
  → reverse KL 变成 advantage
  → 更新学生
  → 刷新 sampler
```

这带来三个直接后果：

- **不需要标签**。DeepMath 里有 `final_answer` 和三份参考解，这份代码一个都没读，只读 `question`。监督信号完全来自 teacher 的 token 级偏好。
- **信号变密了**。GRPO 一条回答只有一个奖励，再复制到每个 token；OPD 是每个 token 都有一个 `student_logprob − teacher_logprob`。
- **成本结构变了**。除了学生采样，还要让 27B 的 teacher 把 prompt + completion 再读一遍。10 步实测里，每一步的耗时在 15–22 s，teacher 打分和学生采样都算在这个总耗时里。

## 二、本章：为什么需要 on-policy

传统的离线蒸馏（包括 SFT）是：老师先写好答案，学生照着学。问题是学生真正推理时，会走到自己的分布里；训练时它只见过老师的路径，一旦自己走偏，就不知道该怎么回来。这就是 exposure bias / 分布偏移。

2023 年的 [GKD](https://arxiv.org/abs/2306.13649) 把这个思路掰正：**让学生先自己生成，再让老师在学生实际走到的状态上给反馈**。同一时期的 [MiniLLM](https://arxiv.org/abs/2306.08543) 则系统研究了生成式模型更适合 reverse KL。今天说的 OPD，基本就是这两件事的组合：轨迹来自当前学生，老师只负责评价这些轨迹。

| 对比项 | 传统离线蒸馏 / SFT | On-policy Distillation |
| --- | --- | --- |
| completion 来自哪里 | 固定数据或 teacher 预生成 | 当前 student 实时采样 |
| teacher 做什么 | 生成目标答案或给固定 soft target | 给 student 的实际轨迹算 logprob |
| student 学到什么 | 数据分布里的 teacher 行为 | 自己当前会访问到的状态里的 teacher 偏好 |
| 主要优点 | 简单、稳定、数据可提前准备 | 缓解训练与推理的分布偏移 |
| 主要成本 | 准备蒸馏数据 | 每轮都要采样 + teacher 打分 |

“on-policy”在这里只指一件事：**轨迹来自当前 student**。teacher 可以比 student 大，也可以是一个同尺寸的领域专家；关键不是参数量，而是它能不能对 student 用到的 token 序列给出可靠、对齐的 logprob。

这也带出一个硬约束：**student 和 teacher 必须共享兼容的 tokenizer**。OPD 的信号是同一个 token id 上的 logprob 差；如果两个 tokenizer 把同一段文字切成不同的 id，这个差就没有意义。这一点我在 §5.5 做了实测。

![OPD 的一个 step：学生采样，老师对同一条轨迹打分，reverse KL 变成 advantage，再更新学生并刷新 sampler](./assets/05-general-opd/01-opd-step.svg)

*图 1 · 老师从不生成新答案；它只对 student 已经写下的 token 序列计算 logprob。*

## 三、核心公式：reverse KL 怎么变成 token 级 advantage

设 $x$ 是 prompt，$y$ 是 student 采样出的 completion，$\pi_\theta$ 是正在训练的学生，$\pi_T$ 是冻结的老师。OPD 最小化 student 到 teacher 的 reverse KL：

$$
D_{\mathrm{KL}}\left(\pi_\theta \parallel \pi_T\right)
=
\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}
\left[
\log \pi_\theta(y \mid x) - \log \pi_T(y \mid x)
\right].
$$

把一条序列拆成 token，第 $t$ 个 token 的采样估计是：

$$
r_t
=
\log \pi_\theta(y_t \mid x, y_{<t})
-
\log \pi_T(y_t \mid x, y_{<t}),
\qquad
A_t = -\beta\, r_t.
$$

代码里就是两行：

```python
reverse_kl = np.asarray(student_lps) - np.asarray(teacher_lps)
advantages = -args.kl_penalty_coef * reverse_kl
```

### 3.1 符号

| 情况 | $r_t$ | $A_t$ | 训练会做什么 |
| --- | ---: | ---: | --- |
| 学生比老师更偏爱这个 token | 正 | 负 | 压低它的概率 |
| 老师比学生更偏爱这个 token | 负 | 正 | 抬高它的概率 |
| 两边一样 | 0 | 0 | 不动 |

$\beta$ 是 `--kl-penalty-coef`，控制向老师靠拢的力度。它只缩放 advantage，不改变方向，也不改变不动点（$r_t=0$，也就是学生和老师在每个 token 上同分布）。

### 3.2 单个 token 的 KL 可以为负

这是最容易误会的一点。$r_t$ 是单个 token 的 logprob 差，**可以为负**；只有对学生的完整分布取期望，KL 才保证非负：

$$
\mathbb{E}_{y \sim \pi_\theta}\left[r_t\right]
=
D_{\mathrm{KL}}\left(\pi_\theta \parallel \pi_T\right) \ge 0.
$$

`study/scripts/general-opd/01_reverse_kl_sign.py` 用一组固定的 toy 分布把这件事算出来：

```text
学生分布 p = [0.50, 0.30, 0.15, 0.05]
老师分布 q = [0.20, 0.50, 0.25, 0.05]

tok    p     q    log p   log q        r     A=-βr   倾向
  A  0.50  0.20   -0.693  -1.609   +0.916   -0.916   学生更偏爱
  B  0.30  0.50   -1.204  -0.693   -0.511   +0.511   老师更偏爱
  C  0.15  0.25   -1.897  -1.386   -0.511   +0.511   老师更偏爱
  D  0.05  0.05   -2.996  -2.996   +0.000   +0.000   两边一样

精确 KL(p || q) = 0.2283

按学生分布采样 100,000 个 token：
  r 的均值       = +0.2288   （接近精确 KL）
  r < 0 的比例   = 45.0%
```

B、C 两个 token 的 $r$ 都是负数，合起来占学生概率的 45%，但按学生分布平均之后仍然是 $+0.2288$。所以日志里偶尔看到负的 `reverse_kl_mean`，不等于公式失效；但一整步的均值长期为负，就说明采样或对齐有问题。

![四个 token 的 r 有正有负，按学生分布取期望才是 KL](./assets/05-general-opd/03-kl-sign.svg)

*图 2 · 45% 的采样 $r<0$，但期望是 $+0.2288$，和精确 KL 0.2283 对得上。*

### 3.3 为什么平均 advantage 是负的，训练却在往 KL 小的方向走

对 student 分布取期望，$\mathbb{E}[A_t]=-\beta\,\mathrm{KL}\le 0$。看起来“平均 advantage 为负”像是要把所有 token 都压低，其实不是。策略梯度用的是 $A_t \nabla_\theta \log \pi_\theta$，而 $\mathbb{E}[\nabla_\theta \log \pi_\theta]=0$，所以 $A_t$ 里的常数部分不贡献梯度：

$$
\nabla_\theta \mathrm{KL}
=
\mathbb{E}_{y\sim\pi_\theta}\left[r_t \nabla_\theta \log \pi_\theta(y_t)\right].
$$

把 $A_t=-\beta r_t$ 代进去，梯度下降正好是 $-\beta \nabla \mathrm{KL}$。**advantage 在这里是“按 token 加权的 log 比”，不是“奖励减基线”**；它的均值是否为负，不决定更新方向。

### 3.4 一个实现细节：advantage 必须 detach

代码里 `advantages` 是先用 NumPy 算好、再塞进 `Datum` 的。也就是说，梯度只穿过 `log πθ`，不会穿过 $r_t$ 本身。如果把它写成 PyTorch 张量且不 detach，$r_t$ 里的 $\log\pi_\theta$ 也会被求导，梯度里就多出一项 $+\beta\nabla_\theta\log\pi_\theta$；这一项和策略梯度项叠加后，已经不是 KL 的梯度了。这是自己改实现时很容易踩的坑。

### 3.5 为什么是 reverse KL

最小化 $\mathrm{KL}(\pi_\theta\|\pi_T)$ 会重罚“学生在老师低概率处仍有概率质量”的情况，因此它偏向 mode-seeking：学生宁愿收缩到老师的高概率模式附近，也不愿覆盖老师的全部模式。对“把学生拉到一个更强的老师旁边”这个目标，这通常是我们想要的；代价是多样性可能下降。反过来，forward KL 会 mass-covering，学生被迫把概率质量摊到老师的低概率区域；在开放式生成里，这通常不是我们想要的。

## 四、代码全景

两个脚本都通过 PyTRIO 的 `ServiceClient` 调远程训练和采样；本地只跑数据、KL 和训练循环。目录里有两个实现：

```text
01-demo-sync.py   同步版，适合逐行读数据流
02-demo-async.py  异步版，batch 内并发采样 + 并发 teacher 打分
```

两者算法完全相同。`study/scripts/general-opd/02_datum_alignment.py` 会把同一组输入分别喂给两个版本的 `build_opd_datum`，逐位比较四个数组，结果全部一致。

### 4.1 三个 client

- `training_client`：由 `create_lora_training_client(base_model, rank)` 创建，持有 student 的可训练 LoRA，负责 forward/backward、optim 和保存。
- `student_sampler`：由 `training_client.save_weights_and_get_sampling_client()` 从当前权重导出，负责每一步的 rollout。
- `teacher_client`：由 `create_sampling_client(teacher_base_model, teacher_model_path)` 创建，全程冻结，只调用 `compute_logprobs`。

默认配置：

- student：`Qwen/Qwen3.5-4B`，LoRA rank 32；
- teacher：教程写的是 `Qwen/Qwen3.6-27B`；本次在 PyTRIO 的模型目录里用 `Qwen/Qwen3.8-27B`（见 §5.2）；
- loss：`importance_sampling`；
- 数据：DeepMath-103K，只取 `question`；
- 日志：SwanLab。

### 4.2 一个 step 的伪代码

```text
for step in range(steps):
    如果到了刷新间隔：
        student_sampler = 从当前 training_client 导出 sampler
    for 每个 prompt:
        completions = student_sampler.sample(prompt, group_size)
        for 每条 completion:
            teacher_lps = teacher.compute_logprobs(
                prompt + completion
            )[len(prompt):]
            r = student_lps - teacher_lps
            A = -β * r
            datum = 右移对齐(prompt, completion, student_lps, A)
    training_client.forward_backward(datums, "importance_sampling")
    training_client.optim_step(adam)
    记录 reverse_kl / token 数 / 耗时
保存 sampler 权重
```

## 五、逐步读代码

### 5.1 数据：只要 prompt

`load_deepmath()` 先从 ModelScope 下载 parquet 分片，再用 `datasets` 读本地文件。它只检查 `question` 字段：

```python
if "question" not in dataset.column_names:
    raise ValueError(...)
dataset = dataset.shuffle(seed=args.seed)
if args.sample_size > 0:
    dataset = dataset.select(
        range(min(args.sample_size, len(dataset)))
    )
```

`build_prompt()` 把题目渲染成 chat template，并追加一句“把最终答案放进 `\boxed{}`”：

```python
content = question.strip() if not suffix else (
    f"{question.strip()}\n\n{suffix}"
)
messages = [{"role": "user", "content": content}]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True,
    enable_thinking=enable_thinking,
)
```

`enable_thinking=False` 并不会把 `<think>` 从模板里删掉，只是留一个空的 think 块。以一个真实样本为例，prompt 的结尾是：

```text
...\boxed{}.<|im_end|>
<|im_start|>assistant
<think>

</think>
```

这层壳本身也占 token，但它是模板的一部分，student 和 teacher 看到的是同一串 id，所以不影响对齐。

我用第一个分片做了一次体检（`04_dataset_audit.py`，详见 §7.4）：

| 项目 | 数值 |
| --- | --- |
| 第一个分片行数 | 10,303（完整数据 10 个分片，约 103K） |
| 字段 | `question` · `final_answer` · `difficulty` · `topic` · `r1_solution_1..3` |
| 代码实际读取 | 只有 `question` |
| 题面字符数 | 25 / 170 / 1,496（min / 中位 / max） |
| prompt token 数 | 38 / 89 / 572（min / 中位 / max），均值 101.4 |
| prompt > 512 token | 2 条（> 1024 的 0 条） |
| `\boxed` 指令本身 | 中位 17 token |
| `final_answer` 带 `\boxed` | 0 / 10,303 条 |

![DeepMath 第一个分片的 prompt 长度分布](./assets/05-general-opd/04-prompt-lengths.svg)

*图 3 · 59% 的题面落在 50–100 token；题面远短于 65,536 的上下文，真正吃预算的是 completion。*

两个观察：

- **有标签但不用**。`final_answer` 和三份 R1 参考解都在数据里，这份代码一个都不读。OPD 的监督来自 teacher，不来自答案；这也意味着你没法用这份脚本直接算数学正确率，要评测得另写。
- **题面很短**。中位 89 token，最长 572。就算 `max_tokens=512`，prompt 也不会被截断（`max_tokens` 限制的是 completion，不是 prompt）。真正的成本在每条 completion 的 512 个 token。

### 5.2 两个 client：student 可训练，teacher 只读

```python
service_client = trio.ServiceClient()

training_client = service_client.create_lora_training_client(
    base_model=args.base_model,
    rank=args.lora_rank,
    seed=args.seed,
)
tokenizer = training_client.get_tokenizer()

teacher_client = service_client.create_sampling_client(
    base_model=args.teacher_base_model or args.base_model,
    model_path=args.teacher_model_path,
)
```

`teacher_model_path` 可以指向一个已经训练好的领域 LoRA。这时 teacher 不是“更大的通用模型”，而是“同尺寸但更懂这个领域”的专家；OPD 只要求它能对 student 的 token 序列给出可靠的 logprob。

teacher 的模型名以 **PyTRIO 的当前模型目录**为准。教程里写的 `Qwen/Qwen3.6-27B` 是示例值；模型目录由平台侧维护，会随工作区、上线时间变化。这一章的采样、teacher logprob、`forward_backward`、`optim_step` 和权重保存都走 PyTRIO，本地只负责数据、KL 和训练循环。PyTRIO Skill 的 OPD reference 对这套数据流也是同样的描述；模型目录以你登录的工作区为准。

2026-11-29 我在 PyTRIO 的 `get_supported_models()` 里看到的是：

```text
Qwen/Qwen3.5-4B              65,536 context
Qwen/Qwen3.5-4B:peft:256k   262,144 context
Qwen/Qwen3.8-27B             65,536 context
```

所以命令里用：

```bash
--teacher-base-model Qwen/Qwen3.8-27B
```

如果用了目录里没有的名字，`create_sampling_client` 会返回 `model_not_found`；按当前目录换一个同 tokenizer 的 teacher 即可。跑之前先查一遍：

```bash
.venv/bin/python - <<'PY'
import pytrio as trio
for name in trio.ServiceClient().get_supported_models():
    print(name)
PY
```

### 5.3 每一步刷新 sampler：什么叫严格 on-policy

```python
if (
    student_sampler is None
    or step % args.sampler_refresh_steps == 0
):
    student_sampler = (
        training_client.save_weights_and_get_sampling_client()
    )
```

默认 `sampler_refresh_steps=1`，也就是每次参数更新后都重新导出 sampler。这样下一步的轨迹一定来自最新 student，符合严格的 on-policy 定义。

把间隔调大，轨迹会逐渐变成 stale policy 产生的数据。`importance_sampling` 会用 old logprob 与当前 logprob 的比值修正，但修正的方差会随间隔增大；间隔大到一定程度，就退化成 off-policy 了。

还有一个容易忽略的点：**刷新间隔为 1 时，采样和训练之间没有发生更新，概率比在数值上等于 1**。也就是说，这个 demo 里的 importance sampling 修正基本是“备而不用”；它真正发挥作用，是在 `sampler_refresh_steps > 1`、或者你对同一批 rollout 做多次梯度更新的时候。

### 5.4 student 采样：group_size 不是 GRPO 的组

```python
result = student_sampler.sample(
    prompt=trio.ModelInput.from_ints(prompt_ids),
    num_samples=args.group_size,
    sampling_params=sampling_params,
    return_text=False,
).result()

for seq in result.sequences:
    ids = seq.tokens
    student_lps = [float(x) for x in seq.logprobs]
```

`seq.tokens` 是 student 实际生成的 completion，`seq.logprobs` 是采样时旧策略给这些 token 的 logprob。两者一一对应，后面要拿它和 teacher 的 logprob 逐位相减。

采样参数默认是 `temperature=1.0`、`top_p=1.0`、`top_k=-1`。`seq.logprobs` 对应的是**实际采样分布**的 logprob；如果改温度或做 top-p 截断，这个分布就不再等于 $\pi_\theta$，$r_t$ 也不再是严格的 reverse KL。这份代码用默认值，所以两者对齐；要改采样分布，得同时想清楚 old logprob 指的是哪个 $q$。

**`group_size` 在 OPD 里只是“同一个 prompt 多采几条轨迹”，不会像 GRPO 那样算组内均值。** 每条 completion 独立接受 teacher 的逐 token 监督。多采几条的好处是覆盖更多 student 会走到的状态；坏处是 teacher 打分成本线性增长。它不提供 GRPO 那种“组内基线”的方差缩减。

### 5.5 teacher 打分：读同一串 token，不生成新答案

这是整个方法最关键的一步：

```python
all_ids = prompt_ids + completion_ids
all_logprobs = teacher_client.compute_logprobs(
    trio.ModelInput.from_ints(all_ids)
).result()
completion_logprobs = all_logprobs[len(prompt_ids):]

if (
    len(completion_logprobs) != len(completion_ids)
    or any(v is None for v in completion_logprobs)
):
    raise ValueError(
        "Invalid teacher logprobs for completion tokens"
    )
```

切片从 `len(prompt_ids)` 开始，因为只需要 completion 区间的 teacher logprob。返回值的第 0 位没有前文，可能是 `None`；切片正好把它跳过。我用一条 13 token 的短序列试过：返回长度也是 13，只有第 0 位是 `None`，所以切片后 completion 区间每一位都有值。completion 区间必须长度一致、且没有 `None`，否则 token 对齐就不可靠。

`compute_logprobs` 在 SDK 里的实现值得看一眼：它不是“让 teacher 生成一条新答案”，而是发一个 `max_tokens=1` 的采样请求，打开 `include_prompt_logprobs`，把整段 `prompt + completion` 做一次 prefill，然后取 prompt 区间的 logprob。所以 teacher 的计算量是“读一遍”，不是“再写一遍”。

**tokenizer 兼容性实测。** 我用 `Qwen/Qwen3.5-4B` 和 `Qwen/Qwen3.8-27B` 的 tokenizer 做了逐 id 比较：

```text
student: Qwen2Tokenizer 248077
teacher: Qwen2Tokenizer 248077
vocab equal: True
eos: '<|im_end|>'  '<|im_end|>'
pad: '<|endoftext|>'  '<|endoftext|>'
special tokens 完全相同
三段测试文本的 encode 结果逐 id 相同
```

所以 3.5-4B 和 3.8-27B 这一对可以直接做 OPD。换模型时，这个检查应该当成第一道闸门：词表大小一样不代表 id 映射一样，要比较 `get_vocab()`，最好再拿几段真实 prompt 编码对比。

### 5.6 reverse KL → advantage

```python
reverse_kl = np.asarray(student_lps) - np.asarray(teacher_lps)
advantages = -args.kl_penalty_coef * reverse_kl
```

这里有两个实现选择：

- **用 NumPy，不用 torch**：advantage 是常数，梯度只穿过 `log πθ`，见 §3.4。
- **逐 token，不聚合**：每个 token 有自己的 $A_t$，而不是把整条序列的 KL 求平均再广播。

第 5.4 节的 token 级 `student_lps` 和第 5.5 节的 `teacher_lps` 必须严格等长；`build_opd_datum` 里的长度校验就是为这件事兜底。

### 5.7 右移对齐：四个数组都等于 P + L − 1

自回归训练用当前位置预测下一个 token，所以输入和目标要错开一位：

```python
prompt_loss_len = len(prompt_ids) - 1
input_ids = prompt_ids + completion_ids[:-1]
target_ids = [0] * prompt_loss_len + completion_ids
padded_logprobs = [0.0] * prompt_loss_len + student_lps
padded_advantages = [0.0] * prompt_loss_len + list(advantages)
```

![右移对齐：model_input、target、logprobs、advantages 四个数组等长](./assets/05-general-opd/02-datum-alignment.svg)

*图 4 · P=6、L=4 时四个数组都是 9；位置 5 用 prompt 末位预测 completion 首位。*

`study/scripts/general-opd/02_datum_alignment.py` 直接调用真实的 `build_opd_datum`，把每个位置打出来：

```text
pos  segment       input  target  old_lp     adv
  0  prompt-pad      101       0    0.00    0.00
  1  prompt-pad      102       0    0.00    0.00
  2  prompt-pad      103       0    0.00    0.00
  3  prompt-pad      104       0    0.00    0.00
  4  prompt-pad      105       0    0.00    0.00
  5  hinge           106     201   -1.00    0.50
  6  completion      201     202   -0.50   -0.20
  7  completion      202     203   -2.00    0.10
  8  completion      203     204   -0.25   -0.70
（hinge = prompt 末位预测 completion 首位）
```

四个数组长度都是 9，等于 $P+L-1=6+4-1$。两个关键位置：

- 位置 5：输入是 prompt 最后一个 token `106`，要预测 completion 第一个 token `201`。所以 `target` 的 prompt 区间只填 **P−1** 个 0，不是 P 个。
- 位置 8：输入是 completion 倒数第二个 token `203`，要预测最后一个 token `204`。`completion[:-1]` 正好让最后一个输入位置停在 `c[L-2]`。

如果写成 P 个 0，`target` 会比 `model_input` 多一位，真实的长度校验会直接抛 `OPD datum fields must have the same length`。

还有一个更隐蔽的坑：**`auto_shift` 必须保持 `False`**。这份代码已经手工右移了；如果调用 `forward_backward(..., auto_shift=True)`，trainer 会再丢弃第一个 label，整条 completion 又错一位，最后一个目标直接丢掉。两个 demo 都没有传 `auto_shift`，用的是默认 `False`。

**一个值得注意的细节：prompt 占位仍然计入 active token。** `target_ids` 在 prompt 区间填的是 `0`（词表 id 0），不是 `-100`；`advantages` 为 0 只保证这些位置不产生梯度，但 SDK 在统计 `total_active_tokens` 时仍然把它们算进去，并把这个总数随请求发给 trainer。如果 trainer 用它做归一化分母，那么分母是 $P-1+L$，不是 $L$——prompt 越长，completion 的有效梯度被稀释得越厉害。SDK 里看不到服务端的归一化公式，所以这里只把它标成“需要注意”，不当成结论。

### 5.8 更新、指标与保存

```python
fwd_bwd = training_client.forward_backward(
    datums, loss_fn="importance_sampling"
)
optim = training_client.optim_step(adam)
fwd_bwd_result = fwd_bwd.result()
optim.result()
```

`importance_sampling` 的损失是：

$$
\mathcal{L}_{\mathrm{IS}}(\theta)
=
-\sum_t \frac{\pi_\theta(y_t\mid x,y_{<t})}{q(y_t\mid x,y_{<t})}\,A_t,
$$

其中 $q$ 是采样时的旧策略（`logprobs` 字段），$A_t$ 是上一节算好的常数。刷新间隔为 1 时比值约为 1，损失的数值退化成 $-\sum_t A_t$；但梯度仍然从比值里的 $\log\pi_\theta$ 流过，$A_t$ 本身不参与求导。

这份 demo 选 `importance_sampling` 而不是 `ppo` / `cispo`，是因为刷新间隔为 1 时比值约等于 1，裁剪没有意义；如果改成 `sampler_refresh_steps > 1`、对同一批 rollout 做多步更新，再考虑 PPO / CISPO 的裁剪。

代码记录这些指标：

| 指标 | 含义 |
| --- | --- |
| `data/datums` | 本 step 实际参与训练的 completion 数 |
| `data/completion_tokens_mean` | 每条 completion 的平均 token 数 |
| `data/completion_tokens_total` | 本 step 的 completion token 总数 |
| `data/completion_tokens_per_second` | token 总数除以整个 step 耗时 |
| `opd/reverse_kl_mean` | student 与 teacher 在采样 token 上的平均 logprob 差 |
| `opd/reverse_kl_std` | token 级 reverse KL 的离散程度 |
| `trainer/*` | PyTRIO 返回的 loss 等训练指标 |

`completion_tokens_per_second` 是**整步吞吐**，包含 sampler 刷新、student 采样、teacher logprob、forward/backward 和 optimizer step，不等同于纯生成服务的 tokens/s。

最后保存 sampler 权重：

```python
save_result = training_client.save_weights_for_sampler(
    args.save_weights_name
).result()
print(f"Saved weights: {save_result.path}")
```

返回的 `trio://...` 路径可以继续传给 `create_sampling_client(model_path=...)`，用于推理或后续评测：

```python
sampler = service_client.create_sampling_client(model_path=save_result.path)
```

## 六、异步版改了什么

异步版没有改算法，改的是等待方式：

| 位置 | 同步版 | 异步版 |
| --- | --- | --- |
| 超时 | 默认 30 s | 600 s（`trio.configure`） |
| 建 client | 同步方法 | 对应的 `_async` 方法 |
| 采样 | `sample(...).result()` | `await sample_async(...)` |
| teacher 打分 | 顺序调用 | `asyncio.gather` 并发 |
| batch 内 prompt | `for` 顺序 | 每个 prompt 一个协程，`gather` 并发 |
| 训练 | `forward_backward(...)` | `await forward_backward_async(...)` |

关键代码：

```python
teacher_tasks = [
    completion_teacher_logprobs_async(
        teacher_client, prompt_ids, seq.tokens
    )
    for seq in sequences
]
teacher_logprobs_list = (
    await asyncio.gather(*teacher_tasks) if teacher_tasks else []
)
```

```python
rollout_results = await asyncio.gather(
    *(run_and_track(task) for task in rollout_tasks)
)
```

它带来的收益主要在“等网络”上：batch 内每道题的采样可以同时在远端跑，同一道题的多条 completion 的 teacher 打分也可以并发。算法、Datum 构造、损失函数都没有变；`02_datum_alignment.py` 已经逐位验证过两个版本的 Datum 相同。

超时这条值得单独说：同步版没有改 `request_timeout_seconds`，用的是默认 30 s。我这次跑同步 1 步只用了 18 s，没触发；但冷启动 27B teacher、或者 batch 较大时，30 s 可能不够。异步版把它设成 600 s，是更稳妥的选择。

## 七、本地验证：不花一分钱先验证数学与对齐

这一章的四个脚本都不调用训练/采样服务（`04` 只下载数据和 tokenizer），可以先在本地把最容易错的部分验证完：

| 脚本 | 回答什么问题 | 需要联网 |
| --- | --- | --- |
| `01_reverse_kl_sign.py` | 单个 token 的 KL 为什么可以为负？期望为什么非负？ | 否 |
| `02_datum_alignment.py` | 四个数组为什么是 P+L−1？错一位会怎样？同步/异步是否一致？ | 否 |
| `03_toy_opd_step.py` | 这套更新真的会把学生分布推向老师吗？β 起什么作用？ | 否 |
| `04_dataset_audit.py` | DeepMath 有什么字段？prompt 多长？代码用了什么？ | 是（下载数据/tokenizer） |

### 7.1 符号与期望

```bash
uv run --offline --no-sync python \
  study/scripts/general-opd/01_reverse_kl_sign.py
```

输出见 §3.2。关键数字：精确 KL 0.2283，10 万次采样的均值 0.2288，45% 的 token $r<0$。

### 7.2 Datum 对齐

```bash
uv run --offline --no-sync python \
  study/scripts/general-opd/02_datum_alignment.py
```

除了 §5.7 的位置表，它还会打印：

```text
如果把 prompt 占位写成 P 个（而不是 P−1 个）：
  target 长度 = 10，而 model_input 只有 9，差 1。

如果再把 auto_shift 打开：
  target 会变成 [0, 0, 0, 0, 201, 202, 203, 204]
  最后一个目标 204 丢了，整条 completion 向右错一位。

同步版与异步版是否构造出同一个 Datum：
  input       一致：True
  target      一致：True
  logprobs    一致：True
  advantages  一致：True
```

### 7.3 更新真的会收敛吗

```bash
uv run --offline --no-sync python \
  study/scripts/general-opd/03_toy_opd_step.py
```

这个脚本把学生初始分布设成均匀分布，老师分布设成 `[0.20, 0.50, 0.25, 0.05]`，每步只采样一个 token，按真实的 `advantage → 梯度` 更新 logits：

```text
前 8 步（每步只采样 1 个 token，所以有随机性）：
  step  采样   r        advantage   KL（更新后）
     0     D  +1.609   -1.609      0.2360
     1     C  +0.038   -0.038      0.2362
     2     B  -0.654   +0.654      0.2219
     ...
     7     B  -0.492   +0.492      0.1787

继续跑到 500 步：
  step 100  p = [0.2, 0.489, 0.242, 0.068]  KL = 0.0032
  step 200  p = [0.198, 0.499, 0.246, 0.057]  KL = 0.0005
  step 500  p = [0.2, 0.5, 0.25, 0.051]  KL = 0.0000

换 β 跑 200 步：
  β=0.2  p = [0.218, 0.429, 0.247, 0.107]  KL = 0.0303
  β=1.0  p = [0.198, 0.499, 0.246, 0.057]  KL = 0.0005
  β=3.0  p = [0.2, 0.5, 0.25, 0.05]  KL = 0.0000
```

结论：采样版会抖（step 1 的 KL 甚至比 step 0 高一点），但方向稳定，500 步后基本贴住老师；β 越大，同样步数内靠得越近。不动点都是 $p=q$。

### 7.4 数据体检

```bash
uv run python study/scripts/general-opd/04_dataset_audit.py
```

第一次会下载 207 MB 的分片到 `experiments/general-opd/datasets/`（已在 `.gitignore` 里），之后直接读本地文件。完整输出见 §5.1 的表。

## 八、实操：从零跑通

### 8.1 环境

```bash
uv sync
trio login
```

`uv sync` 会按根目录 `pyproject.toml` 装 `pytrio==0.2.9`、`datasets`、`swanlab` 等。`trio login` 把凭据写到 `~/.pytrio/config.toml`；`trio env show` 可以确认状态：

```text
env: (default)
base_url: https://pytrio.com
config: ~/.pytrio/config.toml
status: logged in
```

### 8.2 先查模型，再跑

```bash
.venv/bin/python - <<'PY'
import pytrio as trio
for name in trio.ServiceClient().get_supported_models():
    print(name)
PY
```

确认 PyTRIO 的 `get_supported_models()` 里有 `Qwen/Qwen3.5-4B` 和 `Qwen/Qwen3.8-27B`。不在就换一个同 tokenizer 的 teacher，别硬跑。

### 8.3 数据

不用手动下载。第一次运行脚本时，`download_if_needed()` 会把 `data/train-00000-of-00010.parquet` 拉到 `experiments/general-opd/datasets/DeepMath-103K/`。一个分片 207 MB，10,303 行；完整数据 10 个分片，`--num-shards` 控制下载几个。

### 8.4 1 步 smoke

先确认认证、模型、数据、teacher 打分、forward/backward、保存权重整条链路：

```bash
.venv/bin/python experiments/general-opd/02-demo-async.py \
  --steps 1 --batch-size 1 --group-size 1 --max-tokens 128 \
  --sample-size 20 --teacher-base-model Qwen/Qwen3.8-27B \
  --swanlab-mode disabled
```

我的输出（原输出是一行，这里按字段拆开）：

```text
Loaded 20 DeepMath prompts
Creating PyTRIO clients...
step 000/1 | datums 1
  completion tokens mean 128.0
  tokens/s 10.5 | reverse_kl 0.1973 | time 12.21s
Saved weights: trio://run_9w47tdjfjees/sampler_weights/
               opd-deepmath-qwen35-4b-async
# train cost 18.20s
```

`completion tokens mean 128.0` 说明这一条也顶到了 128 的上限；`reverse_kl 0.1973` 是一个正常的量级。smoke 只验证链路，不代表训练效果。

同步版同样能跑：

```bash
.venv/bin/python experiments/general-opd/01-demo-sync.py \
  --steps 1 --batch-size 1 --group-size 1 --max-tokens 64 \
  --sample-size 20 --teacher-base-model Qwen/Qwen3.8-27B \
  --swanlab-mode disabled
```

```text
step 000/1 | datums 1
  completion tokens mean 64.0
  tokens/s 5.3 | reverse_kl 0.1833 | time 12.17s
Saved weights: trio://run_8g4z6s1dlqwv/sampler_weights/
               opd-deepmath-qwen35-4b-sync
```

### 8.5 十步训练

```bash
.venv/bin/python experiments/general-opd/02-demo-async.py \
  --steps 10 --batch-size 4 --group-size 4 --max-tokens 512 \
  --sample-size 100 --teacher-base-model Qwen/Qwen3.8-27B \
  --swanlab-name opd-deepmath-qwen35-4b-async-10steps \
  --swanlab-mode online
```

没配 SwanLab 就把 `--swanlab-mode` 换成 `disabled`，或先 `swanlab login`。

我这次的实际数字：

| Step | `reverse_kl` | completion 均值 | tokens/s | 耗时 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.1478 | 512.0 | 411.0 | 19.93s |
| 1 | 0.1626 | 512.0 | 527.0 | 15.54s |
| 2 | 0.1039 | 512.0 | 525.8 | 15.58s |
| 3 | 0.1174 | 512.0 | 484.0 | 16.93s |
| 4 | 0.1328 | 512.0 | 372.1 | 22.02s |
| 5 | 0.1502 | 512.0 | 441.3 | 18.56s |
| 6 | 0.1144 | 512.0 | 426.1 | 19.23s |
| 7 | 0.1143 | 512.0 | 394.3 | 20.78s |
| 8 | 0.1073 | 512.0 | 492.3 | 16.64s |
| 9 | 0.1407 | 512.0 | 438.5 | 18.68s |

![十步 reverse KL：在 0.10–0.16 之间抖动，没有明显趋势](./assets/05-general-opd/05-reverse-kl-10steps.svg)

*图 5 · 均值 0.1291，最低 0.1039，最高 0.1626；10 步、单 seed，看不出趋势。*

SwanLab 运行：[opd-deepmath-qwen35-4b-async-10steps](https://swanlab.cn/@BioCiao/agentic-rl-lab-opd/runs/mvf6b50z)（保存的权重在 `run_z47bnfr8njnj`）。

### 8.6 全部 completion 都被截断

表格里 `completion 均值` 十步全是 512.0，这不是巧合。我用 base 4B 单独采了一条（不是训练后的 LoRA），结果一样顶到 512：

```text
stop_reason: length
tokens: 512
text chars: 1376
最后一位不是 <|im_end|>，而是 "}{"
```

它开头是：

```text
To evaluate the integral ... using the Cauchy Residue Theorem,
we will follow these steps:

### Step 1: Identify the Singularity
...
### Step 2: Expand the Function into a Laurent Series
...
```

也就是说，模型在写一篇带小标题的解题长文，512 token 时刚写到 Laurent 展开的一半，被硬截断。**OPD 没有长度奖励，也没有“必须写 EOS”的约束**；这一批 completion 里根本没有 EOS，teacher 也就没有机会在 EOS 上给学生信号。这是 `max_tokens` 与模型风格不匹配的典型表现，不是 OPD 公式的问题。

想看到自然结束，可以试：

- 把 `--max-tokens` 提到 1024 或 2048，先确认这个模型在多少 token 内会自己停；
- 或者换一个更简洁的 student / 在 prompt 里明确要求简短；
- 或者在评测时统计 `stop_reason`，把 `length` 的比例当成一个健康指标。

### 8.7 读指标的姿势

不要只看一个 step 的 `reverse_kl_mean`。更有意义的是同时看：

1. **reverse KL 是否在多个 step 上整体趋稳**。10 步、每步 16 条、单 seed，噪声很大；至少跑到 30–50 步再谈趋势。
2. **completion 长度是否突然坍缩**。长度骤降可能是模型学会了早停，也可能是退化。
3. **trainer loss 是否 NaN 或尖峰**。KL advantage 本身有正有负，loss 的绝对值不必单调。
4. **训练前后的独立任务评测**。KL 下降只说明学生更像老师，不自动等于正确率提高；这份 demo 没有评测脚本，要自己用 `final_answer` 写一个。

### 8.8 常见错误

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `model_not_found` / 404 | teacher 用了 PyTRIO 目录里没有的名字 | 先查 `get_supported_models()`，换一个同 tokenizer 的 teacher |
| `Invalid teacher logprobs for completion tokens` | teacher 返回 `None`，或长度和 completion 对不上 | 检查 tokenizer 是否兼容、是否超上下文、切片是否从 `len(prompt_ids)` 开始 |
| `OPD datum fields must have the same length` | `prompt_loss_len` 写成了 P 而不是 P−1 | 按 §5.7 改成 `len(prompt_ids) - 1` |
| `No OPD datums were built` | 所有 completion 都是空 token | 检查 `max_tokens`、stop、模板 |
| 请求超时 | 同步版默认 30 s，冷启动 27B 可能不够 | 用异步版（600 s），或自己 `trio.configure` |
| completion 全是 512 / 1024 | 模型太能写，或 stop 没生效 | 提高上限、改 prompt、统计 `stop_reason` |
| 训练 loss 正常但任务不变好 | KL 下降 ≠ 正确率上升；teacher 也可能错 | 加独立评测，换 teacher / β / 数据 |
| tokenizer 不兼容 | 同一段文字被切成不同 id | 比较 `get_vocab()` 和真实 prompt 的编码，换兼容模型 |

### 8.9 成本

10 步 × 4 题 × 4 条 × 512 token = **81,920 个 completion token**。teacher 还要把每条 `prompt + completion` 再读一遍，按 prompt 中位 89 + completion 512 估算，大约再读 9.6 万 token。学生 4B、老师 27B，成本里 teacher 的 prefill 占很大一块。

这次 10 步总耗时 194 s，平均 19.4 s/步；1 步 smoke 18.2 s。教程明确说 100 步不能按 10 步倍乘估算，因为模型、缓存、并发都会变。想跑长训练，先小步数确认曲线和成本，再放大。

### 8.10 五个练习

1. 把 `--group-size` 从 1 改成 4 / 8：`datums` 应该线性增长；`reverse_kl` 的方差会怎么变？它和 GRPO 的组内基线不是一回事。
2. 把 `--kl-penalty-coef` 设成 0：所有 advantage 变成 0，看 loss 和权重是否还在变。这是验证“梯度确实来自 A”的最快方法。
3. 把 `--max-tokens` 提到 1024，统计 `stop_reason == "length"` 的比例；KL 曲线和 completion 长度会怎么变？
4. 把 `--sampler-refresh-steps` 设成 2：轨迹变成半步 stale，概率比不再等于 1。需要自己加日志才能看到 ratio，但可以先看 KL 和 loss 是否更抖。
5. 用 `final_answer` 写一个 20 行的准确率评测，比较 step 0 和 step 10 的 checkpoint。这是把“KL 下降”翻译成“任务变好”的唯一办法。

## 九、我的思考

### 9.1 OPD 和 GRPO 到底差在哪

| | GRPO（02 / 03 章） | OPD（本章） |
| --- | --- | --- |
| 监督信号 | 规则奖励，0/1 | teacher 的逐 token logprob |
| 需要标签吗 | 需要标准答案 | 不需要 |
| 参照线 | 组内平均分 | teacher 本身；没有组内基线 |
| 信号密度 | 一条回答一个奖励，广播到 token | 每个 token 一个 advantage |
| 额外模型 | 无（同策略） | teacher（可大可小，需 tokenizer 兼容） |
| 主要成本 | rollout + 规则打分 | rollout + teacher prefill |
| 典型失败 | 全对/全错组退化 | teacher 不可靠、截断、tokenizer 不匹配、KL 不降 |

GRPO 的信号是稀疏的、离散的；OPD 的信号是稠密的、连续的。稠密信号听起来更好，但它把“老师对不对”变成了新的瓶颈：老师如果在一个错误的方向上更自信，学生会被拉着走。GRPO 至少还有“答案对不对”这个外部锚点；OPD 没有，它只有老师。

### 9.2 老师不写答案，是优点也是风险

优点是学生的错误路径也能被逐 token 纠正，而不是只在一整条回答的末尾收到一个 0。学生走到某个奇怪的状态时，老师仍然能说“这个 token 我不喜欢、那个 token 我更愿意看到”，这比 SFT 的“照着我的答案抄”更接近“在学生的状态上给建议”。

风险是老师对“学生自己走出来的奇怪状态”未必可靠。老师的 logprob 是在它自己的分布下训练的；学生的一段胡言乱语，老师可能也会给出一个看似合理的偏好，但这个偏好未必指向正确答案。**KL 下降只说明“更像老师”，不说明“更对”**，这是这一章最需要记住的一句话。

### 9.3 截断与 EOS：一个没有奖励的长度问题

这次十步里所有 completion 都顶到 512。OPD 的目标是逐 token 匹配老师，**没有“该停了”的奖励**；如果 rollout 里从来没有出现 EOS，学生就学不到“在合适的位置停”。更麻烦的是，被截断的最后几个 token 是半个公式，teacher 对这些位置的偏好可能也不可靠。

这不是这份代码独有的问题，而是“固定 `max_tokens` + 纯 token 级蒸馏”的组合问题。可行的缓解：

- 先测一下 student 的自然长度分布，把 `max_tokens` 设在 p90 以上；
- 换一个更愿意停的 teacher（它的 EOS 概率更高），或在 prompt 里明确要求简短；
- 在数据侧过滤超长题，避免 prompt 挤占 completion；
- 评测时把 `stop_reason == "length"` 的比例当成健康指标，而不是只看 KL。

### 9.4 group_size 不是免费的方差缩减

GRPO 里 `group_size` 越大，组内基线越稳，优势的方差越小。OPD 里 `group_size` 只是多采几条轨迹，**没有基线**；它增加的是“覆盖更多学生状态”的机会，不是“降低同一条轨迹的噪声”。在固定预算下，`batch_size`（更多题）和 `group_size`（同题更多条）之间怎么分配，是一个值得做消融的问题。

### 9.5 reverse KL 的 mode-seeking 与多样性

最小化 $\mathrm{KL}(\pi_\theta\|\pi_T)$ 会让学生避开老师的低概率区域。好处是学生不会学到老师的“坏习惯”；坏处是学生可能收缩到老师的少数模式，输出多样性下降。对数学解题这种“有一条正确路径就够”的任务，这通常可以接受；对开放式生成，可能要重新考虑 forward KL、KL 混合，或者加熵正则。

### 9.6 一个被忽略的工程点：tokenizer 是硬闸门

OPD 的整个信号建立在“同一个 token id”上。词表大小一样不够，特殊 token 一样也不够，要逐 id 比较。这个检查很便宜，但一旦漏掉，训练不会报错，只会静默地学错。我把它放在跑训练之前，而不是之后。

### 9.7 如果让我改这份代码

- **加一个 `--eval-every`**：用 `final_answer` 和 `math-verify` 在固定子集上算准确率，把“KL 下降”和“任务变好”分开看。
- **记录 `stop_reason` 分布**：现在只记录 token 数，看不出“自然结束”和“被截断”的比例。
- **按 completion 长度归一化**：不同长度的 completion 对总损失的贡献不同。如果要做长度公平的比较，可以试 token 平均，但要小心改变有效学习率。
- **teacher 打分缓存**：同一个 prompt 的多条 completion 共享 prompt 的 prefill；如果 SDK 支持 prefix cache，能省不少 teacher 成本。
- **β 退火**：前期大 β 快速靠近老师，后期小 β 保留学生自己的探索；这次没有做。

### 9.8 换一个任务要改哪里

- **数据**：改 `load_deepmath()` 和 `build_prompt()`。只要能构造出 prompt 就能用；多轮任务直接传完整 `messages`。
- **teacher**：改 `--teacher-base-model` 或 `--teacher-model-path`。先过 tokenizer 闸门，再谈效果。
- **采样分布**：改 `--temperature` / `--top-p` / `--top-k` / `--max-tokens`。改了 $q$，old logprob 的含义也要跟着改。
- **靠拢力度**：改 `--kl-penalty-coef`。先保持 1.0，观察 KL、loss、生成长度。
- **同步 → 异步**：换 `02-demo-async.py`。算法不变，超时更宽，batch 内并发。

这份代码的“通用”之处就在这里：它不依赖答案字段，只依赖 `prompt + completion + teacher logprob`。所以代码、对话、Agent 轨迹都可以接，前提只有两个——能构造 prompt，student 和 teacher 的 tokenizer 兼容。

## 十、待解问题

- [ ] 10 步的 KL 没有下降，是步数太少、单 seed 噪声，还是 512 截断导致信号质量差？跑 50 步、3 个 seed 看看。
- [ ] 用 `final_answer` + `math-verify` 做固定测试集评测：OPD 10 步 / 100 步后，数学正确率到底变没变？
- [ ] `max_tokens` 从 512 提到 1024 / 2048，`stop_reason == "length"` 的比例和 KL 曲线会怎么变？
- [ ] `group_size` 4 vs 8、`batch_size` 4 vs 8，在固定 token 预算下哪个更划算？
- [ ] β = 0.2 / 1.0 / 3.0 的对照：KL 下降速度、loss 稳定性、生成多样性各是什么样？
- [ ] 换同尺寸领域 LoRA 做 teacher（`--teacher-model-path`），和 27B 通用 teacher 比，哪个更有效？
- [ ] prompt 占位计入 `total_active_tokens` 到底会不会稀释梯度？需要看服务端归一化公式，或者做一次受控的 forward 对比。
- [ ] 学生真的在“接受老师的纠正”吗？抽几条 completion 做逐 token 对比，看训练后 teacher 更偏好的 token 是否真的被抬高。
- [ ] 多轮 / Agent 轨迹怎么接？`build_prompt` 接收完整 `messages`，不要把角色信息压成一段普通文本。

## 引用

- **教程**：[Agentic RL Lab](https://datawhalechina.github.io/agentic-rl-lab/)（Datawhale，Apache-2.0）
- **本章原文**：[experiments/general-opd](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/) · 本地 `experiments/general-opd/readme.md`
- **同步版代码**：[01-demo-sync.py](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/general-opd/01-demo-sync.py)
- **异步版代码**：[02-demo-async.py](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/general-opd/02-demo-async.py)
- **数据集**：[AI-ModelScope/DeepMath-103K](https://modelscope.cn/datasets/AI-ModelScope/DeepMath-103K)
- **训练服务**：[PyTRIO](https://pytrio.cn/) · [compute_logprobs](https://docs.pytrio.com/guide/advanced/compute_logprobs) · [损失函数](https://docs.pytrio.com/guide/loss_fn)
- **PyTRIO Skill**：[OPD 能力说明](https://github.com/SwanHubX/pytrio-skill/blob/main/skills/pytrio-skill/references/opd.md) · [Skill 仓库](https://github.com/SwanHubX/pytrio-skill)
- **记录工具**：[SwanLab](https://swanlab.cn/)
- **论文**：[GKD / On-Policy Distillation](https://arxiv.org/abs/2306.13649) · [MiniLLM](https://arxiv.org/abs/2306.08543)
- **验证脚本**：`study/scripts/general-opd/01_reverse_kl_sign.py` · `02_datum_alignment.py` · `03_toy_opd_step.py` · `04_dataset_audit.py`
- **实测记录**：1 步 smoke `run_9w47tdjfjees` · 10 步 `run_z47bnfr8njnj` · [SwanLab](https://swanlab.cn/@BioCiao/agentic-rl-lab-opd/runs/mvf6b50z)

本笔记与示意图采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)。
