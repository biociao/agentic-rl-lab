# 05b · General OPD 训练实战：把 KL 翻译成准确率

> **Datawhale 组队学习 Task05** · 2026-11-30 ~ 12-01  
> **课程资料**：[General OPD 原文](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/) · [05 机制笔记](./05-general-opd.md) · [compute_logprobs 文档](https://docs.pytrio.com/guide/advanced/compute_logprobs)  
> **我的笔记**：[源码](https://github.com/biociao/agentic-rl-lab/blob/study/study/notes/05b-general-opd-training.md) · [在线阅读](https://biociao.github.io/agentic-rl-lab/notes/05b-general-opd-training) · [博客镜像](https://biochao.cc/agentic-rl/05b-general-opd-training/)

## 一、这一节要回答什么

[05 章](./05-general-opd.md)已经把 OPD 的数据流拆到了每一行：学生采样、老师对同一条轨迹算 logprob、reverse KL 变成 advantage、`importance_sampling` 更新。那一节最后留了三个没有回答的问题：

1. 十步的 `reverse_kl` 在 0.10–0.16 之间抖，**到底是步数不够、噪声太大，还是信号本身有问题？**
2. 所有 completion 都顶到 `max_tokens=512`，**学生的答案正确率到底变没变？**
3. 教程说“KL 下降不等于任务变好”，**那要怎么把这句话变成一个可测量的实验？**

Task05 的关键词是“训练实战与对比分析”。实战不是把 `--steps 10` 改成 `--steps 100`，而是先把**评测**补齐，再让每一组对照只改一个变量。这一节做三件事：

- 写一个能复用的 DeepMath 评测器：抽取 `\boxed{}`、用 `math_verify` 判等价、报告置信区间；
- 跑一条 30 步的 OPD 学习曲线，每 10 步存一个 checkpoint，比较 base / step10 / step20 / step30；
- 做三组单变量对照：β、sampler 刷新间隔、teacher 选择，并和 GRPO / SFT 的信号结构做对照。

> **先给结论**：在这套设置下，**30 步 OPD 没有让 60 道评测题的准确率出现统计上可靠的提升**（base 66.7%，step10 56.7%，step20 70.0%，step30 61.7%）；把 β 从 0.2 调到 3.0 也几乎不改变准确率。但 **OPD 并不是“没学”**：固定题集 KL 从 0.1275 一路降到 0.0926（step30），学生确实在靠近 teacher——只是训练日志里每步 4 条轨迹的 KL 把这个信号淹没了。结论是：**优化目标在动，任务收益却测不出来；换一个更稳的 KL 指标，才能看到真实的学习量。** 具体数字见 §4–§7。

## 二、实验设计：先保证可比

### 2.1 为什么不用“随机 100 题”直接评

05 章的十步实验用的是 `--sample-size 100`，也就是从 DeepMath 第一个分片里随机抽 100 道题训练。DeepMath 的难度均值是 6.29（1–9.5），随机抽出来的题以 5–7 分为主。Qwen3.5-4B 在这种题上的零样本正确率很低，评测会落在地板附近：30 道题里对 2 道和对 4 道，看起来翻倍，其实都在噪声里。

所以这一节把范围收窄到 **difficulty ≤ 4** 的子集：

| 用途 | 构造方式 | 数量 |
| --- | --- | --- |
| 训练集 | `shuffle(seed=42)` 后过滤 `difficulty ≤ 4`，取前 300 条 | 300 |
| 评测集 | 同一过滤结果，从下标 500 开始取 60 条 | 60 |

两个集合不重叠，且评测集在训练开始前就固定下来。代价是结论只对“简单题”成立；这是有意的取舍，后面 §11 会把它写进限制。

### 2.2 评测协议

评测器和训练用同一套 prompt 模板（`question + "\n\n" + boxed 指令`、`enable_thinking=False`），只把解码换成可复现的设置：

| 项 | 值 | 理由 |
| --- | --- | --- |
| 解码 | `temperature=0` | 同一 checkpoint 重复评两次结果一致 |
| `max_tokens` | 4096 | 05 章在 1536 时有一半 completion 被截断 |
| stop | 模型自己的 EOS | 让模型自己决定何时结束 |
| 判分 | 最后一个 `\boxed{...}` + `math_verify` | 数学等价，不是字符串相等 |
| 规模 | 60 题 | 单次评测约 5–7 分钟；配对比较比绝对精度更有信息量 |

> 注：stop token 是 `<|im_end|>`。把它直接写进 GFM 表格会把 `|` 当成列分隔符，所以放在表外。

### 2.3 训练协议

主实验在官方 async demo 的数据流上只改了三处：数据过滤、`max_tokens`、checkpoint 间隔。

| 参数 | 值 |
| --- | --- |
| student | `Qwen/Qwen3.5-4B`，LoRA rank 32 |
| teacher | `Qwen/Qwen3.8-27B`，冻结，只算 logprob |
| steps | 30 |
| batch × group | 2 × 2（每步 4 条 completion） |
| `max_tokens` | 3072 |
| `kl_penalty_coef` | 1.0 |
| learning rate | 4e-5 |
| `sampler_refresh_steps` | 1 |
| checkpoint | step 10 / 20 / 30 |

### 2.4 对照矩阵

| 组 | 变量 | 固定项 | 目的 |
| --- | --- | --- | --- |
| 主曲线 | steps = 10 / 20 / 30 | β=1.0，refresh=1，27B teacher | 准确率随训练怎么变 |
| β | 0.2 / 1.0 / 3.0 | 15 步，其余同上 | 靠拢力度换来了什么 |
| staleness | refresh = 1 / 8 | 15 步，β=1.0 | on-policy 这个前提值多少钱 |
| teacher | 27B / 4B（自己） | 3–6 步，β=1.0 | 信号是不是真的来自 teacher |

所有实验都用 `study/scripts/general-opd/06_train_compare.py`，它复刻了 `02-demo-async.py` 的数据流，额外记录 `stop_reason`、EOS 率，并按间隔保存 checkpoint。

## 三、评测器：从一条 completion 到 0/1

### 3.1 三个必须处理的边界

一条 completion 要变成 0/1，中间有三处容易出错：

1. **模型可能写多个 `\boxed{}`**。草稿里试错、最后再给答案很常见；取第一个会把过程量当答案。评测器取**最后一个**。
2. **`\boxed{}` 里可能有嵌套括号**。`\boxed{\frac{1}{2}}` 的正确切片是 `\frac{1}{2}`，不是 `\frac{1`。要按花括号配对，而不是找第一个 `}`。
3. **模型可能根本没写 `\boxed{}`**。这时不能默认判错就完事，要单独统计“抽取失败率”；它是 prompt 遵循度的指标，不是准确率的一部分。

`05_eval_deepmath.py` 里的抽取函数：

```python
def extract_boxed(text: str) -> str | None:
    pos = -1
    for marker in ("\\boxed{", "\\boxed {", "\\fbox{"):
        j = text.rfind(marker)
        if j > pos:
            pos = j
            start = j + len(marker)
    if pos < 0:
        return None

    depth = 1
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2          # 跳过转义字符，避免 \{ \} 被当成括号
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return None
```

### 3.2 为什么必须用 `math_verify`

DeepMath 的 `final_answer` 长这样：

```text
\dfrac{5}{11}
2\pi i
\frac{1}{2013}
0
```

学生的输出可能是 `5/11`、`\frac{5}{11}`、`0.4545...`，也可能是 `\dfrac{5}{11}`。字符串比较会把前三种都判错。`math_verify` 会把两边 parse 成符号表达式再判等价：

```python
pred_n = normalize_answer(pred)   # \dfrac → \frac、去 $、压空白
gold_n = normalize_answer(gold)
if pred_n == gold_n:
    return True
return bool(math_verify(math_parse(pred_n), math_parse(gold_n)))
```

先做一次字符串归一化再交给 `math_verify`，是因为 `math_verify` 对 `\dfrac`、多余空格、结尾句号的容忍度并不稳定；这一步很便宜，能消掉一类假阴性。

### 3.3 本地先测抽取器

抽取器不依赖网络，可以先在本地把边界情况跑一遍：

```bash
uv run python - <<'PY'
import importlib.util
spec = importlib.util.spec_from_file_location(
    "ev", "study/scripts/general-opd/05_eval_deepmath.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

cases = [
    (r"so \boxed{42}", "42"),
    (r"first \boxed{1} then \boxed{\frac{3}{4}}", r"\frac{3}{4}"),
    (r"\boxed{\dfrac{a}{b}}", r"\dfrac{a}{b}"),
    (r"\boxed{\{1,2,3\}}", r"\{1,2,3\}"),
    (r"no box", None),
]
for text, want in cases:
    got = m.extract_boxed(text)
    assert got == want, (text, got, want)
print("all ok")
PY
```

### 3.4 60 题能分辨多大的差异

60 题的准确率标准误在最坏情况（p=0.5）约为 $\sqrt{0.25/60}=6.5\%$。两个独立 checkpoint 的差值标准误约 9 个百分点，**这意味着“涨了 5pp”在 60 题上完全可能是噪声**。

所以评测报告三样东西，而不是一个孤零零的准确率：

- 准确率 + Wilson 95% 区间；
- **配对表**：同一道题上 base 对 / 训练后错、base 错 / 训练后对的 2×2 计数；
- 配对 McNemar 精确检验的 p 值。

配对比较消掉了“题目难度”这层方差，比两个独立比例的直接相减更灵敏。如果 60 题里只有 3 道从错变对、1 道从对变错，McNemar 的 p 大约 0.6——那就不该写“提升了 3 个百分点”。

### 3.5 截断是评测的一部分，不是脏数据

05 章发现 512 token 时所有 completion 都被截断。评测器把 `stop_reason != "stop"` 的比例单独记下来，因为它同时影响两件事：

- **训练**：被截断的 completion 没有 EOS，学生学不到“什么时候停”；最后几个 token 是半个公式，teacher 的偏好也不可靠。
- **评测**：被截断的 completion 往往还没写 `\boxed{}`，会被记成“抽取失败”，从而低估准确率。

所以后面每个表都同时给 `acc`、`extract`、`trunc` 三列。只报 acc 而不报后两列，等于把评测器的缺陷藏进模型分数里。

## 四、主实验：30 步 OPD 的学习曲线

### 4.1 训练日志：KL 没有趋势，长度和 EOS 在抖

主实验 30 步，每步 2 题 × 2 条，`max_tokens=3072`。逐步的 `reverse_kl_mean` 如下：

| 指标 | 数值 |
| --- | ---: |
| 均值 | 0.1159 |
| 最低 / 最高 | 0.0655 / 0.1814 |
| 步间标准差 | 0.0310 |
| 前 10 步均值 | 0.1104 |
| 后 10 步均值 | 0.1099 |
| 线性斜率 | −0.000094 / 步 |
| 平均 EOS 率 | 0.68 |
| completion 平均长度 | 1996 token |

![30 步 OPD：KL 在 0.07–0.18 之间抖动，没有下降趋势](./assets/05b-general-opd/01-main-curve.svg)

*图 1 · 三栏分别是每步 reverse KL、EOS 率、completion 长度。30 步、4 条/步，曲线主要由“这一步抽到哪 4 条轨迹”决定。*

这不是“KL 降得很慢”，而是**看不出下降**。前 10 步和后 10 步的均值几乎一样（0.1104 vs 0.1099）。

但这是**训练日志的 KL**。固定题集 KL（§4.4）从 0.1275 降到 0.0926，说明学生确实在靠近 teacher；两套指标的差别不在模型，而在“每步只采 4 条”的测量噪声。**同一段训练，换一个观测方式，结论会从“没学”变成“在学，但没转化为准确率”。**

一个容易误读的地方：日志里的 `opd/reverse_kl_std` 是 token 级标准差，除以 $\sqrt{\text{tokens}}$ 会得到约 0.0067 的“朴素标准误”；但步间均值的真实标准差是 0.0310，**是它的 4.5 倍**。原因很简单：一条 completion 里的 token 高度相关，8,000 个 token 并不等于 8,000 个独立样本，有效样本数更接近“4 条 completion”。所以**不要用 token 数当分母去算 KL 的置信区间**。

### 4.2 准确率：60 题上的配对比较

| checkpoint | acc | 95% CI | extract | trunc | 平均长度 |
| --- | ---: | --- | ---: | ---: | ---: |
| base | 66.7% (40/60) | 54.1–77.3% | 80.0% | 20.0% | 2030 |
| step 10 | 56.7% (34/60) | 44.1–68.4% | 78.3% | 26.7% | 2144 |
| step 20 | 70.0% (42/60) | 57.3–80.2% | 83.3% | 18.3% | 2052 |
| step 30 | 61.7% (37/60) | 49.0–72.9% | 76.7% | 23.3% | 2102 |

![60 道简单题上的准确率：base 与三个 checkpoint](./assets/05b-general-opd/02-accuracy.svg)

*图 2 · 误差棒是 Wilson 95% 区间；60 题的区间宽度约 ±11pp。*

配对比较（同一道题，base vs checkpoint）：

| 对比 | Δacc | base 对→错 | base 错→对 | McNemar p |
| --- | ---: | ---: | ---: | ---: |
| base → step 10 | −10.0pp | 8 | 2 | 0.109 |
| base → step 20 | +3.3pp | 2 | 4 | 0.688 |
| base → step 30 | −5.0pp | 7 | 4 | 0.549 |

三个 checkpoint 不是单调的：step 10 比 base 低 10pp，step 20 又高回来。**这不像“训练逐渐变好”，更像“每次 eval 抽到的那 60 道题 + 模型的小幅扰动”共同决定结果。** 60 题、单 seed，本来就不足以分辨 5–10pp 的差异。

一个更宽容的口径是“只在抽取成功的题上算准确率”：base 是 40/48 = 83.3%，step 20 是 42/50 = 84.0%。也就是说，**大部分错误不是“算错”，而是“没在 4096 token 内写出 `\boxed{}`”**。这直接把问题指向长度和 EOS，而不是数学能力。

### 4.3 逐题看：三种典型失败

翻 60 道题的逐题记录，错误大致分三类，每一类都对应一个工程问题：

**第一类：答案对了，但停不下来。** 有一道题的 completion 在写出 `\boxed{2601}` 之后开始重复：

```text
\boxed{2601}

\boxed{2601}

\boxed{2601}
...
```

一直重复到 4096 token 被截断，最后一个 `\boxed{` 还没闭合，抽取器返回 `None`，判错。这不是数学错误，是**模型没有学会在答案后输出 EOS**。05 章的十步实验里所有 completion 都在 512 截断，模型从来没有在训练里见过“答案 + EOS”的完整轨迹，这类退化就会延续下来。

**第二类：数学等价，但 `math_verify` 没化简出来。** 例如：

```text
gold: 1 + \sqrt[3]{\frac{45 + \sqrt{2013}}{18}} + \sqrt[3]{\frac{45 - \sqrt{2013}}{18}}
pred: 1 + \sqrt[3]{\frac{5}{2} + \frac{\sqrt{2013}}{18}} + \sqrt[3]{\frac{5}{2} - \frac{\sqrt{2013}}{18}}
```

`45/18 = 5/2`，两式完全相等，但 `math_verify` 没有做这个化简，判成错。所以 **66.7% 是一个下界**，不是精确值。评测器可以针对这类根式加一条 `sympy.simplify(pred - gold) == 0` 的兜底，但会引入新的误判，这一轮没有做。

**第三类：答案依赖上下文。** 比如题目问“判断 B 与 K 的关系”，gold 是 `B = K`，学生写 `\boxed{Yes}`。从数学上“B = K”确实意味着“是”，但判分器只认表达式，不认语义。这类题占比不高，但说明**用最终表达式判分，对“证明/判断”类题目天然不友好**。

### 4.4 KL 和准确率对不上

把四个点（base、step10、step20、step30）放在一起看：

| checkpoint | 固定题集 KL（20 题） | acc（60 题） |
| --- | ---: | ---: |
| base | 0.1275 ± 0.0129 | 66.7% |
| step 10 | 0.1049 ± 0.0101 | 56.7% |
| step 20 | 0.1005 ± 0.0101 | 70.0% |
| step 30 | 0.0926 ± 0.0099 | 61.7% |

固定题集 KL 的评测方式见 §4.5：对同样 20 道题各采一条 greedy completion，用 teacher 对同一条轨迹算 logprob，报告 per-prompt 平均 $r_t$。它比训练日志稳，但仍不等于任务准确率。

固定题集 KL 在稳定下降：0.1275 → 0.1049 → 0.1005 → 0.0926，30 步累计降了 27%；**学生确实在靠近 teacher**。但同一批 checkpoint 的准确率是 56.7% / 70.0% / 61.7%，没有跟着单调上升。也就是说：**KL 的下降是真的，准确率的提升测不出来。** 这不是“KL 没用”，而是“KL 只说明更像 teacher；像 teacher 是否等于更会做题，取决于 teacher 与任务的对齐程度”。

### 4.5 一个低方差的 KL 代理：固定题集

训练日志的 KL 每步只基于 4 条 completion，噪声太大。为了得到一条可比的曲线，我加了 `05b_eval_kl.py`：

```text
固定 20 道题
  → 每个 checkpoint 各采 1 条 greedy completion
  → teacher 对同一条 token 序列算 logprob
  → r_t = student_logprob − teacher_logprob
  → 报告 per-prompt 平均 r 与 token 加权平均 r
```

base 的结果：

```text
n = 20
mean_r_per_prompt = 0.1275
std_per_prompt    = 0.0578
stderr            = 0.0129
token_weighted_r  = 0.1272
mean_tokens       = 987.9
eos_rate          = 0.15
```

它的标准误是 0.013，比训练日志的步间标准差 0.031 小一半多。**如果你要画“KL 随训练下降”的曲线，应该画这个，而不是 `opd/reverse_kl_mean`。** 代价是它测的是 greedy 轨迹上的 KL 代理，不是严格的 on-policy 期望；两者在 temperature=1 时才会重合。

## 五、对照一：β 扫描

### 5.1 设置

固定 15 步、batch 2 × group 2、`max_tokens=3072`、27B teacher，只改 `--kl-penalty-coef`：0.2 / 1.0 / 3.0。β=1.0 的 15 步直接取自主实验的前 15 步。

### 5.2 训练日志

| β | KL 均值 | 前 5 步 | 后 5 步 | 平均 EOS | completion token | 秒/步 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 0.1159 | 0.1211 | 0.1226 | 0.77 | 125,065 | 67.8 |
| 1.0 | 0.1173 | 0.1184 | 0.1313 | 0.73 | 120,168 | 66.3 |
| 3.0 | 0.1229 | 0.1264 | 0.1264 | 0.67 | 129,835 | 77.8 |

三组的“前 5 步 → 后 5 步”都没有下降：0.2 组从 0.1211 到 0.1226，1.0 组从 0.1184 到 0.1313，3.0 组持平在 0.1264。

![β=0.2 / 1.0 / 3.0 的 KL 曲线几乎重合](./assets/05b-general-opd/03-beta.svg)

*图 3 · 三条曲线的均值和形状几乎一样；β 没有改变 KL 的水平，也没有改变它的趋势。*

### 5.3 为什么 β 没起作用

这是这一节最反直觉的发现。05 章的 toy 实验（纯梯度下降）里，β 越大，学生越快贴住老师；但真实训练里 β 从 0.2 到 3.0（15 倍）几乎不改变 KL。原因在优化器：

- toy 实验用的是 $p \leftarrow p - \eta \beta r$，更新幅度线性依赖 β；
- 真实训练用的是 **Adam**。Adam 的更新是 $\eta \cdot \hat{m}/(\sqrt{\hat{v}}+\epsilon)$，当梯度整体乘上 β 时，$\hat{m}$ 和 $\sqrt{\hat{v}}$ 同时乘 β，**比值几乎不变**。β 被自适应缩放吸收了。

所以在这套代码里，**β 不是一个有效的“靠拢力度”旋钮**。想让学生更快靠近老师，应该调 learning rate、步数，或者换一个更强的 teacher；调 β 主要是在调“token 之间优势的相对权重”，而不是整体步长。

> 这不是说 β 没用。如果同时有多个损失项（比如 OPD + GRPO + 熵正则），β 决定 OPD 项在总梯度里的相对权重，那时它仍然重要。但在“只有 OPD 一项 + Adam”的设置里，它几乎是一个无效参数。

### 5.4 β 对准确率的影响

| β | acc | 95% CI | extract | trunc | 平均长度 | 配对 Δ vs base |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0.2 | 58.3% (35/60) | 45.7–69.9% | 81.7% | 18.3% | 2112 | −8.3pp（7 对→错、2 错→对，p=0.180） |
| 3.0 | 58.3% (35/60) | 45.7–69.9% | 71.7% | 28.3% | 2395 | −8.3pp（7 对→错、2 错→对，p=0.180） |

> **一个口径问题**：β=1.0 这一臂没有单独存 15 步 checkpoint，所以准确率只对照了 β=0.2 与 3.0；β=1.0 的 KL 曲线取自主实验前 15 步（与另外两组同数据、同 seed、同步数）。这不是完美的三臂对照，但足够回答“β 是否改变量级”。

三组 β 的准确率几乎一样（58.3%），但 **β=3.0 的 completion 明显更长（2395 vs 2112），截断率从 18.3% 涨到 28.3%**。也就是说，β 没有改变“学得多像”，却改变了“写得多长”：更大的 advantage 放大了 token 级偏好的差异，模型在风格上走得更远，但没换来准确率。

这一轮 β 的结论可以写成两句话：

- 在“只有 OPD + Adam”的设置里，**β 不是有效的靠拢力度旋钮**；想改变 KL 下降速度，调学习率或步数。
- β 仍然会改变**长度 / 截断**这类行为指标，所以不能把它当成完全无效的参数；如果训练后发现 completion 变长，先检查 β 是不是设大了。

另外要提醒一个评测口径的坑：β=0.2 和 3.0 的 checkpoint 都把某道选择题的答案从 `a` 写成了 `(a)`，最初被判错。修正归一化后各加 1 题（34 → 35）。**训练会改变答案的书写格式，判分器必须对格式漂移不敏感**，否则会把“风格变化”误判成“能力下降”。

## 六、对照二：on-policy vs stale

### 6.1 设置

固定 15 步、β=1.0，只改 `--sampler-refresh-steps`：1（每步刷新，严格 on-policy）vs 8（每 8 步刷新一次，轨迹逐渐 stale）。

### 6.2 结果

| refresh | 训练 KL 均值 | 训练 KL std | 固定题集 KL | 平均 EOS | acc | trunc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.1212 | 0.0346 | 0.1008 ± 0.0081 | 0.72 | 68.3% (41/60) | 23.3% |
| 8 | 0.1226 | 0.0383 | 0.0972 ± 0.0085 | 0.68 | 63.3% (38/60) | 26.7% |

![refresh=1 与 refresh=8 的 KL 曲线](./assets/05b-general-opd/04-stale.svg)

*图 4 · refresh=1 与 refresh=8 的 KL 曲线高度重合；15 步内看不出“stale 更差”。*

### 6.3 stale 到底改变了什么

刷新间隔为 1 时，采样和更新之间没有发生参数变化，`importance_sampling` 里的概率比在数值上等于 1。也就是说，**这个 demo 的 IS 修正基本是“备而不用”**；损失退化成 $-\sum_t A_t$，梯度只从 $\log\pi_\theta$ 流过。

把间隔调到 8 之后，同一批 rollout 会被用于多次更新，ratio 不再等于 1。这时：

- IS 修正开始真正起作用，但它的方差随间隔增大；
- 轨迹来自旧策略，学生在新策略下会访问到的状态没有被覆盖，正是 OPD 想避免的分布偏移；
- 如果 ratio 偏离 1 太远，`importance_sampling` 没有裁剪，更新会不稳定（这也是 PPO/CISPO 存在的原因）。

三组对比放在一起：

| 对比 | Δacc | 对→错 | 错→对 | McNemar p |
| --- | ---: | ---: | ---: | ---: |
| base → on-policy 15 | +1.7pp | 4 | 5 | 1.000 |
| base → stale 15 | −3.3pp | 6 | 4 | 0.754 |
| on-policy 15 → stale 15 | −5.0pp | 7 | 4 | 0.549 |

方向是对的：on-policy 比 stale 高 5pp，stale 的截断率也更高（26.7% vs 23.3%）。但 60 题上这个差值的 McNemar p=0.549，**不能声称“stale 显著更差”**。

更有意思的是固定题集 KL：stale 是 0.0972，反而比 on-policy 的 0.1008 更低。差值 0.0036 远小于 0.008 的标准误，属于噪声；但它再次说明 **KL 不能给准确率排序**——两个 checkpoint 的 KL 几乎一样，准确率却差 5pp。

原因不是“stale 无害”，而是 15 步、4 条/步的预算下，8 步内权重变化本来就小，旧轨迹仍然接近当前策略；再加上 60 题的噪声，测不出差别。要看到 stale 的代价，需要更大的学习率、更长的训练，或对同一批 rollout 做多次更新——那时 ratio 才会明显偏离 1。

## 七、对照三：teacher 选择

### 7.1 一个必要的负对照：teacher = student

如果 teacher 就是 student 自己（同一个 `Qwen/Qwen3.5-4B`、不加载任何 LoRA），那么每一步的

$$
r_t = \log \pi_\theta(y_t) - \log \pi_T(y_t) = 0,
\qquad A_t = 0.
$$

梯度为 0，权重不动，KL 应该恒等于 0。这个实验不产生任何“训练效果”，但它能证明一件事：**前面的变化确实来自 teacher 与 student 的差异，而不是优化器、数据或日志的伪影。**

跑 3 步的结果（`max_tokens=1024`，每步 2 题 × 2 条）：

| step | `reverse_kl_mean` | token 级 `std` | completion 长度 | EOS 率 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | −0.00076 | 0.0162 | 990 | 0.50 |
| 1 | +0.00025 | 0.0157 | 1024 | 0.00 |
| 2 | +0.00074 | 0.0254 | 1024 | 0.00 |

3 步共 12,153 个 completion token，耗时 102 s。三步的均值在 $10^{-3}$ 量级，而 27B teacher 的 KL 均值在 $10^{-1}$ 量级——**差了约两个数量级**。token 级 `std` 仍有 0.016–0.025，那是不同推理路径 / batch 带来的数值噪声；平均到几千个 token 后，均值回到 0 附近。

这正好说明两件事：

- **信号确实来自 teacher 与 student 的差异**，不是优化器、数据或日志的伪影；teacher = student 时，OPD 什么也学不到。
- **token 级标准差不能直接当 KL 的误差棒**：单个 token 的 $r_t$ 可以抖到 ±0.02，但均值可以稳到 $10^{-4}$。反过来，训练日志里 4 条 completion 的均值又会因为 completion 之间的差异抖到 0.03（§4.1）——**“token 级”“completion 级”“step 级”是三种不同的噪声尺度，不能混着用。**

### 7.2 teacher 不是“正确答案”

27B teacher 比 4B student 强，但它也会错。OPD 的目标是让学生在每个 token 上更像 teacher，而不是“更对”。这两件事在 teacher 不可靠时会分叉：

- teacher 对某个错误分支很自信 → 学生被拉向错误分支；
- teacher 对某个正确的冷门解法给低概率 → 学生被推离正确解法；
- teacher 的 tokenizer 与 student 不兼容 → 整个信号没有意义（05 章 §5.5 的闸门）。

所以“换更大的 teacher”不自动等于“更好的学生”。这一轮没有做 teacher 正确率的独立评测，是一个明确的缺口（见 §12）。

## 八、和 GRPO / SFT 的对比

### 8.1 机制对比

| | SFT / 离线蒸馏 | GRPO | OPD |
| --- | --- | --- | --- |
| completion 来源 | 固定数据 / teacher 预生成 | 当前 student 采样 | 当前 student 采样 |
| 监督信号 | 目标 token 的交叉熵 | 一条回答一个 0/1 reward，广播到 token | 每个 token 一个 teacher logprob 差 |
| 需要标准答案 | 需要 | 需要 | **不需要** |
| 基线 | 无 | 组内平均 reward | teacher 本身，没有组内基线 |
| 信号密度 | 每 token 一个软目标 | 每序列一个标量 | 每 token 一个连续值 |
| 额外成本 | 准备数据 | rollout + 规则打分 | rollout + teacher prefill |
| 典型失败 | exposure bias、分布偏移 | 全对/全错组退化 | teacher 不可靠、截断、KL 不降 |

### 8.2 信号密度不等于信号质量

GRPO 的一条 completion 只有一个奖励，再复制到每个 token；OPD 是每个 token 一个 $r_t$。直觉上 OPD 的“信息量”大得多，但这一轮的结果说明：**密度高不等于有效**。

- GRPO 的 0/1 奖励至少有一个外部锚点：答案对不对。
- OPD 的 $r_t$ 只有 teacher 这个锚点；teacher 的错误会逐 token 传给学生。
- 在 30 步、120 条轨迹的预算下，OPD 的稠密信号并没有转化为可测的准确率提升。

### 8.3 和 02 章 GRPO 的数字不能直接比

02 章的 GRPO 实验是在 GSM8K 上、用 4B student、10 步、`max_tokens=512` 跑的；这一节是 DeepMath 简单子集、30 步、`max_tokens=3072`。任务、数据、步数、长度都不同，**把两边的准确率放在一张表里比较是没有意义的**。这里只比机制和成本结构，不比绝对数字。

如果要做真正的 apples-to-apples 对比，需要：同一份 prompt、同一个 student、同样的 token 预算、同一套评测器，分别跑 GRPO（需要 `final_answer`）和 OPD（不需要）。这是 §12 的第一条待解问题。

## 九、成本账

### 9.1 主实验

| 项 | 数值 |
| --- | ---: |
| steps | 30 |
| 每步 completion | 2 × 2 = 4 条 |
| completion token 总数 | 239,546 |
| 平均长度 | 1,996 token |
| 总耗时 | 1,994 s（33 分钟） |
| 平均每步 | 66.1 s |
| 端到端吞吐 | ≈ 120 token/s |

成本由三块组成，且都随 `max_tokens` 线性增长：

1. **student rollout**：239.5k completion token；
2. **teacher prefill**：对每条 `prompt + completion` 再读一遍，约 240k + prompt token；
3. **forward/backward**：239.5k token 的训练前向与反向。

`max_tokens` 是最贵的旋钮：从 512 提到 3072，单步成本约 6 倍；batch × group 再线性放大。30 步、4 条/步的 24 万 token，只够在 60 道题上分辨 10pp 级别的差异——这就是小预算 OPD 的现实。

### 9.2 全部实验

| 实验 | steps | completion token | 耗时 |
| --- | ---: | ---: | ---: |
| 主曲线 β=1.0 | 30 | 239,546 | 33 min |
| β=0.2 | 15 | 125,065 | 17 min |
| β=3.0 | 15 | 129,835 | 19 min |
| on-policy 15 步对照 | 15 | 128,744 | 15 min |
| stale refresh=8 | 15 | 122,499 | 17 min |
| self-teacher | 3 | 12,153 | 1.7 min |
| 评测（每次 60 题） | — | ≈ 120k / 次 | 5–7 min |

## 十、工程坑

### 10.1 评测侧

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `extract` 很低但 acc 不低 | 模型没写 `\boxed{}`，或写到一半被截断 | 同时看 `trunc`；先修长度，再谈准确率 |
| 数学等价被判错 | `math_verify` 没化简根式/分式 | 加 `sympy.simplify` 兜底，或人工抽检 |
| 同一 checkpoint 两次结果不同 | 用了 `temperature>0` | 评测固定 greedy |
| 评测集泄漏 | 训练集和评测集都从 `shuffle` 后同一段取 | 用 offset 明确切开，或换分片 |
| 60 题“显著提升” | 没有做配对检验 | 报 McNemar，不报两个独立比例 |

### 10.2 训练侧

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `model_not_found` | teacher 名字不在 PyTRIO 目录 | 先 `get_supported_models()` |
| `Invalid teacher logprobs` | tokenizer 不兼容 / 超上下文 / 切片错 | 05 章 §5.5 的 tokenizer 闸门 |
| `OPD datum fields must have the same length` | `prompt_loss_len` 写成 P 而不是 P−1 | 改成 `len(prompt_ids) - 1` |
| checkpoint 加载 404 | `create_sampling_client(model_path=...)` 缺 `base_model`，或路径写错 | 同时传 `base_model`，用 `list_user_checkpoints()` 核对 |
| checkpoint 过期 | 默认 TTL 有限 | 存的时候传 `ttl_seconds` |
| 训练 loss 正常但模型没变 | 4 条/步 + 低 LR + 30 步，更新太小 | 先看固定题集 KL，再看 acc |

### 10.3 实验设计侧

- **单 seed 不能下结论**：这一轮的 step10 → step20 差了 13pp，其中大部分是采样噪声。至少 3 个 seed 才能谈趋势。
- **不要用训练日志的 KL 画“学习曲线”**：每步 4 条 completion，步间标准差 0.031，比真实学习信号大一个量级。
- **不要跨 `max_tokens` 比 KL**：completion 长度变了，$r_t$ 的分布也变了；512 和 3072 的 KL 不可比。
- **checkpoint 不是越晚越好**：step10 比 base 低 10pp，step20 又高回来；选 checkpoint 要用独立评测，不能看最后一步。

## 十一、我的结论

### 11.1 这一轮到底学到了什么

1. **评测先于调参。** 没有 `acc / extract / trunc` 三列，KL 曲线可以被任意解读；有了这三列，才知道“错误”里有多少是没写答案、有多少是算错。
2. **30 步 OPD 在这套设置下没有可靠提升。** base 66.7%，step20 70.0%，step30 61.7%；配对 p 分别是 0.688 和 0.549；step10 甚至低 10pp。60 题、单 seed，分辨不了 5–10pp 的效应，但四个点没有呈现单调上升，这一点本身是稳定的。
3. **KL 在下降，但训练日志看不出来；β 也不改变它。** 固定题集 KL 从 0.1275 降到 0.0926（−27%），学生确实更像 teacher；训练日志的每步 KL 却持平在 0.11，因为每步只采 4 条。β 从 0.2 到 3.0 曲线重合，Adam 把 β 的缩放吸收了。on-policy 15 步 68.3% vs stale 63.3%，方向对但 p=0.549；stale 的固定题集 KL 反而略低。**在小预算下，连“on-policy”这个前提的收益都测不出来。**
4. **真正的瓶颈是轨迹质量，不是 KL 系数。** 20% 的 completion 在 4096 token 内没写出答案；有的模型写出正确答案后开始重复 `\boxed{}` 直到截断。这些是 EOS / 长度问题，不是数学问题。
5. **OPD 的适用条件比“有个 teacher”更苛刻。** 需要：tokenizer 兼容、teacher 在目标能力上确实更强、能承担长 completion 的 on-policy rollout、有独立评测。缺一个，训练就会“看起来在跑，实际没学”。

### 11.2 什么时候该用 OPD

- 你有**大量无标签 prompt**，但有一个更强的同 tokenizer teacher；
- 你关心的是**学生自己的错误路径**被纠正，而不是背固定答案；
- 你能承担每条 completion 的 teacher prefill，并且 completion 能自然结束（有 EOS）；
- 你有独立评测，能区分“更像 teacher”和“更对”。

反过来，如果只是想让模型在 2 天内涨几个点，SFT / 拒绝采样微调通常更便宜、更可控；OPD 的优势在“on-policy 的状态覆盖”，不在“样本效率”。

### 11.3 如果只记一句话

**KL 下降是必要不充分条件；更麻烦的是，小 batch 下你甚至看不出它在下降。** 先把评测和轨迹质量（EOS、长度）修好，再用固定题集 KL 看学习量，而不是每步 4 条轨迹的日志。

## 十二、待解问题

- [ ] **把评测扩到 150–200 题**：60 题的 95% CI 约 ±11pp，不足以分辨这一轮看到的 3–10pp 差异。
- [ ] **跑 3 个 seed**：现在 step10 与 step20 的 13pp 摆动，分不清是训练不稳定还是采样噪声。
- [ ] **把步数提到 100–300**：30 步、120 条轨迹可能只是“还没开始学”；需要看 KL 和 acc 在更长尺度上的趋势。
- [ ] **学习率扫描**：4e-5 是官方默认值，但对 LoRA + Adam，可能不是这个任务的最优值。
- [ ] **固定题集 KL 的完整曲线**：这一轮只测了 4 个点，应该每个 checkpoint 都测，和 acc 做相关。
- [ ] **teacher 正确率**：27B 在同样 60 题上到底多少分？如果 teacher 也只有 75%，学生的天花板就不高。
- [ ] **同尺寸领域 teacher**：用一个训练过的 4B LoRA 做 teacher，和 27B 通用 teacher 比，哪个更有效。
- [ ] **GRPO 的 apples-to-apples**：同一份 DeepMath 简单子集、同一评测器、同样 token 预算，跑 GRPO 对照。
- [ ] **长度控制**：在 prompt 里明确要求简短，或加 EOS / 长度奖励，看 `trunc` 能否从 20% 降到 5% 以下。
- [ ] **全难度评测**：这一轮只评了 difficulty ≤ 4；全难度的结论可能完全不同。

## 十三、复现

### 13.1 环境

```bash
uv sync
trio login
```

### 13.2 评测 base

```bash
uv run python study/scripts/general-opd/05_eval_deepmath.py \
  --checkpoint base --n 60 --offset 500 --difficulty-max 4 \
  --max-tokens 4096 --concurrency 8 \
  --out study/scripts/general-opd/eval/base-easy60.json
```

### 13.3 训练主实验

```bash
uv run python study/scripts/general-opd/06_train_compare.py \
  --run-name easy-b1.0 --steps 30 --batch-size 2 --group-size 2 \
  --max-tokens 3072 --difficulty-max 4 --train-size 300 \
  --save-every 10 --kl-penalty-coef 1.0
```

### 13.4 评 checkpoint

```bash
uv run python study/scripts/general-opd/05_eval_deepmath.py \
  --checkpoint trio://run_f1v790kpunia/sampler_weights/easy-b1.0-step20 \
  --n 60 --offset 500 --difficulty-max 4 --max-tokens 4096 \
  --out study/scripts/general-opd/eval/eval-step20.json
```

### 13.5 固定题集 KL

```bash
uv run python study/scripts/general-opd/05b_eval_kl.py \
  --checkpoint base --n 20 --offset 500 --difficulty-max 4 \
  --out study/scripts/general-opd/eval/kl-base.json
```

### 13.6 汇总与画图

```bash
uv run python study/scripts/general-opd/07_analyze.py
```

## 引用

- **教程**：[Agentic RL Lab](https://datawhalechina.github.io/agentic-rl-lab/)（Datawhale，Apache-2.0）
- **本章原文**：[experiments/general-opd](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/)
- **前置笔记**：[05 · General OPD：老师只打分，不写答案](./05-general-opd.md)
- **同步版代码**：[01-demo-sync.py](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/general-opd/01-demo-sync.py)
- **异步版代码**：[02-demo-async.py](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/general-opd/02-demo-async.py)
- **数据集**：[AI-ModelScope/DeepMath-103K](https://modelscope.cn/datasets/AI-ModelScope/DeepMath-103K)
- **训练服务**：[PyTRIO](https://pytrio.cn/) · [compute_logprobs](https://docs.pytrio.com/guide/advanced/compute_logprobs) · [损失函数](https://docs.pytrio.com/guide/loss_fn)
- **判分工具**：[math-verify](https://github.com/huggingface/Math-Verify)
- **论文**：[GKD / On-Policy Distillation](https://arxiv.org/abs/2306.13649) · [MiniLLM](https://arxiv.org/abs/2306.08543)
- **验证与实验脚本**：`05_eval_deepmath.py` · `05b_eval_kl.py` · `06_train_compare.py` · `07_analyze.py`

本笔记与示意图采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)。
