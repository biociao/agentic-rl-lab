"""概念三：把 OPD 的更新真的跑起来——学生分布会不会向老师移动？

前面两个脚本分别验证了「信号长什么样」和「张量怎么对齐」。这个脚本把
`reverse_kl → advantage → 梯度下降` 这套更新放到一个 4 个 token 的 toy 分布上，
一步一步跑给学生看。它和真实代码的对应关系是：

    advantage = -β · (log p_student − log p_teacher)     # 代码里 detach 成常数
    loss      = -advantage                                # importance_sampling 在 ratio=1 时
    grad      = β · r · (onehot − p)                      # 对 logits 求导

关键细节：真实代码里 `advantages` 是用 NumPy 算好再传进 Datum 的，梯度不会
穿过 advantage 本身。这个 toy 也把 r 当作常数，只对 `log p` 求导。

不联网、不消耗额度。
"""

import math
import random


TOKENS = ["A", "B", "C", "D"]
INITIAL_LOGITS = [0.0, 0.0, 0.0, 0.0]
TEACHER = [0.20, 0.50, 0.25, 0.05]
LEARNING_RATE = 0.1
BETA = 1.0


def softmax(logits):
    largest = max(logits)
    exp = [math.exp(value - largest) for value in logits]
    total = sum(exp)
    return [value / total for value in exp]


def kl_divergence(p, q):
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0)


def sampled_step(logits, rng, beta, learning_rate):
    """按真实代码做一次：采样一个 token，算 r 和 advantage，再走一步梯度下降。"""
    p = softmax(logits)
    token = rng.choices(range(len(p)), weights=p)[0]
    r = math.log(p[token]) - math.log(TEACHER[token])
    advantage = -beta * r

    # loss = -advantage = beta*r；对 logits 的梯度是 beta*r*(e_y - p)。
    gradient = [
        beta * r * ((1.0 if index == token else 0.0) - p[index])
        for index in range(len(p))
    ]
    logits = [value - learning_rate * g for value, g in zip(logits, gradient)]
    return logits, token, r, advantage


def exact_step(logits, beta, learning_rate):
    """把 4 个 token 全部按概率加权，得到无采样噪声的期望梯度。"""
    p = softmax(logits)
    gradient = [0.0] * len(p)
    for token in range(len(p)):
        r = math.log(p[token]) - math.log(TEACHER[token])
        for index in range(len(p)):
            gradient[index] += p[token] * beta * r * (
                (1.0 if index == token else 0.0) - p[index]
            )
    return [value - learning_rate * g for value, g in zip(logits, gradient)]


def main():
    print("老师分布 q =", TEACHER)
    print("学生初始分布 p =", [round(x, 3) for x in softmax(INITIAL_LOGITS)])
    print(f"初始 KL = {kl_divergence(softmax(INITIAL_LOGITS), TEACHER):.4f}\n")

    rng = random.Random(0)
    logits = list(INITIAL_LOGITS)
    print("前 8 步（每步只采样 1 个 token，所以有随机性）：")
    print("  step  采样   r        advantage   KL（更新后）")
    print("  " + "-" * 48)
    for step in range(8):
        logits, token, r, advantage = sampled_step(logits, rng, BETA, LEARNING_RATE)
        kl = kl_divergence(softmax(logits), TEACHER)
        print(
            f"  {step:>4}  {TOKENS[token]:>4}  {r:+.3f}   {advantage:+.3f}"
            f"      {kl:.4f}"
        )

    print("\n继续跑到 500 步，每 100 步看一次分布：")
    for step in range(8, 500):
        logits, _token, _r, _advantage = sampled_step(logits, rng, BETA, LEARNING_RATE)
        if (step + 1) % 100 == 0:
            p = softmax(logits)
            print(f"  step {step + 1:>3}  p = {[round(x, 3) for x in p]}"
                  f"  KL = {kl_divergence(p, TEACHER):.4f}")

    print("\n同样的初始分布，换 β 跑 200 步（lr 固定 0.1，seed 固定 0）：")
    for beta in (0.2, 1.0, 3.0):
        rng = random.Random(0)
        logits = list(INITIAL_LOGITS)
        for _ in range(200):
            logits, _, _, _ = sampled_step(logits, rng, beta, LEARNING_RATE)
        p = softmax(logits)
        print(f"  β={beta:<4} p = {[round(x, 3) for x in p]}"
              f"  KL = {kl_divergence(p, TEACHER):.4f}")

    print("\n把采样噪声去掉（对 4 个 token 取期望）再跑 200 步：")
    logits = list(INITIAL_LOGITS)
    for _ in range(200):
        logits = exact_step(logits, BETA, LEARNING_RATE)
    p = softmax(logits)
    print(f"  p = {[round(x, 3) for x in p]}  KL = {kl_divergence(p, TEACHER):.4f}")

    print("\n结论：")
    print("  1. 采样版会抖，但方向稳定：p 整体靠近 q，KL 整体下降（带噪声）；")
    print("  2. β 越大，同样步数内靠得越近；β 太小则需要更多步；")
    print("  3. 不动点都是 r = 0，也就是 p = q；OPD 的训练目标就是让学生的 token 分布贴近老师。")


if __name__ == "__main__":
    main()
