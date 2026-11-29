"""概念一：reverse KL 在单个 token 上可以是负数，但按学生分布取期望后一定非负。

OPD 的训练信号不是"答对/答错"，而是同一个 token 上
`student_logprob - teacher_logprob` 的差。这个差可正可负：

- 学生比老师更偏爱这个 token（差为正）→ advantage 为负 → 训练压低它；
- 老师比学生更偏爱这个 token（差为负）→ advantage 为正 → 训练抬高它。

单个 token 的差为负并不矛盾：KL 是对学生完整分布取的期望，
不是对某一次采样取的绝对值。这个脚本用一组固定的 toy 分布把这件事算清楚，
不联网、不消耗额度。
"""

import math
import random


TOKENS = ["A", "B", "C", "D"]
STUDENT = [0.50, 0.30, 0.15, 0.05]
TEACHER = [0.20, 0.50, 0.25, 0.05]
BETA = 1.0


def kl_divergence(p, q):
    """精确的 KL(p || q) = Σ p·(log p − log q)。"""
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0)


def main():
    print("学生分布 p =", STUDENT)
    print("老师分布 q =", TEACHER)
    print()
    print("tok    p     q    log p   log q        r     A=-βr   倾向")
    print("-" * 62)

    for token, p, q in zip(TOKENS, STUDENT, TEACHER):
        log_p, log_q = math.log(p), math.log(q)
        r = log_p - log_q
        advantage = -BETA * r
        if abs(advantage) < 5e-4:
            advantage = 0.0
        note = "学生更偏爱" if r > 0 else ("老师更偏爱" if r < 0 else "两边一样")
        print(
            f"{token:>3}  {p:5.2f} {q:5.2f}  {log_p:6.3f}  {log_q:6.3f}"
            f"  {r:+7.3f}  {advantage:+7.3f}   {note}"
        )

    print()
    exact = kl_divergence(STUDENT, TEACHER)
    print(f"精确 KL(p || q) = {exact:.4f}  （一定 ≥ 0）")

    rng = random.Random(0)
    samples = rng.choices(range(len(TOKENS)), weights=STUDENT, k=100_000)
    per_token = [math.log(STUDENT[i]) - math.log(TEACHER[i]) for i in samples]
    mean = sum(per_token) / len(per_token)
    negative = sum(1 for value in per_token if value < 0) / len(per_token)

    print(f"\n按学生分布采样 100,000 个 token：")
    print(f"  r 的均值       = {mean:+.4f}   （接近精确 KL）")
    print(f"  r < 0 的比例   = {negative:.1%}   （这些 token 的 advantage 为正）")
    print(f"  r 的最小/最大值 = {min(per_token):+.3f} / {max(per_token):+.3f}")

    print("\n换个 β 再看：advantage 整体缩放，符号不变，最优解也不变。")
    for beta in (0.2, 1.0, 3.0):
        advantages = [
            0.0 if abs(-beta * (math.log(p) - math.log(q))) < 5e-4
            else -beta * (math.log(p) - math.log(q))
            for p, q in zip(STUDENT, TEACHER)
        ]
        print(f"  β={beta:<4} A = {[round(a, 2) + 0.0 for a in advantages]}")

    print("\n结论：")
    print("  1. 单个 token 的 r 可正可负，负值不是 bug；")
    print("  2. 按学生分布取平均后，r 的期望就是 reverse KL，恒非负；")
    print("  3. β 只决定向老师靠拢的力度，不改变靠拢的方向。")


if __name__ == "__main__":
    main()
