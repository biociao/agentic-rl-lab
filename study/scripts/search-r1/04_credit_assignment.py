"""概念四：只奖励最终答案，也能把「该搜什么」学出来。

这是 Search-R1 核心机制的一个极小抽象：把多轮轨迹压成一次搜索决策。

- 每道题有一个隐藏类型（geo / hist）；
- 模型先选一个 query（q_geo / q_hist / q_generic）；
- 环境按 query 是否匹配返回不同质量的证据；
- 模型最后给答案，答对得 1，答错得 0；
- 训练只看最终 reward，同一道题的 8 条轨迹减组均值得到 advantage。

脚本直接复用 `rollout.assign_group_advantages`，用 REINFORCE 更新 query 策略。
它不证明 Search-R1 在大模型上一定有效，只回答一个具体问题：
**中间没有奖励时，最终答案的组内相对优势能不能把搜索选择推向正确方向？**

不联网、不消耗训练额度。
"""

from pathlib import Path
import math
import random
import sys
from unicodedata import east_asian_width


REPO = Path(__file__).resolve().parents[3]
SEARCH_R1 = REPO / "experiments/search-r1"
sys.path.insert(0, str(SEARCH_R1))

from data import SearchExample  # noqa: E402
from rollout import Trajectory, assign_group_advantages  # noqa: E402


CONTEXTS = ("geo", "hist")
# 3 个 query：匹配当前题、匹配另一类题、泛化 query。
# 匹配 → 一定答对；错配 → 一定答错；泛化 → 五成。
REWARD_PROBABILITY = {
    "geo": (1.0, 0.0, 0.5),
    "hist": (0.0, 1.0, 0.5),
}
GROUP_SIZE = 8
LEARNING_RATE = 0.05
ITERATIONS = 400
SEED = 7


def display_width(text):
    return sum(2 if east_asian_width(char) in "WF" else 1 for char in text)


def pad(text, size):
    return text + " " * (size - display_width(text))


def softmax(logits):
    maximum = max(logits)
    exponentials = [math.exp(value - maximum) for value in logits]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def sample(probabilities, rng):
    threshold = rng.random()
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if threshold < cumulative:
            return index
    return len(probabilities) - 1


def main():
    rng = random.Random(SEED)
    logits = {context: [0.0, 0.0, 0.0] for context in CONTEXTS}
    history = []

    def snapshot():
        return {context: softmax(logits[context]) for context in CONTEXTS}

    print("一、设定")
    print()
    print("  题目类型：geo / hist；每个类型一道题，每题采 8 条轨迹。")
    print("  query：q_geo / q_hist / q_generic。")
    print("  答对概率：匹配 1.0、错配 0.0、泛化 0.5；训练只看最终 0/1。")
    print()
    print("二、query 策略随迭代的变化")
    print()
    columns = ("迭代", "geo 匹配", "geo 其他", "geo 泛化",
               "hist 匹配", "hist 其他", "hist 泛化", "近 20 轮 reward")
    widths = (6, 10, 10, 10, 11, 11, 11, 17)
    print("".join(pad(name, width) for name, width in zip(columns, widths)))
    print("-" * sum(widths))

    def row(label, probabilities, reward_text):
        values = [
            label,
            f"{probabilities['geo'][0]:.3f}",
            f"{probabilities['geo'][1]:.3f}",
            f"{probabilities['geo'][2]:.3f}",
            f"{probabilities['hist'][0]:.3f}",
            f"{probabilities['hist'][1]:.3f}",
            f"{probabilities['hist'][2]:.3f}",
            reward_text,
        ]
        print("".join(pad(value, width) for value, width in zip(values, widths)))

    initial = snapshot()
    row("0", initial, "—")

    for iteration in range(ITERATIONS):
        trajectories = []
        picks = []
        for context in CONTEXTS:
            probabilities = softmax(logits[context])
            for group_index in range(GROUP_SIZE):
                action = sample(probabilities, rng)
                reward = (
                    1.0
                    if rng.random() < REWARD_PROBABILITY[context][action]
                    else 0.0
                )
                trajectory = Trajectory(
                    example=SearchExample(context, "q", ["a"], "toy"),
                    group_index=group_index,
                    messages=[],
                    question_index=CONTEXTS.index(context),
                    reward=reward,
                )
                trajectories.append(trajectory)
                picks.append((context, action))

        # 复用训练代码：按 question_index 分组，reward 减去组均值。
        assign_group_advantages(trajectories)

        for trajectory, (context, action) in zip(trajectories, picks):
            probabilities = softmax(logits[context])
            for arm in range(3):
                indicator = 1.0 if arm == action else 0.0
                logits[context][arm] += (
                    LEARNING_RATE
                    * trajectory.advantage
                    * (indicator - probabilities[arm])
                )

        mean_reward = sum(item.reward for item in trajectories) / len(trajectories)
        history.append(mean_reward)
        if iteration + 1 in (1, 5, 10, 20, 50, 100, 200, 400):
            recent = history[-min(20, len(history)):]
            recent_reward = sum(recent) / len(recent)
            row(str(iteration + 1), snapshot(), f"{recent_reward:.3f}")

    final = snapshot()
    print()
    print("三、怎么读")
    print()
    print(f"  geo 的匹配 query 概率：{initial['geo'][0]:.3f} → {final['geo'][0]:.3f}")
    print(f"  hist 的匹配 query 概率：{initial['hist'][1]:.3f} → {final['hist'][1]:.3f}")
    print(f"  平均 reward：前 10 轮 {sum(history[:10]) / 10:.3f} → "
          f"后 10 轮 {sum(history[-10:]) / 10:.3f}")
    print()
    print("  中间没有任何 query 奖励，只有最后答对/答错；")
    print("  但组内相对 advantage 会把「哪条轨迹最后答对了」翻译成")
    print("  「这条轨迹里选过的 query 更好」，于是 query 策略自己动了。")
    print()
    print("  这个 toy 把多轮轨迹压成了一次决策，所以它只验证了 credit assignment 的方向；")
    print("  真正的 Search-R1 还要处理多轮上下文、observation mask 和搜索环境。")


if __name__ == "__main__":
    main()
