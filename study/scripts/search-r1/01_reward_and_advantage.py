"""概念一：Search-R1 的三档 reward，以及组内 advantage 到底怎么算。

Search-R1 不在中间步骤给分，只看两件事：

1. 最终输出里有没有且只有一个 `Answer: ...`（格式）；
2. 这个答案和参考答案是否精确匹配（Exact Match）。

最终 reward 只有三档：正确 1.0、格式合法但错误 0.0、格式非法 −0.1。
同一道题的 8 条轨迹再减去组内平均 reward，得到每条轨迹的 advantage。

这个脚本直接调用 `experiments/search-r1/reward.py` 和 `rollout.py` 里的真实函数，
把解析、归一化、三档 reward 和几种典型组的 advantage 算出来。
不联网、不消耗训练额度。
"""

from pathlib import Path
import sys
from unicodedata import east_asian_width


REPO = Path(__file__).resolve().parents[3]
SEARCH_R1 = REPO / "experiments/search-r1"
sys.path.insert(0, str(SEARCH_R1))

from data import SearchExample  # noqa: E402
from reward import extract_answer, normalize_answer, score_answer  # noqa: E402
from rollout import Trajectory, assign_group_advantages  # noqa: E402


PARSE_CASES = [
    ("Answer: France", ["France"]),
    ("Answer: france.", ["France"]),
    ("answer: The United States", ["United States"]),
    ("Answer: U.S.", ["US"]),
    ("Answer: Paris", ["France"]),
    ("The answer is France.", ["France"]),
    ("Answer: France\nAnswer: France", ["France"]),
    ("Answer:", ["France"]),
    ("Answer: France because it is in Europe", ["France"]),
]

GROUP_CASES = [
    ("两条答对、两条答错", [1.0, 0.0, 1.0, 0.0]),
    ("四条全对", [1.0, 1.0, 1.0, 1.0]),
    ("四条全错但格式都合法", [0.0, 0.0, 0.0, 0.0]),
    ("四条全是格式错误", [-0.1, -0.1, -0.1, -0.1]),
    ("两条错、一条格式错误", [0.0, 0.0, 0.0, -0.1]),
    ("8 条混合（两种对、两种错、两种格式错误）", [1.0, 0.0, 0.0, -0.1, 1.0, 0.0, 0.0, -0.1]),
]


def display_width(text):
    """按终端显示宽度计：中日韩全角字符占两格。"""
    return sum(2 if east_asian_width(char) in "WF" else 1 for char in text)


def pad(text, width):
    return text + " " * (width - display_width(text))


def clip(text, width):
    if display_width(text) <= width:
        return text
    kept = ""
    for char in text:
        if display_width(kept + char) > width - 3:
            break
        kept += char
    return kept + "..."


def show_parse_cases():
    print("一、解析与归一化：同一句话，不同的写法")
    print()
    print(pad("输入（截断显示）", 44) + pad("抽出的答案", 18)
          + pad("合法", 6) + pad("匹配", 6) + "reward")
    print("-" * 84)
    for text, references in PARSE_CASES:
        result = score_answer(text, references)
        shown = clip(text.replace("\n", "\\n"), 42)
        answer = result.answer if result.answer is not None else "—"
        answer = clip(answer, 17)
        print(
            pad(shown, 44) + pad(answer, 18)
            + pad("是" if result.valid_format else "否", 6)
            + pad("是" if result.exact_match else "否", 6)
            + f"{result.reward:>6.1f}"
        )
    print()
    print("两条容易忽略的规则：")
    print("  · `Answer:` 必须恰好出现一行；多写一行也判为格式非法（−0.1），不是取最后一行。")
    print("  · 匹配是整段字符串精确相等；`France because ...` 不会因为包含 France 而得 1.0。")
    print()
    print("归一化示例：")
    for text in ("The United States", "U.S.", "  france.  "):
        print(f"  {text!r:<22} → {normalize_answer(text)!r}")


def make_group(rewards, question_index=0):
    """按真实 Trajectory 结构造一组轨迹，再调用训练代码里的组内 advantage。"""
    trajectories = [
        Trajectory(
            example=SearchExample(str(question_index), "q", ["a"], "nq"),
            group_index=index,
            messages=[],
            question_index=question_index,
            reward=reward,
        )
        for index, reward in enumerate(rewards)
    ]
    assign_group_advantages(trajectories)
    return trajectories


def show_group_cases():
    print()
    print("二、组内 advantage：reward 减去组均值")
    print()
    for name, rewards in GROUP_CASES:
        trajectories = make_group(rewards)
        mean_reward = sum(rewards) / len(rewards)
        advantages = [trajectory.advantage for trajectory in trajectories]
        degenerate = all(abs(value) < 1e-12 for value in advantages)
        formatted = "  ".join(f"{value:+.3f}" for value in advantages)
        print(f"{name}")
        print(f"  reward      = {rewards}")
        print(f"  组均值      = {mean_reward:+.3f}")
        print(f"  advantage   = {formatted}")
        if degenerate:
            print("  → 整组 advantage 全为 0：这一步没有策略梯度，训练会跳过更新")
        print()

    print("三、−0.1 的格式分到底改变了什么")
    print()
    print("  如果格式错误也记 0.0，那么 `[1, 0, 0, 0]` 和 `[1, 0, 0, −0.1]` 的组均值不同：")
    for rewards in ([1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, -0.1]):
        trajectories = make_group(rewards)
        mean_reward = sum(rewards) / len(rewards)
        print(f"  reward={rewards}  均值={mean_reward:+.3f}  "
              f"advantage={[round(t.advantage, 3) for t in trajectories]}")
    print()
    print("  格式错误把组均值拉低，于是同组里“格式合法但答错”的轨迹反而拿到正 advantage。")
    print("  这不是 bug：它表达的是“先学会按格式交卷，再谈答对”。")
    print("  但如果 8 条全是 −0.1，组内仍然没有相对差别，advantage 全为 0，")
    print("  格式分本身并不能把模型从“完全不会写 Answer:”里拉出来。")


def main():
    show_parse_cases()
    show_group_cases()


if __name__ == "__main__":
    main()
