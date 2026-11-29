"""概念三：搜索结果留在上下文里，但 observation token 不参与 policy loss。

一条 Search-R1 轨迹里有四类 token：

    system + user
    assistant search(query)
    tool observation
    assistant final Answer

只有 assistant 生成的 token 是「模型的动作」；tool observation 是环境返回的状态。
它必须留在上下文里影响后面的决策，但不能被当成模型生成的 token 去训练。

这个脚本直接调用 `experiments/search-r1/train.py` 里真实的 `build_datum`，
把一条两轮轨迹的 input / target / logprob / advantage 逐位置打印出来，
再演示两个常见错误：把 observation 的 advantage 填成轨迹 advantage，
以及让下一轮 prompt 不再是已有轨迹的前缀扩展。

不联网、不消耗训练额度。
"""

from pathlib import Path
import copy
import sys
from unicodedata import east_asian_width


REPO = Path(__file__).resolve().parents[3]
SEARCH_R1 = REPO / "experiments/search-r1"
sys.path.insert(0, str(SEARCH_R1))

from data import SearchExample  # noqa: E402
from rollout import AssistantTurn, Trajectory  # noqa: E402
from train import build_datum  # noqa: E402


ADVANTAGE = 0.5


def width(text):
    return sum(2 if east_asian_width(char) in "WF" else 1 for char in text)


def pad(text, size):
    return text + " " * (size - width(text))


def make_trajectory():
    """两轮轨迹：prompt → search call → observation → final answer。"""
    trajectory = Trajectory(
        example=SearchExample("toy-1", "Which country?", ["France"], "toy"),
        group_index=0,
        messages=[],
    )
    trajectory.turns = [
        AssistantTurn(
            prompt_tokens=[1, 2, 3],
            completion_tokens=[10, 11],
            logprobs=[-0.10, -0.20],
            text="<tool_call>search(France capital)</tool_call>",
        ),
        AssistantTurn(
            prompt_tokens=[1, 2, 3, 10, 11, 4, 5, 6, 7],
            completion_tokens=[20, 21, 22],
            logprobs=[-0.30, -0.40, -0.50],
            text="Answer: France",
        ),
    ]
    trajectory.advantage = ADVANTAGE
    return trajectory


def fields(datum):
    return (
        list(datum.model_input.chunks[0].tokens),
        list(datum.loss_fn_inputs["target_tokens"].data),
        [float(value) for value in datum.loss_fn_inputs["logprobs"].data],
        [float(value) for value in datum.loss_fn_inputs["advantages"].data],
    )


def segment_of(index):
    """返回 full_tokens[index] 属于哪一段；index 是目标 token 的下标。"""
    if index < 3:
        return "prompt"
    if index < 5:
        return "assistant-1"
    if index < 9:
        return "observation"
    return "assistant-2"


def main():
    trajectory = make_trajectory()
    datum = build_datum(trajectory)
    input_tokens, targets, logprobs, advantages = fields(datum)

    print("一、一条两轮轨迹的完整 token 序列")
    print()
    print("  full_tokens = [1, 2, 3]  [10, 11]  [4, 5, 6, 7]  [20, 21, 22]")
    print("                 prompt     search      observation   final answer")
    print()

    print("二、Datum 的逐位置对齐（input 的末位不进入，target 右移一位）")
    print()
    print(pad("pos", 5) + pad("input", 7) + pad("target", 8)
          + pad("old_lp", 9) + pad("advantage", 11) + "target 属于")
    print("-" * 58)
    for position, (source, target, logprob, advantage) in enumerate(
        zip(input_tokens, targets, logprobs, advantages)
    ):
        print(
            pad(str(position), 5)
            + pad(str(source), 7)
            + pad(str(target), 8)
            + pad(f"{logprob:+.2f}", 9)
            + pad(f"{advantage:+.2f}", 11)
            + segment_of(position + 1)
        )

    assistant_positions = sum(
        segment_of(index).startswith("assistant") for index in range(1, 12)
    )
    observation_positions = sum(segment_of(index) == "observation" for index in range(1, 12))
    print()
    print(f"  full_tokens = 12；Datum 长度 = {len(input_tokens)} = 12 − 1")
    print(f"  目标属于 assistant 的位置 = {assistant_positions} 个，advantage = {ADVANTAGE:+.2f}")
    print(f"  目标属于 observation 的位置 = {observation_positions} 个，advantage = 0")
    print(f"  非零 advantage 的位置 = {sum(value != 0 for value in advantages)} 个")

    print()
    print("三、关键位置")
    print()
    print("  pos 2：input 是 prompt 末位 3，target 是 search call 的第一个 token 10；")
    print("         跨过 prompt/completion 的衔接位，advantage 从 0 变成 +0.50。")
    print("  pos 4–7：target 是 observation 4、5、6、7；")
    print("         target 仍然真实存在，但 advantage 全是 0，梯度不在这里产生。")
    print("  pos 8：input 是 observation 最后一个 token 7，target 回到 assistant 的 20；")
    print("         advantage 重新变成 +0.50。")

    print()
    print("四、反事实：把 observation 的 advantage 也填成轨迹 advantage")
    print()
    wrong = list(advantages)
    for position, target in enumerate(targets):
        if segment_of(position + 1) == "observation":
            wrong[position] = ADVANTAGE
    print(f"  原始 advantages = {[round(value, 2) for value in advantages]}")
    print(f"  错误 advantages = {[round(value, 2) for value in wrong]}")
    print(f"  非零位置：{sum(value != 0 for value in advantages)} → "
          f"{sum(value != 0 for value in wrong)}（多出 "
          f"{sum(value != 0 for value in wrong) - sum(value != 0 for value in advantages)} 个）")
    print("  多出来的 4 个全是搜索 API 返回的文本。模型会被训练成“自己生成搜索结果”，")
    print("  而不是“读完结果继续推理”。")

    print()
    print("五、前缀扩展检查：为什么下一轮 prompt 必须以上一轮为基础")
    print()
    broken = copy.deepcopy(trajectory)
    broken.turns[1].prompt_tokens = [1, 2, 3, 999, 10, 11, 4, 5, 6, 7]
    try:
        build_datum(broken)
    except ValueError as error:
        print(f"  build_datum 拒绝构造：{error}")
        print("  这条检查保证每一轮的 old logprob 都对应同一段前缀；")
        print("  否则 token 和 logprob 会静默错位，训练照常跑，但学的是错的。")


if __name__ == "__main__":
    main()
