"""概念二：Datum 的右移对齐——四个数组为什么都必须等于 P + L − 1。

OPD 的监督信号只落在 completion 区间，但 PyTRIO 的 `importance_sampling`
要求 `model_input / target_tokens / logprobs / advantages` 四个序列严格等长。
这份脚本直接调用训练脚本里真实的 `build_opd_datum`，把每个位置的值打印出来，
再演示两种常见的错位写法，以及「同步版和异步版构造的 Datum 是否一致」。

不联网、不消耗额度：`Datum` 和 `ModelInput` 都是本地对象。
"""

from pathlib import Path
import runpy


REPO = Path(__file__).resolve().parents[3]
SYNC = REPO / "experiments/general-opd/01-demo-sync.py"
ASYNC = REPO / "experiments/general-opd/02-demo-async.py"

PROMPT = [101, 102, 103, 104, 105, 106]
COMPLETION = [201, 202, 203, 204]
OLD_LOGPROBS = [-1.00, -0.50, -2.00, -0.25]
ADVANTAGES = [0.50, -0.20, 0.10, -0.70]


def load(path):
    """载入脚本，拿到里面真实的构造函数（不会执行 main）。"""
    return runpy.run_path(str(path))


def datum_fields(datum):
    return {
        "input": datum.model_input.chunks[0].tokens,
        "target": datum.loss_fn_inputs["target_tokens"].data,
        "logprobs": datum.loss_fn_inputs["logprobs"].data,
        "advantages": datum.loss_fn_inputs["advantages"].data,
    }


def show_table(fields):
    prompt_len = len(PROMPT)
    print(f"{'pos':>3}  {'segment':<12}{'input':>7}{'target':>8}{'old_lp':>8}{'adv':>8}")
    print("-" * 48)
    for index in range(len(fields["input"])):
        if index < prompt_len - 1:
            part = "prompt-pad"
        elif index == prompt_len - 1:
            part = "hinge"
        else:
            part = "completion"
        print(
            f"{index:>3}  {part:<12}{fields['input'][index]:>7}"
            f"{int(fields['target'][index]):>8}"
            f"{float(fields['logprobs'][index]):>8.2f}"
            f"{float(fields['advantages'][index]):>8.2f}"
        )
    print("（hinge = prompt 末位预测 completion 首位）")


def main():
    sync = load(SYNC)
    build = sync["build_opd_datum"]

    datum = build(PROMPT, COMPLETION, [float(x) for x in OLD_LOGPROBS], ADVANTAGES)
    fields = datum_fields(datum)

    print(f"prompt = {PROMPT}（P = {len(PROMPT)}）")
    print(f"completion = {COMPLETION}（L = {len(COMPLETION)}）\n")
    show_table(fields)

    total = len(fields["input"])
    print(f"\n四个数组的长度：")
    print(f"  model_input = {total}")
    print(f"  target      = {len(fields['target'])}")
    print(f"  logprobs    = {len(fields['logprobs'])}")
    print(f"  advantages  = {len(fields['advantages'])}")
    print(f"  P + L − 1   = {len(PROMPT)} + {len(COMPLETION)} − 1 = {total}")

    print("\n两个关键位置：")
    print(
        f"  位置 {len(PROMPT) - 1}：输入是 prompt 最后一个 token {PROMPT[-1]}，"
        f"要预测 completion 第一个 token {COMPLETION[0]}。"
    )
    print(
        f"  位置 {total - 1}：输入是 completion 倒数第二个 token {COMPLETION[-2]}，"
        f"要预测最后一个 token {COMPLETION[-1]}。"
    )

    print("\n如果把 prompt 占位写成 P 个（而不是 P−1 个）：")
    wrong_target = [0] * len(PROMPT) + COMPLETION
    print(f"  target 长度 = {len(wrong_target)}，而 model_input 只有 {total}，差 1。")
    print("  真实函数里的长度校验会直接抛 'OPD datum fields must have the same length'。")

    print("\n如果再把 auto_shift 打开（trainer 会按样本丢弃第一个 label）：")
    shifted = list(fields["target"])[1:]
    print(f"  target 会变成 {shifted}")
    print(f"  最后一个目标 {COMPLETION[-1]} 丢了，整条 completion 向右错一位。")
    print("  所以这个 demo 自己做了右移，调用 forward_backward 时必须保持 auto_shift=False。")

    print("\n同步版与异步版是否构造出同一个 Datum：")
    async_datum = load(ASYNC)["build_opd_datum"](
        PROMPT, COMPLETION, [float(x) for x in OLD_LOGPROBS], ADVANTAGES
    )
    async_fields = datum_fields(async_datum)
    for key in ("input", "target", "logprobs", "advantages"):
        same = list(fields[key]) == list(async_fields[key])
        print(f"  {key:<11} 一致：{same}")
    print("\n结论：异步只是把等待并发起来，Datum 的构造逐位相同；对齐错了，两边都会错。")


if __name__ == "__main__":
    main()
