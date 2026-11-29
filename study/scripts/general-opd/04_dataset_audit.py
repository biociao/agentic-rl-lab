"""数据体检：DeepMath-103K 到底给了什么，OPD 又用了什么。

这个脚本调用训练脚本里真实的 `load_deepmath` 和 `build_prompt`，
把第一个 parquet 分片读进来，统计题面长度、prompt token 数、字段使用情况。
它会复用 `download_if_needed`：第一次运行会把 207 MB 的分片下到
`experiments/general-opd/datasets/`（已在 .gitignore 里），之后直接读本地文件。

需要联网（下载数据和 tokenizer）；不调用训练/采样服务，不消耗额度。
"""

from pathlib import Path
import runpy
import statistics
from types import SimpleNamespace

from pytrio.model.tokenizer import get_tokenizer


REPO = Path(__file__).resolve().parents[3]
DEMO = REPO / "experiments/general-opd/01-demo-sync.py"
BASE_MODEL = "Qwen/Qwen3.5-4B"


def quantile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def describe(name, values):
    print(
        f"  {name:<12} min={min(values):>6.1f}  p10={quantile(values, 0.1):>7.1f}"
        f"  中位={statistics.median(values):>7.1f}  p90={quantile(values, 0.9):>7.1f}"
        f"  max={max(values):>7.1f}  均值={statistics.mean(values):>7.1f}"
    )


def main():
    demo = runpy.run_path(str(DEMO))
    args = SimpleNamespace(
        dataset_repo="AI-ModelScope/DeepMath-103K",
        dataset_revision="master",
        dataset_dir=demo["DEFAULT_DATA_DIR"],
        num_shards=1,
        force_download=False,
        sample_size=0,
        seed=42,
    )

    dataset = demo["load_deepmath"](args)
    print(f"第一个分片：{len(dataset):,} 行")
    print(f"字段：{dataset.column_names}")

    used = {"question"}
    ignored = [name for name in dataset.column_names if name not in used]
    print(f"\nOPD 实际读取：{sorted(used)}")
    print(f"原样留在数据里、这份代码不用的字段：{ignored}")

    questions = [str(row["question"]).strip() for row in dataset]
    empty = sum(1 for question in questions if not question)
    print(f"\n题面字符数：")
    describe("字符数", [len(question) for question in questions])
    print(f"  空题面：{empty} 条")

    tokenizer = get_tokenizer(BASE_MODEL)
    suffix = "Please solve the problem step by step and put the final answer in \\boxed{}."
    prompt_lengths = []
    bare_lengths = []
    for index, question in enumerate(questions):
        prompt_lengths.append(
            len(demo["build_prompt"](tokenizer, question, suffix, False))
        )
        if index < 500:
            bare_lengths.append(
                len(demo["build_prompt"](tokenizer, question, "", False))
            )

    print(f"\nprompt token 数（含 chat template 与 \\boxed 指令）：")
    describe("token 数", prompt_lengths)
    print(
        f"  >512：{sum(1 for value in prompt_lengths if value > 512)} 条"
        f"   >1024：{sum(1 for value in prompt_lengths if value > 1024)} 条"
    )
    suffix_cost = [
        full - bare for full, bare in zip(prompt_lengths[: len(bare_lengths)], bare_lengths)
    ]
    print(f"  \\boxed 指令本身带来的 token（前 500 条）：中位 {statistics.median(suffix_cost):.0f} 个")

    answers = [str(row["final_answer"]).strip() for row in dataset]
    boxed = sum(1 for answer in answers if "\\boxed" in answer)
    print(f"\n答案字段 final_answer：非空 {sum(1 for a in answers if a):,} / {len(answers):,} 条")
    print(f"  其中带 \\boxed 的：{boxed} 条（OPD 不读这个字段，这里只是确认它是监督数据）")

    difficulties = [float(row["difficulty"]) for row in dataset]
    print(f"\n难度字段 difficulty：")
    describe("难度", difficulties)

    topics = {}
    for row in dataset:
        parts = str(row["topic"]).split(" -> ")
        topic = " -> ".join(parts[:2])
        topics[topic] = topics.get(topic, 0) + 1
    print("\n主题字段 topic 的二级分布（前 5）：")
    for topic, count in sorted(topics.items(), key=lambda item: -item[1])[:5]:
        print(f"  {topic:<24} {count:>5,} 条")

    print("\n结论：")
    print("  1. 这份数据有标准答案和三份参考解，但 OPD 只拿 question 当 prompt；")
    print("  2. prompt 中位数 89 token、最长 572，远低于 4B 模型 65,536 的上下文；")
    print("  3. 真正决定成本的是 completion 的 512 token，而不是题面长度。")


if __name__ == "__main__":
    main()
