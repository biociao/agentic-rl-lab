"""DeepMath 评测器：把 OPD 的「KL 下降」翻译成「题做对了多少」。

- 数据集：DeepMath-103K 第一个分片，shuffle(seed=42) 后取固定切片；
- 生成：greedy 解码，stop 在 <|im_end|>，默认 max_tokens=1536；
- 判分：抽取最后一个 \boxed{...}，用 math_verify 做数学等价判断；
- 输出：逐题 JSON + 汇总（准确率、抽取失败率、截断率、平均长度）。

用法：
  # 基座模型
  uv run python study/scripts/general-opd/05_eval_deepmath.py \
      --checkpoint base --n 100 --offset 500 --difficulty-max 5

  # 训练后的 LoRA checkpoint
  uv run python study/scripts/general-opd/05_eval_deepmath.py \
      --checkpoint trio://run_xxx/sampler_weights/yyy \
      --n 100 --offset 500 --difficulty-max 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from datasets import load_dataset
import pytrio as trio
from math_verify import parse as math_parse
from math_verify import verify as math_verify

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
SHARD = REPO_ROOT / "experiments/general-opd/datasets/DeepMath-103K/data/train-00000-of-00010.parquet"
CACHE_DIR = REPO_ROOT / "experiments/general-opd/datasets/DeepMath-103K/.datasets_cache"

SUFFIX = "Please solve the problem step by step and put the final answer in \\boxed{}."


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DeepMath boxed-answer 评测")
    p.add_argument("--checkpoint", default="base", help="base 或 trio://... 的 sampler 权重")
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--offset", type=int, default=500, help="shuffle 之后的起始下标")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--difficulty-max", type=float, default=None, help="只评难度 <= 该值的题")
    p.add_argument("--max-tokens", type=int, default=1536)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def load_eval_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    ds = load_dataset("parquet", data_files=[str(SHARD)], split="train", cache_dir=str(CACHE_DIR))
    ds = ds.shuffle(seed=args.seed)
    rows = []
    i = args.offset
    while len(rows) < args.n:
        if i >= len(ds):
            raise ValueError(f"eval slice exhausted at {i}")
        row = ds[i]
        i += 1
        if args.difficulty_max is not None and float(row["difficulty"]) > args.difficulty_max:
            continue
        rows.append(
            {
                "index": i - 1,
                "question": row["question"],
                "gold": row["final_answer"],
                "difficulty": float(row["difficulty"]),
                "topic": row["topic"],
            }
        )
    return rows


def extract_boxed(text: str) -> str | None:
    """抽取最后一个 \\boxed{...}，按括号配对处理嵌套。"""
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
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return None


_WS = re.compile(r"\s+")


def normalize_answer(s: str) -> str:
    s = s.strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("$", "")
    s = _WS.sub(" ", s)
    s = s.strip().rstrip(".").strip()
    # 训练后模型常把选择题答案写成 "(a)" / "（a）"，语义上等价于 "a"。
    m = re.fullmatch(r"[\(\uff08]\s*([A-Za-z0-9])\s*[\)\uff09]", s)
    if m:
        return m.group(1)
    m = re.fullmatch(r"\\text\{([^{}]*)\}", s)
    if m:
        return m.group(1).strip()
    return s


def is_correct(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    pred_n, gold_n = normalize_answer(pred), normalize_answer(gold)
    if pred_n == gold_n:
        return True
    try:
        return bool(math_verify(math_parse(pred_n), math_parse(gold_n)))
    except Exception:
        return False


async def generate_one(
    client: Any,
    tokenizer: Any,
    row: dict[str, Any],
    sem: asyncio.Semaphore,
    args: argparse.Namespace,
) -> dict[str, Any]:
    content = f"{row['question'].strip()}\n\n{SUFFIX}"
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

    async with sem:
        result = await client.sample_async(
            prompt=trio.ModelInput.from_ints(prompt_ids),
            num_samples=1,
            sampling_params=trio.SamplingParams(
                max_tokens=args.max_tokens,
                seed=args.seed,
                temperature=args.temperature,
                stop=["<|im_end|>"],
            ),
            return_text=True,
        )
    seq = result.sequences[0]
    text = seq.text or ""
    pred = extract_boxed(text)
    return {
        **row,
        "pred": pred,
        "text": text,
        "tokens": len(seq.tokens),
        "stop_reason": seq.stop_reason,
        "correct": is_correct(pred, row["gold"]),
        "extracted": pred is not None,
    }


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    rows = load_eval_rows(args)
    trio.configure(request_timeout_seconds=600)
    sc = trio.ServiceClient()
    if args.checkpoint == "base":
        client = await sc.create_sampling_client_async(base_model=args.base_model)
        label = f"base:{args.base_model}"
    else:
        client = await sc.create_sampling_client_async(
            base_model=args.base_model, model_path=args.checkpoint
        )
        label = args.checkpoint
    tokenizer = client.get_tokenizer()

    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    results = await asyncio.gather(
        *(generate_one(client, tokenizer, row, sem, args) for row in rows)
    )
    elapsed = time.time() - t0

    n = len(results)
    correct = sum(r["correct"] for r in results)
    extracted = sum(r["extracted"] for r in results)
    truncated = sum(r["stop_reason"] != "stop" for r in results)
    lengths = [r["tokens"] for r in results]

    summary = {
        "checkpoint": label,
        "n": n,
        "correct": correct,
        "accuracy": correct / n,
        "extracted_rate": extracted / n,
        "truncated_rate": truncated / n,
        "length_mean": statistics.mean(lengths),
        "length_median": statistics.median(lengths),
        "elapsed_s": round(elapsed, 1),
        "config": {
            "offset": args.offset,
            "seed": args.seed,
            "difficulty_max": args.difficulty_max,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
        },
        "by_difficulty": {},
    }
    for bucket, lo, hi in (("<=4", 0, 4.0), ("4-5", 4.0, 5.0), ("5-6", 5.0, 6.0), (">=6", 6.0, 99)):
        sub = [r for r in results if lo <= r["difficulty"] < hi]
        if sub:
            summary["by_difficulty"][bucket] = {
                "n": len(sub),
                "acc": sum(r["correct"] for r in sub) / len(sub),
            }

    out = args.out or (SCRIPT_DIR / "eval" / f"eval-{int(time.time())}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nper-question: {out}")
    return summary


def main() -> None:
    args = parse_args()
    summary = asyncio.run(main_async(args))
    print(f"\nACC {summary['accuracy']:.3f} ({summary['correct']}/{summary['n']})")


if __name__ == "__main__":
    main()
