"""固定题集上的 reverse KL 评测：比训练日志里每步 4 条轨迹的均值稳得多。

做法：对固定 20 道题各采 1 条 completion（默认 greedy），
用 teacher 对同一条 token 序列算 logprob，
r_t = student_logprob - teacher_logprob，
报告 per-prompt 平均 r 与 token 加权平均 r。

注意：greedy 轨迹不是严格的 on-policy 采样，所以它是“固定状态上的 KL 代理”，
适合比较不同 checkpoint 的相对变化，不等价于训练目标里的期望 KL。

用法：
  uv run python study/scripts/general-opd/05b_eval_kl.py \
      --checkpoint base --n 20 --offset 500 --difficulty-max 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Any

from datasets import load_dataset
import numpy as np
import pytrio as trio

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
SHARD = REPO_ROOT / "experiments/general-opd/datasets/DeepMath-103K/data/train-00000-of-00010.parquet"
CACHE_DIR = REPO_ROOT / "experiments/general-opd/datasets/DeepMath-103K/.datasets_cache"
SUFFIX = "Please solve the problem step by step and put the final answer in \\boxed{}."


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="固定题集 reverse KL 评测")
    p.add_argument("--checkpoint", default="base")
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--teacher", default="Qwen/Qwen3.8-27B")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--offset", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--difficulty-max", type=float, default=4.0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def load_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    ds = load_dataset("parquet", data_files=[str(SHARD)], split="train", cache_dir=str(CACHE_DIR)).shuffle(seed=args.seed)
    rows = []
    i = args.offset
    while len(rows) < args.n:
        row = ds[i]
        i += 1
        if args.difficulty_max is not None and float(row["difficulty"]) > args.difficulty_max:
            continue
        rows.append({"index": i - 1, "question": row["question"], "difficulty": float(row["difficulty"])})
    return rows


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    rows = load_rows(args)
    trio.configure(request_timeout_seconds=600)
    sc = trio.ServiceClient()
    student = await sc.create_sampling_client_async(base_model=args.base_model, model_path=None if args.checkpoint == "base" else args.checkpoint)
    teacher = await sc.create_sampling_client_async(base_model=args.teacher)
    tok = student.get_tokenizer()

    results = []
    for row in rows:
        content = f"{row['question'].strip()}\n\n{SUFFIX}"
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = tok.encode(prompt, add_special_tokens=False)
        out = await student.sample_async(
            prompt=trio.ModelInput.from_ints(ids),
            num_samples=1,
            sampling_params=trio.SamplingParams(max_tokens=args.max_tokens, seed=args.seed, temperature=args.temperature),
            return_text=False,
        )
        seq = out.sequences[0]
        completion = seq.tokens
        if not completion:
            continue
        t_lps = await teacher.compute_logprobs_async(trio.ModelInput.from_ints(ids + completion))
        t_lps = t_lps[len(ids) :]
        if len(t_lps) != len(completion) or any(v is None for v in t_lps):
            raise ValueError("teacher logprob mismatch")
        r = np.asarray(seq.logprobs, dtype=float) - np.asarray(t_lps, dtype=float)
        results.append(
            {
                "index": row["index"],
                "difficulty": row["difficulty"],
                "tokens": len(completion),
                "mean_r": float(r.mean()),
                "sum_r": float(r.sum()),
                "stop_reason": str(seq.stop_reason),
            }
        )

    per_prompt = [x["mean_r"] for x in results]
    total_tokens = sum(x["tokens"] for x in results)
    token_weighted = sum(x["sum_r"] for x in results) / total_tokens
    summary = {
        "checkpoint": args.checkpoint,
        "n": len(results),
        "mean_r_per_prompt": float(statistics.mean(per_prompt)),
        "std_per_prompt": float(statistics.stdev(per_prompt)) if len(per_prompt) > 1 else 0.0,
        "stderr": float(statistics.stdev(per_prompt) / np.sqrt(len(per_prompt))) if len(per_prompt) > 1 else 0.0,
        "token_weighted_r": float(token_weighted),
        "total_tokens": total_tokens,
        "mean_tokens": total_tokens / len(results),
        "eos_rate": sum(1 for x in results if x["stop_reason"] == "stop") / len(results),
        "config": {"max_tokens": args.max_tokens, "temperature": args.temperature, "offset": args.offset},
    }
    out = args.out or (SCRIPT_DIR / "eval" / f"kl-{int(time.time())}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"-> {out}")
    return summary


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
