"""Task05 训练器：可配置 β / sampler 刷新间隔 / teacher，按间隔保存 checkpoint。

复刻 experiments/general-opd/02-demo-async.py 的 OPD 数据流，额外做三件事：
1. 记录 stop_reason 与 EOS 比例（demo 只记 token 数）；
2. 每 N 步保存一个 sampler checkpoint，供评测脚本比较学习曲线；
3. 把逐步指标写到本地 JSON，不依赖 SwanLab，方便做受控对照。

示例：
  uv run python study/scripts/general-opd/06_train_compare.py \
      --run-name main-b1 --steps 30 --batch-size 2 --group-size 2 \
      --max-tokens 2048 --kl-penalty-coef 1.0 --save-every 10
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytrio as trio

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DEMO_PATH = REPO_ROOT / "experiments/general-opd/02-demo-async.py"
RUNS_DIR = SCRIPT_DIR / "runs"


def load_demo() -> Any:
    spec = importlib.util.spec_from_file_location("opd_demo", DEMO_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


demo = load_demo()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OPD 受控训练器（DeepMath + PyTRIO）")
    p.add_argument("--run-name", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--offset", type=int, default=0, help="shuffle 后训练集的起始下标")
    p.add_argument("--train-size", type=int, default=400)
    p.add_argument("--difficulty-max", type=float, default=None, help="只训练难度 <= 该值的题")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--teacher-base-model", default="Qwen/Qwen3.8-27B")
    p.add_argument("--teacher-model-path", default=None)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--group-size", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=-1)
    p.add_argument("--kl-penalty-coef", type=float, default=1.0)
    p.add_argument("--learning-rate", type=float, default=4e-5)
    p.add_argument("--sampler-refresh-steps", type=int, default=1)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--checkpoint-ttl-days", type=int, default=7)
    p.add_argument(
        "--question-suffix",
        default="Please solve the problem step by step and put the final answer in \\boxed{}.",
    )
    p.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=False)
    return p.parse_args()


async def run_prompt_rollout_tracked(
    student_sampler: Any,
    teacher_client: Any,
    tokenizer: Any,
    row: dict[str, Any],
    args: argparse.Namespace,
    sampling_params: trio.SamplingParams,
) -> dict[str, Any]:
    prompt_ids = demo.build_prompt(tokenizer, row["question"], args.question_suffix, args.enable_thinking)
    result = await student_sampler.sample_async(
        prompt=trio.ModelInput.from_ints(prompt_ids),
        num_samples=args.group_size,
        sampling_params=sampling_params,
        return_text=False,
    )
    sequences = [seq for seq in result.sequences if seq.tokens]
    teacher_tasks = [
        demo.completion_teacher_logprobs_async(teacher_client, prompt_ids, seq.tokens)
        for seq in sequences
    ]
    teacher_lps_list = await asyncio.gather(*teacher_tasks) if teacher_tasks else []

    datums, reverse_kls = [], []
    stop_reasons, lengths, eos_hits = [], [], 0
    for seq, teacher_lps in zip(sequences, teacher_lps_list, strict=True):
        completion_ids = seq.tokens
        student_lps = [float(v) for v in seq.logprobs]
        reverse_kl = np.asarray(student_lps) - np.asarray(teacher_lps)
        advantages = -args.kl_penalty_coef * reverse_kl
        datums.append(demo.build_opd_datum(prompt_ids, completion_ids, student_lps, advantages))
        reverse_kls.extend(reverse_kl.tolist())
        stop_reasons.append(str(seq.stop_reason))
        lengths.append(len(completion_ids))
        eos_hits += int(seq.stop_reason == "stop")

    return {
        "datums": datums,
        "reverse_kls": reverse_kls,
        "stop_reasons": stop_reasons,
        "lengths": lengths,
        "eos_hits": eos_hits,
    }


async def main(args: argparse.Namespace) -> dict[str, Any]:
    demo.random.seed(args.seed)
    np.random.seed(args.seed)

    # 复用 demo 的数据加载，再截取 offset 之后的片段。
    demo_args = argparse.Namespace(
        dataset_repo="AI-ModelScope/DeepMath-103K",
        dataset_revision="master",
        dataset_dir=REPO_ROOT / "experiments/general-opd/datasets/DeepMath-103K",
        num_shards=args.num_shards,
        force_download=False,
        sample_size=-1,
        seed=args.seed,
    )
    dataset = demo.load_deepmath(demo_args)
    if args.difficulty_max is not None:
        dataset = dataset.filter(
            lambda row: float(row["difficulty"]) <= args.difficulty_max
        )
    dataset = dataset.select(range(args.offset, args.offset + args.train_size))
    print(f"[{args.run_name}] loaded {len(dataset)} train prompts")

    trio.configure(request_timeout_seconds=600)
    service_client = trio.ServiceClient()
    training_client = await service_client.create_lora_training_client_async(
        base_model=args.base_model, rank=args.lora_rank, seed=args.seed
    )
    tokenizer = training_client.get_tokenizer()
    teacher_client = await service_client.create_sampling_client_async(
        base_model=args.teacher_base_model, model_path=args.teacher_model_path
    )

    sampling_params = trio.SamplingParams(
        max_tokens=args.max_tokens,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        stop=[x for x in [tokenizer.eos_token, "<|im_end|>"] if x],
    )
    adam_params = trio.AdamParams(learning_rate=args.learning_rate, beta1=0.9, beta2=0.95)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    checkpoints: dict[str, str] = {}
    student_sampler = None
    t_start = time.time()

    for step in range(args.steps):
        step_start = time.time()
        if student_sampler is None or step % args.sampler_refresh_steps == 0:
            student_sampler = await training_client.save_weights_and_get_sampling_client_async()

        indices = [(step * args.batch_size + i) % len(dataset) for i in range(args.batch_size)]
        batch_rows = dataset.select(indices)
        rollout_results = await asyncio.gather(
            *(
                run_prompt_rollout_tracked(
                    student_sampler, teacher_client, tokenizer, row, args, sampling_params
                )
                for row in batch_rows
            )
        )

        datums, reverse_kls, stop_reasons, lengths = [], [], [], []
        for r in rollout_results:
            datums.extend(r["datums"])
            reverse_kls.extend(r["reverse_kls"])
            stop_reasons.extend(r["stop_reasons"])
            lengths.extend(r["lengths"])
        if not datums:
            raise RuntimeError("No OPD datums were built")

        fwd_bwd_future = await training_client.forward_backward_async(datums, loss_fn="importance_sampling")
        optim_future = await training_client.optim_step_async(adam_params)
        fwd_bwd_result = await fwd_bwd_future
        await optim_future

        elapsed = time.time() - step_start
        total_tokens = int(sum(lengths))
        record = {
            "run": args.run_name,
            "step": step,
            "datums": len(datums),
            "completion_tokens_mean": float(np.mean(lengths)),
            "completion_tokens_total": total_tokens,
            "reverse_kl_mean": float(np.mean(reverse_kls)),
            "reverse_kl_std": float(np.std(reverse_kls)),
            "eos_rate": sum(1 for s in stop_reasons if s == "stop") / len(stop_reasons),
            "stop_reasons": {k: stop_reasons.count(k) for k in sorted(set(stop_reasons))},
            "step_seconds": round(elapsed, 2),
            "tokens_per_second": round(total_tokens / elapsed, 1),
        }
        record.update({f"trainer/{k}": float(v) for k, v in dict(fwd_bwd_result.metrics).items()})
        records.append(record)
        print(
            f"[{args.run_name}] step {step:03d}/{args.steps} kl {record['reverse_kl_mean']:.4f} "
            f"len {record['completion_tokens_mean']:.0f} eos {record['eos_rate']:.2f} "
            f"{record['step_seconds']:.1f}s",
            flush=True,
        )

        if args.save_every > 0 and (step + 1) % args.save_every == 0:
            name = f"{args.run_name}-step{step + 1}"
            save = await training_client.save_weights_for_sampler_async(
                name=name, ttl_seconds=args.checkpoint_ttl_days * 86400
            )
            save = await save
            checkpoints[name] = save.path
            print(f"[{args.run_name}] saved {name}: {save.path}", flush=True)

    # 最终 checkpoint（如果最后一步正好保存过，就不重复）。
    last_name = f"{args.run_name}-step{args.steps}"
    if last_name not in checkpoints:
        save = await training_client.save_weights_for_sampler_async(
            name=last_name, ttl_seconds=args.checkpoint_ttl_days * 86400
        )
        save = await save
        checkpoints[last_name] = save.path

    summary = {
        "run": args.run_name,
        "config": {k: v for k, v in vars(args).items()},
        "checkpoints": checkpoints,
        "records": records,
        "total_seconds": round(time.time() - t_start, 1),
        "total_completion_tokens": sum(r["completion_tokens_total"] for r in records),
        "final_reverse_kl_mean": float(np.mean([r["reverse_kl_mean"] for r in records[-5:]])),
        "mean_step_seconds": float(np.mean([r["step_seconds"] for r in records])),
    }
    out = RUNS_DIR / f"{args.run_name}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.run_name}] done -> {out}")
    print(json.dumps(checkpoints, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
