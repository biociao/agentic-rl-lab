"""汇总 Task05 的训练曲线与评测结果，并生成笔记用的 SVG 图。

数据来源：
  study/scripts/general-opd/runs/*.json     训练器写出的逐步指标
  study/scripts/general-opd/eval/*.json     05_eval_deepmath.py 写出的逐题结果

用法：
  uv run python study/scripts/general-opd/07_analyze.py
  uv run python study/scripts/general-opd/07_analyze.py --no-figures
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
RUNS_DIR = SCRIPT_DIR / "runs"
EVAL_DIR = SCRIPT_DIR / "eval"
ASSETS = REPO_ROOT / "study/notes/assets/05b-general-opd"

TEAL = "#087e8b"
AMBER = "#d08c2a"
RED = "#c0504d"
INK = "#17334a"
MUTED = "#6b7f90"
GRID = "#eef3f8"
BORDER = "#d8e3ed"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """双侧精确 McNemar：b = 对→错，c = 错→对。"""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (2**n)
    return min(1.0, 2 * tail)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_runs() -> dict[str, dict[str, Any]]:
    runs = {}
    for path in sorted(RUNS_DIR.glob("*.json")):
        data = load_json(path)
        if "records" in data and not data["run"].startswith("smoke"):
            runs[data["run"]] = data
    return runs


def load_evals() -> dict[str, dict[str, Any]]:
    evals = {}
    for path in sorted(EVAL_DIR.glob("*.json")):
        data = load_json(path)
        if "summary" in data and "correct" in data["summary"]:
            evals[path.stem] = data
    return evals


def paired(base: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    base_map = {r["index"]: r for r in base["results"]}
    other_map = {r["index"]: r for r in other["results"]}
    common = sorted(set(base_map) & set(other_map))
    b = sum(1 for i in common if base_map[i]["correct"] and not other_map[i]["correct"])
    c = sum(1 for i in common if not base_map[i]["correct"] and other_map[i]["correct"])
    n = len(common)
    acc_base = sum(base_map[i]["correct"] for i in common) / n
    acc_other = sum(other_map[i]["correct"] for i in common) / n
    return {
        "n": n,
        "base_acc": acc_base,
        "other_acc": acc_other,
        "delta": acc_other - acc_base,
        "right_to_wrong": b,
        "wrong_to_right": c,
        "mcnemar_p": mcnemar_exact(b, c),
    }


def summarize_eval(data: dict[str, Any]) -> dict[str, Any]:
    s = data["summary"]
    lo, hi = wilson(s["correct"], s["n"])
    return {
        "checkpoint": s["checkpoint"],
        "n": s["n"],
        "correct": s["correct"],
        "acc": s["accuracy"],
        "ci": [lo, hi],
        "extract": s["extracted_rate"],
        "trunc": s["truncated_rate"],
        "len_mean": s["length_mean"],
    }


def print_tables(runs: dict[str, dict[str, Any]], evals: dict[str, dict[str, Any]]) -> None:
    print("## 训练曲线\n")
    for name, run in runs.items():
        recs = run["records"]
        kls = [r["reverse_kl_mean"] for r in recs]
        print(
            f"- {name}: {len(recs)} steps, kl {kls[0]:.4f} -> {kls[-1]:.4f}, "
            f"mean {sum(kls)/len(kls):.4f}, eos {recs[-1]['eos_rate']:.2f}, "
            f"{run['mean_step_seconds']:.1f}s/step, {run['total_completion_tokens']} tokens"
        )

    print("\n## 评测汇总\n")
    print("| eval | acc | 95% CI | extract | trunc | len |")
    print("| --- | ---: | --- | ---: | ---: | ---: |")
    for key, data in evals.items():
        s = summarize_eval(data)
        print(
            f"| {key} | {s['acc']*100:.1f}% | "
            f"{s['ci'][0]*100:.1f}–{s['ci'][1]*100:.1f}% | "
            f"{s['extract']*100:.0f}% | {s['trunc']*100:.0f}% | {s['len_mean']:.0f} |"
        )

    if "base-easy60" in evals:
        base = evals["base-easy60"]
        print("\n## 与 base 的配对比较\n")
        print("| eval | Δacc | 对→错 | 错→对 | McNemar p |")
        print("| --- | ---: | ---: | ---: | ---: |")
        for key, data in evals.items():
            if key == "base-easy60":
                continue
            p = paired(base, data)
            print(
                f"| {key} | {p['delta']*100:+.1f}pp | {p['right_to_wrong']} | "
                f"{p['wrong_to_right']} | {p['mcnemar_p']:.3f} |"
            )


def make_figures(runs: dict[str, dict[str, Any]], evals: dict[str, dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ASSETS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"],
            "axes.edgecolor": BORDER,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "svg.fonttype": "none",
        }
    )

    def style(ax: Any) -> None:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)

    # 图 1：主实验 KL / EOS / 长度
    main = runs.get("easy-b1.0")
    if main:
        recs = main["records"]
        steps = [r["step"] for r in recs]
        fig, axes = plt.subplots(3, 1, figsize=(7.6, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 0.9, 0.9]})
        ax = axes[0]
        kls = [r["reverse_kl_mean"] for r in recs]
        ax.plot(steps, kls, color=TEAL, linewidth=2, marker="o", markersize=3.5)
        ax.axhline(sum(kls) / len(kls), color=AMBER, linestyle="--", linewidth=1.2, label=f"均值 {sum(kls)/len(kls):.4f}")
        ax.set_ylabel("reverse KL")
        ax.set_title("30 步 OPD：KL 没有趋势，EOS 与长度在抖", fontsize=13, loc="left", fontweight="bold")
        ax.legend(frameon=False, fontsize=9)
        style(ax)

        ax = axes[1]
        ax.plot(steps, [r["eos_rate"] * 100 for r in recs], color=TEAL, linewidth=2, marker="o", markersize=3.5)
        ax.set_ylabel("EOS 率 (%)")
        ax.set_ylim(0, 105)
        style(ax)

        ax = axes[2]
        ax.plot(steps, [r["completion_tokens_mean"] for r in recs], color=AMBER, linewidth=2, marker="o", markersize=3.5)
        ax.set_ylabel("completion 长度")
        ax.set_xlabel("step")
        style(ax)
        fig.tight_layout()
        fig.savefig(ASSETS / "01-main-curve.svg", bbox_inches="tight")
        plt.close(fig)

    # 图 2：准确率条形图
    order = ["base-easy60", "eval-step10", "eval-step20", "eval-step30"]
    present = [k for k in order if k in evals]
    if present:
        labels = {"base-easy60": "base", "eval-step10": "step 10", "eval-step20": "step 20", "eval-step30": "step 30"}
        vals = [evals[k]["summary"]["accuracy"] * 100 for k in present]
        lo = [evals[k]["summary"]["accuracy"] * 100 - wilson(evals[k]["summary"]["correct"], evals[k]["summary"]["n"])[0] * 100 for k in present]
        hi = [wilson(evals[k]["summary"]["correct"], evals[k]["summary"]["n"])[1] * 100 - evals[k]["summary"]["accuracy"] * 100 for k in present]
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        colors = [MUTED] + [TEAL] * (len(present) - 1)
        bars = ax.bar([labels[k] for k in present], vals, color=colors, width=0.55, yerr=[lo, hi], capsize=4, error_kw={"ecolor": INK, "lw": 1})
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 2.5, f"{v:.0f}%", ha="center", fontsize=10, fontweight="bold")
        ax.set_ylim(0, 100)
        ax.set_ylabel("accuracy (%)")
        ax.set_title("60 道简单题：base 与 OPD 训练中的 checkpoint", fontsize=13, loc="left", fontweight="bold")
        style(ax)
        fig.tight_layout()
        fig.savefig(ASSETS / "02-accuracy.svg", bbox_inches="tight")
        plt.close(fig)

    # 图 3：β 扫描
    beta_runs = [k for k in ("easy-b0.2", "easy-b1.0", "easy-b3.0") if k in runs]
    if len(beta_runs) >= 2:
        fig, ax = plt.subplots(figsize=(6.8, 3.8))
        colors = {"easy-b0.2": MUTED, "easy-b1.0": TEAL, "easy-b3.0": AMBER}
        for name in beta_runs:
            recs = runs[name]["records"][:15]
            ax.plot([r["step"] for r in recs], [r["reverse_kl_mean"] for r in recs], color=colors[name], linewidth=2, label=name.replace("easy-b", "β="))
        ax.set_xlabel("step")
        ax.set_ylabel("reverse KL")
        ax.set_title("β 0.2 / 1.0 / 3.0：KL 曲线交织，看不出分离", fontsize=13, loc="left", fontweight="bold")
        ax.legend(frameon=False)
        style(ax)
        fig.tight_layout()
        fig.savefig(ASSETS / "03-beta.svg", bbox_inches="tight")
        plt.close(fig)

    # 图 4：stale vs on-policy
    stale_runs = [k for k in ("easy-b1.0", "easy-stale8") if k in runs]
    if len(stale_runs) == 2:
        fig, ax = plt.subplots(figsize=(6.8, 3.8))
        for name, color, label in (("easy-b1.0", TEAL, "refresh = 1"), ("easy-stale8", RED, "refresh = 8")):
            recs = runs[name]["records"][:15]
            ax.plot([r["step"] for r in recs], [r["reverse_kl_mean"] for r in recs], color=color, linewidth=2, label=label)
        ax.set_xlabel("step")
        ax.set_ylabel("reverse KL")
        ax.set_title("refresh=8 与 refresh=1：15 步内 KL 曲线几乎重合", fontsize=13, loc="left", fontweight="bold")
        ax.legend(frameon=False)
        style(ax)
        fig.tight_layout()
        fig.savefig(ASSETS / "04-stale.svg", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args()
    runs = load_runs()
    evals = load_evals()
    print_tables(runs, evals)
    if not args.no_figures:
        make_figures(runs, evals)
        print(f"\nfigures -> {ASSETS}")


if __name__ == "__main__":
    main()
