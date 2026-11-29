#!/usr/bin/env python3
"""生成 Search-R1 的 token / advantage 对齐图（stdlib only）。

用法：python3 study/scripts/search-r1/draw_token_mask.py
输出：study/notes/assets/11-search-r1/02-token-mask.svg
"""

from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "notes/assets/11-search-r1/02-token-mask.svg"

W, H = 840, 430
X0, BW, GAP = 110, 44, 6
STEP = BW + GAP

TOKENS = [1, 2, 3, 10, 11, 4, 5, 6, 7, 20, 21, 22]
OLD_LOGPROB = {3: -0.1, 4: -0.2, 9: -0.3, 10: -0.4, 11: -0.5}
ADVANTAGE = {3: 0.5, 4: 0.5, 9: 0.5, 10: 0.5, 11: 0.5}
SEGMENTS = [
    (0, 3, "system + user", "#eef3f9", "#2265a5"),
    (3, 5, "assistant: search", "#eef3f9", "#2265a5"),
    (5, 9, "tool observation", "#fdf4e6", "#d08c2a"),
    (9, 12, "assistant: Answer", "#eef3f9", "#2265a5"),
]


def box(x, y, fill, stroke, text, text_cls="mono", dash=False, width=1.2):
    style = ' stroke-dasharray="4 3"' if dash else ""
    return (f'<rect x="{x}" y="{y}" width="{BW}" height="34" rx="5" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{width}"{style}/>'
            f'<text x="{x + BW / 2}" y="{y + 22}" class="{text_cls}" '
            f'text-anchor="middle">{escape(str(text))}</text>')


def text(x, y, value, cls="tiny", anchor="start"):
    return (f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{escape(value)}</text>')


parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">
  <title id="title">搜索结果留在上下文，但不进入 loss</title>
  <desc id="desc">一条两轮轨迹的四类 token：system 和 user、assistant 的搜索动作、tool observation、assistant 的最终回答。target 仍然包含 observation token，但 advantage 在 observation 区间为 0，只有 assistant 动作拿到轨迹级 advantage。</desc>
  <style>
    text {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif; fill: #17334a; }}
    .title {{ font-size: 23px; font-weight: 700; }}
    .sub {{ font-size: 13px; fill: #486174; }}
    .head {{ font-size: 13px; font-weight: 700; }}
    .label {{ font-size: 12px; fill: #486174; }}
    .tiny {{ font-size: 11px; fill: #6b7f90; }}
    .mono {{ font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 11.5px; }}
  </style>
  <rect x="1" y="1" width="{W-2}" height="{H-2}" rx="16" fill="#fff" stroke="#d8e3ed" stroke-width="2"/>
  <rect x="24" y="20" width="5" height="31" rx="2" fill="#087e8b"/>
''' + text(43, 44, "搜索结果留在上下文，但不进入 loss", "title")
    + text(43, 66, "一条两轮轨迹的四类 token；observation 的 target 保留，advantage 为 0。", "sub")]

# segment labels and backgrounds
for start, end, name, fill, stroke in SEGMENTS:
    x = X0 + start * STEP
    width = (end - start) * STEP - GAP
    parts.append(f'<rect x="{x}" y="86" width="{width}" height="250" rx="8" fill="{fill}" opacity="0.45"/>')
    parts.append(text(x + width / 2, 102, name, "tiny", "middle"))

# full tokens
parts.append(text(40, 132, "full_tokens", "head"))
for index, token in enumerate(TOKENS):
    fill, stroke = "#eef3f9", "#2265a5"
    if 5 <= index < 9:
        fill, stroke = "#fdf4e6", "#d08c2a"
    parts.append(box(X0 + index * STEP, 112, fill, stroke, token))

# target row (skip first token)
parts.append(text(40, 190, "target", "head"))
parts.append(text(40, 205, "右移一位", "tiny"))
parts.append(box(X0, 170, "#f7fafd", "#c9d7e4", "1", dash=True))
parts.append('<path d="M112 174l40 26" stroke="#b9c9d6" stroke-width="1.2"/>')
parts.append(text(X0 + 20, 222, "只做上下文", "tiny", "middle"))
for index in range(1, 12):
    token = TOKENS[index]
    fill, stroke = "#fff", "#c9d7e4"
    if 5 <= index < 9:
        fill, stroke = "#fff", "#d08c2a"
    elif index >= 9:
        fill, stroke = "#fff", "#2265a5"
    parts.append(box(X0 + index * STEP, 170, fill, stroke, token))

# old logprob row
parts.append(text(40, 248, "old_logprob", "head"))
for index in range(1, 12):
    value = OLD_LOGPROB.get(index, 0.0)
    fill, stroke = "#f7fafd", "#e3eaf2"
    if 5 <= index < 9:
        fill, stroke = "#fff", "#e1c38f"
    elif value != 0:
        fill, stroke = "#fff", "#b8d1ea"
    parts.append(box(X0 + index * STEP, 228, fill, stroke, f"{value:.1f}", "mono"))

# advantage row
parts.append(text(40, 306, "advantage", "head"))
for index in range(1, 12):
    value = ADVANTAGE.get(index, 0.0)
    if 5 <= index < 9:
        fill, stroke = "#fff", "#d08c2a"
    elif value != 0:
        fill, stroke = "#e9f7f8", "#087e8b"
    else:
        fill, stroke = "#f7fafd", "#e3eaf2"
    parts.append(box(X0 + index * STEP, 286, fill, stroke, f"{value:+.2f}", "mono"))

# hinge line
parts.append(f'<path d="M{X0 + STEP} 108V326" stroke="#d08c2a" stroke-width="1.3" stroke-dasharray="5 4"/>')
parts.append(text(X0 + STEP + 6, 348, "prompt 末位预测第一个 assistant token", "tiny"))

# right-side annotations
parts.append(text(720, 132, "12 个 token", "tiny"))
parts.append(text(720, 190, "11 个 target", "tiny"))
parts.append(text(720, 248, "obs 位置填 0", "tiny"))
parts.append(text(720, 306, "obs 位置填 0", "tiny"))

# bottom legend / note
parts.append('<rect x="40" y="366" width="10" height="10" rx="2" fill="#e9f7f8" stroke="#087e8b"/>')
parts.append(text(56, 375, "assistant 动作：A = +0.50", "tiny"))
parts.append('<rect x="220" y="366" width="10" height="10" rx="2" fill="#fff" stroke="#d08c2a"/>')
parts.append(text(236, 375, "observation：target 保留，但 A = 0", "tiny"))
parts.append(text(40, 400, "observation 是环境状态，不是模型动作；它影响后面的决策，却不产生 policy loss。", "label"))

parts.append("</svg>")
OUT.write_text("\n".join(parts) + "\n", encoding="utf-8")
print(f"wrote {OUT}")
