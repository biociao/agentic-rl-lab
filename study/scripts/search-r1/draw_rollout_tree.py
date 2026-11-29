#!/usr/bin/env python3
"""生成 Search-R1 的 group rollout 树状图（stdlib only）。

用法：python3 study/scripts/search-r1/draw_rollout_tree.py
输出：study/notes/assets/11-search-r1/01-rollout-tree.svg
"""

from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "notes/assets/11-search-r1/01-rollout-tree.svg"

W, H = 880, 580
TOP, GAP, ROW_H = 84, 54, 32
ROWS = 8


def row_y(index):
    return TOP + index * GAP


def rect(x, y, w, h, fill, stroke, rx=6, width=1.2):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')


def text(x, y, value, cls="tiny", anchor="start"):
    return (f'<text x="{x}" y="{y}" class="{cls}" '
            f'text-anchor="{anchor}">{escape(value)}</text>')


def arrow(x1, y1, x2, y2, color="#8aa5b8"):
    return (f'<path d="M{x1} {y1}H{x2}" stroke="{color}" stroke-width="1.2"/>'
            f'<path d="M{x2-6} {y1-4}l6 4-6 4z" fill="{color}"/>')


parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">
  <title id="title">group rollout 是一棵树：共享根，搜索后分叉</title>
  <desc id="desc">同一道题的第一轮 8 条轨迹共享 prompt，用一个 num_samples=8 的请求采样；搜索后 query 和 observation 不同，下一轮 prompt 不同，只能每条轨迹各发一个 num_samples=1 的请求；最后按同题组均值计算 advantage。</desc>
  <style>
    text {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif; fill: #17334a; }}
    .title {{ font-size: 23px; font-weight: 700; }}
    .sub {{ font-size: 13.5px; fill: #486174; }}
    .head {{ font-size: 13.5px; font-weight: 700; }}
    .label {{ font-size: 12px; fill: #486174; }}
    .tiny {{ font-size: 11px; fill: #6b7f90; }}
    .mono {{ font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 11.5px; }}
  </style>
  <rect x="1" y="1" width="{W-2}" height="{H-2}" rx="16" fill="#fff" stroke="#d8e3ed" stroke-width="2"/>
  <rect x="24" y="20" width="5" height="31" rx="2" fill="#087e8b"/>
''' + text(43, 44, "group rollout 是一棵树：共享根，搜索后分叉", "title")
    + text(43, 66, "第一轮 1 个请求 × 8 samples；搜索之后，每条轨迹 1 个请求 × 1 sample。", "sub")]

# root + first assistant
parts.append(rect(28, 214, 150, 88, "#eef3f9", "#2265a5", 10, 1.6))
parts.append(text(44, 240, "同一个根 prompt", "head"))
parts.append(text(44, 262, "system + question", "label"))
parts.append(text(44, 282, "8 条轨迹从这里出发", "tiny"))

parts.append(rect(214, 214, 150, 88, "#e9f7f8", "#087e8b", 10, 1.6))
parts.append(text(230, 240, "第 1 轮 assistant", "head"))
parts.append(text(230, 262, "8 个搜索动作", "label"))
parts.append(text(230, 282, "num_samples = 8", "tiny"))

parts.append('<path d="M178 258H208" stroke="#5b7386" stroke-width="1.8" fill="none"/>')
parts.append('<path d="M202 252l7 6-7 6z" fill="#5b7386"/>')

# fan
for index in range(ROWS):
    y = row_y(index) + ROW_H // 2
    color = "#d08c2a" if index == 3 else "#b9c9d6"
    parts.append(f'<path d="M364 258C392 258 392 {y} 414 {y}" stroke="{color}" stroke-width="1.2" fill="none"/>')

# highlight
parts.append(rect(406, row_y(3) - 8, 382, 48, "#fff8ea", "#d08c2a", 9, 1.4))

for index in range(ROWS):
    y = row_y(index)
    accent = index == 3
    pill_stroke = "#d08c2a" if accent else "#8aa5b8"
    box_stroke = "#e1c38f" if accent else "#c9d7e4"
    pill_fill = "#fff" if accent else "#fff"
    parts.append(rect(414, y, 54, ROW_H, pill_fill, pill_stroke, 15))
    parts.append(text(441, y + 20, f"q{index}", "mono", "middle"))
    parts.append(arrow(470, y + 16, 486, y + 16, "#d08c2a" if accent else "#8aa5b8"))
    parts.append(rect(490, y, 66, ROW_H, "#fff" if accent else "#f7fafd", box_stroke))
    parts.append(text(523, y + 20, "search", "tiny", "middle"))
    parts.append(arrow(558, y + 16, 568, y + 16, "#d08c2a" if accent else "#8aa5b8"))
    parts.append(rect(572, y, 78, ROW_H, "#fff" if accent else "#f7fafd", box_stroke))
    parts.append(text(611, y + 20, f"obs{index}", "tiny", "middle"))
    parts.append(arrow(652, y + 16, 662, y + 16, "#d08c2a" if accent else "#8aa5b8"))
    parts.append(rect(666, y, 82, ROW_H, "#fdeccb" if accent else "#fff5e3",
                      "#d08c2a" if accent else "#d9b477"))
    parts.append(text(707, y + 20, f"prompt {index + 1}", "tiny", "middle"))
    parts.append(text(800, y + 12, "1 sample"))
    parts.append(text(800, y + 27, "r = 1.0" if accent else "r = 0.0"))

# left notes
parts.append(rect(28, 322, 336, 76, "#f7fafd", "#c9d7e4", 10))
parts.append(text(44, 346, "组只用于算 advantage", "head"))
parts.append(text(44, 368, "8 条轨迹的 reward 减组均值 0.125", "label"))
parts.append(text(44, 388, "q3: +0.875；其余: −0.125", "tiny"))

parts.append(rect(28, 416, 336, 100, "#eef7f7", "#9bc9cc", 10))
parts.append(text(44, 440, "为什么不能一直共享 prompt", "head"))
parts.append(text(44, 462, "query_i 不同 → observation_i 不同", "label"))
parts.append(text(44, 482, "→ 下一轮 prompt_i 不同", "label"))
parts.append(text(44, 502, "所以第二轮起必须 num_samples=1", "tiny"))

parts.append(rect(28, 534, 824, 24, "#f2f6fa", "#f2f6fa", 6))
parts.append(text(42, 550, "第一轮可以合并成 1 个请求，是因为 8 条轨迹共享同一个根；搜索之后它们已经是 8 个不同的上下文。", "tiny"))

parts.append("</svg>")
OUT.write_text("\n".join(parts) + "\n", encoding="utf-8")
print(f"wrote {OUT}")
