"""纯标准库零外链内联 SVG 统计图表原语（供单因子复盘报告与离线 HTML 研报复用）。

设计约束：
- 仅使用 Python 标准库（html / math / typing），零第三方包、零外链 CDN/JS/CSS；
- 所有数值校验有限性，缺失或不足数据时优雅降级为显式提示框，绝不静默填零。
"""

from __future__ import annotations

import html
import math
from typing import Any, Sequence

PALETTE: tuple[str, ...] = (
    "#e11d48",  # A股红（主曲线 / 做多顶组）
    "#2563eb",  # 深蓝（对照 / 基准）
    "#d97706",  # 琥珀金（超额 / 滚动均值）
    "#0d9488",  # 青绿
    "#7c3aed",  # 紫罗兰
    "#64748b",  # 石板灰（等权 / 中性）
    "#16a34a",  # 绿（做空底组 / 负向）
)


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _is_finite(val: Any) -> bool:
    return (
        val is not None
        and not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
    )


def render_line_chart_svg(
    series_list: Sequence[dict[str, Any]],
    *,
    width: int = 920,
    height: int = 290,
    title: str = "时序曲线图",
    y_format: str = "{:.3f}",
    ref_line: float | None = None,
    ref_label: str | None = None,
    y_floor: float | None = None,
    regions: Sequence[dict[str, Any]] = (),
    empty_message: str = "暂无可绘制的时序数据。",
) -> str:
    """绘制支持多曲线叠加、分段背景区与参考虚线的纯内联 SVG 折线图。

    `series_list` 每项结构：
      {"label": str, "points": [(x_str, y_float), ...], "color"?: str, "dashed"?: bool,
       "fill_rgba"?: str, "stroke_width"?: float}
    `regions` 每项结构：
      {"label": str, "start_x": str, "end_x": str, "fill": str}
    """
    valid_series: list[dict[str, Any]] = []
    for idx, item in enumerate(series_list):
        raw_pts = item.get("points") or []
        clean_pts = [
            (str(x), float(y))
            for x, y in raw_pts
            if x is not None and _is_finite(y)
        ]
        if len(clean_pts) < 2:
            continue
        clean_pts.sort(key=lambda p: p[0])
        valid_series.append(
            {
                "label": str(item.get("label") or f"序列{idx + 1}"),
                "color": str(item.get("color") or PALETTE[idx % len(PALETTE)]),
                "dashed": bool(item.get("dashed", False)),
                "fill_rgba": item.get("fill_rgba"),
                "stroke_width": float(item.get("stroke_width", 2.1)),
                "points": clean_pts,
            }
        )

    if not valid_series:
        return f'<div class="empty">{_esc(empty_message)}</div>'

    x_labels = sorted({x for s in valid_series for x, _ in s["points"]})
    if len(x_labels) < 2:
        return f'<div class="empty">{_esc(empty_message)}</div>'
    x_to_idx = {x: i for i, x in enumerate(x_labels)}

    all_ys = [y for s in valid_series for _, y in s["points"]]
    if ref_line is not None and _is_finite(ref_line):
        all_ys.append(float(ref_line))
    raw_y_min = min(all_ys)
    y_min = raw_y_min
    y_max = max(all_ys)
    if abs(y_max - y_min) < 1e-9:
        pad = max(0.05, abs(y_max) * 0.1)
        y_min -= pad
        y_max += pad
    else:
        pad = (y_max - y_min) * 0.12
        y_min -= pad
        y_max += pad
    if y_floor is not None and _is_finite(y_floor):
        floor_v = float(y_floor)
        if raw_y_min >= floor_v:
            y_min = max(floor_v, y_min)
            if y_max <= y_min + 1e-9:
                y_max = y_min + max(0.1, abs(y_min) * 0.1)

    pad_left = 68
    pad_right = 24
    pad_top = 34
    pad_bottom = 36
    plot_w = max(180, width - pad_left - pad_right)
    plot_h = max(100, height - pad_top - pad_bottom)

    def x_pos(idx: int) -> float:
        return pad_left + (idx / float(max(1, len(x_labels) - 1))) * plot_w

    def y_pos(val: float) -> float:
        ratio = (val - y_min) / (y_max - y_min)
        return pad_top + (1.0 - ratio) * plot_h

    def _find_nearest_idx(target_x: str, *, side: str) -> int:
        if target_x in x_to_idx:
            return x_to_idx[target_x]
        if side == "left":
            for i, d in enumerate(x_labels):
                if d >= target_x:
                    return i
            return len(x_labels) - 1
        for i in range(len(x_labels) - 1, -1, -1):
            if x_labels[i] <= target_x:
                return i
        return 0

    parts: list[str] = [
        '<div class="svg-box">',
        f'<div class="svg-head"><span class="svg-title">{_esc(title)}</span><div class="svg-legend">',
    ]
    for s in valid_series:
        last_y = s["points"][-1][1]
        dash_style = "border-top:2px dashed " + _esc(s["color"]) if s["dashed"] else "background:" + _esc(s["color"])
        parts.append(
            f'<span class="lg-item"><i class="lg-swatch" style="{dash_style}"></i>'
            f'{_esc(s["label"])} <b>{_esc(y_format.format(last_y))}</b></span>'
        )
    parts.append("</div></div>")

    parts.append(
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">'
        f"<title>{_esc(title)}</title>"
        f'<rect x="{pad_left}" y="{pad_top}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#e2e8f0" rx="4"/>'
    )

    # 分段背景区（Train / Valid / Test）
    for reg in regions:
        sx = str(reg.get("start_x") or "")
        ex = str(reg.get("end_x") or "")
        if not sx or not ex or ex < x_labels[0] or sx > x_labels[-1]:
            continue
        i0 = _find_nearest_idx(sx, side="left")
        i1 = _find_nearest_idx(ex, side="right")
        if i1 <= i0:
            continue
        x0 = x_pos(i0)
        x1 = x_pos(i1)
        fill = str(reg.get("fill") or "rgba(148,163,184,0.10)")
        parts.append(
            f'<rect x="{x0:.1f}" y="{pad_top}" width="{max(1.0, x1 - x0):.1f}" height="{plot_h}" fill="{_esc(fill)}"/>'
        )
        if i0 > 0:
            parts.append(
                f'<line x1="{x0:.1f}" y1="{pad_top}" x2="{x0:.1f}" y2="{pad_top + plot_h}" '
                f'stroke="#94a3b8" stroke-width="1" stroke-dasharray="3 3"/>'
            )
        lbl = str(reg.get("label") or "")
        if lbl and (x1 - x0) >= 34:
            parts.append(
                f'<text x="{(x0 + x1) * 0.5:.1f}" y="{pad_top - 10}" text-anchor="middle" '
                f'font-size="11" font-weight="700" fill="#475569">{_esc(lbl)}</text>'
            )

    # 水平网格线与 Y 轴刻度
    ticks = 4
    for i in range(ticks + 1):
        val = y_min + (y_max - y_min) * (i / float(ticks))
        yy = y_pos(val)
        parts.append(
            f'<line x1="{pad_left}" y1="{yy:.1f}" x2="{pad_left + plot_w}" y2="{yy:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_left - 8}" y="{yy + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748b" font-family="ui-monospace,Consolas,monospace">'
            f'{_esc(y_format.format(val))}</text>'
        )

    # 参考水平虚线
    if ref_line is not None and _is_finite(ref_line):
        ry = y_pos(float(ref_line))
        parts.append(
            f'<line x1="{pad_left}" y1="{ry:.1f}" x2="{pad_left + plot_w}" y2="{ry:.1f}" '
            f'stroke="#64748b" stroke-width="1.2" stroke-dasharray="4 4"/>'
        )
        if ref_label:
            parts.append(
                f'<text x="{pad_left + 6}" y="{ry - 4:.1f}" font-size="10.5" fill="#475569">'
                f'{_esc(ref_label)}</text>'
            )

    # X 轴刻度（最多 6 个均匀日期）
    n_x = len(x_labels)
    x_ticks = sorted({0, n_x - 1, *[int(round(k * (n_x - 1) / 5.0)) for k in range(1, 5)]})
    for xi in x_ticks:
        xx = x_pos(xi)
        anchor = "start" if xi == 0 else ("end" if xi == n_x - 1 else "middle")
        parts.append(
            f'<text x="{xx:.1f}" y="{height - 10}" text-anchor="{anchor}" '
            f'font-size="11" fill="#64748b" font-family="ui-monospace,Consolas,monospace">'
            f'{_esc(x_labels[xi])}</text>'
        )

    # 绘制折线与可选面积填充
    base_y = y_pos(float(ref_line)) if (ref_line is not None and _is_finite(ref_line)) else (pad_top + plot_h)
    for s in valid_series:
        coords = [(x_pos(x_to_idx[x]), y_pos(y), x, y) for x, y in s["points"]]
        poly = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy, _, _ in coords)
        if s["fill_rgba"]:
            area = f"{coords[0][0]:.1f},{base_y:.1f} {poly} {coords[-1][0]:.1f},{base_y:.1f}"
            parts.append(f'<polygon points="{area}" fill="{_esc(s["fill_rgba"])}"/>')
        dash_attr = ' stroke-dasharray="5 3"' if s["dashed"] else ""
        parts.append(
            f'<polyline fill="none" stroke="{_esc(s["color"])}" stroke-width="{s["stroke_width"]:.1f}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash_attr} points="{poly}"/>'
        )
        # 抽样挂载少量悬停提示点，兼顾交互体验与 HTML 轻量化
        step = max(1, len(coords) // 36)
        dot_indices = sorted({*range(0, len(coords), step), len(coords) - 1})
        for di in dot_indices:
            cx, cy, xd, yv = coords[di]
            tip = f"{s['label']} | {xd} | {y_format.format(yv)}"
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.6" fill="{_esc(s["color"])}" '
                f'stroke="#ffffff" stroke-width="0.9"><title>{_esc(tip)}</title></circle>'
            )

    parts.append("</svg></div>")
    return "".join(parts)


def _estimate_text_px(text: str, *, font_size: float = 11.5) -> float:
    total = 0.0
    for ch in text:
        total += font_size * (1.02 if ord(ch) > 127 else 0.58)
    return total


def _fit_label_px(text: str, max_px: float, *, font_size: float = 11.5) -> str:
    if _estimate_text_px(text, font_size=font_size) <= max_px:
        return text
    out: list[str] = []
    acc = 0.0
    ell_px = font_size * 0.9
    for ch in text:
        w = font_size * (1.02 if ord(ch) > 127 else 0.58)
        if acc + w + ell_px > max_px:
            break
        out.append(ch)
        acc += w
    return "".join(out) + "…"


def render_bar_chart_svg(
    categories: Sequence[str],
    series_list: Sequence[dict[str, Any]],
    *,
    width: int = 920,
    height: int = 270,
    title: str = "柱状图",
    y_format: str = "{:+.3f}",
    value_labels: bool = True,
    pos_label: str = "正向",
    neg_label: str = "负向",
    empty_message: str = "暂无可绘制的柱状图数据。",
) -> str:
    """绘制支持正负双色或分组并排的纯内联 SVG 垂直柱状图。

    `series_list` 每项结构：
      {"label": str, "values": [float | None, ...], "color"?: str,
       "pos_color"?: str, "neg_color"?: str, "pos_label"?: str, "neg_label"?: str}
    """
    cats = [str(c) for c in categories]
    if not cats or not series_list:
        return f'<div class="empty">{_esc(empty_message)}</div>'

    clean_series: list[dict[str, Any]] = []
    all_vals: list[float] = [0.0]
    for idx, s in enumerate(series_list):
        vals = list(s.get("values") or [])
        norm_vals: list[float | None] = []
        for i in range(len(cats)):
            v = vals[i] if i < len(vals) else None
            if _is_finite(v):
                fv = float(v)
                norm_vals.append(fv)
                all_vals.append(fv)
            else:
                norm_vals.append(None)
        if any(v is not None for v in norm_vals):
            clean_series.append(
                {
                    "label": str(s.get("label") or f"系列{idx + 1}"),
                    "values": norm_vals,
                    "color": s.get("color") or PALETTE[idx % len(PALETTE)],
                    "pos_color": s.get("pos_color"),
                    "neg_color": s.get("neg_color"),
                    "pos_label": s.get("pos_label"),
                    "neg_label": s.get("neg_label"),
                }
            )

    if not clean_series:
        return f'<div class="empty">{_esc(empty_message)}</div>'

    y_min = min(all_vals)
    y_max = max(all_vals)
    if abs(y_max - y_min) < 1e-9:
        y_min -= 0.05
        y_max += 0.05
    else:
        span = y_max - y_min
        y_min -= span * 0.16 if y_min < 0 else 0.0
        y_max += span * 0.16 if y_max > 0 else 0.0

    pad_left = 64
    pad_right = 20
    pad_top = 26
    pad_bottom = 42
    plot_w = max(180, width - pad_left - pad_right)
    plot_h = max(100, height - pad_top - pad_bottom)

    def y_pos(v: float) -> float:
        return pad_top + (1.0 - (v - y_min) / (y_max - y_min)) * plot_h

    y_zero = y_pos(0.0)
    parts: list[str] = [
        '<div class="svg-box">',
        f'<div class="svg-head"><span class="svg-title">{_esc(title)}</span><div class="svg-legend">',
    ]
    if len(clean_series) > 1:
        for s in clean_series:
            parts.append(
                f'<span class="lg-item"><i class="lg-swatch" style="background:{_esc(s["color"])}"></i>'
                f'{_esc(s["label"])}</span>'
            )
    else:
        s0 = clean_series[0]
        if s0.get("pos_color") and s0.get("neg_color"):
            eff_pos_lbl = str(s0.get("pos_label") or pos_label or "正向")
            eff_neg_lbl = str(s0.get("neg_label") or neg_label or "负向")
            parts.append(
                f'<span class="lg-item"><i class="lg-swatch" style="background:{_esc(s0["pos_color"])}"></i>{_esc(eff_pos_lbl)}</span>'
                f'<span class="lg-item"><i class="lg-swatch" style="background:{_esc(s0["neg_color"])}"></i>{_esc(eff_neg_lbl)}</span>'
            )
        else:
            parts.append(
                f'<span class="lg-item"><i class="lg-swatch" style="background:{_esc(s0["color"])}"></i>'
                f'{_esc(s0["label"])}</span>'
            )
    parts.append("</div></div>")

    parts.append(
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">'
        f"<title>{_esc(title)}</title>"
        f'<rect x="{pad_left}" y="{pad_top}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#e2e8f0" rx="4"/>'
    )

    ticks = 4
    for i in range(ticks + 1):
        val = y_min + (y_max - y_min) * (i / float(ticks))
        yy = y_pos(val)
        parts.append(
            f'<line x1="{pad_left}" y1="{yy:.1f}" x2="{pad_left + plot_w}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_left - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" '
            f'fill="#64748b" font-family="ui-monospace,Consolas,monospace">{_esc(y_format.format(val))}</text>'
        )

    parts.append(
        f'<line x1="{pad_left}" y1="{y_zero:.1f}" x2="{pad_left + plot_w}" y2="{y_zero:.1f}" '
        f'stroke="#64748b" stroke-width="1.3"/>'
    )

    n_cats = len(cats)
    n_ser = len(clean_series)
    slot_w = plot_w / float(n_cats)
    inner_w = slot_w * 0.72
    bar_w = max(4.0, (inner_w - max(0, n_ser - 1) * 3.0) / float(n_ser))
    show_lbl = value_labels and (n_cats * n_ser <= 16)

    for ci, cat in enumerate(cats):
        slot_x = pad_left + ci * slot_w
        cx_center = slot_x + slot_w * 0.5
        start_x = cx_center - (n_ser * bar_w + max(0, n_ser - 1) * 3.0) * 0.5
        for si, s in enumerate(clean_series):
            val = s["values"][ci]
            if val is None:
                continue
            bx = start_x + si * (bar_w + 3.0)
            yv = y_pos(val)
            by = min(y_zero, yv)
            bh = max(1.5, abs(yv - y_zero))
            if s.get("pos_color") and s.get("neg_color"):
                fill = s["pos_color"] if val >= 0 else s["neg_color"]
            else:
                fill = s["color"]
            tip = f"{cat} | {s['label']} | {y_format.format(val)}"
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'rx="2" fill="{_esc(fill)}"><title>{_esc(tip)}</title></rect>'
            )
            if show_lbl:
                lbl_y = by - 4.0 if val >= 0 else by + bh + 11.0
                parts.append(
                    f'<text x="{bx + bar_w * 0.5:.1f}" y="{lbl_y:.1f}" text-anchor="middle" '
                    f'font-size="10" fill="#334155" font-family="ui-monospace,Consolas,monospace">'
                    f'{_esc(y_format.format(val))}</text>'
                )

        # X 轴类目名
        parts.append(
            f'<text x="{cx_center:.1f}" y="{height - 14}" text-anchor="middle" '
            f'font-size="11" fill="#475569">{_esc(cat)}</text>'
        )

    parts.append("</svg></div>")
    return "".join(parts)


def render_corr_bar_svg(
    items: Sequence[tuple[str, float, str]],
    *,
    width: int = 920,
    threshold: float = 0.70,
    title: str = "样本内截面秩相关性排重（[-1, +1]）",
    empty_message: str = "暂无可比对的因子相关性记录。",
) -> str:
    """绘制带 ±threshold 警戒线的双向水平相关性条形图。

    `items`: [(factor_label, corr_value, group_tag), ...]
    """
    valid = [(str(k), float(v), str(g)) for k, v, g in items if _is_finite(v)]
    if not valid:
        return f'<div class="empty">{_esc(empty_message)}</div>'
    valid.sort(key=lambda x: abs(x[1]), reverse=True)

    full_labels = [f"[{grp}] {lbl}" if grp else lbl for lbl, _, grp in valid]
    max_lbl_px = max((_estimate_text_px(s, font_size=11.5) for s in full_labels), default=180.0)
    pad_left = max(210, min(360, int(math.ceil(max_lbl_px)) + 20))
    row_h = 28
    pad_top = 28
    pad_bottom = 26
    pad_right = 68
    height = pad_top + pad_bottom + len(valid) * row_h
    plot_w = max(200, width - pad_left - pad_right)

    def x_pos(val: float) -> float:
        clamped = max(-1.0, min(1.0, val))
        return pad_left + ((clamped + 1.0) * 0.5) * plot_w

    x0 = x_pos(0.0)
    x_pos_th = x_pos(threshold)
    x_neg_th = x_pos(-threshold)

    parts: list[str] = [
        '<div class="svg-box">',
        f'<div class="svg-head"><span class="svg-title">{_esc(title)}</span>'
        f'<div class="svg-legend">'
        f'<span class="lg-item"><i class="lg-swatch" style="background:#dc2626"></i>超出警戒线 |r|&gt;{threshold:.2f}</span>'
        f'<span class="lg-item"><i class="lg-swatch" style="background:#2563eb"></i>正相关</span>'
        f'<span class="lg-item"><i class="lg-swatch" style="background:#0d9488"></i>负相关</span>'
        f"</div></div>",
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">'
        f"<title>{_esc(title)}</title>"
        f'<rect x="{pad_left}" y="{pad_top}" width="{plot_w}" height="{len(valid) * row_h}" fill="#f8fafc" stroke="#e2e8f0" rx="4"/>',
    ]

    for tick in (-1.0, -0.5, 0.0, 0.5, 1.0):
        xx = x_pos(tick)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{pad_top}" x2="{xx:.1f}" y2="{pad_top + len(valid) * row_h}" '
            f'stroke="{"#64748b" if tick == 0 else "#e2e8f0"}" stroke-width="{"1.2" if tick == 0 else "1"}"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{height - 8}" text-anchor="middle" font-size="10.5" '
            f'fill="#64748b" font-family="ui-monospace,Consolas,monospace">{tick:+.1f}</text>'
        )

    for th_x in (x_neg_th, x_pos_th):
        parts.append(
            f'<line x1="{th_x:.1f}" y1="{pad_top}" x2="{th_x:.1f}" y2="{pad_top + len(valid) * row_h}" '
            f'stroke="#dc2626" stroke-width="1.1" stroke-dasharray="4 3"/>'
        )

    avail_lbl_px = float(pad_left - 14)
    for idx, (label, val, grp) in enumerate(valid):
        cy = pad_top + idx * row_h + row_h * 0.5
        xv = x_pos(val)
        bx = min(x0, xv)
        bw = max(2.0, abs(xv - x0))
        if abs(val) > threshold:
            fill = "#dc2626"
        else:
            fill = "#2563eb" if val >= 0 else "#0d9488"
        full_lbl = f"[{grp}] {label}" if grp else label
        shown_lbl = _fit_label_px(full_lbl, avail_lbl_px, font_size=11.5)
        parts.append(
            f'<text x="{pad_left - 8}" y="{cy + 4:.1f}" text-anchor="end" font-size="11.5" '
            f'fill="#1e293b"><title>{_esc(full_lbl)}: {val:+.4f}</title>{_esc(shown_lbl)}</text>'
        )
        parts.append(
            f'<rect x="{bx:.1f}" y="{cy - 8:.1f}" width="{bw:.1f}" height="16" rx="3" fill="{fill}">'
            f'<title>{_esc(full_lbl)}: {val:+.4f}</title></rect>'
        )
        parts.append(
            f'<text x="{pad_left + plot_w + 8}" y="{cy + 4:.1f}" font-size="11.5" font-weight="700" '
            f'fill="{"#b91c1c" if abs(val) > threshold else "#334155"}" '
            f'font-family="ui-monospace,Consolas,monospace">{val:+.3f}</text>'
        )

    parts.append("</svg></div>")
    return "".join(parts)
