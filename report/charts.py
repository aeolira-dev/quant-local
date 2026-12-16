"""纯标准库零外链内联 SVG 统计图表原语（供单因子复盘报告与离线 HTML 研报复用）。

设计约束：
- 仅使用 Python 标准库（html / math / typing），零第三方包、零外链 CDN/JS/CSS；
- 所有数值校验有限性，缺失或不足数据时优雅降级为显式提示框，绝不静默填零。
"""

from __future__ import annotations

import html
import json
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

CHART_INTERACTIVE_CSS = """
.chart-stage{position:relative}
.chart-interactive .chart-svg{user-select:none;-webkit-user-select:none}
.chart-series-group.is-hidden{display:none}
.lg-toggle{font:inherit;display:inline-flex;align-items:center;gap:5px;padding:3px 9px;border:1px solid #cbd5e1;border-radius:999px;background:#f8fafc;color:#1e293b;cursor:pointer;line-height:1.35;transition:opacity .15s,background .15s,border-color .15s}
.lg-toggle:hover{background:#eff6ff;border-color:#93c5fd}
.lg-toggle.is-off{opacity:.48;background:#f1f5f9;border-style:dashed;color:#64748b}
.lg-toggle.is-off .lg-label{text-decoration:line-through}
.lg-badge{display:inline-block;font-size:10.5px;font-weight:700;padding:0 5px;border-radius:4px;background:#e2e8f0;color:#475569;line-height:1.45}
.lg-badge.lg-badge-warn{background:#fef3c7;color:#92400e;border:1px solid #fcd34d}
.lg-badge.lg-badge-muted{background:#f1f5f9;color:#64748b;border:1px solid #cbd5e1}
.lg-badge.lg-badge-bench{background:#dbeafe;color:#1e40af}
.chart-controls{display:none;align-items:center;gap:8px;flex-wrap:wrap;margin:0 0 8px;font-size:12px}
.js .chart-controls{display:flex}
.chart-note{font-size:12px;color:#64748b;margin-top:8px;line-height:1.6}
.chart-tooltip{position:absolute;top:12px;left:12px;z-index:20;pointer-events:none;background:rgba(15,23,42,.93);color:#f8fafc;border:1px solid rgba(148,163,184,.32);border-radius:8px;padding:7px 10px;font-size:12px;line-height:1.5;box-shadow:0 8px 20px rgba(15,23,42,.22);white-space:nowrap;min-width:152px}
.chart-tooltip .ct-date{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11.8px;font-weight:700;color:#fde68a;margin-bottom:3px;padding-bottom:3px;border-bottom:1px solid rgba(148,163,184,.25)}
.chart-tooltip .ct-row{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:2px}
.chart-tooltip .ct-lbl{display:inline-flex;align-items:center;gap:6px;color:#e2e8f0}
.chart-tooltip .ct-dot{width:8px;height:8px;border-radius:50%;display:inline-block;flex:0 0 auto}
.chart-tooltip .ct-val{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-weight:700;color:#ffffff}
.chart-tooltip .ct-excess{margin-top:4px;padding-top:4px;border-top:1px dashed rgba(148,163,184,.32)}
.chart-tooltip .ct-excess .ct-lbl{color:#cbd5e1}
.chart-tooltip .ct-val.ct-pos{color:#fda4af}
.chart-tooltip .ct-val.ct-neg{color:#86efac}
@media print{.chart-tooltip,.chart-crosshair,.chart-hover-dot{display:none!important}}
""".strip()

CHART_SYNC_SCRIPT = """
(() => {
  if (window.__quantChartSyncInit) return;
  window.__quantChartSyncInit = true;
  const boxes = Array.from(document.querySelectorAll('.svg-box.chart-interactive'));
  if (!boxes.length) return;

  const fmtVal = (val, fmtStr, showCum) => {
    const clean = Math.abs(val) < 1e-12 ? 0 : val;
    const m = /\\{:(\\+)?\\.(\\d+)f\\}(.*)$/.exec(fmtStr || '{:.3f}');
    let out;
    if (m) {
      const signed = Boolean(m[1]);
      const digits = Number(m[2]);
      const suffix = m[3] || '';
      out = (signed && clean > 0 ? '+' : '') + clean.toFixed(digits) + suffix;
    } else {
      out = String(clean);
    }
    if (showCum) {
      const cum = (clean - 1) * 100;
      const cumClean = Math.abs(cum) < 1e-9 ? 0 : cum;
      const sign = cumClean > 0 ? '+' : '';
      out += '（累计 ' + sign + cumClean.toFixed(2) + '%）';
    }
    return out;
  };

  const findDateIdx = (labels, targetDate, fallbackRatio) => {
    const n = labels.length;
    if (n <= 1) return 0;
    let lo = 0;
    let hi = n - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const v = labels[mid];
      if (v === targetDate) return mid;
      if (v < targetDate) lo = mid + 1;
      else hi = mid - 1;
    }
    if (lo <= 0) return 0;
    if (lo >= n) return n - 1;
    return Math.max(0, Math.min(n - 1, Math.round(fallbackRatio * (n - 1))));
  };

  const charts = [];
  const groups = new Map();

  for (const box of boxes) {
    const dataEl = box.querySelector('script.chart-data[type="application/json"]');
    const svg = box.querySelector('svg.chart-svg');
    const stage = box.querySelector('.chart-stage') || box;
    const crosshair = svg ? svg.querySelector('.chart-crosshair') : null;
    const tooltip = box.querySelector('.chart-tooltip');
    if (!dataEl || !svg || !crosshair) continue;
    let data;
    try {
      data = JSON.parse(dataEl.textContent || '{}');
    } catch (_e) {
      continue;
    }
    if (!Array.isArray(data.x_labels) || data.x_labels.length < 1) continue;
    const dots = Array.from(svg.querySelectorAll('.chart-hover-dot'));
    const seriesGroups = new Map();
    for (const g of svg.querySelectorAll('.chart-series-group[data-series-idx]')) {
      seriesGroups.set(Number(g.dataset.seriesIdx), g);
    }
    const toggleBtns = new Map();
    for (const btn of box.querySelectorAll('.lg-toggle[data-series-idx]')) {
      toggleBtns.set(Number(btn.dataset.seriesIdx), btn);
    }
    const visible = (data.series || []).map((s, si) => {
      if (s && s.visible === false) return false;
      const grp = seriesGroups.get(si);
      return !(grp && grp.classList.contains('is-hidden'));
    });
    const syncGroup = box.dataset.syncGroup || '';
    const item = {
      box,
      stage,
      svg,
      data,
      crosshair,
      dots,
      tooltip,
      syncGroup,
      seriesGroups,
      toggleBtns,
      visible,
    };
    charts.push(item);
    if (syncGroup) {
      if (!groups.has(syncGroup)) groups.set(syncGroup, []);
      groups.get(syncGroup).push(item);
    }
  }

  const hideChart = (c) => {
    c.crosshair.style.display = 'none';
    for (const d of c.dots) d.style.display = 'none';
    if (c.tooltip) c.tooltip.hidden = true;
  };

  const setSeriesVisible = (c, si, show) => {
    const vis = Boolean(show);
    c.visible[si] = vis;
    const grp = c.seriesGroups.get(si);
    if (grp) grp.classList.toggle('is-hidden', !vis);
    const btn = c.toggleBtns.get(si);
    if (btn) {
      btn.classList.toggle('is-off', !vis);
      btn.setAttribute('aria-pressed', vis ? 'true' : 'false');
    }
    if (!vis && c.dots[si]) {
      c.dots[si].style.display = 'none';
    }
  };

  const renderChartAt = (c, targetDate, ratio, directIdx) => {
    const d = c.data;
    const n = d.x_labels.length;
    let idx = directIdx;
    if (idx === null || idx < 0 || idx >= n || d.x_labels[idx] !== targetDate) {
      idx = findDateIdx(d.x_labels, targetDate, ratio);
    }
    const xSvg = n <= 1
      ? (d.pad_left + d.plot_w * 0.5)
      : (d.pad_left + (idx / Math.max(1, n - 1)) * d.plot_w);
    c.crosshair.setAttribute('x1', xSvg.toFixed(1));
    c.crosshair.setAttribute('x2', xSvg.toFixed(1));
    c.crosshair.setAttribute('y1', String(d.pad_top));
    c.crosshair.setAttribute('y2', String(d.pad_top + d.plot_h));
    c.crosshair.style.display = '';

    const ySpan = (d.y_max - d.y_min) || 1;
    let anchorYSvg = d.pad_top + d.plot_h * 0.35;
    let hasAnchor = false;
    const rows = [];
    let stratVal = null;
    const benchVals = [];

    for (let si = 0; si < (d.series || []).length; si += 1) {
      const s = d.series[si];
      const dot = c.dots[si];
      if (c.visible[si] === false) {
        if (dot) dot.style.display = 'none';
        continue;
      }
      const v = Array.isArray(s.values) ? s.values[idx] : null;
      if (v === null || v === undefined || !Number.isFinite(Number(v))) {
        if (dot) dot.style.display = 'none';
        continue;
      }
      const num = Number(v);
      const ySvg = d.pad_top + (1 - (num - d.y_min) / ySpan) * d.plot_h;
      if (dot) {
        dot.setAttribute('cx', xSvg.toFixed(1));
        dot.setAttribute('cy', ySvg.toFixed(1));
        dot.style.display = '';
      }
      if (!hasAnchor) {
        anchorYSvg = ySvg;
        hasAnchor = true;
      }
      if (s.role === 'strategy' && stratVal === null) {
        stratVal = num;
      } else if (s.role === 'benchmark') {
        benchVals.push({
          label: s.short_label || s.label || '基准',
          val: num,
          isPrimary: Boolean(s.is_primary_benchmark),
        });
      }
      let txt = fmtVal(num, s.y_format || d.y_format, Boolean(s.show_cum_return));
      if (s.tooltip_note) txt += ' · ' + s.tooltip_note;
      rows.push({
        label: s.label || ('序列' + (si + 1)),
        color: s.color || '#e11d48',
        text: txt,
      });
    }

    if (c.tooltip && rows.length) {
      c.tooltip.textContent = '';
      const dateDiv = document.createElement('div');
      dateDiv.className = 'ct-date';
      dateDiv.textContent = d.x_labels[idx];
      c.tooltip.appendChild(dateDiv);
      for (const r of rows) {
        const rowDiv = document.createElement('div');
        rowDiv.className = 'ct-row';
        const lblSpan = document.createElement('span');
        lblSpan.className = 'ct-lbl';
        const dotEl = document.createElement('i');
        dotEl.className = 'ct-dot';
        dotEl.style.background = r.color;
        lblSpan.appendChild(dotEl);
        lblSpan.appendChild(document.createTextNode(r.label));
        const valSpan = document.createElement('span');
        valSpan.className = 'ct-val';
        valSpan.textContent = r.text;
        rowDiv.appendChild(lblSpan);
        rowDiv.appendChild(valSpan);
        c.tooltip.appendChild(rowDiv);
      }
      if (stratVal !== null && benchVals.length) {
        for (let bi = 0; bi < benchVals.length; bi += 1) {
          const bv = benchVals[bi];
          const exPct = (stratVal - bv.val) * 100;
          const exClean = Math.abs(exPct) < 1e-9 ? 0 : exPct;
          const exSign = exClean > 0 ? '+' : '';
          const exRow = document.createElement('div');
          exRow.className = bi === 0 ? 'ct-row ct-excess' : 'ct-row';
          const lblSpan = document.createElement('span');
          lblSpan.className = 'ct-lbl';
          lblSpan.textContent = '相对 ' + bv.label + ' 超额';
          const valSpan = document.createElement('span');
          valSpan.className = 'ct-val ' + (exClean > 0 ? 'ct-pos' : (exClean < 0 ? 'ct-neg' : ''));
          valSpan.textContent = exSign + exClean.toFixed(2) + '%';
          exRow.appendChild(lblSpan);
          exRow.appendChild(valSpan);
          c.tooltip.appendChild(exRow);
        }
      }
      c.tooltip.hidden = false;
      const svgRect = c.svg.getBoundingClientRect();
      const stageW = c.stage.clientWidth || svgRect.width || d.width;
      const stageH = c.stage.clientHeight || svgRect.height || d.height;
      const scaleX = (svgRect.width || d.width) / d.width;
      const scaleY = (svgRect.height || d.height) / d.height;
      const xPx = xSvg * scaleX;
      const yPx = anchorYSvg * scaleY;
      const tipW = c.tooltip.offsetWidth || 180;
      const tipH = c.tooltip.offsetHeight || 52;
      let left = xPx + 14;
      if (left + tipW > stageW - 8) left = Math.max(8, xPx - tipW - 14);
      const top = Math.max(8, Math.min(stageH - tipH - 8, yPx - tipH * 0.5));
      c.tooltip.style.left = left.toFixed(0) + 'px';
      c.tooltip.style.top = top.toFixed(0) + 'px';
    } else if (c.tooltip) {
      c.tooltip.hidden = true;
    }
  };

  for (const c of charts) {
    for (const [si, btn] of c.toggleBtns.entries()) {
      btn.addEventListener('click', () => {
        setSeriesVisible(c, si, !c.visible[si]);
        hideChart(c);
      });
    }
    c.box.__setChartVisibility = (predicate) => {
      for (let si = 0; si < (c.data.series || []).length; si += 1) {
        const next = predicate(c.data.series[si], si, c.visible[si]);
        if (typeof next === 'boolean') setSeriesVisible(c, si, next);
      }
      hideChart(c);
    };

    const peers = c.syncGroup ? (groups.get(c.syncGroup) || [c]) : [c];
    const handleClientX = (clientX) => {
      const rect = c.svg.getBoundingClientRect();
      if (!rect.width) return;
      const svgX = ((clientX - rect.left) / rect.width) * c.data.width;
      const ratio = Math.max(0, Math.min(1, (svgX - c.data.pad_left) / c.data.plot_w));
      const n = c.data.x_labels.length;
      const idx = n <= 1 ? 0 : Math.max(0, Math.min(n - 1, Math.round(ratio * (n - 1))));
      const targetDate = c.data.x_labels[idx];
      for (const peer of peers) {
        renderChartAt(peer, targetDate, ratio, idx);
      }
    };
    const handleLeave = () => {
      for (const peer of peers) hideChart(peer);
    };
    c.svg.addEventListener('mousemove', (ev) => handleClientX(ev.clientX));
    c.svg.addEventListener('mouseleave', handleLeave);
    c.svg.addEventListener('touchstart', (ev) => {
      if (ev.touches && ev.touches.length) handleClientX(ev.touches[0].clientX);
    }, { passive: true });
    c.svg.addEventListener('touchmove', (ev) => {
      if (ev.touches && ev.touches.length) handleClientX(ev.touches[0].clientX);
    }, { passive: true });
    c.svg.addEventListener('touchend', handleLeave);
  }
})();
""".strip()


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _is_finite(val: Any) -> bool:
    return (
        val is not None
        and not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
    )


def _safe_json_for_script(obj: Any) -> str:
    """序列化紧凑 JSON 并转义 '</'，避免在 <script type="application/json"> 中触发标签提前闭合。"""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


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
    sync_group: str | None = None,
    interactive: bool = True,
    allow_single_point: bool = False,
    toggleable_legend: bool = False,
    box_id: str | None = None,
    controls_html: str | None = None,
    caption: str | None = None,
) -> str:
    """绘制支持多曲线叠加、分段背景区、参考虚线与可选跨图鼠标联动/图例开关交互的纯内联 SVG 折线图。

    `series_list` 每项结构：
      {"label": str, "points": [(x_str, y_float), ...], "color"?: str, "dashed"?: bool,
       "fill_rgba"?: str, "stroke_width"?: float, "tooltip_format"?: str, "show_cum_return"?: bool,
       "visible"?: bool, "legend_value"?: str, "legend_badge"?: str, "legend_badge_class"?: str,
       "series_key"?: str, "group"?: str, "tooltip_note"?: str}
    `regions` 每项结构：
      {"label": str, "start_x": str, "end_x": str, "fill": str}
    """
    min_pts = 1 if allow_single_point else 2
    valid_series: list[dict[str, Any]] = []
    for idx, item in enumerate(series_list):
        raw_pts = item.get("points") or []
        clean_pts = [
            (str(x), float(y))
            for x, y in raw_pts
            if x is not None and _is_finite(y)
        ]
        if len(clean_pts) < min_pts:
            continue
        clean_pts.sort(key=lambda p: p[0])
        valid_series.append(
            {
                "label": str(item.get("label") or f"序列{idx + 1}"),
                "color": str(item.get("color") or PALETTE[idx % len(PALETTE)]),
                "dashed": bool(item.get("dashed", False)),
                "fill_rgba": item.get("fill_rgba"),
                "stroke_width": float(item.get("stroke_width", 2.1)),
                "tooltip_format": str(item.get("tooltip_format") or y_format),
                "show_cum_return": bool(item.get("show_cum_return", False)),
                "role": str(item["role"]).strip() if item.get("role") else None,
                "short_label": str(item["short_label"]).strip() if item.get("short_label") else None,
                "is_primary_benchmark": bool(item.get("is_primary_benchmark", False)),
                "visible": bool(item.get("visible", True)),
                "legend_value": str(item["legend_value"]) if item.get("legend_value") is not None else None,
                "legend_badge": str(item["legend_badge"]).strip() if item.get("legend_badge") else None,
                "legend_badge_class": str(item["legend_badge_class"]).strip() if item.get("legend_badge_class") else "",
                "series_key": str(item["series_key"]).strip() if item.get("series_key") else None,
                "group": str(item["group"]).strip() if item.get("group") else None,
                "tooltip_note": str(item["tooltip_note"]).strip() if item.get("tooltip_note") else None,
                "points": clean_pts,
            }
        )

    if not valid_series:
        return f'<div class="empty">{_esc(empty_message)}</div>'

    x_labels = sorted({x for s in valid_series for x, _ in s["points"]})
    if len(x_labels) < min_pts:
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
        if len(x_labels) <= 1:
            return pad_left + plot_w * 0.5
        return pad_left + (idx / float(len(x_labels) - 1)) * plot_w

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

    norm_sync = str(sync_group).strip() if isinstance(sync_group, str) and sync_group.strip() else None
    box_cls = "svg-box chart-interactive" if interactive else "svg-box"
    id_attr = f' id="{_esc(box_id.strip())}"' if isinstance(box_id, str) and box_id.strip() else ""
    sync_attr = f' data-sync-group="{_esc(norm_sync)}"' if (interactive and norm_sync) else ""

    parts: list[str] = [
        f'<div{id_attr} class="{box_cls}"{sync_attr}>',
        f'<div class="svg-head"><span class="svg-title">{_esc(title)}</span><div class="svg-legend">',
    ]
    for s_idx, s in enumerate(valid_series):
        last_y = s["points"][-1][1]
        dash_style = "border-top:2px dashed " + _esc(s["color"]) if s["dashed"] else "background:" + _esc(s["color"])
        val_txt = s["legend_value"] if s["legend_value"] is not None else y_format.format(last_y)
        val_html = f" <b>{_esc(val_txt)}</b>" if val_txt else ""
        badge_cls = f"lg-badge {s['legend_badge_class']}".strip()
        badge_html = (
            f' <span class="{_esc(badge_cls)}">{_esc(s["legend_badge"])}</span>'
            if s["legend_badge"]
            else ""
        )
        if toggleable_legend:
            is_vis = bool(s["visible"])
            btn_cls = "lg-item lg-toggle" if is_vis else "lg-item lg-toggle is-off"
            pressed = "true" if is_vis else "false"
            key_attr = f' data-series-key="{_esc(s["series_key"])}"' if s["series_key"] else ""
            grp_attr = f' data-series-group="{_esc(s["group"])}"' if s["group"] else ""
            parts.append(
                f'<button type="button" class="{btn_cls}" data-series-idx="{s_idx}"'
                f'{key_attr}{grp_attr} aria-pressed="{pressed}" title="点击切换该曲线显示或隐藏">'
                f'<i class="lg-swatch" style="{dash_style}"></i>'
                f'<span class="lg-label">{_esc(s["label"])}</span>{val_html}{badge_html}</button>'
            )
        else:
            parts.append(
                f'<span class="lg-item"><i class="lg-swatch" style="{dash_style}"></i>'
                f'{_esc(s["label"])}{val_html}{badge_html}</span>'
            )
    parts.append("</div></div>")

    if controls_html:
        parts.append(controls_html)

    if interactive:
        parts.append('<div class="chart-stage" style="position:relative">')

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

    # X 轴刻度（最多 6 个均匀真实日期）
    n_x = len(x_labels)
    if n_x == 1:
        x_ticks = [0]
    else:
        x_ticks = sorted({0, n_x - 1, *[int(round(k * (n_x - 1) / 5.0)) for k in range(1, 5)]})
    for xi in x_ticks:
        xx = x_pos(xi)
        anchor = "middle" if n_x == 1 else ("start" if xi == 0 else ("end" if xi == n_x - 1 else "middle"))
        parts.append(
            f'<text x="{xx:.1f}" y="{height - 10}" text-anchor="{anchor}" '
            f'font-size="11" fill="#64748b" font-family="ui-monospace,Consolas,monospace">'
            f'{_esc(x_labels[xi])}</text>'
        )

    # 绘制折线与可选面积填充（单点序列仅绘制单点标记，绝不强行跨日拉直线）
    base_y = y_pos(float(ref_line)) if (ref_line is not None and _is_finite(ref_line)) else (pad_top + plot_h)
    for s_idx, s in enumerate(valid_series):
        coords = [(x_pos(x_to_idx[x]), y_pos(y), x, y) for x, y in s["points"]]
        grp_cls = "chart-series-group" if s["visible"] else "chart-series-group is-hidden"
        key_attr = f' data-series-key="{_esc(s["series_key"])}"' if s["series_key"] else ""
        grp_attr = f' data-series-group="{_esc(s["group"])}"' if s["group"] else ""
        parts.append(f'<g class="{grp_cls}" data-series-idx="{s_idx}"{key_attr}{grp_attr}>')
        if len(coords) >= 2:
            poly = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy, _, _ in coords)
            if s["fill_rgba"]:
                area = f"{coords[0][0]:.1f},{base_y:.1f} {poly} {coords[-1][0]:.1f},{base_y:.1f}"
                parts.append(f'<polygon points="{area}" fill="{_esc(s["fill_rgba"])}"/>')
            dash_attr = ' stroke-dasharray="5 3"' if s["dashed"] else ""
            parts.append(
                f'<polyline fill="none" stroke="{_esc(s["color"])}" stroke-width="{s["stroke_width"]:.1f}" '
                f'stroke-linejoin="round" stroke-linecap="round"{dash_attr} points="{poly}"/>'
            )
            # 抽样挂载少量悬停提示点，兼顾无 JS 降级体验与 HTML 轻量化
            step = max(1, len(coords) // 36)
            dot_indices = sorted({*range(0, len(coords), step), len(coords) - 1})
            for di in dot_indices:
                cx, cy, xd, yv = coords[di]
                tip = f"{s['label']} | {xd} | {y_format.format(yv)}"
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.6" fill="{_esc(s["color"])}" '
                    f'stroke="#ffffff" stroke-width="0.9"><title>{_esc(tip)}</title></circle>'
                )
        else:
            cx, cy, xd, yv = coords[0]
            tip = f"{s['label']} | {xd} | {y_format.format(yv)}"
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="{_esc(s["color"])}" '
                f'stroke="#ffffff" stroke-width="1.4"><title>{_esc(tip)}</title></circle>'
            )
        parts.append("</g>")

    if interactive:
        parts.append(
            f'<line class="chart-crosshair" x1="{pad_left}" y1="{pad_top}" '
            f'x2="{pad_left}" y2="{pad_top + plot_h}" stroke="#475569" stroke-width="1.2" '
            f'stroke-dasharray="4 3" pointer-events="none" style="display:none"/>'
        )
        for s_idx, s in enumerate(valid_series):
            parts.append(
                f'<circle class="chart-hover-dot" data-series-idx="{s_idx}" '
                f'cx="{pad_left}" cy="{pad_top}" r="4" fill="{_esc(s["color"])}" '
                f'stroke="#ffffff" stroke-width="1.8" pointer-events="none" style="display:none"/>'
            )
        parts.append(
            f'<rect class="chart-hit-area" x="{pad_left}" y="{pad_top}" '
            f'width="{plot_w}" height="{plot_h}" fill="transparent" style="cursor:crosshair"/>'
        )
        parts.append("</svg>")
        parts.append('<div class="chart-tooltip" hidden></div>')
        parts.append("</div>")

        series_payload: list[dict[str, Any]] = []
        for s in valid_series:
            vals_aligned: list[float | None] = [None] * len(x_labels)
            for xd, yv in s["points"]:
                vals_aligned[x_to_idx[xd]] = round(yv, 6)
            entry: dict[str, Any] = {
                "label": s["label"],
                "color": s["color"],
                "y_format": s["tooltip_format"],
                "show_cum_return": s["show_cum_return"],
                "values": vals_aligned,
            }
            if not s["visible"]:
                entry["visible"] = False
            if s["role"]:
                entry["role"] = s["role"]
            if s["short_label"]:
                entry["short_label"] = s["short_label"]
            if s["is_primary_benchmark"]:
                entry["is_primary_benchmark"] = True
            if s["series_key"]:
                entry["series_key"] = s["series_key"]
            if s["group"]:
                entry["group"] = s["group"]
            if s["tooltip_note"]:
                entry["tooltip_note"] = s["tooltip_note"]
            series_payload.append(entry)
        chart_payload = {
            "title": title,
            "sync_group": norm_sync,
            "width": width,
            "height": height,
            "pad_left": pad_left,
            "pad_right": pad_right,
            "pad_top": pad_top,
            "pad_bottom": pad_bottom,
            "plot_w": plot_w,
            "plot_h": plot_h,
            "y_min": round(y_min, 8),
            "y_max": round(y_max, 8),
            "y_format": y_format,
            "x_labels": x_labels,
            "series": series_payload,
        }
        parts.append(
            f'<script type="application/json" class="chart-data">{_safe_json_for_script(chart_payload)}</script>'
        )
        if caption:
            parts.append(f'<p class="chart-note">{_esc(caption)}</p>')
        parts.append("</div>")
    else:
        parts.append("</svg>")
        if caption:
            parts.append(f'<p class="chart-note">{_esc(caption)}</p>')
        parts.append("</div>")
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
