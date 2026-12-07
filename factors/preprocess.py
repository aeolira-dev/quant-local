"""截面因子预处理算子（纯标准库：3×MAD 去极值 -> 行业+ln(总市值) OLS 中性化 -> 样本标准差 Z-Score）。

硬约束：
- 严禁对缺失值静默填零或以中位数填充；缺失或非有限值标的直接从当期截面剔除；
- 行业 + 市值联合 OLS 残差利用 Frisch-Waugh-Lovell 定理精确 O(N) 求解，与完整哑变量回归数学完全等价；
- 标准化采用样本标准差（ddof=1），样本数 < 2 或标准差接近 0 时返回空映射而不除零。
"""

from __future__ import annotations

from collections import defaultdict
import math
from statistics import median
from typing import Any, Mapping, Sequence

DEFAULT_MAD_N = 3.0
DEFAULT_MAD_SCALE = 1.4826


def _is_finite_num(val: object) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def mad_winsorize_map(
    values: Mapping[str, float | None],
    *,
    n: float = DEFAULT_MAD_N,
    scale: float = DEFAULT_MAD_SCALE,
) -> dict[str, float]:
    """截面 MAD 去极值：截断至 [median - n*scale*MAD, median + n*scale*MAD]；MAD=0 时回退平均绝对偏差。"""
    clean = {k: float(v) for k, v in values.items() if v is not None and _is_finite_num(v)}
    if not clean:
        return {}
    if len(clean) < 2 or n <= 0:
        return clean

    nums = list(clean.values())
    med = float(median(nums))
    abs_devs = [abs(x - med) for x in nums]
    mad = float(median(abs_devs))
    if mad > 0.0:
        spread = mad
    else:
        mean_ad = sum(abs_devs) / float(len(abs_devs))
        spread = mean_ad

    if spread <= 0.0:
        return clean

    delta = float(n) * float(scale) * spread
    lo = med - delta
    hi = med + delta
    return {
        k: (lo if x < lo else (hi if x > hi else x))
        for k, x in clean.items()
    }


def ols_neutralize_map(
    values: Mapping[str, float | None],
    *,
    industries: Mapping[str, str | None] | None = None,
    log_mv: Mapping[str, float | None] | None = None,
    neutralize_industry: bool = True,
    neutralize_size: bool = True,
) -> dict[str, float]:
    """截面行业哑变量 + ln(total_mv) 联合 OLS 残差中性化（缺失行业或市值的标的剔除，绝不填零）。"""
    clean_y: dict[str, float] = {}
    clean_ind: dict[str, str] = {}
    clean_sz: dict[str, float] = {}

    for sym, raw_y in values.items():
        if raw_y is None or not _is_finite_num(raw_y):
            continue
        if neutralize_industry:
            if industries is None:
                continue
            ind = industries.get(sym)
            if not isinstance(ind, str) or not ind.strip():
                continue
            clean_ind[sym] = ind.strip()
        if neutralize_size:
            if log_mv is None:
                continue
            sz = log_mv.get(sym)
            if sz is None or not _is_finite_num(sz):
                continue
            clean_sz[sym] = float(sz)
        clean_y[sym] = float(raw_y)

    if not clean_y:
        return {}
    if not neutralize_industry and not neutralize_size:
        return clean_y

    # 1. 行业组内去均值（Frisch-Waugh-Lovell 投影 M_D）或全局去均值（仅市值中性化含截距）
    if neutralize_industry:
        by_ind: dict[str, list[str]] = defaultdict(list)
        for sym in clean_y:
            by_ind[clean_ind[sym]].append(sym)
        y_tilde: dict[str, float] = {}
        s_tilde: dict[str, float] = {}
        for syms in by_ind.values():
            cnt = float(len(syms))
            y_mean = sum(clean_y[s] for s in syms) / cnt
            for s in syms:
                y_tilde[s] = clean_y[s] - y_mean
            if neutralize_size:
                s_mean = sum(clean_sz[s] for s in syms) / cnt
                for s in syms:
                    s_tilde[s] = clean_sz[s] - s_mean
    else:
        cnt = float(len(clean_y))
        y_mean = sum(clean_y.values()) / cnt
        y_tilde = {s: y - y_mean for s, y in clean_y.items()}
        s_mean = sum(clean_sz.values()) / cnt
        s_tilde = {s: clean_sz[s] - s_mean for s in clean_y}

    if not neutralize_size:
        return y_tilde

    # 2. 对去均值后的 ln(total_mv) 求解标量 OLS 斜率 beta_s 与精确残差
    ss_s = sum(v * v for v in s_tilde.values())
    if ss_s <= 1e-12:
        return y_tilde
    sp_sy = sum(s_tilde[s] * y_tilde[s] for s in y_tilde)
    beta_s = sp_sy / ss_s
    return {s: y_tilde[s] - beta_s * s_tilde[s] for s in y_tilde}


def zscore_map(values: Mapping[str, float | None]) -> dict[str, float]:
    """截面样本标准差（ddof=1）Z-Score 标准化；样本数 < 2 或标准差为 0 时返回空字典。"""
    clean = {k: float(v) for k, v in values.items() if v is not None and _is_finite_num(v)}
    n = len(clean)
    if n < 2:
        return {}
    mean_v = sum(clean.values()) / float(n)
    var = sum((x - mean_v) ** 2 for x in clean.values()) / float(n - 1)
    if not math.isfinite(var) or var <= 1e-24:
        return {}
    std_v = math.sqrt(var)
    return {k: (x - mean_v) / std_v for k, x in clean.items()}


def preprocess_cross_section(
    raw_values: Mapping[str, float | None],
    *,
    industries: Mapping[str, str | None] | None = None,
    total_mv: Mapping[str, float | None] | None = None,
    log_mv: Mapping[str, float | None] | None = None,
    winsorize_mad_n: float | None = DEFAULT_MAD_N,
    mad_scale: float = DEFAULT_MAD_SCALE,
    neutralize_industry: bool = True,
    neutralize_size: bool = True,
) -> dict[str, float]:
    """执行标准三步截面预处理：3×MAD 去极值 -> 可配置申万行业与 ln(total_mv) OLS 中性化 -> 样本 Z-Score。"""
    if not raw_values:
        return {}

    eff_log_mv: dict[str, float] | None = None
    if neutralize_size:
        if log_mv is not None:
            eff_log_mv = {
                k: float(v)
                for k, v in log_mv.items()
                if v is not None and _is_finite_num(v)
            }
        elif total_mv is not None:
            eff_log_mv = {
                k: math.log(float(v))
                for k, v in total_mv.items()
                if v is not None and _is_finite_num(v) and float(v) > 0.0
            }

    # 先按参与本步的所有必需字段取有效样本交集，确保去极值与中性化在同一截面样本集上进行
    eligible: dict[str, float] = {}
    for sym, raw_v in raw_values.items():
        if raw_v is None or not _is_finite_num(raw_v):
            continue
        if neutralize_industry:
            if industries is None:
                continue
            ind = industries.get(sym)
            if not isinstance(ind, str) or not ind.strip():
                continue
        if neutralize_size:
            if eff_log_mv is None or sym not in eff_log_mv:
                continue
        eligible[sym] = float(raw_v)

    if len(eligible) < 2:
        return {}

    step1 = (
        mad_winsorize_map(eligible, n=float(winsorize_mad_n), scale=float(mad_scale))
        if winsorize_mad_n is not None and float(winsorize_mad_n) > 0.0
        else eligible
    )
    step2 = ols_neutralize_map(
        step1,
        industries=industries,
        log_mv=eff_log_mv,
        neutralize_industry=neutralize_industry,
        neutralize_size=neutralize_size,
    )
    return zscore_map(step2)


def _sequential_orthogonalize_py(
    matrix: Sequence[Sequence[float]],
    *,
    tolerance: float = 1e-10,
) -> tuple[list[list[float]], list[dict[str, Any]]]:
    """纯标准库两遍改进 Gram-Schmidt 顺序正交化（与 Rust C-ABI 核逐位同契约）。"""
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not math.isfinite(float(tolerance)):
        raise ValueError(f"tolerance 必须为非负有限浮点数: {tolerance!r}")
    tol = float(tolerance)
    if tol < 0.0:
        raise ValueError(f"tolerance 不能为负数: {tolerance!r}")

    n = len(matrix)
    if n == 0:
        return [], []
    k = len(matrix[0])
    for row_idx, row in enumerate(matrix):
        if len(row) != k:
            raise ValueError(f"matrix 第 {row_idx} 行长度 ({len(row)}) 与首行长度 ({k}) 不一致")
    if k == 0:
        return [[] for _ in range(n)], []

    cols_data: list[list[float]] = [[0.0] * n for _ in range(k)]
    for i, row in enumerate(matrix):
        for j, val in enumerate(row):
            if not _is_finite_num(val):
                raise ValueError(f"matrix[{i}][{j}] 存在非有限值: {val!r}")
            cols_data[j][i] = float(val)

    out_cols: list[list[float]] = []
    diags: list[dict[str, Any]] = []
    basis: list[list[float]] = []
    n_f = float(n)
    ddof_f = float(n - 1) if n >= 2 else 1.0

    for j in range(k):
        r = list(cols_data[j])
        sum_x = sum(r)
        raw_ss = sum(v * v for v in r)
        mean_x = sum_x / n_f
        for i in range(n):
            r[i] -= mean_x
        ss_orig = sum(v * v for v in r)
        orig_var = (ss_orig / ddof_f) if n >= 2 else 0.0
        zero_thresh = tol * max(raw_ss, tol)

        if n < 2 or not math.isfinite(ss_orig) or ss_orig <= zero_thresh:
            out_cols.append([0.0] * n)
            diags.append(
                {
                    "col_idx": j,
                    "original_variance": orig_var,
                    "residual_variance": 0.0,
                    "variance_retained": 0.0,
                    "r_squared": 1.0,
                    "is_collinear": True,
                }
            )
            continue

        for p_idx in range(2):
            if p_idx > 0:
                m_r = sum(r) / n_f
                for i in range(n):
                    r[i] -= m_r
            for q in basis:
                dot = 0.0
                for i in range(n):
                    dot += r[i] * q[i]
                for i in range(n):
                    r[i] -= dot * q[i]

        m_final = sum(r) / n_f
        ss_resid = 0.0
        for i in range(n):
            v = r[i] - m_final
            r[i] = v
            ss_resid += v * v

        if ss_orig > 0.0 and math.isfinite(ss_resid):
            var_ret = min(1.0, max(0.0, ss_resid / ss_orig))
        else:
            var_ret = 0.0
        r_sq = min(1.0, max(0.0, 1.0 - var_ret))

        if not math.isfinite(ss_resid) or ss_resid <= 0.0 or var_ret <= tol:
            out_cols.append([0.0] * n)
            diags.append(
                {
                    "col_idx": j,
                    "original_variance": orig_var,
                    "residual_variance": 0.0,
                    "variance_retained": var_ret,
                    "r_squared": r_sq,
                    "is_collinear": True,
                }
            )
        else:
            norm = math.sqrt(ss_resid)
            basis.append([v / norm for v in r])
            out_cols.append(r)
            diags.append(
                {
                    "col_idx": j,
                    "original_variance": orig_var,
                    "residual_variance": ss_resid / ddof_f,
                    "variance_retained": var_ret,
                    "r_squared": r_sq,
                    "is_collinear": False,
                }
            )

    orth_rows = [[out_cols[j][i] for j in range(k)] for i in range(n)]
    return orth_rows, diags


def sequential_orthogonalize_maps(
    factor_maps: Sequence[tuple[str, Mapping[str, float | None]]],
    *,
    tolerance: float = 1e-10,
    use_rust: bool = False,
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]]]:
    """按给定顺序对多因子截面映射做含截距项的顺序正交化（严格取公共有效标的交集，绝不填零）。

    默认使用纯标准库实现；仅当显式传入 `use_rust=True` 时在函数体内惰性调用
    `backtest.rust_bridge.sequential_orthogonalize`（不引入顶层依赖）。
    """
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not math.isfinite(float(tolerance)):
        raise ValueError(f"tolerance 必须为非负有限浮点数: {tolerance!r}")
    tol = float(tolerance)
    if tol < 0.0:
        raise ValueError(f"tolerance 不能为负数: {tolerance!r}")

    if not factor_maps:
        return {}, []

    seen_names: set[str] = set()
    clean_maps: list[tuple[str, dict[str, float]]] = []
    for raw_name, fmap in factor_maps:
        name = str(raw_name).strip()
        if not name:
            raise ValueError("因子名称不能为空")
        if name in seen_names:
            raise ValueError(f"存在重复的因子名称: {name!r}")
        seen_names.add(name)
        valid = {
            str(sym): float(val)
            for sym, val in fmap.items()
            if val is not None and _is_finite_num(val)
        }
        clean_maps.append((name, valid))

    common_set: set[str] = set(clean_maps[0][1].keys())
    for _, cmap in clean_maps[1:]:
        common_set &= cmap.keys()
    common_syms = sorted(common_set)

    if len(common_syms) < 2:
        empty_out = {name: {} for name, _ in clean_maps}
        empty_diags = [
            {
                "name": name,
                "col_idx": j,
                "sample_count": len(common_syms),
                "original_variance": 0.0,
                "residual_variance": 0.0,
                "variance_retained": 0.0,
                "r_squared": 1.0,
                "is_collinear": True,
            }
            for j, (name, _) in enumerate(clean_maps)
        ]
        return empty_out, empty_diags

    matrix = [[cmap[sym] for _, cmap in clean_maps] for sym in common_syms]
    if use_rust:
        from backtest.rust_bridge import sequential_orthogonalize

        orth_mat, raw_diags, _backend = sequential_orthogonalize(
            matrix, tolerance=tol, backend="auto"
        )
    else:
        orth_mat, raw_diags = _sequential_orthogonalize_py(matrix, tolerance=tol)

    out_maps: dict[str, dict[str, float]] = {}
    out_diags: list[dict[str, Any]] = []
    for j, (name, _) in enumerate(clean_maps):
        out_maps[name] = {sym: orth_mat[i][j] for i, sym in enumerate(common_syms)}
        diag = dict(raw_diags[j])
        diag["name"] = name
        diag["sample_count"] = len(common_syms)
        out_diags.append(diag)

    return out_maps, out_diags
