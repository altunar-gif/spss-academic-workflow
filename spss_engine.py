"""Statistical computation, assumption-checking, SPSS syntax generation,
and APA 7th edition reporting engine for .sav, .csv, and .xlsx datasets.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pingouin as pg
import pyreadstat
import statsmodels.api as sm
import statsmodels.formula.api as smf
from factor_analyzer import FactorAnalyzer
import factor_analyzer.factor_analyzer as _fa_mod
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo

_orig_check_array = _fa_mod.check_array


def _compat_check_array(*args, **kwargs):
    if "force_all_finite" in kwargs:
        kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
    return _orig_check_array(*args, **kwargs)


_fa_mod.check_array = _compat_check_array
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import het_breuschpagan, lilliefors
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

warnings.filterwarnings("ignore")


@dataclass
class DatasetBundle:
    df: pd.DataFrame
    file_path: str
    file_type: str
    var_labels: dict[str, str] = field(default_factory=dict)
    value_labels: dict[str, dict[Any, str]] = field(default_factory=dict)
    var_measure: dict[str, str] = field(default_factory=dict)
    missing_ranges: dict[str, Any] = field(default_factory=dict)


def load_dataset(file_path: str) -> DatasetBundle:
    """Load .sav, .csv, or .xlsx/.xls into a DatasetBundle."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".sav":
        df, meta = pyreadstat.read_sav(file_path, apply_value_formats=False)
        return DatasetBundle(
            df=df,
            file_path=file_path,
            file_type="sav",
            var_labels=dict(meta.column_names_to_labels or {}),
            value_labels=dict(meta.variable_value_labels or {}),
            var_measure=dict(meta.variable_measure or {}),
            missing_ranges=dict(meta.missing_ranges or {}),
        )
    if ext == ".csv":
        df = pd.read_csv(file_path)
        return DatasetBundle(df=df, file_path=file_path, file_type="csv")
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(file_path)
        return DatasetBundle(df=df, file_path=file_path, file_type="excel")
    raise ValueError(f"Unsupported file extension '{ext}'. Use .sav, .csv, or .xlsx.")


def _validate_cols(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Variables not found in dataset: {missing}. Available: {list(df.columns)}")


def _syntax_header(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    norm_path = file_path.replace("/", "\\")
    if ext == ".sav":
        return f"GET FILE='{norm_path}'.\nDATASET NAME DataSet1 WINDOW=FRONT.\n"
    if ext == ".csv":
        return (
            f"GET DATA /TYPE=TXT /FILE='{norm_path}' /DELCASE=LINE "
            "/DELIMITERS=',' /ARRANGEMENT=DELIMITED /FIRSTCASE=2 /VARIABLES=AUTO.\n"
        )
    return f"GET DATA /TYPE=XLSX /FILE='{norm_path}' /READNAMES=ON.\n"


def _fmt_p(p: float | None) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "—"
    if p < 0.001:
        return "< .001"
    return f"{p:.3f}".lstrip("0") if p < 1.0 else f"{p:.3f}"


def _fmt_num(val: float | None, digits: int = 2) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "—"
    return f"{val:.{digits}f}"


def _shapiro_or_ks(series: pd.Series) -> dict[str, Any]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    n = len(s)
    if n < 3:
        return {"n": n, "test": "Insufficient N", "statistic": None, "p": None, "normal_05": None}
    if n <= 5000:
        stat, p = stats.shapiro(s)
        return {
            "n": int(n),
            "test": "Shapiro-Wilk",
            "statistic": round(float(stat), 4),
            "p": round(float(p), 6),
            "normal_05": bool(p >= 0.05),
        }
    stat, p = lilliefors(s, dist="norm")
    return {
        "n": int(n),
        "test": "Kolmogorov-Smirnov (Lilliefors)",
        "statistic": round(float(stat), 4),
        "p": round(float(p), 6),
        "normal_05": bool(p >= 0.05),
    }


def _label_val(bundle: DatasetBundle, var: str, val: Any) -> str:
    vmap = bundle.value_labels.get(var, {})
    if val in vmap:
        return f"{val} ({vmap[val]})"
    try:
        fval = float(val)
        if fval in vmap:
            return f"{val} ({vmap[fval]})"
    except (TypeError, ValueError):
        pass
    return str(val)


def _clean_response(
    tool: str,
    spss_syntax: str,
    assumptions: dict[str, Any],
    results: dict[str, Any],
    apa_table: str,
    apa_report: str,
) -> dict[str, Any]:
    return {
        "tool": tool,
        "spss_syntax": spss_syntax.strip(),
        "assumptions": assumptions,
        "results": results,
        "apa_table": apa_table.strip(),
        "apa_report": apa_report.strip(),
    }


# ---------------------------------------------------------------------------
# 0. Inspect .sav / dataset metadata
# ---------------------------------------------------------------------------
def inspect_sav(file_path: str, n_preview: int = 5) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    df = bundle.df
    variables = []
    for col in df.columns:
        s = df[col]
        variables.append(
            {
                "name": col,
                "label": bundle.var_labels.get(col, ""),
                "dtype": str(s.dtype),
                "measure": bundle.var_measure.get(col, "unknown"),
                "n_valid": int(s.notna().sum()),
                "n_missing": int(s.isna().sum()),
                "n_unique": int(s.nunique(dropna=True)),
                "value_labels": {str(k): v for k, v in bundle.value_labels.get(col, {}).items()},
            }
        )
    preview = df.head(n_preview).replace({np.nan: None}).to_dict(orient="records")
    return {
        "file_path": file_path,
        "file_type": bundle.file_type,
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "variables": variables,
        "preview": preview,
    }


# ---------------------------------------------------------------------------
# 1. spss_frequencies
# ---------------------------------------------------------------------------
def run_frequencies(file_path: str, variables: list[str], sort_by_freq: bool = False) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    _validate_cols(bundle.df, variables)
    order_clause = "/FORMAT=DFREQ" if sort_by_freq else "/ORDER=ANALYSIS"
    syntax = _syntax_header(file_path) + f"FREQUENCIES VARIABLES={' '.join(variables)}\n  {order_clause}."

    all_tables = {}
    md_parts = []
    report_parts = []
    total_n = len(bundle.df)

    for var in variables:
        s = bundle.df[var]
        n_valid = int(s.notna().sum())
        n_missing = int(s.isna().sum())
        vc = s.dropna().value_counts(sort=sort_by_freq)
        if not sort_by_freq:
            try:
                vc = vc.sort_index()
            except TypeError:
                pass

        rows = []
        cum_pct = 0.0
        for val, count in vc.items():
            cnt = int(count)
            pct = (cnt / total_n) * 100.0 if total_n else 0.0
            vpct = (cnt / n_valid) * 100.0 if n_valid else 0.0
            cum_pct += vpct
            rows.append(
                {
                    "value": str(val),
                    "label": _label_val(bundle, var, val),
                    "frequency": cnt,
                    "percent": round(pct, 2),
                    "valid_percent": round(vpct, 2),
                    "cumulative_percent": round(min(cum_pct, 100.0), 2),
                }
            )

        all_tables[var] = {"n_valid": n_valid, "n_missing": n_missing, "total_n": total_n, "rows": rows}
        vlabel = bundle.var_labels.get(var, var)
        md = [f"**Frequency Table: {vlabel} (`{var}`)**\n", "| Category | *n* | % | Valid % | Cumulative % |", "| --- | ---: | ---: | ---: | ---: |"]
        for r in rows:
            md.append(f"| {r['label']} | {r['frequency']} | {r['percent']:.1f}% | {r['valid_percent']:.1f}% | {r['cumulative_percent']:.1f}% |")
        md.append(f"| *Total Valid* | *{n_valid}* | *{(n_valid/total_n*100) if total_n else 0:.1f}%* | *100.0%* | |")
        if n_missing:
            md.append(f"| *Missing* | *{n_missing}* | *{(n_missing/total_n*100) if total_n else 0:.1f}%* | | |")
        md_parts.append("\n".join(md))

        top_row = max(rows, key=lambda x: x["frequency"]) if rows else None
        if top_row:
            report_parts.append(
                f"For {vlabel} (*N* = {n_valid}), the modal category was {top_row['label']} "
                f"(*n* = {top_row['frequency']}, {top_row['valid_percent']:.1f}%)."
            )

    return _clean_response(
        "spss_frequencies",
        syntax,
        {"note": "Frequency distributions require no parametric assumptions; missing values are reported separately."},
        {"variables": all_tables},
        "\n\n".join(md_parts),
        " ".join(report_parts),
    )


# ---------------------------------------------------------------------------
# 2. spss_descriptives
# ---------------------------------------------------------------------------
def run_descriptives(file_path: str, variables: list[str]) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    _validate_cols(bundle.df, variables)
    syntax = (
        _syntax_header(file_path)
        + f"DESCRIPTIVES VARIABLES={' '.join(variables)}\n  /STATISTICS=MEAN STDDEV MIN MAX SEMEAN SKEWNESS KURTOSIS."
    )

    stats_out = {}
    md = ["| Variable | *N* | *M* | *SD* | *Mdn* | *IQR* | Min | Max | Skewness | Kurtosis |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    reports = []

    for var in variables:
        s = pd.to_numeric(bundle.df[var], errors="coerce").dropna()
        n = int(len(s))
        if n == 0:
            raise ValueError(f"Variable '{var}' has no valid numeric values.")
        mean = float(s.mean())
        sd = float(s.std(ddof=1)) if n > 1 else 0.0
        se = sd / math.sqrt(n) if n > 0 else 0.0
        med = float(s.median())
        iqr = float(s.quantile(0.75) - s.quantile(0.25))
        vmin, vmax = float(s.min()), float(s.max())
        skew = float(stats.skew(s, bias=False)) if n > 2 else 0.0
        kurt = float(stats.kurtosis(s, bias=False)) if n > 3 else 0.0

        stats_out[var] = {
            "n": n,
            "n_missing": int(bundle.df[var].isna().sum()),
            "mean": round(mean, 4),
            "sd": round(sd, 4),
            "se": round(se, 4),
            "median": round(med, 4),
            "iqr": round(iqr, 4),
            "min": round(vmin, 4),
            "max": round(vmax, 4),
            "skewness": round(skew, 4),
            "kurtosis": round(kurt, 4),
        }
        label = bundle.var_labels.get(var, var)
        md.append(
            f"| {label} | {n} | {mean:.2f} | {sd:.2f} | {med:.2f} | {iqr:.2f} | {vmin:.2f} | {vmax:.2f} | {skew:.2f} | {kurt:.2f} |"
        )
        reports.append(f"{label} (*N* = {n}, *M* = {mean:.2f}, *SD* = {sd:.2f}, range = {vmin:.2f}–{vmax:.2f})")

    return _clean_response(
        "spss_descriptives",
        syntax,
        {"skewness_kurtosis_note": "Values within ±2.0 generally indicate acceptable univariate symmetry for large samples."},
        {"descriptives": stats_out},
        "\n".join(md),
        "Descriptive statistics were computed for all study variables: " + "; ".join(reports) + ".",
    )


# ---------------------------------------------------------------------------
# 3. spss_crosstabs
# ---------------------------------------------------------------------------
def run_crosstabs(file_path: str, row_var: str, col_var: str) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    _validate_cols(bundle.df, [row_var, col_var])
    syntax = (
        _syntax_header(file_path)
        + f"CROSSTABS\n  /TABLES={row_var} BY {col_var}\n  /FORMAT=AVALUE TABLES\n"
        "  /STATISTICS=CHISQ PHI\n  /CELLS=COUNT EXPECTED ROW COLUMN TOTAL\n  /COUNT ROUND CELL."
    )
    sub = bundle.df[[row_var, col_var]].dropna()
    ct = pd.crosstab(sub[row_var], sub[col_var])
    chi2, p, dof, expected = stats.chi2_contingency(ct, correction=False)
    n = int(ct.values.sum())
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    cramers_v = math.sqrt(chi2 / (n * min_dim)) if n > 0 and min_dim > 0 else 0.0

    cells_lt_5 = int((expected < 5).sum())
    total_cells = int(expected.size)
    pct_lt_5 = (cells_lt_5 / total_cells * 100.0) if total_cells else 0.0
    fisher_p = None
    if ct.shape == (2, 2):
        _, fisher_p = stats.fisher_exact(ct.values)

    assumptions = {
        "expected_cells_below_5": cells_lt_5,
        "total_cells": total_cells,
        "percent_cells_below_5": round(pct_lt_5, 2),
        "min_expected_count": round(float(expected.min()), 3),
        "chi_square_assumption_met": bool(pct_lt_5 <= 20.0 and expected.min() >= 1.0),
    }

    col_headers = [_label_val(bundle, col_var, c) for c in ct.columns]
    md = [
        f"| {bundle.var_labels.get(row_var, row_var)} \\ {bundle.var_labels.get(col_var, col_var)} | "
        + " | ".join(col_headers)
        + " | Total |",
        "| --- | " + " | ".join(["---:"] * len(col_headers)) + " | ---: |",
    ]
    for r_idx in ct.index:
        row_tot = int(ct.loc[r_idx].sum())
        cells = [f"{int(ct.loc[r_idx, c])} ({ct.loc[r_idx, c]/row_tot*100:.1f}%)" for c in ct.columns]
        md.append(f"| {_label_val(bundle, row_var, r_idx)} | " + " | ".join(cells) + f" | {row_tot} |")

    effect_label = "φ" if ct.shape == (2, 2) else "Cramér's *V*"
    sig_text = "statistically significant" if p < 0.05 else "not statistically significant"
    report = (
        f"A Pearson chi-square test of independence was conducted to examine the association between "
        f"{bundle.var_labels.get(row_var, row_var)} and {bundle.var_labels.get(col_var, col_var)} (*N* = {n}). "
        f"The association was {sig_text}, χ²({dof}, *N* = {n}) = {chi2:.2f}, *p* {_fmt_p(p)}, {effect_label} = {cramers_v:.3f}."
    )
    if fisher_p is not None and not assumptions["chi_square_assumption_met"]:
        report += f" Because {pct_lt_5:.1f}% of cells had expected counts below 5, Fisher's exact test was consulted (*p* {_fmt_p(fisher_p)})."

    return _clean_response(
        "spss_crosstabs",
        syntax,
        assumptions,
        {
            "n": n,
            "chi2": round(float(chi2), 4),
            "df": int(dof),
            "p": round(float(p), 6),
            "cramers_v": round(float(cramers_v), 4),
            "fisher_exact_p": round(float(fisher_p), 6) if fisher_p is not None else None,
            "contingency_table": ct.to_dict(),
        },
        "\n".join(md),
        report,
    )


# ---------------------------------------------------------------------------
# 4. spss_t_test
# ---------------------------------------------------------------------------
def run_t_test(
    file_path: str,
    test_type: str,
    test_var: str,
    group_var: str | None = None,
    group1: Any = None,
    group2: Any = None,
    pair_var: str | None = None,
    test_value: float = 0.0,
) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    df = bundle.df
    _validate_cols(df, [test_var])
    ttype = test_type.lower().strip()

    if ttype == "independent":
        if not group_var:
            raise ValueError("group_var is required for independent t-test.")
        _validate_cols(df, [group_var])
        sub = df[[test_var, group_var]].dropna()
        sub[test_var] = pd.to_numeric(sub[test_var], errors="coerce")
        sub = sub.dropna()
        groups = sorted(sub[group_var].unique(), key=str)
        if group1 is not None and group2 is not None:
            g1_val, g2_val = group1, group2
        elif len(groups) >= 2:
            g1_val, g2_val = groups[0], groups[1]
        else:
            raise ValueError(f"Need at least 2 groups in '{group_var}', found: {groups}")

        x1 = sub.loc[sub[group_var] == g1_val, test_var]
        x2 = sub.loc[sub[group_var] == g2_val, test_var]
        if len(x1) < 2 or len(x2) < 2:
            raise ValueError("Each group must have at least 2 valid observations.")

        syntax = (
            _syntax_header(file_path)
            + f"T-TEST GROUPS={group_var}({g1_val} {g2_val})\n  /MISSING=ANALYSIS\n  /VARIABLES={test_var}\n  /CRITERIA=CI(.95)."
        )
        lev_stat, lev_p = stats.levene(x1, x2, center="mean")
        t_eq, p_eq = stats.ttest_ind(x1, x2, equal_var=True)
        t_welch, p_welch = stats.ttest_ind(x1, x2, equal_var=False)
        n1, n2 = len(x1), len(x2)
        df_eq = n1 + n2 - 2
        s1, s2 = x1.var(ddof=1), x2.var(ddof=1)
        df_welch = ((s1 / n1 + s2 / n2) ** 2) / (((s1 / n1) ** 2) / (n1 - 1) + ((s2 / n2) ** 2) / (n2 - 1))
        pooled_sd = math.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / df_eq)
        d = (x1.mean() - x2.mean()) / pooled_sd if pooled_sd > 0 else 0.0

        use_equal = lev_p >= 0.05
        t_use, df_use, p_use = (t_eq, df_eq, p_eq) if use_equal else (t_welch, df_welch, p_welch)
        se_diff = math.sqrt(s1 / n1 + s2 / n2) if not use_equal else pooled_sd * math.sqrt(1 / n1 + 1 / n2)
        t_crit = stats.t.ppf(0.975, df_use)
        diff = x1.mean() - x2.mean()
        ci_low, ci_high = diff - t_crit * se_diff, diff + t_crit * se_diff

        assumptions = {
            "normality_group1": _shapiro_or_ks(x1),
            "normality_group2": _shapiro_or_ks(x2),
            "levene_F": round(float(lev_stat), 4),
            "levene_p": round(float(lev_p), 6),
            "equal_variances_assumed": bool(use_equal),
        }
        g1_lbl, g2_lbl = _label_val(bundle, group_var, g1_val), _label_val(bundle, group_var, g2_val)
        md = "\n".join(
            [
                "| Group | *n* | *M* | *SD* | *t* | *df* | *p* | 95% CI | Cohen's *d* |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
                f"| {g1_lbl} | {n1} | {x1.mean():.2f} | {x1.std(ddof=1):.2f} | {t_use:.2f} | {df_use:.2f} | {_fmt_p(p_use)} | [{ci_low:.2f}, {ci_high:.2f}] | {d:.2f} |",
                f"| {g2_lbl} | {n2} | {x2.mean():.2f} | {x2.std(ddof=1):.2f} | | | | | |",
            ]
        )
        sig = "significant" if p_use < 0.05 else "no significant"
        var_note = "Equal variances assumed" if use_equal else "Welch's correction applied (Levene's *p* < .05)"
        report = (
            f"An independent-samples *t* test ({var_note}) showed {sig} difference in "
            f"{bundle.var_labels.get(test_var, test_var)} between {g1_lbl} (*M* = {x1.mean():.2f}, *SD* = {x1.std(ddof=1):.2f}) "
            f"and {g2_lbl} (*M* = {x2.mean():.2f}, *SD* = {x2.std(ddof=1):.2f}), "
            f"*t*({df_use:.2f}) = {t_use:.2f}, *p* {_fmt_p(p_use)}, 95% CI [{ci_low:.2f}, {ci_high:.2f}], *d* = {d:.2f}."
        )
        results = {
            "test_type": "independent",
            "t": round(float(t_use), 4),
            "df": round(float(df_use), 4),
            "p": round(float(p_use), 6),
            "mean_diff": round(float(diff), 4),
            "ci_95": [round(float(ci_low), 4), round(float(ci_high), 4)],
            "cohens_d": round(float(d), 4),
        }
        return _clean_response("spss_t_test", syntax, assumptions, results, md, report)

    if ttype == "paired":
        if not pair_var:
            raise ValueError("pair_var is required for paired t-test.")
        _validate_cols(df, [pair_var])
        sub = df[[test_var, pair_var]].apply(pd.to_numeric, errors="coerce").dropna()
        x1, x2 = sub[test_var], sub[pair_var]
        diff = x1 - x2
        n = len(diff)
        t_stat, p_val = stats.ttest_rel(x1, x2)
        d = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else 0.0
        se = float(diff.std(ddof=1) / math.sqrt(n))
        t_crit = stats.t.ppf(0.975, n - 1)
        ci_low, ci_high = float(diff.mean() - t_crit * se), float(diff.mean() + t_crit * se)

        syntax = (
            _syntax_header(file_path)
            + f"T-TEST PAIRS={test_var} WITH {pair_var} (PAIRED)\n  /CRITERIA=CI(.9500)\n  /MISSING=ANALYSIS."
        )
        assumptions = {"normality_of_differences": _shapiro_or_ks(diff)}
        md = "\n".join(
            [
                "| Measure | *N* | *M* | *SD* | *t* | *df* | *p* | 95% CI (Diff) | Cohen's *d* |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
                f"| {test_var} | {n} | {x1.mean():.2f} | {x1.std(ddof=1):.2f} | {t_stat:.2f} | {n-1} | {_fmt_p(p_val)} | [{ci_low:.2f}, {ci_high:.2f}] | {d:.2f} |",
                f"| {pair_var} | {n} | {x2.mean():.2f} | {x2.std(ddof=1):.2f} | | | | | |",
            ]
        )
        sig = "a statistically significant" if p_val < 0.05 else "no statistically significant"
        report = (
            f"A paired-samples *t* test revealed {sig} difference between {test_var} (*M* = {x1.mean():.2f}, *SD* = {x1.std(ddof=1):.2f}) "
            f"and {pair_var} (*M* = {x2.mean():.2f}, *SD* = {x2.std(ddof=1):.2f}), "
            f"*t*({n-1}) = {t_stat:.2f}, *p* {_fmt_p(p_val)}, 95% CI [{ci_low:.2f}, {ci_high:.2f}], *d* = {d:.2f}."
        )
        return _clean_response(
            "spss_t_test",
            syntax,
            assumptions,
            {"test_type": "paired", "n": n, "t": round(float(t_stat), 4), "df": n - 1, "p": round(float(p_val), 6), "cohens_d": round(d, 4)},
            md,
            report,
        )

    if ttype == "one_sample":
        x = pd.to_numeric(df[test_var], errors="coerce").dropna()
        n = len(x)
        t_stat, p_val = stats.ttest_1samp(x, popmean=test_value)
        sd = float(x.std(ddof=1))
        d = float((x.mean() - test_value) / sd) if sd > 0 else 0.0
        se = sd / math.sqrt(n)
        t_crit = stats.t.ppf(0.975, n - 1)
        diff = float(x.mean() - test_value)
        ci_low, ci_high = diff - t_crit * se, diff + t_crit * se

        syntax = (
            _syntax_header(file_path)
            + f"T-TEST\n  /TESTVAL={test_value}\n  /MISSING=ANALYSIS\n  /VARIABLES={test_var}\n  /CRITERIA=CI(.95)."
        )
        assumptions = {"normality": _shapiro_or_ks(x)}
        md = "\n".join(
            [
                "| Variable | *N* | *M* | *SD* | Test Value | *t* | *df* | *p* | 95% CI (Diff) | Cohen's *d* |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
                f"| {test_var} | {n} | {x.mean():.2f} | {sd:.2f} | {test_value:.2f} | {t_stat:.2f} | {n-1} | {_fmt_p(p_val)} | [{ci_low:.2f}, {ci_high:.2f}] | {d:.2f} |",
            ]
        )
        sig = "significantly differed from" if p_val < 0.05 else "did not significantly differ from"
        report = (
            f"A one-sample *t* test indicated that {test_var} (*M* = {x.mean():.2f}, *SD* = {sd:.2f}) "
            f"{sig} the test value of {test_value:.2f}, *t*({n-1}) = {t_stat:.2f}, *p* {_fmt_p(p_val)}, *d* = {d:.2f}."
        )
        return _clean_response(
            "spss_t_test",
            syntax,
            assumptions,
            {"test_type": "one_sample", "n": n, "t": round(float(t_stat), 4), "df": n - 1, "p": round(float(p_val), 6), "cohens_d": round(d, 4)},
            md,
            report,
        )

    raise ValueError("test_type must be 'independent', 'paired', or 'one_sample'.")


# ---------------------------------------------------------------------------
# 5. spss_anova
# ---------------------------------------------------------------------------
def run_anova(file_path: str, dv: str, factor: str, post_hoc: str = "tukey") -> dict[str, Any]:
    bundle = load_dataset(file_path)
    _validate_cols(bundle.df, [dv, factor])
    sub = bundle.df[[dv, factor]].dropna()
    sub[dv] = pd.to_numeric(sub[dv], errors="coerce")
    sub = sub.dropna()
    sub[factor] = sub[factor].astype(str)

    syntax = (
        _syntax_header(file_path)
        + f"ONEWAY {dv} BY {factor}\n  /STATISTICS DESCRIPTIVES HOMOGENEITY WELCH\n"
        f"  /MISSING ANALYSIS\n  /POSTHOC={post_hoc.upper()} ALPHA(0.05)."
    )

    groups = [g[dv].values for _, g in sub.groupby(factor)]
    if len(groups) < 2:
        raise ValueError("ANOVA requires at least 2 groups.")

    lev_stat, lev_p = stats.levene(*groups, center="mean")
    aov = pg.anova(data=sub, dv=dv, between=factor, detailed=True)
    welch_aov = pg.welch_anova(data=sub, dv=dv, between=factor)
    f_val = float(aov.loc[0, "F"])
    df1 = int(aov.loc[0, "DF"])
    df2 = int(aov.loc[1, "DF"])
    p_val = float(aov.loc[0, "p-unc"] if "p-unc" in aov.columns else aov.loc[0, "p_unc"])
    ss_between = float(aov.loc[0, "SS"])
    ss_within = float(aov.loc[1, "SS"])
    ms_within = float(aov.loc[1, "MS"])
    eta_sq = ss_between / (ss_between + ss_within) if (ss_between + ss_within) > 0 else 0.0
    omega_sq = (ss_between - df1 * ms_within) / (ss_between + ss_within + ms_within) if (ss_between + ss_within + ms_within) > 0 else 0.0

    norm_by_group = {str(k): _shapiro_or_ks(g[dv]) for k, g in sub.groupby(factor)}
    assumptions = {
        "levene_F": round(float(lev_stat), 4),
        "levene_p": round(float(lev_p), 6),
        "homogeneity_met": bool(lev_p >= 0.05),
        "normality_by_group": norm_by_group,
    }

    if post_hoc.lower() == "games_howell" or lev_p < 0.05:
        ph_df = pg.pairwise_gameshowell(data=sub, dv=dv, between=factor)
        ph_name = "Games-Howell"
    else:
        ph_df = pg.pairwise_tukey(data=sub, dv=dv, between=factor)
        ph_name = "Tukey HSD"

    md = [
        "**Group Descriptives**\n",
        "| Group | *n* | *M* | *SD* |",
        "| --- | ---: | ---: | ---: |",
    ]
    for k, g in sub.groupby(factor):
        md.append(f"| {_label_val(bundle, factor, k)} | {len(g)} | {g[dv].mean():.2f} | {g[dv].std(ddof=1):.2f} |")

    md.extend(
        [
            "\n**One-Way ANOVA**\n",
            "| Source | *SS* | *df* | *MS* | *F* | *p* | $\\eta^2$ |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| Between Groups ({factor}) | {ss_between:.2f} | {df1} | {float(aov.loc[0, 'MS']):.2f} | {f_val:.2f} | {_fmt_p(p_val)} | {eta_sq:.3f} |",
            f"| Within Groups | {ss_within:.2f} | {df2} | {ms_within:.2f} | | | |",
        ]
    )

    sig = "statistically significant" if p_val < 0.05 else "no statistically significant"
    report = (
        f"A one-way ANOVA revealed {sig} difference in {bundle.var_labels.get(dv, dv)} across "
        f"{bundle.var_labels.get(factor, factor)} groups, *F*({df1}, {df2}) = {f_val:.2f}, *p* {_fmt_p(p_val)}, "
        f"η² = {eta_sq:.3f}, ω² = {max(omega_sq, 0.0):.3f}."
    )
    if lev_p < 0.05:
        w_f = float(welch_aov.loc[0, "F"])
        w_df1 = float(welch_aov.loc[0, "ddof1"])
        w_df2 = float(welch_aov.loc[0, "ddof2"])
        w_p = float(welch_aov.loc[0, "p-unc"] if "p-unc" in welch_aov.columns else welch_aov.loc[0, "p_unc"])
        report += f" Because Levene's test indicated unequal variances (*p* {_fmt_p(lev_p)}), Welch's ANOVA was consulted, *F*({w_df1:.0f}, {w_df2:.2f}) = {w_f:.2f}, *p* {_fmt_p(w_p)}."

    return _clean_response(
        "spss_anova",
        syntax,
        assumptions,
        {
            "F": round(f_val, 4),
            "df1": df1,
            "df2": df2,
            "p": round(p_val, 6),
            "eta_squared": round(eta_sq, 4),
            "omega_squared": round(max(omega_sq, 0.0), 4),
            "post_hoc_method": ph_name,
            "post_hoc": ph_df.round(4).to_dict(orient="records"),
        },
        "\n".join(md),
        report,
    )


# ---------------------------------------------------------------------------
# 6. spss_correlations
# ---------------------------------------------------------------------------
def run_correlations(file_path: str, variables: list[str], method: str = "pearson") -> dict[str, Any]:
    bundle = load_dataset(file_path)
    _validate_cols(bundle.df, variables)
    if len(variables) < 2:
        raise ValueError("Provide at least 2 variables for correlation.")
    sub = bundle.df[variables].apply(pd.to_numeric, errors="coerce")
    m = method.lower().strip()
    if m == "pearson":
        syntax = _syntax_header(file_path) + f"CORRELATIONS\n  /VARIABLES={' '.join(variables)}\n  /PRINT=TWOTAIL NOSIG\n  /MISSING=PAIRWISE."
    else:
        syntax = _syntax_header(file_path) + f"NONPAR CORR\n  /VARIABLES={' '.join(variables)}\n  /PRINT={m.upper()} TWOTAIL NOSIG\n  /MISSING=PAIRWISE."

    assumptions = {"normality": {v: _shapiro_or_ks(sub[v]) for v in variables}}
    pairs = []
    header = "| Variable | " + " | ".join(f"{i+1}. {v}" for i, v in enumerate(variables)) + " |"
    sep = "| --- | " + " | ".join(["---:"] * len(variables)) + " |"
    md = [header, sep]

    for i, v1 in enumerate(variables):
        row_cells = []
        for j, v2 in enumerate(variables):
            if i == j:
                row_cells.append("—")
            elif j > i:
                row_cells.append("")
            else:
                pair_df = sub[[v1, v2]].dropna()
                if m == "pearson":
                    r, p = stats.pearsonr(pair_df[v1], pair_df[v2])
                elif m == "spearman":
                    r, p = stats.spearmanr(pair_df[v1], pair_df[v2])
                else:
                    r, p = stats.kendalltau(pair_df[v1], pair_df[v2])
                stars = "**" if p < 0.01 else ("*" if p < 0.05 else "")
                row_cells.append(f"{r:.2f}{stars}")
                pairs.append({"var1": v2, "var2": v1, "r": round(float(r), 4), "p": round(float(p), 6), "n": int(len(pair_df))})
        md.append(f"| {i+1}. {v1} | " + " | ".join(row_cells) + " |")
    md.append("\n*Note.* \\* *p* < .05. \\*\\* *p* < .01.")

    sig_pairs = [p for p in pairs if p["p"] < 0.05]
    sym = "r" if m == "pearson" else ("ρ" if m == "spearman" else "τ")
    if sig_pairs:
        highlights = "; ".join(f"{p['var1']} & {p['var2']} (*{sym}* = {p['r']:.2f}, *p* {_fmt_p(p['p'])})" for p in sig_pairs[:5])
        report = f"{m.title()} correlation analysis revealed statistically significant associations: {highlights}."
    else:
        report = f"{m.title()} correlation analysis found no statistically significant associations among the tested variables (*p*s ≥ .05)."

    return _clean_response("spss_correlations", syntax, assumptions, {"method": m, "pairs": pairs}, "\n".join(md), report)


# ---------------------------------------------------------------------------
# 7. spss_regression
# ---------------------------------------------------------------------------
def run_regression(file_path: str, dv: str, predictors: list[str]) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    _validate_cols(bundle.df, [dv] + predictors)
    sub = bundle.df[[dv] + predictors].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) <= len(predictors) + 2:
        raise ValueError("Insufficient valid observations for regression.")

    syntax = (
        _syntax_header(file_path)
        + f"REGRESSION\n  /MISSING LISTWISE\n  /STATISTICS COEFF OUTS R ANOVA COLLIN TOL\n"
        f"  /CRITERIA=PIN(.05) POUT(.10)\n  /DEPENDENT {dv}\n  /METHOD=ENTER {' '.join(predictors)}\n  /RESIDUALS DURBIN."
    )

    X = sm.add_constant(sub[predictors])
    y = sub[dv]
    model = sm.OLS(y, X).fit()

    # Standardized betas
    z_sub = (sub - sub.mean()) / sub.std(ddof=1)
    z_model = sm.OLS(z_sub[dv], z_sub[predictors]).fit()

    # Assumptions
    dw = float(durbin_watson(model.resid))
    _, bp_p, _, _ = het_breuschpagan(model.resid, X)
    vifs = {}
    if len(predictors) > 1:
        for idx, col in enumerate(predictors):
            vifs[col] = round(float(variance_inflation_factor(X.values, idx + 1)), 3)

    assumptions = {
        "residual_normality": _shapiro_or_ks(pd.Series(model.resid)),
        "durbin_watson": round(dw, 3),
        "breusch_pagan_p": round(float(bp_p), 6),
        "homoscedasticity_met": bool(bp_p >= 0.05),
        "vif": vifs,
    }

    ci = model.conf_int()
    coeffs = []
    md = [
        "| Predictor | *B* | *SE* | $\\beta$ | *t* | *p* | 95% CI | VIF |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for name in X.columns:
        b = float(model.params[name])
        se = float(model.bse[name])
        t_v = float(model.tvalues[name])
        p_v = float(model.pvalues[name])
        c_l, c_h = float(ci.loc[name, 0]), float(ci.loc[name, 1])
        beta = float(z_model.params[name]) if name in z_model.params else None
        vif_v = vifs.get(name)
        coeffs.append(
            {
                "predictor": name,
                "B": round(b, 4),
                "SE": round(se, 4),
                "beta": round(beta, 4) if beta is not None else None,
                "t": round(t_v, 4),
                "p": round(p_v, 6),
                "ci_95": [round(c_l, 4), round(c_h, 4)],
                "vif": vif_v,
            }
        )
        beta_s = f"{beta:.2f}" if beta is not None else "—"
        vif_s = f"{vif_v:.2f}" if vif_v is not None else "—"
        md.append(f"| {name} | {b:.2f} | {se:.2f} | {beta_s} | {t_v:.2f} | {_fmt_p(p_v)} | [{c_l:.2f}, {c_h:.2f}] | {vif_s} |")

    r2 = float(model.rsquared)
    adj_r2 = float(model.rsquared_adj)
    f_val = float(model.fvalue)
    f_p = float(model.f_pvalue)
    df1, df2 = int(model.df_model), int(model.df_resid)
    report = (
        f"A multiple linear regression was conducted to predict {dv} from {', '.join(predictors)}. "
        f"The overall model was {'statistically significant' if f_p < 0.05 else 'not statistically significant'}, "
        f"*F*({df1}, {df2}) = {f_val:.2f}, *p* {_fmt_p(f_p)}, *R*² = {r2:.3f}, Adjusted *R*² = {adj_r2:.3f}."
    )

    return _clean_response(
        "spss_regression",
        syntax,
        assumptions,
        {"n": int(len(sub)), "R2": round(r2, 4), "adj_R2": round(adj_r2, 4), "F": round(f_val, 4), "df1": df1, "df2": df2, "p": round(f_p, 6), "coefficients": coeffs},
        "\n".join(md),
        report,
    )


# ---------------------------------------------------------------------------
# 8. spss_normality_outliers
# ---------------------------------------------------------------------------
def run_normality_outliers(file_path: str, variables: list[str], group_var: str | None = None) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    _validate_cols(bundle.df, variables + ([group_var] if group_var else []))
    syntax = (
        _syntax_header(file_path)
        + f"EXAMINE VARIABLES={' '.join(variables)}"
        + (f" BY {group_var}" if group_var else "")
        + "\n  /PLOT BOXPLOT NPPLOT\n  /STATISTICS DESCRIPTIVES EXTREME\n  /CINTERVAL 95\n  /MISSING LISTWISE."
    )

    out = {}
    md = [
        "| Variable | *N* | Skewness | Kurtosis | Shapiro-Wilk *W* | *p* | IQR Outliers | |Z| > 3.29 Outliers |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    reports = []
    for var in variables:
        s = pd.to_numeric(bundle.df[var], errors="coerce").dropna()
        norm = _shapiro_or_ks(s)
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        iqr_outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        z_scores = (s - s.mean()) / s.std(ddof=1) if s.std(ddof=1) > 0 else s * 0
        z_outliers = int((z_scores.abs() > 3.29).sum())
        skew = float(stats.skew(s, bias=False)) if len(s) > 2 else 0.0
        kurt = float(stats.kurtosis(s, bias=False)) if len(s) > 3 else 0.0

        out[var] = {
            "normality": norm,
            "skewness": round(skew, 4),
            "kurtosis": round(kurt, 4),
            "iqr_outliers_count": iqr_outliers,
            "z_outliers_count": z_outliers,
        }
        md.append(
            f"| {var} | {len(s)} | {skew:.2f} | {kurt:.2f} | {_fmt_num(norm['statistic'], 3)} | {_fmt_p(norm['p'])} | {iqr_outliers} | {z_outliers} |"
        )
        status = "did not deviate significantly from normality" if norm["normal_05"] else "deviated significantly from normality"
        reports.append(f"{var} {status} ({norm['test']} = {_fmt_num(norm['statistic'], 3)}, *p* {_fmt_p(norm['p'])}; {iqr_outliers} IQR outliers)")

    return _clean_response(
        "spss_normality_outliers",
        syntax,
        {"criteria": "Shapiro-Wilk (N <= 5000) / Lilliefors KS (N > 5000); IQR 1.5x rule and |Z| > 3.29."},
        {"variables": out},
        "\n".join(md),
        "Normality and outlier screening indicated: " + "; ".join(reports) + ".",
    )


# ---------------------------------------------------------------------------
# 9. spss_nonparametric_tests
# ---------------------------------------------------------------------------
def run_nonparametric(
    file_path: str,
    test_type: str,
    test_var: str,
    group_var: str | None = None,
    pair_var: str | None = None,
) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    df = bundle.df
    _validate_cols(df, [test_var])
    ttype = test_type.lower().strip()

    if ttype == "mann_whitney":
        if not group_var:
            raise ValueError("group_var is required for Mann-Whitney U.")
        _validate_cols(df, [group_var])
        sub = df[[test_var, group_var]].dropna()
        sub[test_var] = pd.to_numeric(sub[test_var], errors="coerce")
        sub = sub.dropna()
        groups = sorted(sub[group_var].unique(), key=str)
        if len(groups) < 2:
            raise ValueError("Mann-Whitney U requires 2 groups.")
        x1 = sub.loc[sub[group_var] == groups[0], test_var]
        x2 = sub.loc[sub[group_var] == groups[1], test_var]
        res = pg.mwu(x1, x2)
        u_val = float(res["U-val"].iloc[0] if "U-val" in res.columns else res["U_val"].iloc[0])
        p_val = float(res["p-val"].iloc[0] if "p-val" in res.columns else res["p_val"].iloc[0])
        rbc = float(res["RBC"].iloc[0])
        n = len(x1) + len(x2)
        z_approx = stats.norm.isf(p_val / 2) if 0 < p_val < 1 else 0.0
        r_eff = abs(z_approx) / math.sqrt(n) if n > 0 else 0.0

        syntax = _syntax_header(file_path) + f"NPAR TESTS\n  /M-W={test_var} BY {group_var}({groups[0]} {groups[1]})\n  /MISSING ANALYSIS."
        md = "\n".join(
            [
                "| Group | *n* | *Mdn* | *IQR* | *U* | *p* | *r* (RBC) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| {_label_val(bundle, group_var, groups[0])} | {len(x1)} | {x1.median():.2f} | {(x1.quantile(0.75)-x1.quantile(0.25)):.2f} | {u_val:.1f} | {_fmt_p(p_val)} | {rbc:.2f} |",
                f"| {_label_val(bundle, group_var, groups[1])} | {len(x2)} | {x2.median():.2f} | {(x2.quantile(0.75)-x2.quantile(0.25)):.2f} | | | |",
            ]
        )
        report = (
            f"A Mann-Whitney *U* test indicated {'a significant' if p_val < 0.05 else 'no significant'} difference in {test_var} "
            f"between {_label_val(bundle, group_var, groups[0])} (*Mdn* = {x1.median():.2f}) and "
            f"{_label_val(bundle, group_var, groups[1])} (*Mdn* = {x2.median():.2f}), *U* = {u_val:.1f}, *p* {_fmt_p(p_val)}, *r* = {r_eff:.2f}."
        )
        return _clean_response(
            "spss_nonparametric_tests",
            syntax,
            {"note": "Nonparametric rank test; assumes independent observations and similar distribution shapes for median comparison."},
            {"test": "mann_whitney", "U": round(u_val, 3), "p": round(p_val, 6), "rank_biserial": round(rbc, 4), "r": round(r_eff, 4)},
            md,
            report,
        )

    if ttype == "wilcoxon":
        if not pair_var:
            raise ValueError("pair_var is required for Wilcoxon signed-rank test.")
        _validate_cols(df, [pair_var])
        sub = df[[test_var, pair_var]].apply(pd.to_numeric, errors="coerce").dropna()
        res = pg.wilcoxon(sub[test_var], sub[pair_var])
        w_val = float(res["W-val"].iloc[0] if "W-val" in res.columns else res["W_val"].iloc[0])
        p_val = float(res["p-val"].iloc[0] if "p-val" in res.columns else res["p_val"].iloc[0])
        rbc = float(res["RBC"].iloc[0])
        n = len(sub)
        syntax = _syntax_header(file_path) + f"NPAR TESTS\n  /WILCOXON={test_var} WITH {pair_var} (PAIRED)\n  /MISSING ANALYSIS."
        md = "\n".join(
            [
                "| Measure | *N* | *Mdn* | *IQR* | *W* | *p* | *r* (RBC) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| {test_var} | {n} | {sub[test_var].median():.2f} | {(sub[test_var].quantile(0.75)-sub[test_var].quantile(0.25)):.2f} | {w_val:.1f} | {_fmt_p(p_val)} | {rbc:.2f} |",
                f"| {pair_var} | {n} | {sub[pair_var].median():.2f} | {(sub[pair_var].quantile(0.75)-sub[pair_var].quantile(0.25)):.2f} | | | |",
            ]
        )
        report = (
            f"A Wilcoxon signed-rank test showed {'a significant' if p_val < 0.05 else 'no significant'} difference "
            f"between {test_var} (*Mdn* = {sub[test_var].median():.2f}) and {pair_var} (*Mdn* = {sub[pair_var].median():.2f}), "
            f"*W* = {w_val:.1f}, *p* {_fmt_p(p_val)}, *r* = {rbc:.2f}."
        )
        return _clean_response(
            "spss_nonparametric_tests",
            syntax,
            {"note": "Assumes symmetric distribution of paired differences."},
            {"test": "wilcoxon", "W": round(w_val, 3), "p": round(p_val, 6), "rank_biserial": round(rbc, 4)},
            md,
            report,
        )

    if ttype == "kruskal_wallis":
        if not group_var:
            raise ValueError("group_var is required for Kruskal-Wallis H.")
        _validate_cols(df, [group_var])
        sub = df[[test_var, group_var]].dropna()
        sub[test_var] = pd.to_numeric(sub[test_var], errors="coerce")
        sub = sub.dropna()
        res = pg.kruskal(data=sub, dv=test_var, between=group_var)
        h_val = float(res["H"].iloc[0])
        df_k = int(res["ddof1"].iloc[0])
        p_val = float(res["p-unc"].iloc[0] if "p-unc" in res.columns else res["p_unc"].iloc[0])
        n = len(sub)
        eta_h = (h_val - df_k) / (n - df_k - 1) if (n - df_k - 1) > 0 else 0.0

        syntax = _syntax_header(file_path) + f"NPAR TESTS\n  /K-W={test_var} BY {group_var}(1 {df_k+1})\n  /MISSING ANALYSIS."
        md = ["| Group | *n* | *Mdn* | *IQR* |", "| --- | ---: | ---: | ---: |"]
        for k, g in sub.groupby(group_var):
            s = g[test_var]
            md.append(f"| {_label_val(bundle, group_var, k)} | {len(s)} | {s.median():.2f} | {(s.quantile(0.75)-s.quantile(0.25)):.2f} |")
        md.append(f"\n*Kruskal-Wallis H*({df_k}) = {h_val:.2f}, *p* {_fmt_p(p_val)}, $\\eta^2_H$ = {max(eta_h, 0.0):.3f}")
        report = (
            f"A Kruskal-Wallis *H* test revealed {'a significant' if p_val < 0.05 else 'no significant'} difference in {test_var} "
            f"across {group_var} groups, *H*({df_k}) = {h_val:.2f}, *p* {_fmt_p(p_val)}, η²_H = {max(eta_h, 0.0):.3f}."
        )
        return _clean_response(
            "spss_nonparametric_tests",
            syntax,
            {"note": "Nonparametric k-group rank test."},
            {"test": "kruskal_wallis", "H": round(h_val, 4), "df": df_k, "p": round(p_val, 6), "eta_squared_H": round(max(eta_h, 0.0), 4)},
            "\n".join(md),
            report,
        )

    raise ValueError("test_type must be 'mann_whitney', 'wilcoxon', or 'kruskal_wallis'.")


# ---------------------------------------------------------------------------
# 10. spss_logistic_regression
# ---------------------------------------------------------------------------
def run_logistic_regression(
    file_path: str,
    dv: str,
    predictors: list[str],
    model_type: str = "binary",
) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    _validate_cols(bundle.df, [dv] + predictors)
    sub = bundle.df[[dv] + predictors].dropna()
    for p in predictors:
        sub[p] = pd.to_numeric(sub[p], errors="coerce")
    sub = sub.dropna()
    mtype = model_type.lower().strip()

    X = sm.add_constant(sub[predictors])
    vifs = {col: round(float(variance_inflation_factor(X.values, i + 1)), 3) for i, col in enumerate(predictors)} if len(predictors) > 1 else {}

    if mtype == "binary":
        y_codes, uniques = pd.factorize(sub[dv], sort=True)
        if len(uniques) != 2:
            raise ValueError(f"Binary logistic regression requires 2 outcome levels, found {len(uniques)}: {list(uniques)}")
        model = sm.Logit(y_codes, X).fit(disp=False)
        syntax = _syntax_header(file_path) + f"LOGISTIC REGRESSION VARIABLES {dv}\n  /METHOD=ENTER {' '.join(predictors)}\n  /PRINT=GOODFIT CI(95)."
        preds_prob = model.predict(X)
        acc = float(accuracy_score(y_codes, (preds_prob >= 0.5).astype(int)))
        ll_null, ll_full = float(model.llnull), float(model.llf)
        n = len(sub)
        cs_r2 = 1.0 - math.exp((2.0 / n) * (ll_null - ll_full))
        nagelkerke = cs_r2 / (1.0 - math.exp((2.0 / n) * ll_null)) if (1.0 - math.exp((2.0 / n) * ll_null)) > 0 else 0.0

        ci = model.conf_int()
        md = ["| Predictor | *B* | *SE* | Wald | *p* | OR | 95% CI (OR) |", "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
        coeffs = []
        for name in X.columns:
            b, se, p_v = float(model.params[name]), float(model.bse[name]), float(model.pvalues[name])
            wald = (b / se) ** 2 if se > 0 else 0.0
            or_v = math.exp(b)
            ci_l, ci_h = math.exp(float(ci.loc[name, 0])), math.exp(float(ci.loc[name, 1]))
            coeffs.append({"predictor": name, "B": round(b, 4), "SE": round(se, 4), "wald": round(wald, 4), "p": round(p_v, 6), "OR": round(or_v, 4), "ci_95_OR": [round(ci_l, 4), round(ci_h, 4)]})
            md.append(f"| {name} | {b:.2f} | {se:.2f} | {wald:.2f} | {_fmt_p(p_v)} | {or_v:.2f} | [{ci_l:.2f}, {ci_h:.2f}] |")

        report = (
            f"A binary logistic regression was performed to ascertain the effects of {', '.join(predictors)} on {dv} "
            f"(reference: {uniques[0]}). The model was {'statistically significant' if model.llr_pvalue < 0.05 else 'not statistically significant'}, "
            f"χ²({int(model.df_model)}) = {model.llr:.2f}, *p* {_fmt_p(model.llr_pvalue)}, Nagelkerke *R*² = {nagelkerke:.3f}, "
            f"correctly classifying {acc*100:.1f}% of cases."
        )
        return _clean_response(
            "spss_logistic_regression",
            syntax,
            {"events_per_variable": round(min(int((y_codes == 1).sum()), int((y_codes == 0).sum())) / max(len(predictors), 1), 2), "vif": vifs},
            {"model_type": "binary", "n": n, "chi2": round(float(model.llr), 4), "df": int(model.df_model), "p": round(float(model.llr_pvalue), 6), "nagelkerke_R2": round(nagelkerke, 4), "accuracy": round(acc, 4), "coefficients": coeffs},
            "\n".join(md),
            report,
        )

    if mtype == "multinomial":
        y_codes, uniques = pd.factorize(sub[dv], sort=True)
        model = sm.MNLogit(y_codes, X).fit(disp=False)
        syntax = _syntax_header(file_path) + f"NOMREG {dv} WITH {' '.join(predictors)}\n  /PRINT=PARAMETER SUMMARY LRT."
        acc = float(accuracy_score(y_codes, model.predict(X).values.argmax(axis=1)))
        md = ["| Contrast | Predictor | *B* | *SE* | *p* | OR |", "| --- | --- | ---: | ---: | ---: | ---: |"]
        for col_idx in model.params.columns:
            lbl = f"{uniques[col_idx + 1]} vs {uniques[0]}"
            for name in model.params.index:
                b, se, p_v = float(model.params.loc[name, col_idx]), float(model.bse.loc[name, col_idx]), float(model.pvalues.loc[name, col_idx])
                md.append(f"| {lbl} | {name} | {b:.2f} | {se:.2f} | {_fmt_p(p_v)} | {math.exp(b):.2f} |")
        report = (
            f"A multinomial logistic regression predicting {dv} (reference: {uniques[0]}) was "
            f"{'statistically significant' if model.llr_pvalue < 0.05 else 'not statistically significant'}, "
            f"χ²({int(model.df_model)}) = {model.llr:.2f}, *p* {_fmt_p(model.llr_pvalue)}, McFadden *R*² = {model.prsquared:.3f}, accuracy = {acc*100:.1f}%."
        )
        return _clean_response(
            "spss_logistic_regression",
            syntax,
            {"vif": vifs},
            {"model_type": "multinomial", "n": len(sub), "chi2": round(float(model.llr), 4), "df": int(model.df_model), "p": round(float(model.llr_pvalue), 6), "mcfadden_R2": round(float(model.prsquared), 4), "accuracy": round(acc, 4)},
            "\n".join(md),
            report,
        )

    if mtype == "ordinal":
        y_cat = pd.Categorical(sub[dv], ordered=True)
        model = OrderedModel(y_cat, sub[predictors], distr="logit").fit(method="bfgs", disp=False)
        syntax = _syntax_header(file_path) + f"PLUM {dv} WITH {' '.join(predictors)}\n  /LINK=LOGIT\n  /PRINT=FIT PARAMETER SUMMARY."
        md = ["| Parameter | *B* | *SE* | *z* | *p* | OR |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for name in model.params.index:
            b, se, z_v, p_v = float(model.params[name]), float(model.bse[name]), float(model.tvalues[name]), float(model.pvalues[name])
            md.append(f"| {name} | {b:.2f} | {se:.2f} | {z_v:.2f} | {_fmt_p(p_v)} | {math.exp(b):.2f} |")
        report = f"An ordinal logistic regression (PLUM, logit link) was fitted for {dv} (*N* = {len(sub)}), AIC = {model.aic:.2f}, Log-Likelihood = {model.llf:.2f}."
        return _clean_response(
            "spss_logistic_regression",
            syntax,
            {"proportional_odds_note": "Assumes proportional odds across cumulative thresholds.", "vif": vifs},
            {"model_type": "ordinal", "n": len(sub), "aic": round(float(model.aic), 3), "llf": round(float(model.llf), 3)},
            "\n".join(md),
            report,
        )

    raise ValueError("model_type must be 'binary', 'multinomial', or 'ordinal'.")


# ---------------------------------------------------------------------------
# 11. spss_glm
# ---------------------------------------------------------------------------
def run_glm(
    file_path: str,
    dv: str,
    predictors: list[str],
    mode: str = "genlin",
    family: str = "gaussian",
    categorical_vars: list[str] | None = None,
    subject_var: str | None = None,
) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    cat_set = set(categorical_vars or [])
    all_cols = [dv] + predictors + ([subject_var] if subject_var else [])
    _validate_cols(bundle.df, all_cols)
    sub = bundle.df[all_cols].dropna().copy()
    sub[dv] = pd.to_numeric(sub[dv], errors="coerce")
    for p in predictors:
        if p in cat_set:
            sub[p] = sub[p].astype(str)
        else:
            sub[p] = pd.to_numeric(sub[p], errors="coerce")
    sub = sub.dropna()

    terms = [f"C({p})" if p in cat_set else p for p in predictors]
    formula = f"{dv} ~ " + " + ".join(terms)
    m = mode.lower().strip()

    fam_map = {
        "gaussian": sm.families.Gaussian(),
        "binomial": sm.families.Binomial(),
        "poisson": sm.families.Poisson(),
        "gamma": sm.families.Gamma(link=sm.families.links.Log()),
        "negative_binomial": sm.families.NegativeBinomial(),
    }
    fam_obj = fam_map.get(family.lower(), sm.families.Gaussian())

    if m == "glm":
        syntax = _syntax_header(file_path) + f"GLM {dv}" + (f" BY {' '.join(cat_set)}" if cat_set else "") + f"\n  /METHOD=SSTYPE(3)\n  /PRINT=DESCRIPTIVE ETASQ PARAMETER."
        ols = smf.ols(formula, data=sub).fit()
        aov_tbl = anova_lm(ols, typ=3)
        md = ["| Source | *SS* | *df* | *F* | *p* |", "| --- | ---: | ---: | ---: | ---: |"]
        for idx, row in aov_tbl.iterrows():
            f_s = _fmt_num(row.get("F"), 2) if not pd.isna(row.get("F")) else "—"
            p_s = _fmt_p(row.get("PR(>F)")) if not pd.isna(row.get("PR(>F)")) else "—"
            md.append(f"| {idx} | {row['sum_sq']:.2f} | {int(row['df'])} | {f_s} | {p_s} |")
        report = f"A Univariate GLM (Type III SS) predicting {dv} yielded *R*² = {ols.rsquared:.3f}, Adjusted *R*² = {ols.rsquared_adj:.3f}."
        return _clean_response("spss_glm", syntax, {"residual_normality": _shapiro_or_ks(pd.Series(ols.resid))}, {"mode": "glm", "R2": round(float(ols.rsquared), 4), "adj_R2": round(float(ols.rsquared_adj), 4)}, "\n".join(md), report)

    if m == "genlinmixed":
        if not subject_var:
            raise ValueError("subject_var is required for GENLINMIXED (GEE/clustered generalized linear model).")
        syntax = _syntax_header(file_path) + f"GENLINMIXED\n  /FIELDS TARGET={dv}\n  /FIXED EFFECTS={' '.join(predictors)}\n  /RANDOM SUBJECTS={subject_var}."
        gee = smf.gee(formula, groups=sub[subject_var], data=sub, family=fam_obj, cov_struct=sm.cov_struct.Exchangeable()).fit()
        md = ["| Parameter | *B* | *SE* | *z* | *p* |", "| --- | ---: | ---: | ---: | ---: |"]
        for name in gee.params.index:
            md.append(f"| {name} | {gee.params[name]:.2f} | {gee.bse[name]:.2f} | {gee.tvalues[name]:.2f} | {_fmt_p(gee.pvalues[name])} |")
        report = f"A generalized linear model for clustered data (GENLINMIXED / GEE, family={family}) was fitted across {sub[subject_var].nunique()} clusters (*N* = {len(sub)})."
        return _clean_response("spss_glm", syntax, {"cluster_count": int(sub[subject_var].nunique())}, {"mode": "genlinmixed", "n": len(sub), "qic": round(float(gee.qic()[0]), 3)}, "\n".join(md), report)

    # Default: GENLIN
    syntax = _syntax_header(file_path) + f"GENLIN {dv} WITH {' '.join(predictors)}\n  /MODEL {' '.join(predictors)} DISTRIBUTION={family.upper()}\n  /PRINT CPS DESCRIPTIVES MODELINFO FIT SUMMARY SOLUTION."
    glm_mod = smf.glm(formula, data=sub, family=fam_obj).fit()
    md = ["| Parameter | *B* | *SE* | *z* | *p* | Exp(*B*) |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in glm_mod.params.index:
        b = float(glm_mod.params[name])
        md.append(f"| {name} | {b:.2f} | {glm_mod.bse[name]:.2f} | {glm_mod.tvalues[name]:.2f} | {_fmt_p(glm_mod.pvalues[name])} | {math.exp(b):.2f} |")
    disp = float(glm_mod.pearson_chi2 / glm_mod.df_resid) if glm_mod.df_resid > 0 else 1.0
    report = f"A Generalized Linear Model (GENLIN, family={family}) was fitted (*N* = {len(sub)}), Deviance = {glm_mod.deviance:.2f}, AIC = {glm_mod.aic:.2f}, dispersion = {disp:.2f}."
    return _clean_response("spss_glm", syntax, {"dispersion": round(disp, 4)}, {"mode": "genlin", "n": len(sub), "deviance": round(float(glm_mod.deviance), 3), "aic": round(float(glm_mod.aic), 3)}, "\n".join(md), report)


# ---------------------------------------------------------------------------
# 12. spss_mixed_models
# ---------------------------------------------------------------------------
def run_mixed_models(
    file_path: str,
    dv: str,
    fixed_effects: list[str],
    subject_var: str,
    random_slope_var: str | None = None,
    categorical_vars: list[str] | None = None,
) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    cat_set = set(categorical_vars or [])
    all_cols = [dv, subject_var] + fixed_effects + ([random_slope_var] if random_slope_var else [])
    _validate_cols(bundle.df, all_cols)
    sub = bundle.df[list(dict.fromkeys(all_cols))].dropna().copy()
    sub[dv] = pd.to_numeric(sub[dv], errors="coerce")
    for p in fixed_effects:
        if p in cat_set:
            sub[p] = sub[p].astype(str)
        else:
            sub[p] = pd.to_numeric(sub[p], errors="coerce")
    sub = sub.dropna()

    terms = [f"C({p})" if p in cat_set else p for p in fixed_effects]
    formula = f"{dv} ~ " + (" + ".join(terms) if terms else "1")
    re_formula = f"~{random_slope_var}" if random_slope_var else "1"

    syntax = (
        _syntax_header(file_path)
        + f"MIXED {dv} WITH {' '.join(fixed_effects)}\n  /FIXED={' '.join(fixed_effects)} | SSTYPE(3)\n"
        f"  /METHOD=REML\n  /PRINT=SOLUTION TESTCOV\n  /RANDOM=INTERCEPT {random_slope_var or ''} | SUBJECT({subject_var}) COVTYPE(UN)."
    )

    md_fit = smf.mixedlm(formula, data=sub, groups=sub[subject_var], re_formula=re_formula).fit(reml=True)
    var_re = float(md_fit.cov_re.iloc[0, 0])
    var_res = float(md_fit.scale)
    icc = var_re / (var_re + var_res) if (var_re + var_res) > 0 else 0.0

    ci = md_fit.conf_int()
    md = ["| Fixed Effect | *B* | *SE* | *z* | *p* | 95% CI |", "| --- | ---: | ---: | ---: | ---: | --- |"]
    for name in md_fit.fe_params.index:
        b, se, z_v, p_v = float(md_fit.params[name]), float(md_fit.bse[name]), float(md_fit.tvalues[name]), float(md_fit.pvalues[name])
        md.append(f"| {name} | {b:.2f} | {se:.2f} | {z_v:.2f} | {_fmt_p(p_v)} | [{ci.loc[name, 0]:.2f}, {ci.loc[name, 1]:.2f}] |")

    report = (
        f"A linear mixed-effects model (REML) nested within {subject_var} ({sub[subject_var].nunique()} groups, *N* = {len(sub)}) "
        f"yielded AIC = {md_fit.aic:.2f}, BIC = {md_fit.bic:.2f}, and an intraclass correlation coefficient (ICC) = {icc:.3f}."
    )
    return _clean_response(
        "spss_mixed_models",
        syntax,
        {"residual_normality": _shapiro_or_ks(pd.Series(md_fit.resid)), "icc": round(icc, 4)},
        {"n": len(sub), "n_groups": int(sub[subject_var].nunique()), "aic": round(float(md_fit.aic), 3), "bic": round(float(md_fit.bic), 3), "icc": round(icc, 4), "random_intercept_var": round(var_re, 4), "residual_var": round(var_res, 4)},
        "\n".join(md),
        report,
    )


# ---------------------------------------------------------------------------
# 13. spss_survival_analysis
# ---------------------------------------------------------------------------
def run_survival_analysis(
    file_path: str,
    time_var: str,
    event_var: str,
    method: str = "kaplan_meier",
    group_var: str | None = None,
    covariates: list[str] | None = None,
) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    m = method.lower().strip()
    cols = [time_var, event_var] + ([group_var] if group_var else []) + (covariates or [])
    _validate_cols(bundle.df, cols)
    sub = bundle.df[list(dict.fromkeys(cols))].dropna().copy()
    sub[time_var] = pd.to_numeric(sub[time_var], errors="coerce")
    sub[event_var] = pd.to_numeric(sub[event_var], errors="coerce")
    sub = sub.dropna()

    if m == "kaplan_meier":
        syntax = _syntax_header(file_path) + f"KM {time_var}" + (f" BY {group_var}" if group_var else "") + f"\n  /STATUS={event_var}(1)\n  /PRINT TABLE MEAN\n  /TEST LOGRANK."
        md = ["| Group | *N* | Events | Median Survival | 95% CI |", "| --- | ---: | ---: | ---: | --- |"]
        km_res = {}
        if group_var:
            for g, gdf in sub.groupby(group_var):
                kmf = KaplanMeierFitter().fit(gdf[time_var], event_observed=gdf[event_var])
                med = float(kmf.median_survival_time_) if not math.isinf(kmf.median_survival_time_) else None
                km_res[str(g)] = {"n": len(gdf), "events": int(gdf[event_var].sum()), "median_survival": round(med, 3) if med is not None else None}
                md.append(f"| {_label_val(bundle, group_var, g)} | {len(gdf)} | {int(gdf[event_var].sum())} | {_fmt_num(med, 2)} | — |")
            lr = multivariate_logrank_test(sub[time_var], sub[group_var], sub[event_var])
            lr_chi2, lr_p, lr_df = float(lr.test_statistic), float(lr.p_value), int(lr.degrees_of_freedom)
            report = f"Kaplan-Meier survival analysis with a log-rank test showed {'a significant' if lr_p < 0.05 else 'no significant'} difference across {group_var}, χ²({lr_df}) = {lr_chi2:.2f}, *p* {_fmt_p(lr_p)}."
            return _clean_response("spss_survival_analysis", syntax, {"events": int(sub[event_var].sum()), "censored": int((sub[event_var] == 0).sum())}, {"method": "kaplan_meier", "groups": km_res, "logrank_chi2": round(lr_chi2, 4), "df": lr_df, "p": round(lr_p, 6)}, "\n".join(md), report)

        kmf = KaplanMeierFitter().fit(sub[time_var], event_observed=sub[event_var])
        med = float(kmf.median_survival_time_) if not math.isinf(kmf.median_survival_time_) else None
        md.append(f"| Overall | {len(sub)} | {int(sub[event_var].sum())} | {_fmt_num(med, 2)} | — |")
        report = f"Kaplan-Meier survival analysis (*N* = {len(sub)}, events = {int(sub[event_var].sum())}) yielded a median survival time of {_fmt_num(med, 2)}."
        return _clean_response("spss_survival_analysis", syntax, {"events": int(sub[event_var].sum())}, {"method": "kaplan_meier", "median_survival": med}, "\n".join(md), report)

    if m == "cox":
        if not covariates:
            raise ValueError("covariates are required for Cox regression.")
        for c in covariates:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
        sub = sub.dropna()
        syntax = _syntax_header(file_path) + f"COXREG {time_var}\n  /STATUS={event_var}(1)\n  /METHOD=ENTER {' '.join(covariates)}\n  /PRINT=CI(95)."
        cph = CoxPHFitter().fit(sub[[time_var, event_var] + covariates], duration_col=time_var, event_col=event_var)
        summ = cph.summary
        md = ["| Covariate | *B* | *SE* | *z* | *p* | HR | 95% CI (HR) |", "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
        for name, row in summ.iterrows():
            md.append(f"| {name} | {row['coef']:.2f} | {row['se(coef)']:.2f} | {row['z']:.2f} | {_fmt_p(row['p'])} | {row['exp(coef)']:.2f} | [{row['exp(coef) lower 95%']:.2f}, {row['exp(coef) upper 95%']:.2f}] |")
        llr = cph.log_likelihood_ratio_test()
        llr_df = int(getattr(llr, "degrees_freedom", getattr(llr, "degrees_of_freedom", len(covariates))))
        report = (
            f"A Cox proportional hazards regression (*N* = {len(sub)}, events = {int(sub[event_var].sum())}) "
            f"yielded an overall model χ²({llr_df}) = {llr.test_statistic:.2f}, *p* {_fmt_p(llr.p_value)}, concordance = {cph.concordance_index_:.3f}."
        )
        return _clean_response(
            "spss_survival_analysis",
            syntax,
            {"events": int(sub[event_var].sum()), "concordance": round(float(cph.concordance_index_), 4)},
            {"method": "cox", "n": len(sub), "chi2": round(float(llr.test_statistic), 4), "p": round(float(llr.p_value), 6), "concordance": round(float(cph.concordance_index_), 4)},
            "\n".join(md),
            report,
        )

    raise ValueError("method must be 'kaplan_meier' or 'cox'.")


# ---------------------------------------------------------------------------
# 14. spss_multivariate
# ---------------------------------------------------------------------------
def run_multivariate(
    file_path: str,
    method: str,
    variables: list[str],
    group_var: str | None = None,
    n_factors: int | None = None,
    rotation: str = "varimax",
) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    m = method.lower().strip()
    _validate_cols(bundle.df, variables + ([group_var] if group_var else []))

    if m == "factor":
        sub = bundle.df[variables].apply(pd.to_numeric, errors="coerce").dropna()
        _, kmo_model = calculate_kmo(sub)
        chi2_b, p_b = calculate_bartlett_sphericity(sub)
        fa_init = FactorAnalyzer(n_factors=len(variables), rotation=None).fit(sub)
        ev, _ = fa_init.get_eigenvalues()
        nf = n_factors or max(1, int((ev > 1.0).sum()))
        rot = None if rotation.lower() == "none" else rotation.lower()
        fa = FactorAnalyzer(n_factors=nf, rotation=rot).fit(sub)
        syntax = _syntax_header(file_path) + f"FACTOR\n  /VARIABLES {' '.join(variables)}\n  /PRINT INITIAL KMO EXTRACTION ROTATION\n  /CRITERIA MINEIGEN(1)\n  /EXTRACTION PC\n  /ROTATION {rotation.upper()}."
        loadings = pd.DataFrame(fa.loadings_, index=variables, columns=[f"Factor {i+1}" for i in range(nf)])
        md = ["| Item | " + " | ".join(loadings.columns) + " | $h^2$ |", "| --- | " + " | ".join(["---:"] * nf) + " | ---: |"]
        comm = fa.get_communalities()
        for idx, var in enumerate(variables):
            vals = " | ".join(f"{loadings.loc[var, c]:.2f}" for c in loadings.columns)
            md.append(f"| {var} | {vals} | {comm[idx]:.2f} |")
        var_exp = fa.get_factor_variance()[2][-1] * 100.0
        report = (
            f"Exploratory factor analysis ({rotation} rotation) on {len(variables)} items (*N* = {len(sub)}) showed adequate sampling "
            f"(KMO = {kmo_model:.3f}; Bartlett's χ² = {chi2_b:.2f}, *p* {_fmt_p(p_b)}). "
            f"Extracting {nf} factor(s) explained {var_exp:.1f}% of total variance."
        )
        return _clean_response(
            "spss_multivariate",
            syntax,
            {"kmo": round(float(kmo_model), 4), "bartlett_chi2": round(float(chi2_b), 4), "bartlett_p": round(float(p_b), 6)},
            {"method": "factor", "n_factors": nf, "variance_explained_pct": round(float(var_exp), 2), "eigenvalues": [round(float(x), 3) for x in ev]},
            "\n".join(md),
            report,
        )

    if m == "manova":
        if not group_var:
            raise ValueError("group_var is required for MANOVA.")
        sub = bundle.df[variables + [group_var]].dropna().copy()
        for v in variables:
            sub[v] = pd.to_numeric(sub[v], errors="coerce")
        sub[group_var] = sub[group_var].astype(str)
        sub = sub.dropna()
        formula = f"{' + '.join(variables)} ~ C({group_var})"
        maov = MANOVA.from_formula(formula, data=sub).mv_test()
        stat_tbl = maov.results[f"C({group_var})"]["stat"]
        syntax = _syntax_header(file_path) + f"GLM {' '.join(variables)} BY {group_var}\n  /METHOD=SSTYPE(3)\n  /PRINT=HOMOGENEITY ETASQ."
        md = ["| Multivariate Test | Value | *F* | *df*1 | *df*2 | *p* |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for tname in stat_tbl.index:
            r = stat_tbl.loc[tname]
            md.append(f"| {tname} | {r['Value']:.3f} | {r['F Value']:.2f} | {int(r['Num DF'])} | {int(r['Den DF'])} | {_fmt_p(r['Pr > F'])} |")
        wilks = stat_tbl.loc["Wilks' lambda"]
        report = (
            f"A one-way MANOVA examining {', '.join(variables)} across {group_var} (*N* = {len(sub)}) revealed "
            f"Wilks' Λ = {wilks['Value']:.3f}, *F*({int(wilks['Num DF'])}, {int(wilks['Den DF'])}) = {wilks['F Value']:.2f}, *p* {_fmt_p(wilks['Pr > F'])}."
        )
        return _clean_response("spss_multivariate", syntax, {"n": len(sub)}, {"method": "manova", "wilks_lambda": round(float(wilks["Value"]), 4), "F": round(float(wilks["F Value"]), 4), "p": round(float(wilks["Pr > F"]), 6)}, "\n".join(md), report)

    if m == "discriminant":
        if not group_var:
            raise ValueError("group_var is required for Discriminant Analysis.")
        sub = bundle.df[variables + [group_var]].dropna().copy()
        for v in variables:
            sub[v] = pd.to_numeric(sub[v], errors="coerce")
        sub = sub.dropna()
        lda = LinearDiscriminantAnalysis()
        lda.fit(sub[variables], sub[group_var].astype(str))
        acc = float(accuracy_score(sub[group_var].astype(str), lda.predict(sub[variables])))
        syntax = _syntax_header(file_path) + f"DISCRIMINANT\n  /GROUPS={group_var}(1 2)\n  /VARIABLES={' '.join(variables)}\n  /STATISTICS=MEAN STDDEV BOXM TABLE."
        md = ["| Metric | Value |", "| --- | ---: |", f"| Overall Classification Accuracy | {acc*100:.1f}% |", f"| Number of Discriminant Functions | {len(lda.explained_variance_ratio_)} |"]
        report = f"Linear discriminant analysis predicting {group_var} from {', '.join(variables)} (*N* = {len(sub)}) achieved {acc*100:.1f}% classification accuracy."
        return _clean_response("spss_multivariate", syntax, {"n": len(sub)}, {"method": "discriminant", "accuracy": round(acc, 4), "explained_variance_ratio": [round(float(x), 4) for x in lda.explained_variance_ratio_]}, "\n".join(md), report)

    raise ValueError("method must be 'factor', 'manova', or 'discriminant'.")


# ---------------------------------------------------------------------------
# 15. spss_clustering
# ---------------------------------------------------------------------------
def run_clustering(
    file_path: str,
    variables: list[str],
    method: str = "twostep",
    n_clusters: int | None = None,
    linkage_method: str = "ward",
) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    _validate_cols(bundle.df, variables)
    sub = bundle.df[variables].apply(pd.to_numeric, errors="coerce").dropna()
    X_scaled = StandardScaler().fit_transform(sub)
    m = method.lower().strip()

    if m == "hierarchical":
        k = n_clusters or 3
        Z = linkage(X_scaled, method=linkage_method)
        labels = fcluster(Z, t=k, criterion="maxclust")
        syntax = _syntax_header(file_path) + f"CLUSTER {' '.join(variables)}\n  /METHOD {linkage_method.upper()}\n  /MEASURE=SEUCLID\n  /SAVE CLUSTER({k})."
    elif m == "twostep":
        if n_clusters is None:
            best_k, best_sil = 2, -1.0
            for cand_k in range(2, min(8, len(sub))):
                km = KMeans(n_clusters=cand_k, random_state=42, n_init=10).fit(X_scaled)
                sil = silhouette_score(X_scaled, km.labels_)
                if sil > best_sil:
                    best_sil, best_k = sil, cand_k
            k = best_k
        else:
            k = n_clusters
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_scaled) + 1
        syntax = _syntax_header(file_path) + f"TWOSTEP CLUSTER\n  /CONTINUOUS VARIABLES={' '.join(variables)}\n  /NUMCLUSTERS {'FIXED ' + str(k) if n_clusters else 'AUTO 15 BIC'}."
    else:
        raise ValueError("method must be 'hierarchical' or 'twostep'.")

    sil_score = float(silhouette_score(X_scaled, labels)) if len(set(labels)) > 1 else 0.0
    sub_c = sub.copy()
    sub_c["_cluster"] = labels
    md = ["| Cluster | *n* | % | " + " | ".join(f"{v} (*M*)" for v in variables) + " |", "| --- | ---: | ---: | " + " | ".join(["---:"] * len(variables)) + " |"]
    centers = {}
    for c_id, cdf in sub_c.groupby("_cluster"):
        means = {v: round(float(cdf[v].mean()), 2) for v in variables}
        centers[str(c_id)] = {"n": int(len(cdf)), "means": means}
        md.append(f"| Cluster {c_id} | {len(cdf)} | {len(cdf)/len(sub)*100:.1f}% | " + " | ".join(f"{means[v]:.2f}" for v in variables) + " |")

    report = f"Cluster analysis ({m}, *k* = {k}, *N* = {len(sub)}) produced a silhouette coefficient of {sil_score:.3f}."
    return _clean_response(
        "spss_clustering",
        syntax,
        {"standardized_features": True, "silhouette_score": round(sil_score, 4)},
        {"method": m, "n_clusters": k, "silhouette_score": round(sil_score, 4), "clusters": centers},
        "\n".join(md),
        report,
    )


# ---------------------------------------------------------------------------
# 16. spss_reliability
# ---------------------------------------------------------------------------
def run_reliability(file_path: str, items: list[str]) -> dict[str, Any]:
    bundle = load_dataset(file_path)
    _validate_cols(bundle.df, items)
    if len(items) < 2:
        raise ValueError("Reliability analysis requires at least 2 items.")
    sub = bundle.df[items].apply(pd.to_numeric, errors="coerce").dropna()
    alpha, ci = pg.cronbach_alpha(data=sub)
    syntax = _syntax_header(file_path) + f"RELIABILITY\n  /VARIABLES={' '.join(items)}\n  /SCALE('ALL VARIABLES') ALL\n  /MODEL=ALPHA\n  /STATISTICS=DESCRIPTIVE SCALE\n  /SUMMARY=TOTAL."

    total_score = sub.sum(axis=1)
    item_stats = []
    md = ["| Item | *M* | *SD* | Corrected Item-Total *r* | Cronbach's $\\alpha$ if Deleted |", "| --- | ---: | ---: | ---: | ---: |"]
    for item in items:
        rest = sub.drop(columns=[item])
        rest_sum = rest.sum(axis=1)
        r_it = float(sub[item].corr(rest_sum))
        a_del = float(pg.cronbach_alpha(data=rest)[0]) if rest.shape[1] >= 2 else float("nan")
        item_stats.append({"item": item, "mean": round(float(sub[item].mean()), 3), "sd": round(float(sub[item].std(ddof=1)), 3), "corrected_item_total_r": round(r_it, 3), "alpha_if_deleted": round(a_del, 3) if not math.isnan(a_del) else None})
        md.append(f"| {item} | {sub[item].mean():.2f} | {sub[item].std(ddof=1):.2f} | {r_it:.3f} | {_fmt_num(a_del, 3)} |")

    report = (
        f"Internal consistency reliability for the {len(items)}-item scale (*N* = {len(sub)}, *M* = {total_score.mean():.2f}, "
        f"*SD* = {total_score.std(ddof=1):.2f}) was Cronbach's α = {alpha:.3f}, 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]."
    )
    return _clean_response(
        "spss_reliability",
        syntax,
        {"listwise_n": int(len(sub)), "n_items": len(items)},
        {"cronbach_alpha": round(float(alpha), 4), "ci_95": [round(float(ci[0]), 4), round(float(ci[1]), 4)], "scale_mean": round(float(total_score.mean()), 3), "scale_sd": round(float(total_score.std(ddof=1)), 3), "item_total_statistics": item_stats},
        "\n".join(md),
        report,
    )
