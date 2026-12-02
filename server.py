"""MCP server exposing 16 SPSS-equivalent academic statistical tools plus .sav metadata inspection."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer

import spss_engine as eng

mcp = MCPServer("spss-academic-tools")


def _dump(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str)


@mcp.tool()
def spss_inspect_sav(file_path: str, n_preview: int = 5) -> str:
    """Inspect a .sav (or .csv/.xlsx) dataset: variable names, labels, value labels, measurement levels, missing counts, and sample rows."""
    return _dump(eng.inspect_sav(file_path=file_path, n_preview=n_preview))


@mcp.tool()
def spss_frequencies(file_path: str, variables: list[str], sort_by_freq: bool = False) -> str:
    """Compute SPSS-style frequency tables (n, %, valid %, cumulative %) with value labels and APA reporting."""
    return _dump(eng.run_frequencies(file_path=file_path, variables=variables, sort_by_freq=sort_by_freq))


@mcp.tool()
def spss_descriptives(file_path: str, variables: list[str]) -> str:
    """Compute descriptive statistics (N, Mean, SD, Median, IQR, Min, Max, Skewness, Kurtosis) with SPSS syntax and APA table."""
    return _dump(eng.run_descriptives(file_path=file_path, variables=variables))


@mcp.tool()
def spss_crosstabs(file_path: str, row_var: str, col_var: str) -> str:
    """Compute contingency table with Pearson Chi-Square, Fisher's exact test (2x2), Cramér's V/Phi, and expected-count assumption check."""
    return _dump(eng.run_crosstabs(file_path=file_path, row_var=row_var, col_var=col_var))


@mcp.tool()
def spss_t_test(
    file_path: str,
    test_type: str,
    test_var: str,
    group_var: str | None = None,
    group1: str | None = None,
    group2: str | None = None,
    pair_var: str | None = None,
    test_value: float = 0.0,
) -> str:
    """Run independent, paired, or one-sample t-test with Levene's test, Shapiro-Wilk normality check, Cohen's d, 95% CI, and APA report."""
    return _dump(
        eng.run_t_test(
            file_path=file_path,
            test_type=test_type,
            test_var=test_var,
            group_var=group_var,
            group1=group1,
            group2=group2,
            pair_var=pair_var,
            test_value=test_value,
        )
    )


@mcp.tool()
def spss_anova(file_path: str, dv: str, factor: str, post_hoc: str = "tukey") -> str:
    """Run One-Way ANOVA with Levene's homogeneity test, Welch's ANOVA fallback, Tukey HSD/Games-Howell post-hoc, eta-squared, and APA report."""
    return _dump(eng.run_anova(file_path=file_path, dv=dv, factor=factor, post_hoc=post_hoc))


@mcp.tool()
def spss_correlations(file_path: str, variables: list[str], method: str = "pearson") -> str:
    """Compute Pearson, Spearman, or Kendall correlation matrix with p-values, normality checks, and APA correlation table."""
    return _dump(eng.run_correlations(file_path=file_path, variables=variables, method=method))


@mcp.tool()
def spss_regression(file_path: str, dv: str, predictors: list[str]) -> str:
    """Run OLS linear regression with R2, Adj R2, F, B, SE, standardized beta, 95% CI, VIF, Durbin-Watson, Breusch-Pagan, and APA table."""
    return _dump(eng.run_regression(file_path=file_path, dv=dv, predictors=predictors))


@mcp.tool()
def spss_normality_outliers(file_path: str, variables: list[str], group_var: str | None = None) -> str:
    """Run Shapiro-Wilk / Kolmogorov-Smirnov normality tests, skewness, kurtosis, and IQR / |Z|>3.29 outlier detection."""
    return _dump(eng.run_normality_outliers(file_path=file_path, variables=variables, group_var=group_var))


@mcp.tool()
def spss_nonparametric_tests(
    file_path: str,
    test_type: str,
    test_var: str,
    group_var: str | None = None,
    pair_var: str | None = None,
) -> str:
    """Run Mann-Whitney U, Wilcoxon signed-rank, or Kruskal-Wallis H test with medians, IQRs, effect sizes, and APA report."""
    return _dump(
        eng.run_nonparametric(
            file_path=file_path,
            test_type=test_type,
            test_var=test_var,
            group_var=group_var,
            pair_var=pair_var,
        )
    )


@mcp.tool()
def spss_logistic_regression(
    file_path: str,
    dv: str,
    predictors: list[str],
    model_type: str = "binary",
) -> str:
    """Run binary, multinomial (NOMREG), or ordinal (PLUM) logistic regression with Odds Ratios, 95% CI, pseudo-R2, and APA table."""
    return _dump(eng.run_logistic_regression(file_path=file_path, dv=dv, predictors=predictors, model_type=model_type))


@mcp.tool()
def spss_glm(
    file_path: str,
    dv: str,
    predictors: list[str],
    mode: str = "genlin",
    family: str = "gaussian",
    categorical_vars: list[str] | None = None,
    subject_var: str | None = None,
) -> str:
    """Run Generalized Linear Models: Univariate GLM (Type III SS), GENLIN (Gaussian/Binomial/Poisson/Gamma/NB), or GENLINMIXED (GEE)."""
    return _dump(
        eng.run_glm(
            file_path=file_path,
            dv=dv,
            predictors=predictors,
            mode=mode,
            family=family,
            categorical_vars=categorical_vars,
            subject_var=subject_var,
        )
    )


@mcp.tool()
def spss_mixed_models(
    file_path: str,
    dv: str,
    fixed_effects: list[str],
    subject_var: str,
    random_slope_var: str | None = None,
    categorical_vars: list[str] | None = None,
) -> str:
    """Run Linear Mixed-Effects Model (MIXED, REML) with random intercepts/slopes, ICC, AIC/BIC, fixed effects, and APA report."""
    return _dump(
        eng.run_mixed_models(
            file_path=file_path,
            dv=dv,
            fixed_effects=fixed_effects,
            subject_var=subject_var,
            random_slope_var=random_slope_var,
            categorical_vars=categorical_vars,
        )
    )


@mcp.tool()
def spss_survival_analysis(
    file_path: str,
    time_var: str,
    event_var: str,
    method: str = "kaplan_meier",
    group_var: str | None = None,
    covariates: list[str] | None = None,
) -> str:
    """Run Survival Analysis: Kaplan-Meier (with log-rank test) or Cox proportional hazards regression (HR, 95% CI, concordance)."""
    return _dump(
        eng.run_survival_analysis(
            file_path=file_path,
            time_var=time_var,
            event_var=event_var,
            method=method,
            group_var=group_var,
            covariates=covariates,
        )
    )


@mcp.tool()
def spss_multivariate(
    file_path: str,
    method: str,
    variables: list[str],
    group_var: str | None = None,
    n_factors: int | None = None,
    rotation: str = "varimax",
) -> str:
    """Run Multivariate Analysis: Factor Analysis (KMO, Bartlett, loadings), MANOVA (Pillai/Wilks), or Discriminant Analysis (LDA)."""
    return _dump(
        eng.run_multivariate(
            file_path=file_path,
            method=method,
            variables=variables,
            group_var=group_var,
            n_factors=n_factors,
            rotation=rotation,
        )
    )


@mcp.tool()
def spss_clustering(
    file_path: str,
    variables: list[str],
    method: str = "twostep",
    n_clusters: int | None = None,
    linkage_method: str = "ward",
) -> str:
    """Run Clustering: Hierarchical (Ward/complete/average) or Two-step (auto-k silhouette/K-Means) with cluster profiles and silhouette score."""
    return _dump(
        eng.run_clustering(
            file_path=file_path,
            variables=variables,
            method=method,
            n_clusters=n_clusters,
            linkage_method=linkage_method,
        )
    )


@mcp.tool()
def spss_reliability(file_path: str, items: list[str]) -> str:
    """Run Reliability Analysis: Cronbach's alpha, 95% CI, scale mean/SD, and item-total statistics (alpha if item deleted)."""
    return _dump(eng.run_reliability(file_path=file_path, items=items))


if __name__ == "__main__":
    mcp.run()
