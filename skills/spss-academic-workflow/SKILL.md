---
name: spss-academic-workflow
description: Translates textual statistical requests into IBM SPSS syntax, runs analyses with assumption checks via dedicated SPSS MCP tools, and produces APA 7th edition tables and reporting.
---

# SPSS Academic Workflow

Use this skill whenever the user asks to perform statistical analysis, translate natural-language commands into SPSS syntax, check statistical assumptions, or generate APA 7th edition tables and results.

If the user supplies an IBM SPSS `.sav` file, also follow the companion `spss-sav-analysis` sub-skill to inspect `.sav` variable metadata and value labels before running analyses.

## Standard 4-Step Pipeline

For every analysis request, execute and present all four stages:

1. **SPSS Syntax Translation**:
   - Translate the user's textual request into valid, reproducible IBM SPSS syntax (`.sps`).
   - Include `GET FILE` / `GET DATA` when a dataset path is provided, followed by the exact SPSS procedure (`FREQUENCIES`, `DESCRIPTIVES`, `CROSSTABS`, `T-TEST`, `ONEWAY`, `CORRELATIONS`, `REGRESSION`, `EXAMINE`, `NPAR TESTS`, `LOGISTIC REGRESSION`, `NOMREG`, `PLUM`, `GLM`, `GENLIN`, `GENLINMIXED`, `MIXED`, `COXREG`, `KM`, `FACTOR`, `DISCRIMINANT`, `CLUSTER`, `TWOSTEP CLUSTER`, `RELIABILITY`).
2. **Run Requested Analysis & Assumption Checks**:
   - Call the matching `spss_*` MCP tool on the dataset.
   - Review the returned `assumptions` block (e.g., Shapiro-Wilk/KS normality, Levene's homogeneity of variance, VIF, Durbin-Watson, Breusch-Pagan, expected cell counts < 5, KMO & Bartlett's test).
   - If a parametric assumption is violated (e.g., Levene's *p* < .05 or Shapiro-Wilk *p* < .05), explicitly note the violation and consult/run the robust or nonparametric alternative (e.g., Welch's test, Games-Howell, or `spss_nonparametric_tests`).
3. **APA 7th Edition Result Table**:
   - Present a clean Markdown table following APA 7th edition conventions (italicized statistical symbols such as *N*, *n*, *M*, *SD*, *Mdn*, *IQR*, *t*, *F*, *r*, *p*, *B*, *SE*, $\beta$, $\chi^2$, $\eta^2$, $\alpha$; *p* values formatted to 3 decimal places without leading zero, or `< .001`).
4. **APA 7th Edition Narrative Reporting**:
   - Provide publication-ready prose summarizing the test used, assumption check outcomes, descriptive statistics, test statistic, degrees of freedom, exact *p* value, confidence intervals, and effect size.

## Available SPSS MCP Tools

| Tool Name | Analysis |
| :--- | :--- |
| `spss_inspect_sav` | Inspect `.sav`/`.csv`/`.xlsx` variable names, labels, value labels, measurement levels |
| `spss_frequencies` | Frequency tables (*n*, %, Valid %, Cumulative %) |
| `spss_descriptives` | Mean, SD, Median, IQR, Min, Max, Skewness, Kurtosis |
| `spss_crosstabs` | Contingency tables with Pearson $\chi^2$, Fisher's exact, Cramér's *V*/Phi |
| `spss_t_test` | Independent, paired, and one-sample *t*-tests (with Levene's & Cohen's *d*) |
| `spss_anova` | One-way ANOVA with Levene's, Welch fallback, $\eta^2$/$\omega^2$, Tukey/Games-Howell |
| `spss_correlations` | Pearson, Spearman, and Kendall correlation matrices |
| `spss_regression` | Multiple linear regression ($R^2$, Adj. $R^2$, $F$, $B$, $SE$, $\beta$, VIF, Durbin-Watson) |
| `spss_normality_outliers` | Shapiro-Wilk / KS normality tests, skewness/kurtosis, IQR & $|Z|>3.29$ outliers |
| `spss_nonparametric_tests` | Mann-Whitney *U*, Wilcoxon signed-rank, Kruskal-Wallis *H* |
| `spss_logistic_regression` | Binary (`LOGISTIC REGRESSION`), multinomial (`NOMREG`), ordinal (`PLUM`) |
| `spss_glm` | Univariate `GLM` (Type III SS), `GENLIN`, and `GENLINMIXED` (GEE) |
| `spss_mixed_models` | Linear Mixed-Effects Models (`MIXED`, REML, ICC, random intercepts/slopes) |
| `spss_survival_analysis` | Kaplan-Meier (`KM` + log-rank) and Cox regression (`COXREG`, HR, 95% CI) |
| `spss_multivariate` | Factor Analysis (`FACTOR`, KMO/Bartlett), `MANOVA`, Discriminant (`DISCRIMINANT`) |
| `spss_clustering` | Hierarchical (`CLUSTER`) and Two-step (`TWOSTEP CLUSTER`) clustering |
| `spss_reliability` | Internal consistency (Cronbach's $\alpha$, 95% CI, item-total statistics) |
