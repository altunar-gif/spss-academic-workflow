# SPSS Academic Workflow (Antigravity Plugin)

An Antigravity plugin that translates natural-language statistical requests into **IBM SPSS syntax**, runs analyses with **assumption checks** on `.sav`, `.csv`, and `.xlsx` datasets via a local Python MCP server, and produces **APA 7th edition** tables and narrative reporting.

## Included Skills

- `spss-academic-workflow`: Translates textual commands into SPSS syntax, executes the appropriate `spss_*` MCP tool, checks statistical assumptions, and formats APA 7th edition tables and prose.
- `spss-sav-analysis`: Companion sub-skill for inspecting `.sav` metadata (variable labels, value labels, measurement levels, missing counts) before running analyses.

## MCP Tools (17)

| Tool | Description |
| :--- | :--- |
| `spss_inspect_sav` | Inspect `.sav`/`.csv`/`.xlsx` variable names, labels, value labels, measurement levels |
| `spss_frequencies` | Frequency tables (*n*, %, valid %, cumulative %) |
| `spss_descriptives` | Mean, SD, Median, IQR, Min, Max, Skewness, Kurtosis |
| `spss_crosstabs` | Contingency tables with Pearson $\chi^2$, Fisher's exact, Cramér's *V*/Phi |
| `spss_t_test` | Independent, paired, and one-sample *t*-tests (Levene's, Welch, Cohen's *d*) |
| `spss_anova` | One-way ANOVA with Levene's, Welch fallback, $\eta^2$/$\omega^2$, Tukey/Games-Howell |
| `spss_correlations` | Pearson, Spearman, and Kendall correlation matrices |
| `spss_regression` | Multiple linear regression ($R^2$, Adj. $R^2$, $F$, $B$, $SE$, $\beta$, VIF, Durbin-Watson) |
| `spss_normality_outliers` | Shapiro-Wilk / Lilliefors KS normality, skewness/kurtosis, IQR & $|Z| > 3.29$ outliers |
| `spss_nonparametric_tests` | Mann-Whitney *U*, Wilcoxon signed-rank, Kruskal-Wallis *H* |
| `spss_logistic_regression` | Binary, multinomial (`NOMREG`), and ordinal (`PLUM`) logistic regression |
| `spss_glm` | Univariate `GLM` (Type III SS), `GENLIN`, and `GENLINMIXED` (GEE) |
| `spss_mixed_models` | Linear Mixed-Effects Models (`MIXED`, REML, ICC, random intercepts/slopes) |
| `spss_survival_analysis` | Kaplan-Meier (`KM` + log-rank) and Cox regression (`COXREG`, HR, 95% CI) |
| `spss_multivariate` | Factor Analysis (`FACTOR`, KMO/Bartlett), `MANOVA`, Discriminant Analysis |
| `spss_clustering` | Hierarchical (`CLUSTER`) and Two-step (`TWOSTEP CLUSTER`) |
| `spss_reliability` | Cronbach's $\alpha$, 95% CI, and item-total statistics |

## Installation

1. Clone or copy this folder into `~/.gemini/config/plugins/spss-academic-workflow/`.
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Update the `args` path in `mcp_config.json` to point to your local `server.py` path.
4. Restart or reload Antigravity plugins/MCP servers.
