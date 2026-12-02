---
name: spss-sav-analysis
description: Sub-skill for inspecting IBM SPSS .sav files (variable labels, value labels, measurement levels, missing data) and running the full SPSS syntax, assumption-checking, and APA 7th reporting workflow on them.
---

# SPSS `.sav` File Analysis Sub-Skill

Use this sub-skill whenever the user provides or references a `.sav` file for statistical analysis.

## Workflow for `.sav` Files

1. **Inspect `.sav` Metadata First**:
   - Call `spss_inspect_sav(file_path=...)` before running any statistical test.
   - Review `variables` (exact column names, SPSS variable labels, measurement levels `nominal`/`ordinal`/`scale`, missing counts, and `value_labels`).
2. **Map User Terms to `.sav` Variable Names**:
   - Users often refer to variables by their SPSS variable label (e.g., "Job Satisfaction") rather than the short variable name (e.g., `Q12_sat`). Map the user's description to the exact `.sav` variable name(s).
   - If the user asks to analyze a multi-item scale (e.g., `item1`–`item5`), check reliability first using `spss_reliability` if appropriate.
3. **Run the Full Academic Pipeline**:
   - Follow the `spss-academic-workflow` 4-step pipeline on the `.sav` file:
     1. Generate `GET FILE='<path>'.` + SPSS procedure syntax.
     2. Run the requested `spss_*` MCP tool(s) directly on the `.sav` path.
     3. Report assumption checks and any violated assumptions.
     4. Present APA 7th edition tables (using SPSS value labels where applicable) and narrative reporting.
