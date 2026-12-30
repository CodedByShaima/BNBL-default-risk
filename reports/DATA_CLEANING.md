# Data cleaning

| Issue | Found | Action in the model |
|---|---|---|
| Exact duplicates | 100 rows | Removed |
| Missing values | 7 columns, 2.95% to 4% | Median (numbers) or mode (categories), fitted on training data |
| Inconsistent labels | 3 columns | Standardized |
| Age outside 18-80 | 30 rows | Set to missing, then imputed |
| Income zero or negative | 20 rows | Set to missing, then imputed |
| Credit score outside 300-850 | 30 rows | Set to missing, then imputed |
| Active loans below 0 or above 10 | 20 rows | Set to missing, then imputed |
| Negative debt | 20 rows | Set to missing, then imputed |
| High income, debt and transaction values | Extreme values | Kept |

Counts are from the raw data, before removing duplicates. Valid ranges are the team's assumptions.
