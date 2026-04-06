# Data

## Included Files

### Question and Resolution Files
| File | Rows | Description |
|------|------|-------------|
| questions_binary.csv | 438 | Economy-business questions (≥10 comments, resolved) |
| resolutions_binary.csv | 412 | YES/NO resolutions with resolved_at dates |
| questions_geopolitics.csv | 425 | Geopolitics questions |
| resolutions_geopolitics.csv | 411 | YES/NO resolutions |

### Feature Files (data/features/)
| File | Rows | Description |
|------|------|-------------|
| features_economy.csv | 4,944 | 17 engineered features, economy-business modeled comments |
| features_geopolitics.csv | 6,186 | 17 engineered features, geopolitics modeled comments |

### Result Files (data/results/)
| File | Description |
|------|-------------|
| model_results_economy.csv | M1-M5 AUCs with confidence intervals |
| delong_results_economy.csv | DeLong test statistics |
| robustness_economy.csv | AUCs across 4 temporal cutoffs |
| author_profiles_economy.csv | Prolific author linguistic profiles |
| model_results_geopolitics.csv | Geopolitics model results |
| author_profiles_geopolitics.csv | Geopolitics author profiles |

## Not Included (Too Large or Sensitive)
- Raw comment files (~20K rows each): reproducible by running Phase 3 scripts
- Stance cache JSON files (50MB+): reproducible by running Phase 4 scripts
- Manual annotation files: contain personal annotations
- `.env`: add your own Metaculus token and Anthropic API key
