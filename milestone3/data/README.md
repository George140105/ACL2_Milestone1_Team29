# Data

- `raw/`: the Kaggle dataset "Formula 1 World Championship (1950 - 2024)" by rohanrao, 13 of its 14 tables
  (`lap_times.csv` is left out: no feature uses it). The nine tables shared with Milestone 2 are
  byte-identical to `milestone2/*.csv`. Used to compute pre-race features with the Milestone 1 leakage rules.
- `m1_outputs/`: outputs of the Milestone 1 run: `modeling_table.csv` (one row per driver per race with
  every feature, split and target), `test_predictions.csv`, `model_comparison_all_splits.csv`.
