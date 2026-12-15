# Freight Rate Prediction

Predicts load rates for November–December 2025 from January–October 2025 data.

## Run

Place the four provided CSV files in `data/` (`train_test.csv`, `validation.csv`,
`validation_predictions_template.csv`, `december_chart_inputs.csv`). Python 3.10+.

```bash
python -m pip install -r requirements.txt
python validate.py   # backtests -> reports/validation_results.csv (a few minutes)
python train.py      # -> validation_predictions.csv and the December inputs
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python eda.py        # report figures
```

## Layout

| Path | Contents |
|---|---|
| `src/features.py` | Cleaning and feature construction |
| `src/models.py` | Baseline, boosted trees and the final robust model |
| `validate.py` | Rolling-origin and unseen-city validation |
| `train.py` | Final fit and predictions |
| `reports/` | Report, figures and backtest results |

## Approach

- **Target:** log rate-per-mile.
- **Model:** Huber regression with time trend and quarter-end ramp, plus boosted trees on the residuals.
- **Validation:** six forward folds, each testing two months; separate unseen-city test.
- **Excluded:** `quote_signal`, which nearly equals the target in some months and is uninformative in Nov–Dec.

Backtest MedAPE: 1.41% (baseline 6.83%). See the report for limitations.
