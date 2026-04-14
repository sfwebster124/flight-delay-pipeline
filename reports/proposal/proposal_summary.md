# Proposal EDA and Baseline Models

## 1. Delay Rate vs Hour of Day
![Delay Rate vs Hour of Day](reports/proposal/figures/delay_rate_vs_hour_of_day.png)

Interpretation: delay rate builds through the day. Morning (5-11) = 12.20%, afternoon (12-17) = 25.82%, evening (18-23) = 32.45%.
Morning to evening increase: 166.1%.

## 2. Delay Propagation
![Delay Propagation](reports/proposal/figures/delay_probability_vs_previous_hour_origin_delay.png)

Interpretation: delays cascade. Delay rate is 14.69% when the prior-hour airport delay is low (<=15 min) versus 44.39% when it is high (>30 min).

## 3. Weather Impact
![Weather Impact](reports/proposal/figures/delay_rate_vs_precipitation_bucket.png)

Interpretation: precipitation matters. Delay rate rises from 20.25% in dry conditions to 30.04% when precipitation is present, a change of 9.79 percentage points.

## 4. Summary Table
| metric                     | value   |
|:---------------------------|:--------|
| Overall delay rate         | 20.65%  |
| Airline WN                 | 25.40%  |
| Airline OH                 | 24.65%  |
| Airline F9                 | 24.18%  |
| Airline AA                 | 23.81%  |
| Airline G4                 | 21.38%  |
| Airport CKB                | 50.73%  |
| Airport HGR                | 49.68%  |
| Airport HTS                | 44.44%  |
| Airport USA                | 44.08%  |
| Airport DHN                | 40.38%  |
| Morning delay rate (5-11)  | 12.20%  |
| Evening delay rate (18-23) | 32.45%  |
| Good weather delay rate    | 20.25%  |
| Bad weather delay rate     | 30.04%  |

## 5. Baseline Models
Class balance: train positive rate = 20.44%, test positive rate = 21.92%.

| model                 |   accuracy |   precision |    recall |        f1 |
|:----------------------|-----------:|------------:|----------:|----------:|
| decision_tree_depth_3 |   0.786693 |    0.55153  | 0.143087  | 0.227224  |
| logistic_regression   |   0.785247 |    0.604614 | 0.0581901 | 0.106163  |
| random_forest_small   |   0.785707 |    0.664862 | 0.0448365 | 0.0840078 |
| majority_baseline     |   0.780833 |    0        | 0         | 0         |

## 6. Feature Importance
Best model: `decision_tree_depth_3`.

![Feature Importance](reports/proposal/figures/top_10_feature_importances.png)

Interpretation: the top features show a mix of schedule timing, congestion/propagation, and weather.

## 7. Insight Block
- Biggest driver of delays: delay risk rises sharply through the day, with evening delay rate 166.1% higher than morning.
- Most surprising finding: when the previous hour at an origin airport is already running hot, delay rate jumps from 14.69% to 44.39%.
- Strongest predictor: `prev_hour_origin_avg_delay` in the best baseline model (`decision_tree_depth_3`).