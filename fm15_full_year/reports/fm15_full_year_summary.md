# FM-15 Full-Year Summary

## Dataset Construction
- Flight data covers August 1, 2024 through August 31, 2025 using official BTS data.
- Weather data reuses the local 2025 processed weather plus newly downloaded 2024 NOAA hourly data.
- Weather was filtered to FM-15 only before the final modeling rebuild.

## Coverage
- Full-year modeling rows: 7,663,611
- Strict FM-15 rows: 7,379,326
- Full-year weather join rate: 96.96%
- Strict FM-15 weather join rate: 100.00%
- Strict subset date range: 2024-08-01 00:00:00 through 2025-08-27 00:00:00

## Validation Summary
| dataset             |    rows |   origin_airports |   dest_airports | date_start          | date_end            |   weather_join_rate |   delay_rate |   missing_temp_share |   missing_visibility_share |   missing_wind_share |   missing_precip_share |   missing_ceiling_share |   class_balance | top_10_airports                                  |
|:--------------------|--------:|------------------:|----------------:|:--------------------|:--------------------|--------------------:|-------------:|---------------------:|---------------------------:|---------------------:|-----------------------:|------------------------:|----------------:|:-------------------------------------------------|
| full_year_modeling  | 7663611 |               353 |             353 | 2024-08-01 00:00:00 | 2025-08-31 00:00:00 |            0.969599 |     0.201739 |            0.0304012 |                  0.0307067 |            0.0318359 |              0.0890412 |               0.0356353 |        0.201739 | ATL, DFW, DEN, ORD, CLT, PHX, LAX, LAS, SEA, MCO |
| fm15_airport_subset | 7536443 |               316 |             350 | 2024-08-01 00:00:00 | 2025-08-31 00:00:00 |            0.98596  |     0.202423 |            0.0140404 |                  0.0143511 |            0.0154994 |              0.0736699 |               0.0193628 |        0.202423 | ATL, DFW, DEN, ORD, CLT, PHX, LAX, LAS, SEA, MCO |
| strict_fm15_rows    | 7379326 |               316 |             350 | 2024-08-01 00:00:00 | 2025-08-27 00:00:00 |            1        |     0.202933 |            0         |                  0         |            0         |              0         |               0         |        0.202933 | ATL, DEN, DFW, ORD, CLT, PHX, LAX, LAS, SEA, MCO |

## Baseline Models
| model                 |   accuracy |   precision |     recall |        f1 |   train_positive_rate |   test_positive_rate |
|:----------------------|-----------:|------------:|-----------:|----------:|----------------------:|---------------------:|
| logistic_regression   |   0.738113 |    0.673529 | 0.0115894  | 0.0227866 |               0.18472 |              0.26346 |
| random_forest_small   |   0.73766  |    0.699052 | 0.00746476 | 0.0147718 |               0.18472 |              0.26346 |
| majority_baseline     |   0.73654  |    0        | 0          | 0         |               0.18472 |              0.26346 |
| decision_tree_depth_3 |   0.73654  |    0        | 0          | 0         |               0.18472 |              0.26346 |

## Findings
- Best strict FM-15 baseline model: `logistic_regression`.
- Strict subset delay rate: 20.29%.
- Strict subset top airports: ATL, DEN, DFW, ORD, CLT, PHX, LAX, LAS, SEA, MCO.

## Figures
- `reports/figures/delay_rate_by_hour.png`
- `reports/figures/delay_propagation.png`
- `reports/figures/delay_vs_precipitation_bucket.png`
- `reports/figures/weather_completeness_comparison.png`
- `reports/figures/top_feature_importances.png`