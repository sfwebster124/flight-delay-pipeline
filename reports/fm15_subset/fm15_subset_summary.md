# FM-15 Subset Summary

## What FM-15 Is
- FM-15 is airport METAR observation data.
- It represents point-in-time airport weather observations rather than daily summaries like SOD or monthly summaries like SOM.
- This analysis uses FM-15 to define a stricter airport subset with higher-confidence airport weather support.

## Retention
- Retained FM-15 airports: 317
- Retained flights in FM-15 airport subset: 6,884,688 out of 7,001,619
- Full dataset weather join rate: 64.31%
- FM-15 airport subset weather join rate: 65.39%

## Dataset Comparison
| dataset                        |    rows |   unique_origin_airports |   unique_destination_airports | date_start          | date_end            |   overall_delay_rate |   weather_join_rate |   non_null_origin_temp_c |   non_null_origin_visibility_m |   non_null_origin_wind_speed_mps |   non_null_origin_precip_mm |   non_null_origin_ceiling_m |   dep_delayed_15_positive_rate |   morning_delay_rate |   evening_delay_rate |   bad_weather_delay_rate |   missing_temp_share |   missing_visibility_share |   missing_precip_share | top_10_origin_airports                           |
|:-------------------------------|--------:|-------------------------:|------------------------------:|:--------------------|:--------------------|---------------------:|--------------------:|-------------------------:|-------------------------------:|---------------------------------:|----------------------------:|----------------------------:|-------------------------------:|---------------------:|---------------------:|-------------------------:|---------------------:|---------------------------:|-----------------------:|:-------------------------------------------------|
| full_main_dataset              | 7001619 |                      352 |                           352 | 2025-01-01 00:00:00 | 2025-12-31 00:00:00 |             0.214497 |            0.643132 |                 0.643132 |                       0.64093  |                         0.640261 |                    0.480408 |                    0.54461  |                       0.214497 |             0.125701 |             0.314994 |                 0.31808  |             0.356868 |                 0.35907    |              0.519592  | ORD, DEN, DFW, ATL, PHX, CLT, LAX, LAS, SEA, MCO |
| current_weather_covered_subset | 6888348 |                      322 |                           349 | 2025-01-01 00:00:00 | 2025-12-31 00:00:00 |             0.21532  |            0.653707 |                 0.653707 |                       0.651469 |                         0.65079  |                    0.488308 |                    0.553566 |                       0.21532  |             0.126226 |             0.316634 |                 0.31808  |             0.346293 |                 0.348531   |              0.511692  | ORD, DEN, DFW, ATL, PHX, CLT, LAX, LAS, SEA, MCO |
| fm15_airport_subset            | 6884688 |                      317 |                           349 | 2025-01-01 00:00:00 | 2025-12-31 00:00:00 |             0.215312 |            0.65387  |                 0.65387  |                       0.651672 |                         0.650987 |                    0.488534 |                    0.553786 |                       0.215312 |             0.126225 |             0.31661  |                 0.318137 |             0.34613  |                 0.348328   |              0.511466  | ORD, DEN, DFW, ATL, PHX, CLT, LAX, LAS, SEA, MCO |
| fm15_strict_row_subset         | 3183425 |                      317 |                           346 | 2025-01-01 00:00:00 | 2025-08-27 00:00:00 |             0.217206 |            1        |                 1        |                       0.999683 |                         0.998728 |                    0.961677 |                    0.992913 |                       0.217206 |             0.121511 |             0.322147 |                 0.333098 |             0        |                 0.00031664 |              0.0383232 | DEN, ATL, DFW, ORD, PHX, CLT, LAX, LAS, SEA, MCO |

## Model Comparison
| dataset             | model                        |   threshold |   accuracy |   precision |   recall |       f1 |   roc_auc |   pr_auc |   train_positive_rate |   test_positive_rate |
|:--------------------|:-----------------------------|------------:|-----------:|------------:|---------:|---------:|----------:|---------:|----------------------:|---------------------:|
| full_main_dataset   | logistic_regression_balanced |         0.4 |   0.535753 |    0.297278 | 0.749506 | 0.425707 |  0.653638 | 0.342784 |              0.21051  |             0.229573 |
| full_main_dataset   | majority_baseline            |       nan   |   0.770427 |    0        | 0        | 0        |  0.5      | 0.229573 |              0.21051  |             0.229573 |
| full_main_dataset   | decision_tree_depth_3        |       nan   |   0.770427 |    0        | 0        | 0        |  0.646269 | 0.315383 |              0.21051  |             0.229573 |
| full_main_dataset   | random_forest_small          |       nan   |   0.770427 |    0        | 0        | 0        |  0.654212 | 0.344982 |              0.21051  |             0.229573 |
| fm15_airport_subset | logistic_regression_balanced |         0.4 |   0.53094  |    0.297318 | 0.748177 | 0.425533 |  0.649737 | 0.343259 |              0.211452 |             0.2322   |
| fm15_airport_subset | majority_baseline            |       nan   |   0.7678   |    0        | 0        | 0        |  0.5      | 0.2322   |              0.211452 |             0.2322   |
| fm15_airport_subset | decision_tree_depth_3        |       nan   |   0.7678   |    0        | 0        | 0        |  0.642573 | 0.316859 |              0.211452 |             0.2322   |
| fm15_airport_subset | random_forest_small          |       nan   |   0.7678   |    0        | 0        | 0        |  0.65126  | 0.341862 |              0.211452 |             0.2322   |

## Balanced Logistic Threshold Sweep (FM-15 Airport Subset)
|   threshold |   precision |   recall |       f1 |   roc_auc |   pr_auc |
|------------:|------------:|---------:|---------:|----------:|---------:|
|         0.1 |    0.232257 | 0.999971 | 0.37696  |  0.649737 | 0.343259 |
|         0.2 |    0.236197 | 0.989865 | 0.381389 |  0.649737 | 0.343259 |
|         0.3 |    0.260863 | 0.905972 | 0.405086 |  0.649737 | 0.343259 |
|         0.4 |    0.297318 | 0.748177 | 0.425533 |  0.649737 | 0.343259 |
|         0.5 |    0.332949 | 0.54743  | 0.414063 |  0.649737 | 0.343259 |

## Balanced Logistic Summary
- Best threshold by F1: 0.40
- ROC-AUC: 0.6497
- PR-AUC: 0.3433

## Improvement vs Previous Logistic Baseline
- No prior baseline file was available for comparison.

## Interpretation
- FM-15 filtering improved usable weather completeness at the airport-subset level.
- Weather variables visible in the FM-15 feature importance ranking: none in top 20.
- Newly more visible weather variables after FM-15 restriction: none clearly newly visible.

## Figures
- [Delay vs hour](figures/fm15_delay_rate_by_hour.png)
- [Delay propagation](figures/fm15_delay_propagation.png)
- [Precipitation buckets](figures/fm15_delay_vs_precipitation_bucket.png)
- [FM-15 airport coverage](figures/fm15_airport_weather_coverage.png)
- [Weather completeness comparison](figures/weather_completeness_comparison.png)
- [Dataset delay comparison](figures/dataset_delay_rate_comparison.png)
- [FM-15 feature importance](figures/fm15_top_feature_importances.png)
- [Full dataset PR curve](figures/full_main_dataset_precision_recall_curve.png)
- [FM-15 subset PR curve](figures/fm15_airport_subset_precision_recall_curve.png)