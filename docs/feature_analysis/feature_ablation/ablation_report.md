# Step C: Ablation Study (LightGBM)

- **Baseline Macro-F1 (All features):** `0.4085`
- **Training Rows:** `1,000,003` | **Validation Rows:** `1,738,087`

## Results by Group

| group             |   macro_f1_without_group |   drop_when_removed |   macro_f1_only_group |   baseline_f1 |
|:------------------|-------------------------:|--------------------:|----------------------:|--------------:|
| month             |                 0.391543 |         0.0169297   |              0.216698 |      0.408472 |
| airline           |                 0.402375 |         0.00609764  |              0.31966  |      0.408472 |
| day_of_week       |                 0.403034 |         0.00543821  |              0.292335 |      0.408472 |
| origin            |                 0.406412 |         0.00206036  |              0.313179 |      0.408472 |
| distance_duration |                 0.407506 |         0.000966195 |              0.298292 |      0.408472 |
| arrival           |                 0.407744 |         0.000728341 |              0.351164 |      0.408472 |
| dest              |                 0.408099 |         0.000373195 |              0.301936 |      0.408472 |
| departure         |                 0.408622 |        -0.00014983  |              0.343451 |      0.408472 |

## Conclusions
- Groups with the highest `drop_when_removed` are the most critical to the model.
- Groups with a high isolated `macro_f1` demonstrate strong individual predictive power.
