# Step D: Candidate New Feature Evaluation

- **Baseline Macro-F1 (Current Features, Excluding Redundancies):** `0.4047`
- **Training Rows:** `1,000,003` | **Validation Rows:** `1,738,087`
- **Approval Criterion (Quality Gate):** Improvement greater than `+0.005`

## Results by Candidate Feature Group

| candidate_group            |   macro_f1 |   diff_vs_baseline | approved_gain   |
|:---------------------------|-----------:|-------------------:|:----------------|
| scheduled_speed            |   0.405291 |        0.00063518  | False           |
| historical_target_encoding |   0.40456  |       -9.57118e-05 | False           |
| all_candidates_combined    |   0.3954   |       -0.0092561   | False           |
| route_combined             |   0.394926 |       -0.00973062  | False           |

## Technical Conclusions
- This study evaluates whether introducing new sources of predictive signal (such as historical rates and routes) can improve upon the current predictive performance ceiling.
- Feature groups achieving `approved_gain: True` represent viable candidates for future pipeline enhancements in `src/`.
