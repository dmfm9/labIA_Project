# Step A: Class rates by feature bin

- Split: `train`, rows analyzed: 1,000,003
- Overall rates: on_time 78.54%, moderate_delay 14.28%, severe_delay 7.17%
- Categories with fewer than 500 flights are grouped into `OTHER`; continuous variables are divided into up to 10 quantile-based bins.

## Feature ranking (sorted by information about the target)

| feature | n_bins | info_ratio_pct | cramers_v | spread_severe_pp | spread_on_time_pp | drift_severe_pp | drift_on_time_pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arr_hour | 24 | 2.186 | 0.118 | 2.665 | 6.821 | 0.352 | 0.980 |
| dep_hour | 24 | 2.120 | 0.116 | 2.617 | 6.645 | 0.429 | 0.984 |
| Reporting_Airline | 17 | 1.164 | 0.090 | 2.195 | 4.518 | 1.162 | 2.624 |
| Origin | 165 | 0.782 | 0.072 | 1.766 | 3.600 | 1.322 | 3.052 |
| Dest | 163 | 0.645 | 0.065 | 1.589 | 3.289 | 1.326 | 2.916 |
| month | 12 | 0.436 | 0.053 | 1.442 | 2.933 | 0.871 | 2.212 |
| Distance | 10 | 0.219 | 0.038 | 0.863 | 2.143 | 0.435 | 1.053 |
| day_of_week | 7 | 0.189 | 0.035 | 0.840 | 1.986 | 0.889 | 1.697 |
| CRSElapsedTime | 10 | 0.168 | 0.033 | 0.848 | 1.805 | 0.382 | 1.061 |

## How to interpret the metrics

- `info_ratio_pct`: percentage of target uncertainty explained by the feature (mutual information / entropy). It is not directly comparable across features with many bins (Origin, Dest), as it tends to be inflated.
- `cramers_v`: association measure ranging from 0 to 1.
- `spread_*_pp`: how much the rate varies across bins (standard deviation, in percentage points).
- `drift_*_pp`: mean rate difference between the two periods being compared. High values relative to `spread` indicate an unstable pattern.
- In `rates_by_bin.csv`, `lift_*` > 1 means that the class is more frequent in that bin than in the overall average.
