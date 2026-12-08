# Three hypothesis studies (Steps 7–8)

All tests use **development / training months only** (dispatches before 2026-04-01). Rows from one route / driver are not independent, so pooled p-values are exploratory; we read **effect sizes and cohort gaps**.

| # | Theme | Business explanation | Features (point-in-time at T) |
|---|---|---|---|
| H1 | Route / workload | A crowded route that leaves late leaves less time per stop to reach the promise | `planned_stops`, `dep_delay_min`, `slack_after_delay_min` |
| H2 | Location / physical parcel | Restricted access and poor geocodes cause failed or slow handovers | `building_access_type`, `geo_quality_score`, `typical_access_score`, parcel weight |
| H3 | Dispatch-time environment | High forecast traffic / rain slows the route (only forecasts issued ≤ T) | `fc_traffic_index`, `fc_rain_mm` |

## Test results
| hypothesis | test | statistic | p_value | effect_size | effect_name |
|---|---|---|---|---|---|
| H1 | Chi-square stops_bucket x missed | 311.5 | 3.2e-67 | 0.089 | Cramer's V |
| H1 | ANOVA slack_after_delay x missed | 5188.0 | 0.0e+00 | -0.82 | Cohen's d |
| H2 | Chi-square access_type x missed | 215.7 | 1.6e-45 | 0.074 | Cramer's V |
| H2 | Mann-Whitney geo_quality x missed | 145142854.0 | 7.7e-09 | 0.481 | prob. of superiority |
| H3 | ANOVA fc_traffic x missed | 872.0 | 1.3e-189 | 0.34 | Cohen's d |
| H3 | Chi-square rain_bucket x missed | 358.5 | 2.2e-77 | 0.095 | Cramer's V |

## What the cohorts say
- **H1 (strongest):** miss rate rises with route size and departure delay and falls steeply as slack grows (lowest-slack quintile ≈ 51 % vs ≈ 9 % for the highest). Slack is partly a tier effect (Priority has tight deadlines) — the model keeps both.
- **H2 (small–moderate):** Restricted-access buildings miss ≈ 34 % vs ≈ 24 % for easy access. Geocode quality has a very small effect (probability of superiority 0.48 vs 0.50 = no effect).
- **H3 (moderate):** the top forecast-traffic quartile misses clearly more (Cohen d = 0.34); heavy rain adds to it. Season (monsoon) is a confounder.

## Confounders and cautions
Premium tiers have tighter deadlines; restricted buildings cluster by zone and recipient type; rain and traffic move with season. **Association ≠ causation.** Route incidents were *not* used as a hypothesis feature because every incident happens after departure.

Figures: `reports/figures/hyp1_workload.png`, `hyp2_location.png`, `hyp3_environment.png`.
