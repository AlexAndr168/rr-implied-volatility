# Reading the results

Each row of [summary.csv](summary.csv) represents all 549 calls at a given depth, centre and method. The most direct comparison uses the four rows with `n = 64` and `states = 227`. Those rows compare two rounds of extrapolation with a single 113-step tree at each centre.

| Column | Interpretation |
| --- | --- |
| `n` | Finest extrapolation depth. The matched single tree uses `7n/4 + 1` steps. |
| `states` | Number of terminal payoffs visited per standalone price. |
| `price_rmse` | Root mean square error in the same units as the spot price. |
| `iv_rmse_bp`, `iv_median_abs_bp`, `iv_max_abs_bp` | Root mean square, median absolute and maximum absolute implied volatility errors in basis points. |
| `increasing_pairs` | Adjacent strikes where the call price increases. There are 540 pairs. |
| `nonconvex_triples` | Consecutive strikes where the secant slope decreases. There are 531 triples. |

[one_year_slice.csv](one_year_slice.csv) contains one observation per strike, centre and method for the one-year, 20% volatility case at depth 64. Both error columns are signed. A positive value means that the tree estimate exceeds the benchmark. To reproduce the spread for a method and centre, subtract its minimum `iv_error_bp` from its maximum.

![Comparison of volatility errors across strikes and tree depths](volatility_error.png)
