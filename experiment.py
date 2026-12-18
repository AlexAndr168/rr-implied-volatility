"""Reproduce the synthetic implied-volatility study. Run python experiment.py --plot."""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import exp, fsum, sqrt
from pathlib import Path
from statistics import median

from lattice import Call, black_scholes, implied_volatility, richardson, romberg, tree_price

DEPTHS = (16, 32, 64, 128, 256, 512)
MATURITIES = (0.25, 1.0, 2.0)
VOLATILITIES = (0.10, 0.20, 0.40)
CENTRES = ("forward", "strike")
METHODS = ("plain", "RR1", "RR2", "matched")
RESULTS = Path(__file__).resolve().parent / "results"


def matched_depth(n: int) -> int:
    """A single tree visiting as many terminal states as three RR2 grids."""
    if n < 4 or n % 4:
        raise ValueError("The finest depth must be a positive multiple of four.")
    return n + n // 2 + n // 4 + 1


def state_count(n, method):
    single = 2 * n + 1
    if method == "plain":
        return single
    if method == "RR1":
        return single + 2 * (n // 2) + 1
    if method in ("matched", "RR2"):
        return 2 * matched_depth(n) + 1
    raise ValueError("Unknown pricing method.")


def contracts():
    """Nine flat-volatility slices, each with 61 strikes measured in log s.d."""
    spot, rate, dividend = 100.0, 0.03, 0.01
    for maturity in MATURITIES:
        forward = spot * exp((rate - dividend) * maturity)
        for volatility in VOLATILITIES:
            for index in range(-30, 31):
                x = index / 20
                strike = forward * exp(x * volatility * sqrt(maturity))
                yield Call(spot, strike, maturity, rate, dividend), volatility, x


def estimates(call, volatility, centre):
    # Reuse a depth across rows. The reported cost is for each standalone estimate.
    @lru_cache(maxsize=None)
    def price(n):
        return tree_price(call, volatility, n, centre)

    for n in DEPTHS:
        coarse, medium, fine = price(n // 4), price(n // 2), price(n)
        yield n, "plain", fine
        yield n, "RR1", richardson(medium, fine)
        yield n, "RR2", romberg(coarse, medium, fine)
        yield n, "matched", price(matched_depth(n))


@dataclass(frozen=True)
class Observation:
    x: float
    strike: float
    price: float
    price_error: float
    iv_error_bp: float


def evaluate():
    """Keep the full strike slices so shape checks can be run before aggregation."""
    slices = defaultdict(list)
    for call, volatility, x in contracts():
        exact = black_scholes(call, volatility)
        for centre in CENTRES:
            for n, method, price in estimates(call, volatility, centre):
                # Invalid prices stop the experiment, so no contract disappears silently.
                iv = implied_volatility(call, price)
                key = (n, centre, method, call.maturity, volatility)
                slices[key].append(
                    Observation(x, call.strike, price, price - exact, 1e4 * (iv - volatility))
                )
    return slices


def shape_checks(points):
    """Count increasing prices and decreasing secant slopes on unequal strike gaps."""
    slopes = [
        (right.price - left.price) / (right.strike - left.strike)
        for left, right in zip(points, points[1:])
    ]
    tol = 1e-10
    increasing = sum(slope > tol for slope in slopes)
    nonconvex = sum(b < a - tol for a, b in zip(slopes, slopes[1:]))
    return increasing, nonconvex


def rms(values):
    return sqrt(fsum(x * x for x in values) / len(values))


def summarise(slices):
    rows = []
    for n in DEPTHS:
        for centre in CENTRES:
            for method in METHODS:
                groups = [
                    slices[n, centre, method, maturity, sigma]
                    for maturity in MATURITIES
                    for sigma in VOLATILITIES
                ]
                points = [p for group in groups for p in group]
                price_errors = [p.price_error for p in points]
                errors = [abs(p.iv_error_bp) for p in points]
                checks = [shape_checks(group) for group in groups]
                rows.append({
                    "n": n,
                    "centre": centre,
                    "method": method,
                    "states": state_count(n, method),
                    "contracts": len(points),
                    "price_rmse": rms(price_errors),
                    "iv_rmse_bp": rms(errors),
                    "iv_median_abs_bp": median(errors),
                    "iv_max_abs_bp": max(errors),
                    "increasing_pairs": sum(c[0] for c in checks),
                    "nonconvex_triples": sum(c[1] for c in checks),
                })
    return rows


def sample_slice(slices):
    """Expose every strike in the one-year, 20% slice used in the first panel."""
    rows = []
    for centre in CENTRES:
        for method in METHODS:
            for obs in slices[64, centre, method, 1.0, 0.20]:
                rows.append({
                    "centre": centre,
                    "method": method,
                    "std_log_moneyness": obs.x,
                    "strike": obs.strike,
                    "price": obs.price,
                    "price_error": obs.price_error,
                    "iv_error_bp": obs.iv_error_bp,
                })
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: format(value, ".11g") if isinstance(value, float) else value
                for key, value in row.items()
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Regenerate the figure using Matplotlib.")
    args = parser.parse_args()
    results = evaluate()
    summary = summarise(results)
    sample = sample_slice(results)
    RESULTS.mkdir(exist_ok=True)
    write_csv(RESULTS / "summary.csv", summary)
    write_csv(RESULTS / "one_year_slice.csv", sample)
    print("Depth 64   Centre    Method    States    IV RMSE (bp)   Nonconvex triples")
    for row in summary:
        if row["n"] == 64:
            print(f"           {row['centre']:<9} {row['method']:<9} "
                  f"{row['states']:>5} {row['iv_rmse_bp']:>15.7f} "
                  f"{row['nonconvex_triples']:>13}")
    if args.plot:
        from plot_results import plot
        plot(sample, summary, RESULTS / "volatility_error.png")


if __name__ == "__main__":
    main()
