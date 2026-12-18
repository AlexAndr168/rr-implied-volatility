"""Independent small-tree recursion, numerical regression and domain checks."""

import math
import unittest

from experiment import Observation, contracts, matched_depth, shape_checks, state_count
from lattice import Call, black_scholes, implied_volatility, richardson, romberg, tree_price


def backward_price(call, sigma, n, centre):
    """Build the three branches explicitly, without the terminal mass recurrence."""
    dt = call.maturity / (2 * n)
    drift = call.rate - call.dividend
    if centre == "strike":
        drift = math.log(call.strike / call.spot) / call.maturity
    u = math.exp(drift * dt + sigma * math.sqrt(dt))
    d = math.exp(drift * dt - sigma * math.sqrt(dt))
    p = (math.exp((call.rate - call.dividend) * dt) - d) / (u - d)
    values = [
        max(call.spot * u**k * d**(2 * n - k) - call.strike, 0.0)
        for k in range(2 * n + 1)
    ]
    discount = math.exp(-2 * call.rate * dt)
    for _ in range(n):
        values = [
            discount * ((1 - p)**2 * a + 2 * p * (1 - p) * b + p**2 * c)
            for a, b, c in zip(values, values[1:], values[2:])
        ]
    return values[0]


class TreeTests(unittest.TestCase):
    def test_original_zero_rate_example(self):
        call = Call(100, 100, 1)
        self.assertAlmostEqual(black_scholes(call, 0.20), 7.9655674554, places=9)
        for anchor in ("strike", "forward"):
            a = tree_price(call, 0.2, 16, anchor)
            b = tree_price(call, 0.2, 32, anchor)
            self.assertAlmostEqual(a, 7.9035893667, places=9)
            self.assertAlmostEqual(b, 7.9345141180, places=9)
            self.assertAlmostEqual(richardson(a, b), 7.9654388692, places=9)

    def test_backward_induction(self):
        cases = [Call(100, 105, 1, 0.03, 0.01), Call(94, 90, 0.25, -0.01, 0.015)]
        for call in cases:
            for centre in ("forward", "strike"):
                for n in (1, 4, 13, 64):
                    with self.subTest(call=call, centre=centre, n=n):
                        self.assertAlmostEqual(
                            tree_price(call, 0.27, n, centre),
                            backward_price(call, 0.27, n, centre), delta=3e-11
                        )

    def test_cancellation(self):
        def expansion(n):
            return 5 + 0.75 / n - 0.25 / n**2

        self.assertEqual(romberg(expansion(8), expansion(16), expansion(32)), 5)

    def test_volatility_round_trip(self):
        self.assertEqual(sum(1 for _ in contracts()), 549)
        for call, sigma, _ in contracts():
            value = black_scholes(call, sigma)
            self.assertAlmostEqual(implied_volatility(call, value), sigma, delta=3e-13)
        call = Call(100, 100, 0.75, 0.025)
        self.assertAlmostEqual(implied_volatility(call, black_scholes(call, 1.4)), 1.4)

    def test_reject_invalid_prices_and_grids(self):
        call = Call(120, 100, 1)
        self.assertEqual(implied_volatility(call, 20), 0.0)
        for price in (19.99, 120, float("nan")):
            with self.assertRaises(ValueError):
                implied_volatility(call, price)
        with self.assertRaises(ValueError):
            tree_price(call, 0.01, 1, "strike")
        for n in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                tree_price(call, 0.2, n, "forward")
        with self.assertRaises(ValueError):
            Call(100, 0, 1)

    def test_matched_work(self):
        self.assertEqual(matched_depth(64), 113)
        self.assertEqual(state_count(64, "matched"), 227)
        for n in (16, 64, 512):
            total = sum(2 * depth + 1 for depth in (n, n // 2, n // 4))
            self.assertEqual(2 * matched_depth(n) + 1, total)

    def test_shape_diagnostics_use_strike_spacing(self):
        def sample(prices):
            return [Observation(0, k, p, 0, 0) for k, p in zip([1, 2, 5], prices)]

        self.assertEqual(shape_checks(sample([5, 4, 2])), (0, 0))
        self.assertEqual(shape_checks(sample([5, 4.5, 2])), (0, 1))
        self.assertEqual(shape_checks(sample([5, 4, 4.5])), (1, 0))

    def test_alignment_across_refinements(self):
        # This strike makes the unadjusted lattice phase alternate on refinement.
        call = Call(100, 100 * math.exp(0.2 * math.sqrt(2) / 5), 1)
        exact = black_scholes(call, 0.2)
        raw = [tree_price(call, 0.2, n, "forward") for n in (2048, 4096)]
        self.assertGreater(abs(richardson(*raw) - exact), abs(raw[-1] - exact))
        prices = [tree_price(call, 0.2, n, "strike") for n in (16, 32, 64, 128)]
        errors = [abs(romberg(*prices[i:i+3]) - exact) for i in (0, 1)]
        self.assertGreater(errors[0] / errors[1], 7)
        self.assertLess(errors[0] / errors[1], 9)


if __name__ == "__main__":
    unittest.main()
