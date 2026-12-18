"""Numerical experiments with European calls on recombining trinomial trees."""

from dataclasses import dataclass
from math import erfc, exp, expm1, fsum, isfinite, log, sqrt


@dataclass(frozen=True)
class Call:
    """Annualised parameters, with continuous rates and maturity in years."""

    spot: float
    strike: float
    maturity: float
    rate: float = 0.0
    dividend: float = 0.0

    def __post_init__(self):
        inputs = (self.spot, self.strike, self.maturity, self.rate, self.dividend)
        if not all(isfinite(value) for value in inputs):
            raise ValueError("All contract inputs must be finite.")
        if min(self.spot, self.strike, self.maturity) <= 0:
            raise ValueError("Spot, strike and maturity must be positive.")

    @property
    def forward(self):
        return self.spot * exp((self.rate - self.dividend) * self.maturity)

    @property
    def discount(self):
        return exp(-self.rate * self.maturity)


def black_scholes(call: Call, volatility: float) -> float:
    """Closed-form call value used as the independent price benchmark."""
    if not isfinite(volatility) or volatility < 0:
        raise ValueError("Volatility must be finite and non-negative.")
    forward = call.forward
    width = volatility * sqrt(call.maturity)
    if width == 0:
        return call.discount * max(forward - call.strike, 0.0)
    d1 = log(forward / call.strike) / width + width / 2
    d2 = d1 - width
    return 0.5 * call.discount * (
        forward * erfc(-d1 / sqrt(2)) - call.strike * erfc(-d2 / sqrt(2))
    )


def implied_volatility(call: Call, price: float) -> float:
    """Invert a synthetic call price by bisection. Reject invalid extrapolates."""
    lower = black_scholes(call, 0.0)
    upper = call.discount * call.forward
    if not isfinite(price) or price < lower or price >= upper:
        raise ValueError("Price lies outside the finite-volatility call bounds.")
    if price == lower:
        return 0.0
    low, high = 0.0, 0.5
    while black_scholes(call, high) < price:
        high *= 2
        if not isfinite(high):
            raise ArithmeticError("Unable to bracket implied volatility.")
    for _ in range(64):
        mid = (low + high) / 2
        if mid == low or mid == high:
            return mid
        if black_scholes(call, mid) < price:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def _relative_masses(trials: int, up: float) -> list[float]:
    """Generate binomial weights from the mode to avoid tiny starting masses."""
    mode = int((trials + 1) * up)
    weights = [0.0] * (trials + 1)
    weights[mode] = 1.0
    odds = up / (1 - up)
    for k in range(mode, trials):
        weights[k + 1] = weights[k] * (trials - k) / (k + 1) * odds
    for k in range(mode, 0, -1):
        weights[k - 1] = weights[k] * k / (trials - k + 1) / odds
    return weights


def tree_price(call: Call, volatility: float, steps: int, centre: str) -> float:
    """Sum terminal payoffs on a forward- or strike-centred paired-step tree."""
    if type(steps) is not int or steps < 1:
        raise ValueError("The number of steps must be a positive integer.")
    if centre not in ("forward", "strike"):
        raise ValueError("Choose 'forward' or 'strike' for the centre.")
    if not isfinite(volatility) or volatility <= 0:
        raise ValueError("A non-degenerate tree needs positive finite volatility.")

    # A pair of half-steps has three outcomes, with up/down and down/up merging.
    trials = 2 * steps
    width = volatility * sqrt(call.maturity / trials)
    anchor = call.forward if centre == "forward" else call.strike
    drift_gap = log(call.forward / anchor) / trials
    if abs(drift_gap) >= width:
        raise ValueError("Increase the depth to obtain a valid risk-neutral tree.")
    up = expm1(width + drift_gap) / expm1(2 * width)
    if not 0 < up < 1:
        raise ArithmeticError("The half-step probability is degenerate.")
    weights = _relative_masses(trials, up)
    log_ratio = log(anchor / call.strike)

    # At the central node of a strike-centred tree the payoff is exactly zero.
    discounted_strike = call.discount * call.strike
    payoff_sum = fsum(
        weight * max(expm1(log_ratio + 2 * (k - steps) * width), 0.0)
        for k, weight in enumerate(weights)
    )
    return discounted_strike * payoff_sum / fsum(weights)


def richardson(coarse: float, fine: float) -> float:
    """Cancel a common term proportional to 1/n at depths n/2 and n."""
    return 2 * fine - coarse


def romberg(coarse: float, medium: float, fine: float) -> float:
    """Use depths n/4, n/2 and n to also cancel a common 1/n² term."""
    return (4 * richardson(medium, fine) - richardson(coarse, medium)) / 3
