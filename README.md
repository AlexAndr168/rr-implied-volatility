# Can a pricing tree distort implied volatility?

A European call priced under Black–Scholes with a volatility of 20% should return 20% when its price is inverted, whatever the strike. Replace the exact price with a trinomial approximation and the answer changes. **How much of the variation across strikes can the numerical method introduce on its own?**

For one-year calls with a true volatility of 20%, the implied volatilities obtained from a forward-centred Richardson–Romberg estimate spanned **56.64 basis points**. Moving the centre of each tree to its strike reduced that spread to **0.00334 basis points** at the same depths. One basis point (bp) of volatility is 0.01 percentage point.

![Signed implied volatility errors by strike and root mean square errors by tree depth for three methods. Only strike-centred extrapolation shows a steady eightfold error reduction per doubling.](results/volatility_error.png)

## The comparison

The experiment covers 549 synthetic European calls. The table reports root mean square error (RMSE) against the known input volatility, with equal weight for every contract. The finest extrapolation grid has 64 steps.

| Terminal centre | Price estimator | Terminal states | IV RMSE (bp) | Convexity violations |
|---|---|---:|---:|---:|
| Forward | Single tree, 64 steps | 129 | 3.24580 | 0 |
| Forward | Richardson, 32 and 64 | 194 | 9.70458 | 72 |
| Forward | Richardson–Romberg, 16, 32 and 64 | 227 | 18.54297 | 90 |
| Forward | Single tree, 113 steps | 227 | 1.90424 | 0 |
| Strike | Single tree, 64 steps | 129 | 9.91575 | 0 |
| Strike | Richardson, 32 and 64 | 194 | 0.04617 | 0 |
| Strike | Richardson–Romberg, 16, 32 and 64 | 227 | 0.00170 | 0 |
| Strike | Single tree, 113 steps | 227 | 5.61287 | 0 |

Centring the **single** 64-step tree on the strike actually made the average squared error larger. Its advantage appeared when combining prices at different resolutions. On the forward-centred grids, both rounds of extrapolation amplified the error. Even the single 113-step tree performed better.

A call price should be decreasing and convex in strike. For each of nine slices, the code compares consecutive slopes across the 61 unevenly spaced strikes. The forward-centred two-stage estimate broke convexity in 90 of 531 overlapping triples. Every price still lay within its individual call bounds. Checking each option in isolation would have missed the problem.

## Reproduce the results

Use Python 3.10 or later in this directory. The calculations and tests use only the standard library.

```sh
python -m unittest -v
python experiment.py
```

To regenerate the chart, install Matplotlib and rerun with the plotting flag.

```sh
python -m pip install -r requirements.txt
python experiment.py --plot
```

- [Summary](results/summary.csv) contains price and implied volatility errors, terminal-state counts and shape checks for all six depths, two centres and four estimators.
- [One-year slice](results/one_year_slice.csv) contains the prices and signed errors for all 61 strikes at 20% volatility and a finest depth of 64.
- [Tests](test_lattice.py) compare terminal summation with explicit trinomial backward induction, invert exact prices for all 549 contracts and check an off-grid counterexample.

## Experimental design

1. Fix a spot of 100, a continuously compounded annual rate of 3% and a dividend yield of 1%. Cross maturities of 0.25, 1 and 2 years with volatilities of 10%, 20% and 40%.
2. For each pair, use 61 strikes $K=F\exp(x\sigma\sqrt{T})$, where $F=S_0\exp((r-q)T)$ and $x$ ranges from −1.5 to 1.5 in increments of 0.05. Volatility is constant across the strikes in each slice.
3. Price the contracts on each grid. Apply extrapolation to **prices**. Invert the resulting prices with the Black–Scholes formula by bisection, then compare the recovered volatility with the input. The calculation stops if a price falls outside the bounds for a finite implied volatility.
4. Repeat at finest depths of 16, 32, 64, 128, 256 and 512. A tree with $n$ steps has $2n+1$ terminal states. At depth 64, the three grids use $33+65+129=227$ states, as does a single 113-step tree.

Terminal states measure work per independently priced contract. Actual running time also depends on implementation. A forward-centred tree can reuse weights across strikes, whereas strike centring changes the probabilities for each contract.

## Why the centre matters

The payoff $\max(S_T-K,0)$ changes slope at the strike. On a forward-centred tree, that kink can move from near a node to midway between nodes when the depth changes. It then becomes difficult to predict the error in the finer price from the coarser one.

Suppose the approximations share an expansion $C_n=C+a/n+b/n^2+O(n^{-3})$ with the same coefficients across refinements. The two corrections are

$$
R_1(n)=2C_n-C_{n/2}, \qquad R_2(n)=\frac{4R_1(n)-R_1(n/2)}{3}.
$$

The first removes the term in $1/n$ and the second removes the term in $1/n^2$. If the coefficients oscillate as the strike moves relative to the grid, the cancellation can fail. Keeping the strike on the central terminal node fixes its position at every depth. For that construction, doubling the finest depth reduced the measured two-stage RMSE by roughly a factor of eight throughout this experiment.

### Constructing the tree

[The pricing code](lattice.py) pairs two binomial half-steps to form one recombining trinomial step. Choose a terminal centre $B=F$ or $B=K$. Set $m=2n$, $h=\sigma\sqrt{T/m}$, $b=\log(B/S_0)/m$ and $z=\log(F/B)/m$. The half-step multipliers are $\exp(b+h)$ and $\exp(b-h)$. The up probability

$$
p=\frac{\exp(h+z)-1}{\exp(2h)-1}
$$

matches the forward growth at each half-step. Pairing gives up, middle and down probabilities $p^2$, $2p(1-p)$ and $(1-p)^2$. The code rejects grids with invalid probabilities. It sums discounted terminal payoffs using weights generated from the binomial mode, avoiding an extremely small starting weight in a tail.

## Scope and sources

This is a controlled test of numerical error for European calls. It cannot explain an observed market volatility smile or establish a general order of convergence for other payoffs. A useful next test would be to repeat the comparison for a discontinuous payoff, where the treatment of a node exactly at the strike matters.

- Mark S. Joshi, [The Convergence of Binomial Trees for Pricing the American Put](https://fbe.unimelb.edu.au/__data/assets/pdf_file/0010/2591884/170.pdf#page=6), equations 2.13–2.14, for the strike-adjusted tree construction.
- Mark S. Joshi, [Achieving Higher Order Convergence for the Prices of European Options in Binomial Trees](https://fbe.unimelb.edu.au/__data/assets/pdf_file/0007/2591980/160.pdf), for smooth convergence and extrapolation.
- F. Diener and M. Diener, [Asymptotics of the Price Oscillations of a European Call Option in a Tree Model](https://doi.org/10.1111/j.0960-1627.2004.00192.x), for the effect of strike location on price errors.

This study extends an earlier trinomial-tree convergence exercise. The Python implementation, tests and documentation were developed with assistance from OpenAI Codex.
