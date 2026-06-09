# Bermudan Swaption Pricing – Hull-White Trinomial Tree

> **A production-quality implementation of the Hull-White one-factor short-rate model for pricing Bermudan payer swaptions, complete with yield curve bootstrapping, model calibration, trinomial tree construction with non-standard branching, and full Greeks computation.**

---

## Table of Contents

1. [Overview](#overview)
2. [Key Financial Instruments](#key-financial-instruments)
3. [Mathematical Framework](#mathematical-framework)
   - [Yield Curve Construction](#1-yield-curve-construction)
   - [Hull-White Model](#2-hull-white-one-factor-model)
   - [Trinomial Tree – Two-Stage Procedure](#3-trinomial-tree--two-stage-procedure)
   - [European Swaption Pricing (Jamshidian)](#4-european-swaption-pricing-via-jamshidian-decomposition)
   - [Bermudan Swaption Pricing](#5-bermudan-swaption-pricing)
   - [Greeks via Bump-and-Reprice](#6-greeks-computation)
4. [Project Structure](#project-structure)
5. [Input / Output Format](#input--output-format)
6. [Running the Code](#running-the-code)
7. [Implementation Details](#implementation-details)
8. [References](#references)

---

## Overview

This project prices a **Bermudan payer swaption** — an option granting the holder the right to enter into a fixed-for-floating interest rate swap at any one of several discrete future exercise dates. Unlike European swaptions (single exercise) or American swaptions (continuous exercise), Bermudans require **optimal stopping** on a lattice.

The pipeline:

```
Market Data ──► Yield Curve ──► Hull-White Calibration ──► Trinomial Tree ──► Bermudan Price + Greeks
                 (Task 1)         (Task 2)                    (Task 3)           (Task 4)
```

---

## Key Financial Instruments

| Instrument | Description |
|---|---|
| **Interest Rate Swap** | Two parties exchange fixed vs. floating (SOFR) payments on a notional |
| **European Swaption** | Option to enter a swap at a *single* future date |
| **Bermudan Swaption** | Option to enter a swap at *any one* of several future dates (but only once) |
| **Payer Swaption** | Holder pays fixed, receives floating → profits when rates rise |

### Why Bermudans are Hard

- **Early exercise**: requires backward induction or regression-based methods
- **Co-terminal structure**: regardless of exercise date, the swap always ends at the same date
- **Calibration**: the model must simultaneously fit the European swaption volatility surface

---

## Mathematical Framework

### 1. Yield Curve Construction

Given zero rates `r(T_i)` at market maturities:

**Discount Factor:**
```
P(0, T) = exp(-r(T) · T)
```

**Forward Rate (finite difference):**
```
f(0, T_i) = -[ln P(0, T_{i+1}) - ln P(0, T_i)] / (T_{i+1} - T_i)
```
For the last maturity, we use the backward difference.

**Interpolation:** Linear interpolation on continuously-compounded zero rates for off-grid maturities.

---

### 2. Hull-White One-Factor Model

The short rate follows:

```
dr(t) = [θ(t) - a · r(t)] dt + σ(t) dW(t)
```

| Parameter | Meaning |
|---|---|
| `a` | Mean reversion speed (constant, calibrated) |
| `σ(t)` | Piecewise-constant volatility (calibrated) |
| `θ(t)` | Drift chosen to fit the initial yield curve (deterministic) |

**θ(t) is not free** — it is determined analytically:

```
θ(t) = ∂f(0,t)/∂t + a·f(0,t) + σ²/(2a) · (1 - e^{-2at})
```

This ensures the model exactly reprices all market discount factors.

**Piecewise-Constant σ:** The breakpoints align with exercise dates and swap end:

```
Breakpoints: [0, T₁, T₂, ..., Tₖ, swap_end]
σ₁ on [0, T₁],  σ₂ on (T₁, T₂],  ...,  σ_N on (Tₖ, swap_end]
```

---

### 3. Trinomial Tree – Two-Stage Procedure

This is the Hull & White (1994) two-stage tree building procedure.

#### Stage 1: Build tree for r\*

We transform the HW process by removing the drift term. Define:

```
r*(t) = r(t) - α(t)      ⟹      dr* = -a·r* dt + σ dW
```

with `r*(0) = 0`. The tree for `r*` is "centred" and simpler to build.

**Key Quantities:**

```
M = e^{-a·Δt} - 1   ≈ -a·Δt
V = σ² · (1 - e^{-2a·Δt}) / (2a)       (variance of Δr* per step)
Δr* = √(3V)                              (spatial step size)
```

At each node, `r*` is indexed by integer `j`: the value is `r* = j · Δr*`.

**Branching Rules:**

The tree has three types of branching, chosen to maintain positive probabilities:

| Type | When | Branches to | Probabilities |
|---|---|---|---|
| **Standard** | `j_min < j < j_max` | `j+1, j, j-1` | `p_u = 1/6 + (jM + M²j²)/2` |
| | | | `p_m = 2/3 - M²j²` |
| | | | `p_d = 1/6 + (M²j² - jM)/2` |
| **Non-standard (b)** | `j = j_max` (too high) | `j, j-1, j-2` | `p_u = 7/6 + (3jM + M²j²)/2` |
| | | | `p_m = -1/3 - M²j² - 2jM` |
| | | | `p_d = 1/6 + (M²j² + jM)/2` |
| **Non-standard (c)** | `j = j_min` (too low) | `j+2, j+1, j` | `p_u = 1/6 + (M²j² - jM)/2` |
| | | | `p_m = -1/3 - M²j² + 2jM` |
| | | | `p_d = 7/6 + (M²j² - 3jM)/2` |

**Switching criterion:**
```
j_max = ⌈-0.184 / M⌉       j_min = -j_max
```

The non-standard branching reflects **mean reversion** — when rates are too far from the long-term mean, the tree "pulls back" by shifting the branching pattern.

#### Stage 2: Shift to recover r(t)

The actual short rate is recovered by shifting the `r*` lattice:

```
r(i, j) = j · Δr* + α(iΔt)
```

where `α(t)` is calibrated at each time step using **Arrow-Debreu prices** so that the tree reproduces the market discount curve.

**α calibration:** At each step `i`, we solve:

```
Σ_j Q(i,j) · exp(-r(i,j) · Δt) = P(0, (i+1)·Δt)
```

where `Q(i,j)` is the Arrow-Debreu price (state price) at node `(i,j)`. This gives:

```
α_i = -ln[P(0, (i+1)Δt) / Σ_j Q(i,j)·exp(-j·Δr*·Δt)] / Δt
```

Analytically, for constant σ:
```
α(t) = f(0,t) + σ²/(2a²) · (1 - e^{-at})²
```

---

### 4. European Swaption Pricing via Jamshidian Decomposition

For calibration, we need to price European swaptions efficiently. Under the Hull-White one-factor model, we use **Jamshidian's trick**:

> Since all bond prices are monotonically decreasing in the single state variable `r`, a swaption (option on a coupon bond) can be decomposed into a portfolio of zero-coupon bond options.

**Steps:**

1. **Find the critical rate `r*`** where the coupon bond price equals par:
   ```
   Σᵢ cᵢ · P(T₀, Tᵢ, r*) = 1
   ```
   where `cᵢ` are the fixed-leg cash flows and `P(t,T,r) = A(t,T)·e^{-B(t,T)·r}`.

2. **Decompose** into puts on individual zero-coupon bonds with strikes:
   ```
   Xᵢ = P(T₀, Tᵢ, r*) = A(T₀,Tᵢ) · e^{-B(T₀,Tᵢ)·r*}
   ```

3. **Price each ZCB put** using the Hull-White closed form:
   ```
   σ_P = B(T₀, Tᵢ) · √V(0, T₀)
   d₁ = [ln(P(0,Tᵢ)/(Xᵢ·P(0,T₀))) + σ_P²/2] / σ_P
   Put = Xᵢ·P(0,T₀)·N(-d₂) - P(0,Tᵢ)·N(-d₁)
   ```

4. **Sum**: `Payer Swaption Price = Σᵢ cᵢ · Putᵢ`

**Calibration** minimises the RMSE between model-implied and market Bachelier (normal) implied volatilities:

```
RMSE = √[ (1/N) · Σ (σ_model - σ_market)² ]
```

---

### 5. Bermudan Swaption Pricing

Backward induction on the calibrated trinomial tree:

**At terminal time** (swap end): `V(n, j) = 0` (no exercise possible)

**At each earlier step `i`** (working backwards):

```
continuation_value = e^{-r(i,j)·Δt} · [p_u·V(i+1, j_u) + p_m·V(i+1, j_m) + p_d·V(i+1, j_d)]
```

If step `i` corresponds to an **exercise date**:
```
exercise_value = max(0, notional · [1 - P(t_ex, T_end, r) - K · Annuity(r)])
```
where the annuity is the sum of zero-coupon bond prices at the node:
```
Annuity(r) = Σ_k P(t_ex, T_k, r)    (annual payment dates)
```
and ZCB prices use the Hull-White formula `P = A·e^{-B·r}`.

Then:
```
V(i, j) = max(exercise_value, continuation_value)      if exercise date
V(i, j) = continuation_value                            otherwise
```

The Bermudan price is `V(0, 0)`.

---

### 6. Greeks Computation

**Bump-and-reprice** sensitivities:

#### Vega (sensitivity to each vol quote)

For each swaption vol in the surface:
1. Bump that vol by +1 bp
2. Re-calibrate Hull-White to bumped surface
3. Re-price Bermudan
4. `Vega = bumped_price − base_price`

#### Delta (sensitivity to each zero rate)

For each zero rate on the curve:
1. Bump that rate by +1 bp (+0.0001)
2. Re-calibrate Hull-White (same vol surface, bumped curve)
3. Re-price Bermudan
4. `Delta = bumped_price − base_price`

---

## Project Structure

```
Bermudan Swaption Pricing/
├── README.md              # This documentation
├── solution.py            # Complete pricing engine
├── test_case_0.json       # Sample test input (strike=4%, same curve)
└── venv/                  # Python virtual environment
```

**Key classes in `solution.py`:**

| Class / Function | Purpose |
|---|---|
| `YieldCurve` | Discount factors, forward rates, linear interpolation |
| `HullWhiteModel` | HW analytical formulas: B(t,T), lnA(t,T), V integral, ZCB price |
| `HullWhiteTrinomialTree` | Two-stage tree build, Arrow-Debreu α calibration, Bermudan pricing |
| `calibrate_hull_white()` | L-BFGS-B optimization over (a, σ₁..σₙ) |
| `hw_european_swaption_price()` | Jamshidian decomposition for calibration |
| `compute_vega() / compute_delta()` | Bump-and-reprice Greeks |

---

## Input / Output Format

### Input (JSON via stdin)

```json
{
  "zero_curve": [
    {"maturity": 0.5, "rate": 0.0420},
    {"maturity": 1.0, "rate": 0.0415},
    ...
  ],
  "swaption_vols": [
    {"expiry": 1, "tenor": 1, "vol_bps": 86},
    ...
  ],
  "bermudan_spec": {
    "notional": 100000000,
    "type": "payer",
    "strike": 0.04,
    "exercise_dates": [1, 2, 3, 4],
    "swap_end": 5,
    "payment_frequency": "annual",
    "compounding": "continuous"
  }
}
```

### Output (JSON to stdout)

```json
{
  "curve": [...],
  "calibration": {
    "model": "Hull-White",
    "parameters": {
      "mean_reversion": 0.030128,
      "sigma_1": 0.008510,
      ...
    }
  },
  "price_dollars": 1255899.04,
  "vega": [...],
  "delta": [...]
}
```

---

## Running the Code

### Setup

```bash
cd "Bermudan Swaption Pricing"
python3 -m venv venv
source venv/bin/activate
pip install numpy scipy
```

### Execute

```bash
cat test_case_0.json | python3 solution.py
```

### Runtime

- Calibration: ~30–60s (12 starting points, L-BFGS-B optimizer)
- Tree building + pricing: ~1–2s (100 steps/year trinomial tree)
- Greeks: ~2–3 minutes (24 bump-and-reprice runs, each requiring recalibration)
- **Total: under 180 seconds per test case**

---

## Implementation Details

### Calibration Strategy

The optimizer searches over `(a, σ₁, ..., σ_N)` with:
- **Method**: L-BFGS-B (bounded quasi-Newton)
- **Bounds**: `a ∈ [1e-4, 0.5]`, `σᵢ ∈ [1e-4, 0.05]`
- **Starting grid**: `a₀ ∈ {0.02, 0.03, 0.05, 0.08}` × `σ₀ ∈ {0.007, 0.008, 0.009}`
- **Objective**: RMSE of model vs. market normal vols (bps)

### Tree Resolution

- **Steps per year**: 100 (total 500 for a 5-year swap)
- **j_max**: typically 3–5 depending on mean reversion
- **Non-standard branching**: automatically applied at the boundaries

### Numerical Considerations

- All rates use **continuous compounding**
- Forward rates use **finite differences** (not analytical derivatives)
- Arrow-Debreu calibration ensures **exact curve fitting**
- Probabilities are clamped to `[0, 1]` and normalized

---

## References

1. Hull, J.C. & White, A. (1994). "Numerical Procedures for Implementing Term Structure Models: Single-Factor Models." *Journal of Derivatives*, 2(1), 7–16.

2. Hull, J.C. (2022). *Options, Futures, and Other Derivatives*, 11th Edition. Pearson. Chapters 32–33.

3. Jamshidian, F. (1989). "An Exact Bond Option Formula." *Journal of Finance*, 44(1), 205–209.

4. Brigo, D. & Mercurio, F. (2006). *Interest Rate Models – Theory and Practice*, 2nd Edition. Springer.

5. Andersen, L.B.G. & Piterbarg, V.V. (2010). *Interest Rate Modeling*, Volumes 1–3. Atlantic Financial Press.

---

*Built for the Global Rates Exotic Trading desk.*
