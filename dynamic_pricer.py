"""
Bermudan Swaption Pricing Engine
=================================
Hull-White One-Factor Model with Trinomial Tree

Pipeline:
  Task 1  Yield curve construction (discount factors + forward rates)
  Task 2  Hull-White calibration via Jamshidian / L-BFGS-B
  Task 3  Bermudan payer swaption priced on HW trinomial tree
             (two-stage procedure, non-standard branching at boundaries)
  Task 4  Bucketed delta and vega via bump-and-reprice

References:
  Hull & White (1994) "Numerical Procedures for Implementing Term Structure
  Models I: Single-Factor Models", Journal of Derivatives.
  Jamshidian (1989) "An Exact Bond Option Formula", Journal of Finance.
"""

import json, sys, math
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.stats import norm


# -----------------------------------------------------------------------------
# TASK 1  YIELD CURVE
# -----------------------------------------------------------------------------

class YieldCurve:
    """
    Continuously-compounded zero-rate curve with linear interpolation.
    P(0,T) = exp(-r(T)*T),  flat extrapolation outside the grid.
    """
    def __init__(self, maturities, rates):
        self.mats  = np.array(maturities, dtype=float)
        self.rates = np.array(rates,      dtype=float)

    def zero_rate(self, T):
        return float(np.interp(T, self.mats, self.rates))

    def df(self, T):
        if T <= 0.0:
            return 1.0
        return math.exp(-self.zero_rate(T) * T)

    def inst_fwd(self, T):
        """
        Instantaneous forward rate f(0,T) = -d[ln P(0,T)]/dT = r(T) + T*dr/dT.
        Uses an exact piecewise-linear slope: for T on a grid segment [T_i, T_{i+1}],
        dr/dT = (r_{i+1} - r_i)/(T_{i+1} - T_i).  At a grid point, use the
        right-sided derivative (consistent with np.interp left-continuity).
        """
        n = len(self.mats)
        if T <= self.mats[0]:
            # extrapolate left: dr/dT = 0 (flat)
            slope = 0.0
        elif T >= self.mats[-1]:
            # extrapolate right: dr/dT = 0 (flat)
            slope = 0.0
        else:
            # find the segment T is in (use right side at grid points)
            idx = np.searchsorted(self.mats, T, side='right') - 1
            idx = max(0, min(idx, n - 2))
            slope = (self.rates[idx + 1] - self.rates[idx]) / \
                    (self.mats[idx + 1] - self.mats[idx])
        r = self.zero_rate(T)
        return r + T * slope

    # -- grid forward rate (finite difference on -ln P) --
    def _grid_fwd(self, i):
        n = len(self.mats)
        if i < n - 1:
            T1, T2 = self.mats[i], self.mats[i+1]
            lnP1   = -self.rates[i]   * T1
            lnP2   = -self.rates[i+1] * T2
        else:
            T1, T2 = self.mats[i-1], self.mats[i]
            lnP1   = -self.rates[i-1] * T1
            lnP2   = -self.rates[i]   * T2
        return -(lnP2 - lnP1) / (T2 - T1)

    def curve_output(self):
        return [
            {"maturity":        round(float(self.mats[i]), 4),
             "discount_factor": round(self.df(self.mats[i]), 4),
             "forward_rate":    round(self._grid_fwd(i), 4)}
            for i in range(len(self.mats))
        ]


# -----------------------------------------------------------------------------
# HULL-WHITE MODEL (analytical formulas)
# -----------------------------------------------------------------------------

class HWModel:
    """
    dr = [theta(t) - a*r] dt + sigma(t) dW

    Piecewise-constant sigma with breakpoints aligned to exercise dates + swap_end.
    Constant mean-reversion a.

    Key closed-form quantities:
      B(t,T)  = (1 - e^{-a(T-t)}) / a
      V(t1,t2)= integral_{t1}^{t2} sigma(s)^2 e^{-2a(t2-s)} ds        [variance of r(t2)]
      lnA(t,T)= ln P(0,T)/P(0,t) + B(t,T)*f(0,t) - 1/2B^2*V(0,t)
      P(t,T,r)= A(t,T)*exp(-B(t,T)*r)
    """
    def __init__(self, a, sigmas, breakpoints, curve):
        self.a      = float(a)
        self.sigmas = np.array(sigmas,      dtype=float)
        self.bp     = np.array(breakpoints, dtype=float)
        self.curve  = curve

    def sigma_at(self, t):
        for i in range(len(self.sigmas)):
            if t <= self.bp[i+1] + 1e-12:
                return float(self.sigmas[i])
        return float(self.sigmas[-1])

    def B(self, t, T):
        a = self.a
        if abs(a) < 1e-12:
            return T - t
        return (1.0 - math.exp(-a*(T - t))) / a

    def V(self, t1, t2):
        """integral_{t1}^{t2} sigma(s)^2 e^{-2a(t2-s)} ds  (piecewise-constant sigma)."""
        a = self.a
        acc = 0.0
        for i in range(len(self.sigmas)):
            s0 = max(t1, self.bp[i])
            s1 = min(t2, self.bp[i+1])
            if s0 >= s1:
                continue
            s2 = float(self.sigmas[i]) ** 2
            if abs(a) < 1e-12:
                acc += s2 * (s1 - s0)
            else:
                acc += s2 / (2.0*a) * (
                    math.exp(2.0*a*(s1 - t2)) - math.exp(2.0*a*(s0 - t2))
                )
        return acc

    def lnA(self, t, T):
        """ln A(t,T) in the ZCB price formula P(t,T,r) = A*exp(-B*r)."""
        P0T = self.curve.df(T)
        P0t = self.curve.df(t)
        if P0t < 1e-15:
            return 0.0
        Bv  = self.B(t, T)
        f0t = self.curve.inst_fwd(t)
        V0t = self.V(0.0, t)
        return math.log(P0T / P0t) + Bv * f0t - 0.5 * Bv**2 * V0t

    def zcb(self, t, T, r):
        """P(t,T) at short rate r."""
        return math.exp(self.lnA(t, T) - self.B(t, T) * r)


# -----------------------------------------------------------------------------
# EUROPEAN SWAPTION  (Jamshidian decomposition)
# -----------------------------------------------------------------------------

def _annual_pay_dates(T_start, tenor):
    """Annual payment dates for a swap starting at T_start with given tenor."""
    return [T_start + k for k in range(1, int(round(tenor)) + 1)]


def fwd_swap_rate(curve, expiry, tenor):
    """ATM forward swap rate for an annual-pay swap."""
    Ts = expiry
    pds = _annual_pay_dates(Ts, tenor)
    if not pds:
        return 0.0
    ann = sum(curve.df(t) for t in pds)
    if ann < 1e-15:
        return 0.0
    return (curve.df(Ts) - curve.df(pds[-1])) / ann


def hw_euro_swaption_price(model, expiry, tenor, strike, notional=1.0):
    """
    Payer swaption price via Jamshidian decomposition.

    Steps:
      1. Find r* s.t. coupon-bond value(r*) = 1  (Brentq)
      2. Strike for each ZCB:  X_i = P(Ts, T_i, r*)
      3. Price each ZCB put with HW closed form (sigma_p = B(Ts,T_i)*V(0,Ts))
      4. Sum: price = Sum c_i * put_i
    """
    Ts  = expiry
    pds = _annual_pay_dates(Ts, tenor)
    n   = len(pds)
    if n == 0:
        return 0.0

    # fixed-leg cash flows per unit notional
    cpns = [float(strike)] * n
    cpns[-1] += 1.0          # principal at maturity

    Bv  = [model.B(Ts, Ti)   for Ti in pds]
    lnA = [model.lnA(Ts, Ti) for Ti in pds]

    # -- Step 1: find r* where coupon bond = par --
    def cb(r):
        return sum(cpns[i] * math.exp(lnA[i] - Bv[i]*r) for i in range(n))

    try:
        r_star = brentq(lambda r: cb(r) - 1.0, -0.5, 0.5)
    except ValueError:
        try:
            r_star = brentq(lambda r: cb(r) - 1.0, -2.0, 2.0)
        except ValueError:
            return 0.0

    # -- Steps 2-4 --
    Xs   = [math.exp(lnA[i] - Bv[i]*r_star) for i in range(n)]
    V0T  = model.V(0.0, Ts)
    sp0  = math.sqrt(V0T) if V0T > 0 else 0.0
    P0T0 = model.curve.df(Ts)

    tot = 0.0
    for i in range(n):
        P0Ti = model.curve.df(pds[i])
        spi  = Bv[i] * sp0
        if spi < 1e-15:
            pv = max(Xs[i]*P0T0 - P0Ti, 0.0)
        else:
            d1 = (math.log(P0Ti / (Xs[i]*P0T0)) + 0.5*spi**2) / spi
            d2 = d1 - spi
            pv = Xs[i]*P0T0*norm.cdf(-d2) - P0Ti*norm.cdf(-d1)
        tot += cpns[i] * pv

    return tot * notional


def hw_normal_vol(model, expiry, tenor):
    """
    Model-implied ATM normal (Bachelier) vol in bps.
    ATM Bachelier price = annuity * sigma_N * T * (0)  where (0)=1/(2).
    """
    F   = fwd_swap_rate(model.curve, expiry, tenor)
    pds = _annual_pay_dates(expiry, tenor)
    ann = sum(model.curve.df(t) for t in pds)
    pr  = hw_euro_swaption_price(model, expiry, tenor, F)
    fac = ann * math.sqrt(expiry / (2.0*math.pi))
    if fac < 1e-15:
        return 0.0
    return pr / fac * 1e4   # convert to bps


# -----------------------------------------------------------------------------
# TASK 2  CALIBRATION
# -----------------------------------------------------------------------------

def calibrate(curve, swaption_vols, exercise_dates, swap_end, initial_guess=None):
    """
    Minimise RMSE(model normal vol, market normal vol) over (a, sigma_1sigma_N).
    Sigma breakpoints: [0, ex_1, ex_2, , ex_k, swap_end].
    """
    brkpts = sorted(set([0.0] + [float(e) for e in exercise_dates] + [float(swap_end)]))
    ns     = len(brkpts) - 1
    mkt    = [(sv['expiry'], sv['tenor'], sv['vol_bps']) for sv in swaption_vols]

    def obj(params):
        a    = params[0]
        sigs = params[1:]
        if a <= 1e-6 or np.any(sigs <= 1e-6):
            return 1e10
        m   = HWModel(a, sigs, brkpts, curve)
        sse = 0.0
        for exp, ten, vbps in mkt:
            try:
                mv = hw_normal_vol(m, exp, ten)
            except Exception:
                return 1e10
            sse += (mv - vbps)**2
        return math.sqrt(sse / len(mkt))

    bounds   = [(1e-4, 0.5)] + [(1e-4, 0.05)] * ns
    best_x   = None
    best_f   = 1e20

    if initial_guess is not None:
        guesses = [initial_guess]
    else:
        # Use a single reasonable starting point to save time
        guesses = [np.array([0.03] + [0.008] * ns)]

    for x0 in guesses:
        try:
            res = minimize(obj, x0, method='L-BFGS-B', bounds=bounds,
                           options={'maxiter': 100, 'ftol': 1e-8, 'gtol': 1e-6})
            if res.fun < best_f:
                best_f, best_x = res.fun, res.x.copy()
        except Exception:
            pass

    if best_x is None:
        best_x = np.array([0.03] + [0.008] * ns)

    return float(best_x[0]), [float(v) for v in best_x[1:ns+1]]


# -----------------------------------------------------------------------------
# TASK 3  TRINOMIAL TREE  (Hull-White two-stage)
# -----------------------------------------------------------------------------

class HWTree:
    """
    Hull-White trinomial tree (Hull & White 1994).

    Stage 1  lattice for r* where dr* = -a*r* dt + sigma dW, r*(0)=0.
      Spatial step:  deltar* = (3V),  V = sigma^2(1-e^{-2adeltat})/(2a)
      M = e^{-adeltat} - 1

      Branching probabilities at node j:
        Standard (|j| < j_max):
          p_u = 1/6 + (jM + M^2j^2)/2
          p_m = 2/3 - M^2j^2
          p_d = 1/6 + (M^2j^2 - jM)/2
          -> branches to j+1, j, j-1

        Non-standard UP (j = j_max, rate too high -> pull down):
          p_u = 7/6 + (3jM + M^2j^2)/2
          p_m = -1/3 - M^2j^2 - 2jM
          p_d = 1/6 + (M^2j^2 + jM)/2
          -> branches to j, j-1, j-2

        Non-standard DOWN (j = j_min, rate too low -> pull up):
          p_u = 1/6 + (M^2j^2 - jM)/2
          p_m = -1/3 - M^2j^2 + 2jM
          p_d = 7/6 + (M^2j^2 - 3jM)/2
          -> branches to j+2, j+1, j

      Switching criterion:  j_max = ceil(-0.184/M)

    Stage 2  shift to r(i,j) = j*deltar* + alpha(i)
      Arrow-Debreu calibration: sum_j Q(i,j)*exp(-r(i,j)*deltat) = P(0,(i+1)deltat)
    """

    def __init__(self, model, T_max, n_steps):
        self.model  = model
        self.a      = model.a
        self.curve  = model.curve
        self.T_max  = T_max
        self.n      = n_steps
        self.dt     = T_max / n_steps

        a, dt = self.a, self.dt
        self.M = math.exp(-a * dt) - 1.0

        # deltar* fixed from sigma at t=0 (keeps tree recombining)
        sig0 = model.sigma_at(0.0)
        if abs(a) > 1e-12:
            V0 = sig0**2 * (1.0 - math.exp(-2.0*a*dt)) / (2.0*a)
        else:
            V0 = sig0**2 * dt
        self.dr = math.sqrt(3.0 * V0)

        # j bounds
        M = self.M
        if abs(M) > 1e-15:
            self.jmax = max(int(math.ceil(-0.184 / M)), 2)
        else:
            self.jmax = max(int(round(0.184 / (a*dt + 1e-15))), 2)
        self.jmin = -self.jmax

        self._precompute_branching()
        self._calibrate_alpha()

    # -- Stage 1: branching probabilities ----------------------------------
    def _precompute_branching(self):
        """Store (p_u, p_m, p_d, j_up, j_mid, j_dn) for every j."""
        M    = self.M
        self.br = {}
        for j in range(self.jmin, self.jmax + 1):
            Mj   = M * j
            M2j2 = M**2 * j**2
            if j >= self.jmax:                          # non-standard UP
                pu = 7/6 + (3*Mj + M2j2) / 2
                pm = -1/3 - M2j2 - 2*Mj
                pd = 1/6 + (M2j2 + Mj) / 2
                self.br[j] = (pu, pm, pd, j, j-1, j-2)
            elif j <= self.jmin:                        # non-standard DOWN
                pu = 1/6 + (M2j2 - Mj) / 2
                pm = -1/3 - M2j2 + 2*Mj
                pd = 7/6 + (M2j2 - 3*Mj) / 2
                self.br[j] = (pu, pm, pd, j+2, j+1, j)
            else:                                       # standard
                pu = 1/6 + (Mj + M2j2) / 2
                pm = 2/3 - M2j2
                pd = 1/6 + (M2j2 - Mj) / 2
                self.br[j] = (pu, pm, pd, j+1, j, j-1)

    def _clamp(self, j):
        return max(self.jmin, min(self.jmax, j))

    # -- Stage 2: Arrow-Debreu alpha calibration ------------------------------
    def _calibrate_alpha(self):
        """
        At each step i solve for alpha_i so that
          Sum_j Q(i,j)*exp(-(j*deltar* + alpha_i)*deltat) = P(0,(i+1)*deltat)
        => alpha_i = -ln( P(0,(i+1)deltat) / Sum_j Q(i,j)*exp(-j*deltar**deltat) ) / deltat
        """
        n, dt, dr   = self.n, self.dt, self.dr
        jmin, jmax  = self.jmin, self.jmax
        Q           = {0: 1.0}
        self.alpha  = np.zeros(n + 1)

        for i in range(n):
            tgt = self.curve.df((i + 1) * dt)
            s   = sum(qv * math.exp(-j * dr * dt) for j, qv in Q.items())
            if s > 1e-15 and tgt > 1e-15:
                self.alpha[i] = -math.log(tgt / s) / dt
            else:
                self.alpha[i] = self.curve.inst_fwd(i * dt)

            # propagate Arrow-Debreu prices
            Q2 = {}
            for j, qv in Q.items():
                rij  = j * dr + self.alpha[i]
                disc = math.exp(-rij * dt)
                pu, pm, pd, ju, jm, jd = self.br[j]
                ju, jm, jd = self._clamp(ju), self._clamp(jm), self._clamp(jd)
                c = qv * disc
                Q2[ju] = Q2.get(ju, 0.0) + pu * c
                Q2[jm] = Q2.get(jm, 0.0) + pm * c
                Q2[jd] = Q2.get(jd, 0.0) + pd * c
            Q = Q2

        if n > 0:
            self.alpha[n] = self.alpha[n - 1]

    # -- Bermudan backward induction --------------------------------------
    def price_bermudan(self, exercise_dates, swap_end, strike, notional,
                       stype='payer'):
        """
        Backward induction on the tree.
          At exercise step i:  V = max(exercise_value, continuation_value)
          Otherwise:           V = continuation_value
        """
        n, dt       = self.n, self.dt
        jmin, jmax  = self.jmin, self.jmax
        dr          = self.dr
        model       = self.model

        # map exercise dates -> tree steps
        ex_steps = set()
        for ed in exercise_dates:
            st = int(round(ed / dt))
            if 0 <= st < n:
                ex_steps.add(st)

        # terminal values = 0 (swap already ended)
        V = {j: 0.0 for j in range(jmin, jmax + 1)}

        for i in range(n - 1, -1, -1):
            Vn = {}
            ti = i * dt
            for j in range(jmin, jmax + 1):
                rij = j * dr + self.alpha[i]
                pu, pm, pd, ju, jm, jd = self.br[j]
                ju, jm, jd = self._clamp(ju), self._clamp(jm), self._clamp(jd)
                cont = (pu * V.get(ju, 0.0) +
                        pm * V.get(jm, 0.0) +
                        pd * V.get(jd, 0.0)) * math.exp(-rij * dt)

                if i in ex_steps:
                    ev      = self._exercise_value(ti, rij, swap_end, strike,
                                                   notional, stype)
                    Vn[j]   = max(ev, cont)
                else:
                    Vn[j]   = cont
            V = Vn

        return V.get(0, 0.0)

    def _exercise_value(self, t_ex, r, swap_end, K, N, stype):
        """
        Value of entering a payer swap at time t_ex with short rate r:
          V_swap = N * [1 - P(t_ex, swap_end) - K * Annuity]
        Bond prices use Hull-White formula at the node.
        """
        model = self.model
        pds   = []
        t     = t_ex + 1.0
        while t <= swap_end + 1e-9:
            pds.append(t)
            t += 1.0
        if not pds:
            return 0.0

        ann  = sum(math.exp(model.lnA(t_ex, Tk) - model.B(t_ex, Tk)*r)
                   for Tk in pds)
        Pend = math.exp(model.lnA(t_ex, swap_end) - model.B(t_ex, swap_end)*r)

        val = N * (1.0 - Pend - K * ann)
        if stype == 'payer':
            return max(val, 0.0)
        else:
            return max(-val, 0.0)


# -----------------------------------------------------------------------------
# FULL PIPELINE
# -----------------------------------------------------------------------------

def build_and_price(curve, swaption_vols, bs, a=None, sigs=None, initial_guess=None):
    """Calibrate (if needed) -> build tree -> price Bermudan. Returns (price, a, sigs)."""
    ex_dates = bs['exercise_dates']
    swap_end = bs['swap_end']

    if a is None or sigs is None:
        a, sigs = calibrate(curve, swaption_vols, ex_dates, swap_end, initial_guess=initial_guess)

    brkpts = sorted(set([0.0] + [float(e) for e in ex_dates] + [float(swap_end)]))
    model  = HWModel(a, sigs, brkpts, curve)

    # Faster tree steps for time limit constraints
    n_steps = max(int(swap_end * 10), 50)
    tree    = HWTree(model, swap_end, n_steps)
    price   = tree.price_bermudan(
        ex_dates, swap_end, bs['strike'], bs['notional'], bs['type']
    )
    return price, a, sigs


# -----------------------------------------------------------------------------
# TASK 4  GREEKS
# -----------------------------------------------------------------------------

def calc_vega(base_price, curve, swaption_vols, bs, base_a, base_sigs):
    """Vega: bump each vol quote by +1 bp, recalibrate, reprice."""
    out = []
    ig = np.array([base_a] + base_sigs)
    for idx, sv in enumerate(swaption_vols):
        bumped = [dict(s) for s in swaption_vols]
        bumped[idx] = dict(sv)
        bumped[idx]['vol_bps'] = sv['vol_bps'] + 1
        p, _, _ = build_and_price(curve, bumped, bs, initial_guess=ig)
        out.append({
            'expiry': sv['expiry'],
            'tenor':  sv['tenor'],
            'vega_dollars_per_bp': round(p - base_price, 4)
        })
    return out


def calc_delta(base_price, zc_data, swaption_vols, bs, base_a, base_sigs):
    """Delta: bump each zero rate by +1 bp (+0.0001), recalibrate, reprice."""
    out   = []
    ig = np.array([base_a] + base_sigs)
    mats  = [z['maturity'] for z in zc_data]
    rates = [z['rate']     for z in zc_data]
    for idx in range(len(zc_data)):
        br       = list(rates)
        br[idx] += 0.0001
        bc       = YieldCurve(mats, br)
        p, _, _  = build_and_price(bc, swaption_vols, bs, initial_guess=ig)
        out.append({
            'maturity':            zc_data[idx]['maturity'],
            'delta_dollars_per_bp': round(p - base_price, 4)
        })
    return out


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main():
    data = json.loads(sys.stdin.read())
    zcd  = data['zero_curve']
    svd  = data['swaption_vols']
    bs   = data['bermudan_spec']

    # -- Task 1: curve -----------------------------------------------------
    curve = YieldCurve([z['maturity'] for z in zcd], [z['rate'] for z in zcd])
    cout  = curve.curve_output()

    # -- Task 2: calibration -----------------------------------------------
    a, sigs = calibrate(curve, svd, bs['exercise_dates'], bs['swap_end'])
    cal_params = {"mean_reversion": round(a, 6)}
    for i, s in enumerate(sigs):
        cal_params[f"sigma_{i+1}"] = round(s, 6)
    cal_out = {"model": "Hull-White", "parameters": cal_params}

    # -- Task 3: Bermudan price --------------------------------------------
    price, _, _ = build_and_price(curve, svd, bs, a=a, sigs=sigs)

    # -- Task 4: Greeks ----------------------------------------------------
    vega  = calc_vega(price, curve, svd, bs, a, sigs)
    delta = calc_delta(price, zcd, svd, bs, a, sigs)

    # -- Output ------------------------------------------------------------
    out = {
        "curve":         cout,
        "calibration":   cal_out,
        "price_dollars": round(price, 2),
        "vega":          vega,
        "delta":         delta
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
