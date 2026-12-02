"""
Numerical and Symbolic Solvers for Contingent Claims Valuation.

Implements four complementary valuation paradigms under Black-Scholes-Merton
and general Itô diffusion dynamics:
1. Symbolic stochastic calculus (Itô's lemma in 1D/2D and PDE verification).
2. Discrete-time dynamic replication on recombining/non-recombining binomial trees.
3. Finite-difference theta-scheme (Crank-Nicolson / Implicit / Explicit) for the
   transformed Black-Scholes PDE.
4. Variance-reduced Monte Carlo (antithetic variates, moment matching) and
   Longstaff-Schwartz (LSM) least-squares regression for American options.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import numpy.linalg as la
import numpy.random as npr
import plotly.graph_objects as go
import scipy.interpolate as sin
from scipy import linalg as sla
from scipy import stats
import sympy as sp


# =============================================================================
# 1. SYMBOLIC STOCHASTIC CALCULUS (ITÔ LEMMA & PDE VERIFICATION)
# =============================================================================


def ito_1d(
    f: Callable[[sp.Expr], sp.Expr],
    solution: str = "d",
    bounds: Optional[Sequence[sp.Expr]] = None,
    z0_zero: bool = True,
) -> sp.Eq:
    """Compute Itô differential or integral form for f(z(t)) driven by 1D Wiener process."""
    df, dt, dz, s, t, z, u = sp.symbols("df,dt,dz,s,t,z,u", commutative=False)
    z_func = sp.Function("z")

    if solution == "d":
        if bounds is not None:
            raise ValueError("Bounds cannot be set when requesting differential form.")
        return sp.Eq(
            df,
            sp.diff(f(z), z) * dz + sp.Rational(1, 2) * sp.diff(f(z), z, 2) * dt,
        )

    if solution == "i":
        lhs = f(z_func(t)) - f(z_func(s))
        rhs = sp.Integral(sp.diff(f(z), z), (z_func(u), (s, t))).subs(
            z, z_func(u)
        ) + sp.Rational(1, 2) * sp.Integral(sp.diff(f(z), z, 2), (u, (s, t))).subs(
            z, z_func(u)
        )
        eq = sp.Eq(lhs, rhs)
        if bounds is not None:
            if len(bounds) != 2:
                raise ValueError("'bounds' must be a 2-element sequence [s, t].")
            eq = eq.subs({s: bounds[0], t: bounds[1]})
        return eq.subs({z_func(0): 0}) if z0_zero else eq

    raise ValueError("Parameter 'solution' must be either 'd' or 'i'.")


def ito_time_space(
    f: Callable[[sp.Expr, sp.Expr], sp.Expr],
    solution: str = "d",
    bounds: Optional[Sequence[sp.Expr]] = None,
    commutative: bool = False,
    z0_zero: bool = True,
) -> sp.Eq:
    """Compute Itô differential or integral form for f(t, z(t))."""
    df, dt, dz, s, t, z, u = sp.symbols("df,dt,dz,s,t,z,u", commutative=commutative)
    z_func = sp.Function("z")

    if solution == "d":
        if bounds is not None:
            raise ValueError("Bounds cannot be set when requesting differential form.")
        drift = sp.simplify(sp.diff(f(t, z), t) + sp.Rational(1, 2) * sp.diff(f(t, z), z, 2))
        return sp.Eq(df, sp.diff(f(t, z), z) * dz + drift * dt)

    if solution == "i":
        lhs = f(t, z_func(t)) - f(s, z_func(s))
        rhs = sp.Integral(sp.diff(f(u, z), z), (z_func(u), (s, t))).subs(
            z, z_func(u)
        ) + sp.Integral(
            sp.diff(f(u, z), u) + sp.Rational(1, 2) * sp.diff(f(u, z), z, 2),
            (u, (s, t)),
        ).subs(
            z, z_func(u)
        )
        eq = sp.Eq(lhs, rhs)
        if bounds is not None:
            if len(bounds) != 2:
                raise ValueError("'bounds' must be a 2-element sequence [s, t].")
            eq = eq.subs({s: bounds[0], t: bounds[1]})
        return eq.subs({z_func(0): 0}) if z0_zero else eq

    raise ValueError("Parameter 'solution' must be either 'd' or 'i'.")


def ito_2d_correlated(
    f: Callable[[sp.Expr, sp.Expr, sp.Expr], sp.Expr],
    d1: Union[sp.Eq, sp.Symbol],
    d2: Union[sp.Eq, sp.Symbol],
    rho: Union[sp.Symbol, float, int],
    sym: Optional[Sequence[sp.Symbol]] = None,
    dz: Optional[Sequence[sp.Symbol]] = None,
    wiener: bool = False,
) -> sp.Eq:
    """Compute 2D Itô differential for f(t, X(t), Y(t)) driven by correlated Wiener processes."""
    t, dt, df = sp.symbols("t,dt,df")
    if isinstance(rho, (int, float)) and not (-1 <= rho <= 1):
        raise ValueError("Correlation 'rho' must lie in [-1, 1] or be a SymPy Symbol.")

    if wiener:
        if not (isinstance(d1, sp.Symbol) and isinstance(d2, sp.Symbol)):
            raise TypeError("When wiener=True, d1 and d2 must be SymPy Symbols (e.g., dW1, dW2).")
        z1, z2 = sp.Symbol("z1"), sp.Symbol("z2")
        rules = {d1**2: dt, d2**2: dt, d1 * d2: rho * dt, dt**2: 0, d1 * dt: 0, d2 * dt: 0}
        grad = sp.Matrix(sp.diff(f(t, z1, z2), ((t, z1, z2), 1)))
        hess = sp.Matrix(sp.diff(f(t, z1, z2), ((t, z1, z2), 2)))
        vec = sp.Matrix([dt, d1, d2])
        ito_expr = sp.expand((vec.T * grad)[0] + sp.Rational(1, 2) * (vec.T * hess * vec)[0]).subs(rules)
        return sp.Eq(df, sp.collect(ito_expr, (dt, d1, d2)))

    if not (isinstance(d1, sp.Equality) and isinstance(d2, sp.Equality)):
        raise TypeError("d1 and d2 must be SymPy Equalities of the form Eq(dX, drift*dt + diff*dW).")
    if sym is None or len(sym) != 2 or dz is None or len(dz) != 2:
        raise ValueError("'sym' and 'dz' must each be 2-element sequences.")

    rules = {
        dz[0] ** 2: dt,
        dz[1] ** 2: dt,
        dz[0] * dz[1]: rho * dt,
        dt**2: 0,
        dz[0] * dt: 0,
        dz[1] * dt: 0,
    }
    grad = sp.Matrix(sp.diff(f(t, sym[0], sym[1]), ((t, sym[0], sym[1]), 1)))
    hess = sp.Matrix(sp.diff(f(t, sym[0], sym[1]), ((t, sym[0], sym[1]), 2)))
    vec = sp.Matrix([dt, d1.lhs, d2.lhs])
    ito_expr = sp.expand(
        ((vec.T * grad)[0] + sp.Rational(1, 2) * (vec.T * hess * vec)[0]).subs(
            {d1.lhs: d1.rhs, d2.lhs: d2.rhs}
        )
    ).subs(rules)
    return sp.Eq(df, sp.collect(ito_expr, (dt, dz[0], dz[1])))


def verify_black_scholes_pde(
    v_func: Callable[[sp.Expr, sp.Expr], sp.Expr],
) -> bool:
    """Symbolically verify whether V(t, S) satisfies the Black-Scholes PDE."""
    if not callable(v_func):
        raise TypeError("v_func must be a callable V(t, s).")
    t, s, sigma, r = sp.symbols("t,s,sigma,r")
    pde_residual = (
        sp.diff(v_func(t, s), t)
        + r * s * sp.diff(v_func(t, s), s)
        + sp.Rational(1, 2) * (sigma**2) * (s**2) * sp.diff(v_func(t, s), s, 2)
        - r * v_func(t, s)
    )
    return sp.simplify(pde_residual) == 0


# =============================================================================
# 2. STOCHASTIC PATH SIMULATION (EULER-MARUYAMA & JUMP PROCESSES)
# =============================================================================


def simulate_wiener_path(
    n_steps: int = 1000,
    horizon: float = 1.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Simulate a 1D standard Wiener process trajectory on [0, horizon]."""
    rng = npr.default_rng(seed)
    dt = horizon / n_steps
    increments = np.sqrt(dt) * rng.standard_normal(size=n_steps)
    return np.cumsum(increments)


def simulate_poisson_path(
    intensity: float,
    horizon: float,
    n_steps: int = 500,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Simulate a homogeneous Poisson counting process N(t) with rate 'intensity'."""
    rng = npr.default_rng(seed)
    dt = horizon / n_steps
    arrivals = rng.poisson(intensity * dt, size=n_steps)
    return np.cumsum(arrivals)


def simulate_ito_sde(
    drift: Callable[[float, float], float],
    diffusion: Callable[[float, float], float],
    time_span: Sequence[float],
    n_steps: int,
    x0: float = 0.0,
    n_paths: int = 1,
    plot: bool = False,
    seed: Optional[int] = None,
) -> Union[np.ndarray, go.Figure]:
    """Simulate trajectories of dX_t = a(t, X_t)dt + b(t, X_t)dW_t via Euler-Maruyama."""
    if not (callable(drift) and callable(diffusion)):
        raise TypeError("drift and diffusion must be callables f(t, x).")
    if len(time_span) != 2:
        raise ValueError("time_span must be [t0, tn].")

    rng = npr.default_rng(seed)
    t0, tn = float(time_span[0]), float(time_span[1])
    dt = (tn - t0) / n_steps
    sqrt_dt = np.sqrt(dt)

    paths = np.zeros((n_steps + 1, n_paths, 2), dtype=float)
    paths[0, :, 0] = t0
    paths[0, :, 1] = x0

    for i in range(n_steps):
        t_curr = t0 + i * dt
        x_curr = paths[i, :, 1]
        a_vec = np.array([drift(t_curr, val) for val in x_curr], dtype=float)
        b_vec = np.array([diffusion(t_curr, val) for val in x_curr], dtype=float)
        dW = rng.normal(0.0, sqrt_dt, size=n_paths)
        paths[i + 1, :, 0] = t_curr + dt
        paths[i + 1, :, 1] = x_curr + a_vec * dt + b_vec * dW

    if not plot:
        return paths

    fig = go.Figure()
    for m_idx in range(n_paths):
        fig.add_trace(
            go.Scatter(x=paths[:, m_idx, 0], y=paths[:, m_idx, 1], mode="lines")
        )
    fig.update_layout(
        title=dict(font=dict(color="Navy", size=24), text="<b>Simulated Itô Trajectories</b>", x=0.5),
        xaxis_title="Time",
        yaxis_title="State X(t)",
        showlegend=False,
    )
    return fig


# =============================================================================
# 3. DISCRETE-TIME BINOMIAL TREE & DYNAMIC REPLICATION
# =============================================================================


def binomial_lattice(p0: float, gross_returns: Sequence[float], periods: int) -> List[np.ndarray]:
    """Generate full non-recombining state evolution up to 'periods'."""
    cf = [np.array([p0], dtype=float)]
    r_arr = np.array([gross_returns], dtype=float)
    n_states = len(gross_returns)
    for i in range(periods):
        cfi = np.kron(cf[-1], r_arr).reshape((n_states**i, n_states))
        cf.append(cfi)
    return cf


def replicate_contingent_claim(
    cf_asset1: List[np.ndarray],
    cf_asset2: List[np.ndarray],
    terminal_payoff: np.ndarray,
    return_tree: bool = False,
    round_decimals: Optional[int] = None,
) -> Union[float, List[np.ndarray]]:
    """Price a contingent claim via backward dynamic portfolio replication."""
    if len(cf_asset1) != len(cf_asset2) or len(cf_asset1[-1].flatten()) != len(terminal_payoff):
        raise ValueError("Incompatible lattice dimensions between underlying assets and terminal payoff.")

    cfx_history = [np.asarray(terminal_payoff)]
    for i in range(len(cf_asset1) - 1, 0, -1):
        cf1, cf2 = cf_asset1[i], cf_asset2[i]
        p1, p2 = cf_asset1[i - 1].flatten(), cf_asset2[i - 1].flatten()
        cfx = np.asarray(cfx_history[-1]).reshape(len(cfx_history[-1]) // 2, 2)
        prices = []
        for a, b, c, d, payoff_pair in zip(cf1, cf2, p1, p2, cfx):
            payoff_mat = np.hstack([a.reshape(2, 1), b.reshape(2, 1)])
            inv_mat = (
                la.inv(payoff_mat)
                if payoff_mat.dtype != np.dtype("O")
                else sp.Matrix(payoff_mat) ** (-1)
            )
            price_vec = np.array([[c, d]]) if payoff_mat.dtype == np.dtype("O") else np.array([c, d])
            val = (price_vec @ inv_mat @ np.array([[payoff_pair[0]], [payoff_pair[1]]]))[0]
            prices.append(val)
        arr_prices = np.array(prices)
        if round_decimals is not None:
            arr_prices = np.round(arr_prices, round_decimals)
        cfx_history.append(arr_prices)

    if return_tree:
        return [cfx_history[-1]] + [
            np.asarray(c).reshape(len(c) // 2, 2) for c in cfx_history[::-1][1:]
        ]
    return float(cfx_history[-1][0])


def plot_asset_tree(
    cf_per1: List[np.ndarray],
    cf_per2: Optional[List[np.ndarray]] = None,
    fig_size: Tuple[int, int] = (700, 700),
    label_offset: float = 0.75,
    branch_spacing: float = 4.0,
    round_decimals: Optional[int] = 2,
) -> go.Figure:
    """Visualize a multi-period discrete state tree for one or two assets."""
    periods = len(cf_per1)
    has_second = cf_per2 is not None
    if has_second and periods != len(cf_per2):
        raise ValueError("Both asset trees must have the same number of periods.")
    if periods < 2:
        raise ValueError("Number of periods must be at least 2.")

    n_states = cf_per1[1].shape[1]
    y_coords = [
        np.arange(
            -(branch_spacing / 2) * n_states**periods + branch_spacing,
            (branch_spacing / 2) * n_states**periods + branch_spacing,
            branch_spacing,
        )
    ]
    for t in range(periods):
        y_coords.insert(0, y_coords[0].reshape([n_states ** (periods - t - 1), n_states]).mean(1))

    annotations = []
    fig = go.Figure()

    def _add_nodes(cf_list: List[np.ndarray], offset: float = 0.0, draw_lines: bool = True) -> None:
        for i in range(periods - 1, 0, -1):
            cf = cf_list[i]
            n_nodes = len(cf)
            parent_y = y_coords[i - 1]
            child_y = y_coords[i]
            k = n_states * n_nodes
            for branch in cf:
                d = parent_y[(k - 1) // n_states]
                for val in branch:
                    u = child_y[k - 1]
                    if draw_lines:
                        fig.add_trace(
                            go.Scatter(
                                x=[i - 1, i], y=[d, u], mode="lines", line_color="Red", hoverinfo="skip"
                            )
                        )
                    txt = (
                        val
                        if isinstance(val, str)
                        else str(np.round(val, round_decimals))
                        if round_decimals is not None
                        else str(val)
                    )
                    annotations.append(
                        dict(
                            x=i,
                            y=u + offset,
                            text=txt,
                            font_size=14,
                            showarrow=False,
                            bgcolor="WhiteSmoke",
                            bordercolor="Black",
                            borderwidth=1.5,
                        )
                    )
                    k -= 1

    _add_nodes(cf_per1, label_offset if has_second else 0.0, True)
    if has_second and cf_per2 is not None:
        _add_nodes(cf_per2, -label_offset, False)

    annotations.append(
        dict(
            x=0,
            y=y_coords[0][0] + (label_offset if has_second else 0.0),
            text=str(cf_per1[0][0]),
            font_size=14,
            showarrow=False,
            bgcolor="WhiteSmoke",
            bordercolor="Black",
            borderwidth=1.5,
        )
    )
    if has_second and cf_per2 is not None:
        annotations.append(
            dict(
                x=0,
                y=y_coords[0][0] - label_offset,
                text=str(cf_per2[0][0]),
                font_size=14,
                showarrow=False,
                bgcolor="WhiteSmoke",
                bordercolor="Black",
                borderwidth=1.5,
            )
        )

    fig.update_layout(
        height=fig_size[0],
        width=fig_size[1],
        showlegend=False,
        annotations=annotations,
        yaxis=dict(zeroline=False, showgrid=False, showticklabels=False),
        xaxis=dict(tickvals=np.arange(periods + 1), tickfont_size=14, zeroline=False, showgrid=False, title_text="Period"),
        title=dict(text="Contingent Claim Lattice", x=0.5, y=0.92, font=dict(size=20, color="Navy")),
        plot_bgcolor="White",
    )
    return fig


def price_european_binomial_replication(
    s0: float,
    strike: float,
    sigma: float,
    r: float,
    maturity: float,
    n_steps: int,
    call: bool = True,
    return_tree: bool = False,
) -> Union[float, List[np.ndarray]]:
    """Price a European option via dynamic replication on a binomial lattice."""
    dt = maturity / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = np.exp(-sigma * np.sqrt(dt))
    gross_r = np.exp(r * dt)

    def _terminal_stock(node_idx: int) -> float:
        down_count = bin(node_idx).count("1")
        return s0 * (u ** (n_steps - down_count)) * (d**down_count)

    terminal_s = np.array([_terminal_stock(k) for k in range(2**n_steps)])
    payoff = np.maximum((1 if call else -1) * (terminal_s - strike), 0.0)
    return replicate_contingent_claim(
        binomial_lattice(s0, [u, d], n_steps),
        binomial_lattice(1.0, [gross_r, gross_r], n_steps),
        payoff,
        return_tree=return_tree,
    )


def price_european_binomial_rn(
    s0: float,
    strike: float,
    sigma: float,
    r: float,
    maturity: float,
    n_steps: int,
    div_yield: float = 0.0,
    call: bool = True,
    precision: int = 40,
) -> float:
    """Price a European option (with continuous dividend yield) using arbitrary-precision binomial expansion."""
    dt = maturity / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = np.exp(-sigma * np.sqrt(dt))
    gross_r = np.exp(r * dt)
    q = (gross_r * np.exp(-div_yield * dt) - d) / (u - d)

    s_nodes = s0 * (u ** np.arange(n_steps, -1, -1)) * (d ** np.arange(n_steps + 1))
    payoffs = np.maximum((1 if call else -1) * (s_nodes - strike), 0.0)

    expected_val = sum(
        (math.comb(n_steps, int(k)))
        * (sp.Pow(q, int(k)).evalf(precision))
        * (sp.Pow(1 - q, n_steps - int(k)).evalf(precision))
        * float(c)
        for k, c in zip(np.arange(n_steps, -1, -1), payoffs)
    )
    return float(expected_val / (gross_r**n_steps))


# =============================================================================
# 4. ANALYTICAL BLACK-SCHOLES-MERTON PRICING & GREEKS (VANILLA & EXOTICS)
# =============================================================================


def bs_european_price(
    s0: float,
    strike: float,
    sigma: float,
    r: float,
    maturity: float,
    div_yield: float = 0.0,
    call: bool = True,
) -> float:
    """Analytical Black-Scholes-Merton price for European options (with optional dividend/foreign yield)."""
    d1 = (np.log(s0 / strike) + (r - div_yield + 0.5 * sigma**2) * maturity) / (
        sigma * np.sqrt(maturity)
    )
    d2 = d1 - sigma * np.sqrt(maturity)
    if call:
        return float(
            s0 * np.exp(-div_yield * maturity) * stats.norm.cdf(d1)
            - strike * np.exp(-r * maturity) * stats.norm.cdf(d2)
        )
    return float(
        strike * np.exp(-r * maturity) * stats.norm.cdf(-d2)
        - s0 * np.exp(-div_yield * maturity) * stats.norm.cdf(-d1)
    )


def bs_greeks(
    s0: float,
    strike: float,
    sigma: float,
    r: float,
    maturity: float,
    call: bool = True,
) -> dict[str, float]:
    """Compute exact analytical sensitivities (Delta, Gamma, Theta, Vega) for a European option."""
    sqrt_t = np.sqrt(maturity)
    d1 = (np.log(s0 / strike) + (r + 0.5 * sigma**2) * maturity) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf_d1 = stats.norm.pdf(d1)

    delta_val = stats.norm.cdf(d1) - (0.0 if call else 1.0)
    gamma_val = pdf_d1 / (sigma * s0 * sqrt_t)
    vega_val = s0 * pdf_d1 * sqrt_t
    theta_val = -s0 * pdf_d1 * sigma / (2.0 * sqrt_t) + (
        (-1.0 if call else 1.0) * r * strike * np.exp(-r * maturity) * stats.norm.cdf(
            d2 if call else -d2
        )
    )
    return {
        "delta": float(delta_val),
        "gamma": float(gamma_val),
        "theta": float(theta_val),
        "vega": float(vega_val),
    }


def bs_chooser_price(
    s0: float, strike: float, sigma: float, r: float, t_choice: float, maturity: float
) -> float:
    """Analytical price of a simple European chooser option via put-call parity decomposition."""
    return bs_european_price(s0, strike, sigma, r, maturity, call=True) + bs_european_price(
        s0, strike * np.exp(-r * (maturity - t_choice)), sigma, r, t_choice, call=False
    )


def bs_gap_price(
    s0: float,
    payoff_strike: float,
    trigger_strike: float,
    sigma: float,
    r: float,
    maturity: float,
    call: bool = True,
) -> float:
    """Analytical price of a European gap option (payoff K1, trigger K2)."""
    d1 = (np.log(s0 / trigger_strike) + (r + 0.5 * sigma**2) * maturity) / (
        sigma * np.sqrt(maturity)
    )
    d2 = d1 - sigma * np.sqrt(maturity)
    if call:
        return float(s0 * stats.norm.cdf(d1) - payoff_strike * np.exp(-r * maturity) * stats.norm.cdf(d2))
    return float(
        payoff_strike * np.exp(-r * maturity) * stats.norm.cdf(-d2) - s0 * stats.norm.cdf(-d1)
    )


def bs_compound_price(
    s0: float,
    strike_compound: float,
    strike_underlying: float,
    sigma: float,
    r: float,
    t1: float,
    t2: float,
    call: bool = True,
    on_call: bool = True,
) -> float:
    """Analytical Geske formula for European compound options (option on an option)."""
    a1 = (np.log(s0 / strike_compound) + (r + 0.5 * sigma**2) * t1) / (sigma * np.sqrt(t1))
    a2 = a1 - sigma * np.sqrt(t1)
    b1 = (np.log(s0 / strike_underlying) + (r + 0.5 * sigma**2) * t2) / (sigma * np.sqrt(t2))
    b2 = b1 - sigma * np.sqrt(t2)

    s1 = 1 if call else -1
    s2 = 1 if on_call else -1
    corr = s1 * np.sqrt(t1 / t2)
    cov_mat = [[1.0, corr], [corr, 1.0]]

    m1 = stats.multivariate_normal.cdf([s1 * s2 * a1, s2 * b1], mean=[0.0, 0.0], cov=cov_mat)
    m2 = stats.multivariate_normal.cdf([s1 * s2 * a2, s2 * b2], mean=[0.0, 0.0], cov=cov_mat)
    return float(
        s1 * s2 * s0 * m1
        - s1 * s2 * strike_underlying * np.exp(-r * t2) * m2
        - s1 * strike_compound * np.exp(-r * t1) * stats.norm.cdf(s1 * s2 * a2)
    )


def bs_geometric_asian_price(
    s0: float, strike: float, sigma: float, r: float, maturity: float, call: bool = True
) -> float:
    """Analytical Kemna-Vorst closed-form price for continuous geometric-average Asian options."""
    sigma_g = sigma / np.sqrt(3.0)
    b = 0.5 * (r - 0.5 * sigma_g**2)
    d1 = (np.log(s0 / strike) + (b + 0.5 * sigma_g**2) * maturity) / (sigma_g * np.sqrt(maturity))
    d2 = d1 - sigma_g * np.sqrt(maturity)
    if call:
        return float(
            s0 * np.exp((b - r) * maturity) * stats.norm.cdf(d1)
            - strike * np.exp(-r * maturity) * stats.norm.cdf(d2)
        )
    return float(
        strike * np.exp(-r * maturity) * stats.norm.cdf(-d2)
        - s0 * np.exp((b - r) * maturity) * stats.norm.cdf(-d1)
    )


# =============================================================================
# 5. FINITE-DIFFERENCE PDE SOLVER (TRANSFORMED HEAT EQUATION THETA-SCHEME)
# =============================================================================


def price_european_fd_pde(
    s0: float,
    strike: float,
    r: float,
    sigma: float,
    maturity: float,
    theta: float = 0.5,
    call: bool = True,
    y_min: float = -5.0,
    y_max: float = 3.0,
    n_time: int = 2000,
    n_space: int = 500,
) -> float:
    """
    Solve the Black-Scholes PDE via log-space transformation to the heat equation
    using a tridiagonal theta-scheme (theta=0.5 corresponds to Crank-Nicolson).
    """
    y0 = np.log(s0 / strike)
    k = 2.0 * r / (sigma**2)
    tau_max = 0.5 * (sigma**2) * maturity

    dy = (y_max - y_min) / n_space
    dtau = tau_max / n_time
    lam = dtau / (dy**2)

    y_interior = np.linspace(y_min + dy, y_max - dy, n_space - 1)
    sign = 1 if call else -1
    w_curr = np.maximum(
        np.exp(0.5 * y_interior * (k + sign)) - np.exp(0.5 * y_interior * (k - sign)), 0.0
    )

    # Banded tridiagonal system A_theta * w_{j+1} = B_theta * w_j
    ab = np.zeros((3, n_space - 1), dtype=float)
    ab[0, 1:] = -theta * lam
    ab[1, :] = 1.0 + 2.0 * theta * lam
    ab[2, :-1] = -theta * lam

    b_main = 1.0 - 2.0 * (1.0 - theta) * lam
    b_off = (1.0 - theta) * lam

    for _ in range(n_time):
        rhs = b_main * w_curr
        rhs[1:] += b_off * w_curr[:-1]
        rhs[:-1] += b_off * w_curr[1:]
        w_curr = sla.solve_banded((1, 1), ab, rhs)

    left_bc = 0.0 if call else np.exp(0.5 * y_min * (k - 1.0) + 0.25 * tau_max * ((k - 1.0) ** 2))
    right_bc = np.exp(0.5 * y_max * (k + 1.0) + 0.25 * tau_max * ((k + 1.0) ** 2)) if call else 0.0

    w_full = np.concatenate(([left_bc], w_curr, [right_bc]))
    y_full = np.linspace(y_min, y_max, n_space + 1)
    u_interp = sin.interp1d(y_full, w_full, kind="cubic")

    return float(
        np.exp(-0.5 * y0 * (k - 1.0) - 0.25 * tau_max * ((k + 1.0) ** 2)) * strike * u_interp(y0)
    )


# =============================================================================
# 6. VARIANCE-REDUCED MONTE CARLO & LONGSTAFF-SCHWARTZ (LSM)
# =============================================================================


def generate_standard_normals(
    n_steps: int,
    n_paths: int,
    antithetic: bool = True,
    moment_matching: bool = True,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate variance-reduced standard normal variates of shape (n_steps + 1, n_paths)."""
    rng = npr.default_rng(seed)
    if antithetic:
        if n_paths % 2 != 0:
            raise ValueError("n_paths must be even when antithetic=True.")
        half = rng.standard_normal((n_steps + 1, n_paths // 2))
        sn = np.concatenate((half, -half), axis=1)
    else:
        sn = rng.standard_normal((n_steps + 1, n_paths))

    if moment_matching:
        sn = (sn - sn.mean()) / sn.std()
    return sn


def _simulate_gbm_paths(
    s0: float,
    r: float,
    sigma: float,
    maturity: float,
    n_paths: int,
    n_steps: int,
    antithetic: bool = True,
    moment_matching: bool = True,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Simulate risk-neutral Geometric Brownian Motion paths."""
    paths = np.zeros((n_steps + 1, n_paths), dtype=float)
    paths[0] = s0
    sn = generate_standard_normals(n_steps, n_paths, antithetic, moment_matching, seed)
    dt = maturity / n_steps
    drift = (r - 0.5 * sigma**2) * dt
    vol = sigma * np.sqrt(dt)
    for t in range(1, n_steps + 1):
        paths[t] = paths[t - 1] * np.exp(drift + vol * sn[t])
    return paths


def mc_european_price(
    s0: float,
    strike: float,
    r: float,
    sigma: float,
    maturity: float,
    n_paths: int = 50_000,
    n_steps: int = 50,
    call: bool = True,
    dynamic: bool = True,
    antithetic: bool = True,
    moment_matching: bool = True,
    seed: Optional[int] = None,
) -> float:
    """Monte Carlo valuation of European options with variance reduction."""
    if dynamic:
        s_paths = _simulate_gbm_paths(
            s0, r, sigma, maturity, n_paths, n_steps, antithetic, moment_matching, seed
        )
        s_terminal = s_paths[-1]
    else:
        sn = generate_standard_normals(1, n_paths, antithetic, moment_matching, seed)[1]
        s_terminal = s0 * np.exp((r - 0.5 * sigma**2) * maturity + sigma * np.sqrt(maturity) * sn)

    payoffs = np.maximum(s_terminal - strike, 0.0) if call else np.maximum(strike - s_terminal, 0.0)
    return float(np.exp(-r * maturity) * np.mean(payoffs))


def mc_gap_price(
    s0: float,
    payoff_strike: float,
    trigger_strike: float,
    r: float,
    sigma: float,
    maturity: float,
    n_paths: int = 50_000,
    n_steps: int = 50,
    call: bool = True,
    antithetic: bool = True,
    moment_matching: bool = True,
    seed: Optional[int] = None,
) -> float:
    """Monte Carlo valuation of European gap options (payoff K1, trigger K2)."""
    s_paths = _simulate_gbm_paths(
        s0, r, sigma, maturity, n_paths, n_steps, antithetic, moment_matching, seed
    )
    s_t = s_paths[-1]
    if call:
        payoffs = np.where(s_t > trigger_strike, s_t - payoff_strike, 0.0)
    else:
        payoffs = np.where(s_t < trigger_strike, payoff_strike - s_t, 0.0)
    return float(np.exp(-r * maturity) * np.mean(payoffs))


def mc_chooser_price(
    s0: float,
    strike: float,
    r: float,
    sigma: float,
    t_choice: float,
    maturity: float,
    n_paths: int = 50_000,
    n_steps: int = 50,
    antithetic: bool = True,
    moment_matching: bool = True,
    seed: Optional[int] = None,
) -> float:
    """Monte Carlo valuation of European chooser options."""
    choice_idx = int(np.quantile(np.arange(n_steps + 1), t_choice / maturity, method="nearest"))
    s_paths = _simulate_gbm_paths(
        s0, r, sigma, maturity, n_paths, n_steps, antithetic, moment_matching, seed
    )
    payoffs = np.where(
        s_paths[choice_idx] >= strike,
        np.maximum(s_paths[-1] - strike, 0.0),
        np.maximum(strike - s_paths[-1], 0.0),
    )
    return float(np.exp(-r * maturity) * np.mean(payoffs))


def mc_asian_price(
    s0: float,
    strike: float,
    r: float,
    sigma: float,
    maturity: float,
    n_paths: int = 50_000,
    n_steps: int = 50,
    call: bool = True,
    antithetic: bool = True,
    moment_matching: bool = True,
    seed: Optional[int] = None,
) -> float:
    """Monte Carlo valuation of arithmetic-average Asian options."""
    s_paths = _simulate_gbm_paths(
        s0, r, sigma, maturity, n_paths, n_steps, antithetic, moment_matching, seed
    )
    avg_price = np.mean(s_paths, axis=0)
    payoffs = np.maximum(avg_price - strike, 0.0) if call else np.maximum(strike - avg_price, 0.0)
    return float(np.exp(-r * maturity) * np.mean(payoffs))


def mc_american_lsm(
    s0: float,
    strike: float,
    sigma: float,
    r: float,
    maturity: float,
    n_paths: int = 50_000,
    n_steps: int = 50,
    poly_degree: int = 7,
    call: bool = False,
    antithetic: bool = True,
    moment_matching: bool = True,
    seed: Optional[int] = None,
) -> float:
    """
    Longstaff-Schwartz (LSM) Least-Squares Monte Carlo for American options.
    Approximates conditional continuation value E[V_{t+1} | S_t] via polynomial regression.
    """
    dt = maturity / n_steps
    disc = np.exp(-r * dt)
    s_paths = _simulate_gbm_paths(
        s0, r, sigma, maturity, n_paths, n_steps, antithetic, moment_matching, seed
    )
    intrinsic = np.maximum(s_paths - strike, 0.0) if call else np.maximum(strike - s_paths, 0.0)

    cashflows = np.copy(intrinsic)
    for t in range(n_steps - 1, 0, -1):
        itm = intrinsic[t] > 0
        if np.any(itm):
            reg = np.polyfit(s_paths[t, itm], cashflows[t + 1, itm] * disc, poly_degree)
            continuation = np.polyval(reg, s_paths[t, itm])
            exercise = intrinsic[t, itm] > continuation
            cashflows[t, itm] = np.where(exercise, intrinsic[t, itm], cashflows[t + 1, itm] * disc)
            cashflows[t, ~itm] = cashflows[t + 1, ~itm] * disc
        else:
            cashflows[t] = cashflows[t + 1] * disc

    return float(disc * np.mean(cashflows[1]))
