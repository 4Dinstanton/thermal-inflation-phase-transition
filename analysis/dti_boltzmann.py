#!/usr/bin/env python3
"""Consistent Boltzmann background, wall acceleration, and GW pipeline for Double Thermal Inflation.

Units:
  Energies / masses / temperatures / VEVs : TeV
  Time / length                           : TeV^-1
  Frequencies                             : Hz

Key features:
  1. Exact Debye-resummed O(3) bounce tables from our portalBounce (Set8) solver:
       - Stage 2 (m_phi = 1 TeV, m_{b,0} = 1 TeV): (T_{n,2}, beta_2/H_*) vs V_0'
       - Stage 1 (m_S, m_{b,0,S} = m_S): exact scale-invariant (T_{n,1}/m_S, beta_1/H_*)
         as a function of s_0 alone (since T/H ~ M_Pl / s_0 is independent of m_S).
  2. Bubble-wall acceleration with either:
       - 'opaque'  : full reflection pressure P = (8/3) gamma^2 rho_c (analytic kappa = u/x)
       - 'partial' : exact kinetic LO integral combining elastic reflection (p_z' < Delta M)
                     and Bödeker-Moore transmission (p_z' > Delta M) over Bose/Fermi baths.
  3. Full 4-component Boltzmann ODE integration in N = ln(a):
       rho_r, rho_M (modulus), rho_S (stage-1 flaton), rho_phi (stage-2 flaton)
     with physical decay widths Gamma_S = C_S m_S^3 / (32 pi s_0^2),
     Gamma_phi = C_phi m_phi^3 / (32 pi v^2), modulus kicks at both exits, and
     consistent energy partition q_2 = kappa_phi at Stage 2.
  4. Two-component GW spectrum (Lewicki-Vaskonen U(1) scalar-wall + bulk-flow reflected-shell
     templates), exact numerical redshifting through the integrated history, Stage-1 remnant,
     and 4-year BBO / DECIGO SNR and PLI curves (Yagi-Seto noise).
"""
from __future__ import annotations

import math
import numpy as np
from scipy.integrate import solve_ivp

# ---------------------------------------------------------------------------
# Fundamental constants (TeV units)
# ---------------------------------------------------------------------------
MPL = 2.435e15          # Reduced Planck mass [TeV]
G_STAR = 100.0          # Relativistic DOF in thermal era
A_RAD = math.pi**2 * G_STAR / 30.0
TEV2HZ = 1.519267e27    # 1 TeV -> s^-1
T0_CMB = 2.348e-16      # CMB temperature today [TeV]
GS0 = 3.91              # Entropy DOF today
H100 = 3.2408e-18       # 100 km/s/Mpc [s^-1]
TOBS_4YR = 4.0 * 3.15576e7

# Bath content matching main_DTI_revised.tex Table I (Set8 Debye bath)
NB_BATH = 20.0
NF_BATH = 20.0
G_BATH = 1.09
NC_BATH = NB_BATH + (7.0 / 8.0) * NF_BATH  # 37.5

# ---------------------------------------------------------------------------
# Exact Debye-resummed O(3) bounce tables (computed with portalBounce / Set8)
# ---------------------------------------------------------------------------
# Stage 2: m_phi = 1 TeV, m_{b,0} = 1 TeV, nB = nF = 20, g = 1.09, g_g = 1.05
_V2_TAB = np.array([5.0e5, 4.5e6, 5.0e7, 5.0e9, 1.25e13, 2.5e23])
_T2_TAB = np.array([1.825, 1.817, 1.809, 1.792, 1.776, 1.662])
_B2_TAB = np.array([1076.0, 1056.0, 1035.0, 995.0, 928.0, 749.0])

# Stage 1: m_{b,0,S} = m_S, nB = nF = 20, g = 1.09, g_g = 1.05
# Exact scale invariance: T_n1 / m_S and beta_1 / H_* depend only on s_0 [TeV]
# (verified with bounce_action_set8 at m_S = 2, 3, 5 PeV across s_0 = 5e8..5e10 TeV).
_S0_TAB = np.array([5.0e6, 5.0e7, 5.0e8, 5.0e9, 5.0e10, 5.0e11])
_TN1_OVER_MS_TAB = np.array([1.7627, 1.7445, 1.7257, 1.7061, 1.6859, 1.6650])
_B1_TAB = np.array([927.7, 888.5, 850.6, 814.2, 781.0, 749.0])


def _log_interp(x: float, xs: np.ndarray, ys: np.ndarray) -> float:
    lx = math.log10(max(float(x), 1e-300))
    lxs = np.log10(xs)
    if lx <= lxs[0]:
        return float(ys[0] + (ys[1] - ys[0]) / (lxs[1] - lxs[0]) * (lx - lxs[0]))
    if lx >= lxs[-1]:
        return float(ys[-1] + (ys[-1] - ys[-2]) / (lxs[-1] - lxs[-2]) * (lx - lxs[-1]))
    return float(np.interp(lx, lxs, ys))


def stage2_bounce(V0p: float) -> tuple[float, float]:
    """Return (T_{n,2} [TeV], beta_2/H_*) for m_phi = 1 TeV."""
    V = max(float(V0p), 5.0e5)
    return _log_interp(V, _V2_TAB, _T2_TAB), _log_interp(V, _V2_TAB, _B2_TAB)


def stage1_bounce(s0: float, mS: float = 3000.0) -> tuple[float, float]:
    """Return exact (T_{n,1} [TeV], beta_1/H_*) for Stage 1 with m_{b,0,S} = m_S."""
    tn_ratio = _log_interp(s0, _S0_TAB, _TN1_OVER_MS_TAB)
    bH = _log_interp(s0, _S0_TAB, _B1_TAB)
    return mS * tn_ratio, bH


# ---------------------------------------------------------------------------
# Bubble-wall dynamics (opaque reflection vs exact partial transmission)
# ---------------------------------------------------------------------------
def kappa_wall_opaque(V: float, T: float, bH: float, m: float, vev: float,
                      csig: float = 2.0 / 3.0,
                      betaR: float = (8.0 * math.pi) ** (1.0 / 3.0)) -> tuple[float, float, float]:
    """Analytic constant-tension wall with opaque reflection friction P = (8/3) gamma^2 rho_c.

    Returns (kappa, gamma_eq, gamma_coll).
    """
    rho_c = (math.pi**2 / 30.0) * NC_BATH * T**4
    g_eq = math.sqrt(V / ((8.0 / 3.0) * rho_c))
    sig = csig * m * vev**2
    H = math.sqrt(V / 3.0) / MPL
    R_coll = betaR / (bH * H)
    R_acc = 3.0 * sig * g_eq / V
    x = R_coll / R_acc
    if x < 1.0e-3:
        u = x
        kap = 1.0 - 0.6 * x**2
    else:
        u = 1.0 / math.tanh(3.0 * x) - 1.0 / (3.0 * x)
        kap = u / x
    return min(1.0, kap), g_eq, g_eq * u


# Precompute Gauss-Laguerre-like grid in y = p/T for fast partial-transmission pressure
_Y_GRID = np.geomspace(1e-3, 35.0, 260)
_FB_GRID = 1.0 / np.expm1(_Y_GRID)
_FF_GRID = 1.0 / (np.exp(_Y_GRID) + 1.0)
_DY_WEIGHT = np.gradient(_Y_GRID)


def pressure_lo_exact(gamma: float, T: float, dM: float) -> tuple[float, float]:
    """Exact kinetic LO wall pressure P_refl + P_trans for relativistic incident bath states.

    Valid for gamma >> 1 (v_w -> 1), where incoming wall-frame longitudinal momentum is
    p_z' = gamma * p * (1 + mu), mu in [-1, 1], with reflection for p_z' < dM and
    transmission for p_z' > dM (momentum transfer p_z' - sqrt(p_z'^2 - dM^2)).

    Returns (P_refl, P_trans) in TeV^4.
    """
    if gamma <= 1.0:
        return 0.0, 0.0
    # Dimensionless cutoff u_c = dM / (gamma * T)
    uc = dM / (gamma * T)
    y = _Y_GRID
    # For each y = p/T, s = p_z' / (gamma * T) = y * (1 + mu) runs from 0 to 2*y.
    # Integral over mu in [-1, 1] of s^2 dmu = (1/y) int_0^{2y} s^2 ds
    # Reflection: s in [0, min(2y, uc)] -> (1/y) * [min(2y, uc)^3 / 3]
    s_ref = np.minimum(2.0 * y, uc)
    I_ref = (s_ref**3) / (3.0 * y)

    # Transmission: s in [uc, 2y] (only where 2y > uc)
    # Momentum transfer in units of gamma*T: s - sqrt(s^2 - uc^2)
    # Integral: (1/y) int_{uc}^{2y} s * (s - sqrt(s^2 - uc^2)) ds
    # Antiderivative of s^2 - s*sqrt(s^2 - uc^2) is s^3/3 - (1/3)*(s^2 - uc^2)^{3/2}
    s_hi = np.maximum(2.0 * y, uc)
    I_tr = ((s_hi**3 - uc**3) - np.maximum(s_hi**2 - uc**2, 0.0) ** 1.5) / (3.0 * y)

    # Prefactor: 1/(4 pi^2) * (gamma^2 T^4) * sum_i n_i * int dy y^3 f_i(y) * (2*I_ref or I_tr)
    # Check opaque limit (uc -> inf): I_ref = 8 y^2 / 3 -> 2*I_ref = 16 y^2 / 3
    # Wait: p_z' = gamma * T * s, flux*dp_z = (p_z'/E) * (2 p_z') = 2 gamma^2 T^2 s^2 / y
    # Wait: E = T y, d^3p/(2pi)^3 = T^3/(4pi^2) y^2 dy dmu
    # So P_refl = T^4 gamma^2 / (4 pi^2) * 2 * sum n_i int dy y * f_i(y) * int dmu s^2
    # Check opaque: int dmu s^2 = y^2 * (8/3) -> y * y^2 = y^3 -> 2*(8/3)/(4pi^2) * (2pi^2 rho_c / T^4) = (8/3) gamma^2 rho_c!
    weight_bf = (NB_BATH * _FB_GRID + NF_BATH * _FF_GRID) * y * _DY_WEIGHT
    pref = (gamma**2 * T**4) / (4.0 * math.pi**2)
    P_ref = pref * 2.0 * float(np.sum(weight_bf * I_ref))
    P_tr = pref * float(np.sum(weight_bf * I_tr))
    return P_ref, P_tr


def kappa_wall_partial(V: float, T: float, bH: float, m: float, vev: float,
                       csig: float = 2.0 / 3.0,
                       betaR: float = (8.0 * math.pi) ** (1.0 / 3.0)) -> tuple[float, float, float]:
    """Integrate d(R^2 gamma)/dR = (R^2 / sigma) * (V - P_LO(gamma)) with exact partial transmission.

    Returns (kappa, gamma_eq_eff, gamma_coll).
    """
    dM = G_BATH * vev / math.sqrt(2.0)
    sig = csig * m * vev**2
    H = math.sqrt(V / 3.0) / MPL
    R_coll = betaR / (bH * H)
    # Check opaque g_eq for scale
    rho_c = (math.pi**2 / 30.0) * NC_BATH * T**4
    g_eq_op = math.sqrt(V / ((8.0 / 3.0) * rho_c))
    R0 = 3.0 * sig / V  # initial critical bubble radius scale (gamma ~ 1)

    # First check if P_LO ever reaches V (i.e. terminal boost exists) or wall runs away
    def P_tot(g):
        pr, pt = pressure_lo_exact(g, T, dM)
        return pr + pt

    # Find gamma_eq_eff if it exists below runaway boost
    g_run = R_coll * V / (3.0 * sig)
    if P_tot(min(g_run, 1e12)) < V:
        # Check if peak of P_LO (near gamma ~ 0.5 dM / T) exceeds V
        g_peak = 0.5 * dM / T
        if P_tot(g_peak) < V:
            g_eq_eff = float("inf")
        else:
            lo, hi = 1.0, g_peak
            for _ in range(40):
                mid = math.sqrt(lo * hi)
                if P_tot(mid) < V:
                    lo = mid
                else:
                    hi = mid
            g_eq_eff = math.sqrt(lo * hi)
    else:
        lo, hi = 1.0, min(g_run, 1e12)
        for _ in range(40):
            mid = math.sqrt(lo * hi)
            if P_tot(mid) < V:
                lo = mid
            else:
                hi = mid
        g_eq_eff = math.sqrt(lo * hi)

    # Integrate y = R^2 * gamma from R0 to R_coll in u = ln(R/R0)
    # dy/du = (R^3 / sigma) * (V - P_LO(y/R^2))
    # Easier: integrate gamma(u) directly: dgamma/du = -2*gamma + (R/sigma)*(V - P_LO(gamma))
    u_end = math.log(max(R_coll / R0, 1.01))

    def rhs(u, y):
        R = R0 * math.exp(u)
        g = max(float(y[0]), 1.0)
        p = P_tot(g)
        return [-2.0 * g + (R / sig) * (V - p)]

    sol = solve_ivp(rhs, (0.0, u_end), [1.0], method="Radau", rtol=1e-5, atol=1e-3)
    g_coll = float(sol.y[0, -1])
    # Wall energy fraction: E_wall / E_vac = (4 pi R^2 sigma gamma) / ((4/3) pi R^3 V) = 3 sigma gamma / (R V)
    kap = min(1.0, 3.0 * sig * g_coll / (R_coll * V))
    return kap, g_eq_eff, g_coll


# ---------------------------------------------------------------------------
# GW templates (Lewicki & Vaskonen 2020) and Yagi-Seto BBO / DECIGO SNR
# ---------------------------------------------------------------------------
LV_PARAMS = {
    "u1": dict(A=0.0363, wbar=0.81, a=2.54, b=2.24, c=2.30, wd=0.13, d=0.93),
    "bulk": dict(A=0.04318, wbar=0.56, a=1.05, b=2.10, c=1.16, wd=None, d=None),
}


def lv_shape(x_over_beta: np.ndarray, params: dict) -> np.ndarray:
    a, b, c, A_, wb = params["a"], params["b"], params["c"], params["A"], params["wbar"]
    y = x_over_beta / wb
    core = A_ * (a + b) ** c / (b * y ** (-a / c) + a * y ** (b / c)) ** c
    if params["wd"] is not None:
        d, wd = params["d"], params["wd"]
        core *= (1.0 + (x_over_beta / wd) ** (d - a)) / (1.0 + (wb / wd) ** (d - a))
    return core


def Sn_BBO(f: np.ndarray) -> np.ndarray:
    return 2.00e-49 * f**2 + 4.58e-49 + 1.26e-52 * f**-4


def Sn_DECIGO(f: np.ndarray) -> np.ndarray:
    fp = 7.36
    return 7.05e-48 * (1.0 + (f / fp) ** 2) + 4.8e-51 * f**-4 / (1.0 + (f / fp) ** 2) + 5.33e-52 * f**-4


def h2Omega_noise(f: np.ndarray, Sn_fn) -> np.ndarray:
    return 2.0 * math.pi**2 / (3.0 * H100**2) * f**3 * Sn_fn(f)


FGRID = np.logspace(-4, 3, 1400)
NOISE = {"BBO": h2Omega_noise(FGRID, Sn_BBO), "DECIGO": h2Omega_noise(FGRID, Sn_DECIGO)}


def compute_snr(h2Om: np.ndarray, det: str, tobs: float = TOBS_4YR) -> float:
    integrand = (h2Om / NOISE[det]) ** 2
    return float(math.sqrt(2.0 * tobs * np.trapz(integrand, FGRID)))


def pli_curve(det: str, rho_thr: float = 10.0, tobs: float = TOBS_4YR) -> np.ndarray:
    betas = np.linspace(-8.0, 8.0, 161)
    out = np.zeros_like(FGRID)
    for bt in betas:
        I = float(np.trapz(FGRID ** (2.0 * bt) / NOISE[det] ** 2, FGRID))
        Om = rho_thr / math.sqrt(2.0 * tobs * I) * FGRID**bt
        out = np.maximum(out, Om)
    return out


# ---------------------------------------------------------------------------
# Full 4-component Boltzmann integration through both transitions
# ---------------------------------------------------------------------------
def integrate_history(
    s0: float,
    v: float,
    mS: float = 3000.0,
    mphi: float = 1.0,
    mM: float = 1.0,
    Phi_osc: float = MPL,
    c1: float = 0.1,
    c2: float = 0.1,
    A1: float = 1.0,
    A2: float = 1.0,
    r1: float = 0.0,
    CS: float = 10.0,
    Cphi: float = 10.0,
    wall_mode: str = "opaque",
    want_gw: bool = True,
    return_traj: bool = False,
) -> dict:
    """Integrate the full cosmological background from H = m_M through both exits to final RD."""
    V0 = 0.5 * mS**2 * s0**2
    V0p = 0.5 * mphi**2 * v**2
    out: dict = dict(s0=s0, v=v, mS=mS, mphi=mphi, V0=V0, V0p=V0p, ok=True)
    if V0p >= V0:
        out["ok"] = False
        out["why"] = "V0p>=V0"
        return out

    Tn1, bH1 = stage1_bounce(s0, mS)
    Tn2, bH2 = stage2_bounce(V0p)

    # Wall acceleration and energy partition
    fw1, g1eq, g1coll = kappa_wall_opaque(V0, Tn1, bH1, mS, s0)
    if wall_mode == "partial":
        fw2, g2eq, g2coll = kappa_wall_partial(V0p, Tn2, bH2, mphi, v)
    else:
        fw2, g2eq, g2coll = kappa_wall_opaque(V0p, Tn2, bH2, mphi, v)

    GS = CS * mS**3 / (32.0 * math.pi * s0**2)
    Gphi = Cphi * mphi**3 / (32.0 * math.pi * v**2)
    TdS = (90.0 / (math.pi**2 * G_STAR)) ** 0.25 * math.sqrt(GS * MPL)
    Td_phi = (90.0 / (math.pi**2 * G_STAR)) ** 0.25 * math.sqrt(Gphi * MPL)

    out.update(
        Tn1=Tn1, bH1=bH1, Tn2=Tn2, bH2=bH2,
        fw1=fw1, fw2=fw2, g1eq=g1eq, g1coll=g1coll, g2eq=g2eq, g2coll=g2coll,
        GS=GS, Gphi=Gphi, TdS=TdS, Td_phi=Td_phi, w2=fw2,
    )

    # Initial conditions at H = m_M (radiation dominated, coherent modulus starts oscillating)
    rho_r0 = 3.0 * MPL**2 * mM**2
    rho_M0 = 0.5 * mM**2 * Phi_osc**2
    T_osc = (rho_r0 / A_RAD) ** 0.25
    if T_osc <= Tn1:
        out["ok"] = False
        out["why"] = "T_osc<=Tn1"
        return out

    y0 = np.array([math.log(rho_r0), math.log(rho_M0), -300.0, -300.0])
    vac = [V0, V0p]

    def _sexp(x):
        return math.exp(min(max(float(x), -700.0), 700.0))

    def rhs(N, y):
        rr = _sexp(y[0])
        rM = _sexp(y[1])
        rS = _sexp(y[2])
        rp = _sexp(y[3])
        tot = rr + rM + rS + rp + vac[0] + vac[1]
        H = math.sqrt(tot / 3.0) / MPL
        return [
            -4.0 + (GS * rS + Gphi * rp) / (H * rr),
            -3.0,
            -3.0 - GS / H,
            -3.0 - Gphi / H,
        ]

    def Tof(y):
        return (_sexp(y[0]) / A_RAD) ** 0.25

    def ev1(N, y):
        return Tof(y) - Tn1
    ev1.terminal = True
    ev1.direction = -1

    def ev2(N, y):
        return Tof(y) - Tn2
    ev2.terminal = True
    ev2.direction = -1

    traj_segments = []

    # ---- Segment 1: H = m_M -> T = T_{n,1} ----
    sol1 = solve_ivp(rhs, (0.0, 200.0), y0, events=ev1, method="LSODA", rtol=1e-7, atol=1e-9, dense_output=True)
    if len(sol1.t_events[0]) == 0:
        out["ok"] = False
        out["why"] = "no_stage1"
        return out
    N1c = float(sol1.t_events[0][0])
    y1 = sol1.y_events[0][0].copy()

    # Stage-1 vacuum-domination e-folds N1 from actual trajectory
    Ng1 = np.linspace(0.0, N1c, 1500)
    Yg1 = sol1.sol(Ng1)
    other1 = np.exp(Yg1[0]) + np.exp(Yg1[1]) + np.exp(Yg1[2]) + np.exp(Yg1[3]) + V0p
    vd1 = Ng1[other1 < V0]
    N1_traj = float(N1c - vd1[0]) if len(vd1) else 0.0
    if return_traj:
        traj_segments.append((Ng1, Yg1, V0, V0p))

    rr, rM, rS, rp = [math.exp(v_) for v_ in y1]
    rho_tot_c1 = rr + rM + rS + rp + V0 + V0p
    H_c1 = math.sqrt(rho_tot_c1 / 3.0) / MPL
    ent_before1 = (4.0 / 3.0) * rr / Tn1 * math.exp(3.0 * N1c)

    # Stage-1 exit jump: V0 -> r1*V0 (rad) + (1-r1)*V0 (S matter) + modulus kick
    r1_eff = max(float(r1), 0.0)
    rr += r1_eff * V0
    rS += (1.0 - r1_eff) * V0
    rM += c1**2 * V0**2 * A1 / (2.0 * mM**2 * MPL**2)
    vac[0] = 0.0
    y1_post = np.array([math.log(max(rr, 1e-300)), math.log(max(rM, 1e-300)),
                        math.log(max(rS, 1e-300)), math.log(max(rp, 1e-300))])
    TR1_prompt = Tof(y1_post)

    # ---- Segment 2: Stage-1 exit -> T = T_{n,2} ----
    # Note: for r1 = 0, T starts at Tn1 (> Tn2 for mS >> mphi), rises during MD_S reheating,
    # then cools through Tn2 with direction = -1!
    sol2 = solve_ivp(rhs, (N1c, N1c + 250.0), y1_post, events=ev2, method="LSODA",
                     rtol=1e-7, atol=1e-9, dense_output=True)
    if len(sol2.t_events[0]) == 0:
        out["ok"] = False
        out["why"] = "no_stage2"
        return out
    N2c = float(sol2.t_events[0][0])
    y2 = sol2.y_events[0][0].copy()

    Ng2 = np.linspace(N1c, N2c, 3000)
    Yg2 = sol2.sol(Ng2)
    other2 = np.exp(Yg2[0]) + np.exp(Yg2[1]) + np.exp(Yg2[2]) + np.exp(Yg2[3])
    T_seg2 = (np.exp(Yg2[0]) / A_RAD) ** 0.25
    T_max_between = float(np.max(T_seg2))
    vd2 = Ng2[other2 < V0p]
    N2_traj = float(N2c - vd2[0]) if len(vd2) else 0.0
    if return_traj:
        traj_segments.append((Ng2, Yg2, 0.0, V0p))

    if T_max_between < Tn2 * 1.01:
        out["ok"] = False
        out["why"] = "no_trapping_after_TI1"

    dy2 = rhs(N2c, y2)
    cool2 = -0.25 * dy2[0]  # -d ln T / dN at Stage-2 nucleation
    rr, rM, rS, rp = [math.exp(v_) for v_ in y2]
    rho_tot_c2 = rr + rM + rS + rp + V0p
    H_c2 = math.sqrt(rho_tot_c2 / 3.0) / MPL
    vacfrac2 = V0p / rho_tot_c2
    ent_before2 = (4.0 / 3.0) * rr / Tn2 * math.exp(3.0 * N2c)

    # Stage-2 exit jump: V0p -> (1-fw2)*V0p (reflected shells -> rad) + fw2*V0p (phi matter) + kick
    rr += (1.0 - fw2) * V0p
    rp += fw2 * V0p
    rM += c2**2 * V0p**2 * A2 / (2.0 * mM**2 * MPL**2)
    vac[1] = 0.0
    y2_post = np.array([math.log(max(rr, 1e-300)), math.log(max(rM, 1e-300)),
                        math.log(max(rS, 1e-300)), math.log(max(rp, 1e-300))])

    # ---- Segment 3: Stage-2 exit -> final RD (H < 1e-3 * min(GS, Gphi)) ----
    Gmin = min(GS, Gphi)

    def ev_end(N, y):
        rr_ = _sexp(y[0])
        rM_ = _sexp(y[1])
        rS_ = _sexp(y[2])
        rp_ = _sexp(y[3])
        H_ = math.sqrt((rr_ + rM_ + rS_ + rp_) / 3.0) / MPL
        return math.log(max(H_, 1e-300) / (1.0e-3 * Gmin))
    ev_end.terminal = True
    ev_end.direction = -1

    sol3 = solve_ivp(rhs, (N2c, N2c + 400.0), y2_post, events=ev_end, method="LSODA",
                     rtol=1e-7, atol=1e-9, dense_output=return_traj)
    Ne = float(sol3.t[-1])
    ye = sol3.y[:, -1]
    if return_traj:
        Ng3 = np.linspace(N2c, Ne, 2000)
        Yg3 = sol3.sol(Ng3)
        traj_segments.append((Ng3, Yg3, 0.0, 0.0))

    rr_e, rM_e, rS_e, rp_e = [math.exp(v_) for v_ in ye]
    Te = (rr_e / A_RAD) ** 0.25
    s_e = (4.0 / 3.0) * rr_e / Te
    YM = (rM_e / mM) / s_e

    # Entropy increases
    # Delta1: compare comoving entropy at Stage-2 onset (just before Stage-2 exit) vs before Stage-1 exit
    # (captures both prompt r1 and perturbative S decay before TI2!)
    Delta1 = ent_before2 / ent_before1
    Delta2 = s_e * math.exp(3.0 * Ne) / ent_before2

    out.update(
        N1=N1_traj, N2=N2_traj, N_c1=N1c, N_c2=N2c, N_end=Ne,
        TR1_prompt=TR1_prompt, T_max_between=T_max_between,
        H_c1=H_c1, H_c2=H_c2, vacfrac2=vacfrac2, cool2=cool2,
        Delta1=Delta1, Delta2=Delta2, YM=YM, Te=Te,
    )

    if return_traj:
        N_all = np.concatenate([seg[0] for seg in traj_segments])
        rr_all = np.concatenate([np.exp(seg[1][0]) for seg in traj_segments])
        rM_all = np.concatenate([np.exp(seg[1][1]) for seg in traj_segments])
        rS_all = np.concatenate([np.exp(seg[1][2]) for seg in traj_segments])
        rp_all = np.concatenate([np.exp(seg[1][3]) for seg in traj_segments])
        V1_all = np.concatenate([np.full_like(seg[0], seg[2]) for seg in traj_segments])
        V2_all = np.concatenate([np.full_like(seg[0], seg[3]) for seg in traj_segments])
        out["traj"] = dict(
            N=N_all, rho_r=rr_all, rho_M=rM_all, rho_S=rS_all, rho_phi=rp_all,
            V1=V1_all, V2=V2_all, T=(rr_all / A_RAD) ** 0.25,
        )

    # ---- Gravitational waves (Stage 2 + Stage 1 remnant) ----
    if want_gw:
        D2 = rho_tot_c2 * math.exp(4.0 * (N2c - Ne)) / rr_e
        a_ratio = math.exp(N2c - Ne) * (GS0 / G_STAR) ** (1.0 / 3.0) * T0_CMB / Te
        bH2_eff = bH2 * cool2
        fac2 = 1.67e-5 * (1.0 / bH2_eff) ** 2 * D2 * vacfrac2**2
        f0_unit = bH2_eff * H_c2 * a_ratio * TEV2HZ / (2.0 * math.pi)
        x = FGRID / f0_unit
        cut = 1.0 / (1.0 + (1.0 / (x * bH2_eff)) ** 2)
        spec_w = fac2 * fw2**2 * lv_shape(x, LV_PARAMS["u1"]) * cut
        spec_p = fac2 * (1.0 - fw2) ** 2 * lv_shape(x, LV_PARAMS["bulk"]) * cut
        spec_tot = spec_w + spec_p

        iw = int(np.argmax(spec_w))
        ip = int(np.argmax(spec_tot))
        out.update(
            D2=D2, bH2_eff=bH2_eff,
            gw_wall=spec_w, gw_shell=spec_p, gw_tot=spec_tot,
            gw_peak_wall=float(spec_w[iw]), f_peak_wall=float(FGRID[iw]),
            gw_peak=float(spec_tot[ip]), f_peak=float(FGRID[ip]),
            snr_BBO_wall=compute_snr(spec_w, "BBO"),
            snr_DECIGO_wall=compute_snr(spec_w, "DECIGO"),
            snr_BBO=compute_snr(spec_tot, "BBO"),
            snr_DECIGO=compute_snr(spec_tot, "DECIGO"),
        )

        # Stage-1 remnant (scalar wall dominated -> U(1) template)
        D1 = rho_tot_c1 * math.exp(4.0 * (N1c - Ne)) / rr_e
        a1_ratio = math.exp(N1c - Ne) * (GS0 / G_STAR) ** (1.0 / 3.0) * T0_CMB / Te
        f1_unit = bH1 * H_c1 * a1_ratio * TEV2HZ / (2.0 * math.pi)
        x1 = FGRID / f1_unit
        spec1 = 1.67e-5 * (1.0 / bH1) ** 2 * D1 * fw1**2 * lv_shape(x1, LV_PARAMS["u1"]) / (1.0 + (1.0 / (x1 * bH1)) ** 2)
        out.update(
            gw1_spec=spec1,
            gw1_peak_an=float(1.67e-5 * (1.0 / bH1) ** 2 * D1 * fw1**2 * LV_PARAMS["u1"]["A"]),
            f1_peak_an=float(f1_unit * LV_PARAMS["u1"]["wbar"]),
        )
    return out


if __name__ == "__main__":
    print("=== PeV-scale Double Thermal Inflation Benchmarks (r1 = 0, exact Set8 bounce) ===")
    benchmarks = [
        ("P1 (3 PeV, opaque)",  dict(s0=5.0e9,  v=1.0e7, mS=3000.0, r1=0.0, CS=10.0, Cphi=10.0, wall_mode="opaque")),
        ("P1 (3 PeV, partial)", dict(s0=5.0e9,  v=1.0e7, mS=3000.0, r1=0.0, CS=10.0, Cphi=10.0, wall_mode="partial")),
        ("P2 (3 PeV, opaque)",  dict(s0=5.0e9,  v=1.15e7, mS=3000.0, r1=0.0, CS=10.0, Cphi=10.0, wall_mode="opaque")),
        ("P3 (2 PeV, opaque)",  dict(s0=7.0e9,  v=1.0e7, mS=2000.0, r1=0.0, CS=10.0, Cphi=10.0, wall_mode="opaque")),
        ("P4 (5 PeV, opaque)",  dict(s0=5.0e9,  v=1.0e7, mS=5000.0, r1=0.0, CS=10.0, Cphi=10.0, wall_mode="opaque")),
        ("L1 (1.2 TeV, r1=1)",  dict(s0=3.0e10, v=5.0e6, mS=1.2,    r1=1.0, CS=1.0,  Cphi=1.0,  wall_mode="opaque")),
    ]
    for name, kw in benchmarks:
        o = integrate_history(**kw)
        print(
            f"{name:22s}: ok={o['ok']} N1={o['N1']:4.1f} N2={o['N2']:4.1f} "
            f"Tn1={o['Tn1']:6.1f} b1={o['bH1']:5.0f} TdS={o['TdS']:6.1f} Td={o['Td_phi']:.2f} "
            f"kap={o['fw2']:.3f} YM={o['YM']:.2e} "
            f"peak_w={o['gw_peak_wall']:.1e}@{o['f_peak_wall']:.2f}Hz "
            f"SNRB_w={o['snr_BBO_wall']:5.1f} SNRB={o['snr_BBO']:6.1f} SNRD={o['snr_DECIGO']:4.1f}"
        )
