#!/usr/bin/env python3
"""Generate publication-quality Section II.B figures for the PeV Double Thermal Inflation paper:
  1. dti_pev_bounce.png:
       (a) Full O(3) bounce actions S_3(T)/T vs physical temperature T [TeV] for
           Stage 1 (I -> II) and Stage 2 (II -> III) at benchmark P1 (no I -> III).
       (b) Universal inverse duration beta/H_* and T_n/m_X vs flaton VEV X_0 in {v, s_0}.
  2. dti_pev_percolation.png:
       Narrow-window transition diagnostics — n(T), Gamma/H^4, I/0.34, P/0.7 (top)
       and phase volume fractions (bottom) — defining T_n, T_p, and completion T_c
       for Stage 1 (left, T [PeV]) and Stage 2 (right, T [TeV]) at benchmark P1.
"""
from __future__ import annotations

import math
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from potential.portalPotential import PortalPotential, Set8PhiBath
from analysis.portalBounce import bounce_action_set8

FIG_DIR = os.path.join(REPO, "paper", "Double_step_phase_transition_in_thermal_inflation", "figs")
OUT_BOUNCE = os.path.join(FIG_DIR, "dti_pev_bounce.png")
OUT_PERC = os.path.join(FIG_DIR, "dti_pev_percolation.png")
CACHE_PATH = os.path.join(
    "/Users/lunit_hyukjungkim/.gemini/antigravity-cli/brain/e243c2a6-4c5f-4080-9571-60e989b827e4/scratch",
    "bounce_curves_cache.npz",
)

# Unified Stage / Phase color palette across Figs. 2 and 3
COL_STAGE1 = "#c62828"   # Crimson Red  : Stage 1 (I -> II, S) & Phase II
COL_STAGE2 = "#1565c0"   # Royal Blue   : Stage 2 (II -> III, phi) & Phase III
COL_PHASE1 = "#546e7a"   # Slate Gray   : Phase I (symmetric origin)
COL_BETA   = "#263238"   # Charcoal     : universal beta/H_*
COL_TN     = "#00796b"   # Teal         : universal T_n/m_X

# Distinct diagnostic palette for Fig. 3 top panels (non-clashing with Stage 1/2)
COL_N      = "#7b1fa2"   # Purple       : n(T) and T_n
COL_GAMMA  = "#00838f"   # Cyan-Teal    : Gamma/H^4
COL_I      = "#2e7d32"   # Forest Green : I/0.34
COL_P      = "#ef6c00"   # Amber-Orange : P/0.7 and T_p
COL_TC     = "#263238"   # Charcoal     : completion T_{c_i}

MPL_TEV = 2.435e15

plt.rcParams.update({
    "font.size": 10.6,
    "axes.labelsize": 11.6,
    "axes.titlesize": 11.6,
    "legend.fontsize": 9.2,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "figure.dpi": 180,
    "savefig.dpi": 240,
})


def build_unit_slice(m_ref: float = 1.0, v_ref: float = 1.0e7):
    """Build exact Set8 1D slice for m_{b,0,X} = m_X (scale-invariant in u = T/m_X)."""
    V0 = 0.5 * m_ref**2 * v_ref**2
    pot = PortalPotential(
        V0=V0 / (1.0 - 1.0e-6), v=v_ref, s0=1.0e12, eps=1.0e-6, kappa=None,
        phi_thermal="set8",
        set8=Set8PhiBath(
            nb=20.0, nf=20.0, gB=1.09, gF=1.09, g_gauge=1.05,
            mb2_0=m_ref**2, include_cw=False,
        ),
    )
    sl = pot.slice_phi(0.0)
    T0 = brentq(lambda T: -2.0 * m_ref**2 + pot.set8.d2V_th0(T, 0.0), 1.4 * m_ref, 1.7 * m_ref)
    return pot, sl, T0 / m_ref


def compute_bounce_curves():
    """Compute exact S_3(T)/T across both narrow nucleation region and full thermal range."""
    if os.path.exists(CACHE_PATH):
        z = np.load(CACHE_PATH)
        return float(z["u0"]), z["u_ok"], z["B_ok"], (z["T_12"], z["S_12"]), (z["T_23"], z["S_23"])

    # Narrow universal grid in u = T/m_X for nucleation/percolation & beta/H_*
    _, sl_u, u0 = build_unit_slice(1.0, 1.0e7)
    u_narrow = np.concatenate([
        np.linspace(u0 + 0.003, 1.64, 7),
        np.linspace(1.655, 1.88, 16),
        np.linspace(1.91, 2.05, 4),
    ])
    u_ok, B_ok = [], []
    for u in u_narrow:
        b = bounce_action_set8(sl_u, float(u), 0.0, 1.0e7)
        if b is not None and np.isfinite(b.S) and b.S > 0:
            u_ok.append(float(u))
            B_ok.append(float(b.S / u))
    u_ok = np.array(u_ok)
    B_ok = np.array(B_ok)

    # Wide full-range curves for Stage 1 (I->II) and Stage 2 (II->III) at P1
    mS, s0 = 3000.0, 5.0e9
    mphi, v = 1.0, 1.0e7
    _, sl_S, _ = build_unit_slice(mS, s0)
    _, sl_P, _ = build_unit_slice(mphi, v)

    T_12_grid = np.concatenate([
        np.array([4780.0, 4850.0, 4970.0, 5075.0, 5120.0, 5400.0, 6200.0, 8000.0]),
        np.geomspace(1.1e4, 1.8e6, 16),
    ])
    T_12, S_12 = [], []
    for T in T_12_grid:
        b = bounce_action_set8(sl_S, float(T), 0.0, s0)
        if b is not None and np.isfinite(b.S) and b.S > 0:
            T_12.append(float(T))
            S_12.append(float(b.S / T))

    T_23_grid = np.concatenate([
        np.array([1.602, 1.63, 1.69, 1.744, 1.757, 1.85, 2.1, 2.8]),
        np.geomspace(4.0, 1.55e3, 16),
    ])
    T_23, S_23 = [], []
    for T in T_23_grid:
        b = bounce_action_set8(sl_P, float(T), 0.0, v)
        if b is not None and np.isfinite(b.S) and b.S > 0:
            T_23.append(float(T))
            S_23.append(float(b.S / T))

    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    np.savez(CACHE_PATH, u0=u0, u_ok=u_ok, B_ok=B_ok,
             T_12=np.array(T_12), S_12=np.array(S_12),
             T_23=np.array(T_23), S_23=np.array(S_23))
    return u0, u_ok, B_ok, (np.array(T_12), np.array(S_12)), (np.array(T_23), np.array(S_23))


def solve_nucleation_exact_n(X0_grid: np.ndarray, u_ok: np.ndarray, B_ok: np.ndarray):
    """Solve exact integral nucleation condition n(u_n) = int_{u_n}^inf (du'/u') Gamma/H^4 = 1
    for u_n = T_n/m_X, and evaluate adiabatic beta/H_* = u dB/du (1 - 3/(2B)) - 4 at u_n."""
    spl_logB = CubicSpline(u_ok, np.log(B_ok))
    ug = np.linspace(u_ok[0], u_ok[-1], 12000)
    Bg = np.exp(spl_logB(ug))
    dB_du = Bg * spl_logB(ug, 1)

    # n(u; X0) = (X0_ref / X0)^4 * n(u; X0_ref) since Gamma/H^4 propto X0^{-4}
    X0_ref = 1.0e7
    lgh4_ref = 4.0 * np.log(math.sqrt(6.0) * ug * (MPL_TEV / X0_ref)) + 1.5 * np.log(Bg / (2.0 * math.pi)) - Bg
    # Shift by max to avoid overflow/underflow during integration, then restore in log space
    shift = float(np.max(lgh4_ref))
    f_scaled = np.exp(np.clip(lgh4_ref - shift, -700.0, 0.0)) / ug
    rev = slice(None, None, -1)
    n_scaled = -cumulative_trapezoid(f_scaled[rev], ug[rev], initial=0.0)[rev]
    mask = n_scaled > 0
    ug_m = ug[mask]
    log_n_ref = np.log(n_scaled[mask]) + shift  # monotonically decreasing with u

    # Monotone interpolation: log_n_ref (descending) -> u
    u_interp = PchipInterpolator(log_n_ref[::-1], ug_m[::-1])
    bH_interp = PchipInterpolator(ug, ug * dB_du * (1.0 - 1.5 / Bg) - 4.0)

    # n(u; X0) = 1 <=> log_n_ref(u) = 4 ln(X0 / X0_ref)
    target = 4.0 * np.log(X0_grid / X0_ref)
    un_grid = u_interp(target)
    bH_grid = bH_interp(un_grid)
    return un_grid, bH_grid


def compute_percolation(mX: float, X0: float, u_ok: np.ndarray, B_ok: np.ndarray):
    """Compute exact n(T), Gamma/H^4, I(T), P(T) = exp(-I(T)) in de Sitter thermal inflation."""
    spl = PchipInterpolator(u_ok, np.log(B_ok))
    ug = np.linspace(u_ok[0], u_ok[-1], 8000)
    Sg = np.exp(spl(ug))
    Tg = ug * mX
    H = mX * X0 / (math.sqrt(6.0) * MPL_TEV)

    lgh4 = 4.0 * np.log(Tg / H) + 1.5 * np.log(Sg / (2.0 * math.pi)) - Sg
    gh4 = np.exp(np.clip(lgh4, -700.0, 700.0))

    rev = slice(None, None, -1)
    def int_upper(y):
        return -cumulative_trapezoid(y[rev], ug[rev], initial=0.0)[rev]

    f0 = gh4 / ug
    n = int_upper(f0)
    # Exact de Sitter overlap integral:
    # I(u) = (4pi/3) int_u^inf (du'/u') (Gamma(u')/H^4) (1 - u/u')^3
    I0 = int_upper(f0)
    I1 = int_upper(f0 / ug)
    I2 = int_upper(f0 / ug**2)
    I3 = int_upper(f0 / ug**3)
    I = (4.0 * math.pi / 3.0) * np.maximum(I0 - 3.0 * ug * I1 + 3.0 * ug**2 * I2 - ug**3 * I3, 0.0)
    P = np.exp(-I)

    idx_n = int(np.argmin(np.abs(np.log(np.maximum(n, 1e-300)))))
    idx_p = int(np.argmin(np.abs(P - 0.7)))
    idx_c = int(np.argmin(np.abs(np.log(np.maximum(P, 1e-300) / 0.01))))

    return dict(
        T=Tg, u=ug, n=n, gh4=gh4, I=I, P=P,
        Tn=float(Tg[idx_n]), Tp=float(Tg[idx_p]), Tc=float(Tg[idx_c]),
        Sn=float(Sg[idx_n]),
    )


def make_bounce_figure(u0, u_ok, B_ok, c12, c23, d1, d2):
    T_12, S_12 = c12
    T_23, S_23 = c23

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.55))

    # ------------------------------------------------------------------
    # Panel (a): Full bounce actions S_3(T)/T vs T [TeV] (I->II and II->III)
    # ------------------------------------------------------------------
    T_II_III = 1.937e3
    T_I_II = 2.372e6

    ax1.axvline(T_II_III, color="#757575", ls=":", lw=1.1)
    ax1.axvline(T_I_II, color="#757575", ls=":", lw=1.1)
    ax1.text(T_II_III * 1.18, 2.2e13, r"$T_{\mathrm{II}=\mathrm{III}}$", ha="left", va="top",
             fontsize=9.2, color="#555555")
    ax1.text(T_I_II * 0.84, 2.2e13, r"$T_{\mathrm{I}=\mathrm{II}}$", ha="right", va="top",
             fontsize=9.2, color="#555555")

    ax1.axhspan(52.0, 92.0, color="#c8e6c9", alpha=0.55, lw=0,
                label=r"Nucleation ($S_3/T \simeq 55$–$80$)")

    ax1.loglog(T_12, S_12, color=COL_STAGE1, lw=2.4, label=r"Stage 1: $\mathrm{I} \to \mathrm{II}$ ($S$)")
    ax1.loglog(T_23, S_23, color=COL_STAGE2, lw=2.4, label=r"Stage 2: $\mathrm{II} \to \mathrm{III}$ ($\phi$)")

    # Mark P1 nucleation points with unified Stage 1 (Red star) and Stage 2 (Blue circle)
    ax1.scatter([d1["Tn"]], [d1["Sn"]], s=155, marker="*", color=COL_STAGE1,
                edgecolor="white", lw=0.8, zorder=9)
    ax1.annotate(rf"$T_{{n,1}} = {d1['Tn']/1e3:.2f}\,\mathrm{{PeV}}$",
                 xy=(d1["Tn"], d1["Sn"]), xytext=(2.8e4, 18.0),
                 fontsize=9.2, color=COL_STAGE1, fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", color=COL_STAGE1, lw=1.3))

    ax1.scatter([d2["Tn"]], [d2["Sn"]], s=68, marker="o", color=COL_STAGE2,
                edgecolor="white", lw=0.9, zorder=9)
    ax1.annotate(rf"$T_{{n,2}} = {d2['Tn']:.2f}\,\mathrm{{TeV}}$",
                 xy=(d2["Tn"], d2["Sn"]), xytext=(14.0, 18.0),
                 fontsize=9.2, color=COL_STAGE2, fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", color=COL_STAGE2, lw=1.3))

    ax1.set_xlim(1.0, 4.0e6)
    ax1.set_ylim(10.0, 5.0e13)
    ax1.set_xlabel(r"Temperature $T$ [TeV]")
    ax1.set_ylabel(r"Bounce action $S_3(T) / T$")
    ax1.set_title(r"(a) Two-stage $O(3)$ bounce actions (benchmark P1)")
    ax1.legend(loc="upper left", framealpha=0.95, fontsize=8.5)
    ax1.grid(True, which="major", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel (b): Universal beta/H_* (charcoal) and T_n/m_X (teal) vs X_0
    #            with P1 Stage 1 (Red star) and Stage 2 (Blue circle) overlaid
    # ------------------------------------------------------------------
    X0_grid = np.geomspace(1.0e4, 5.0e11, 160)
    un_grid, bH_grid = solve_nucleation_exact_n(X0_grid, u_ok, B_ok)

    u_chk, bH_chk = solve_nucleation_exact_n(np.array([1.0e7, 5.0e9]), u_ok, B_ok)
    print(f"Panel (b) check [n=1]: X0=1e7 -> T_n/m={u_chk[0]:.5f}, beta/H={bH_chk[0]:.1f} | "
          f"X0=5e9 -> T_n/m={u_chk[1]:.5f}, beta/H={bH_chk[1]:.1f}")

    # Subtle vertical guides tying P1 Stage 2 (v = 1e7) and Stage 1 (s0 = 5e9) to both curves
    ax2.axvline(1.0e7, color=COL_STAGE2, ls=":", lw=1.1, alpha=0.55)
    ax2.axvline(5.0e9, color=COL_STAGE1, ls=":", lw=1.1, alpha=0.55)

    ax2.semilogx(X0_grid, bH_grid, color=COL_BETA, lw=2.3, label=r"$\beta / H_*$ (universal)")
    ax2.scatter([5.0e9], [bH_chk[1]], s=155, marker="*", color=COL_STAGE1,
                edgecolor="white", lw=0.8, zorder=9)
    ax2.scatter([1.0e7], [bH_chk[0]], s=68, marker="o", color=COL_STAGE2,
                edgecolor="white", lw=0.9, zorder=9)

    ax2.set_xlim(1.0e4, 5.0e11)
    ax2.set_ylim(700, 1080)
    ax2.set_xlabel(r"Flaton VEV $X_0 \in \{v, s_0\}$ [TeV]")
    ax2.set_ylabel(r"$\beta / H_*$", color=COL_BETA)
    ax2.tick_params(axis="y", labelcolor=COL_BETA)
    ax2.grid(True, alpha=0.25)

    ax2r = ax2.twinx()
    ax2r.semilogx(X0_grid, un_grid, color=COL_TN, lw=2.1, ls="--", label=r"$T_n / m_X$ (universal)")
    ax2r.scatter([5.0e9], [u_chk[1]], s=155, marker="*", color=COL_STAGE1,
                 edgecolor="white", lw=0.8, zorder=9)
    ax2r.scatter([1.0e7], [u_chk[0]], s=68, marker="o", color=COL_STAGE2,
                 edgecolor="white", lw=0.9, zorder=9)
    ax2r.set_ylim(1.63, 1.82)
    ax2r.set_ylabel(r"$T_n / m_X$", color=COL_TN)
    ax2r.tick_params(axis="y", labelcolor=COL_TN)

    # Compact stage callouts near top of vertical guides
    ax2.text(1.0e7 * 1.25, 1062, r"P1 Stage 2 ($v$)", color=COL_STAGE2, fontsize=8.8,
             ha="left", va="top", fontweight="bold")
    ax2.text(5.0e9 * 1.25, 1062, r"P1 Stage 1 ($s_0$)", color=COL_STAGE1, fontsize=8.8,
             ha="left", va="top", fontweight="bold")

    ax2.set_title(r"(b) Scale-invariant $\beta/H_*$ and $T_n/m_X$ ($n(T_n)=1$)")
    handles_b = [
        Line2D([0], [0], color=COL_BETA, lw=2.3, ls="-", label=r"$\beta / H_*$"),
        Line2D([0], [0], color=COL_TN, lw=2.1, ls="--", label=r"$T_n / m_X$"),
        Line2D([0], [0], color="none", marker="*", markersize=10, markerfacecolor=COL_STAGE1,
               markeredgecolor="white", markeredgewidth=0.6, label=r"P1 Stage 1 ($s_0$)"),
        Line2D([0], [0], color="none", marker="o", markersize=7, markerfacecolor=COL_STAGE2,
               markeredgecolor="white", markeredgewidth=0.7, label=r"P1 Stage 2 ($v$)"),
    ]
    ax2.legend(handles=handles_b, loc="lower left", fontsize=8.7, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(OUT_BOUNCE, bbox_inches="tight")
    plt.close(fig)
    print("Saved", OUT_BOUNCE)


def make_percolation_figure(d1, d2):
    fig, axes = plt.subplots(
        2, 2, figsize=(11.8, 6.3),
        gridspec_kw=dict(height_ratios=[1.55, 1.0], hspace=0.08, wspace=0.14),
    )
    box = dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88)

    configs = [
        dict(
            d=d1, scale=1e3, unit="PeV",
            title=r"(a) Stage 1: $\mathrm{I} \to \mathrm{II}$ ($m_S = 3\,\mathrm{PeV},\, s_0 = 5\times10^9\,\mathrm{TeV}$)",
            title_col=COL_STAGE1,
            labs=(r"$T_{n,1}$", r"$T_{p,1}$", r"$T_{c_1}$"),
            p_false_lbl=r"$P_{\mathrm{I}}$", p_true_lbl=r"$P_{\mathrm{II}}$",
            p_false_col=COL_PHASE1, p_true_col=COL_STAGE1,
            xlim=(4.915, 5.165),
        ),
        dict(
            d=d2, scale=1.0, unit="TeV",
            title=r"(b) Stage 2: $\mathrm{II} \to \mathrm{III}$ ($m_\phi = 1\,\mathrm{TeV},\, v = 10^7\,\mathrm{TeV}$)",
            title_col=COL_STAGE2,
            labs=(r"$T_{n,2}$", r"$T_{p,2}$", r"$T_{c_2}$"),
            p_false_lbl=r"$P_{\mathrm{II}}$", p_true_lbl=r"$P_{\mathrm{III}}$",
            p_false_col=COL_STAGE1, p_true_col=COL_STAGE2,
            xlim=(1.690, 1.778),
        ),
    ]

    for col_idx, cfg in enumerate(configs):
        ax = axes[0, col_idx]
        bx = axes[1, col_idx]
        d = cfg["d"]
        sc = cfg["scale"]
        x = d["T"] / sc

        # Top panel: non-clashing diagnostic palette
        ax.plot(x, d["n"], color=COL_N, lw=2.1, label=r"$n(T)$")
        ax.plot(x, d["gh4"], color=COL_GAMMA, lw=2.1, ls="-.", label=r"$\Gamma/H^4$")
        ax.plot(x, d["I"] / 0.34, color=COL_I, lw=2.1, label=r"$I/0.34$")
        ax.plot(x, d["P"] / 0.7, color=COL_P, lw=2.1, label=r"$P/0.7$")
        ax.axhline(1.0, color="#333333", ls="--", lw=0.95)

        Tn, Tp, Tc = d["Tn"] / sc, d["Tp"] / sc, d["Tc"] / sc
        dx = 0.015 * (cfg["xlim"][1] - cfg["xlim"][0])
        for tval, color, lab, ytxt, ha, sgn in [
            (Tn, COL_N, cfg["labs"][0], 2.5e3, "left", +1.0),
            (Tp, COL_P, cfg["labs"][1], 2.0e2, "left", +1.0),
            (Tc, COL_TC, cfg["labs"][2], 2.5e1, "right", -1.0),
        ]:
            ax.axvline(tval, color=color, ls=":", lw=1.25)
            bx.axvline(tval, color=color, ls=":", lw=1.25)
            ax.text(tval + sgn * dx, ytxt, lab, color=color, fontsize=10.5,
                    ha=ha, va="center", bbox=box, zorder=6)

        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1e4)
        ax.set_xlim(*cfg["xlim"])
        ax.set_title(cfg["title"], fontsize=10.8, color=cfg["title_col"], fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelbottom=False)

        # Bottom panel: unified phase colors (Phase I = gray, Phase II = Red, Phase III = Blue)
        bx.plot(x, d["P"], color=cfg["p_false_col"], ls="--", lw=2.2, label=cfg["p_false_lbl"])
        bx.plot(x, 1.0 - d["P"], color=cfg["p_true_col"], ls="-", lw=2.4, label=cfg["p_true_lbl"])
        bx.set_xlim(*cfg["xlim"])
        bx.set_ylim(-0.04, 1.06)
        bx.set_xlabel(rf"Temperature $T$ [{cfg['unit']}]")
        bx.grid(True, alpha=0.25)
        bx.legend(loc="center right", framealpha=0.95, fontsize=10.0)

    axes[0, 0].set_ylabel("Transition diagnostics")
    axes[1, 0].set_ylabel("Volume fraction")
    axes[0, 1].tick_params(labelleft=False)
    axes[1, 1].tick_params(labelleft=False)

    handles = [
        Line2D([0], [0], color=COL_N, lw=2.2, ls="-", label=r"$n(T)$"),
        Line2D([0], [0], color=COL_GAMMA, lw=2.2, ls="-.", label=r"$\Gamma/H^4$"),
        Line2D([0], [0], color=COL_I, lw=2.2, ls="-", label=r"$I/0.34$"),
        Line2D([0], [0], color=COL_P, lw=2.2, ls="-", label=r"$P/0.7$"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=True,
               framealpha=0.95, bbox_to_anchor=(0.51, 1.02), fontsize=10.2)

    fig.savefig(OUT_PERC, bbox_inches="tight")
    plt.close(fig)
    print("Saved", OUT_PERC)


def main():
    u0, u_ok, B_ok, c12, c23 = compute_bounce_curves()
    d1 = compute_percolation(3000.0, 5.0e9, u_ok, B_ok)
    d2 = compute_percolation(1.0, 1.0e7, u_ok, B_ok)

    print(f"Stage 1: T_n1 = {d1['Tn']/1e3:.4f} PeV (S3/T={d1['Sn']:.2f}), "
          f"T_p1 = {d1['Tp']/1e3:.4f} PeV, T_c1 = {d1['Tc']/1e3:.4f} PeV")
    print(f"Stage 2: T_n2 = {d2['Tn']:.4f} TeV (S3/T={d2['Sn']:.2f}), "
          f"T_p2 = {d2['Tp']:.4f} TeV, T_c2 = {d2['Tc']:.4f} TeV")

    make_bounce_figure(u0, u_ok, B_ok, c12, c23, d1, d2)
    make_percolation_figure(d1, d2)


if __name__ == "__main__":
    main()
