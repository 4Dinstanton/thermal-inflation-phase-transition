#!/usr/bin/env python3
"""Generate all numerical tables and publication figures for the PeV-main Double Thermal Inflation paper.

Outputs:
  data/doubleTI/pev_paper_summary.json
  paper/Double_step_phase_transition_in_thermal_inflation/figs/dti_pev_history.png
  paper/Double_step_phase_transition_in_thermal_inflation/figs/dti_pev_bounce.png
  paper/Double_step_phase_transition_in_thermal_inflation/figs/dti_pev_wall_gw.png
  paper/Double_step_phase_transition_in_thermal_inflation/figs/dti_pev_joint.png
"""
from __future__ import annotations

import json
import math
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import analysis.dti_boltzmann as db

FIG_DIR = os.path.join(REPO, "paper", "Double_step_phase_transition_in_thermal_inflation", "figs")
OUT_JSON = os.path.join(REPO, "data", "doubleTI", "pev_paper_summary.json")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 9.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 180,
    "savefig.dpi": 220,
})


def make_fig1_history(p1_traj: dict):
    """Fig. 4: Cosmological background evolution at primary PeV benchmark P1 (r1 = 0)."""
    tr = p1_traj["traj"]
    N = tr["N"]
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(8.2, 8.6), sharex=True,
        gridspec_kw={"height_ratios": [1.45, 1.0, 0.92], "hspace": 0.08},
    )

    # Epoch shading
    N_c1 = p1_traj["N_c1"]
    N_c2 = p1_traj["N_c2"]
    N_ti1_start = N_c1 - p1_traj["N1"]
    N_ti2_start = N_c2 - p1_traj["N2"]

    # Find MD_S -> RD_12 transition (where rho_r overtakes rho_S after N_c1)
    mask12 = (N > N_c1) & (N < N_ti2_start)
    idx_rd12 = np.where(mask12 & (tr["rho_r"] > tr["rho_S"]))[0]
    N_rd12 = float(N[idx_rd12[0]]) if len(idx_rd12) else N_ti2_start

    # Find MD_phi -> RD_final (where rho_r overtakes rho_phi after N_c2, or phi decays)
    mask3 = (N > N_c2)
    idx_phi_dom = np.where(mask3 & (tr["rho_phi"] > tr["rho_r"]))[0]
    if len(idx_phi_dom):
        last_dom = idx_phi_dom[-1]
        N_rdf = float(N[min(last_dom + 1, len(N) - 1)])
    else:
        N_rdf = N_c2

    epochs = [
        (0.0, N_ti1_start, "#f0f0f0", r"$\mathrm{MD}_{\mathcal{M}}$"),
        (N_ti1_start, N_c1, "#fde0dc", r"$\mathrm{TI}_1$"),
        (N_c1, N_rd12, "#fff3cd", r"$\mathrm{MD}_S$"),
        (N_rd12, N_ti2_start, "#e3f2fd", r"$\mathrm{RD}_{12}$"),
        (N_ti2_start, N_c2, "#e8f5e9", r"$\mathrm{TI}_2$"),
        (N_c2, N_rdf, "#f3e5f5", r"$\mathrm{MD}_\phi$"),
        (N_rdf, float(N[-1]), "#e0f7fa", r"$\mathrm{RD}$"),
    ]
    for a, b, col, lab in epochs:
        ax1.axvspan(a, b, color=col, alpha=0.55, lw=0)
        ax2.axvspan(a, b, color=col, alpha=0.55, lw=0)
        ax3.axvspan(a, b, color=col, alpha=0.55, lw=0)
        if b - a > 1.8:
            ax1.text(0.5 * (a + b), 1e35, lab, ha="center", va="top", fontsize=9.5, fontweight="bold", color="#333333")

    # Panel 1: Energy densities
    ax1.semilogy(N, tr["rho_r"], color="#1f77b4", lw=2.0, label=r"$\rho_r$ (radiation)")
    ax1.semilogy(N, tr["rho_M"], color="#555555", lw=1.8, ls="--", label=r"$\rho_{\mathcal{M}}$ (modulus)")
    ax1.semilogy(N, np.where(tr["rho_S"] > 1e-30, tr["rho_S"], np.nan), color="#d62728", lw=2.0, label=r"$\rho_S$ (stage-1 flaton)")
    ax1.semilogy(N, np.where(tr["rho_phi"] > 1e-30, tr["rho_phi"], np.nan), color="#9467bd", lw=2.0, label=r"$\rho_\phi$ (stage-2 flaton)")
    ax1.semilogy(N, np.where(tr["V1"] > 0, tr["V1"], np.nan), color="#ff7f0e", lw=2.2, ls="-.", label=r"$V_{0,S}$ (stage-1 vac.)")
    ax1.semilogy(N, np.where(tr["V2"] > 0, tr["V2"], np.nan), color="#2ca02c", lw=2.2, ls="-.", label=r"$V_{0,\phi}$ (stage-2 vac.)")

    ax1.axvline(N_c1, color="#b71c1c", ls=":", lw=1.2)
    ax1.axvline(N_c2, color="#1b5e20", ls=":", lw=1.2)
    ax1.set_ylim(1e-12, 1e37)
    ax1.set_ylabel(r"Energy density $\rho_i$ [$\mathrm{TeV}^4$]")
    ax1.legend(loc="lower left", ncol=2, framealpha=0.92)
    ax1.grid(True, which="major", alpha=0.25)

    # Panel 2: Bath temperature T(N)
    ax2.semilogy(N, tr["T"], color="#1f77b4", lw=2.2, label=r"Bath temperature $T(N)$")
    ax2.axhline(p1_traj["Tn1"], color="#d62728", ls="--", lw=1.1, alpha=0.8, label=r"$T_{n,1}$")
    ax2.axhline(p1_traj["TdS"], color="#ff7f0e", ls=":", lw=1.2, alpha=0.9, label=rf"$T_{{d,S}}={p1_traj['TdS']:.0f}\,\mathrm{{TeV}}$")
    ax2.axhline(p1_traj["Tn2"], color="#2ca02c", ls="--", lw=1.1, alpha=0.8, label=r"$T_{n,2}$")
    ax2.axhline(p1_traj["Td_phi"], color="#9467bd", ls=":", lw=1.2, alpha=0.9, label=rf"$T_{{d,\phi}}={p1_traj['Td_phi']:.2f}\,\mathrm{{TeV}}$")
    ax2.axvline(N_c1, color="#b71c1c", ls=":", lw=1.2)
    ax2.axvline(N_c2, color="#1b5e20", ls=":", lw=1.2)

    ax2.set_ylim(5e-3, 1e8)
    ax2.set_ylabel(r"Temperature $T$ [TeV]")
    ax2.legend(loc="upper right", ncol=2, framealpha=0.92, fontsize=9)
    ax2.grid(True, which="major", alpha=0.25)

    # Panel 3: Normalized comoving entropy s a^3 / (s a^3)_ini
    s_ent = (4.0 / 3.0) * tr["rho_r"] / tr["T"]
    sa3_norm = (s_ent * np.exp(3.0 * N)) / (s_ent[0] * np.exp(3.0 * N[0]))
    D1 = p1_traj["Delta1"]
    D2 = p1_traj["Delta2"]
    Dtot = D1 * D2
    x_max = float(min(N[-1], N_rdf + 6.0))

    ax3.semilogy(N, sa3_norm, color="#00695c", lw=2.2, label=r"Comoving entropy $s a^3 / (s a^3)_{\rm ini}$")
    ax3.axvline(N_c1, color="#b71c1c", ls=":", lw=1.2)
    ax3.axvline(N_c2, color="#1b5e20", ls=":", lw=1.2)

    # Visual guides & arrows for Delta_1 and Delta_2
    x_d1 = N_c2 - 1.3
    ax3.plot([N_c1, x_d1 + 0.6], [1.0, 1.0], color="#555555", ls="--", lw=0.9, alpha=0.7)
    ax3.plot([x_d1 - 0.5, N_c2], [D1, D1], color="#b71c1c", ls="--", lw=0.9, alpha=0.7)
    ax3.annotate(
        "", xy=(x_d1, D1), xytext=(x_d1, 1.0),
        arrowprops=dict(arrowstyle="<->", color="#b71c1c", lw=1.3),
    )
    ax3.text(
        x_d1 - 0.6, math.sqrt(D1),
        rf"$\Delta_1 \simeq {D1/1e11:.1f}\times 10^{{11}}$",
        ha="right", va="center", fontsize=9.5, color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.75),
    )

    x_d2 = x_max - 2.3
    ax3.plot([N_c2, x_d2 + 0.6], [D1, D1], color="#1b5e20", ls="--", lw=0.9, alpha=0.7)
    ax3.plot([x_d2 - 0.5, x_max], [Dtot, Dtot], color="#1b5e20", ls="--", lw=0.9, alpha=0.7)
    ax3.annotate(
        "", xy=(x_d2, Dtot), xytext=(x_d2, D1),
        arrowprops=dict(arrowstyle="<->", color="#1b5e20", lw=1.3),
    )
    ax3.text(
        x_d2 - 0.6, math.sqrt(D1 * Dtot),
        rf"$\Delta_2 \simeq {D2/1e11:.1f}\times 10^{{11}}$",
        ha="right", va="center", fontsize=9.5, color="#1b5e20",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.75),
    )

    ax3.set_ylim(1e-2, 1e26)
    ax3.set_yticks([1e0, 1e6, 1e12, 1e18, 1e24])
    ax3.set_xlim(0.0, x_max)
    ax3.set_xlabel(r"$e$-folds $N = \ln(a/a_{\rm osc})$")
    ax3.set_ylabel(r"$s a^3 / (s a^3)_{\rm ini}$")
    ax3.legend(loc="upper left", framealpha=0.92, fontsize=9.5)
    ax3.grid(True, which="major", alpha=0.25)

    out_path = os.path.join(FIG_DIR, "dti_pev_history.png")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path, dict(N_ti1_start=N_ti1_start, N_rd12=N_rd12, N_ti2_start=N_ti2_start, N_rdf=N_rdf)


def make_fig2_bounce():
    """Fig. 2: Exact Debye-resummed O(3) bounce parameters for Stage 2 and PeV Stage 1."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Left: Stage 2 (m_phi = 1 TeV)
    V2_grid = np.geomspace(5e5, 2.5e23, 200)
    T2_grid = np.array([db.stage2_bounce(V)[0] for V in V2_grid])
    B2_grid = np.array([db.stage2_bounce(V)[1] for V in V2_grid])
    v2_grid = np.sqrt(2.0 * V2_grid)  # m_phi = 1 TeV

    ax1.semilogx(v2_grid, B2_grid, color="#1f77b4", lw=2.2, label=r"$\beta_2 / H_{*,2}$")
    ax1.set_xlabel(r"Second flaton VEV $v$ [TeV]")
    ax1.set_ylabel(r"$\beta_2 / H_{*,2}$", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_ylim(700, 1120)
    ax1.axvspan(8.4e6, 1.3e7, color="#c8e6c9", alpha=0.55, label=r"Allowed window ($m_S=3\,\mathrm{PeV}$)")
    ax1.grid(True, alpha=0.25)

    ax1r = ax1.twinx()
    ax1r.semilogx(v2_grid, T2_grid, color="#d62728", lw=2.0, ls="--", label=r"$T_{n,2}$")
    ax1r.set_ylabel(r"$T_{n,2}$ [TeV]", color="#d62728")
    ax1r.tick_params(axis="y", labelcolor="#d62728")
    ax1r.set_ylim(1.62, 1.86)
    ax1.set_title(r"(a) Stage-2 transition ($m_\phi = 1\,\mathrm{TeV}$)")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=8.8, framealpha=0.92)

    # Right: Stage 1 PeV scale-invariant nucleation parameters
    s0_grid = np.geomspace(5e6, 5e11, 200)
    tn_ratio = np.array([db.stage1_bounce(s, 1.0)[0] for s in s0_grid])
    b1_grid = np.array([db.stage1_bounce(s, 1.0)[1] for s in s0_grid])

    ax2.semilogx(s0_grid, b1_grid, color="#1f77b4", lw=2.2, label=r"$\beta_1 / H_{*,1}$")
    ax2.axvspan(2.2e9, 1.0e10, color="#ffe0b2", alpha=0.55, label=r"Allowed window ($m_S=3\,\mathrm{PeV}$)")
    ax2.set_xlabel(r"First flaton VEV $s_0$ [TeV]")
    ax2.set_ylabel(r"$\beta_1 / H_{*,1}$", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.set_ylim(720, 950)
    ax2.grid(True, alpha=0.25)

    ax2r = ax2.twinx()
    ax2r.semilogx(s0_grid, tn_ratio, color="#d62728", lw=2.0, ls="--", label=r"$T_{n,1} / m_S$")
    ax2r.set_ylabel(r"$T_{n,1} / m_S$", color="#d62728")
    ax2r.tick_params(axis="y", labelcolor="#d62728")
    ax2r.set_ylim(1.65, 1.78)
    ax2.set_title(r"(b) Stage-1 transition (scale-invariant in $m_S$)")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=8.8, framealpha=0.92)

    out_path = os.path.join(FIG_DIR, "dti_pev_bounce.png")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _eval_gw_wide(o: dict, f_wide: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Stage-2 (wall, shell, total) GW spectra from a Boltzmann result dict on arbitrary f grid."""
    a_ratio = math.exp(o["N_c2"] - o["N_end"]) * (db.GS0 / db.G_STAR) ** (1.0 / 3.0) * db.T0_CMB / o["Te"]
    bH2_eff = o["bH2_eff"]
    fac2 = 1.67e-5 * (1.0 / bH2_eff) ** 2 * o["D2"] * o["vacfrac2"] ** 2
    f0_unit = bH2_eff * o["H_c2"] * a_ratio * db.TEV2HZ / (2.0 * math.pi)
    x = f_wide / f0_unit
    cut = 1.0 / (1.0 + (1.0 / (x * bH2_eff)) ** 2)
    fw2 = o["fw2"]
    sw = fac2 * fw2**2 * db.lv_shape(x, db.LV_PARAMS["u1"]) * cut
    sp = fac2 * (1.0 - fw2) ** 2 * db.lv_shape(x, db.LV_PARAMS["bulk"]) * cut
    return sw, sp, sw + sp


def _single_flaton_spec(f: np.ndarray) -> np.ndarray:
    V_sf = 2.5e23
    H_sf = math.sqrt(V_sf / 3.0) / db.MPL
    bH_sf = 749.0
    Td_sf = 0.1
    Rmd_sf = (db.A_RAD * Td_sf**4 / V_sf) ** (1.0 / 3.0)
    a_sf = Rmd_sf * (db.GS0 / db.G_STAR) ** (1.0 / 3.0) * db.T0_CMB / Td_sf
    f_sf_unit = bH_sf * H_sf * a_sf * db.TEV2HZ / (2.0 * math.pi)
    x_sf = f / f_sf_unit
    return 1.67e-5 * (1.0 / bH_sf) ** 2 * Rmd_sf * db.lv_shape(x_sf, db.LV_PARAMS["u1"]) / (1.0 + (1.0 / (x_sf * bH_sf)) ** 2)


def make_fig3_wall():
    """Fig. 5: Stage-2 scalar-wall energy fraction kappa_phi(v) (opaque limit vs partial transmission)."""
    fig, ax = plt.subplots(figsize=(6.8, 4.3))

    vs = np.geomspace(1e6, 4e7, 80)
    k_op = []
    for v in vs:
        V0p = 0.5 * v**2
        Tn2, bH2 = db.stage2_bounce(V0p)
        k_op.append(db.kappa_wall_opaque(V0p, Tn2, bH2, 1.0, v)[0])

    vs_part = np.geomspace(1e6, 4e7, 15)
    k_part = [db.kappa_wall_partial(0.5 * v**2, *db.stage2_bounce(0.5 * v**2), 1.0, v)[0] for v in vs_part]

    v_p1 = 1.0e7
    k_p1 = db.kappa_wall_opaque(0.5 * v_p1**2, *db.stage2_bounce(0.5 * v_p1**2), 1.0, v_p1)[0]

    ax.semilogx(vs, k_op, color="#1565c0", lw=2.4, label=r"Opaque-wall solution, $P_{\rm fric} = b\gamma^2$")
    ax.scatter(vs_part, k_part, color="#0d47a1", s=34, zorder=5, label=r"Full kinetic integral, $P_{\rm LO}(\gamma)$")
    ax.scatter([v_p1], [k_p1], color="#c62828", marker="*", s=150, zorder=6, label=rf"Benchmark P1 ($\kappa_\phi = {k_p1:.2f}$)")
    ax.plot([v_p1, v_p1], [0.0, k_p1], color="#c62828", ls=":", lw=1.1, alpha=0.75)
    ax.plot([vs[0], v_p1], [k_p1, k_p1], color="#c62828", ls=":", lw=1.1, alpha=0.75)

    ax.set_xlabel(r"Second flaton VEV $v$ [TeV]")
    ax.set_ylabel(r"Scalar-wall energy fraction $\kappa_\phi$")
    ax.set_xlim(1e6, 4e7)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="upper left", fontsize=9.5, framealpha=0.94)

    out_path = os.path.join(FIG_DIR, "dti_pev_wall.png")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path, dict(k_op_range=(min(k_op), max(k_op)), k_p1=k_p1, k_part_at_1e7=db.kappa_wall_partial(0.5e14, *db.stage2_bounce(0.5e14), 1.0, 1e7)[0])


def make_fig4_gw_vscan():
    """Fig. 6: Full-width Stage-2 GW spectra varying v across LISA/DECIGO/BBO/ET/aLIGO (PeV baseline)."""
    from analysis import gwSpectrum as GS

    f_wide = np.geomspace(1e-5, 1e5, 2200)
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    # Detector sensitivity curves (LISA, ET, aLIGO from gwSpectrum; BBO & DECIGO 4-yr SNR=10 PLI)
    for name, col, fn, pos in (
        ("LISA",  "#7b1fa2", GS.sensitivity_LISA,  (4.5e-4, 3.5e-13)),
        ("ET",    "#8d4004", GS.sensitivity_ET,    (6.5e2,  4.0e-16)),
        ("aLIGO", "#2e7d32", GS.sensitivity_aLIGO, (2.2e2,  1.2e-10)),
    ):
        S = fn(f_wide)
        m = np.isfinite(S) & (S > 0)
        ax.loglog(f_wide[m], S[m], color=col, lw=1.7, ls="-.")
        ax.text(pos[0], pos[1], name, fontsize=14, fontweight="bold", color=col)

    pli_bbo = db.pli_curve("BBO", rho_thr=10.0)
    pli_dec = db.pli_curve("DECIGO", rho_thr=10.0)
    ax.loglog(db.FGRID, pli_dec, color="#d32f2f", lw=2.0, ls="-.")
    ax.loglog(db.FGRID, pli_bbo, color="#0097a7", lw=2.1, ls="-.")
    ax.text(1.8e-2, 5.5e-16, "DECIGO", fontsize=14, fontweight="bold", color="#d32f2f",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2))
    ax.text(8.5e-4, 2.5e-17, "BBO", fontsize=14, fontweight="bold", color="#00838f",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.2))

    # Family of v curves at m_S = 3 PeV, s0 = 5e9 TeV, C_S = C_phi = 10, r_1 = 0
    v_cases = [
        (1.0e6, "#008080", r"$v = 10^6\,\mathrm{TeV}$"),
        (3.0e6, "#8e24aa", r"$v = 3\times 10^6\,\mathrm{TeV}$"),
        (5.0e6, "#ef6c00", r"$v = 5\times 10^6\,\mathrm{TeV}$"),
        (1.0e7, "#1565c0", r"$v = 10^7\,\mathrm{TeV}$ (P1)"),
        (3.0e7, "#c62828", r"$v = 3\times 10^7\,\mathrm{TeV}$"),
        (1.0e8, "#1a237e", r"$v = 10^8\,\mathrm{TeV}$"),
    ]
    for v, col, lab in v_cases:
        o = db.integrate_history(5.0e9, v, mS=3000.0, r1=0.0, CS=10.0, Cphi=10.0, want_gw=True)
        sw, sp, stot = _eval_gw_wide(o, f_wide)
        lw = 2.9 if abs(v - 1.0e7) < 1.0 else 2.2
        ax.loglog(f_wide, stot, color=col, lw=lw, label=lab)
        if abs(v - 1.0e7) < 1.0:
            ax.loglog(f_wide, sw, color=col, lw=2.2, ls="--",
                      label=r"P1 (wall only)")

    # Single-stage flaton reference
    ax.loglog(f_wide, _single_flaton_spec(f_wide), color="black", lw=2.2, ls="--",
              label=r"Single flaton")

    ax.set_xlim(1e-5, 1e5)
    ax.set_ylim(1e-24, 1e-8)
    ax.set_xlabel(r"Frequency $f$ [Hz]", fontsize=16)
    ax.set_ylabel(r"$h^2 \Omega_{\rm GW}(f)$", fontsize=16)
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.legend(loc="lower left", fontsize=12.5, framealpha=0.95, ncol=2, columnspacing=1.2)
    ax.grid(True, which="major", alpha=0.25)

    out_path = os.path.join(FIG_DIR, "dti_pev_gw_vscan.png")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig5_gw_bench(p1: dict, p2: dict = None):
    """Fig. 7: Standalone Hz-band BBO/DECIGO decomposition of benchmark P1."""
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    f = db.FGRID
    pli_bbo = db.pli_curve("BBO", rho_thr=10.0)
    pli_dec = db.pli_curve("DECIGO", rho_thr=10.0)

    ax.loglog(f, p1["gw_tot"], color="#1565c0", lw=2.8,
              label=rf"P1 total ($\mathrm{{SNR}}={p1['snr_BBO']:.1f}$)")
    ax.loglog(f, p1["gw_wall"], color="#0d47a1", lw=2.3, ls="--",
              label=rf"P1 wall only ($\mathrm{{SNR}}={p1['snr_BBO_wall']:.1f}$)")
    ax.loglog(f, p1["gw_shell"], color="#42a5f5", lw=2.2, ls=":",
              label=r"P1 reflected shells")
    ax.loglog(f, _single_flaton_spec(f), color="#616161", lw=1.9, ls="--",
              label=r"Single flaton")

    ax.loglog(f, pli_bbo, color="#00838f", lw=2.2, ls="-.")
    ax.loglog(f, pli_dec, color="#c62828", lw=2.1, ls="-.")
    ax.text(0.11, 1.4e-16, "DECIGO", fontsize=13.5, fontweight="bold", color="#c62828")
    ax.text(3.2, 1.8e-15, "BBO", fontsize=13.5, fontweight="bold", color="#00838f")

    ax.set_xlim(3e-2, 2e2)
    ax.set_ylim(1e-22, 3e-14)
    ax.set_xlabel(r"Frequency $f$ [Hz]", fontsize=15)
    ax.set_ylabel(r"$h^2 \Omega_{\rm GW}(f)$", fontsize=15)
    ax.tick_params(axis="both", which="major", labelsize=13)
    ax.legend(loc="lower left", fontsize=12.0, framealpha=0.95)
    ax.grid(True, which="major", alpha=0.25)

    out_path = os.path.join(FIG_DIR, "dti_pev_gw_bench.png")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig4_joint(p1: dict, p2: dict):
    """Fig. 8: Two-panel joint modulus and BBO GW constraints for PeV-scale m_S (r1 = 0)."""
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"wspace": 0.24})

    # ---- Panel (a): (s0, v) plane for primary m_S = 3 PeV, CS = Cphi = 10, r1 = 0 ----
    ax = axes[0]
    s0s = np.geomspace(5e8, 5e10, 42)
    vs = np.geomspace(4e6, 2.5e7, 38)
    YM_a = np.full((len(vs), len(s0s)), np.nan)
    SNR_a = np.full((len(vs), len(s0s)), np.nan)
    SNRw_a = np.full((len(vs), len(s0s)), np.nan)
    for j, s0 in enumerate(s0s):
        for i, v in enumerate(vs):
            o = db.integrate_history(s0, v, mS=3000.0, r1=0.0, CS=10.0, Cphi=10.0, want_gw=True)
            if o["ok"]:
                YM_a[i, j] = o["YM"]
                SNR_a[i, j] = o["snr_BBO"]
                SNRw_a[i, j] = o["snr_BBO_wall"]

    S0, VV = np.meshgrid(s0s, vs)
    pcm = ax.pcolormesh(S0, VV, np.clip(YM_a, 1e-18, 1e-13), norm=LogNorm(vmin=1e-18, vmax=1e-13),
                        cmap="viridis_r", shading="auto")

    # Contours
    ax.contour(S0, VV, np.log10(YM_a), levels=[-16.0], colors=["white"], linewidths=[2.4], linestyles=["-"])
    ax.contour(S0, VV, np.log10(YM_a), levels=[-17.0, -15.0], colors=["white"], linewidths=[1.5], linestyles=["--"])
    ax.contour(S0, VV, SNR_a, levels=[10.0], colors=["#00e5ff"], linewidths=[2.4], linestyles=["-"])
    ax.contour(S0, VV, SNRw_a, levels=[10.0], colors=["#ffea00"], linewidths=[2.4], linestyles=["-."])

    # Shade surviving region (YM < 1e-16 and SNR >= 10)
    surv = (YM_a < 1e-16) & (SNR_a >= 10.0)
    ax.contourf(S0, VV, surv.astype(float), levels=[0.5, 1.5], colors=["none"], hatches=["///"], alpha=0.0)
    ax.scatter([p1["s0"]], [p1["v"]], color="#ff1744", edgecolor="white", s=140, marker="*", zorder=6)

    handles = [
        Line2D([0], [0], color="white", lw=2.4, ls="-", label=r"$Y_{\mathcal{M}}=10^{-16}$"),
        Line2D([0], [0], color="white", lw=1.6, ls="--", label=r"$Y_{\mathcal{M}}=10^{-15},\,10^{-17}$"),
        Line2D([0], [0], color="#00e5ff", lw=2.4, ls="-", label=r"BBO total $\mathrm{SNR}=10$"),
        Line2D([0], [0], color="#ffea00", lw=2.4, ls="-.", label=r"BBO wall $\mathrm{SNR}=10$"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#ff1744", markersize=11, lw=0, label="Benchmark P1"),
    ]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$s_0$ [TeV]", fontsize=15)
    ax.set_ylabel(r"$v$ [TeV]", fontsize=15)
    ax.tick_params(axis="both", which="major", labelsize=13)
    ax.set_title(r"(a) $m_S = 3\,\mathrm{PeV}$, $r_1 = 0$, $C_S=C_\phi=10$", fontsize=14, pad=8)
    ax.legend(handles=handles, loc="lower left", fontsize=10.0, framealpha=0.84,
              facecolor="#263238", labelcolor="white", ncol=1, borderpad=0.5, labelspacing=0.35)

    # Compute exact summary bounds for Panel (a)
    surv_w = (YM_a < 1e-16) & (SNRw_a >= 10.0)
    a_summary = dict(
        s0_range=[float(S0[surv].min()), float(S0[surv].max())] if np.any(surv) else [],
        v_range=[float(VV[surv].min()), float(VV[surv].max())] if np.any(surv) else [],
        v_wall_range=[float(VV[surv_w].min()), float(VV[surv_w].max())] if np.any(surv_w) else [],
        s0_wall_range=[float(S0[surv_w].min()), float(S0[surv_w].max())] if np.any(surv_w) else [],
    )

    # ---- Panel (b): (m_S, s0) PeV island at fixed v = 1.0e7 TeV (r1 = 0, CS = Cphi = 10) ----
    ax = axes[1]
    mSs = np.geomspace(500.0, 12000.0, 38)  # 0.5 to 12 PeV
    s0s_b = np.geomspace(5e8, 5e10, 38)
    YM_b = np.full((len(s0s_b), len(mSs)), np.nan)
    SNR_b = np.full((len(s0s_b), len(mSs)), np.nan)
    SNRw_b = np.full((len(s0s_b), len(mSs)), np.nan)
    TdS_b = np.full((len(s0s_b), len(mSs)), np.nan)
    for j, mS in enumerate(mSs):
        for i, s0 in enumerate(s0s_b):
            o = db.integrate_history(s0, 1.0e7, mS=mS, r1=0.0, CS=10.0, Cphi=10.0, want_gw=True)
            if o["ok"]:
                YM_b[i, j] = o["YM"]
                SNR_b[i, j] = o["snr_BBO"]
                SNRw_b[i, j] = o["snr_BBO_wall"]
                TdS_b[i, j] = o["TdS"]

    MS, S0B = np.meshgrid(mSs / 1e3, s0s_b)  # m_S in PeV
    pcm2 = ax.pcolormesh(MS, S0B, np.clip(YM_b, 1e-18, 1e-13), norm=LogNorm(vmin=1e-18, vmax=1e-13),
                         cmap="viridis_r", shading="auto")

    ax.contour(MS, S0B, np.log10(YM_b), levels=[-16.0], colors=["white"], linewidths=[2.4], linestyles=["-"])
    ax.contour(MS, S0B, np.log10(YM_b), levels=[-15.0], colors=["white"], linewidths=[1.5], linestyles=["--"])
    ax.contour(MS, S0B, SNRw_b, levels=[10.0], colors=["#ffea00"], linewidths=[2.4], linestyles=["-."])
    ax.contour(MS, S0B, TdS_b, levels=[50.0, 200.0], colors=["#ffab91"], linewidths=[1.5], linestyles=[":"])
    surv_b = (YM_b < 1e-16) & (SNR_b >= 10.0)
    surv_bw = (YM_b < 1e-16) & (SNRw_b >= 10.0)
    ax.contourf(MS, S0B, surv_b.astype(float), levels=[0.5, 1.5], colors=["none"], hatches=["///"], alpha=0.0)
    ax.scatter([3.0], [5e9], color="#ff1744", edgecolor="white", s=130, marker="*", zorder=6)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"First flaton mass $m_S$ [PeV]", fontsize=15)
    ax.set_ylabel(r"$s_0$ [TeV]", fontsize=15)
    ax.tick_params(axis="both", which="major", labelsize=13)
    ax.set_title(r"(b) PeV island in $(m_S, s_0)$ at $v = 10^7\,\mathrm{TeV}$", fontsize=14, pad=8)
    handles_b = [
        Line2D([0], [0], color="white", lw=2.4, ls="-", label=r"$Y_{\mathcal{M}}=10^{-16}$"),
        Line2D([0], [0], color="white", lw=1.6, ls="--", label=r"$Y_{\mathcal{M}}=10^{-15}$"),
        Line2D([0], [0], color="#ffea00", lw=2.4, ls="-.", label=r"BBO wall $\mathrm{SNR}=10$"),
        Line2D([0], [0], color="#ffab91", lw=1.6, ls=":", label=r"$T_{d,S}=50,\,200\,\mathrm{TeV}$"),
    ]
    ax.legend(handles=handles_b, loc="lower right", fontsize=10.0, framealpha=0.84,
              facecolor="#263238", labelcolor="white", borderpad=0.5, labelspacing=0.35)
    b_summary = dict(
        mS_PeV_range=[float(MS[surv_b].min()), float(MS[surv_b].max())] if np.any(surv_b) else [],
        mS_PeV_wall_range=[float(MS[surv_bw].min()), float(MS[surv_bw].max())] if np.any(surv_bw) else [],
    )

    # Single shared colorbar on the right
    cbar_ax = fig.add_axes([0.92, 0.13, 0.018, 0.74])
    cb = fig.colorbar(pcm2, cax=cbar_ax)
    cb.set_label(r"$Y_{\mathcal{M}}$", fontsize=15)
    cb.ax.tick_params(labelsize=13)

    out_path = os.path.join(FIG_DIR, "dti_pev_joint.png")
    fig.subplots_adjust(left=0.08, right=0.90, bottom=0.13, top=0.88, wspace=0.26)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path, a_summary, b_summary


def main():
    # Primary PeV benchmarks + comparisons
    bm_defs = [
        ("P1", dict(s0=5.0e9,  v=1.00e7, mS=3000.0, r1=0.0, CS=10.0, Cphi=10.0, wall_mode="opaque")),
        ("P1_partial", dict(s0=5.0e9, v=1.00e7, mS=3000.0, r1=0.0, CS=10.0, Cphi=10.0, wall_mode="partial")),
        ("P2", dict(s0=5.0e9,  v=1.15e7, mS=3000.0, r1=0.0, CS=10.0, Cphi=10.0, wall_mode="opaque")),
        ("P3", dict(s0=4.0e9,  v=1.00e7, mS=2000.0, r1=0.0, CS=10.0, Cphi=10.0, wall_mode="opaque")),
        ("P4", dict(s0=6.0e9,  v=1.10e7, mS=5000.0, r1=0.0, CS=10.0, Cphi=10.0, wall_mode="opaque")),
        ("P1_C1", dict(s0=3.0e9, v=9.40e6, mS=3000.0, r1=0.0, CS=1.0, Cphi=1.0, wall_mode="opaque")),
        ("P1_A0", dict(s0=5.0e9, v=1.00e7, mS=3000.0, r1=0.0, CS=10.0, Cphi=10.0, A1=0.0, A2=0.0, wall_mode="opaque")),
        ("L1_TeV", dict(s0=3.0e10, v=5.00e6, mS=1.2, r1=1.0, CS=1.0, Cphi=1.0, wall_mode="opaque")),
    ]
    results = {}
    print("=== Benchmark Table ===")
    for name, kw in bm_defs:
        o = db.integrate_history(**kw, return_traj=(name == "P1"))
        results[name] = o
        print(
            f"{name:11s}: mS={o['mS']:6.1f} s0={o['s0']:.1e} v={o['v']:.2e} "
            f"Tn1={o['Tn1']:6.1f} b1={o['bH1']:5.0f} Tn2={o['Tn2']:.3f} b2={o['bH2']:.0f} "
            f"N1={o['N1']:4.1f} N2={o['N2']:4.1f} TdS={o['TdS']:6.1f} Td={o['Td_phi']:.2f} "
            f"kap={o['fw2']:.3f} D1={o['Delta1']:.2e} D2={o['Delta2']:.2e} YM={o['YM']:.2e} "
            f"pw={o['gw_peak_wall']:.2e}@{o['f_peak_wall']:.2f} pt={o['gw_peak']:.2e}@{o['f_peak']:.2f} "
            f"SNRBw={o['snr_BBO_wall']:5.1f} SNRB={o['snr_BBO']:6.1f} SNRD={o['snr_DECIGO']:4.1f} "
            f"rem={o['gw1_peak_an']:.1e}@{o['f1_peak_an']:.1f}Hz"
        )

    only_gw = ("--only_gw" in sys.argv)
    f3, wall_info = make_fig3_wall()
    f4_gw = make_fig4_gw_vscan()
    f5_gw = make_fig5_gw_bench(results["P1"], results["P2"])
    if only_gw:
        print("Generated standalone wall + GW figures:", f3, f4_gw, f5_gw)
        return

    f1, ep_info = make_fig1_history(results["P1"])
    f2 = make_fig2_bounce()
    f6, a_sum, b_sum = make_fig4_joint(results["P1"], results["P2"])

    summary = {
        "benchmarks": {
            k: {kk: vv for kk, vv in v.items() if isinstance(vv, (int, float, bool, str))}
            for k, v in results.items()
        },
        "epochs_P1": ep_info,
        "wall_check": wall_info,
        "panel_a_window": a_sum,
        "panel_b_window": b_sum,
        "figures": [f1, f2, f3, f4_gw, f5_gw, f6],
    }
    with open(OUT_JSON, "w") as fp:
        json.dump(summary, fp, indent=2)
    print("\nSaved summary to", OUT_JSON)
    print("Panel (a) 3 PeV window:", a_sum)
    print("Panel (b) m_S PeV window at v=1e7:", b_sum)


if __name__ == "__main__":
    main()
