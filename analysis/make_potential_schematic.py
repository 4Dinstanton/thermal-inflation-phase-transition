#!/usr/bin/env python3
"""Generate a clean, minimal, publication-grade 2-panel (3D landscape + 1D thermal slice) schematic."""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, ConnectionPatch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(
    REPO, "paper", "Double_step_phase_transition_in_thermal_inflation", "figs", "dti_pev_potential_schematic.png"
)

plt.rcParams.update({
    "font.size": 10.8,
    "axes.labelsize": 11.8,
    "axes.titlesize": 11.8,
    "mathtext.fontset": "cm",
    "figure.dpi": 180,
    "savefig.dpi": 240,
})


def _V_profile(x: np.ndarray, c_T: float, w_T: float = 0.145) -> np.ndarray:
    """Schematic thermal-inflation potential V(|X|, T) along a single flaton X in {S, phi}."""
    V_tree = (1.0 - x**2) ** 2
    if c_T <= 0.0:
        return V_tree
    return V_tree - c_T * np.exp(-(x / w_T) ** 2)


def _V3d(X: np.ndarray, Y: np.ndarray, V0: float = 1.0, V0p: float = 0.36) -> np.ndarray:
    """Schematic 2D potential landscape V(|S|, |phi|) with V0 > V0'."""
    return V0 * (1.0 - X**2) ** 2 + V0p * (1.0 - Y**2) ** 2


def main():
    fig = plt.figure(figsize=(11.6, 4.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.28], wspace=0.14)

    # ------------------------------------------------------------------
    # Left Panel (a): 3D potential landscape V(|S|, |phi|)
    # ------------------------------------------------------------------
    ax0 = fig.add_subplot(gs[0, 0], projection="3d", computed_zorder=False)

    V0, V0p = 1.0, 0.36
    xs = np.linspace(0.0, 1.38, 105)
    ys = np.linspace(0.0, 1.28, 95)
    X, Y = np.meshgrid(xs, ys)
    Z = _V3d(X, Y, V0=V0, V0p=V0p)

    soft_cmap = LinearSegmentedColormap.from_list(
        "soft_terrain",
        ["#cfe2f3", "#a4c8e1", "#b7e1cd", "#e6ecc2", "#fae3b4"],
    )

    ax0.plot_surface(
        X, Y, Z,
        cmap=soft_cmap,
        alpha=0.88,
        rstride=2, cstride=2,
        linewidth=0.22,
        edgecolor=(0.45, 0.52, 0.58, 0.30),
        antialiased=True,
        zorder=2,
    )
    ax0.contour(
        X, Y, Z, zdir="z", offset=-0.20, levels=9,
        cmap="YlGnBu_r", linewidths=0.8, alpha=0.45, zorder=1,
    )

    lift = 0.022
    t_lip = np.linspace(1.0, 1.38, 40)
    ax0.plot(
        t_lip, np.zeros_like(t_lip),
        _V3d(t_lip, np.zeros_like(t_lip), V0=V0, V0p=V0p) + lift * 0.6,
        color="#546e7a", lw=1.6, ls="--", alpha=0.90, zorder=9,
    )

    t1 = np.linspace(0.0, 1.0, 80)
    z1 = _V3d(t1, np.zeros_like(t1), V0=V0, V0p=V0p) + lift
    ax0.plot(t1, np.zeros_like(t1), z1, color="#c62828", lw=2.8, zorder=10)
    ax0.quiver(
        0.52, 0.0, _V3d(0.52, 0.0, V0, V0p) + lift,
        0.16, 0.0, _V3d(0.68, 0.0, V0, V0p) - _V3d(0.52, 0.0, V0, V0p),
        color="#c62828", lw=2.6, arrow_length_ratio=0.55, zorder=11,
    )

    t2 = np.linspace(0.0, 1.0, 80)
    z2 = _V3d(np.ones_like(t2), t2, V0=V0, V0p=V0p) + lift
    ax0.plot(np.ones_like(t2), t2, z2, color="#0d47a1", lw=2.8, zorder=10)
    ax0.quiver(
        1.0, 0.45, _V3d(1.0, 0.45, V0, V0p) + lift,
        0.0, 0.22, _V3d(1.0, 0.67, V0, V0p) - _V3d(1.0, 0.45, V0, V0p),
        color="#0d47a1", lw=2.6, arrow_length_ratio=0.55, zorder=11,
    )

    pts = [
        (r"\mathrm{I}",   0.0, 0.0, V0 + V0p, "#c62828", (-0.04, -0.05, 0.10)),
        (r"\mathrm{II}",  1.0, 0.0, V0p,      "#e65100", (0.04, -0.07, 0.14)),
        (r"\mathrm{III}", 1.0, 1.0, 0.0,      "#0d47a1", (-0.13, 0.06, 0.08)),
    ]
    for name, px, py, pz, col, (dx, dy, dz) in pts:
        ax0.scatter(
            [px], [py], [pz + lift], s=66, color=col,
            edgecolor="white", lw=1.2, depthshade=False, zorder=15,
        )
        ax0.text(
            px + dx, py + dy, pz + dz, f"${name}$", color=col,
            fontsize=11.8, fontweight="bold", ha="center", va="bottom", zorder=20,
        )

    ax0.view_init(elev=28, azim=60)
    ax0.set_xlim(0.0, 1.38)
    ax0.set_ylim(0.0, 1.28)
    ax0.set_zlim(-0.20, 1.54)

    ax0.set_xticks([0.0, 1.0])
    ax0.set_xticklabels([r"$0$", r"$s_0$"])
    ax0.set_yticks([0.0, 1.0])
    ax0.set_yticklabels([r"$0$", r"$v$"])
    ax0.set_zticks([0.0, V0p, V0 + V0p])
    ax0.set_zticklabels([r"$0$", r"$V_{0,\phi}$", r"$V_{0,S}\!+\!V_{0,\phi}$"], ha="right")
    ax0.tick_params(axis="z", pad=3)

    ax0.set_xlabel(r"$|S|$", labelpad=4)
    ax0.set_ylabel(r"$|\phi|$", labelpad=4)
    ax0.set_zlabel(r"$V$", labelpad=16)

    for axis in (ax0.xaxis, ax0.yaxis, ax0.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#cfd8dc")
    ax0.grid(True, linestyle=":", alpha=0.35)
    ax0.set_title(r"(a) Two-flaton potential landscape", pad=6)

    # ------------------------------------------------------------------
    # Right Panel (b): Single generic thermal-inflation potential slice
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 1])

    x = np.linspace(0.0, 1.12, 500)
    w_T = 0.145
    y_zero = _V_profile(x, 0.0, w_T)
    y_tn = _V_profile(x, 0.068, w_T)
    y_high = _V_profile(x, 0.30, w_T)

    col_zero = "#3b7dd8"
    col_tn = "#ef7d1a"
    col_high = "#c62828"

    for sp in ax1.spines.values():
        sp.set_visible(False)
    ax1.set_xticks([])
    ax1.set_yticks([])

    ax1.set_xlim(-0.08, 1.22)
    ax1.set_ylim(-0.14, 1.24)

    # Clean arrowed axes
    ax1.annotate("", xy=(1.16, 0.0), xytext=(-0.03, 0.0),
                 arrowprops=dict(arrowstyle="-|>", color="black", lw=1.25, mutation_scale=13),
                 zorder=2)
    ax1.annotate("", xy=(0.0, 1.18), xytext=(0.0, -0.05),
                 arrowprops=dict(arrowstyle="-|>", color="black", lw=1.25, mutation_scale=13),
                 zorder=2)

    ax1.text(1.18, 0.0, r"$|X|$", ha="left", va="center", fontsize=12.5)
    ax1.text(-0.01, 1.19, r"$V(|X|,T)$", ha="center", va="bottom", fontsize=12.0)

    # Main curves
    ax1.plot(x, y_high, color=col_high, lw=2.1, zorder=4)
    ax1.plot(x, y_tn, color=col_tn, lw=2.1, zorder=5)
    ax1.plot(x, y_zero, color=col_zero, lw=2.2, zorder=6)

    # VEV marker
    ax1.scatter([1.0], [0.0], s=40, color=col_zero, zorder=8)
    ax1.text(1.0, -0.055, r"$X_0$", ha="center", va="top", fontsize=12.0, color=col_zero)

    # Dashed zoom box around near-origin thermal barrier
    zx0, zx1 = -0.008, 0.305
    zy0, zy1 = 0.66, 1.045
    rect = Rectangle(
        (zx0, zy0), zx1 - zx0, zy1 - zy0,
        fill=False, edgecolor="#888888", linestyle="--", linewidth=0.9, zorder=7,
    )
    ax1.add_patch(rect)

    # Spacious opaque zoom inset above the descending curve
    axins = ax1.inset_axes([0.34, 0.36, 0.50, 0.57], zorder=25)
    axins.set_facecolor("white")
    axins.patch.set_alpha(0.99)
    for sp in axins.spines.values():
        sp.set_edgecolor("#999999")
        sp.set_linewidth(0.9)
    axins.set_xticks([])
    axins.set_yticks([])

    xz = np.linspace(0.0, 0.32, 300)
    axins.plot(xz, _V_profile(xz, 0.30, w_T), color=col_high, lw=2.15)
    axins.plot(xz, _V_profile(xz, 0.068, w_T), color=col_tn, lw=2.15)
    axins.plot(xz, _V_profile(xz, 0.0, w_T), color=col_zero, lw=2.25)

    axins.set_xlim(-0.015, 0.335)
    axins.set_ylim(0.665, 1.075)

    axins.text(0.110, 1.006, r"$T = 0$", color=col_zero, fontsize=11.0, ha="center", va="bottom")
    axins.text(0.115, 0.922, r"$T \simeq T_n$", color=col_tn, fontsize=11.0, ha="center", va="top")
    axins.text(0.145, 0.778, r"$T \gg T_n$", color=col_high, fontsize=11.0, ha="center", va="top")

    con_top = ConnectionPatch(
        xyA=(zx1, zy1), coordsA=ax1.transData,
        xyB=(0.0, 1.0), coordsB=axins.transAxes,
        color="#888888", linestyle="--", linewidth=0.85, zorder=26,
    )
    con_bot = ConnectionPatch(
        xyA=(zx1, zy0), coordsA=ax1.transData,
        xyB=(0.0, 0.0), coordsB=axins.transAxes,
        color="#888888", linestyle="--", linewidth=0.85, zorder=26,
    )
    ax1.add_artist(con_top)
    ax1.add_artist(con_bot)

    ax1.set_title(r"(b) Thermal-inflation potential ($X \in \{S,\phi\}$)", pad=6)

    fig.savefig(OUT_PATH, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print("Saved 2-panel schematic to", OUT_PATH)


if __name__ == "__main__":
    main()
