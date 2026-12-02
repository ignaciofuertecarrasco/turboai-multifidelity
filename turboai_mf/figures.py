"""Figures: how far the coarse mesh is from the fine one, and the learning curves of the five models.

    bash scripts/run.sh python -m turboai_mf.figures
"""
from __future__ import annotations

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from turboai_mf import RESULTS  # noqa: E402
from turboai_mf.models import N_HF, OUTPUTS, column, load  # noqa: E402

FIG = RESULTS / "figures"
LABEL = {"zeta": "kinetic-energy loss  [pp]", "alpha2_deg": "exit flow angle  [deg]",
         "mdot_per_m": "mass flow  [kg/(s m)]"}
TITLE = {"zeta": "loss", "alpha2_deg": "exit angle", "mdot_per_m": "mass flow"}
STYLE = {   # fixed order: colour and marker follow the method in every figure
    "hf_only": dict(color="#257de0", marker="o", label="fine runs only (GP)"),
    "delta": dict(color="#f47230", marker="s", label="coarse GP + GP of the difference"),
    "ar1": dict(color="#00b894", marker="^", label="linear co-kriging (AR1)"),
    "nargp": dict(color="#c98a00", marker="D", label="nonlinear co-kriging (NARGP)"),
}
INK, MUTED = "#222222", "#6b6b6b"

plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#9a9a9a", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})


def _grid(ax):
    ax.grid(True, color="#e6e6e6", lw=0.7)
    ax.set_axisbelow(True)


def fidelity_gap():
    """(a) fine vs coarse loss at the 56 common points, (b) the difference against the exit Mach number,
    (c) the blade Mach number of both meshes at the test point with the largest loss difference."""
    lf, hf = load()
    idx = [list(lf["ids"]).index(i) for i in hf["ids"]]
    zf, zc = column(hf, "zeta") * 100, column(lf, "zeta")[idx] * 100
    m2 = hf["X"][:, 2]
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.1), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))

    sc = ax[0].scatter(zc, zf, c=m2, cmap="viridis", s=26, edgecolor="white", lw=0.6, zorder=3)
    lo, hi = min(zc.min(), zf.min()) - 0.2, max(zc.max(), zf.max()) + 0.2
    ax[0].plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--")
    ax[0].text(0.04, 0.95, "fine = coarse", transform=ax[0].transAxes, color=MUTED, va="top", fontsize=8.5)
    ax[0].set(xlim=(lo, hi), ylim=(lo, hi), xlabel="loss, coarse mesh  [%]", ylabel="loss, fine mesh  [%]",
              title="(a) same operating point, two meshes")
    ax[0].set_aspect("equal")
    fig.colorbar(sc, ax=ax[0], fraction=0.046, pad=0.03, label="exit isentropic Mach")
    _grid(ax[0])

    ax[1].axhline(0, color=MUTED, lw=1)
    ax[1].scatter(m2, zf - zc, color="#257de0", s=24, edgecolor="white", lw=0.6, zorder=3)
    ax[1].set(xlabel="exit isentropic Mach", ylabel="loss, fine - coarse  [pp]",
              title="(b) the mesh error grows with Mach number")
    _grid(ax[1])

    k = int(np.argmax(np.abs(zf - zc)))
    j = idx[k]
    xs = hf["x_stations"]
    for d, i, ls in ((lf, j, "--"), (hf, k, "-")):
        ax[2].plot(xs, d["Mis_SS"][i], color="#257de0", ls=ls, lw=1.6)
        ax[2].plot(xs, d["Mis_PS"][i], color="#f47230", ls=ls, lw=1.6)
    ax[2].plot([], [], color=INK, ls="-", label="fine mesh")
    ax[2].plot([], [], color=INK, ls="--", label="coarse mesh")
    ax[2].text(0.52, 1.07, "suction side", color="#257de0", fontsize=8.5)
    ax[2].text(0.55, 0.52, "pressure side", color="#f47230", fontsize=8.5)
    ax[2].legend(frameon=False, loc="upper left")
    ax[2].set(xlabel="axial position  x / c_ax", ylabel="isentropic Mach number",
              title=f"(c) blade loading, {hf['ids'][k]} (exit Mach {m2[k]:.2f})")
    ax[2].text(0.97, 0.05, f"largest loss difference: {zf[k] - zc[k]:+.2f} pp\nyet the loading is the same",
               transform=ax[2].transAxes, ha="right", va="bottom", color=MUTED, fontsize=8.5)
    _grid(ax[2])
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fidelity_gap.png", dpi=160)
    plt.close(fig)


def learning_curves():
    r = json.loads((RESULTS / "learning_curve.json").read_text())
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.3))
    for ax, k in zip(axs, OUTPUTS):
        c = r["curves"]["surrogate"][k]
        lf_err = c["lf_only"][0]["median"]
        ax.axhline(lf_err, color=MUTED, ls="--", lw=1.2)
        ax.text(N_HF[0], lf_err * 1.06, "coarse runs only", color=MUTED, fontsize=8.5, ha="left", va="bottom")
        for m, st in STYLE.items():
            n = [row["n"] for row in c[m]]
            ax.fill_between(n, [row["q25"] for row in c[m]], [row["q75"] for row in c[m]], color=st["color"],
                            alpha=0.13, lw=0)
            ax.plot(n, [row["median"] for row in c[m]], color=st["color"], marker=st["marker"], ms=4.5, lw=1.8,
                    label=st["label"])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(N_HF, [str(n) for n in N_HF])
        ax.minorticks_off()
        unit = r["units"][k]
        ax.set(xlabel="number of fine-mesh runs used for training", ylabel=f"mean absolute error  [{unit}]",
               title=f"{TITLE[k]} on the 24 fine test runs")
        _grid(ax)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.075, f"All models except \"fine runs only\" also use a GP of the {r['n_lf']} coarse training runs "
             f"(none at the test points). Line: median of {r['n_draws']} random choices of the fine runs; "
             "band: interquartile range.", ha="center", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "learning_curves.png", dpi=160)
    plt.close(fig)


def cost_accuracy():
    """(a) Loss error against the total solver cost, coarse runs included. (b) Correction mode."""
    r = json.loads((RESULTS / "learning_curve.json").read_text())
    cs = r["cost_study"]
    fig, ax = plt.subplots(1, 2, figsize=(13.2, 4.6))
    a = ax[0]
    hf = cs["hf_only"]
    a.plot([x["cost"] for x in hf], [x["median"] for x in hf], color=STYLE["hf_only"]["color"],
           marker=STYLE["hf_only"]["marker"], lw=2, ms=5, label="fine runs only (GP)")
    n_lf = sorted({v[0]["n_lf"] for k, v in cs.items() if k.startswith("ar1")})
    shades = plt.get_cmap("Greens")(np.linspace(0.45, 0.95, len(n_lf)))
    for nl, col in zip(n_lf, shades):
        rows = cs[f"ar1_lf{nl}"]
        a.plot([x["cost"] for x in rows], [x["median"] for x in rows], color=col, marker="^", lw=1.6, ms=4.5,
               label=f"linear co-kriging, {nl} coarse runs")
    a.set_xscale("log")
    a.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    a.xaxis.set_major_locator(FixedLocator([4, 6, 8, 12, 16, 24, 32, 48]))
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set(xlabel=f"total solver cost  [fine-run equivalents; one fine run = {r['cost_ratio']:.1f} coarse runs]",
          ylabel="mean absolute error of the loss  [pp]", title="(a) accuracy for the money (surrogate mode)")
    a.legend(frameon=False, fontsize=8.5, loc="upper right")
    _grid(a)

    b = ax[1]
    cc = r["curves"]["correction"]["zeta"]
    cs_ = r["curves"]["surrogate"]["zeta"]
    lf_err = cc["lf_only"][0]["median"]
    b.axhline(lf_err, color=MUTED, ls="--", lw=1.2)
    b.text(N_HF[-1], lf_err, "coarse run, uncorrected", color=MUTED, fontsize=8.5, ha="right", va="bottom")
    for m in ("delta", "ar1"):
        n = [x["n"] for x in cc[m]]
        b.plot(n, [x["median"] for x in cc[m]], color=STYLE[m]["color"], marker=STYLE[m]["marker"], lw=1.8, ms=4.5,
               label=f"{STYLE[m]['label']}: coarse run at the point")
        b.plot(n, [x["median"] for x in cs_[m]], color=STYLE[m]["color"], ls=":", lw=1.4,
               label=f"{STYLE[m]['label']}: surrogate mode")
    b.set_xscale("log", base=2)
    b.set_yscale("log")
    b.set_xticks(N_HF, [str(n) for n in N_HF])
    b.minorticks_off()
    b.set(xlabel="number of fine-mesh runs used for training", ylabel="mean absolute error of the loss  [pp]",
          title="(b) correction mode: a coarse run corrected to the fine mesh")
    b.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    _grid(b)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "cost_accuracy.png", dpi=160)
    plt.close(fig)


def main():
    fidelity_gap()
    learning_curves()
    cost_accuracy()
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
