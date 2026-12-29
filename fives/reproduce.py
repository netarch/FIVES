"""Reproduce FIVES evaluation plots and tables from saved results or fresh reruns.

Usage:
    ./reproduce.sh --plots-only          # render all PDFs and Tables 3-5 from results/*.json
    ./reproduce.sh --quick               # rerun with few trials, then render
    ./reproduce.sh                       # full rerun, then render
    ./reproduce.sh --only fig5 --plots-only
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

from . import benchmarks
from .experiments import REPO_ROOT

HOSTS = [750, 1296, 2058, 3072, 4374, 6000]
KS = [10, 12, 14, 16, 18, 20]
FIGSIZE = (3.0, 2.25)
ERR_KW = dict(elinewidth=0.75, capsize=2.2, capthick=0.75)
BAR_ERR_KW = dict(elinewidth=0.75, capsize=2.0, capthick=0.75, ecolor="#222222")

STY_THREE = {
    "FIVES": dict(color="#E69F00", marker="o", ms=4.2, ls="-", hatch=None),
    "NetPilot": dict(color="#C8442E", marker="v", ms=4.5, ls="-", hatch=None),
    "SmartOp": dict(color="#4E79A7", marker="s", ms=3.8, ls="--", hatch="////"),
}
ORDER_THREE = ["FIVES", "NetPilot", "SmartOp"]

COINCIDENT = "NetPilot / SmartOp"
STY_INF = {
    "FIVES (Bayesian)": dict(color="#E69F00", marker="o", ms=4.2, ls="-", hatch=None),
    "FIVES (set-reduce)": dict(color="#8A5CB8", marker="s", ms=3.8, ls="-", hatch="////"),
    COINCIDENT: dict(color="#C8442E", marker="v", ms=4.5, ls="-", hatch=None),
}
ORDER_INF = ["FIVES (Bayesian)", "FIVES (set-reduce)", COINCIDENT]

ALL_PLOTS = (
    "steps-ft",
    "steps-rg",
    "steps-WAN",
    "campus-steps6",
    "campus-precision6",
    "meta-steps6",
    "opt-steps3",
    "opt-cost3",
    "inference-steps3",
    "inference-devices",
    "inference-precision5",
    "devices-ft",
    "size-ratio",
    "size-time",
    "step-time-ft",
)
ALL_TABLES = ("table3", "table4", "table5")

PLOT_DATA_DEPS: Dict[str, Set[str]] = {
    "steps-ft": {"sweep"},
    "steps-rg": {"sweep"},
    "steps-WAN": {"sweep"},
    "devices-ft": {"sweep"},
    "size-ratio": {"sweep"},
    "campus-steps6": {"campus"},
    "campus-precision6": {"campus"},
    "inference-precision5": {"campus"},
    "meta-steps6": {"meta"},
    "opt-steps3": {"opt"},
    "opt-cost3": {"opt"},
    "inference-steps3": {"unitcost"},
    "inference-devices": {"unitcost"},
    "size-time": {"unitcost"},
    "step-time-ft": {"unitcost"},
}
TABLE_DATA_DEPS: Dict[str, Set[str]] = {
    "table3": {"adapters"},
    "table4": {"opt"},
    "table5": {"sweep"},
}

ALIASES: Dict[str, Sequence[str]] = {
    "fig5": ("steps-ft", "steps-rg", "steps-WAN"),
    "fig6": ("campus-steps6", "campus-precision6", "meta-steps6"),
    "fig8": ("opt-steps3", "opt-cost3", "inference-steps3"),
    "fig11": ("inference-devices", "inference-precision5"),
    "fig12": ("devices-ft", "size-ratio", "size-time"),
    "step-time": ("step-time-ft",),
    "sweep": ("steps-ft", "steps-rg", "steps-WAN", "devices-ft", "size-ratio", "table5"),
    "campus": ("campus-steps6", "campus-precision6", "inference-precision5"),
    "meta": ("meta-steps6",),
    "opt": ("opt-steps3", "opt-cost3", "table4"),
    "adapters": ("table3",),
    "unitcost": ("inference-steps3", "inference-devices", "size-time", "step-time-ft"),
    "tables": ALL_TABLES,
    "all": (*ALL_PLOTS, *ALL_TABLES),
}


def _select_serif_fonts() -> List[str]:
    has_schola_ttf = any(
        f.name == "TeX Gyre Schola" and f.fname.lower().endswith(".ttf")
        for f in fm.fontManager.ttflist
    )
    fonts = ["Liberation Serif", "DejaVu Serif"]
    if has_schola_ttf:
        fonts.insert(0, "TeX Gyre Schola")
    return fonts


def _apply_base_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": _select_serif_fonts(),
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 11,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.0,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#111111",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "lines.linewidth": 1.7,
        "lines.markersize": 5,
        "errorbar.capsize": 2,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.35,
        "legend.columnspacing": 0.65,
        "legend.borderaxespad": 0.2,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.w_pad": 0.02,
    })


def _apply_compact_style() -> None:
    _apply_base_style()
    plt.rcParams.update({
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
    })


def _save_pdf(fig, outdir: str, name: str) -> str:
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{name}.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def _legend_line(fig, names, sty_map, ncol=3, fontsize=8.8):
    hs = [
        Line2D([], [], color=sty_map[n]["color"], marker=sty_map[n]["marker"],
               ms=sty_map[n]["ms"], ls=sty_map[n]["ls"], lw=plt.rcParams["lines.linewidth"])
        for n in names
    ]
    fig.legend(hs, names, loc="outside upper center", ncol=ncol, fontsize=fontsize,
               handlelength=1.25, columnspacing=0.6)


def _legend_bar(fig, names, sty_map, ncol=3, fontsize=8.8):
    hs = [
        Patch(facecolor=sty_map[n]["color"], edgecolor="#333333", linewidth=0.45, hatch=sty_map[n]["hatch"])
        for n in names
    ]
    fig.legend(hs, names, loc="outside upper center", ncol=ncol, fontsize=fontsize,
               handlelength=1.0, columnspacing=0.6)


def _load_json(results_dir: str, filename: str) -> Dict[str, Any]:
    path = os.path.join(results_dir, filename)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _dump_json(results_dir: str, filename: str, payload: Dict[str, Any]) -> None:
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, filename)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
        fh.write("\n")


# ---------------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------------

def _plot_steps_family(data: Dict[str, Any], outdir: str, prefix: str, name: str, ymax: float, ymajor: float) -> None:
    _apply_base_style()
    sweep = data["sweep"]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for scheme in ORDER_THREE:
        ys = [sweep[f"{prefix}{k}"]["blackhole"][scheme]["steps"]["mean"] for k in KS]
        es = [sweep[f"{prefix}{k}"]["blackhole"][scheme]["steps"]["ci90"] for k in KS]
        st = STY_THREE[scheme]
        ax.errorbar(HOSTS, ys, yerr=es, color=st["color"], marker=st["marker"], ms=st["ms"], ls=st["ls"], **ERR_KW)
    ax.set_xlabel("Topology size (# hosts)")
    ax.set_ylabel("# Perturbations")
    ax.set_xticks([0, 1500, 3000, 4500, 6000])
    ax.set_xlim(0, 6300)
    peak = max(sweep[f"{prefix}{k}"]["blackhole"][s]["steps"]["mean"] + sweep[f"{prefix}{k}"]["blackhole"][s]["steps"]["ci90"] for k in KS for s in ORDER_THREE)
    ax.set_ylim(0, ymax if peak <= ymax else peak * 1.1)
    ax.yaxis.set_major_locator(MultipleLocator(ymajor))
    _legend_line(fig, ORDER_THREE, STY_THREE)
    _save_pdf(fig, outdir, name)


def _plot_steps_wan(data: Dict[str, Any], outdir: str) -> None:
    _apply_base_style()
    sweep = data["sweep"]
    wans = ["B4", "Kdl", "UsCarrier", "ASN2k"]
    x = np.arange(len(wans))
    w = 0.26
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for i, scheme in enumerate(ORDER_THREE):
        ys = [sweep[t]["blackhole"][scheme]["steps"]["mean"] for t in wans]
        es = [sweep[t]["blackhole"][scheme]["steps"]["ci90"] for t in wans]
        st = STY_THREE[scheme]
        ax.bar(x + (i - 1) * w, ys, w * 0.92, yerr=es, color=st["color"], hatch=st["hatch"],
               edgecolor="#333333", linewidth=0.45, error_kw=BAR_ERR_KW, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(wans, fontsize=9.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Topology")
    ax.set_ylabel("# Perturbations")
    peak = max(sweep[t]["blackhole"][s]["steps"]["mean"] + sweep[t]["blackhole"][s]["steps"]["ci90"] for t in wans for s in ORDER_THREE)
    ax.set_ylim(0, 24.0 if peak <= 24.0 else peak * 1.1)
    ax.yaxis.set_major_locator(MultipleLocator(5))
    _legend_bar(fig, ORDER_THREE, STY_THREE)
    _save_pdf(fig, outdir, "steps-WAN")


def _plot_devices_ft(data: Dict[str, Any], outdir: str) -> None:
    _apply_base_style()
    c20 = data["sweep"]["Clos-K20"]["blackhole"]
    xs = list(range(len(c20["FIVES"]["eq_curve_mean"])))
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for scheme in ORDER_THREE:
        st = STY_THREE[scheme]
        ax.plot(xs, c20[scheme]["eq_curve_mean"], color=st["color"], marker=st["marker"], ms=st["ms"], ls=st["ls"])
    ax.set_xlabel("Round #")
    ax.set_ylabel("# Suspects")
    ax.set_xticks(range(0, 16, 3))
    ax.set_xlim(-0.4, 15.4)
    ax.set_ylim(0, max(128.0, max(max(c20[s]["eq_curve_mean"]) for s in ORDER_THREE) * 1.08))
    ax.yaxis.set_major_locator(MultipleLocator(30))
    _legend_line(fig, ORDER_THREE, STY_THREE)
    _save_pdf(fig, outdir, "devices-ft")


def _plot_size_ratio(data: Dict[str, Any], outdir: str) -> None:
    _apply_base_style()
    sweep = data["sweep"]
    items = [
        ("Clos (NetPilot)", "Clos-K", "NetPilot", "#E69F00", "v", "-"),
        ("Clos (SmartOp)", "Clos-K", "SmartOp", "#E69F00", "s", "--"),
        ("JF (NetPilot)", "RRG-K", "NetPilot", "#4E79A7", "v", "-"),
        ("JF (SmartOp)", "RRG-K", "SmartOp", "#4E79A7", "s", "--"),
    ]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    hs, lbs = [], []
    max_r = 5.3
    for label, prefix, base, col, mk, ls in items:
        rs = [
            sweep[f"{prefix}{k}"]["blackhole"][base]["steps"]["mean"]
            / sweep[f"{prefix}{k}"]["blackhole"]["FIVES"]["steps"]["mean"]
            for k in KS
        ]
        max_r = max(max_r, max(rs) * 1.1)
        ax.plot(HOSTS, rs, color=col, marker=mk, ms=4.0, ls=ls)
        hs.append(Line2D([], [], color=col, marker=mk, ms=4.0, ls=ls, lw=1.7))
        lbs.append(label)
    ax.axhline(1.0, color="#555555", lw=0.6, ls=":")
    ax.set_xlabel("Topology size (# hosts)")
    ax.set_ylabel("Baseline / FIVES ratio")
    ax.set_ylim(0, max_r)
    ax.set_xlim(0, 6300)
    ax.set_xticks([0, 1500, 3000, 4500, 6000])
    ax.yaxis.set_major_locator(MultipleLocator(1))
    fig.legend(hs, lbs, loc="outside upper center", ncol=2, fontsize=8.0, handlelength=1.3, columnspacing=0.6)
    _save_pdf(fig, outdir, "size-ratio")


def _plot_bars_annotated(outdir: str, name: str, vals, errs, labels, cols, hatches, texts, top: float, label_fs: float = 9.5) -> None:
    _apply_base_style()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    actual_top = max(top, max(v + e for v, e in zip(vals, errs)) * 1.25)
    for i in range(len(vals)):
        ax.bar(i, vals[i], 0.6, yerr=errs[i], color=cols[i], hatch=hatches[i],
               edgecolor="#333333", linewidth=0.45, error_kw=BAR_ERR_KW)
        ax.text(i, vals[i] + errs[i] + actual_top * 0.015, texts[i],
                ha="center", va="bottom", fontsize=8.6, linespacing=0.95)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=label_fs)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("# Perturbations")
    ax.set_ylim(0, actual_top)
    _save_pdf(fig, outdir, name)


def _plot_campus_steps(data: Dict[str, Any], outdir: str) -> None:
    c0 = data["campus"]["0.0"]
    vals = [c0[s]["metric"]["mean"] for s in ORDER_THREE]
    errs = [c0[s]["metric"]["ci90"] for s in ORDER_THREE]
    _plot_bars_annotated(
        outdir,
        "campus-steps6",
        vals,
        errs,
        ORDER_THREE,
        ["#E69F00", "#C8442E", "#4E79A7"],
        [None, None, "////"],
        [f"{v:.1f}" for v in vals],
        top=16.0,
    )


def _plot_campus_precision(data: Dict[str, Any], outdir: str) -> None:
    _apply_base_style()
    campus = data["campus"]
    fracs = ["0.0", "0.1", "0.2", "0.3", "0.4"]
    xs = [0, 10, 20, 30, 40]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for scheme, col, mk in zip(ORDER_THREE, ["#E69F00", "#C8442E", "#4E79A7"], ["o", "v", "s"]):
        ys = [campus[fk][scheme]["precision"]["mean"] for fk in fracs]
        ax.plot(xs, ys, color=col, marker=mk, ms=4.2, ls="--" if scheme == "SmartOp" else "-", label=scheme)
    ax.set_xlabel("% perturbations forbidden")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.03)
    ax.set_xticks(xs)
    fig.legend(loc="outside upper center", ncol=3, fontsize=9.0)
    _save_pdf(fig, outdir, "campus-precision6")


def _plot_inference_precision(data: Dict[str, Any], outdir: str) -> None:
    _apply_base_style()
    campus = data["campus"]
    fracs = ["0.0", "0.1", "0.2", "0.3", "0.4"]
    xs = [0, 10, 20, 30, 40]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    specs = (
        ("FIVES", "FIVES (Bayesian)", "#E69F00", "o", "-"),
        ("FIVES-setreduce", "FIVES (set-reduce)", "#8A5CB8", "s", "-"),
        ("NetPilot", "NetPilot", "#C8442E", "v", "-"),
        ("SmartOp", "SmartOp", "#4E79A7", "D", "--"),
    )
    for key, label, col, mk, ls in specs:
        ys = [campus[fk][key]["precision"]["mean"] for fk in fracs]
        ax.plot(xs, ys, color=col, marker=mk, ms=4.0, ls=ls, label=label)
    ax.set_xlabel("% perturbations forbidden")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.set_xticks(xs)
    fig.legend(loc="outside upper center", ncol=2, fontsize=8.6)
    _save_pdf(fig, outdir, "inference-precision5")


def _plot_meta_steps(data: Dict[str, Any], outdir: str) -> None:
    meta = data["meta"]
    n = meta["n"]
    keys = ["FIVES", "NetPilot + Bayes", "NetPilot", "SmartOp"]
    vals = [meta[k]["steps"]["mean"] for k in keys]
    errs = [meta[k]["steps"]["ci90"] for k in keys]
    texts = [f"{vals[i]:.1f}\n({meta[keys[i]]['isolated_count']}/{n})" for i in range(len(keys))]
    _plot_bars_annotated(
        outdir,
        "meta-steps6",
        vals,
        errs,
        ["FIVES", "NetPilot\n+Bayes", "NetPilot", "SmartOp"],
        ["#E69F00", "#67A9CF", "#C8442E", "#4E79A7"],
        [None, None, None, "////"],
        texts,
        top=122.0,
        label_fs=8.6,
    )


def _plot_opt(data: Dict[str, Any], outdir: str, metric: str, ylabel: str, name: str) -> None:
    _apply_compact_style()
    opt = data["opt"]
    topos = ["B4", "UsC", "Kdl", "ASN2k"]
    tnames = {"B4": "B4", "UsC": "UsCar.", "Kdl": "Kdl", "ASN2k": "ASN2k"}
    schemes = [
        ("OPT", "Optimal", "#555555", None),
        ("FIVES (k=1)", "FIVES (k=1)", "#E69F00", None),
        ("FIVES (k=2)", "FIVES (k=2)", "#F5CE7A", "////"),
        ("NetPilot", "NetPilot", "#C8442E", None),
        ("SmartOp", "SmartOp", "#4E79A7", "////"),
    ]
    x = np.arange(len(topos))
    w = 0.165
    err_kw = dict(elinewidth=0.5, capsize=1.1, capthick=0.5, ecolor="#222222")
    fig, ax = plt.subplots(figsize=(1.62, 1.6))
    max_ratio = 130.0
    for i, (key, _, col, hatch) in enumerate(schemes):
        if metric == "steps":
            y = [opt[t][key]["steps"] for t in topos]
            e = [opt[t][key]["steps_err"] for t in topos]
        else:
            y = [opt[t][key]["cost"] / opt[t]["OPT"]["cost"] for t in topos]
            e = None
            max_ratio = max(max_ratio, max(y) * 1.3)
        ax.bar(x + (i - 2.0) * w, y, w * 0.94, yerr=e, color=col, edgecolor="#333333",
               linewidth=0.4, hatch=hatch, error_kw=err_kw)
    if metric == "cost":
        ax.axhline(1.0, color="#555555", lw=0.6, ls="--")
        ax.set_yscale("log")
        ax.set_ylim(0.85, max_ratio)
        ax.set_yticks([1, 2, 5, 10, 30, 100])
        ax.set_yticklabels(["1", "2", "5", "10", "30", "100"])
        ax.minorticks_off()
    ax.set_xticks(x)
    ax.set_xticklabels([tnames[t] for t in topos], fontsize=6.0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(ylabel)
    handles = [Patch(facecolor=c, edgecolor="#333333", linewidth=0.4, hatch=h) for _, _, c, h in schemes]
    fig.legend(handles, [l for _, l, _, _ in schemes], loc="outside upper center", ncol=2,
               handlelength=0.95, columnspacing=0.6, labelspacing=0.2, fontsize=6.0)
    _save_pdf(fig, outdir, name)


def _plot_inference_steps(data: Dict[str, Any], outdir: str) -> None:
    _apply_compact_style()
    inf_steps = data["unitcost"]["inference_steps"]
    order = [
        ("Clos-K20", "Clos 6K"),
        ("RRG-K20", "Jellyfish 6K"),
        ("B4", "B4"),
        ("Kdl", "Kdl"),
        ("UsCarrier", "UsCarrier"),
        ("ASN2k", "ASN2k"),
        ("campus", "Campus"),
    ]
    x = np.arange(len(order))
    w = 0.26
    err_kw = dict(elinewidth=0.5, capsize=1.1, capthick=0.5, ecolor="#222222")
    fig, ax = plt.subplots(figsize=(2.18, 1.6))
    max_y = 0.0
    for k, scheme in enumerate(ORDER_INF):
        ys = [inf_steps[t][scheme]["metric"]["mean"] for t, _ in order]
        es = [inf_steps[t][scheme]["metric"]["ci90"] for t, _ in order]
        max_y = max(max_y, max(y + e for y, e in zip(ys, es)))
        st = STY_INF[scheme]
        ax.bar(x + (k - 1) * w, ys, w, yerr=es, color=st["color"], hatch=st["hatch"],
               edgecolor="#333333", linewidth=0.45, error_kw=err_kw)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=6.0, rotation=35, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("# Perturbations")
    ax.set_yscale("log")
    ticks = [t for t in (1, 2, 5, 10, 20, 40, 80, 160) if t <= max(40.0, max_y * 1.4)]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    _legend_bar(fig, ORDER_INF, STY_INF, ncol=2, fontsize=6.0)
    _save_pdf(fig, outdir, "inference-steps3")


def _plot_inference_devices(data: Dict[str, Any], outdir: str) -> None:
    _apply_base_style()
    dev = data["unitcost"]["inference_devices"]
    xs = dev["rounds"]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    max_y = 0.0
    for scheme in ORDER_INF:
        ys = dev["series"][scheme]
        max_y = max(max_y, max(ys))
        st = STY_INF[scheme]
        ax.plot(xs, ys, color=st["color"], marker=st["marker"], ls=st["ls"], ms=4.2)
    ax.set_xlabel("Round #")
    ax.set_ylabel("# Suspects")
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlim(-0.3, 10.3)
    ax.set_ylim(0, max(125.0, max_y * 1.08))
    ax.yaxis.set_major_locator(MultipleLocator(30))
    _legend_line(fig, ORDER_INF, STY_INF, ncol=2, fontsize=8.5)
    _save_pdf(fig, outdir, "inference-devices")


def _plot_size_time(data: Dict[str, Any], outdir: str) -> None:
    _apply_base_style()
    st_map = data["unitcost"]["size_time"]
    ys = [st_map[f"Clos-K{k}"]["mean"] for k in KS]
    es = [st_map[f"Clos-K{k}"]["ci90"] for k in KS]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.errorbar(HOSTS, ys, yerr=es, color="#E69F00", marker="o", ms=4.2, **ERR_KW, label="FIVES")
    ax.set_xlabel("Topology size (# hosts)")
    ax.set_ylabel("Total compute time (s)")
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, 6300)
    ax.set_xticks([0, 1500, 3000, 4500, 6000])
    fig.legend(loc="outside upper center", ncol=1, frameon=False)
    _save_pdf(fig, outdir, "size-time")


def _plot_step_time(data: Dict[str, Any], outdir: str) -> None:
    _apply_base_style()
    st = data["unitcost"]["step_time"]
    xs = st["rounds"]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(xs, st["total_s"], color="#E69F00", marker="o", ms=4.2, ls="-", label="FIVES")
    ax.plot(xs, st["sequencing_s"], color="#555555", ls=(0, (4, 2)), label="Sequence generator")
    ax.set_xlabel("Round #")
    ax.set_ylabel("Round compute time (s)")
    ax.set_xticks(range(0, max(xs) + 1, 2))
    ax.set_xlim(-0.3, max(xs) + 0.3)
    ax.set_ylim(bottom=0)
    fig.legend(loc="outside upper center", ncol=2, frameon=False, fontsize=8.8)
    _save_pdf(fig, outdir, "step-time-ft")


PLOT_FUNCS: Dict[str, Callable[[Dict[str, Any], str], None]] = {
    "steps-ft": lambda d, o: _plot_steps_family(d, o, "Clos-K", "steps-ft", 66.0, 15.0),
    "steps-rg": lambda d, o: _plot_steps_family(d, o, "RRG-K", "steps-rg", 9.2, 2.0),
    "steps-WAN": _plot_steps_wan,
    "devices-ft": _plot_devices_ft,
    "size-ratio": _plot_size_ratio,
    "campus-steps6": _plot_campus_steps,
    "campus-precision6": _plot_campus_precision,
    "inference-precision5": _plot_inference_precision,
    "meta-steps6": _plot_meta_steps,
    "opt-steps3": lambda d, o: _plot_opt(d, o, "steps", "# Perturbations", "opt-steps3"),
    "opt-cost3": lambda d, o: _plot_opt(d, o, "cost", "Cost relative to OPT", "opt-cost3"),
    "inference-steps3": _plot_inference_steps,
    "inference-devices": _plot_inference_devices,
    "size-time": _plot_size_time,
    "step-time-ft": _plot_step_time,
}


# ---------------------------------------------------------------------------
# Table writers (CSV + Markdown) for Tables 3, 4, 5
# ---------------------------------------------------------------------------

def _write_table(tables_dir: str, stem: str, headers: Sequence[str], rows: Sequence[Sequence[str]], title: str) -> None:
    os.makedirs(tables_dir, exist_ok=True)
    csv_path = os.path.join(tables_dir, f"{stem}.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        writer.writerows(rows)

    md_path = os.path.join(tables_dir, f"{stem}.md")
    esc = lambda s: s.replace("|", "\\|")
    lines = [
        f"# {title}",
        "",
        "| " + " | ".join(esc(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(esc(cell) for cell in row) + " |")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _write_table3(data: Dict[str, Any], tables_dir: str) -> None:
    ad = data["adapters"]
    headers = ["Scenario", "Engine", "Clos (K=10)", "Clos (K=14)", "Jellyfish (K=14)", "B4", "UsCarrier"]
    sc_labels = [("blackhole", "Black hole"), ("silent_drop", "Silent drop"), ("high_latency", "High latency")]
    engines = ("Single-fault", "NetBouncer", "007", "SCORE", "Set-reduce")
    topos = ("Clos-K10", "Clos-K14", "RRG-K14", "B4", "UsCarrier")
    rows = []
    for sc, sc_lbl in sc_labels:
        for eng in engines:
            cells = [f"{ad[sc][t][eng]['steps']:.1f} ({100.0 * ad[sc][t][eng]['exact']:.1f}%)" for t in topos]
            rows.append([sc_lbl, eng, *cells])
    _write_table(tables_dir, "table3_adapters", headers, rows, "Table 3: Mean perturbations (exact isolation %) by inference engine")


def _write_table4(data: Dict[str, Any], tables_dir: str) -> None:
    opt = data["opt"]
    headers = [
        "Topology",
        "n",
        "Mean |D_0|",
        "OPT cost",
        "FIVES (k=1) cost",
        "FIVES (k=2) cost",
        "NetPilot cost",
        "SmartOp cost",
        "OPT isolated",
        "FIVES (k=1) isolated",
        "FIVES (k=2) isolated",
        "NetPilot isolated",
        "SmartOp isolated",
    ]
    fmt_pct = lambda v: "---" if v is None else f"{100.0 * v:.1f}%"
    fmt_pm = lambda m, e: f"{m:.2f} +/- {e:.2f}"
    rows = []
    for key, label in (("B4", "B4"), ("UsC", "UsCarrier"), ("ASN2k", "ASN2k"), ("Kdl", "Kdl")):
        d = opt[key]
        eq0 = "---" if d["eq0_mean"] is None else f"{d['eq0_mean']:.1f}"
        rows.append([
            label,
            str(d["n"]),
            eq0,
            fmt_pm(d["OPT"]["cost"], d["OPT"]["cost_err"]),
            fmt_pm(d["FIVES (k=1)"]["cost"], d["FIVES (k=1)"]["cost_err"]),
            fmt_pm(d["FIVES (k=2)"]["cost"], d["FIVES (k=2)"]["cost_err"]),
            fmt_pm(d["NetPilot"]["cost"], d["NetPilot"]["cost_err"]),
            f"{d['SmartOp']['cost']:.2f}",
            fmt_pct(d["OPT"]["isolated"]),
            fmt_pct(d["FIVES (k=1)"]["isolated"]),
            fmt_pct(d["FIVES (k=2)"]["isolated"]),
            fmt_pct(d["NetPilot"]["isolated"]),
            fmt_pct(d["SmartOp"]["isolated"]),
        ])
    _write_table(tables_dir, "table4_opt", headers, rows, "Table 4: Mean cost (+/- 90% CI) and exact isolation on WAN topologies")


def _write_table5(data: Dict[str, Any], tables_dir: str) -> None:
    sweep = data["sweep"]
    headers = [
        "Topology",
        "Scenario",
        "FIVES steps",
        "FIVES prec",
        "FIVES exact",
        "FIVES time (s)",
        "FIVES disrupt",
        "NetPilot steps",
        "NetPilot prec",
        "NetPilot exact",
        "NetPilot time (s)",
        "NetPilot disrupt",
        "SmartOp steps",
        "SmartOp prec",
        "SmartOp exact",
        "SmartOp time (s)",
        "SmartOp disrupt",
    ]
    topo_labels = [
        ("Clos-K10", "Clos (K=10)"),
        ("Clos-K14", "Clos (K=14)"),
        ("Clos-K20", "Clos (K=20)"),
        ("RRG-K10", "Jellyfish (K=10)"),
        ("RRG-K14", "Jellyfish (K=14)"),
        ("RRG-K20", "Jellyfish (K=20)"),
        ("B4", "B4"),
        ("UsCarrier", "UsCarrier"),
        ("Kdl", "Kdl"),
        ("ASN2k", "ASN2k"),
    ]
    sc_labels = [("blackhole", "Black hole"), ("silent_drop", "Silent drop"), ("high_latency", "High latency")]
    rows = []
    for topo, t_lbl in topo_labels:
        for sc, sc_lbl in sc_labels:
            row = [t_lbl, sc_lbl]
            for scheme in ("FIVES", "NetPilot", "SmartOp"):
                d = sweep[topo][sc][scheme]
                row.extend([
                    f"{d['steps']['mean']:.2f}",
                    f"{d['precision']['mean']:.3f}",
                    f"{100.0 * d['localized']['mean']:.1f}%",
                    f"{d['ttl_s']['mean']:.0f}",
                    f"{d['disruption']['mean']:.1f}",
                ])
            rows.append(row)
    _write_table(tables_dir, "table5_sweep", headers, rows, "Table 5: Simulation results by topology and failure scenario")


TABLE_FUNCS: Dict[str, Callable[[Dict[str, Any], str], None]] = {
    "table3": _write_table3,
    "table4": _write_table4,
    "table5": _write_table5,
}


# ---------------------------------------------------------------------------
# Target resolution and CLI
# ---------------------------------------------------------------------------

def resolve_targets(only: Optional[Sequence[str]]) -> Tuple[List[str], List[str]]:
    if not only:
        return list(ALL_PLOTS), list(ALL_TABLES)
    plots: List[str] = []
    tables: List[str] = []
    valid = set(ALL_PLOTS) | set(ALL_TABLES) | set(ALIASES)
    for item in only:
        for raw in item.split(","):
            tok = raw.strip()
            if not tok:
                continue
            if tok.endswith(".pdf"):
                tok = tok[:-4]
            if tok not in valid:
                raise ValueError(f"Unknown --only target {tok!r}. Valid targets: {', '.join(sorted(valid))}")
            expanded: Iterable[str] = ALIASES[tok] if tok in ALIASES else (tok,)
            for t in expanded:
                if t in PLOT_DATA_DEPS and t not in plots:
                    plots.append(t)
                elif t in TABLE_DATA_DEPS and t not in tables:
                    tables.append(t)
    return plots, tables


def _run_dataset(name: str, quick: bool, workers: int) -> Dict[str, Any]:
    if name == "sweep":
        return benchmarks.run_sweep(trials=4 if quick else 200, workers=workers)
    if name == "campus":
        return benchmarks.run_campus(trials=4 if quick else 200, workers=workers)
    if name == "meta":
        return benchmarks.run_meta(trials_per_shard=1 if quick else 5, shards=2 if quick else 4, workers=workers)
    if name == "opt":
        return benchmarks.run_opt(trials=4 if quick else 200, kdl_trials=2 if quick else 19, workers=workers)
    if name == "adapters":
        return benchmarks.run_adapters(trials=4 if quick else 200, workers=workers)
    if name == "unitcost":
        return benchmarks.run_unitcost(trials=4 if quick else 200, workers=workers)
    raise ValueError(f"Unknown dataset {name!r}")


DATASET_FILES = {
    "sweep": "sweep_summary.json",
    "campus": "campus_summary.json",
    "meta": "meta_summary.json",
    "opt": "opt_summary.json",
    "adapters": "adapters_summary.json",
    "unitcost": "unitcost_summary.json",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproduce FIVES evaluation plots and tables (Tables 3-5).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plots-only", action="store_true", help="Render plots and tables from saved results without rerunning simulations")
    mode.add_argument("--quick", action="store_true", help="Rerun simulations with a small trial count before rendering")
    parser.add_argument("--only", nargs="+", default=None, help="Subset of figures, tables, or groups (e.g. fig5 fig6 table3 steps-ft)")
    parser.add_argument("--workers", type=int, default=max(1, min(os.cpu_count() or 1, 64)), help="Worker processes for simulations")
    parser.add_argument("--results-dir", default=os.path.join(REPO_ROOT, "results"), help="Directory holding summary JSON files")
    parser.add_argument("--outdir", default=os.path.join(REPO_ROOT, "results", "figures"), help="Output directory for PDF figures")
    parser.add_argument("--tables-dir", default=os.path.join(REPO_ROOT, "results", "tables"), help="Output directory for CSV/Markdown tables")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    plots, tables = resolve_targets(args.only)

    needed: Set[str] = set()
    for p in plots:
        needed |= PLOT_DATA_DEPS[p]
    for t in tables:
        needed |= TABLE_DATA_DEPS[t]

    data: Dict[str, Any] = {}
    for ds in sorted(needed):
        if args.plots_only:
            data[ds] = _load_json(args.results_dir, DATASET_FILES[ds])
        else:
            t0 = time.perf_counter()
            tag = "quick" if args.quick else "full"
            print(f"[run:{tag}] {ds} (workers={args.workers})...", flush=True)
            data[ds] = _run_dataset(ds, quick=args.quick, workers=args.workers)
            _dump_json(args.results_dir, DATASET_FILES[ds], data[ds])
            print(f"[run:{tag}] {ds} done in {time.perf_counter() - t0:.1f}s -> {DATASET_FILES[ds]}", flush=True)

    for p in plots:
        PLOT_FUNCS[p](data, args.outdir)
        print(f"[plot] {os.path.join(args.outdir, p + '.pdf')}", flush=True)

    for t in tables:
        TABLE_FUNCS[t](data, args.tables_dir)
        print(f"[table] {t} -> {args.tables_dir}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
