# -*- coding: utf-8 -*-
"""
Cross-season mortality displacement - publication figures (5 figures, TIF/PDF/PNG triplets)
==========================================================================================
Inputs (read-only, md5-fingerprinted one by one):
  results/stmf/event_panel.csv             event panel (Fig1 timeline; Fig2 per-lag entity CI recomputation)
  results/stmf/lag_curve.csv               pooled diff per lag (Fig2 main line + consistency assertion)
  results/stmf/age_gradient.csv            five age bands (Fig3)
  results/stmf/summary_numbers.json        main/band estimates, sensitivity, placebo (Fig4, in-figure numbers)
  results/stmf/verify_extra/summary_extra.json  era step / pre-pandemic / pure gap (Fig4)
  results/stmf/sensitivity.csv             sensitivity battery (FigS1 tornado)

Estimation convention (character-for-character identical to stmf_main.model_A; used for Fig2 CIs):
  per lag: within-entity d_e = mean(pct | severe_main) - mean(pct | ~severe_main)
  (eligible DTotal events of the main spec; severe labels fixed from the main spec);
  pooled D_w = sum(w_e * d_e) / sum(w_e) with w_e = the entity's severe-season count;
  entity-level 95% CI = D_w +/- t(0.975, n-1) * sd(d_e)/sqrt(n).
  Assertion: D_w matches the diff_pooled column of lag_curve.csv at every lag.

Outputs: 15 triplet files under figures/ + manifest.json (TIF 300 dpi LZW RGB with
resolution tag; PDF vector Type42; PNG 200 dpi preview; no EPS).
Wording discipline: the 0-13 band is negative in sign and not significant ("marginally
significant" is banned); the main window 26-52 is a falsification and the 14-25 inter-season
deficit is the main finding - figure text names objects only, never conclusion sentences.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from scipy import stats as sps
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "stmf"
OUT = ROOT / "figures"
SCRIPT_NAME = "code/figs_21.py"

SRC_MD5 = {
    "event_panel.csv": "0ad4421dde9e6dfe889b4a3b09820f0b",
    "lag_curve.csv": "5667af5f080459a16117d68b21d1afda",
    "age_gradient.csv": "dbc131f680b0818a1f03381e45ba3f3c",
    "sensitivity.csv": "b9ff87df5c17249a1dfd8dccafbfb42d",
    "placebo.csv": "f81c9b155941a6204e852296267fb4e3",
    "summary_numbers.json": "e19888ca9e6a7bb8092e9aaa8ddd6e00",
    "verify_extra/summary_extra.json": "ed6b63a97fd9efd0569608ae17dfddd2",
}

# Okabe-Ito palette, colorblind-safe, low saturation
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREY = "#8C8C8C"
C_LGREY = "#C9C9C9"
C_SKY = "#9ECAE1"      # CI band
C_BAR = "#A9C4D8"      # tornado bars


def fmt_pm(v):
    """Uniform minus sign U+2212 (consistent with the axis unicode_minus setting)."""
    return f"{v:+.2f}".replace("-", "\u2212")


def md5_of(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_style():
    plt.rcParams.update({
        "figure.dpi": 100, "figure.facecolor": "white",
        "font.size": 8, "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.linewidth": 0.6, "axes.labelsize": 8, "axes.titlesize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "black", "axes.axisbelow": True,
        "axes.prop_cycle": plt.cycler(color=[C_BLUE, C_VERM, "#009E73", "#CC79A7", "#000000"]),
        "xtick.major.size": 3, "xtick.minor.size": 2,
        "xtick.major.width": 0.6, "xtick.labelsize": 7, "xtick.direction": "out",
        "ytick.major.size": 3, "ytick.minor.size": 2,
        "ytick.major.width": 0.6, "ytick.labelsize": 7, "ytick.direction": "out",
        "lines.linewidth": 1.3, "lines.markersize": 4, "lines.markeredgewidth": 0.5,
        "legend.fontsize": 7, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.transparent": False,
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save_triplet(fig, short, out_dir=None):
    """PNG 200 dpi preview + PDF vector + TIF 300 dpi LZW RGB (with resolution tag).

    Write discipline: delivered saves only ever use the default out_dir (figures/);
    any re-render for comparison/verification must pass out_dir="/tmp/..." explicitly,
    and byte-level comparisons happen in /tmp too - touching any delivered file under
    figures/ after the manifest is generated is forbidden (the PDF embeds a CreationDate
    that changes on every re-save, breaking manifest consistency)."""
    base = Path(out_dir) if out_dir else OUT
    if not base.exists():
        base.mkdir(parents=True)
    stem = base / short
    png, pdf, tif = f"{stem}.png", f"{stem}.pdf", f"{stem}.tif"
    fig.savefig(png, dpi=200)
    fig.savefig(pdf, dpi=300)
    fig.savefig(tif, dpi=300)
    # TIF post-processing: composite RGBA onto a white RGB background, LZW compression + 300 dpi resolution tag
    im = Image.open(tif)
    if im.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", im.size, (255, 255, 255))
        rgba = im.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")
    im.save(tif, compression="tiff_lzw", dpi=(300, 300))
    plt.close(fig)
    return {"png": png, "pdf": pdf, "tif": tif}


# =====================================================================
# Data loading and fingerprint verification
# =====================================================================
def load_all():
    for rel, want in SRC_MD5.items():
        got = md5_of(RES / rel)
        assert got == want, f"fingerprint mismatch: {rel} got={got} want={want}"
    pct_cols = [f"pct_{l:02d}" for l in range(53)]
    panel = pd.read_csv(RES / "event_panel.csv",
                        usecols=["entity", "season", "season_window", "band",
                                 "severe_main", "eligible_main"] + pct_cols)
    lag = pd.read_csv(RES / "lag_curve.csv")
    age = pd.read_csv(RES / "age_gradient.csv")
    sens = pd.read_csv(RES / "sensitivity.csv")
    plac = pd.read_csv(RES / "placebo.csv")
    summ = json.loads((RES / "summary_numbers.json").read_text())
    extra = json.loads((RES / "verify_extra/summary_extra.json").read_text())
    return panel, lag, age, sens, plac, summ, extra


def lag_curve_with_ci(panel):
    """Recompute pooled diff + entity-level t CI per lag (formula copied from stmf_main.model_A / lag loop)."""
    dt = panel[(panel["band"] == "DTotal") & panel["eligible_main"]]
    pct_cols = [f"pct_{l:02d}" for l in range(53)]
    rows = []
    for l, col in enumerate(pct_cols):
        d = dt.dropna(subset=[col])
        des, ws = [], []
        for h, g in d.groupby("entity"):
            sev = g["severe_main"].to_numpy(bool)
            if sev.all() or not sev.any():
                continue
            y = g[col].to_numpy(float)
            des.append(y[sev].mean() - y[~sev].mean())
            ws.append(int(sev.sum()))
        des, ws = np.array(des), np.array(ws, float)
        n = len(des)
        pooled = float((ws * des).sum() / ws.sum())
        sd = float(des.std(ddof=1))
        se = sd / np.sqrt(n)
        tcrit = float(sps.t.ppf(0.975, n - 1))
        rows.append({"lag": l, "diff_pooled": pooled, "se": se,
                     "ci_lo": pooled - tcrit * se, "ci_hi": pooled + tcrit * se,
                     "n_entities": n})
    return pd.DataFrame(rows)


# =====================================================================
# Fig1 event timeline
# =====================================================================
def fig1(panel, out_dir=None):
    dt = panel[(panel["band"] == "DTotal") & panel["eligible_main"]].copy()
    ents = sorted(dt["entity"].unique())
    sh_ents = set(dt.loc[dt["season_window"] != "NH_W40-W20", "entity"].unique())
    ylab = [f"{e}  (SH)" if e in sh_ents else e for e in ents]
    yi = {e: i for i, e in enumerate(ents)}
    n_el, n_sev = len(dt), int(dt["severe_main"].sum())
    assert (n_el, n_sev) == (467, 134), f"event counts off: {n_el}/{n_sev}"

    fig, ax = plt.subplots(figsize=(7.2, 6.6), layout="constrained")
    for sev_flag, color, edge, s in [(False, C_LGREY, "#9A9A9A", 26),
                                     (True, C_VERM, "black", 32)]:
        sub = dt[dt["severe_main"] == sev_flag]
        ax.scatter(sub["season"], sub["entity"].map(yi), marker="s", s=s,
                   c=color, edgecolors=edge, linewidths=0.4, zorder=3)
    ax.set_yticks(range(len(ents)), ylab, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_ylim(len(ents) - 0.4, -0.9)
    ax.set_xlim(1994.6, 2025.9)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(4))
    ax.set_xlabel("Season (NH: start year of W40–W20 window; SH: calendar year)")
    ax.set_ylabel("STMF entity")
    # shaded reference: COVID-excluded seasons (NH 2019/20-2021/22, start years 2019-2021) are not plotted
    ax.axvspan(2018.5, 2021.5, color="#F2F2F2", zorder=0)
    ax.text(2020.0, -0.55, "COVID seasons excluded", ha="center", va="center",
            fontsize=6.3, color="#666666", zorder=1)
    ax.text(1995.0, 1.1, f"{n_el} eligible entity-seasons\n({n_sev} severe)",
            ha="left", va="center", fontsize=7, color="black", zorder=1)
    handles = [
        Line2D([], [], marker="s", ls="none", markersize=5.4, markerfacecolor=C_VERM,
               markeredgecolor="black", markeredgewidth=0.4, label="Severe (top C3 quartile within entity)"),
        Line2D([], [], marker="s", ls="none", markersize=5.0, markerfacecolor=C_LGREY,
               markeredgecolor="#9A9A9A", markeredgewidth=0.4, label="Non-severe (eligible)"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=2)
    return fig, save_triplet(fig, "fig1_event_timeline", out_dir=out_dir)


# =====================================================================
# Fig2 lag 0-52 curve (main-finding figure)
# =====================================================================
def fig2(lag, ci, out_dir=None):
    assert len(ci) == 53
    ref = lag.set_index("lag")["diff_pooled"]
    for _, r in ci.iterrows():
        assert abs(r["diff_pooled"] - ref.loc[r["lag"]]) < 1e-10, \
            f"lag {r['lag']} pooled diff disagrees with lag_curve.csv"
    # lag 33 is estimable for only 12 entities (a data-availability fact, matching the
    # n_entities column of lag_curve.csv)
    assert ci["n_entities"].min() >= 10

    fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    x = ci["lag"].to_numpy()
    ax.fill_between(x, ci["ci_lo"], ci["ci_hi"], color=C_SKY, alpha=0.55,
                    lw=0, label="Entity-level 95% CI", zorder=1)
    ax.plot(x, ci["diff_pooled"], color=C_BLUE, lw=1.4, marker="o", ms=2.6,
            markerfacecolor=C_BLUE, markeredgecolor="white", markeredgewidth=0.3,
            zorder=3, label="Severe − non-severe (pooled)")
    ax.axhline(0, color="#555555", lw=0.7, ls=(0, (4, 3)), zorder=2)
    # highlight the 14-25 inter-season gap
    ax.axvspan(14, 25, color="#F5E9D0", zorder=0)
    # dashed vertical line at the NH next-season onset, lag=20; SH = 26 noted in text
    ax.axvline(20, color=C_GREY, lw=0.8, ls=(0, (2, 2)), zorder=2)
    ylo, yhi = ax.get_ylim()
    ax.text(13.6, yhi - 0.12 * (yhi - ylo), "Inter-season gap (weeks 14–25)",
            ha="right", va="center", fontsize=7, color="#7A6A3F", zorder=4)
    ax.text(20.6, ylo + 0.10 * (yhi - ylo),
            "Next season onset\n(NH: lag 20; SH: lag 26)", ha="left", va="bottom",
            fontsize=6.6, color="#555555", zorder=4)
    ax.set_xlim(-0.8, 52.8)
    ax.set_ylim(ylo, yhi)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
    ax.set_xlabel("Weeks after season end (lag)")
    ax.set_ylabel("Mortality deviation difference\n(percentage points)")
    ax.legend(loc="lower left")
    return fig, save_triplet(fig, "fig2_lag_curve", out_dir=out_dir)


# =====================================================================
# Fig3 age gradient
# =====================================================================
def fig3(age, out_dir=None):
    order = ["D0_14", "D15_64", "D65_74", "D75_84", "D85p"]
    lab = ["0–14", "15–64", "65–74", "75–84", "85+"]
    a = age.set_index("band").loc[order]
    fig, ax = plt.subplots(figsize=(5.0, 3.4), layout="constrained")
    xs = np.arange(5)
    ax.axhline(0, color="#555555", lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.errorbar(xs, a["A_estimate"], yerr=[a["A_estimate"] - a["A_ci_lo"],
                                           a["A_ci_hi"] - a["A_estimate"]],
                fmt="o", ms=5, color=C_BLUE, ecolor=C_BLUE, elinewidth=1.1,
                capsize=3, capthick=1.1, markeredgecolor="white",
                markeredgewidth=0.4, zorder=3)
    ax.set_xticks(xs, lab)
    ax.set_xlabel("Age band (years)")
    ax.set_ylabel("Severe − non-severe, lags 26–52\n(percentage points)")
    ax.set_xlim(-0.55, 4.55)
    return fig, save_triplet(fig, "fig3_age_gradient", out_dir=out_dir)


# =====================================================================
# Fig4 transparency panel (forest)
# =====================================================================
def fig4(summ, extra, out_dir=None):
    me = summ["main_estimate"]
    rows = [
        # (label, est, lo, hi, group)
        ("Main estimate (C3, lags 26–52)", me["pooled_weighted"], me["ci_lo"], me["ci_hi"], "main"),
        ("Exposure C1 (A/H3 positive count)", *_pick(summ, "C1_positive"), "sens"),
        ("COVID seasons included", *_pick(summ, "COVID_included"), "sens"),
        ("Baseline 3 harmonics", *_pick(summ, "baseline_3_harmonics"), "sens"),
        ("Era step (B regression, per SD)",
         extra["item2_era_step"]["era_step"]["coef_C3_z"], None, None, "reg"),
        ("Pre-pandemic subsample",
         extra["item1_pre_pandemic"]["severe_frozen_from_main"]["estimate"],
         extra["item1_pre_pandemic"]["severe_frozen_from_main"]["ci_lo"],
         extra["item1_pre_pandemic"]["severe_frozen_from_main"]["ci_hi"], "sens"),
        ("Pure inter-season gap (NH 14–19 / SH 14–25)",
         extra["item3_pure_gap"]["pure_gap"]["estimate"],
         extra["item3_pure_gap"]["pure_gap"]["ci_lo"],
         extra["item3_pure_gap"]["pure_gap"]["ci_hi"], "sens"),
        ("Placebo: B/Victoria exposure",
         summ["placebo"][0]["A_estimate"], summ["placebo"][0]["A_ci_lo"],
         summ["placebo"][0]["A_ci_hi"], "plac"),
        ("Placebo reference: influenza B total",
         summ["placebo"][1]["A_estimate"], summ["placebo"][1]["A_ci_lo"],
         summ["placebo"][1]["A_ci_hi"], "plac"),
    ]
    # era_step B-coefficient CI: coef +/- 1.96*SE (cluster-robust SE from summary_extra)
    es = extra["item2_era_step"]["era_step"]
    rows[4] = (rows[4][0], es["coef_C3_z"],
               es["coef_C3_z"] - 1.96 * es["se"], es["coef_C3_z"] + 1.96 * es["se"], "reg")

    grp_style = {
        "main": dict(marker="o", color=C_VERM, fill=True),
        "sens": dict(marker="s", color=C_BLUE, fill=True),
        "reg": dict(marker="D", color="#E69F00", fill=False),
        "plac": dict(marker="^", color=C_GREY, fill=True),
    }

    fig = plt.figure(figsize=(7.2, 4.6), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[2.9, 1.25])
    ax = fig.add_subplot(gs[0, 0])
    axn = fig.add_subplot(gs[0, 1])
    n = len(rows)
    ys = np.arange(n)
    ax.axvline(0, color="#555555", lw=0.7, ls=(0, (4, 3)), zorder=1)
    for i, (lab, est, lo, hi, grp) in enumerate(rows):
        st = grp_style[grp]
        if grp == "main":
            ax.plot([lo, hi], [i, i], color=st["color"], lw=1.6, zorder=2)
        else:
            ax.plot([lo, hi], [i, i], color=st["color"], lw=1.0, zorder=2)
        for v in (lo, hi):
            ax.plot([v, v], [i - 0.14, i + 0.14], color=st["color"], lw=1.0, zorder=2)
        if st["fill"]:
            ax.plot(est, i, st["marker"], ms=5, color=st["color"],
                    markeredgecolor="white", markeredgewidth=0.4, zorder=3)
        else:
            ax.plot(est, i, st["marker"], ms=4.5, mfc="white", mec=st["color"],
                    mew=1.0, zorder=3)
        # numeric column
        txt = f"{fmt_pm(est)} [{fmt_pm(lo)}, {fmt_pm(hi)}]"
        axn.text(0.02, i, txt, ha="left", va="center", fontsize=6.8,
                 fontweight="bold" if grp == "main" else "normal")
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_ylim(n - 0.5, -0.6)
    axn.set_ylim(n - 0.5, -0.6)   # same ylim as the data panel so out-of-range text cannot blow up the layout
    axn.set_yticks([])
    axn.set_xticks([])
    for sp in ("top", "right", "left", "bottom"):
        axn.spines[sp].set_visible(False)
    lo_all = min(r[2] for r in rows)
    hi_all = max(r[3] for r in rows)
    ax.set_xlim(lo_all - 0.55, hi_all + 0.55)
    ax.set_xlabel("Severe − non-severe mortality deviation (percentage points)")
    axn.set_xlabel("Estimate [95% CI]", fontsize=7)
    handles = [
        Line2D([], [], marker="o", ls="none", mfc=C_VERM, mec="white", ms=5, label="Main estimate"),
        Line2D([], [], marker="s", ls="none", mfc=C_BLUE, mec="white", ms=5, label="Sensitivity variant"),
        Line2D([], [], marker="D", ls="none", mfc="white", mec="#E69F00", ms=4.5,
               label="B regression coef. (per SD)"),
        Line2D([], [], marker="^", ls="none", mfc=C_GREY, mec="white", ms=5,
               label="Negative control / placebo"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=4)
    return fig, save_triplet(fig, "fig4_robustness_forest", out_dir=out_dir)


def _pick(summ, variant):
    r = next(v for v in summ["sensitivity"] if v["variant"] == variant)
    return r["A_estimate"], r["A_ci_lo"], r["A_ci_hi"]


# =====================================================================
# FigS1 sensitivity tornado
# =====================================================================
def figS1(sens, summ, out_dir=None):
    main = summ["main_estimate"]["pooled_weighted"]
    rows = []
    for _, r in sens.iterrows():
        if r["variant"] == "main_C3_2harmonics":
            continue
        rows.append((r["variant"], r["A_estimate"], r["A_ci_lo"], r["A_ci_hi"]))
    rows.sort(key=lambda t: -abs(t[1] - main))
    lab_map = {
        "C2_positivity": "Exposure = C2 positivity rate",
        "C1_positive": "Exposure = C1 positive count",
        "COVID_included": "COVID seasons included",
        "baseline_3_harmonics": "Baseline 3 harmonics",
    }
    fig, ax = plt.subplots(figsize=(7.2, 3.4), layout="constrained")
    n = len(rows)
    for i, (v, est, lo, hi) in enumerate(rows):
        ax.barh(i, est - main, left=main, height=0.52, color=C_BAR,
                edgecolor="#6B8EA4", linewidth=0.6, zorder=2)
        off = 0.07 if est >= main else -0.07
        ha = "left" if est >= main else "right"
        # if a bar-end label would cross the zero reference line (text half-width ~= 0.35),
        # move it above/below the bar end to avoid overlapping the line
        x_end = est + off
        crosses_zero = (x_end < 0 < x_end + 0.35) if ha == "left" else \
                       (x_end - 0.35 < 0 < x_end)
        if crosses_zero:
            ax.text(est - 0.03, i + 0.40, f"{fmt_pm(est)}", ha="right", va="top",
                    fontsize=6.8, zorder=3)
        else:
            ax.text(x_end, i, f"{fmt_pm(est)}", ha=ha, va="center",
                    fontsize=6.8, zorder=3)
    ax.axvline(0, color="#555555", lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.axvline(main, color=C_VERM, lw=1.1, zorder=3)
    ax.text(main - 0.06, -0.62, f"Main estimate {fmt_pm(main)}", ha="right", va="bottom",
            fontsize=6.8, color=C_VERM, zorder=4)
    ax.set_yticks(range(n), [lab_map[r[0]] for r in rows])
    ax.invert_yaxis()
    ax.set_ylim(n - 0.4, -1.0)
    lo_all = min(min(r[1], main) for r in rows)
    hi_all = max(max(r[1], main) for r in rows)
    ax.set_xlim(lo_all - 0.45, hi_all + 0.45)
    ax.set_xlabel("Severe − non-severe mortality deviation (percentage points)")
    return fig, save_triplet(fig, "figS1_sensitivity_tornado", out_dir=out_dir)


# =====================================================================
# manifest
# =====================================================================
def build_manifest(out_files, per_fig_sources):
    manifest = {"generated_by": SCRIPT_NAME, "spec": {
        "tif": "300 dpi, LZW, RGB, resolution tag",
        "pdf": "vector, TrueType 42 embedded",
        "png": "200 dpi preview"}, "figures": {}}
    fig_meta = {
        "fig1_event_timeline": "Event timeline of severe and non-severe influenza seasons across 37 STMF entities",
        "fig2_lag_curve": "Severe minus non-severe all-cause mortality deviation by lag, weeks 0 to 52",
        "fig3_age_gradient": "Age-stratified severe minus non-severe mortality difference, lags 26 to 52",
        "fig4_robustness_forest": "Main estimate, sensitivity variants, and negative controls",
        "figS1_sensitivity_tornado": "Swing of the main estimate across sensitivity settings",
    }
    for short, srcs in per_fig_sources.items():
        entry = {"caption_title": fig_meta[short], "script": SCRIPT_NAME,
                 "data_sources": {s: SRC_MD5[s] for s in srcs}, "files": {}}
        for ext in ("tif", "pdf", "png"):
            p = OUT / f"{short}.{ext}"
            e = {"md5": md5_of(p), "bytes": p.stat().st_size}
            if ext in ("tif", "png"):
                with Image.open(p) as im:
                    e.update({"width_px": im.width, "height_px": im.height,
                              "dpi": [float(d) for d in im.info.get("dpi", [])],
                              "mode": im.mode, "compression": im.info.get("compression", "raw")})
            else:
                e["page"] = "vector"
            entry["files"][ext] = e
        manifest["figures"][short] = entry
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False))


def verify_manifest():
    """Self-audit: re-hash each of the 15 delivered files and reconcile against manifest.json,
    raising on any mismatch.

    Background: matplotlib PDFs get a new CreationDate on every re-save (content identical,
    md5 different), so the manifest must be the last step after all files are final, and it
    must be re-read from disk and verified."""
    manifest = json.loads((OUT / "manifest.json").read_text())
    n = 0
    for short, entry in manifest["figures"].items():
        for ext, rec in entry["files"].items():
            p = OUT / f"{short}.{ext}"
            got = md5_of(p)
            assert got == rec["md5"], \
                f"manifest stale: {p.name} on disk {got} != recorded {rec['md5']}"
            assert p.stat().st_size == rec["bytes"], \
                f"manifest stale: {p.name} bytes {p.stat().st_size} != {rec['bytes']}"
            n += 1
    return n


# =====================================================================
def main():
    set_style()
    panel, lag, age, sens, plac, summ, extra = load_all()
    ci = lag_curve_with_ci(panel)
    outs = {}
    outs["fig1_event_timeline"], _ = fig1(panel)
    outs["fig2_lag_curve"], _ = fig2(lag, ci)
    outs["fig3_age_gradient"], _ = fig3(age)
    outs["fig4_robustness_forest"], _ = fig4(summ, extra)
    outs["figS1_sensitivity_tornado"], _ = figS1(sens, summ)
    per_fig_sources = {
        "fig1_event_timeline": ["event_panel.csv", "summary_numbers.json"],
        "fig2_lag_curve": ["lag_curve.csv", "event_panel.csv"],
        "fig3_age_gradient": ["age_gradient.csv"],
        "fig4_robustness_forest": ["summary_numbers.json", "verify_extra/summary_extra.json"],
        "figS1_sensitivity_tornado": ["sensitivity.csv", "summary_numbers.json"],
    }
    build_manifest(outs, per_fig_sources)
    n = verify_manifest()
    print(f"== figure triplets + manifest.json complete (manifest re-read reconciled {n}/15, all match) ==")
    for short in outs:
        for ext in ("tif", "pdf", "png"):
            p = OUT / f"{short}.{ext}"
            print(f"   {p.name}  md5={md5_of(p)}  {p.stat().st_size:,} B")


if __name__ == "__main__":
    main()
