"""Result figures of the CMPB manuscript (v4). Every value is read from the result JSONs.

m2_quantitative_overview   mean, SD and single cases of all methods on the four datasets
m2_statistical_fair_panel  per-case results and accuracy versus regularity
m2_ablation_biomechanics   single-factor ablations and the temporal control experiment
Drawn at printed width (7.1 in), so font sizes below are printed sizes. Colour: BioSlide-4DGS blue, other methods
grey; in the per-case figure one fixed colour and marker per method. Open = also receives the reference mask.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

M2 = Path(__file__).resolve().parent.parent
R3 = M2 / "results_v3" if (M2 / "results_v3").exists() else M2 / "results"            # "results" in the released repository
RO = M2 / "results_official"
OUT_PDF = OUT_PNG = [M2 / "figures"]
(M2 / "figures").mkdir(exist_ok=True)
rd = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
L = rd(R3 / "part1_lungct_sota_and_ablations.json")["per_case"]
C = rd(R3 / "part2_thoraxcbct_sota_and_ablations.json")["per_pair"]
N = rd(R3 / "part4_nlst_val_external.json")["per_case"]
D1 = rd(R3 / "part3_multibreath_4dct_periodic.json")["per_patient"]
D15 = rd(R3 / "4dct_multibreath_5breaths.json")
AB, GT, PF = rd(RO / "clean_ablations.json"), rd(RO / "bioslide_gtmask.json"), rd(RO / "4dct_convexadam_periodic_fit.json")
OURS, J4, P3, CA9 = "BioSlide_4DGS_Full", "BioSlide_4DGS_JointPeriodic", "BioSlide_3DGS_9xPairwise", "convexAdam_9xPairwise"
OGT = "ours_GT"
if GT:  # results of our method with the reference moving mask, stored next to the other methods
    for c in L:
        if c in GT: L[c][OGT] = GT[c]
    for c in N:
        if c in GT: N[c][OGT] = GT[c]
BLUE, BLUE_L, GREY, GREY_L, T1, T2, GRID = "#257de0", "#9cc4f2", "#8b93a0", "#cdd2d9", "#191919", "#555555", "#e5e7eb"
NM = {"VoxelMorph": "VoxelMorph", "LapIRN": "LapIRN", "TransMorph": "TransMorph", "CorrMLP": "CorrMLP", "IDIR": "IDIR",
      "GaussianDIR": "GaussianDIR", "uniGradICON_noIO": "uniGradICON", "multiGradICON_noIO": "multiGradICON",
      "uniGradICON_IO50": "uniGradICON + IO", "multiGradICON_IO50": "multiGradICON + IO", "convexAdam_raw": "convexAdam (no masks)", "convexAdam_auto": "convexAdam (auto mask)",
      "convexAdam_mask": "convexAdam GT*", "convexAdam_bodyFOV": "convexAdam (FOV mask)", OURS: "BioSlide-4DGS (ours)",
      OGT: "BioSlide-4DGS GT* (ours)", CA9: "convexAdam, pairwise", P3: "BioSlide-3DGS, pairwise", J4: "BioSlide-4DGS, joint"}
for b in ("uniGradICON_noIO", "multiGradICON_noIO", "uniGradICON_IO50", "multiGradICON_IO50"):
    NM[b + "_GT"] = NM[b] + " GT*"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.6, "axes.titlesize": 7.2, "axes.titleweight": "bold",
                     "axes.labelsize": 6.6, "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "legend.fontsize": 6.0,
                     "axes.edgecolor": "#9ca3af", "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.5, "pdf.fonttype": 42})
isgt = lambda k: k.endswith("_GT") or k == "convexAdam_mask"
isours = lambda k: k in (OURS, OGT, J4)


def vals(pc, k, f, cs=None):
    return np.array([pc[c][k][f] for c in (cs or sorted(pc))], float)


def save(fig, stem):
    for d in OUT_PDF:
        if d.exists(): fig.savefig(d / f"{stem}.pdf", facecolor="white")
    for d in OUT_PNG:
        if d.exists():
            fig.savefig(d / f"{stem}.png", dpi=400, facecolor="white")
    plt.close(fig)
    print("saved", stem)


def names(ax, y, keys, extra=None):
    ax.set_yticks(y)
    ax.set_yticklabels([NM.get(k, k) + (extra or {}).get(k, "") for k in keys])
    for t, k in zip(ax.get_yticklabels(), keys):
        if isours(k):
            t.set_fontweight("bold"); t.set_color(BLUE)
    ax.tick_params(axis="y", length=0)


def bars(ax, keys, series, colors, h=0.36, lab=True, fmt="{:.2f}", dots=True, pad=None, clip=None):
    """series: list (one per measure) of dict key->array of cases; drawn as grouped horizontal bars."""
    y, ns = np.arange(len(keys), dtype=float), len(series)
    off = [0.0] if ns == 1 else [-(h / 2 + 0.015), h / 2 + 0.015]
    xmax = clip or max((v.mean() + v.std()) for s in series for v in s.values())
    pad = pad or xmax * 0.012
    for s, o, cm in zip(series, off, colors):
        for i, k in enumerate(keys):
            v = s[k]
            g = isgt(k) or k == OGT  # open bar: also receives the reference mask
            ax.barh(y[i] + o, v.mean(), h if ns > 1 else 0.62, color="white" if g else cm(k), lw=0.8 if g else 0, edgecolor=cm(k) if g else "none", zorder=2)
            ax.errorbar(v.mean(), y[i] + o, xerr=[[0], [v.std()]], color=T2, lw=0.6, capsize=1.3, capthick=0.6, zorder=3)
            if dots:
                ax.scatter(v, np.full(len(v), y[i] + o), s=2.6, color=T1, alpha=0.65, lw=0, zorder=4)
            if lab:
                right = max(v.mean() + v.std(), v.max() if dots else 0)
                ax.text(min(right, xmax * 1.6) + pad, y[i] + o, fmt.format(v.mean()), va="center", fontsize=5.6, color=T1,
                        fontweight="bold" if isours(k) else "normal")
    ax.set_ylim(len(keys) - 0.4, -0.6)
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    return y


dark = lambda k: BLUE if isours(k) else GREY
light = lambda k: BLUE_L if isours(k) else GREY_L


def overview():
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 6.5), layout="constrained", gridspec_kw=dict(height_ratios=[1.28, 1]))
    # (a) LungCT
    ax = axes[0, 0]
    ks = [k for k in NM if k in L["LungCT_0001"]]
    grp = [k for k in ks if not isgt(k) and k != OGT] , [k for k in ks if isgt(k) or k == OGT]
    ks = [k for g in grp for k in sorted(g, key=lambda k: vals(L, k, "TRE_lm_mm").mean())]
    y = bars(ax, ks, [{k: vals(L, k, "TRE_lm_mm") for k in ks}, {k: vals(L, k, "TRE_kp_mm") for k in ks}], [dark, light])
    names(ax, y, ks)
    sep = len(grp[0]) - 0.5
    ax.axhline(sep, color=T2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlim(0, 21.5); ax.set_xlabel("target registration error (mm)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=GREY_L)],
              labels=["landmarks", "keypoints"], loc="lower right", frameon=True, framealpha=0.95, edgecolor="none", handlelength=1)
    ax.set_title("(a) LungCT, 3 patients", loc="left")
    # (b) NLST
    ax = axes[0, 1]
    ten = sorted(N); bad = [c for c in N if "0106" in c][0]
    ks = [k for k in NM if k in N[bad]]
    grp = [k for k in ks if not isgt(k) and k != OGT], [k for k in ks if isgt(k) or k == OGT]
    ks = [k for g in grp for k in sorted(g, key=lambda k: vals(N, k, "TRE_kp_mm", ten).mean())]
    y = bars(ax, ks, [{k: vals(N, k, "TRE_kp_mm", ten) for k in ks}], [dark], lab=False)
    for i, k in enumerate(ks):
        v = vals(N, k, "TRE_kp_mm", ten)
        ax.text(14.8, y[i], f"{v.mean():.2f}", va="center", ha="right", fontsize=5.8, fontweight="bold" if isours(k) else "normal")
        ax.text(17.3, y[i], f"{N[bad][k]['TRE_kp_mm']:.1f}", va="center", ha="right", fontsize=5.8, color="#b42318" if N[bad][k]["TRE_kp_mm"] > 10 else T1)
    ax.text(14.8, -0.75, "mean", ha="right", fontsize=5.8, color=T2); ax.text(17.3, -0.75, "0106", ha="right", fontsize=5.8, color=T2)
    names(ax, y, ks); ax.axhline(len(grp[0]) - 0.5, color=T2, lw=0.6, ls=(0, (2, 2)))
    ax.set_ylim(len(ks) - 0.4, -1.05); ax.set_xlim(0, 17.5); ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("keypoint error (mm), ten patients"); ax.set_title("(b) NLST, external test", loc="left")
    # (c) CBCT
    ax = axes[1, 0]
    ks = [k for k in NM if k in C["ThoraxCBCT_0000_01"] and k != OGT]
    ks = sorted(ks, key=lambda k: vals(C, k, "TRE_mean_mm").mean())
    y = bars(ax, ks, [{k: vals(C, k, "TRE_mean_mm") for k in ks}], [dark])
    NM["convexAdam_auto"] = "convexAdam (lung masks)"
    names(ax, y, ks, {k: "$^\\ddagger$" for k in ks if k.startswith("multi")})
    NM["convexAdam_auto"] = "convexAdam (auto mask)"
    u = vals(C, "Identity", "TRE_mean_mm").mean()
    ax.axvline(u, color=T1, lw=0.8, ls=(0, (3, 2)), zorder=5)
    ax.text(u + 0.3, -0.95, f"before registration {u:.2f}", fontsize=5.6, color=T2, ha="left", va="center")
    ax.set_ylim(len(ks) - 0.4, -1.2); ax.set_xlim(0, 23); ax.set_xlabel("keypoint error (mm)")
    ax.set_title("(c) ThoraxCBCT, 6 pairs", loc="left")
    # (d) 4D-CT
    ax = axes[1, 1]
    f = "Temporal_Accel_mm_ph2"
    up = {CA9: vals(D15, CA9, f)}
    NM["ca4"] = "convexAdam, lung masks"
    if "convexAdam_auto" in D15["P112_MP1"]: up["ca4"] = vals(D15, "convexAdam_auto", f)
    if PF:
        for h in (1, 2, 3): NM[f"pf{h}"] = f"convexAdam, fit $H$={h}"; up[f"pf{h}"] = np.array([PF[c][f"H{h}"][f] for c in sorted(PF)])
    up.update({P3: vals(D15, P3, f), J4: vals(D15, J4, f)})
    lo = {}
    for k in ("uniGradICON_noIO", "multiGradICON_noIO", "uniGradICON_IO50", "multiGradICON_IO50", "GaussianDIR", CA9, J4):
        if any(k not in D1[c] for c in D1): continue
        lo[k + "#"] = vals(D1, k, f); NM[k + "#"] = NM[k].replace(", pairwise", "").replace(", joint", "")
    up, lo = [dict(sorted(g.items(), key=lambda q: q[1].mean())) for g in (up, lo)]
    ks = list(up) + list(lo)
    y = bars(ax, ks, [{**up, **lo}], [lambda k: BLUE if k.startswith("BioSlide_4DGS") else GREY], h=0.62)
    names(ax, y, ks)
    for t, k in zip(ax.get_yticklabels(), ks):
        if k.startswith("BioSlide_4DGS"): t.set_fontweight("bold"); t.set_color(BLUE)
    ax.axhline(len(up) - 0.5, color=T2, lw=0.6, ls=(0, (2, 2)))
    ax.text(4.3, 0 - 0.75, "15 cycles", ha="right", fontsize=5.8, color=T2)
    ax.text(4.3, len(up) + 0.1, "first cycle of\neach patient", ha="right", va="center", fontsize=5.8, color=T2)
    ax.set_ylim(len(ks) - 0.4, -1.1); ax.set_xticks([0, 1, 2, 3]); ax.set_xlim(0, 4.35); ax.set_xlabel("trajectory acceleration (mm/phase²)")
    ax.set_title("(d) 4D-CT, temporal coherence", loc="left")
    save(fig, "m2_quantitative_overview")


SER = [("GaussianDIR", "#f2a600", "v"), ("uniGradICON_IO50", "#881337", "o"), ("convexAdam_auto", "#f47230", "s"),
       ("convexAdam_mask", "#f47230", "s"), (OURS, BLUE, "D")]


def cases():
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.0), layout="constrained")

    def strip(ax, pc, f, ser, ticks, before=True, log=False):
        cs = sorted(pc); x = np.arange(len(cs)); ns = len(ser) + int(before)
        for i in range(0, len(cs), 2):
            ax.axvspan(i - 0.5, i + 0.5, color="#f5f6f8", lw=0, zorder=0)
        if before:
            ax.scatter(x - 0.36, vals(pc, "Identity", f), s=20, marker="_", color=T1, lw=1.2, label="before registration", zorder=3)
        for j, (k, c, m) in enumerate(ser):
            dx = -0.36 + 0.72 * (j + int(before)) / max(ns - 1, 1)
            hollow = isgt(k)
            ax.scatter(x + dx, vals(pc, k, f), s=20 if k != OURS else 26, marker=m, facecolor="white" if hollow else c, edgecolor=c,
                       lw=0.9, label=NM[k], zorder=5 if k == OURS else 4)
        ax.set_xticks(x); ax.set_xticklabels(ticks); ax.set_xlim(-0.5, len(cs) - 0.5)
        if log: ax.set_yscale("log")
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)

    ax = axes[0, 0]
    strip(ax, L, "TRE_lm_mm", SER, sorted(L), log=True)
    ax.set_ylim(1.2, 60); ax.set_yticks([2, 5, 10, 20]); ax.set_yticklabels(["2", "5", "10", "20"]); ax.minorticks_off()
    ax.set_ylabel("landmark error (mm, log scale)"); ax.legend(ncol=2, loc="upper right", frameon=False, handletextpad=0.3, columnspacing=0.8)
    ax.set_title("(a) LungCT, per patient", loc="left")
    ax = axes[0, 1]
    strip(ax, N, "TRE_kp_mm", SER, [c[-4:] for c in sorted(N)], log=True)
    ax.set_ylim(0.55, 400); ax.set_yticks([1, 3, 10, 30]); ax.set_yticklabels(["1", "3", "10", "30"]); ax.minorticks_off()
    ax.set_ylabel("keypoint error (mm, log scale)"); ax.legend(ncol=2, loc="upper right", frameon=False, handletextpad=0.3, columnspacing=0.8)
    ax.set_title("(b) NLST, per patient", loc="left")
    ax = axes[1, 0]
    ser = [("CorrMLP", "#00a07f", "^"), SER[0], SER[1], ("convexAdam_raw", "#f47230", "s"), SER[4]]
    strip(ax, C, "TRE_mean_mm", ser, [c[11:].replace("_", "\nfraction ") for c in sorted(C)])
    ax.set_ylim(6.5, 23.5); ax.set_ylabel("keypoint error (mm)")
    ax.legend(ncol=2, loc="upper right", frameon=False, handletextpad=0.3, columnspacing=0.8)
    ax.set_title("(c) ThoraxCBCT, per pair", loc="left")
    # (d)
    ax = axes[1, 1]
    ks = [k for k in NM if k in C["ThoraxCBCT_0000_01"] and k != OGT]
    pts = []
    for k in ks:
        sx, ty, nd = (vals(C, k, f).mean() for f in ("SDlogJ", "TRE_mean_mm", "NDV_pct"))
        ax.scatter(sx, ty, s=30 if k == OURS else 20, marker="x" if nd > 0 else ("D" if k == OURS else "o"), color=BLUE if k == OURS else GREY,
                   lw=1.1 if nd > 0 else 0, zorder=4)
        pts.append([sx, ty, NM[k].replace("auto mask", "lung masks") + (f" ({nd:.1f}%)" if nd >= 0.1 else ""), k])
    u = vals(C, "Identity", "TRE_mean_mm").mean()
    ax.axhline(u, color=T1, lw=0.7, ls=(0, (3, 2))); ax.text(2.42, u - 0.12, "before registration", fontsize=5.6, color=T2, ha="right", va="top")
    left = sorted([p for p in pts if p[0] < 0.6], key=lambda p: p[1]); yl, last = [], -9
    for p in left:
        yy = max(p[1], last + 0.36, 12.97 if p[1] > 12 else 0) if p[3] != OURS else p[1]; yl.append(yy); last = yy
    sh = 0.0
    for yy, p in zip(yl, left):
        yy = yy - (sh if p[3] != OURS else 0)
        ax.plot([p[0] + 0.02, 0.62], [p[1], yy], color=GREY_L, lw=0.5, zorder=1)
        ax.text(0.64, yy, p[2], fontsize=5.6, va="center", color=BLUE if p[3] == OURS else T1, fontweight="bold" if p[3] == OURS else "normal")
    for p in pts:
        if p[0] >= 0.6:
            low = p[3] in ("CorrMLP", "convexAdam_auto")
            ax.text(p[0] + (0.03 if low else 0), p[1] + (-0.42 if p[3] == "convexAdam_auto" else -0.18 if low else 0.25), p[2], fontsize=5.6, ha="right" if p[0] > 2 else "left", va="top" if low else "bottom")
    ax.set_xlim(0, 2.5); ax.set_ylim(8.8, 16.2); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("SDlogJ, irregularity of volume change"); ax.set_ylabel("keypoint error (mm)")
    ax.set_title("(d) ThoraxCBCT, accuracy and regularity", loc="left")
    save(fig, "m2_statistical_fair_panel")


VN = {"full": "full method", "gate_off": "no pleural gate", "elastic_off": "no elasticity, no correction", "res_off": "no residual field",
      "surface_off": "no lung-surface terms", "mind_off": "no MIND-SSC in refinement", "no_prior": "no learned prior", "prior_only": "prior only, no refinement"}


def ablation():
    """Paired view: change of the error when one mechanism is removed (one dot per case), and volume regularity on CBCT."""
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.3), layout="constrained", gridspec_kw=dict(width_ratios=[1.0, 1.15, 0.85]))

    def delta(ax, a, ks, fs, cols, title, lab):
        y = np.arange(len(ks), dtype=float); h = 0.34 if len(fs) > 1 else 0.6
        off = [-(h / 2 + 0.015), h / 2 + 0.015] if len(fs) > 1 else [0.0]
        D = {(k, f): vals(a, k, f) - vals(a, "full", f) for k in ks for f in fs}
        hi, lo = max(v.max() for v in D.values()), min(v.min() for v in D.values()); w = hi - min(lo, 0)
        for f, o, c in zip(fs, off, cols):
            for i, k in enumerate(ks):
                v = D[k, f]
                ax.barh(y[i] + o, v.mean(), h, color=c, zorder=2); ax.scatter(v, np.full(len(v), y[i] + o), s=3.2, color=T1, alpha=0.7, lw=0, zorder=4)
                ax.text(max(v.max(), 0) + 0.03 * w, y[i] + o, "reference" if k == "full" else f"{v.mean():+.2f}".replace("-", "\u2212"), va="center", fontsize=5.8, color=T1)
        ax.axvline(0, color=T1, lw=0.7, zorder=5); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_yticks(y); ax.set_yticklabels([VN[k] for k in ks]); ax.tick_params(axis="y", length=0); ax.set_ylim(len(ks) - 0.4, -0.6)
        ax.set_xlim(min(lo, 0) - 0.05 * w, hi + 0.2 * w); ax.set_xlabel(lab); ax.set_title(title, loc="left")

    have = lambda a, ks: [k for k in ks if all(k in a[c] for c in a)]
    a = AB["lungct"]
    delta(axes[0], a, have(a, ("gate_off", "surface_off", "elastic_off", "res_off")), ["TRE_lm_mm", "TRE_kp_mm"], [GREY, GREY_L], "(a) LungCT, 3 patients", "change of error (mm)\ndark: landmarks, light: keypoints")
    a = AB["cbct"]; order = ("full", "prior_only", "no_prior", "gate_off", "elastic_off", "res_off", "mind_off")
    delta(axes[1], a, have(a, order), ["TRE_mean_mm"], [GREY], "(b) ThoraxCBCT, 6 pairs", "change of keypoint error (mm)")
    ks = have(a, order); ax = axes[2]
    y = bars(ax, ks, [{k: vals(a, k, "SDlogJ") for k in ks}], [lambda k: BLUE if k == "full" else GREY], fmt="{:.2f}")
    ax.set_yticks(y); ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
    t = axes[1].get_yticklabels()[0]; t.set_fontweight("bold"); t.set_color(BLUE)
    ax.set_xlabel("SDlogJ"); ax.set_title("(c) ThoraxCBCT", loc="left"); ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
    save(fig, "m2_ablation_biomechanics")


if __name__ == "__main__":
    overview(); cases()
    if AB and AB.get("lungct"): ablation()
