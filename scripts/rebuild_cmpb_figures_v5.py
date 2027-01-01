"""Rebuild CMPB submission figures (v5) using authoritative result archives.

Writes ONLY to paper_cmpb/figures/ and paper_cmpb/submission_assets/.
Updates ThoraxCBCT BioSlide-4DGS to the adopted configuration (prior + whole-image
folding correction: 9.24 mm, SDlogJ 0.215, body %NDV 0.0%) and retains the
earlier prototype (with Gaussian refinement: 9.45 mm, SDlogJ 0.167) explicitly.
Adds Lung-DIR-QA (30 patients) and Lung250M-4B (12 pairs) plus the independent
multi-stencil vs central-difference fold audit (30 patients).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch
import numpy as np

M2 = Path(__file__).resolve().parent.parent
R3 = M2 / "results_v3" if (M2 / "results_v3").exists() else M2 / "results"
RO = M2 / "results_official"
P0_PATH = (
    M2 / "paper_cmpb" / "review_sim" / "TMI_p0_results.json"
    if (M2 / "paper_cmpb" / "review_sim" / "TMI_p0_results.json").exists()
    else RO / "TMI_p0_results.json"
)
FA_PATH = (
    M2 / "paper_cmpb" / "review_sim" / "TMI_p1_fold_audit_30.json"
    if (M2 / "paper_cmpb" / "review_sim" / "TMI_p1_fold_audit_30.json").exists()
    else RO / "fold_audit_30.json"
)
OUT_FIG = M2 / "paper_cmpb" / "figures" if (M2 / "paper_cmpb" / "figures").exists() else M2 / "figures"
OUT_SUB = M2 / "paper_cmpb" / "submission_assets" if (M2 / "paper_cmpb" / "submission_assets").exists() else M2 / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_SUB.mkdir(parents=True, exist_ok=True)

rd = lambda p: json.loads(p.read_text(encoding="utf-8"))
L = rd(R3 / "part1_lungct_sota_and_ablations.json")["per_case"]
C = rd(R3 / "part2_thoraxcbct_sota_and_ablations.json")["per_pair"]
N = rd(R3 / "part4_nlst_val_external.json")["per_case"]
D1 = rd(R3 / "part3_multibreath_4dct_periodic.json")["per_patient"]
D15 = rd(R3 / "4dct_multibreath_5breaths.json")
AB = rd(RO / "clean_ablations.json")
GT = rd(RO / "bioslide_gtmask.json")
PF = rd(RO / "4dct_convexadam_periodic_fit.json")
PW = rd(RO / "cbct_polish_whole.json")
P0 = rd(P0_PATH)
FA = rd(FA_PATH)

OURS, PROTO, J4, P3, CA9 = (
    "BioSlide_4DGS_Full",
    "BioSlide_proto",
    "BioSlide_4DGS_JointPeriodic",
    "BioSlide_3DGS_9xPairwise",
    "convexAdam_9xPairwise",
)
OGT = "ours_GT"
for c in L:
    if c in GT:
        L[c][OGT] = GT[c]
for c in N:
    if c in GT:
        N[c][OGT] = GT[c]
# Replace ThoraxCBCT BioSlide_4DGS_Full with adopted (9.24 mm); keep prototype (9.45 mm)
for p in list(C.keys()):
    C[p][PROTO] = dict(C[p][OURS])
    pw_r = PW[f"A|{p}"]
    C[p][OURS] = {
        "TRE_mean_mm": pw_r["TRE_mean_mm"],
        "TRE_std_mm": pw_r["TRE_std_mm"],
        "TRE_median_mm": pw_r["TRE_median_mm"],
        "TRE_p90_mm": pw_r["TRE_p90_mm"],
        "NDV_pct": pw_r["NDV_body_pct"],
        "SDlogJ": pw_r["SDlogJ_body"],
        "min_detJ": pw_r["min_detJ_body"],
        "runtime_s": pw_r["runtime_s"],
    }

# Assertions against manuscript tables
cbct_mean = float(np.mean([C[p][OURS]["TRE_mean_mm"] for p in C]))
cbct_sdj = float(np.mean([C[p][OURS]["SDlogJ"] for p in C]))
proto_mean = float(np.mean([C[p][PROTO]["TRE_mean_mm"] for p in C]))
assert abs(cbct_mean - 9.2358) < 0.005, cbct_mean
assert abs(cbct_sdj - 0.2155) < 0.002, cbct_sdj
assert abs(proto_mean - 9.4491) < 0.005, proto_mean

BLUE, BLUE_L, ORANGE, GREY, GREY_L, T1, T2, GRID = (
    "#1f64c7", "#9bc2f0", "#d97706", "#8892a0", "#cdd3db", "#171c26", "#4b5563", "#e5e7eb"
)
NM = {
    "VoxelMorph": "VoxelMorph", "LapIRN": "LapIRN", "TransMorph": "TransMorph",
    "CorrMLP": "CorrMLP", "IDIR": "IDIR", "GaussianDIR": "GaussianDIR",
    "uniGradICON_noIO": "uniGradICON", "multiGradICON_noIO": "multiGradICON",
    "uniGradICON_IO50": "uniGradICON + IO", "multiGradICON_IO50": "multiGradICON + IO",
    "convexAdam_raw": "convexAdam (no masks)", "convexAdam_auto": "convexAdam (auto mask)",
    "convexAdam_mask": "convexAdam GT*", "convexAdam_bodyFOV": "convexAdam (FOV mask)",
    OURS: "BioSlide-4DGS (ours)", PROTO: "BioSlide (prototype, refined)",
    OGT: "BioSlide-4DGS GT* (ours)", CA9: "convexAdam, pairwise",
    P3: "BioSlide-3DGS, pairwise", J4: "BioSlide-4DGS, joint",
}
for b in ("uniGradICON_noIO", "multiGradICON_noIO", "uniGradICON_IO50", "multiGradICON_IO50"):
    NM[b + "_GT"] = NM[b] + " GT*"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 6.4, "axes.titlesize": 7.0,
    "axes.titleweight": "bold", "axes.labelsize": 6.3, "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0, "legend.fontsize": 5.8, "axes.edgecolor": "#9ca3af",
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
isgt = lambda k: k.endswith("_GT") or k == "convexAdam_mask"
isours = lambda k: k in (OURS, OGT, J4)
vals = lambda pc, k, f, cs=None: np.array([pc[c][k][f] for c in (cs or sorted(pc))], float)

def names(ax, y, keys, extra=None):
    ax.set_yticks(y)
    ax.set_yticklabels([NM.get(k, k) + (extra or {}).get(k, "") for k in keys])
    for t, k in zip(ax.get_yticklabels(), keys):
        if isours(k):
            t.set_fontweight("bold"); t.set_color(BLUE)
    ax.tick_params(axis="y", length=0)

def bars(ax, keys, series, colors, h=0.38, lab=True, fmt="{:.2f}", dots=True, pad=None, clip=None, lab_fs=5.1):
    y, ns = np.arange(len(keys), dtype=float), len(series)
    off = [0.0] if ns == 1 else [-(h / 2 + 0.03), h / 2 + 0.03]
    xmax = clip or max((v.mean() + v.std()) for s in series for v in s.values())
    pad = pad or xmax * 0.015
    for s, o, cm in zip(series, off, colors):
        for i, k in enumerate(keys):
            v = s[k]; g = isgt(k) or k == OGT
            ax.barh(y[i] + o, v.mean(), h if ns > 1 else 0.62,
                    color="white" if g else cm(k), lw=0.8 if g else 0,
                    edgecolor=cm(k) if g else "none", zorder=2)
            ax.errorbar(v.mean(), y[i] + o, xerr=[[0], [v.std()]], color=T2,
                        lw=0.6, capsize=1.2, capthick=0.6, zorder=3)
            if dots:
                ax.scatter(v, np.full(len(v), y[i] + o), s=2.2, color=T1,
                           alpha=0.6, lw=0, zorder=4)
            if lab:
                right = max(v.mean() + v.std(), v.max() if dots else 0)
                ax.text(min(right, xmax * 1.55) + pad, y[i] + o, fmt.format(v.mean()),
                        va="center", fontsize=lab_fs, color=BLUE if isours(k) else T1,
                        fontweight="bold" if isours(k) else "normal")
    ax.set_ylim(len(keys) - 0.4, -0.6)
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    return y

dark = lambda k: BLUE if isours(k) else ("#b4bfd0" if k == PROTO else GREY)
light = lambda k: BLUE_L if isours(k) else GREY_L

def save_pdf(fig, stem):
    fig.savefig(OUT_FIG / f"{stem}.pdf", facecolor="white")
    fig.savefig(OUT_FIG / f"{stem}.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("saved", stem)


def fig_quantitative_overview():
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 7.1), layout="constrained",
                             gridspec_kw=dict(height_ratios=[1.38, 1.05]))
    # (a) LungCT
    ax = axes[0, 0]
    ks = [k for k in NM if k in L["LungCT_0001"]]
    grp = [k for k in ks if not isgt(k) and k != OGT], [k for k in ks if isgt(k) or k == OGT]
    ks = [k for g in grp for k in sorted(g, key=lambda k: vals(L, k, "TRE_lm_mm").mean())]
    y = bars(ax, ks, [{k: vals(L, k, "TRE_lm_mm") for k in ks}, {k: vals(L, k, "TRE_kp_mm") for k in ks}], [dark, light], h=0.36, lab_fs=4.8)
    names(ax, y, ks)
    ax.axhline(len(grp[0]) - 0.5, color=T2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlim(0, 23.2); ax.set_xlabel("target registration error (mm)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=GREY_L)],
              labels=["expert landmarks", "MIND keypoints"], loc="upper right",
              frameon=True, framealpha=0.95, edgecolor="none", handlelength=1)
    ax.set_title("(a) LungCT, 3 patients (descriptive; used for tuning)", loc="left")
    # (b) NLST
    ax = axes[0, 1]
    ten = sorted(N); bad = "NLST_0106"
    ks = [k for k in NM if k in N[bad]]
    grp = [k for k in ks if not isgt(k) and k != OGT], [k for k in ks if isgt(k) or k == OGT]
    ks = [k for g in grp for k in sorted(g, key=lambda k: vals(N, k, "TRE_kp_mm", ten).mean())]
    y = bars(ax, ks, [{k: vals(N, k, "TRE_kp_mm", ten) for k in ks}], [dark], lab=False)
    for i, k in enumerate(ks):
        v = vals(N, k, "TRE_kp_mm", ten)
        ax.text(14.8, y[i], f"{v.mean():.2f}", va="center", ha="right", fontsize=5.5,
                color=BLUE if isours(k) else T1, fontweight="bold" if isours(k) else "normal")
        ax.text(17.4, y[i], f"{N[bad][k]['TRE_kp_mm']:.1f}", va="center", ha="right", fontsize=5.5,
                color="#b42318" if N[bad][k]["TRE_kp_mm"] > 10 else T1)
    ax.text(14.8, -0.78, "mean", ha="right", fontsize=5.4, color=T2)
    ax.text(17.4, -0.78, "0106", ha="right", fontsize=5.4, color=T2)
    names(ax, y, ks); ax.axhline(len(grp[0]) - 0.5, color=T2, lw=0.6, ls=(0, (2, 2)))
    ax.set_ylim(len(ks) - 0.4, -1.08); ax.set_xlim(0, 17.6); ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("keypoint error (mm), revised mask"); ax.set_title("(b) NLST, 10 patients (external)", loc="left")
    # (c) ThoraxCBCT (adopted 9.24 + prototype 9.45)
    ax = axes[1, 0]
    ks = [k for k in NM if k in C["ThoraxCBCT_0000_01"] and k != OGT]
    ks = sorted(ks, key=lambda k: vals(C, k, "TRE_mean_mm").mean())
    y = bars(ax, ks, [{k: vals(C, k, "TRE_mean_mm") for k in ks}], [dark])
    NM["convexAdam_auto"] = "convexAdam (lung masks)"
    names(ax, y, ks, {k: "$^\\ddagger$" for k in ks if k.startswith("multi")})
    NM["convexAdam_auto"] = "convexAdam (auto mask)"
    u = vals(C, "Identity", "TRE_mean_mm").mean()
    ax.axvline(u, color=T1, lw=0.8, ls=(0, (3, 2)), zorder=5)
    ax.text(u + 0.3, -0.95, f"unregistered {u:.2f}", fontsize=5.4, color=T2, ha="left", va="center")
    ax.set_ylim(len(ks) - 0.4, -1.25); ax.set_xlim(0, 23.8)
    ax.set_xlabel("DeedsBCV-keypoint disagreement (mm)")
    ax.set_title("(c) ThoraxCBCT, 6 dev pairs (adopted 9.24 mm)", loc="left")
    # (d) 4D-CT
    ax = axes[1, 1]
    f = "Temporal_Accel_mm_ph2"
    up = {CA9: vals(D15, CA9, f)}
    NM["ca4"] = "convexAdam, lung masks"
    if "convexAdam_auto" in D15["P112_MP1"]:
        up["ca4"] = vals(D15, "convexAdam_auto", f)
    for h in (1, 2, 3):
        NM[f"pf{h}"] = f"convexAdam, fit $H$={h}"
        up[f"pf{h}"] = np.array([PF[c][f"H{h}"][f] for c in sorted(PF)])
    up.update({P3: vals(D15, P3, f), J4: vals(D15, J4, f)})
    lo = {}
    for k in ("uniGradICON_noIO", "multiGradICON_noIO", "uniGradICON_IO50", "multiGradICON_IO50", "GaussianDIR", CA9, J4):
        lo[k + "#"] = vals(D1, k, f)
        NM[k + "#"] = NM[k].replace(", pairwise", "").replace(", joint", "")
    up, lo = [dict(sorted(g.items(), key=lambda q: q[1].mean())) for g in (up, lo)]
    ks = list(up) + list(lo)
    y = bars(ax, ks, [{**up, **lo}], [lambda k: BLUE if k.startswith("BioSlide_4DGS") else GREY], h=0.62)
    names(ax, y, ks)
    for t, k in zip(ax.get_yticklabels(), ks):
        if k.startswith("BioSlide_4DGS"):
            t.set_fontweight("bold"); t.set_color(BLUE)
    ax.axhline(len(up) - 0.5, color=T2, lw=0.6, ls=(0, (2, 2)))
    ax.text(4.3, -0.78, "15 cycles", ha="right", fontsize=5.4, color=T2)
    ax.text(4.3, len(up) + 0.15, "first cycle of\neach patient", ha="right", va="center", fontsize=5.4, color=T2)
    ax.set_ylim(len(ks) - 0.4, -1.12); ax.set_xticks([0, 1, 2, 3]); ax.set_xlim(0, 4.35)
    ax.set_xlabel("TempAcc (mm/phase$^2$, regularity only)")
    ax.set_title("(d) 4D-CT, 3 patients (no landmarks)", loc="left")
    save_pdf(fig, "m2_quantitative_overview")


def fig_statistical_fair_panel():
    SER = [("GaussianDIR", "#d99b00", "v"), ("uniGradICON_IO50", "#881337", "o"),
           ("convexAdam_auto", "#ea580c", "s"), ("convexAdam_mask", "#ea580c", "s"),
           (OURS, BLUE, "D")]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.1), layout="constrained")
    def strip(ax, pc, f, ser, ticks, before=True, log=False):
        cs = sorted(pc); x = np.arange(len(cs)); ns = len(ser) + int(before)
        for i in range(0, len(cs), 2):
            ax.axvspan(i - 0.5, i + 0.5, color="#f4f6f9", lw=0, zorder=0)
        if before:
            ax.scatter(x - 0.36, vals(pc, "Identity", f), s=20, marker="_", color=T1, lw=1.2,
                       label="unregistered", zorder=3)
        for j, (k, c, m) in enumerate(ser):
            dx = -0.36 + 0.72 * (j + int(before)) / max(ns - 1, 1)
            hollow = isgt(k)
            ax.scatter(x + dx, vals(pc, k, f), s=20 if k != OURS else 26, marker=m,
                       facecolor="white" if hollow else c, edgecolor=c, lw=0.9,
                       label=NM[k], zorder=5 if k == OURS else 4)
        ax.set_xticks(x); ax.set_xticklabels(ticks); ax.set_xlim(-0.5, len(cs) - 0.5)
        if log:
            ax.set_yscale("log")
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax = axes[0, 0]
    strip(ax, L, "TRE_lm_mm", SER, sorted(L), log=True)
    ax.set_ylim(1.2, 55); ax.set_yticks([2, 5, 10, 20]); ax.set_yticklabels(["2", "5", "10", "20"]); ax.minorticks_off()
    ax.set_ylabel("landmark error (mm, log scale)")
    ax.legend(ncol=2, loc="upper right", frameon=False, handletextpad=0.3, columnspacing=0.8)
    ax.set_title("(a) LungCT, per patient", loc="left")
    ax = axes[0, 1]
    strip(ax, N, "TRE_kp_mm", SER, [c[-4:] for c in sorted(N)], log=True)
    ax.set_ylim(0.55, 220); ax.set_yticks([1, 3, 10, 30]); ax.set_yticklabels(["1", "3", "10", "30"]); ax.minorticks_off()
    ax.set_ylabel("keypoint error (mm, log scale)")
    ax.legend(ncol=2, loc="upper right", frameon=False, handletextpad=0.3, columnspacing=0.8)
    ax.set_title("(b) NLST, per patient (revised mask)", loc="left")
    ax = axes[1, 0]
    ser_c = [("CorrMLP", "#0f9f7f", "^"), SER[0], SER[1], ("convexAdam_raw", "#ea580c", "s"), (PROTO, "#94a3b8", "d"), (OURS, BLUE, "D")]
    strip(ax, C, "TRE_mean_mm", ser_c, [c[11:].replace("_", "\nfrac. ") for c in sorted(C)])
    ax.set_ylim(6.3, 23.8); ax.set_ylabel("keypoint disagreement (mm)")
    ax.legend(ncol=2, loc="upper right", frameon=False, handletextpad=0.3, columnspacing=0.6, fontsize=5.3)
    ax.set_title("(c) ThoraxCBCT, per pair", loc="left")
    ax = axes[1, 1]
    ks = [k for k in NM if k in C["ThoraxCBCT_0000_01"] and k != OGT]
    pts = []
    for k in ks:
        sx, ty, nd = (vals(C, k, f).mean() for f in ("SDlogJ", "TRE_mean_mm", "NDV_pct"))
        mk = "x" if nd > 0 else ("D" if k == OURS else ("d" if k == PROTO else "o"))
        col = BLUE if k == OURS else ("#64748b" if k == PROTO else GREY)
        ax.scatter(sx, ty, s=30 if k == OURS else 20, marker=mk, color=col,
                   lw=1.1 if nd > 0 else 0, zorder=5 if k == OURS else 4)
        lbl = NM[k].replace("auto mask", "lung masks").replace(" (prototype, refined)", " prototype")
        if nd >= 0.1:
            lbl += f" ({nd:.1f}%)"
        pts.append([sx, ty, lbl, k])
    u = vals(C, "Identity", "TRE_mean_mm").mean()
    ax.axhline(u, color=T1, lw=0.7, ls=(0, (3, 2)))
    ax.text(2.46, u - 0.13, "unregistered (10.90)", fontsize=5.4, color=T2, ha="right", va="top")
    left = sorted([p for p in pts if p[0] < 0.6], key=lambda p: p[1])
    yl, last = [], -9.0
    for p in left:
        yy = max(p[1], last + 0.36, 12.60 if p[1] > 12 else 0.0)
        yl.append(yy); last = yy
    for yy, p in zip(yl, left):
        ax.plot([p[0] + 0.025, 0.63], [p[1], yy], color=GREY_L, lw=0.5, zorder=1)
        ax.text(0.65, yy, p[2], fontsize=5.4, va="center",
                color=BLUE if p[3] == OURS else T1, fontweight="bold" if p[3] == OURS else "normal")
    for p in pts:
        if p[0] >= 0.6:
            low = p[3] in ("CorrMLP", "convexAdam_auto")
            dy = -0.34 if p[3] == "convexAdam_auto" else (-0.18 if low else 0.24)
            ax.text(p[0] + (0.03 if low else 0), p[1] + dy, p[2], fontsize=5.4,
                    ha="right" if p[0] > 2 else "left", va="top" if low else "bottom")
    ax.set_xlim(0, 2.52); ax.set_ylim(8.7, 16.0); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("SDlogJ (body, central-diff. operator)"); ax.set_ylabel("keypoint disagreement (mm)")
    ax.set_title("(d) ThoraxCBCT, agreement vs. regularity", loc="left")
    save_pdf(fig, "m2_statistical_fair_panel")


def fig_ablation():
    VN = {"full": "prototype (with ref.)", "gate_off": "no pleural gate", "elastic_off": "no elasticity/corr.",
          "res_off": "no residual field", "surface_off": "no surface terms",
          "mind_off": "no MIND-SSC in ref.", "no_prior": "no learned prior", "prior_only": "prior only (no ref.)"}
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1.0, 1.22, 0.85]))
    def delta(ax, a, ks, fs, cols, title, lab, xmax_pad=0.28):
        y = np.arange(len(ks), dtype=float); h = 0.34 if len(fs) > 1 else 0.6
        off = [-(h / 2 + 0.015), h / 2 + 0.015] if len(fs) > 1 else [0.0]
        D = {(k, f): vals(a, k, f) - vals(a, "full", f) for k in ks for f in fs}
        hi, lo = max(v.max() for v in D.values()), min(v.min() for v in D.values()); w = hi - min(lo, 0)
        for f, o, c in zip(fs, off, cols):
            for i, k in enumerate(ks):
                v = D[k, f]
                ax.barh(y[i] + o, v.mean(), h, color=c, zorder=2)
                ax.scatter(v, np.full(len(v), y[i] + o), s=3.2, color=T1, alpha=0.72, lw=0, zorder=4)
                mv = float(v.mean())
                if k == "full":
                    lbl = "ref. (9.45 mm)"
                elif abs(mv) < 0.005:
                    lbl = "0.00"
                else:
                    lbl = f"{mv:+.2f}".replace("-", "\u2212")
                tx = max(v.max(), v.mean(), 0) + 0.03 * w
                ax.text(tx, y[i] + o, lbl, va="center", fontsize=5.3, color=T1)
        ax.axvline(0, color=T1, lw=0.7, zorder=5); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_yticks(y); ax.set_yticklabels([VN[k] for k in ks]); ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(ks) - 0.4, -0.6)
        ax.set_xlim(min(lo, 0) - 0.06 * w, hi + xmax_pad * w)
        ax.set_xlabel(lab); ax.set_title(title, loc="left")
    a = AB["lungct"]
    delta(axes[0], a, ["gate_off", "surface_off", "elastic_off", "res_off"],
          ["TRE_lm_mm", "TRE_kp_mm"], [GREY, GREY_L], "(a) LungCT, 3 patients",
          "error change (mm)\ndark: landmarks, light: keypoints", xmax_pad=0.32)
    a = AB["cbct"]; order = ("full", "prior_only", "no_prior", "gate_off", "elastic_off", "res_off", "mind_off")
    delta(axes[1], a, order, ["TRE_mean_mm"], [GREY], "(b) ThoraxCBCT, 6 pairs",
          "keypoint error change (mm)", xmax_pad=0.30)
    ax = axes[2]
    y = bars(ax, order, [{k: vals(a, k, "SDlogJ") for k in order}],
             [lambda k: "#64748b" if k == "full" else GREY], fmt="{:.2f}", pad=0.012)
    ax.set_yticks(y); ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
    t = axes[1].get_yticklabels()[0]; t.set_fontweight("bold"); t.set_color("#475569")
    ax.set_xlabel("SDlogJ (body, central-diff.)"); ax.set_title("(c) ThoraxCBCT", loc="left")
    ax.set_xlim(0, 0.39)
    save_pdf(fig, "m2_ablation_biomechanics")


def fig_external_and_audit():
    """Fair visual comparison for Lung-DIR-QA, Lung250M-4B, NLST_0106 mask fix, and 30-case multi-stencil audit."""
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.7), layout="constrained")
    rng = np.random.default_rng(42)
    # (a) Lung-DIR-QA (30 patients): mean TRE + >2mm tail fraction side-by-side
    ax = axes[0, 0]
    ms_ldq = [("BioSlide", "BioSlide-4DGS", BLUE), ("uniGradICON_IO50", "uniGradICON+IO", "#881337"),
              ("convexAdam_mask", "convexAdam (auto)", "#ea580c"), ("GaussianDIR", "GaussianDIR", "#d99b00")]
    for idx, (key, lbl, col) in enumerate(ms_ldq):
        vs = np.array([v["mean"] for _, v in sorted(P0["ldq"]["cases"][key].items())])
        gt2 = P0["ldq"]["means"][key]["gt2_pct"]
        yk = len(ms_ldq) - 1 - idx
        ax.scatter(np.minimum(vs, 3.05), yk + rng.uniform(-0.18, 0.18, len(vs)), s=8, c=col, alpha=0.65, lw=0, zorder=3)
        mu, sd = float(vs.mean()), float(vs.std(ddof=1))
        ax.plot([max(0, mu - sd), min(3.05, mu + sd)], [yk, yk], color=T1, lw=0.8, zorder=4)
        ax.plot([mu], [yk], marker="|", ms=9, mew=1.6, color=T1, zorder=5)
        ax.text(3.40, yk, f"{mu:.2f} mm ({gt2:.1f}% >2)", va="center", ha="left", fontsize=5.2,
                color=BLUE if key == "BioSlide" else T1, fontweight="bold" if key == "BioSlide" else "normal")
    ax.set_yticks(range(len(ms_ldq))); ax.set_yticklabels([x[1] for x in reversed(ms_ldq)])
    ax.get_yticklabels()[-1].set_fontweight("bold"); ax.get_yticklabels()[-1].set_color(BLUE)
    ax.set_xlim(0, 5.24); ax.set_xticks([0, 1, 2, 3]); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("landmark TRE (mm); right: mean (% > 2 mm)")
    ax.set_title("(a) Lung-DIR-QA, 30 patients (external)", loc="left", fontsize=6.4)
    ax.scatter([3.18], [0], marker=">", s=16, c="#d99b00", zorder=5)
    ax.scatter([3.18], [1], marker=">", s=16, c="#ea580c", zorder=5)
    # (b) Lung250M-4B (12 pairs)
    ax = axes[0, 1]
    for idx, (key, lbl, col) in enumerate(ms_ldq):
        vs = np.array([v["mean"] for _, v in sorted(P0["l250"]["cases"][key].items())])
        gt2 = P0["l250"]["means"][key]["gt2_pct"]
        yk = len(ms_ldq) - 1 - idx
        ax.scatter(vs, yk + rng.uniform(-0.18, 0.18, len(vs)), s=10, c=col, alpha=0.72, lw=0, zorder=3)
        mu, sd = float(vs.mean()), float(vs.std(ddof=1))
        ax.plot([max(0, mu - sd), min(5.40, mu + sd)], [yk, yk], color=T1, lw=0.8, zorder=4)
        ax.plot([mu], [yk], marker="|", ms=9, mew=1.6, color=T1, zorder=5)
        ax.text(5.55, yk, f"{mu:.2f} mm ({gt2:.1f}% >2)", va="center", ha="left", fontsize=5.2,
                color=BLUE if key == "BioSlide" else T1, fontweight="bold" if key == "BioSlide" else "normal")
    ax.set_yticks(range(len(ms_ldq))); ax.set_yticklabels([x[1] for x in reversed(ms_ldq)])
    ax.get_yticklabels()[-1].set_fontweight("bold"); ax.get_yticklabels()[-1].set_color(BLUE)
    ax.set_xlim(0, 8.2); ax.set_xticks([0, 1, 2, 3, 4, 5]); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("landmark TRE (mm); right: mean (% > 2 mm)")
    ax.set_title("(b) Lung250M-4B, 12 pairs (external)", loc="left", fontsize=6.4)
    # (c) Independent multi-stencil vs central-difference fold audit (n=30)
    ax = axes[1, 0]
    cs = sorted(FA)
    rois = [("lung", "Lung"), ("pleural_band", "Pleural\nband"), ("fov", "Whole\nFOV")]
    mdefs = [("d_bioslide", "BioSlide-4DGS", BLUE), ("d_convexadam", "convexAdam", GREY),
             ("d_convexadam_polished", "convexAdam+corr.", "#b6c0cc")]
    x = np.arange(len(rois)); bw = 0.25
    for j, (mk, ml, mc) in enumerate(mdefs):
        ms_m = [float(np.mean([FA[c]["multistencil"][mk][rk]["ndv_multistencil_pct"] for c in cs])) for rk, _ in rois]
        cd_m = [float(np.mean([FA[c]["multistencil"][mk][rk]["ndv_central_pct"] for c in cs])) for rk, _ in rois]
        xpos = x + (j - 1) * bw
        ax.bar(xpos, ms_m, bw * 0.92, color=mc, label=ml, zorder=3)
        ax.scatter(xpos, cd_m, s=16, marker="_", color=T1, lw=1.4, zorder=5,
                   label="central-diff. mean" if j == 0 else None)
        for xi, mv in zip(xpos, ms_m):
            ax.text(xi, mv + 0.04, f"{mv:.3f}" if mv < 0.02 else f"{mv:.2f}",
                    ha="center", va="bottom", fontsize=4.9, color=T1)
    ax.set_xticks(x); ax.set_xticklabels([r[1] for r in rois])
    ax.set_ylim(0, 2.02); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_ylabel("mean folded voxels (%NDV)")
    ax.legend(frameon=False, loc="upper left", fontsize=5.2, ncol=2)
    ax.set_title("(c) Fold audit (n=30): bars = multi-stencil, ticks = central-diff.", loc="left", fontsize=6.4)
    # (d) NLST_0106 before vs after mask extraction fix
    ax = axes[1, 1]
    nb = rd(RO / "nlst_val_benchmark.json")["per_case"]
    nm = rd(RO / "nlst0106_newmask.json")
    ca_old = rd(RO / "convexadam_automask.pre_newmask.json")["NLST_0106"]["fixref_movauto"]["TRE_kp_mm"]
    cats = ["BioSlide-4DGS\n(fixref+movauto)", "convexAdam\n(fixref+movauto)", "GaussianDIR\n(no moving mask)"]
    pre_v = [nb["NLST_0106"]["BioSlide_4DGS_Full"]["TRE_kp_mm"], ca_old, nb["NLST_0106"]["GaussianDIR"]["TRE_kp_mm"]]
    post_v = [nm["BioSlide|fixref_movauto"]["TRE_kp_mm"], nm["convexAdam|fixref_movauto"]["TRE_kp_mm"], nb["NLST_0106"]["GaussianDIR"]["TRE_kp_mm"]]
    xx = np.arange(len(cats))
    ax.bar(xx - 0.17, pre_v, 0.32, color="#d97706", alpha=0.85, label="original mask", zorder=3)
    ax.bar(xx + 0.17, post_v, 0.32, color=BLUE, label="revised mask", zorder=3)
    ax.axhline(nb["NLST_0106"]["Identity"]["TRE_kp_mm"], color=T1, lw=0.7, ls=(0, (3, 2)))
    ax.text(2.42, 15.2, "unregistered (14.9)", ha="right", va="bottom", fontsize=5.2, color=T2)
    for xi, a1, a2 in zip(xx, pre_v, post_v):
        ax.text(xi - 0.17, a1 + 0.45, f"{a1:.2f}", ha="center", va="bottom", fontsize=5.2, color=T1)
        ax.text(xi + 0.17, a2 + 0.45, f"{a2:.2f}", ha="center", va="bottom", fontsize=5.2, color=BLUE, fontweight="bold")
    ax.set_xticks(xx); ax.set_xticklabels(cats, fontsize=5.6)
    ax.set_ylim(0, 27.0); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_ylabel("keypoint TRE (mm)")
    ax.legend(frameon=False, loc="upper right", fontsize=5.3)
    ax.set_title("(d) NLST_0106: original vs. revised mask", loc="left", fontsize=6.4)
    save_pdf(fig, "m2_external_and_audit")


def fig_graphical_abstract():
    if not (M2 / "tools" / "build_top_journal_arch_and_charts.py").exists():
        print("skip Graphical_Abstract (clinical slice helper not in public release)")
        return
    sys.path.insert(0, str(M2 / "tools"))
    import build_top_journal_arch_and_charts as base
    slices = base._extract_clinical_slices()
    WHITE, BG_HDR, BG_STAGE, EDGE_LIGHT, EDGE_MID = base.WHITE, base.BG_HDR, base.BG_STAGE, base.EDGE_LIGHT, base.EDGE_MID
    TXT_HEAD, TXT_BODY, TXT_MUTED = base.TXT_HEAD, base.TXT_BODY, base.TXT_MUTED
    GRAY_MID, BLUE_ACCENT, BLUE_EDGE = base.GRAY_MID, "#1f64c7", base.BLUE_EDGE

    fig = plt.figure(figsize=(13.6, 5.4), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    fig.patch.set_facecolor(WHITE)
    def panel(x, y, w, h, title):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.015",
                                    facecolor=BG_STAGE, edgecolor=EDGE_LIGHT, lw=1.05, zorder=1))
        ax.text(x + w / 2, y + h - 0.036, title, ha="center", va="center", fontsize=10.4,
                fontweight="bold", color=TXT_HEAD, zorder=3)
    def card(x, y, w, h):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.010",
                                    facecolor=WHITE, edgecolor=EDGE_LIGHT, lw=0.9, zorder=2))
    ax.add_patch(FancyBboxPatch((0.012, 0.858), 0.976, 0.122, boxstyle="round,pad=0.004,rounding_size=0.015",
                                facecolor=BG_HDR, edgecolor=EDGE_LIGHT, lw=1.05))
    ax.text(0.5, 0.941, "BioSlide-4DGS: Pleura-Gated Gaussian and Periodic Deformation Fields\nfor Thoracic Respiratory Registration",
            ha="center", va="center", fontsize=12.2, linespacing=1.3, fontweight="bold", color=TXT_HEAD)
    ax.text(0.5, 0.879, "Anatomical compartments and breathing periodicity built into Gaussian primitives; automatic lung masks for new scans",
            ha="center", va="center", fontsize=8.8, color=TXT_BODY)
    panel(0.012, 0.088, 0.272, 0.744, "1.  Problem")
    panel(0.304, 0.088, 0.376, 0.744, "2.  Method")
    panel(0.700, 0.088, 0.288, 0.744, "3.  Key results (auto moving mask)")
    for key, y0, t1, t2 in [
        ("lungct", 0.574, "Sliding", "The lung slides along the chest\nwall; smooth models blur this"),
        ("cbct", 0.342, "Image quality", "Daily cone-beam CT is truncated\nand not calibrated in HU"),
        ("4dct", 0.110, "Time", "Phases registered one by one\ngive jittering, unclosed paths"),
    ]:
        card(0.024, y0, 0.248, 0.194)
        if key in slices:
            rx, ry, rw, rh = base._imshow_fit(ax, slices[key], 0.030, y0 + 0.012, 0.086, 0.170, z=4)
            ax.add_patch(FancyBboxPatch((rx, ry), rw, rh, boxstyle="round,pad=0.0005,rounding_size=0.004",
                                        facecolor="none", edgecolor=EDGE_MID, lw=0.8, zorder=5))
        ax.text(0.125, y0 + 0.128, t1, ha="left", va="center", fontsize=8.8, fontweight="bold", color=TXT_HEAD, zorder=5)
        ax.text(0.125, y0 + 0.064, t2, ha="left", va="center", fontsize=7.4, color=TXT_MUTED, zorder=5)
    card(0.316, 0.342, 0.352, 0.422)
    ax.text(0.492, 0.735, "Gaussian primitives separated by a pleural gate", ha="center", va="center", fontsize=8.0, fontweight="bold", color=TXT_HEAD, zorder=5)
    a = fig.add_axes([0.324, 0.365, 0.222, 0.345]); a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis("off")
    t = np.linspace(0, 1, 200); pleura = 0.50 + 0.22 * np.sin(np.pi * t) - 0.08 * t
    a.fill_between(t, 0, pleura, color="#E8F1FD", zorder=0); a.fill_between(t, pleura, 1, color="#F3F4F6", zorder=0)
    a.plot(t, pleura, color=BLUE_EDGE, lw=1.6, zorder=2)
    rng = np.random.default_rng(42)
    for n, side, col, sc in [(14, -1, "#3B82F6", 0.075), (12, 0, "#F59E0B", 0.040), (9, 1, "#64748B", 0.085)]:
        for _ in range(n):
            x = rng.uniform(0.05, 0.95); yp = 0.50 + 0.22 * np.sin(np.pi * x) - 0.08 * x
            yy = rng.uniform(0.06, yp - 0.10) if side < 0 else (rng.uniform(yp + 0.10, 0.95) if side > 0 else yp + rng.uniform(-0.045, 0.045))
            ang = np.degrees(np.arctan(0.22 * np.pi * np.cos(np.pi * x) - 0.08))
            a.add_patch(Ellipse((x, yy), sc * rng.uniform(1.3, 2.1), sc * rng.uniform(0.55, 0.95), angle=ang, facecolor=col, edgecolor="white" if side == 0 else "none", lw=0.4 if side == 0 else 0, alpha=0.82 if side == 0 else 0.50, zorder=3 if side == 0 else 2))
    a.text(0.03, 0.10, "Lung", fontsize=7.2, color=BLUE_EDGE, fontweight="bold"); a.text(0.03, 0.90, "Chest wall", fontsize=7.2, color="#4b5563", fontweight="bold")
    a.text(0.68, 0.70, "Pleura (d = 0)", fontsize=6.8, color=BLUE_EDGE)
    ah = fig.add_axes([0.562, 0.485, 0.095, 0.180])
    ph = np.linspace(0, 1, 300); ah.plot(ph, 0.9*(1-np.cos(2*np.pi*ph))+0.35*np.sin(2*np.pi*ph)+0.12*(1-np.cos(4*np.pi*ph)), color=BLUE_ACCENT, lw=1.8)
    ah.scatter([0, 1], [0, 0], s=16, color=BLUE_EDGE, zorder=3); ah.set_xlim(-0.03, 1.03); ah.set_xticks([0, 0.5, 1])
    ah.set_xticklabels(["φ=0", "0.5", "1"], fontsize=6.5); ah.set_yticks([])
    for sp in ("top", "right", "left"): ah.spines[sp].set_visible(False)
    ax.text(0.609, 0.690, "Closed cycle", ha="center", va="center", fontsize=7.6, fontweight="bold", color=TXT_HEAD, zorder=5)
    ax.text(0.609, 0.410, "1−cos(2πhφ), sin(2πhφ)\nvanishes at φ = 0 and 1", ha="center", va="center", fontsize=6.5, color=TXT_BODY, zorder=5)
    for x0, c, lab in [(0.332, "#3B82F6", "lung 42%"), (0.400, "#F59E0B", "pleural band 33%"), (0.488, "#64748B", "wall 25%")]:
        ax.add_patch(Ellipse((x0, 0.356), 0.010, 0.016, facecolor=c, alpha=0.6, edgecolor="none", zorder=6))
        ax.text(x0 + 0.008, 0.356, lab, ha="left", va="center", fontsize=6.4, color=TXT_BODY, zorder=6)
    for sx, s1, s2 in [(0.316, "Dual-scale prior\nfor CBCT", "prior + correction"), (0.436, "Sliding-aware\nelasticity", "releases mainly slip"), (0.556, "Jacobian\ncorrection", "central-diff. grid")]:
        card(sx, 0.108, 0.112, 0.214); ax.text(sx + 0.056, 0.254, s1, ha="center", va="center", fontsize=7.8, fontweight="bold", color=TXT_HEAD, zorder=5)
        ax.add_patch(FancyBboxPatch((sx + 0.006, 0.125), 0.100, 0.062, boxstyle="round,pad=0.001,rounding_size=0.006", facecolor=BG_HDR, edgecolor=EDGE_LIGHT, lw=0.65, zorder=4))
        ax.text(sx + 0.056, 0.156, s2, ha="center", va="center", fontsize=6.8, fontweight="bold", color=TXT_BODY, zorder=5)
    cards = [
        ("Lung-DIR-QA, 30 pts, landmarks (mm)", "uniGradICON+IO", P0["ldq"]["means"]["uniGradICON_IO50"]["mean"], "BioSlide-4DGS", P0["ldq"]["means"]["BioSlide"]["mean"], "−6%*"),
        ("Lung250M-4B, 12 pairs, landmarks (mm)", "uniGradICON+IO", P0["l250"]["means"]["uniGradICON_IO50"]["mean"], "BioSlide-4DGS", P0["l250"]["means"]["BioSlide"]["mean"], "equal"),
        ("NLST, 10 pts, rev. mask (orig. 3.06)", "GaussianDIR", 1.021, "BioSlide-4DGS", 0.922, "n.s."),
        ("CBCT CV, 8 pts, DeedsBCV kpts (mm)", "CorrMLP", 10.26, "BioSlide-4DGS", 10.15, "equal"),
        ("4D-CT, 15 cycles, TempAcc (mm/ph²)", "convexAdam", 1.044, "BioSlide-4DGS", 0.593, "−43%"),
    ]
    for i, (title, bn, vb, on, vo, tag) in enumerate(cards):
        cy = 0.642 - i * 0.132
        card(0.712, cy, 0.264, 0.118)
        ax.text(0.721, cy + 0.097, title, ha="left", va="center", fontsize=7.0, fontweight="bold", color=TXT_HEAD, zorder=4)
        ax.text(0.968, cy + 0.044, tag, ha="right", va="center", fontsize=8.0, fontweight="bold", color=BLUE_ACCENT if "−" in tag else TXT_MUTED, zorder=5)
        aa = fig.add_axes([0.798, cy + 0.008, 0.120, 0.072])
        aa.barh([1, 0], [vb, vo], color=[GRAY_MID, BLUE_ACCENT], height=0.62, linewidth=0)
        aa.set_yticks([1, 0]); aa.set_yticklabels([bn, "BioSlide"], fontsize=6.4, color=TXT_HEAD)
        aa.set_xlim(0, max(vb, vo) * 1.38); aa.set_xticks([]); aa.tick_params(length=0)
        for sp in ("top", "right", "bottom", "left"): aa.spines[sp].set_visible(False)
        aa.text(vb + max(vb, vo) * 0.03, 1, f"{vb:.2f}", va="center", fontsize=6.6, color=TXT_BODY)
        aa.text(vo + max(vb, vo) * 0.03, 0, f"{vo:.2f}", va="center", fontsize=6.7, color=BLUE_ACCENT, fontweight="bold")
    base._arrow(ax, 0.286, 0.46, 0.302, 0.46, color=BLUE_ACCENT, lw=1.9, ms=12)
    base._arrow(ax, 0.682, 0.46, 0.698, 0.46, color=BLUE_ACCENT, lw=1.9, ms=12)
    ax.text(0.5, 0.038, "*p_Holm < 0.001 (mean diff. CI crosses 0; >2 mm tail: 5.8% vs 7.9%). Equal: p > 0.4. Multi-stencil audit detects lung folds in all 30 LDQ fields (mean 0.15%). Pleural gate: no accuracy gain. NLST rev. mask: post hoc fix on NLST_0106.",
            ha="center", va="center", fontsize=7.0, color=TXT_BODY)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_SUB / f"Graphical_Abstract.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor=WHITE)
    plt.close(fig)
    print("saved Graphical_Abstract")


if __name__ == "__main__":
    fig_quantitative_overview()
    fig_statistical_fair_panel()
    fig_ablation()
    fig_external_and_audit()
    fig_graphical_abstract()
    print("ALL_V5_FIGURES_OK")
