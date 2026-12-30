"""Generate every manuscript (T*) and supplementary (S*) table from the merged result JSONs.

Inputs : results_v3/*.json, results_official/{clean_ablations,bioslide_gtmask,moving_mask_qc}.json
Outputs: paper_cmpb/tables_v4/*.tex and paper_cmpb/tables_v4/numbers.json (values quoted in the text)
"""
import json
import re
from itertools import combinations_with_replacement
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

M2 = Path(__file__).resolve().parent.parent
R3 = M2 / "results_v3" if (M2 / "results_v3").exists() else M2 / "results"            # "results" in the released repository
RO = M2 / "results_official"
OUT = M2 / "paper_cmpb" / "tables_v4" if (M2 / "paper_cmpb").exists() else M2 / "tables"
OUT.mkdir(parents=True, exist_ok=True)
rd = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
L = rd(R3 / "part1_lungct_sota_and_ablations.json")["per_case"]
C = rd(R3 / "part2_thoraxcbct_sota_and_ablations.json")["per_pair"]
# Adopted CBCT configuration of the revision (learned prior + folding correction over the whole image, no Gaussian refinement;
# chosen on the six pairs of the main split, paper_cmpb/protocol_extension_20261229.md). The first version stays as "BioSlide_firstversion".
PW = rd(M2 / "results_official" / "cbct_polish_whole.json") or {}
_adopt = lambda q: dict(TRE_mean_mm=q["TRE_mean_mm"], TRE_median_mm=q["TRE_median_mm"], TRE_p90_mm=q["TRE_p90_mm"], NDV_pct=q["NDV_body_pct"], min_detJ=q["min_detJ_body"],
                        SDlogJ=q["SDlogJ_body"], NDV_all_pct=q["NDV_all_pct"], min_detJ_all=q["min_detJ_all"], runtime_s=q["runtime_s"])
ADOPT = all(f"A|{u}" in PW for u in C)
if ADOPT:
    for u in C:
        C[u]["BioSlide_firstversion"] = C[u]["BioSlide_4DGS_Full"]; C[u]["BioSlide_4DGS_Full"] = _adopt(PW[f"A|{u}"])
else:
    print("CBCT: adopted configuration missing for fold A, tables use the first version")
FV = r"\quad first version, with Gaussian refinement"
D1 = rd(R3 / "part3_multibreath_4dct_periodic.json")["per_patient"]
D15 = rd(R3 / "4dct_multibreath_5breaths.json")
N = rd(R3 / "part4_nlst_val_external.json")["per_case"]
FQ = rd(RO / "fixed_mask_qc.json")
AB, GT, QC = rd(RO / "clean_ablations.json"), rd(RO / "bioslide_gtmask.json"), rd(RO / "moving_mask_qc.json")
PF = rd(RO / "4dct_convexadam_periodic_fit.json")
OURS, J4, P3, CA9 = "BioSlide_4DGS_Full", "BioSlide_4DGS_JointPeriodic", "BioSlide_3DGS_9xPairwise", "convexAdam_9xPairwise"
CITE = {"VoxelMorph": "balakrishnan2019voxelmorph", "LapIRN": "mok2020large", "TransMorph": "chen2022transmorph",
        "CorrMLP": "meng2024corrmlp", "IDIR": "wolterink2022implicit", "GaussianDIR": "li2025gaussiandir",
        "convexAdam": "siebert2024convexadam", "uniGradICON": "tian2024gradicon", "multiGradICON": "demir2024multigradicon", "Elastix": "klein2010elastix"}
IN = r"$^\ddagger$"
ELX = ("Elastix_raw", "Elastix_mask")                     # conventional B-spline baseline, CPU, fixed configuration


def _elx(pc, f):
    e = rd(RO / f)
    ok = bool(e) and all(c in e and all(m in e[c] for m in ELX) for c in pc)
    if ok:
        for c in pc:
            pc[c].update({m: e[c][m] for m in ELX})
    return ok


EL_L, EL_N = _elx(L, "elastix_lungct.json"), _elx(N, "elastix_nlst.json")
print("Elastix merged: LungCT", EL_L, "NLST", EL_N)
num = {}


def arr(pc, m, k, cs=None):
    return np.array([pc[c][m][k] for c in (cs or pc)], float)


def ms(a, d=2):
    return f"${a.mean():.{d}f}{{\\pm}}{a.std(ddof=1):.{d}f}$"


def ndv(a):
    v = float(np.mean(a))
    return "0" if v == 0 else (r"${<}0.001$" if v < 0.001 else f"{v:.3f}" if v < 0.1 else f"{v:.2f}")


def bold(s):
    return r"\textbf{" + s.replace("$", "") + "}" if "$" not in s else r"$\mathbf{" + s.strip("$") + "}$"


def mark_best(rows, col, lo=True, skip=()):
    vals = [(r["v"][col], i) for i, r in enumerate(rows) if r and r["v"].get(col) is not None and i not in skip]
    b = (min if lo else max)(vals)[1]
    shown = lambda i: re.match(r"\$?(-?[\d.]+)", rows[i]["c"][col]).group(1)      # ties at the printed precision are all bold
    tie = [i for _, i in vals if shown(i) == shown(b)]
    for i in tie:
        rows[i]["c"][col] = bold(rows[i]["c"][col])


def holm(ps):
    o = sorted(ps, key=ps.get); out, mx = {}, 0
    for i, m in enumerate(o):
        mx = max(mx, min(1.0, ps[m] * (len(o) - i))); out[m] = mx
    return out


def hl(d):
    return float(np.median([(a + b) / 2 for a, b in combinations_with_replacement(d, 2)]))


def pv(p):
    return r"${<}0.001$" if p < 0.001 else f"{p:.3f}"


def table(name, caption, label, spec, head, body, note="", size=r"\footnotesize", star=True):
    e = "table*" if star else "table"
    w = r"\textwidth" if star else r"\linewidth"
    t = [f"\\begin{{{e}}}[!t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", size, r"\setlength{\tabcolsep}{4.2pt}",
         f"\\begin{{adjustbox}}{{max width={w}}}", f"\\begin{{tabular}}{{{spec}}}", r"\toprule", head + r" \\", r"\midrule"]
    t += [b if b.startswith("\\midrule") or b.startswith("\\multicolumn") or b.startswith("\\addlinespace") else b + r" \\" for b in body]
    t += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    if note:
        t += [r"\par\vspace{2pt}\begin{minipage}{" + w + r"}\footnotesize\raggedright " + note + r"\end{minipage}"]
    t += [f"\\end{{{e}}}", ""]
    (OUT / f"{name}.tex").write_text("\n".join(t), encoding="utf-8"); print("wrote", name)


def nm(m, cite=True):
    base = next((b for b in CITE if m.startswith(b)), None)
    suf = {"_noIO": "", "_IO50": " + IO", "_noIO_GT": "", "_IO50_GT": " + IO", "_raw": "", "_mask": "", "_auto": "", "_bodyFOV": " (FOV mask)"}
    s = next((suf[k] for k in sorted(suf, key=len, reverse=True) if m.endswith(k)), "")
    if base == "Elastix":
        s = ", lung mask" if m.endswith("_mask") else ""
    return f"{'Elastix B-spline' if base == 'Elastix' else base}{s}" + (f"~\\cite{{{CITE[base]}}}" if cite else "")


# ------------------------------------------------------------------ T: LungCT
AUTO = ["VoxelMorph", "LapIRN", "TransMorph", "CorrMLP", "IDIR", "GaussianDIR", "uniGradICON_noIO", "multiGradICON_noIO",
        "uniGradICON_IO50", "multiGradICON_IO50", "convexAdam_raw"] + (["convexAdam_auto"] if "convexAdam_auto" in L["LungCT_0001"] else []) + (list(ELX) if EL_L else [])
GTM = ["uniGradICON_noIO_GT", "multiGradICON_noIO_GT", "uniGradICON_IO50_GT", "multiGradICON_IO50_GT", "convexAdam_mask"]
MOV = lambda m: "auto" if ("Grad" in m or m in (OURS, "convexAdam_auto")) else "--"
FIX = lambda m: r"\checkmark" if ("Grad" in m or m in (OURS, "GaussianDIR", "IDIR", "convexAdam_mask", "convexAdam_auto", "Elastix_mask")) else "--"


def lrow(name, m, pc, mov, fix):
    g = lambda k: arr(pc, m, k)
    v = dict(lm=g("TRE_lm_mm").mean(), kp=g("TRE_kp_mm").mean(), di=g("ValidZ_Dice").mean(), sd=g("SDlogJ").mean() or None)
    c = dict(lm=ms(g("TRE_lm_mm")), kp=ms(g("TRE_kp_mm")), di=f"{v['di']:.3f}", sd=f"{g('SDlogJ').mean():.3f}" if v["sd"] else "--")
    return dict(v=v, c=c, pre=f"{name} & {fix} & {mov}", post=f"{ndv(g('NDV_pct'))} & ${g('min_detJ').min():.3f}$")


def lfmt(r):
    c = r["c"]; return f"{r['pre']} & {c['lm']} & {c['kp']} & {c['di']} & {r['post']} & {c['sd']}"


A = [lrow(nm(m), m, L, MOV(m), FIX(m)) for m in AUTO] + [lrow(r"\textbf{BioSlide-4DGS (ours)}", OURS, L, "auto", r"\checkmark")]
B = [lrow(nm(m), m, L, r"GT$^*$", r"\checkmark") for m in GTM]
gl = GT and all(f"LungCT_000{i}" in GT for i in (1, 2, 3))
if gl:
    B.append(lrow(r"\textbf{BioSlide-4DGS (ours)}", "g", {c: {"g": GT[c]} for c in L}, r"GT$^*$", r"\checkmark"))
for S in (A, B):
    for k, lo in (("lm", 1), ("kp", 1), ("di", 0), ("sd", 1)):
        mark_best(S, k, bool(lo))
idr = lrow("Unregistered", "Identity", L, "--", "--"); idr["post"] = "-- & --"
table("T_lungct", r"Intra-modal results on Learn2Reg LungCT ($n{=}3$; $281$ expert landmarks, $5{,}079$ keypoints; mean${\pm}$SD over patients). "
      r"\emph{Moving mask}: --, none; auto, our automatic mask; GT$^*$, the reference moving-image mask, which is not available for a new scan. Best value per block in bold.",
      "tab:lungct", "lcccccccc", r"Method & Fixed mask & Moving mask & TRE$_\mathrm{lm}$ (mm)$\downarrow$ & TRE$_\mathrm{kp}$ (mm)$\downarrow$ & Dice$\uparrow$ & \%NDV$\downarrow$ & min$\,J_\mathrm{FD}$ & SDlogJ$\downarrow$",
      [lfmt(idr), r"\midrule"] + [lfmt(r) for r in A] + [r"\midrule"] + [lfmt(r) for r in B], r"IO, 50 steps of instance optimization.")

# ------------------------------------------------------------------ T: ThoraxCBCT
CB = ["VoxelMorph", "LapIRN", "TransMorph", "CorrMLP", "IDIR", "GaussianDIR", "uniGradICON_noIO", "multiGradICON_noIO", "uniGradICON_IO50",
      "multiGradICON_IO50", "convexAdam_raw", "convexAdam_bodyFOV"] + (["convexAdam_auto"] if "convexAdam_auto" in C["ThoraxCBCT_0000_01"] else [])
o = arr(C, OURS, "TRE_mean_mm"); P = {m: float(wilcoxon(arr(C, m, "TRE_mean_mm") - o, method="exact").pvalue) for m in CB}
H = holm(P); num["cbct_p"], num["cbct_holm"] = P, H
rows = []
if ADOPT: P["BioSlide_firstversion"] = float(wilcoxon(arr(C, "BioSlide_firstversion", "TRE_mean_mm") - o, method="exact").pvalue)
for m in CB + [OURS] + (["BioSlide_firstversion"] if ADOPT else []):
    g = lambda k: arr(C, m, k); d = g("TRE_mean_mm") - o; pat = [d[2 * i:2 * i + 2].mean() for i in range(3)]
    v = dict(t=g("TRE_mean_mm").mean(), med=g("TRE_median_mm").mean(), p90=g("TRE_p90_mm").mean(), sd=g("SDlogJ").mean())
    c = dict(t=ms(g("TRE_mean_mm")), med=f"{v['med']:.2f}", p90=f"{v['p90']:.2f}", sd=f"{v['sd']:.3f}")
    st = r"\multicolumn{5}{c}{\emph{comparator}}" if m == OURS else f"${hl(d):+.2f}$ & {int((d > 0).sum())}/6 & {sum(x > 0 for x in pat)}/3 & {pv(P[m])} & {pv(H[m]) if m in H else '--'}"
    rows.append(dict(v=v, c=c, name=r"\textbf{BioSlide-4DGS (ours)}" + (r"$^\dagger$" if ADOPT else "") if m == OURS else FV if m == "BioSlide_firstversion" else nm(m).replace("convexAdam", "convexAdam (lung masks)" if m == "convexAdam_auto" else "convexAdam (no masks)" if m == "convexAdam_raw" else "convexAdam", 1) + (IN if m.startswith("multi") else ""), st=st,
                     nd=ndv(g("NDV_pct")), mj=f"${g('min_detJ').min():.3f}$"))
    num[f"cbct_{m}"] = dict(v, hl=hl(d), wins=int((d > 0).sum()), red=float(1 - o.mean() / v["t"]))
for k in ("t", "med", "p90", "sd"):
    mark_best([q for q in rows if q["name"] != FV], k)
g = lambda k: arr(C, "Identity", k); d = g("TRE_mean_mm") - o; pi = float(wilcoxon(d, method="exact").pvalue)
idc = f"Unregistered & {ms(g('TRE_mean_mm'))} & {g('TRE_median_mm').mean():.2f} & {g('TRE_p90_mm').mean():.2f} & ${hl(d):+.2f}$ & {(d > 0).sum()}/6 & 3/3 & {pv(pi)} & -- & -- & -- & --"
table("T_cbct", r"Cross-modal results on Learn2Reg ThoraxCBCT (six pairs of planning CT and CBCT from three held-out patients, $164{,}101$ keypoints; mean${\pm}$SD over pairs). "
      r"HL, Hodges--Lehmann median of baseline minus ours (positive favours ours); wins count pairs and patient means; $p$, exact two-sided Wilcoxon over pairs (smallest attainable value $0.031$); $p_\mathrm{Holm}$, adjusted over the $" + str(len(CB)) + r"$ baselines.",
      "tab:cbct", "lccccccccccc", r"Method & TRE (mm)$\downarrow$ & Median$\downarrow$ & 90th pct.$\downarrow$ & HL (mm) & \shortstack{Wins\\pairs} & \shortstack{Wins\\patients} & $p$ & $p_\mathrm{Holm}$ & \%NDV$\downarrow$ & min$\,J_\mathrm{FD}$ & SDlogJ$\downarrow$",
      [idc, r"\midrule"] + [f"{r['name']} & {r['c']['t']} & {r['c']['med']} & {r['c']['p90']} & {r['st']} & {r['nd']} & {r['mj']} & {r['c']['sd']}" for r in rows],
      (r"$^\dagger$Adopted configuration of the revision: the learned prior followed by the folding correction, without the Gaussian refinement of the first version (last row; its $p$ is not adjusted). It was chosen on these six pairs, so this table does not test it independently; the cross-validation on eight further patients does (Table~\ref{S-tab:s_cbct_cv}). " if ADOPT else "")
      + r"$^\ddagger$The multiGradICON training corpus contains ThoraxCBCT training scans, so it is not zero-shot here. Patient means average the two fractions of one patient. Comparator: the other rows are compared with this one. --, not applicable.")

# ------------------------------------------------------------------ T: NLST
NA = [m for m in ("VoxelMorph", "LapIRN", "TransMorph", "CorrMLP") if m in N["NLST_0101"]] + ["GaussianDIR", "uniGradICON_noIO", "multiGradICON_noIO", "uniGradICON_IO50", "multiGradICON_IO50", "convexAdam_raw"] + (["convexAdam_auto"] if "convexAdam_auto" in N["NLST_0101"] else []) + (list(ELX) if EL_N else [])
NG = ["uniGradICON_noIO_GT", "multiGradICON_noIO_GT", "uniGradICON_IO50_GT", "multiGradICON_IO50_GT", "convexAdam_mask"]
cs9 = [c for c in N if c != "NLST_0106"]
gn = GT and all(c in GT for c in N)
pcg = {c: {**N[c], **({"ours_GT": GT[c]} if gn else {})} for c in N}


def nrow(name, m, mov, ref):
    t = arr(pcg, m, "TRE_kp_mm"); t9 = arr(pcg, m, "TRE_kp_mm", cs9); r9 = arr(pcg, ref, "TRE_kp_mm", cs9); r10 = arr(pcg, ref, "TRE_kp_mm")
    same = m == ref
    p9 = None if same else float(wilcoxon(t9 - r9, method="exact").pvalue); p10 = None if same else float(wilcoxon(t - r10, method="exact").pvalue)
    num[f"nlst_{m}"] = dict(m10=t.mean(), sd10=t.std(ddof=1), med10=float(np.median(t)), f=pcg["NLST_0106"][m]["TRE_kp_mm"], m9=t9.mean(), sd9=t9.std(ddof=1), w10=int((t > r10).sum()), w9=int((t9 > r9).sum()), p9=p9, p10=p10, vs=ref)
    v = dict(a=t.mean(), md=float(np.median(t)), sd=arr(pcg, m, "SDlogJ").mean())
    c = dict(a=ms(t), md=f"{v['md']:.2f}", sd=f"{v['sd']:.3f}")
    st = r"\multicolumn{2}{c}{\emph{comparator}}" if same else f"{int((t > r10).sum())}/10 & {pv(p10)}"
    return dict(v=v, c=c, f=f"{name} & {mov} & ", mid=f"{pcg['NLST_0106'][m]['TRE_kp_mm']:.2f}", st=st, nd=ndv(arr(pcg, m, "NDV_pct")), p=p10, w=int((t > r10).sum()), m=m)


def nf(r):
    return f"{r['f']}{r['c']['a']} & {r['c']['md']} & {r['mid']} & {r['st']} & {r['nd']} & {r['c']['sd']}"


A = [nrow(nm(m), m, MOV(m), OURS) for m in NA] + [nrow(r"\textbf{BioSlide-4DGS (ours)}", OURS, "auto", OURS)]
B = [nrow(nm(m), m, r"GT$^*$", "ours_GT" if gn else OURS) for m in NG]
if gn:
    B.append(nrow(r"\textbf{BioSlide-4DGS (ours)}", "ours_GT", r"GT$^*$", "ours_GT"))
for S in (A, B):
    for k in ("a", "md", "sd"):
        mark_best(S, k)
    hp = holm({i: r["p"] for i, r in enumerate(S) if r["p"] is not None})
    for i, r in enumerate(S):
        if r["p"] is None:
            r["st"] = r"\multicolumn{3}{c}{\emph{comparator}}"
        else:
            r["st"] = f"{r['w']}/10 & {pv(r['p'])} & {pv(hp[i])}"; num[f"nlst_{r['m']}"]["holm10"] = hp[i]
t = arr(N, "Identity", "TRE_kp_mm")
_d9, _d10 = arr(N, "Identity", "TRE_kp_mm", cs9) - arr(N, OURS, "TRE_kp_mm", cs9), t - arr(N, OURS, "TRE_kp_mm")
ist = f"{int((_d10 > 0).sum())}/10 & {pv(float(wilcoxon(_d10, method='exact').pvalue))} & --"
table("T_nlst", r"External validation on the ten Learn2Reg NLST validation patients ($21{,}349$ keypoints; keypoint TRE in mm, mean${\pm}$SD over patients). No parameter was changed from LungCT. "
      r"\texttt{NLST\_0106} is shown separately because its lungs extend beyond the image border (Section~\ref{sec:exp_nlst}). Wins and $p$ (exact two-sided Wilcoxon) compare each baseline with BioSlide-4DGS" + (" in the same block (unregistered: with the upper block)." if gn else " (automatic mask).") + "",
      "tab:nlst", "lccccccccc", r"Method & Moving mask & Mean$\downarrow$ & Median$\downarrow$ & \texttt{0106} & Our wins & $p$ & $p_\mathrm{Holm}$ & \%NDV$\downarrow$ & SDlogJ$\downarrow$",
      [f"Unregistered & -- & {ms(t)} & {np.median(t):.2f} & {N['NLST_0106']['Identity']['TRE_kp_mm']:.2f} & {ist} & -- & --", r"\midrule"]
      + [nf(r) for r in A] + [r"\midrule"] + [nf(r) for r in B], r"$p$, unadjusted; $p_\mathrm{Holm}$, Holm-adjusted over the baselines of the same block. GT$^*$, reference moving-image mask. Comparator: the other rows of the block are compared with this one. --, not applicable.")

# ------------------------------------------------------------------ T: 4D-CT
def drow(name, m, pc):
    a = lambda k: arr(pc, m, k)
    v = dict(d=a("MultiPhase_Dice").mean(), p=a("PeakInsp_ph5_Dice").mean(), t=a("Temporal_Accel_mm_ph2").mean(), j=a("SDlogJ").mean())
    c = dict(d=ms(a("MultiPhase_Dice"), 3), p=f"{v['p']:.3f}", t=ms(a("Temporal_Accel_mm_ph2")), j=f"{v['j']:.3f}")
    num[f"4d_{'mp1' if pc is D1 else '15'}_{m}"] = dict(v, tsd=a("Temporal_Accel_mm_ph2").std(ddof=1), minj=a("min_detJ").min(), ndv=a("NDV_pct").mean())
    return dict(v=v, c=c, n=name, e=f"{ndv(a('NDV_pct'))} & ${a('min_detJ').min():.3f}$")


def dfm(r):
    c = r["c"]; return f"{r['n']} & {c['d']} & {c['p']} & {c['t']} & {r['e']} & {c['j']}"


cA = r"convexAdam, pairwise~\cite{siebert2024convexadam}"
cB = cA.replace("pairwise", "pairwise, automatic lung masks"); A = [drow(cA, CA9, D15)] + ([drow(cB, "convexAdam_auto", D15)] if "convexAdam_auto" in D15["P112_MP1"] else []) + ([drow(f"convexAdam, pairwise, then fitted to the periodic basis, $H={h}$", f"H{h}", PF) for h in (3, 2, 1)] if PF and len(PF) == 15 else []) + [drow("BioSlide-3DGS, pairwise (ours, uncoupled)", P3, D15), drow(r"\textbf{BioSlide-4DGS, joint (ours)}", J4, D15)]
B = [drow(cA, CA9, D1)] + ([drow(cB, "convexAdam_auto", D1)] if "convexAdam_auto" in D1["P112"] else []) + ([drow(nm("GaussianDIR").replace("~", ", pairwise~"), "GaussianDIR", D1)] if "GaussianDIR" in D1["P112"] else []) + [drow(nm(m).replace("~", ", pairwise~"), m, D1) for m in ("uniGradICON_noIO", "multiGradICON_noIO", "uniGradICON_IO50", "multiGradICON_IO50")] + \
    [drow("BioSlide-3DGS, pairwise (ours, uncoupled)", P3, D1), drow(r"\textbf{BioSlide-4DGS, joint (ours)}", J4, D1)]
for S in (A, B):
    for k, lo in (("d", 0), ("p", 0), ("t", 1), ("j", 1)):
        mark_best(S, k, bool(lo))
idd = lambda pc: f"Unregistered & {ms(arr(pc, 'Identity', 'MultiPhase_Dice'), 3)} & {arr(pc, 'Identity', 'PeakInsp_ph5_Dice').mean():.3f} & -- & -- & -- & --"
table("T_4dct", r"Ten-phase 4D-CT results (three patients). Upper block: all five breathing cycles per patient ($15$ cycles, $150$ volumes). Lower block: first cycle of each patient ($30$ volumes), on which the other pairwise methods were also run. "
      r"Mean${\pm}$SD over cycles; TempAcc, mean second-order phase difference of the displacement inside the lung.",
      "tab:4dct", "lcccccc", r"Method & Dice$\uparrow$ & Dice, phase 5$\uparrow$ & TempAcc (mm/phase$^2$)$\downarrow$ & \%NDV$\downarrow$ & min$\,J_\mathrm{FD}$ & SDlogJ$\downarrow$",
      [r"\multicolumn{7}{l}{\emph{All $15$ cycles}} \\", idd(D15)] + [dfm(r) for r in A] + [r"\midrule", r"\multicolumn{7}{l}{\emph{First cycle of each patient}} \\", idd(D1)] + [dfm(r) for r in B],
      r"Dice uses the automatic lung masks that also enter our objective and the pre-processing of the foundation models, so it is not an independent measure of accuracy, and TempAcc is a term of our objective. The upper block was computed in the memory-saving mode and the lower block in the fast mode; the first cycles of the joint model therefore differ slightly between the two blocks ($0.72$ and $0.71$~mm/phase$^2$).")
ob = arr(D15, J4, "Temporal_Accel_mm_ph2")
num["4d15_wins"] = {m: int((ob < arr(D15, m, "Temporal_Accel_mm_ph2")).sum()) for m in (CA9, P3)}

# ------------------------------------------------------------------ T: ablation (single factor)
if AB and len(AB["cbct"]) == 6 and len(AB["lungct"]) == 3:
    V1 = [("full", r"\textbf{Full method}"), ("gate_off", "Pleural gate and slip term"), ("elastic_off", "Elastic energy, barriers, correction"), ("res_off", "Residual field"), ("surface_off", "Lung-surface terms")]
    V2 = [("full", r"\textbf{Full method}"), ("prior_only", "All refinement (learned prior only)"), ("no_prior", "Learned prior"), ("gate_off", "Pleural gate and slip term"), ("elastic_off", "Elastic energy, barriers, correction"), ("res_off", "Residual field"), ("mind_off", "MIND-SSC term of the refinement")]
    aL, aC = AB["lungct"], AB["cbct"]; b = []
    def ar(name, k, pc, lung):
        a = lambda q: arr(pc, k, q)
        num[f"abl_{'l' if lung else 'c'}_{k}"] = dict(t=(a("TRE_lm_mm") if lung else a("TRE_mean_mm")).mean(), kp=a("TRE_kp_mm").mean() if lung else None, ndv=a("NDV_pct").mean(), sd=a("SDlogJ").mean(), mj=a("min_detJ").min(), slip=a("slip_tan_median_mm").mean(), slipn=a("slip_nrm_median_mm").mean(), out=a("disp_out5_15_mean_mm").mean(), inn=a("disp_in5_15_mean_mm").mean(),
              per=[float(x) for x in (a("TRE_lm_mm") if lung else a("TRE_mean_mm"))])
        f = f"{ms(a('TRE_lm_mm'))} & {ms(a('TRE_kp_mm'))}" if lung else f"-- & {ms(a('TRE_mean_mm'))}"
        return f"{name} & {f} & {ndv(a('NDV_pct'))} & ${a('min_detJ').min():.3f}$ & {a('SDlogJ').mean():.3f} & {a('slip_tan_median_mm').mean():.2f} / {a('slip_nrm_median_mm').mean():.2f}"
    b += [r"\multicolumn{7}{l}{\emph{LungCT ($n{=}3$)}} \\"] + [ar(n, k, aL, True) for k, n in V1]
    b += [r"\midrule", r"\multicolumn{7}{l}{\emph{ThoraxCBCT (six pairs)}} \\"] + [ar(n, k, aC, False) for k, n in V2]
    table("T_ablation", r"Single-factor ablation. Each row removes one mechanism and leaves all other settings, the number of steps and the seed unchanged. Jump, median tangential / normal difference of the displacement between points $5$~mm inside and $5$~mm outside the lung surface; pure sliding would have a small normal part. The full method was run again for this ablation, so its smallest determinant on LungCT differs from Table~\ref{tab:lungct}.",
          "tab:ablation", "lcccccc", r"Removed component & TRE$_\mathrm{lm}$ (mm)$\downarrow$ & TRE$_\mathrm{kp}$ (mm)$\downarrow$ & \%NDV$\downarrow$ & min$\,J_\mathrm{FD}$ & SDlogJ$\downarrow$ & Jump, tang.\ / normal (mm)", b)
else:
    print("ablation JSON incomplete:", {k: {c: len(v) for c, v in AB[k].items()} for k in AB} if AB else None)

# ------------------------------------------------------------------ Supplement
short = lambda c: r"\texttt{" + c.split("_", 1)[1].replace("_", r"\_") + "}"
def percase(name, cap, lab, pc, ms_, key, d=2, names=None, extra=None):
    cs = list(pc); b = []
    M = np.array([[pc[c][m][key] for c in cs] for m in ms_], float); best = M.min(0)
    for i, m in enumerate(ms_):
        b.append((names or {}).get(m, nm(m, False)) + " & " + " & ".join(bold(f"{x:.{d}f}") if abs(x - best[j]) < 1e-9 else f"{x:.{d}f}" for j, x in enumerate(M[i])) + f" & {M[i].mean():.{d}f}")
    table(name, cap, lab, "l" + "c" * (len(cs) + 1), "Method & " + " & ".join(short(c) for c in cs) + " & Mean", b)
NMS = {"Identity": "Unregistered", "convexAdam_raw": "convexAdam, no masks", "convexAdam_auto": "convexAdam, automatic mask", OURS: r"\textbf{BioSlide-4DGS (ours)}", "convexAdam_mask": r"convexAdam GT$^*$", "ours_GT": r"\textbf{BioSlide-4DGS (ours) GT$^*$}",
       **{m: nm(m, False) + r" GT$^*$" for m in GTM if "Grad" in m}, "multiGradICON_noIO": "multiGradICON", "multiGradICON_IO50": "multiGradICON + IO"}
Lm = {c: {**L[c], **({"ours_GT": GT[c]} if gl else {})} for c in L}
ex = ["ours_GT"] if gl else []
percase("S_lungct_lm", "LungCT, expert-landmark TRE (mm) per patient. Lowest value per patient in bold.", "tab:s_lung_lm", Lm, ["Identity"] + AUTO + GTM + [OURS] + ex, "TRE_lm_mm", names=NMS)
percase("S_lungct_kp", "LungCT, keypoint TRE (mm) per patient. Lowest value per patient in bold.", "tab:s_lung_kp", Lm, ["Identity"] + AUTO + GTM + [OURS] + ex, "TRE_kp_mm", names=NMS)
percase("S_cbct_pairs", "ThoraxCBCT, mean keypoint TRE (mm) per pair (patient\\_fraction). Lowest value per pair in bold." + (" Last row: first version, with Gaussian refinement." if ADOPT else ""), "tab:s_cbct", C, ["Identity"] + CB + [OURS] + (["BioSlide_firstversion"] if ADOPT else []), "TRE_mean_mm", names={**NMS, "BioSlide_firstversion": "First version"})
percase("S_nlst_cases", "NLST validation set, keypoint TRE (mm) per patient. Lowest value per patient in bold.", "tab:s_nlst", pcg, ["Identity"] + NA + [OURS] + NG + (["ours_GT"] if gn else []), "TRE_kp_mm", names=NMS)
b = []
for c in D15:
    r = D15[c]; b.append(f"\\texttt{{{c.replace('_', ' ')}}} & " + " & ".join(f"{r[m]['MultiPhase_Dice']:.4f}" for m in (CA9, P3, J4)) + " & " + " & ".join(bold(f"{r[m]['Temporal_Accel_mm_ph2']:.3f}") if m == J4 else f"{r[m]['Temporal_Accel_mm_ph2']:.3f}" for m in (CA9, P3, J4)) + f" & {r[J4]['min_detJ']:.3f}")
table("S_4dct_cycles", "4D-CT, results per breathing cycle (cA, convexAdam; 3DGS, uncoupled variant; 4DGS, joint periodic field).", "tab:s_4d", "lccccccc",
      r"Cycle & Dice cA & Dice 3DGS & Dice 4DGS & TempAcc cA & TempAcc 3DGS & TempAcc 4DGS & min$\,J_\mathrm{FD}$ 4DGS", b)
b = []
for m in ("VoxelMorph", "LapIRN", "TransMorph", "CorrMLP", "IDIR", "convexAdam_raw", "convexAdam_mask"):
    q = m + "_reducedBudget"; n0 = NMS.get(m, nm(m, False)); mc = "convexAdam_bodyFOV" if m == "convexAdam_mask" else m
    if m == "convexAdam_mask": n0 = r"convexAdam GT$^*$ / FOV mask"
    b.append(f"{n0} & {ms(arr(L, m, 'TRE_lm_mm'))} & {ms(arr(L, q, 'TRE_lm_mm'))} & {ms(arr(L, m, 'TRE_kp_mm'))} & {ms(arr(L, q, 'TRE_kp_mm'))} & {ms(arr(C, mc, 'TRE_mean_mm'))} & {ms(arr(C, mc + '_reducedBudget', 'TRE_mean_mm'))}")
b.append(r"\midrule"); b.append(f"\\textbf{{BioSlide-4DGS (ours)}} & \\multicolumn{{2}}{{c}}{{{ms(arr(L, OURS, 'TRE_lm_mm'))}}} & \\multicolumn{{2}}{{c}}{{{ms(arr(L, OURS, 'TRE_kp_mm'))}}} & \\multicolumn{{2}}{{c}}{{{ms(o)}}}")
table("S_baseline_cfg", r"Sensitivity of the baselines to their configuration (TRE in mm, mean${\pm}$SD). Published: authors' objective, optimizer and settings as described in Section~S3, used in the main paper. In-house: our earlier configuration.", "tab:s_cfg", "lcccccc",
      r"& \multicolumn{2}{c}{LungCT landmarks} & \multicolumn{2}{c}{LungCT keypoints} & \multicolumn{2}{c}{ThoraxCBCT keypoints} \\ Method & Published & In-house & Published & In-house & Published & In-house", b)
b = [f"\\texttt{{{c.replace('_', chr(92) + '_')}}} & {q['fix_L']:.2f} & {FQ[c]['auto_fix_L']:.2f} & {FQ[c]['dice_fix']:.3f} & {q['gt_mov_L']:.2f} & {q['auto_L']:.2f} & {q['dice_vs_gt']:.3f} & {q['ratio_auto_fix']:.2f} & {FQ[c]['ratio_auto_auto']:.2f}" for c, q in QC.items()] if QC else []
if b:
    table("S_mask_qc", "Lung volumes of the reference and the automatic masks, and volume ratio of the automatic moving mask to the reference and to the automatic fixed mask.", "tab:s_qc", "lcccccccc",
          r"& \multicolumn{3}{c}{Fixed mask} & \multicolumn{3}{c}{Moving mask} & \multicolumn{2}{c}{Ratio, automatic moving to} \\ Case & Reference (L) & Automatic (L) & Dice & Reference (L) & Automatic (L) & Dice & reference fixed & automatic fixed", b)
# mask settings: convexAdam and BioSlide-4DGS with the same masks
AU = rd(RO / "bioslide_automask.json"); CU = rd(RO / "convexadam_automask.json")
lc, nc = list(L), list(N)
if AU and CU and all(c in AU and c in CU for c in lc + nc):
    KP = lambda d: np.array([d[c]["TRE_kp_mm"] for c in lc]); LM = lambda d: np.array([d[c]["TRE_lm_mm"] for c in lc])
    N10 = lambda d: np.array([d[c]["TRE_kp_mm"] for c in nc]); N9 = lambda d: np.array([d[c]["TRE_kp_mm"] for c in cs9])
    pick = lambda m: {**{c: L[c][m] for c in lc}, **{c: N[c][m] for c in nc}}
    S = [("none / none", "convexAdam", pick("convexAdam_raw")), ("reference / automatic", "convexAdam", pick("convexAdam_auto")), ("reference / automatic", "ours", pick(OURS)),
         ("automatic / automatic", "convexAdam", {c: CU[c]["both_auto"] for c in lc + nc}), ("automatic / automatic", "ours", AU), ("reference / reference", "convexAdam", pick("convexAdam_mask"))]
    if gl and gn: S.append(("reference / reference", "ours", {**{c: GT[c] for c in lc}, **{c: GT[c] for c in nc}}))
    num["mask_settings"] = {f"{a}|{m}": dict(lm=LM(d).mean(), kp=KP(d).mean(), n10=N10(d).mean(), n9=N9(d).mean(), n0106=d["NLST_0106"]["TRE_kp_mm"], per_lm=LM(d).tolist(), per_kp=KP(d).tolist(), per_n=N10(d).tolist(),
                                                    ndv=max(d[c]["NDV_pct"] for c in lc + nc)) for a, m, d in S}
    b = []
    for a, m, d in S:
        if b and a != last: b.append(r"\addlinespace")
        last = a; o_ = m == "ours"; w = (lambda x: bold(x)) if o_ else (lambda x: x)
        b.append(f"{a} & {w('BioSlide-4DGS') if o_ else 'convexAdam'} & {ms(LM(d))} & {ms(KP(d))} & {ms(N10(d))}")
    table("S_mask_settings", r"Influence of the lung masks (TRE in mm, mean${\pm}$SD). Both methods receive the same masks in each setting.", "tab:s_masks", "llccc",
          r"Masks, fixed / moving & Method & LungCT landmarks & LungCT keypoints & NLST keypoints", b)
else:
    print("mask-setting table: waiting for", [n for n, d in (("bioslide_automask", AU), ("convexadam_automask", CU)) if not d or not all(c in d for c in lc + nc)])
SA = rd(RO / "slip_analysis.json")
if SA and len(SA) == 3 and all("surface_off" in r and "gate_off" in r for r in SA.values()):
    b = []
    for k, n0 in (("before", "Before registration"), ("full", r"\textbf{Full method}"), ("gate_off", "Without pleural gate and slip term"), ("surface_off", "Without lung-surface alignment")):
        q = lambda *p: np.array([SA[c][k][p[0]] if len(p) == 1 else SA[c][k][p[0]][p[1]] for c in sorted(SA)], float)
        num[f"slip_{k}"] = dict(bone=q("bone_dice").tolist(), mae=q("wall_mae").tolist(), **{f"{R_}_{w}": q(R_, w).tolist() for R_ in ("costal", "diaphragm", "mediastinal") for w in ("tan", "nrm", "nrm_signed")})
        J_ = " & ".join("--" if k == "before" else f"{q(R_, 'tan').mean():.2f} / {q(R_, 'nrm').mean():.2f}" for R_ in ("costal", "diaphragm", "mediastinal"))
        b.append(f"{n0} & {J_} & " + " / ".join(f"{x:.2f}" for x in q("bone_dice")) + f" & {q('wall_mae').mean():.0f}")
    table("S_slip", r"LungCT, displacement at the lung surface and alignment of the chest wall. Jump, median tangential / normal difference of the displacement between points $5$~mm outside and $5$~mm inside the surface, mean of three patients. Bone overlap, Dice of voxels above $200$~HU at $3$--$40$~mm outside the costal surface in the original images, per patient. Wall difference, mean absolute intensity difference at $5$--$15$~mm outside this surface.", "tab:s_slip", "lccccc",
          r"& \multicolumn{3}{c}{Jump, tangential / normal (mm)} & & \\ Setting & Costal & Diaphragm & Mediastinal & Bone overlap$\uparrow$ & Wall difference (HU)$\downarrow$", b)
else:
    print("slip table: waiting for the fields of slip_fields_remote.py")
G = [(OURS, "Full method"), ("wo_GaussianPrimitives", "Gaussian primitives (residual network only)"), ("wo_MIND_SSC", "MIND-SSC (intensity features instead)"), ("wo_PleuralSliding", "Gate, slip term, surface terms, HU equalization"),
     ("wo_NeoHookean_Barrier", "All deformation regularizers and correction"), ("wo_ResidualINR", "Residual network, $1{\\times}$ stage, $1280{\\to}256$ Gaussians")]
table("S_group_ablation", r"LungCT, component-group ablation ($n{=}3$). Unlike the single-factor ablation of the main paper, these variants change several settings at once and show the joint effect of a group.", "tab:s_group", "lcccc",
      r"Removed group & TRE$_\mathrm{lm}$ (mm) & TRE$_\mathrm{kp}$ (mm) & Dice & \%NDV", [f"{n} & {ms(arr(L, m, 'TRE_lm_mm'))} & {ms(arr(L, m, 'TRE_kp_mm'))} & {arr(L, m, 'ValidZ_Dice').mean():.3f} & {ndv(arr(L, m, 'NDV_pct'))}" for m, n in G])
b = []
for n0, lk, ck, dk in [("VoxelMorph", "VoxelMorph", "VoxelMorph", None), ("LapIRN", "LapIRN", "LapIRN", None), ("TransMorph", "TransMorph", "TransMorph", None), ("CorrMLP", "CorrMLP", "CorrMLP", None), ("IDIR", "IDIR", "IDIR", None), ("GaussianDIR", "GaussianDIR", "GaussianDIR", "GaussianDIR"),
                       ("uniGradICON", "uniGradICON_noIO", "uniGradICON_noIO", "uniGradICON_noIO"), ("uniGradICON + IO$^\\S$", "uniGradICON_IO50", "uniGradICON_IO50", "uniGradICON_IO50"), ("multiGradICON", "multiGradICON_noIO", "multiGradICON_noIO", "multiGradICON_noIO"), ("multiGradICON + IO$^\\S$", "multiGradICON_IO50", "multiGradICON_IO50", "multiGradICON_IO50"),
                       ("convexAdam", "convexAdam_raw", "convexAdam_raw", CA9), (r"\textbf{BioSlide-4DGS (ours)}", OURS, OURS, J4)]:
    f = lambda x: f"{x:.1f}" if x < 1000 else f"{x:,.0f}".replace(",", "{,}")
    b.append(f"{n0} & {f(arr(L, lk, 'runtime_s').mean())} & {f(arr(C, ck, 'runtime_s').mean())} & {f(arr(D1, dk, 'cycle_runtime_s').mean()) if dk else '--'}" + ("$^\\S$" if n0 == "GaussianDIR" else ""))
table("S_runtime", r"Mean wall-clock time (s) per LungCT pair, ThoraxCBCT pair and ten-phase 4D-CT cycle.", "tab:s_time", "lccc", "Method & LungCT & ThoraxCBCT & 4D-CT cycle", b,
      (r"$^\S$Measured while the GPU was shared with other jobs. Our own LungCT and 4D-CT runs took $88.0$ and $147.6$~s when repeated on the shared GPU" + (r", and the adopted ThoraxCBCT configuration (ours) is the mean over the six pairs, also on the shared GPU" if ADOPT else r", and ThoraxCBCT $51.2$~s") + r", so these times are not a like-for-like speed comparison."))
(OUT / "numbers.json").write_text(json.dumps(num, indent=1, default=float), encoding="utf-8")

# ------------------------------------------------------------------ T: summary over all datasets
def srow(name, m, mk, g=False):
    """One row per method; g=True for the block that also receives the reference moving mask."""
    lk = m; v, c = {}, {}
    pl = Lm if m == "ours_GT" else L
    if m in pl["LungCT_0001"]:
        v["lm"], v["kp"] = arr(pl, m, "TRE_lm_mm").mean(), arr(pl, m, "TRE_kp_mm").mean()
    if m in pcg["NLST_0101"]:
        v["n10"], v["n9"] = arr(pcg, m, "TRE_kp_mm").mean(), arr(pcg, m, "TRE_kp_mm", cs9).mean()
    if not g and m in C["ThoraxCBCT_0000_01"]:
        v["cb"] = arr(C, m, "TRE_mean_mm").mean()
    d1 = J4 if m == OURS else CA9 if m == "convexAdam_raw" else m
    if not g and d1 in D1["P112"]:
        v["t1"] = arr(D1, d1, "Temporal_Accel_mm_ph2").mean()
    if not g and d1 in D15["P112_MP1"]:
        v["t15"] = arr(D15, d1, "Temporal_Accel_mm_ph2").mean()
    fold = max([arr(pl, m, "NDV_pct").max()] if "lm" in v else [0]) if v else 0
    fold = max(fold, arr(pcg, m, "NDV_pct").max() if "n10" in v else 0, arr(C, m, "NDV_pct").max() if "cb" in v else 0,
               arr(D1, d1, "NDV_pct").max() if "t1" in v else 0, arr(D15, d1, "NDV_pct").max() if "t15" in v else 0)
    c = {k: f"{x:.2f}" for k, x in v.items()}
    return dict(v=v, c=c, name=name, mk=mk, fold="none" if fold == 0 else ndv([fold]))
KS = ("lm", "kp", "n10", "cb", "t15", "t1")
sf = lambda r: f"{r['name']} & {r['mk']} & " + " & ".join(r["c"].get(k, "--") for k in KS) + f" & {r['fold']}"
TR = ("VoxelMorph", "LapIRN", "TransMorph", "CorrMLP")
A = [srow(nm(m), m, ("yes" if m in TR else "no") + " & " + MOV(m)) for m in AUTO] + [srow(r"\textbf{BioSlide-4DGS (ours)}", OURS, "CBCT only & auto")]
B = [srow(nm(m), m, r"no & GT$^*$", True) for m in GTM] + ([srow(r"\textbf{BioSlide-4DGS (ours)}", "ours_GT", r"no & GT$^*$", True)] if (gl and gn) else [])
for S in (A, B):
    for k in KS:
        if any(k in r["v"] for r in S): mark_best(S, k)
idv = [arr(L, "Identity", "TRE_lm_mm").mean(), arr(L, "Identity", "TRE_kp_mm").mean(), arr(N, "Identity", "TRE_kp_mm").mean(), arr(C, "Identity", "TRE_mean_mm").mean()]
table("T_summary", r"All methods on LungCT, NLST, ThoraxCBCT and 4D-CT (mean error in mm; TempAcc in mm/phase$^2$; lower is better). Methods are grouped by the lung mask they receive for the moving image: --, none; auto, automatic; GT$^*$, reference mask, which is not available for a new scan. "
      r"\emph{Trained here}: the method was trained on the training pairs of Table~\ref{tab:datasets}. \emph{Folding}: highest \%NDV (folded voxels, $J_\mathrm{FD}\le0$ at voxel centres inside $\Omega_\mathrm{eval}$) over all cases of these datasets; \emph{none} holds for the fields after the correction step and with the masks listed here (Section~\ref{S-sec:s_qc} reports a fold with automatic masks of both images). Lung-DIR-QA, on which the networks and IDIR were not run, is summarized in Table~\ref{tab:ldq}. Lowest value per block in bold; --, not run or not applicable. SD, further metrics and tests are given in Tables~\ref{tab:lungct}--\ref{tab:4dct}. Fits of the pairwise convexAdam fields to the periodic basis are listed only in Table~\ref{tab:4dct}; with $H=1$, their TempAcc over $15$ cycles is $0.50$.",
      "tab:summary", "lccccccccc", r"& & & \multicolumn{2}{c}{LungCT (3)} & NLST (10) & ThoraxCBCT (6) & \multicolumn{2}{c}{4D-CT, TempAcc} & \\ \cmidrule(lr){4-5}\cmidrule(lr){6-6}\cmidrule(lr){7-7}\cmidrule(lr){8-9} Method & Trained here & Moving mask & landmarks & keypoints & keypoints & keypoints & 15 cycles & first cycles & Folding (\%)",
      ["Unregistered & -- & -- & " + " & ".join(f"{x:.2f}" for x in idv) + " & -- & -- & --", r"\midrule"] + [sf(r) for r in A] + [r"\midrule"] + [sf(r) for r in B],
      r"ThoraxCBCT training scans are part of the training data of multiGradICON. On ThoraxCBCT the foundation models run without masks, the default of their authors. ThoraxCBCT and 4D-CT provide no reference mask of the moving image.")

# ------------------------------------------------------------------ T: Lung-DIR-QA (30 pairs, expert-verified landmarks)
def joinj(*fs):
    r = {}
    for f in fs:
        for u, d in (rd(RO / f) or {}).items(): r.setdefault(u, {}).update(d)
    return r
LQ = joinj("ldq_core.json", "ldq_gate.json", "ldq_ug.json", "elastix_ldq.json")
LQM = ["convexAdam_raw", "convexAdam_mask", "GaussianDIR", "uniGradICON_noIO", "multiGradICON_noIO", "uniGradICON_IO50", "multiGradICON_IO50", *ELX]
if len(LQ) == 30 and all("BioSlide" in d for d in LQ.values()):
    LQM = [m for m in LQM if all(m in d for d in LQ.values())]; cq = sorted(LQ)
    q = lambda m, k: np.array([LQ[c][m][k] for c in cq], float); o = q("BioSlide", "TRE_mean_mm")
    P = {m: float(wilcoxon(q(m, "TRE_mean_mm") - o).pvalue) for m in LQM}; H = holm(P)
    num["ldq"] = {"n_pairs": len(cq), "n_landmarks": int(sum(LQ[c]["BioSlide"]["n"] for c in cq)), "p": P, "holm": H}
    LQN = {"convexAdam_raw": r"convexAdam~\cite{siebert2024convexadam}", "convexAdam_mask": r"convexAdam~\cite{siebert2024convexadam}"}
    def qrow(m, name, mk, ref="BioSlide", pp=None, hh=None):
        t = q(m, "TRE_mean_mm"); r = q(ref, "TRE_mean_mm"); same = m == ref
        v = dict(t=t.mean(), md=q(m, "TRE_median_mm").mean(), p9=q(m, "TRE_p90_mm").mean(), nr=q(m, "TRE_0_10_mm").mean())
        c = dict(t=ms(t), md=f"{v['md']:.2f}", p9=f"{v['p9']:.2f}", nr=f"{v['nr']:.2f}")
        st = r"\multicolumn{2}{c}{\emph{comparator}}" if same else f"{int((t > r).sum())}/{len(cq)} & {pv((hh or {}).get(m, pp))}"
        num[f"ldq_{m}"] = dict(v, sd=t.std(ddof=1), wins=int((t > r).sum()), ndv=q(m, "NDV_pct").mean(), ndv_max=q(m, "NDV_pct").max(), bone=q(m, "bone_dice").mean(), red=float(1 - r.mean() / t.mean()) if not same else 0.0,
                               f10=q(m, "TRE_10_20_mm").mean(), f20=q(m, "TRE_20_mm").mean(), hl=hl(t - r) if not same else 0.0)
        return dict(v=v, c=c, f=f"{name} & {mk} & ", st=st, nd=ndv(q(m, "NDV_pct")))
    qf = lambda r: f"{r['f']}{r['c']['t']} & {r['c']['md']} & {r['c']['p9']} & {r['c']['nr']} & {r['st']} & {r['nd']}"
    A = [qrow(m, LQN.get(m, nm(m)), "--" if m in ("convexAdam_raw", "Elastix_raw") else "fixed" if m == "Elastix_mask" else "auto", hh=H) for m in LQM] + [qrow("BioSlide", r"\textbf{BioSlide-4DGS (ours)}", "auto")]
    for k in ("t", "md", "p9", "nr"): mark_best(A, k)
    idq = qrow("Identity", "Unregistered", "--", pp=float(wilcoxon(q("Identity", "TRE_mean_mm") - o).pvalue)); idq["nd"] = "--"
    body = [qf(idq), r"\midrule"] + [qf(r) for r in A]
    if all("BioSlide_nogate" in d for d in LQ.values()):
        g = q("BioSlide_nogate", "TRE_mean_mm"); pg = {k: float(wilcoxon(q("BioSlide_nogate", k) - q("BioSlide", k)).pvalue) for k in ("TRE_mean_mm", "TRE_0_10_mm", "TRE_10_20_mm", "TRE_20_mm", "bone_dice")}
        num["ldq_gate_p"] = pg; r = qrow("BioSlide_nogate", r"\quad without pleural gate", "auto", pp=pg["TRE_mean_mm"])
        g0, o0 = q("BioSlide_nogate", "TRE_0_10_mm"), q("BioSlide", "TRE_0_10_mm")
        r["st"] = f"{int((g0 > o0).sum())}/{len(cq)} & {pv(pg['TRE_0_10_mm'])}"; num["ldq_gate_near"] = dict(wins=int((g0 > o0).sum()), lower_wo=int((g0 < o0).sum()), p=pg["TRE_0_10_mm"], hl=hl(g0 - o0))
        body += [r"\midrule", qf(r)]
    table("T_ldq", r"Lung-DIR-QA, $" + str(len(cq)) + r"$ inspiration--expiration pairs from $30$ patients with $" + f"{num['ldq']['n_landmarks']:,}".replace(",", "{,}") + r"$ verified vessel-bifurcation landmarks~\cite{criscuolo2024lungdirqa} (TRE in mm, mean${\pm}$SD over pairs). "
          r"No parameter was changed from LungCT, and all methods received the same automatic masks of both images (\emph{fixed}: the fixed-image mask only). \emph{Pleura}, landmarks within $10$~mm of the pleura. Wins and $p$ compare each method with BioSlide-4DGS (two-sided Wilcoxon over pairs); $p$ is Holm-adjusted over the baselines of the upper block.",
          "tab:ldq", "lcccccccc", r"Method & Masks & TRE$\downarrow$ & Median$\downarrow$ & 90th pct.$\downarrow$ & Pleura$\downarrow$ & Our wins & $p$ & \%NDV$\downarrow$", body,
          r"The last row is BioSlide-4DGS without the pleural gate and slip term. Its wins and $p$ (not adjusted) refer to the pre-specified endpoint, the error within $10$~mm of the pleura.")
else:
    print("Lung-DIR-QA table: waiting,", len(LQ), "pairs")

# ------------------------------------------------------------------ S: chest-wall image term and the pleural gate (protocol of 2026-12-29, E1)
WG, WD = rd(RO / "wall_gate_ldq.json"), rd(RO / "wall_gate_dev.json")
if WG and WD and len([u for u in WG if not u.startswith("_")]) == 30 and len(LQ) == 30:
    cw = sorted(u for u in WG if not u.startswith("_")); wq = lambda src, m, k: np.array([src[u][m][k] for u in cw], float)
    V = [("published", "Gate, no wall term (main configuration)", LQ, "BioSlide"), ("nogate", "No gate, no wall term", LQ, "BioSlide_nogate"),
         ("G1", r"Gate and wall term (G1)", WG, "G1"), ("G0", r"No gate, wall term (G0)", WG, "G0")]
    p1 = float(wilcoxon(wq(WG, "G1", "TRE_0_10_mm") - wq(WG, "G0", "TRE_0_10_mm"), method="exact").pvalue); p2 = float(wilcoxon(wq(WG, "G1", "bone_dice") - wq(WG, "G0", "bone_dice"), method="exact").pvalue)
    hw = holm({"P1": p1, "P2": p2}); pm_ = float(wilcoxon(wq(WG, "G1", "TRE_mean_mm") - wq(LQ, "BioSlide", "TRE_mean_mm"), method="exact").pvalue)
    num["wall_gate"] = dict(weight=WD["_choice"]["chosen"], dev={w: {k: float(np.mean([WD[t][f"g1_w{w}"][k] for t in ("LungCT_0001", "LungCT_0002", "LungCT_0003")])) for k in ("TRE_mean_mm", "bone_dice")} for w in (0.0, 0.25, 0.5, 1.0)},
                            p1=p1, p2=p2, holm=hw, p_g1_vs_main=pm_, wins_g0_near=int((wq(WG, "G0", "TRE_0_10_mm") < wq(WG, "G1", "TRE_0_10_mm")).sum()), wins_g0_bone=int((wq(WG, "G0", "bone_dice") > wq(WG, "G1", "bone_dice")).sum()),
                            hl_near=hl(wq(WG, "G1", "TRE_0_10_mm") - wq(WG, "G0", "TRE_0_10_mm")),
                            **{f"{key}_{k}": float(wq(src, m, k).mean()) for key, _, src, m in V for k in ("TRE_mean_mm", "TRE_0_10_mm", "TRE_20_mm", "bone_dice", "SDlogJ")})
    b = [f"{lab} & {wq(src, m, 'TRE_mean_mm').mean():.3f} & {wq(src, m, 'TRE_0_10_mm').mean():.3f} & {wq(src, m, 'TRE_20_mm').mean():.3f} & {wq(src, m, 'bone_dice').mean():.3f} & {wq(src, m, 'SDlogJ').mean():.3f} & {ndv(wq(src, m, 'NDV_pct'))}" for key, lab, src, m in V]
    table("S_wall_gate", r"Lung-DIR-QA ($30$ pairs), pre-registered test of the pleural gate with an image term on the chest wall (shell $0$--$25$~mm outside the fixed lung, HU${>}{-400}$; weight $" + f"{num['wall_gate']['weight']:g}" + r"$, chosen on LungCT before the run). "
          r"Means over pairs: landmark TRE (mm) in the lung, within $10$~mm of the pleura and farther than $20$~mm; overlap of bone $5$--$25$~mm outside the lung; SDlogJ and \%NDV in the lung. "
          r"Primary endpoints, G1 against G0: error within $10$~mm of the pleura, $p_\mathrm{Holm}=" + f"{hw['P1']:.3f}" + r"$ (lower for G0 in $" + str(num['wall_gate']['wins_g0_near']) + r"$ of $30$ pairs); bone overlap, $p_\mathrm{Holm}" + (r"<0.001" if hw["P2"] < 0.001 else f"={hw['P2']:.3f}") + r"$ (higher for G0 in $" + str(num['wall_gate']['wins_g0_bone']) + r"$ of $30$).",
          "tab:s_wall_gate", "lcccccc", r"Configuration & TRE & Pleura & ${>}20$~mm & Bone overlap$\uparrow$ & SDlogJ & \%NDV", b, star=False)
else:
    print("wall/gate table: waiting")
# ------------------------------------------------------------------ S: Lung-250M-4B public validation pairs with manual landmarks (protocol of 2026-12-29, E2)
LB = joinj("l250_core.json", "l250_ug.json")
LBM = ["convexAdam_raw", "convexAdam_mask", "GaussianDIR", "uniGradICON_noIO", "multiGradICON_noIO", "uniGradICON_IO50", "multiGradICON_IO50"]
if len(LB) == 12 and all(all(m in d for m in ["BioSlide", "Identity"] + LBM) for d in LB.values()):
    cb_ = sorted(LB); lb = lambda m, k: np.array([LB[c][m][k] for c in cb_], float); o = lb("BioSlide", "TRE_mean_mm")
    P = {m: float(wilcoxon(lb(m, "TRE_mean_mm") - o, method="exact").pvalue) for m in LBM}; H = holm(P)
    nlst_ = [c for c in cb_ if int(c[4:]) >= 114]
    num["l250"] = dict(pairs=len(cb_), landmarks=int(sum(LB[c]["BioSlide"]["n"] for c in cb_)), ours=o.mean(), ours_sd=o.std(ddof=1), unreg=lb("Identity", "TRE_mean_mm").mean(), p=P, holm=H,
                       **{f"m_{m}": lb(m, "TRE_mean_mm").mean() for m in LBM}, wins={m: int((lb(m, "TRE_mean_mm") > o).sum()) for m in LBM}, hl={m: hl(lb(m, "TRE_mean_mm") - o) for m in LBM},
                       ndv_max=lb("BioSlide", "NDV_pct").max(), med=lb("BioSlide", "TRE_median_mm").mean())
    best = min(LBM, key=lambda m: lb(m, "TRE_mean_mm").mean()); num["l250"]["best"] = best
    NL = {"convexAdam_raw": "convexAdam, no masks", "convexAdam_mask": "convexAdam, same masks"}
    rows = []
    for m in LBM + ["BioSlide"]:
        t = lb(m, "TRE_mean_mm"); v = dict(t=t.mean(), md=lb(m, "TRE_median_mm").mean(), p9=lb(m, "TRE_p90_mm").mean())
        st = r"\multicolumn{3}{c}{\emph{comparator}}" if m == "BioSlide" else f"{int((t > o).sum())}/{len(cb_)} & {pv(P[m])} & {pv(H[m])}"
        rows.append(dict(v=v, c=dict(t=ms(t), md=f"{v['md']:.2f}", p9=f"{v['p9']:.2f}"), n=r"\textbf{BioSlide-4DGS (ours)}" if m == "BioSlide" else NL.get(m, nm(m, False)), st=st, nd=ndv(lb(m, "NDV_pct"))))
    for k in ("t", "md", "p9"): mark_best(rows, k)
    ti = lb("Identity", "TRE_mean_mm")
    b = [f"Unregistered & {ms(ti)} & {lb('Identity', 'TRE_median_mm').mean():.2f} & {lb('Identity', 'TRE_p90_mm').mean():.2f} & -- & -- & -- & --", r"\midrule"] + [f"{r['n']} & {r['c']['t']} & {r['c']['md']} & {r['c']['p9']} & {r['st']} & {r['nd']}" for r in rows]
    table("S_l250", r"Lung250M-4B (Falta et al., NeurIPS 2023), the $" + str(len(cb_)) + r"$ public validation pairs with manual landmarks that do not overlap our development data ($" + f"{num['l250']['landmarks']:,}".replace(",", "{,}") + r"$ landmarks; TCIA-Ventilation \texttt{094}, \texttt{097} and NLST \texttt{114}--\texttt{123}). "
          r"Mean landmark TRE in mm, mean${\pm}$SD over pairs. No parameter was changed; every method received the same images and automatic masks, prepared as for Lung-DIR-QA. Wins and exact two-sided Wilcoxon $p$ over pairs; $p_\mathrm{Holm}$ over the baselines.",
          "tab:s_l250", "lccccccc", r"Method & TRE$\downarrow$ & Median$\downarrow$ & 90th pct.$\downarrow$ & Our wins & $p$ & $p_\mathrm{Holm}$ & \%NDV$\downarrow$", b,
          r"The ten NLST pairs come from the same trial as the NLST evaluation of the main paper; their manual landmarks are independent of the automatic keypoints used there.", star=False)
else:
    print("Lung250M table: waiting,", len(LB), "pairs")
# ------------------------------------------------------------------ S: ThoraxCBCT cross-validation
CV = {}
for f in ("ours", "free", "gdir", "ug", "nets"):
    for t_, d in (rd(RO / f"cbct_cv_{f}.json") or {}).items():
        fo, u = t_.split("|"); CV.setdefault(fo, {}).setdefault(u, {}).update(d)
ADOPT_CV = ADOPT and all(f"{fo}|{u}" in PW for fo in ("B", "C") for u in CV.get(fo, {}))
if ADOPT_CV:
    for fo in ("B", "C"):
        for u in CV[fo]: CV[fo][u]["BioSlide_firstversion"] = CV[fo][u]["BioSlide"]; CV[fo][u]["BioSlide"] = _adopt(PW[f"{fo}|{u}"])
elif ADOPT:
    print("CBCT cross-validation: adopted configuration missing for folds B/C")
BC = {**CV.get("B", {}), **CV.get("C", {})}
if len(BC) == 16 and all("BioSlide" in d for d in BC.values()):
    pats = sorted({u.split("_")[1] for u in BC}); ms_ = [m for m in ("convexAdam_raw", "convexAdam_lung", "GaussianDIR", "uniGradICON_noIO", "multiGradICON_noIO", "uniGradICON_IO50", "multiGradICON_IO50", "VoxelMorph", "LapIRN", "TransMorph", "CorrMLP", "BioSlide_noprior", "BioSlide_firstversion") if all(m in d for d in BC.values())]
    pm = lambda m: np.array([np.mean([BC[u][m]["TRE_mean_mm"] for u in BC if u.split("_")[1] == p_]) for p_ in pats])
    o = pm("BioSlide"); P = {m: float(wilcoxon(pm(m) - o, method="exact").pvalue) for m in ms_}; H = holm({m: x for m, x in P.items() if m not in ("BioSlide_noprior", "BioSlide_firstversion")})
    rep = CV.get("A*", {}); ra = np.mean([d["BioSlide"]["TRE_mean_mm"] for d in rep.values()]) if len(rep) == 6 else None
    num["cbct_cv"] = {"patients": len(pats), "pairs": len(BC), "ours": o.mean(), "ours_sd": o.std(ddof=1), "unreg": pm("Identity").mean(), "p": P, "holm": H, "repeat_A": ra, **{f"m_{m}": pm(m).mean() for m in ms_}, "wins": {m: int((pm(m) > o).sum()) for m in ms_}}
    NN = {"convexAdam_raw": "convexAdam, no masks", "convexAdam_lung": "convexAdam, lung masks", "BioSlide_noprior": "BioSlide-4DGS, first version without prior", "BioSlide_firstversion": "BioSlide-4DGS, first version (Gaussian refinement)"}
    b = [f"Unregistered & {ms(pm('Identity'))} & {(pm('Identity') > o).sum()}/{len(pats)} & -- & --", r"\midrule"]
    for m in sorted(ms_, key=lambda m: pm(m).mean()):
        b.append(f"{NN.get(m, nm(m, False))}{IN if m.startswith('multi') else ''} & {ms(pm(m))} & {(pm(m) > o).sum()}/{len(pats)} & {pv(P[m])} & {pv(H[m]) if m in H else '--'}")
    b.append(f"\\textbf{{BioSlide-4DGS (ours)}} & {bold(ms(o))} & \\multicolumn{{3}}{{c}}{{\\emph{{comparator}}}}")
    num["cbct_cv"]["adopted"] = bool(ADOPT_CV)
    if ADOPT_CV:
        fv = pm("BioSlide_firstversion"); num["cbct_cv"]["firstversion"] = dict(mean=fv.mean(), wins=int((fv > o).sum()), hl=hl(fv - o), p=P["BioSlide_firstversion"])
        cm = pm("CorrMLP"); num["cbct_cv"]["corrmlp"] = dict(mean=cm.mean(), wins=int((cm > o).sum()), hl=hl(cm - o), p=P["CorrMLP"], holm=H["CorrMLP"])
        num["cbct_cv"]["ours_p90"] = float(np.mean([BC[u]["BioSlide"]["TRE_p90_mm"] for u in BC])); num["cbct_cv"]["corrmlp_p90"] = float(np.mean([BC[u]["CorrMLP"]["TRE_p90_mm"] for u in BC]))
        num["cbct_cv"]["ndv_body_max"] = max(BC[u]["BioSlide"]["NDV_pct"] for u in BC); num["cbct_cv"]["ndv_all_max"] = max(BC[u]["BioSlide"]["NDV_all_pct"] for u in BC)
        num["cbct_cv"]["corrmlp_ndv_max"] = max(BC[u]["CorrMLP"]["NDV_pct"] for u in BC)
    table("S_cbct_cv", r"ThoraxCBCT, cross-validation over the remaining patients with public keypoints. The prior of BioSlide-4DGS was trained again for each fold, on the eight patients outside the fold, with the recipe and seed of the main experiment"
          + (r". \emph{Ours}: the adopted configuration (prior and folding correction), chosen on the main split before these folds were run with it; the first version, with Gaussian refinement, is listed for comparison and is not part of the Holm family" if ADOPT_CV else "")
          + (f" (repeated on the original split: ${ra:.2f}$~mm against $9.45$~mm)" if ra else "") + r". Mean keypoint TRE in mm over the " + str(len(pats)) + r" patients of the two folds ($" + str(len(BC)) + r"$ pairs); $p$, exact two-sided Wilcoxon over patient means; $p_\mathrm{Holm}$ over the published baselines.",
          "tab:s_cbct_cv", "lcccc", r"Method & TRE (mm)$\downarrow$ & Our wins & $p$ & $p_\mathrm{Holm}$", b, IN + r"The multiGradICON training corpus contains ThoraxCBCT training scans. With eight patients, $p$ cannot fall below $0.008$ and $p_\mathrm{Holm}$ not below $" + f"{2 / 2 ** len(pats) * len(H):.3f}" + r"$.", star=False)
else:
    print("CBCT cross-validation table: waiting,", len(BC), "pairs")
# ------------------------------------------------------------------ S: CBCT settings compared in the revision (six pairs of the main split only)
DV, PB, PA = rd(RO / "cbct_devscan_A.json"), rd(RO / "cbct_planB.json"), rd(RO / "cbct_prealign_test.json")
if DV and DV.get("rank") and PB:
    pp = sorted(DV["per_pair"]); dv = lambda n, k: np.array([DV["per_pair"][u][n][k] for u in pp], float)
    NMD = {"A0_full": r"First version: prior, Gaussian refinement, correction", "A1_mind0": r"\quad refinement without MIND-SSC term", "A2_tether2x": r"\quad refinement, twice the tether to the prior",
           "A3_mind0_tether2x": r"\quad both changes", "A4_prior_polish": r"Prior and folding correction (\textbf{adopted})"}
    b = [f"{NMD[n]} & {ms(dv(n, 'TRE_mean_mm'))} & {dv(n, 'TRE_p90_mm').mean():.2f} & {ndv(dv(n, 'NDV_pct'))} & {dv(n, 'SDlogJ').mean():.3f}" for n in NMD]
    pb = lambda n, k: np.array([PB[f"A|{u}"][n][k] for u in pp], float)
    b += [r"\midrule", r"\multicolumn{5}{l}{\emph{Prior trained again (adopted setting after it)}} \\[-1pt]",
          f"\\quad same recipe & {ms(pb('ctrl+A4_prior_polish', 'TRE_mean_mm'))} & {pb('ctrl+A4_prior_polish', 'TRE_p90_mm').mean():.2f} & {ndv(pb('ctrl+A4_prior_polish', 'NDV_pct'))} & {pb('ctrl+A4_prior_polish', 'SDlogJ').mean():.3f}",
          f"\\quad relative craniocaudal shift $\\pm15$ instead of $\\pm7.2$~mm & {ms(pb('wide+A4_prior_polish', 'TRE_mean_mm'))} & {pb('wide+A4_prior_polish', 'TRE_p90_mm').mean():.2f} & {ndv(pb('wide+A4_prior_polish', 'NDV_pct'))} & {pb('wide+A4_prior_polish', 'SDlogJ').mean():.3f}"]
    num["cbct_dev"] = {n: dict(t=dv(n, "TRE_mean_mm").mean(), ndv=dv(n, "NDV_pct").max()) for n in NMD}
    num["cbct_dev"]["ctrl"] = pb("ctrl+A4_prior_polish", "TRE_mean_mm").mean(); num["cbct_dev"]["wide"] = pb("wide+A4_prior_polish", "TRE_mean_mm").mean()
    num["cbct_dev"]["wide_ndv"] = pb("wide+A4_prior_polish", "NDV_pct").max()
    if PA:
        ti, tt = np.array([PA[u]["TRE_identity_mm"] for u in pp]), np.array([PA[u]["TRE_translation_mm"] for u in pp])
        num["cbct_dev"]["prealign"] = dict(identity=ti.mean(), translation=tt.mean(), worse=int((tt > ti).sum()))
        b += [r"\midrule", f"Rigid translation on bone, no deformation & {ms(tt)} & -- & -- & --", f"Unregistered & {ms(ti)} & -- & -- & --"]
    table("S_cbct_dev", r"ThoraxCBCT, settings compared in the revision on the six pairs of the main split (mean keypoint TRE in mm, mean${\pm}$SD over pairs; \%NDV, largest value in the body). "
          r"Rule fixed before the runs: lowest mean TRE among the settings without folded voxels in the body. The adopted setting was then run once on the cross-validation folds. The correction acts on the body in this table and on the whole image in the final setting (mean TRE $+0.0001$~mm).",
          "tab:s_cbct_dev", "lcccc", r"Setting & TRE (mm)$\downarrow$ & 90th pct.$\downarrow$ & \%NDV$\downarrow$ & SDlogJ$\downarrow$", b, star=False)
# ------------------------------------------------------------------ S: seed variability, whole-image folding, run time (protocol of 2026-12-27)
SD_ = {k: rd(RO / f"seeds_{k}.json") for k in ("lungct", "nlst", "ldq", "cbct")}
NS = rd(RO / "seeds_cbct_newcfg.json")
if ADOPT and NS: SD_["cbct"] = {u[2:]: v for u, v in NS.items() if u.startswith("A|")}     # adopted configuration, no random step
SPEC = [("lungct", "LungCT", 3, [("TRE_lm_mm", "landmarks"), ("TRE_kp_mm", "keypoints")]), ("nlst", "NLST", 10, [("TRE_kp_mm", "keypoints")]),
        ("ldq", "Lung-DIR-QA", 30, [("TRE_mean_mm", "landmarks")]), ("cbct", "ThoraxCBCT", 6, [("TRE_mean_mm", "keypoints")])]
b, num["seeds"] = [], {}
for k, lab, n_, mets in SPEC:
    d = SD_[k]
    if not d:
        continue
    seeds = sorted({int(u.split("|s")[1]) for u in d}); cs = sorted({u.split("|")[0] for u in d})
    if len(cs) != n_ or any(f"{c}|s{s_}" not in d for c in cs for s_ in seeds) or len(seeds) < 5:
        print("seed table: waiting for", k, len(d), "runs"); continue
    for mk, ml in mets:
        M = np.array([[d[f"{c}|s{s_}"][mk] for s_ in seeds] for c in cs], float)       # cases x seeds
        dm = M.mean(0); i42 = seeds.index(42)
        r = dict(seeds=seeds, s42=float(dm[i42]), mean=float(dm.mean()), sd=float(dm.std(ddof=1)), lo=float(dm.min()), hi=float(dm.max()), case_sd=float(M.std(1, ddof=1).mean()), case_sd_max=float(M.std(1, ddof=1).max()))
        num["seeds"][f"{k}_{mk}"] = r
        b.append(f"{lab} ({n_}) & {ml} & {r['s42']:.2f} & {r['mean']:.2f} & {r['sd']:.3f} & {r['lo']:.2f}--{r['hi']:.2f} & {r['case_sd']:.3f}")
    g = lambda q: np.array([x[q] for x in d.values() if q in x], float)
    num["seeds"][f"{k}_reg"] = dict(ndv_lung_max=float(g("NDV_pct").max()), ndv_body_max=float(g("NDV_body_pct").max()), ndv_all_max=float(g("NDV_all_pct").max()), ndv_all_mean=float(g("NDV_all_pct").mean()),
                                    minj_all=float(g("min_detJ_all").min()), minj_body=float(g("min_detJ_body").min()), rt_med=float(np.median(g("runtime_s"))) if len(g("runtime_s")) else None,
                                    vram_max=float(g("peak_vram_GB").max()) if len(g("peak_vram_GB")) else None, runs=len(d))
    if k == "cbct" and ADOPT and len(PW) == 22:
        w_ = lambda q: np.array([x[q] for x in PW.values()], float)
        num["seeds"]["cbct_reg"].update(ndv_lung_max=float(w_("NDV_body_pct").max()), ndv_body_max=float(w_("NDV_body_pct").max()), ndv_all_max=float(w_("NDV_all_pct").max()), ndv_all_mean=float(w_("NDV_all_pct").mean()),
                                        minj_all=float(w_("min_detJ_all").min()), minj_body=float(w_("min_detJ_body").min()), rt_med=float(np.median(w_("runtime_s"))), runs=len(PW), pairs22=True)
if b:
    table("S_seeds", r"Variability of BioSlide-4DGS over five seeds of the solver (42, the seed of the paper, and 1--4); all other settings, masks and, for ThoraxCBCT, the weights of the prior unchanged. "
          + (r"The adopted ThoraxCBCT configuration (prior and folding correction) has no random step, and the five seeds gave the same result. " if ADOPT and NS else "")
          + r"Dataset mean of the TRE (mm) for seed 42 and over the five seeds; SD and range of the dataset mean over seeds; mean over cases of the SD over seeds.",
          "tab:s_seeds", "llccccc", r"Dataset (pairs) & TRE of & Seed 42 & Mean of 5 & SD over seeds & Range & Per-case SD", b, star=False)
    b2 = []
    for k, lab, n_, _ in SPEC:
        r = num["seeds"].get(f"{k}_reg")
        if r:
            b2.append(f"{lab} & {ndv([r['ndv_lung_max']])} & {ndv([r['ndv_body_max']])} & {ndv([r['ndv_all_max']])} & ${r['minj_body']:.3f}$ & ${r['minj_all']:.3f}$ & " + (f"{r['rt_med']:.0f} & {r['vram_max']:.1f}" if r["rt_med"] is not None else "-- & --"))
    table("S_fold_whole", r"Folding of BioSlide-4DGS outside the evaluated region, over all seed runs (largest \%NDV per run and smallest $J_\mathrm{FD}$). \emph{Evaluated}, lung (CT) or body (CBCT) as in the main tables; \emph{body}, automatic body mask; \emph{image}, every voxel of the image grid. Run time and peak memory are the median and the largest value over runs; the CT seed runs used the memory-saving mode (Section~\ref{sec:s_time_sec}), which performs the same operations as the fast mode but takes longer,"
          + (r" ThoraxCBCT: adopted configuration, seed 42, all $22$ pairs of the main split and the cross-validation (it has no random step);" if ADOPT and len(PW) == 22 else "") + r" on an A100 (40~GB) that was shared with one job of another project, so the times are not comparable with Table~\ref{tab:s_time}.",
          "tab:s_fold_whole", "lccccccc", r"Dataset & \%NDV evaluated & \%NDV body & \%NDV image & min$\,J$ body & min$\,J$ image & Time (s) & Memory (GB)", b2, star=False)
# ------------------------------------------------------------------ S: Lung-DIR-QA by region (lower third of the lung = near the diaphragm)
RG = rd(RO / "ldq_region_diaphragm.json")
if RG and len(RG["per_case"]) == 30:
    cr = sorted(RG["per_case"]); rm = [m for m in RG["methods"] if all(m in RG["per_case"][c] for c in cr)]
    rq = lambda m, k: np.array([RG["per_case"][c][m][k] for c in cr], float)
    od, ou = rq("BioSlide", "diaphragm_mm"), rq("BioSlide", "upper_mm")
    RB = [m for m in ("convexAdam_raw", "convexAdam_mask", "GaussianDIR", "uniGradICON_noIO", "multiGradICON_noIO", "uniGradICON_IO50", "multiGradICON_IO50", *ELX) if m in rm]
    Pd = {m: float(wilcoxon(rq(m, "diaphragm_mm") - od).pvalue) for m in RB}; Hd = holm(Pd)
    num["ldq_region"] = dict(n_lower=int(sum(RG["per_case"][c]["n_lower"] for c in cr)), n_upper=int(sum(RG["per_case"][c]["n_upper"] for c in cr)), ours_d=od.mean(), ours_u=ou.mean(),
                             **{f"{m}_d": rq(m, "diaphragm_mm").mean() for m in rm}, **{f"{m}_u": rq(m, "upper_mm").mean() for m in rm},
                             p=Pd, holm=Hd, wins={m: int((rq(m, "diaphragm_mm") > od).sum()) for m in RB}, hl={m: hl(rq(m, "diaphragm_mm") - od) for m in RB})
    LQN2 = {"convexAdam_raw": "convexAdam, no masks", "convexAdam_mask": "convexAdam, same masks", "Elastix_raw": "Elastix B-spline, no mask", "Elastix_mask": "Elastix B-spline, fixed lung mask"}
    b = [f"Unregistered & {rq('Identity', 'diaphragm_mm').mean():.2f} & {rq('Identity', 'upper_mm').mean():.2f} & -- & -- & -- & --", r"\midrule"]
    rows = []
    for m in sorted(RB, key=lambda m: rq(m, "diaphragm_mm").mean()):
        d_ = rq(m, "diaphragm_mm") - od
        rows.append(dict(v=dict(d=rq(m, "diaphragm_mm").mean(), u=rq(m, "upper_mm").mean()), c=dict(d=f"{rq(m, 'diaphragm_mm').mean():.2f}", u=f"{rq(m, 'upper_mm').mean():.2f}"),
                         s=f"{LQN2.get(m, nm(m, False))}", t=f"${hl(d_):+.2f}$ & {int((d_ > 0).sum())}/30 & {pv(Pd[m])} & {pv(Hd[m])}"))
    rows.append(dict(v=dict(d=od.mean(), u=ou.mean()), c=dict(d=f"{od.mean():.2f}", u=f"{ou.mean():.2f}"), s=r"\textbf{BioSlide-4DGS (ours)}", t=r"\multicolumn{4}{c}{\emph{comparator}}"))
    for k in ("d", "u"): mark_best(rows, k)
    b += [f"{r['s']} & {r['c']['d']} & {r['c']['u']} & {r['t']}" for r in rows]
    if "BioSlide_nogate" in rm:
        g_ = rq("BioSlide_nogate", "diaphragm_mm") - od; pg_ = float(wilcoxon(g_).pvalue)
        num["ldq_region"]["nogate"] = dict(d=rq("BioSlide_nogate", "diaphragm_mm").mean(), u=rq("BioSlide_nogate", "upper_mm").mean(), p=pg_, wins=int((g_ > 0).sum()), hl=hl(g_))
        b += [r"\midrule", f"\\quad without pleural gate & {rq('BioSlide_nogate', 'diaphragm_mm').mean():.2f} & {rq('BioSlide_nogate', 'upper_mm').mean():.2f} & ${hl(g_):+.2f}$ & {int((g_ > 0).sum())}/30 & {pv(pg_)} & --"]
    table("S_ldq_region", r"Lung-DIR-QA by region (mean landmark error in mm, mean over the $30$ pairs). \emph{Lower third}: landmarks in the lower third of the head--foot extent of the fixed lung mask, near the diaphragm ($" + f"{num['ldq_region']['n_lower']:,}".replace(",", "{,}") + r"$ landmarks); \emph{upper}: the other $" + f"{num['ldq_region']['n_upper']:,}".replace(",", "{,}") + r"$. "
          r"The boundary was fixed before the analysis. HL, Hodges--Lehmann median of baseline minus ours in the lower third; wins and two-sided Wilcoxon $p$ over pairs for the lower third; $p_\mathrm{Holm}$ over the baselines of the Lung-DIR-QA table of the main paper.",
          "tab:s_ldq_region", "lcccccc", r"Method & Lower third$\downarrow$ & Upper$\downarrow$ & HL (mm) & Our wins & $p$ & $p_\mathrm{Holm}$", b, r"The last row, without the pleural gate, is compared with the full method and is not part of the Holm family.", star=False)
else:
    print("region table: waiting for ldq_region_diaphragm.json")
json.dump(num, open(OUT / "numbers.json", "w"), indent=1, default=float)
