#!/usr/bin/env python3
"""Render Q1 evidence tables. No statistical model is fitted in this script.

Run after run_q1.py writes tables/.
Exports PNG at 300 dpi, editable-text SVG, and vector PDF. Original observations,
missingness, and interval definitions remain visible. Units are intentionally
labelled "recorded units" until verified from source documentation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image

BASE = Path(__file__).resolve().parent
FEATURES = ["Duration", "F01", "Fpeak", "Q25", "Q50", "Q75"]
ALL_FEATURES = ["Duration", "F01", "F02", "Fpeak", "Q25", "Q50", "Q75", "PulseRate"]
GROUPS = ["flat", "mod", "tv"]
COLORS = {"flat": "#0072B2", "mod": "#D55E00", "tv": "#009E73"}
MARKERS = {"flat": "o", "mod": "s", "tv": "^"}
MODEL_LABELS = {"dummy": "Dummy", "logistic": "Logistic", "lda": "Shrinkage LDA", "forest": "Random forest", "nested_selected": "Nested selection"}
MODELS = list(MODEL_LABELS)
SEED = 20261128
MANIFEST: list[dict] = []


def source_record(path: Path) -> dict:
    return {"path": str(path.relative_to(BASE)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def read_table(name: str) -> pd.DataFrame:
    return pd.read_csv(BASE / "tables" / name)


def style_axis(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(axis=grid, color="#E5E7EB", linewidth=.6, zorder=0)
    ax.set_axisbelow(True)


def footer(fig, text: str):
    fig.text(.02, .012, text, fontsize=8, va="bottom", color="#333333", linespacing=1.4)


def export(fig, stem, *, sources, meaning, caption, transformations, uncertainty, alt_text):
    outdir = BASE / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in ("png", "svg", "pdf"):
        target = outdir / f"{stem}.{fmt}"
        fig.savefig(target, dpi=300, facecolor="white", transparent=False)
        paths.append(str(target.relative_to(BASE)))
    pixels = None
    with Image.open(outdir / f"{stem}.png") as im:
        pixels = {"width": im.width, "height": im.height, "dpi": list(im.info.get("dpi", []))}
    MANIFEST.append({
        "id": stem, "files": paths, "sources": [source_record((BASE / "tables" / x).resolve()) for x in sources],
        "meaning": meaning, "caption": caption, "transformations": transformations,
        "uncertainty": uncertainty, "alt_text": alt_text,
        "size_inches": list(map(float, fig.get_size_inches())), "raster": pixels,
        "units": "recorded units unless dimensionless; physical units not inferred",
        "font": "DejaVu Sans; PDF Type 42; SVG text retained and depends on installed font",
    })
    plt.close(fig)


def distributions():
    data = read_table("data01_trace.csv")
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 7.8))
    fig.subplots_adjust(left=.075, right=.98, bottom=.14, top=.89, wspace=.32, hspace=.42)
    rng = np.random.default_rng(SEED)
    for index, (ax, feature) in enumerate(zip(axes.flat, FEATURES)):
        vals = [pd.to_numeric(data.loc[data.CallType.eq(g), feature], errors="coerce").dropna().to_numpy() for g in GROUPS]
        bp = ax.boxplot(vals, positions=np.arange(3), widths=.48, patch_artist=True,
                        showfliers=False, medianprops={"color": "#111111", "linewidth": 1.6},
                        boxprops={"linewidth": 1}, whiskerprops={"linewidth": 1}, capprops={"linewidth": 1})
        for pos, (g, v, box) in enumerate(zip(GROUPS, vals, bp["boxes"])):
            box.set_facecolor(COLORS[g]); box.set_alpha(.19); box.set_edgecolor(COLORS[g])
            ax.scatter(pos + rng.uniform(-.16, .16, len(v)), v, s=17, marker=MARKERS[g],
                       c=COLORS[g], edgecolors="white", linewidths=.25, alpha=.8, zorder=3)
        ax.set_xticks(np.arange(3), [f"{g}\n(n={len(v)})" for g, v in zip(GROUPS, vals)])
        ax.set_ylabel("Recorded units")
        ax.set_title(f"{chr(65+index)}  {feature}", loc="left", fontweight="bold")
        style_axis(ax)
    fig.suptitle("Acoustic features by call type", x=.075, ha="left", fontsize=16, fontweight="bold")
    footer(fig, "Each marker is one recorded call. Boxes: median and interquartile range; whiskers: 1.5 × IQR.\nAll observations are shown. Feature axes have separate scales; physical units remain unverified.")
    export(fig, "q1_01_feature_distributions", sources=["data01_trace.csv"],
           meaning="Observed distributions of the six complete classification features.",
           caption="Six acoustic features shown for flat, mod and tv calls with unaltered raw observations and conventional boxplots.",
           transformations=["CallType groups ordered flat/mod/tv", f"Horizontal jitter only; seed {SEED}", "Boxplot fliers disabled because every observation is separately plotted"],
           uncertainty="Boxes describe sample spread, not inferential intervals.",
           alt_text="Six panels compare Duration, F01, Fpeak, Q25, Q50 and Q75 across three call types, with individual calls and boxplots.")


def missingness():
    data = read_table("data01_trace.csv")
    data["_group"] = pd.Categorical(data.CallType, GROUPS, ordered=True)
    data = data.sort_values(["_group", "row_id"], kind="stable")
    missing = data[ALL_FEATURES].isna().to_numpy()
    fig, (ax, rates_ax) = plt.subplots(1, 2, figsize=(11.6, 6.6), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=.10, right=.96, bottom=.15, top=.86, wspace=.35)
    cmap = ListedColormap(["#E8EDF2", "#252525"])
    ax.imshow(missing, aspect="auto", interpolation="nearest", cmap=cmap, norm=BoundaryNorm([-.5,.5,1.5], 2))
    ax.set_xticks(range(len(ALL_FEATURES)), ALL_FEATURES, rotation=40, ha="right")
    boundaries = np.cumsum([sum(data.CallType.eq(g)) for g in GROUPS])
    starts = np.r_[0, boundaries[:-1]]
    ax.set_yticks([(a+b-1)/2 for a,b in zip(starts,boundaries)], [f"{g}\n(n={b-a})" for g,a,b in zip(GROUPS,starts,boundaries)])
    for boundary in boundaries[:-1]: ax.axhline(boundary-.5, c="white", lw=2)
    ax.set_title("A  Missingness by recorded call", loc="left", fontweight="bold")
    ax.set_ylabel("Calls grouped by CallType; source order within group")
    fig.legend(handles=[Patch(facecolor="#E8EDF2", edgecolor="#555555", label="Observed"), Patch(facecolor="#252525", label="Missing")], loc="upper left", bbox_to_anchor=(.10,.935), ncol=2, frameon=False, fontsize=9)
    x = np.arange(3)
    for idx, (feature, marker, color) in enumerate([("F02","D","#6E40AA"),("PulseRate","X","#6B4F00")]):
        rates = [data.loc[data.CallType.eq(g), feature].isna().mean() for g in GROUPS]
        displaced_x = x + (-.055 if idx == 0 else .055)
        rates_ax.plot(displaced_x, rates, linestyle="none", marker=marker, color=color, markersize=8, label=feature)
        for j, (g,r) in enumerate(zip(GROUPS,rates)):
            n = int(sum(data.CallType.eq(g)))
            count = int(data.loc[data.CallType.eq(g), feature].isna().sum())
            rates_ax.annotate(f"{count}/{n}", (displaced_x[j],r), xytext=(0, (11 if idx == 0 else -18)), textcoords="offset points", ha="center", fontsize=8, color=color)
    rates_ax.set(xticks=x, xticklabels=GROUPS, ylim=(-.13,1.15), xlim=(-.4,2.4), ylabel="Missing fraction")
    rates_ax.yaxis.set_major_formatter(PercentFormatter(1))
    rates_ax.set_yticks([0,.25,.5,.75,1])
    rates_ax.legend(frameon=False, loc="upper right")
    rates_ax.set_title("B  Incomplete features", loc="left", fontweight="bold")
    style_axis(rates_ax)
    fig.suptitle("Missing observations are concentrated in two features", x=.10, ha="left", fontsize=15, fontweight="bold")
    footer(fig, "Missing values remain missing and are never shown as zero. Fractions are missing calls / recorded calls within each CallType.\nF02 and PulseRate are excluded from the primary six-feature classifier; the matrix includes all eight features.")
    export(fig, "q1_02_missingness", sources=["data01_trace.csv"], meaning="Explicit observed/missing indicator for every call and feature, with group missing fractions.",
           caption="Missingness matrix ordered by call type and source row; the right panel gives missing counts and denominators for F02 and PulseRate.",
           transformations=["Rows grouped by CallType, retaining ascending row_id within group", "Missingness encoded by pandas isna; no imputation", "Missing fraction = missing records / all records per type"],
           uncertainty="Descriptive missing fractions; no confidence intervals.", alt_text="Missingness matrix for eight features, with group-specific missing fractions for F02 and PulseRate.")


def effects():
    data = read_table("mann_whitney.csv")
    expected = len(FEATURES) * 3
    if len(data) != expected: raise ValueError(f"Expected {expected} pairwise effect rows, found {len(data)}")
    pairs = [("flat","mod"),("flat","tv"),("mod","tv")]
    rows = []
    for feature in FEATURES:
        for a,b in pairs:
            row = data.loc[(data.feature.eq(feature)) & data.group_a.eq(a) & data.group_b.eq(b)]
            if len(row) != 1: raise ValueError(f"Missing or ambiguous effect {feature}: {a}/{b}")
            rows.append(row.iloc[0])
    fig, ax = plt.subplots(figsize=(11.6, 8.3))
    fig.subplots_adjust(left=.26, right=.80, bottom=.16, top=.87)
    labels = []
    for i,row in enumerate(rows):
        lo,hi,v = float(row.delta_ci_low),float(row.delta_ci_high),float(row.cliff_delta)
        color = ["#0072B2","#D55E00","#009E73"][i % 3]
        ax.hlines(i,lo,hi,color=color,lw=1.6)
        ax.plot(v,i,marker=["o","s","^"][i%3],color=color,ms=6)
        labels.append(f"{row.feature}   {row.group_a} − {row.group_b}")
        p = float(row.p_holm)
        p_label = f"{p:.3f}" if p >= .001 else "<0.001"
        ax.text(1.06,i,p_label, transform=ax.get_yaxis_transform(),va="center",fontsize=9)
    for boundary in np.arange(2.5,len(rows)-1,3): ax.axhline(boundary,c="#DDDDDD",lw=.7)
    ax.axvline(0,c="#555555",lw=1,ls="--")
    ax.set(yticks=np.arange(len(rows)),yticklabels=labels,xlim=(-1.05,1.05),ylim=(len(rows)-.3,-.8),xlabel="Cliff's δ (group A − group B)")
    ax.text(1.06,1.025,"Holm p",transform=ax.transAxes,fontweight="bold",fontsize=10)
    ax.text(.0,-.11,"Group B tends higher",transform=ax.transAxes,ha="left",fontsize=9)
    ax.text(1.,-.11,"Group A tends higher",transform=ax.transAxes,ha="right",fontsize=9)
    style_axis(ax, "x")
    fig.suptitle("Pairwise rank effects and uncertainty",x=.08,ha="left",fontsize=16,fontweight="bold")
    footer(fig, "Points: Cliff's δ = P(A > B) − P(A < B); lines: 95% date-cluster bootstrap percentile intervals (B = 2,000).\nHolm p values adjust the 18 pairwise Mann–Whitney tests; intervals are not simultaneous. Calls may share unobserved individuals.")
    export(fig, "q1_03_pairwise_effects", sources=["mann_whitney.csv"], meaning="Signed pairwise rank effects for all six complete features, with uncertainty and multiplicity-adjusted tests.",
           caption="Eighteen Cliff delta estimates and 95% confidence intervals. Positive values indicate a tendency for group A to exceed group B. Holm adjusted p values cover all 18 pairwise tests.",
           transformations=["Rows ordered by feature then flat-mod/flat-tv/mod-tv", "No threshold filtering of effects or p values"],
           uncertainty="95% date-cluster bootstrap percentile confidence intervals (2,000 resamples); not simultaneous intervals. Holm adjusted p values are separate from confidence intervals.",
           alt_text="Forest plot showing every pairwise Cliff delta and confidence interval for six acoustic features, with the zero-effect line and adjusted p values.")


def classification():
    data = read_table("cv_repeated_ci.csv")
    pred = read_table("oof_predictions.csv")
    selected = pred.loc[pred.model.eq("nested_selected") & pred["repeat"].eq(0)]
    if len(selected) != 108 or selected.row_id.nunique() != 108:
        raise ValueError("Confusion matrix requires exactly 108 distinct repeat-0 nested-selection OOF predictions")
    metrics = [("macro_f1", "Macro-F1", "o", "#0072B2"), ("balanced_accuracy", "Balanced accuracy", "s", "#D55E00"), ("accuracy", "Accuracy", "^", "#009E73")]
    aliases = {"macro_f1": ["macro_f1","f1_macro","macro-F1"], "balanced_accuracy": ["balanced_accuracy","balanced_acc","balacc"], "accuracy": ["accuracy"]}
    fig, (ax, cm_ax) = plt.subplots(1, 2, figsize=(12.2, 6.5), gridspec_kw={"width_ratios":[1.5,1]})
    fig.subplots_adjust(left=.15,right=.95,bottom=.28,top=.84,wspace=.38)
    present = [m for m in MODELS if m in set(data.model)]
    for metric, label, marker, color in metrics:
        offset = {"macro_f1":-.19,"balanced_accuracy":0,"accuracy":.19}[metric]
        subset = data.loc[data.metric.isin(aliases[metric])].set_index("model")
        for i,model in enumerate(present):
            if model not in subset.index: raise ValueError(f"Missing classification metric {model}/{metric}")
            row = subset.loc[model]
            y=i+offset
            ax.hlines(y,row.ci_low,row.ci_high,color=color,lw=1.4)
            ax.plot(row.value,y,marker=marker,color=color,ms=5,label=label if i == 0 else None)
    ax.set(yticks=range(len(present)),yticklabels=[MODEL_LABELS[m] for m in present],ylim=(len(present)-.5,-.5),xlim=(-.02,1.02),xlabel="Mean out-of-fold score over 3 repeats")
    ax.set_title("A  Mean over 3 date-grouped repeats",loc="left",fontweight="bold")
    ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(0,-.16),ncol=2,fontsize=8)
    style_axis(ax,"x")
    cm = pd.crosstab(selected["true"],selected.pred).reindex(index=GROUPS,columns=GROUPS,fill_value=0).to_numpy()
    cm_ax.imshow(cm,cmap="Blues",vmin=0,vmax=max(1,int(cm.max())),interpolation="nearest")
    for i in range(3):
        for j in range(3): cm_ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=15,fontweight="bold",color="white" if cm[i,j] > cm.max()*.65 else "#111111")
    cm_ax.set(xticks=range(3),xticklabels=GROUPS,yticks=range(3),yticklabels=GROUPS,xlabel="Predicted CallType",ylabel="Observed CallType")
    cm_ax.set_title("B  Nested selection: repeat 0 (n = 108)",loc="left",fontweight="bold")
    for spine in cm_ax.spines.values(): spine.set_visible(False)
    fig.suptitle("Repeated validation on held-out dates",x=.05,ha="left",fontsize=16,fontweight="bold")
    footer(fig, "Left: mean of 3 out-of-fold (OOF) scores; lines: 95% paired date-cluster bootstrap CI, conditional on fixed OOF predictions.\nEach bootstrap resamples the same dates across repeats, then averages repeat-specific scores; models are not refitted.\nRight: repeat 0 diagnostic matrix only (108 unique calls). Repeats are not independent samples; repeat SD is not plotted.")
    export(fig, "q1_04_classification", sources=["cv_repeated_ci.csv","oof_predictions.csv"],meaning="Three-repeat mean out-of-fold classifier performance with paired date-cluster intervals, beside a single-repeat diagnostic confusion matrix.",
           caption="Means of three date-grouped repeat-specific OOF scores and 95% paired date-cluster bootstrap intervals for candidate models, dummy baseline and nested selection. Each bootstrap uses the same sampled dates across all repeats and averages their scores. The nested-selection confusion matrix is a repeat-0 diagnostic only, containing 108 unique recorded calls.",
           transformations=["Read repeat-averaged metric values and paired date-cluster bootstrap limits directly from cv_repeated_ci.csv", "repeat_sd is descriptive and is not used as the plotted CI", "Confusion matrix uses only model=nested_selected and repeat=0", "Raw count matrix, no row normalization; no concatenation of repeats as independent records"],
           uncertainty="95% paired date-cluster bootstrap percentile intervals for the mean of 3 repeat-specific OOF metrics, conditional on fixed OOF predictions. The same resampled dates are applied to each repeat before averaging their metrics. Models are not refitted; training and tuning uncertainty is not covered. Repeat SD is not plotted and repeated CV predictions are not treated as independent observations.",
           alt_text="Comparison of three-repeat mean macro-F1, balanced accuracy and accuracy with paired date-cluster confidence intervals for five classification strategies, beside the repeat-0 nested-selection diagnostic confusion matrix for 108 unique calls.")


def importance():
    data = read_table("importance_summary.csv").sort_values("mean_drop",ascending=True)
    fig, ax = plt.subplots(figsize=(9.4, 5.5))
    fig.subplots_adjust(left=.17,right=.95,bottom=.22,top=.85)
    ax.axvline(0,c="#555555",lw=1,ls="--")
    for i,row in enumerate(data.itertuples(index=False)):
        ax.hlines(i,row.mean_drop-row.sd_drop,row.mean_drop+row.sd_drop,color="#0072B2",lw=1.5)
        ax.plot(row.mean_drop,i,marker="o",color="#0072B2",ms=7)
    ax.set(yticks=range(len(data)),yticklabels=data.feature,xlabel="Decrease in held-out macro-F1 after feature permutation",ylim=(-.6,len(data)-.4))
    ax.set_title("Permutation importance on held-out data",loc="left",fontsize=16,fontweight="bold",pad=20)
    style_axis(ax,"x")
    footer(fig, "Points: mean score decrease; lines: mean ± SD across 4 outer folds × 20 permutations (80 fold-permutation values).\nSD shows dispersion, not a confidence interval. Correlated features may share predictive information; importance is not causality.")
    export(fig, "q1_05_permutation_importance", sources=["importance_summary.csv"], meaning="Descriptive held-out score changes when individual features are permuted.",
           caption="Permutation importance measured as mean held-out macro-F1 drop. Error bars show mean plus or minus the supplied SD, not confidence intervals.",
           transformations=["Features sorted by ascending mean_drop", "Signed changes retained, including negative values"],
           uncertainty="Mean ± sd_drop across 80 values: 4 repeat-0 outer folds × 20 permutations per feature. Outer-fold macro-F1 drops receive equal weight. SD describes dispersion, not an inferential CI.",
           alt_text="Dot plot ranks six features by the decrease in held-out macro-F1 on permutation, with SD error bars and a zero line.")


def context():
    prop = read_table("context_propagation.csv")
    playback = read_table("context_playback.csv")
    metric_names = list(dict.fromkeys(prop.metric.astype(str)))
    nmetrics = len(metric_names)
    fig, axes = plt.subplots(1,nmetrics+1,figsize=(max(11.6,3.5*(nmetrics+1)),5.6),squeeze=False)
    axes = axes.ravel()
    fig.subplots_adjust(left=.065,right=.98,bottom=.26,top=.81,wspace=.38)
    for idx,metric in enumerate(metric_names):
        ax = axes[idx]
        subset = prop.loc[prop.metric.astype(str).eq(metric)]
        distance_numeric = pd.to_numeric(subset.distance,errors="coerce")
        numeric_distance = distance_numeric.notna().all()
        ds = sorted(subset.distance.unique(),key=lambda x: float(x) if numeric_distance else str(x))
        positions = {d: float(d) if numeric_distance else i for i,d in enumerate(ds)}
        for g in GROUPS:
            gd = subset.loc[subset.CallType.eq(g)].copy()
            if gd.empty: continue
            gd["_position"] = gd.distance.map(positions)
            gd = gd.sort_values("_position")
            x = gd._position.to_numpy()
            vals = gd["mean"].to_numpy(dtype=float)
            sd = gd.sd.to_numpy(dtype=float)
            ax.errorbar(x,vals,yerr=sd,fmt=MARKERS[g],ls="none",color=COLORS[g],capsize=2.5,ms=5,label=g)
        if numeric_distance and all(float(d) > 0 for d in ds):
            ax.set_xscale("log", base=2)
            distance_label = "Distance (recorded units; log2 scale)"
        else:
            distance_label = "Distance (recorded units)"
        ax.set(xticks=[positions[d] for d in ds],xticklabels=[str(d) for d in ds],xlabel=distance_label,ylabel="Correlation (dimensionless)",ylim=(-.03,1.03))
        ax.set_title(f"{chr(65+idx)}  {str(metric).replace('_',' ')}",loc="left",fontweight="bold",fontsize=10)
        ax.tick_params(axis="x",labelrotation=0)
        style_axis(ax)
        if idx == 0: ax.legend(frameon=False,ncol=3,loc="upper left",bbox_to_anchor=(0,1.19),fontsize=8)
    ax = axes[-1]
    for i,g in enumerate(GROUPS):
        row = playback.loc[playback.CallType.eq(g)]
        if len(row) != 1: raise ValueError(f"Playback summary ambiguous or absent for {g}")
        row = row.iloc[0]
        ax.plot(i,row.response_rate,marker=MARKERS[g],ms=9,color=COLORS[g])
        ax.annotate(f"{int(row.response_n)}/{int(row.n)}",(i,row.response_rate),xytext=(0,11),textcoords="offset points",ha="center",fontsize=9)
    ax.set(xticks=range(3),xticklabels=GROUPS,xlim=(-.4,2.4),ylim=(0,1.08),ylabel="Observed response fraction")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(f"{chr(65+nmetrics)}  Playback response",loc="left",fontweight="bold",fontsize=10)
    style_axis(ax)
    ns = prop.groupby("CallType")["n"].agg(["min","max"])
    ntext = "; ".join(f"{g}: n={int(ns.loc[g,'min'])}" + (f"–{int(ns.loc[g,'max'])}" if ns.loc[g,'min'] != ns.loc[g,'max'] else "") for g in GROUPS if g in ns.index)
    fig.suptitle("Unadjusted ecological context for the three call types",x=.05,ha="left",fontsize=15,fontweight="bold")
    footer(fig, f"Propagation: means ± SD at recorded distances ({ntext}; n is the number of valid source rows per point).\nPlayback: responses / recorded trials, without uncertainty intervals. These unadjusted comparisons do not establish a causal function.\nDistances use an explicit log2 axis (equal spacing means doubling); source values are unchanged. Points are not connected; physical units remain unverified.")
    export(fig, "q1_06_context", sources=["context_propagation.csv","context_playback.csv"],meaning="Descriptive propagation and playback summaries providing context rather than causal identification.",
           caption="Propagation correlations are unadjusted means plus or minus SD at each recorded distance, by call type. Playback response fractions give observed response counts and trial totals. These are ecological context for Q1 and do not estimate causal effects or adjusted performance.",
           transformations=["Propagation uses precomputed mean and SD without refitting", "Positive numeric distances use a labelled base-2 logarithmic axis; original values retained", "All propagation panels use a common correlation y-axis (-0.03 to 1.03)", "No line interpolation across distances", "Playback rates plotted directly from summary table"],
           uncertainty="Propagation error bars are sample SD, not CI. Playback response fraction shown without a confidence interval.",
           alt_text="Propagation correlation means with SD at recorded distances for each call type, beside playback response fractions labelled by response counts and trial totals. All comparisons are unadjusted.")


def binary_comparison():
    summary_path = BASE / "revision" / "binary_outputs" / "repeat_summary.csv"
    data = pd.read_csv(summary_path)
    trace = read_table("data01_trace.csv")
    tasks = [("flat_vs_rest", "flat vs rest"), ("mod_vs_rest", "mod vs rest"),
             ("tv_vs_rest", "tv vs rest"), ("mod_vs_tv", "mod vs tv")]
    models = ["dummy", "forest", "nested_selected"]
    metrics = [("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy")]
    fold_styles = [(4, "o", "#0072B2", -.14), (5, "s", "#D55E00", .14)]
    fig, axes = plt.subplots(2, 4, figsize=(15.6, 8.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.12, right=.98, bottom=.20, top=.82, wspace=.18, hspace=.46)
    for metric_index, (metric, metric_label) in enumerate(metrics):
        for task_index, (task, title) in enumerate(tasks):
            ax = axes[metric_index, task_index]
            n = int(trace.CallType.isin(["mod", "tv"]).sum()) if task == "mod_vs_tv" else len(trace)
            subset = data.loc[data.task.eq(task)]
            for folds, marker, color, offset in fold_styles:
                for model_index, model in enumerate(models):
                    selected = subset.loc[subset.outer_folds.eq(folds) & subset.model.eq(model)]
                    if len(selected) != 1:
                        raise ValueError(f"Expected one binary summary for {task}/{folds}/{model}, found {len(selected)}")
                    row = selected.iloc[0]
                    mean, sd = float(row[f"{metric}_mean"]), float(row[f"{metric}_std"])
                    ax.errorbar(mean, model_index + offset, xerr=sd, fmt=marker, color=color,
                                ms=5, capsize=2.5, elinewidth=1.3, linestyle="none")
            ax.set(yticks=range(len(models)), yticklabels=[MODEL_LABELS[m] for m in models],
                   xlim=(-.02,1.02), ylim=(2.5,-.5))
            ax.set_xticks([0,.25,.5,.75,1])
            if metric_index == 1: ax.set_xlabel("Mean out-of-fold score")
            if task_index == 0: ax.set_ylabel(metric_label, labelpad=11)
            letter = chr(65 + metric_index * 4 + task_index)
            ax.set_title(f"{letter}  {title} (n = {n})", loc="left", fontweight="bold", fontsize=10)
            style_axis(ax, "x")
    fig.suptitle("Exploratory binary classification checks", x=.045, ha="left", fontsize=17, fontweight="bold")
    fig.legend(handles=[Line2D([0],[0],color=color,marker=marker,linestyle="none",label=f"{folds} outer folds")
                        for folds, marker, color, _ in fold_styles],
               loc="upper left", bbox_to_anchor=(.12,.925), ncol=2, frameon=False, fontsize=10)
    footer(fig, "Points: mean of 3 date-grouped out-of-fold (OOF) scores, using the same six complete acoustic features as the primary analysis.\nLines: mean ± repeat SD (sample SD of 3 complete OOF scores), not a confidence interval. Each repeat reuses the same recorded calls.\nModels and fold counts are compared descriptively; these exploratory binary checks do not replace the primary three-class validation.")
    export(fig, "q1_07_binary_comparison", sources=["../revision/binary_outputs/repeat_summary.csv", "data01_trace.csv"],
           meaning="Exploratory comparison of dummy, forest and nested-selection classifiers across four binary tasks and 4/5-fold date-grouped validation.",
           caption="Three-repeat mean macro-F1 and balanced accuracy for flat-vs-rest, mod-vs-rest, tv-vs-rest and direct mod-vs-tv classification. The forest and nested-selection methods are displayed beside the dummy baseline for both 4 and 5 outer folds. Error bars show sample SD across the three complete OOF scores, not confidence intervals. Sample counts denote unique recorded calls, not repeated predictions.",
           transformations=["Read means and sample SD directly from repeat_summary.csv", "Plot predeclared dummy/forest/nested_selected methods for all four tasks and both fold counts", "Rows show macro-F1 and balanced accuracy; columns show tasks", "Unique-call denominators derived from data01_trace.csv; direct mod-vs-tv excludes flat calls", "No pooling of repeated predictions into independent observations"],
           uncertainty="Mean ± sample SD across 3 full date-grouped OOF repeats. SD measures split-to-split variability; it is not a confidence interval. Training folds and recorded calls overlap across repeats.",
           alt_text="Eight panels compare three-repeat mean macro-F1 and balanced accuracy for four exploratory binary call-type tasks. Each panel shows dummy, forest and nested selection with 4- and 5-fold results, and repeat-SD error bars. The last column is the direct mod-versus-tv comparison.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only",nargs="*",choices=["distributions","missingness","effects","classification","importance","context","binary_comparison"])
    args = parser.parse_args()
    rc = {"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":11,"axes.labelsize":10,
          "xtick.labelsize":9,"ytick.labelsize":9,"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none",
          "axes.linewidth":.7,"savefig.facecolor":"white","figure.facecolor":"white"}
    funcs = {"distributions":distributions,"missingness":missingness,"effects":effects,"classification":classification,"importance":importance,"context":context,"binary_comparison":binary_comparison}
    with plt.rc_context(rc):
        for name in (args.only if args.only else funcs): funcs[name]()
    path = BASE / "figures" / "figure_manifest.json"
    previous = []
    if args.only and path.exists(): previous = json.loads(path.read_text()).get("figures",[])
    ids = {entry["id"] for entry in MANIFEST}
    figures = sorted([x for x in previous if x["id"] not in ids] + MANIFEST,key=lambda x:x["id"])
    manifest = {"script":str(Path(__file__).resolve()),"audience":"APMCM Q1 manuscript and team review; general scientific figure defaults",
                "publisher_compliance":"No journal-specific compliance claim; competition figure sizes remain adjustable",
                "software":{"python":platform.python_version(),"matplotlib":matplotlib.__version__,"pandas":pd.__version__,"numpy":np.__version__},
                "global_rules":["Tables are read-only inputs", "No physical units inferred", "All figures are English", "All PNG exports use 300 dpi", "SVG retains editable text", "CallType uses redundant marker and color encoding"],
                "figures":figures}
    path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({"figure_count":len(figures),"manifest":str(path),"rendered":[x["id"] for x in MANIFEST]},indent=2))

if __name__ == "__main__":
    main()
