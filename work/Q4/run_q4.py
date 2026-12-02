#!/usr/bin/env python3
"""Q4 integration. Reads an explicit list of frozen inputs; performs no fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, softmax

SOURCE = Path(__file__).resolve().parent
PROJECT = SOURCE.parent.parent
WORK = SOURCE.parent
Q2 = WORK / "Q2"
Q3 = WORK / "Q3"
CALLS = ("flat", "mod", "tv")
CONTEXTS = ("after", "commuting", "searching")
BITS = np.array([[int(bit) for bit in f"{i:03b}"] for i in range(8)])
PCOLS = [f"p{i:03b}" for i in range(8)]
EPS = 1e-10


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_frozen(lock):
    assert sha(SOURCE / "analysis_config.json") == lock["config_sha256"]
    for path, digest in lock["frozen_inputs"].items():
        assert sha(PROJECT / path) == digest, path


def observed():
    data = pd.read_csv(PROJECT / "date/Data02_AfricanPenguins_playbacks_data.csv")
    data["csv_line"] = np.arange(len(data)) + 2
    data["HVA"] = data[["HeadsUpYesNo", "VocalYesNo", "ApproachYesNo"]].to_numpy() @ [4, 2, 1]
    return data


def predict(model, call, context, size, distance):
    """Evaluate Q3's serialized model with its stored transformation."""
    distance = np.asarray(distance, dtype=float)
    continuous = np.column_stack([distance, np.full(len(distance), size)])
    state = model["state"]
    scaled = (continuous - np.array(state["mean"])) / np.array(state["sd"])
    pattern = [1, call == "flat", call == "mod", call == "tv", context == "commuting", context == "searching"]
    x = np.column_stack([np.tile(pattern, (len(distance), 1)), scaled])
    scores = x @ np.asarray(model["beta"])
    if model["name"] == "multinomial":
        return softmax(scores, axis=1)
    p_any = expit(x @ model["anybeta"])
    # The normalized product and truncated exponential family have the same
    # probability formula for a given set of logits, but different fit parameters.
    conditional = softmax(scores @ BITS[1:].T, axis=1)
    return np.column_stack([1 - p_any, p_any[:, None] * conditional])


def utility(probability, weighting):
    any_response = 1 - probability[:, 0]
    if weighting == "any":
        return any_response
    return 0.75 * any_response + 0.25 * (probability @ BITS[:, 2])


def mesh(lo, hi):
    interior = np.arange(np.ceil(lo * 4) / 4, hi, 0.25)
    return np.unique(np.r_[lo, interior, hi])


def prefix(x, values, threshold):
    if len(x) == 0:
        return np.nan, "no_support"
    failed = np.flatnonzero(values < threshold - EPS)
    if not len(failed):
        return float(x[-1]), "upper_unresolved"
    j = int(failed[0])
    if j == 0:
        return np.nan, "no_radius"
    fraction = np.clip((threshold - values[j - 1]) / (values[j] - values[j - 1]), 0, 1)
    return float(x[j - 1] + fraction * (x[j] - x[j - 1])), "crossing"


def display(result):
    value, status = result
    if status == "upper_unresolved":
        return f"≥{value:g} (outside domain unverified)"
    if status == "crossing":
        return f"{value:.2f}"
    return status


def qualification(scenario_f, tau, p_any):
    return np.where(scenario_f >= tau - EPS, p_any, 0.0)


def score_rows(subset):
    if subset.empty:
        return dict(log_loss=np.nan, brier=np.nan, any_brier=np.nan, any_ece=np.nan, observed_any=np.nan, predicted_any=np.nan)
    p = subset[PCOLS].to_numpy()
    y = subset.HVA.to_numpy(int)
    any_y = y != 0
    any_p = 1 - p[:, 0]
    bins = np.minimum((any_p * 5).astype(int), 4)
    ece = sum(k.mean() * abs(any_p[k].mean() - any_y[k].mean()) for b in range(5) if (k := bins == b).any())
    return dict(log_loss=-np.log(p[np.arange(len(y)), y]).mean(),
                brier=np.sum((p - np.eye(8)[y]) ** 2, axis=1).mean(),
                any_brier=np.mean((any_p - any_y) ** 2), any_ece=ece,
                observed_any=any_y.mean(), predicted_any=any_p.mean())


def heldout_validation(data, selected, cfg):
    folds = pd.read_csv(Q3 / "tables/fold_assignment.csv")
    oof = pd.read_csv(Q3 / "tables/oof_probabilities.csv", dtype={"truth": str})
    model_rows = oof.loc[oof.model.eq(selected), ["csv_line", "expID", *PCOLS]]
    rows = data.merge(folds, on=["csv_line", "expID"], validate="one_to_one").merge(
        model_rows, on=["csv_line", "expID"], validate="one_to_one"
    )
    assert len(rows) == len(data) == len(model_rows)
    assert rows.groupby("expID").outer_fold.nunique().eq(1).all()
    supported = []
    for record in rows.itertuples():
        train = rows[(rows.outer_fold != record.outer_fold) & (rows.CallType == record.CallType) & (rows.Context == record.Context)]
        supported.append(bool(len(train) and train.Distance.min() <= record.Distance <= train.Distance.max()
                              and train.Npenguins.min() <= record.Npenguins <= train.Npenguins.max()))
    rows["training_range_support"] = supported
    exact = rows[rows.Npenguins.isin(cfg["sizes"])].copy()
    details, aggregate, admissions = [], [], {}
    for size in cfg["sizes"]:
        natural = exact[(exact.Npenguins == size) & (exact.Type == "call")]
        n_supported_folds = natural.loc[natural.training_range_support, "outer_fold"].nunique()
        admissions[size] = n_supported_folds >= 2
        for fold in range(5):
            for typ in ["call", "control"]:
                part = exact[(exact.Npenguins == size) & (exact.outer_fold == fold) & (exact.Type == typ)]
                inside = part[part.training_range_support]
                details.append(dict(N=size, outer_fold=fold, Type=typ, n=len(part), n_supported=len(inside), **score_rows(inside)))
        for typ in ["call", "control"]:
            part = exact[(exact.Npenguins == size) & (exact.Type == typ)]
            inside = part[part.training_range_support]
            aggregate.append(dict(N=size, Type=typ, n=len(part), n_supported=len(inside),
                                  populated_folds=part.outer_fold.nunique(),
                                  supported_folds=inside.outer_fold.nunique(),
                                  admitted_to_size_table=admissions[size], **score_rows(inside)))
    columns = ["csv_line", "expID", "outer_fold", "CallType", "Context", "Type",
               "Distance", "Npenguins", "HVA", "training_range_support", *PCOLS]
    return exact[columns], pd.DataFrame(details), pd.DataFrame(aggregate), admissions


def input_curves(saved):
    frozen = pd.read_csv(Q2 / "tables/fidelity_curves.csv")
    ref = pd.read_csv(Q3 / "tables/q4_behavior_interface.csv")
    combos = pd.read_csv(Q3 / "tables/combination_probabilities.csv", dtype={"HVA": str})
    bootstrap = np.load(Q3 / "tables/bootstrap_predictions.npz")["joint"]
    q2families = pd.read_csv(Q2 / "tables/model_family_radius_sensitivity.csv")
    selected = saved["joint_candidates"][saved["selected_model"]]
    for (call, context), part in ref.groupby(["CallType", "Context"], sort=False):
        part = part.sort_values("grid_id")
        p = predict(selected, call, context, 8, part.Distance)
        original = combos[combos.grid_id.isin(part.grid_id)].sort_values(["grid_id", "HVA"])
        np.testing.assert_allclose(p.ravel(), original.probability, atol=2e-12)
    return frozen, ref, bootstrap, q2families


def critical_eta(native_rf, behavior_x, behavior_u):
    rf, state = native_rf
    if not len(behavior_x):
        return np.nan, "no_behavior_support"
    if state != "crossing":
        return np.nan, "acoustic_radius_not_identified"
    if rf < behavior_x[0] - EPS or rf >= behavior_x[-1] - EPS:
        return np.nan, "acoustic_radius_outside_behavior_interior"
    x = np.unique(np.r_[behavior_x, rf])
    u = np.interp(x, behavior_x, behavior_u)
    point = int(np.searchsorted(x, rf))
    eta = float(u[:point + 1].min())
    implied = prefix(x, u, eta)
    exact = (implied[1] == "crossing" and abs(implied[0] - rf) <= 1e-7
             and point > 0 and u[point - 1] > eta + EPS and u[point + 1] < eta - EPS)
    return eta, "equal_radius" if exact else "binding_transition"


def common_radius(acoustic_result, behavior_result):
    if any(result[1] == "no_support" for result in [acoustic_result, behavior_result]):
        return np.nan, "no_support"
    if any(result[1] == "no_radius" for result in [acoustic_result, behavior_result]):
        return np.nan, "no_radius"
    return min([acoustic_result, behavior_result], key=lambda r: (r[0], r[1] != "upper_unresolved"))


def radius_record(name, result):
    return {f"{name}_m": result[0], f"{name}_status": result[1], f"{name}_display": display(result)}


def scenarios(cfg):
    out = [("baseline", cfg["tau_base"], 0.0)]
    for tau in cfg["tau_grid"]:
        if tau != cfg["tau_base"]:
            out.append((f"threshold_{tau:g}", tau, 0.0))
    out += [(f"relative_loss_{loss:.2f}", cfg["tau_base"], loss) for loss in cfg["relative_loss_grid"]]
    return out


def run(out):
    cfg = json.loads((SOURCE / "analysis_config.json").read_text())
    lock = json.loads((SOURCE / "design_lock.json").read_text())
    check_frozen(lock)
    saved = json.loads((Q3 / "saved_models.json").read_text())
    models = saved["joint_candidates"]
    name = saved["selected_model"]
    data = observed()
    exact, fold, validation, admitted = heldout_validation(data, name, cfg)
    assert all(admitted[n] for n in [2, 4]), "N sensitivity requires held-out coverage"
    frozen, reference, bootstrap, q2families = input_curves(saved)
    f_by_call = {c: frozen[(frozen.call == c) & (frozen.component == "equal")].sort_values("distance_m") for c in CALLS}
    tables = {"size_validation_rows": exact, "size_validation_by_fold": fold, "size_validation_summary": validation}
    radius_rows, eta_rows, support_rows, curve_rows, qualified_rows, acoustic_rows, diagnostic_rows = [], [], [], [], [], [], []
    for call, frame in f_by_call.items():
        x = frame.distance_m.to_numpy()
        ft = frame.fidelity.to_numpy()
        baseline = prefix(x, ft, cfg["tau_base"])
        for scenario, tau, loss in scenarios(cfg):
            val = prefix(x, (1 - loss) * ft, tau)
            low = prefix(x, (1 - loss) * frame.conditional_low.to_numpy(), tau)
            high = prefix(x, (1 - loss) * frame.conditional_high.to_numpy(), tau)
            family = q2families[(q2families.call == call) & (q2families.aggregation == "equal") & np.isclose(q2families.tau, tau/(1-loss))]
            acoustic_rows.append(dict(call=call, scenario=scenario, tau=tau, relative_loss=loss,
                  **radius_record("R_F_native", val), **radius_record("F_pointwise_low_crossing",low),
                  **radius_record("F_pointwise_high_crossing",high),
                  delta_from_baseline_m=val[0]-baseline[0] if val[1] == baseline[1] == "crossing" else np.nan,
                  family_known_at_effective_threshold=len(family)==3))
        for context in CONTEXTS:
            cell = data[(data.CallType == call) & (data.Context == context)]
            lo, hi = float(cell.Distance.min()), float(cell.Distance.max())
            for size in cfg["sizes"]:
                np_lo, np_hi = int(cell.Npenguins.min()), int(cell.Npenguins.max())
                ok = bool(np_lo <= size <= np_hi)
                held = exact[(exact.Npenguins == size) & (exact.CallType == call) & (exact.Context == context)]
                support_rows.append(dict(call=call, context=context, N=size, observed_n=len(cell),
                    support_min_m=lo, support_max_m=hi, observed_N_min=np_lo, observed_N_max=np_hi,
                    group_size_supported=ok, exact_N_heldout_n=len(held),
                    exact_N_supported_heldout_n=int(held.training_range_support.sum()),
                    size_gate_passed=admitted[size]))
                xs = mesh(lo, hi) if ok else np.array([])
                pred = {k: predict(m, call, context, size, xs) for k,m in models.items()} if ok else {}
                selected = pred[name] if ok else np.empty((0,8))
                acoustic = np.interp(xs, x, ft)
                bootstrap_cell = reference[(reference.CallType == call) & (reference.Context == context)].sort_values("Distance")
                for weight in ["any", "approach_priority"]:
                    u = utility(selected, weight)
                    if ok:
                        family_u = np.array([utility(p, weight) for p in pred.values()])
                        if size == cfg["primary_size"]:
                            fixed = bootstrap[:, bootstrap_cell.grid_id.to_numpy(), :]
                            weighted = 1-fixed[:,:,0]
                            if weight != "any":
                                weighted = .75*weighted + .25*(fixed @ BITS[:,2])
                            qlo,qhi = np.quantile(weighted,[.025,.975],axis=0)
                            ulo = np.interp(xs, bootstrap_cell.Distance, qlo)
                            uhi = np.interp(xs, bootstrap_cell.Distance, qhi)
                        else:
                            ulo=uhi=None
                        for j,distance in enumerate(xs):
                            curve_rows.append(dict(call=call, context=context, N=size, weighting=weight, distance_m=distance,
                                fidelity=acoustic[j], U=u[j], index=min(acoustic[j]/cfg["tau_base"], u[j]/cfg["eta_base"]),
                                any_response=1-selected[j,0], approach_response=selected[j]@BITS[:,2],
                                U_family_min=family_u[:,j].min(),U_family_max=family_u[:,j].max(),
                                U_group_low=ulo[j] if ulo is not None else np.nan,
                                U_group_high=uhi[j] if uhi is not None else np.nan))
                    for scenario,tau,loss in scenarios(cfg):
                        f_s = acoustic * (1-loss)
                        native_rf = prefix(x, ft*(1-loss), tau)
                        eta_star, es = critical_eta(native_rf,xs,u)
                        eta_rows.append(dict(call=call,context=context,N=size,weighting=weight,scenario=scenario,
                            tau=tau,relative_loss=loss,critical_eta=eta_star,critical_status=es,**radius_record("R_F_native",native_rf)))
                        f_common = prefix(xs,f_s,tau)
                        for eta in cfg["eta_grid"]:
                            ru = prefix(xs,u,eta)
                            effective = common_radius(f_common,ru)
                            # The pass region is the intersection of both connected prefixes.
                            radius_rows.append(dict(call=call,context=context,N=size,weighting=weight,scenario=scenario,
                                tau=tau,eta=eta,relative_loss=loss,support_min_m=lo,support_max_m=hi,
                                group_size_supported=ok,**radius_record("R_F_native",native_rf),
                                **radius_record("R_F_common",f_common),**radius_record("R_U",ru),**radius_record("R_effective",effective)))
                            if scenario=="baseline" and eta==cfg["eta_base"] and ok:
                                for method, vals in [(k, utility(v,weight)) for k,v in pred.items()]:
                                    diagnostic_rows.append(dict(call=call,context=context,N=size,weighting=weight,variation="Q3_model_family",model_or_bound=method,**radius_record("R_effective",common_radius(f_common,prefix(xs,vals,eta)))))
                                for label in ["conditional_low","conditional_high"]:
                                    fv=np.interp(xs,x,frame[label])
                                    diagnostic_rows.append(dict(call=call,context=context,N=size,weighting=weight,variation="Q2_pointwise_band",model_or_bound=label,**radius_record("R_effective",common_radius(prefix(xs,fv,tau),ru))))
                                if ulo is not None:
                                    for label,uv in [("low",ulo),("high",uhi)]:
                                        diagnostic_rows.append(dict(call=call,context=context,N=size,weighting=weight,variation="Q3_N8_pointwise_band",model_or_bound=label,**radius_record("R_effective",common_radius(f_common,prefix(xs,uv,eta)))))
                        if weight == "any" and size==cfg["primary_size"] and ok:
                            keep=xs[np.isclose(xs%5,0)]
                            f0=np.interp(keep,x,ft);p0=np.interp(keep,xs,1-selected[:,0])
                            qualified=qualification(f0*(1-loss),tau,p0)
                            baseq=qualification(f0,cfg["tau_base"],p0)
                            for j,dist in enumerate(keep):
                                qualified_rows.append(dict(call=call,context=context,N=size,scenario=scenario,distance_m=dist,
                                    fixed_group_response=p0[j],fidelity_under_scenario=f0[j]*(1-loss),
                                    qualified_group_response=qualified[j],change_from_baseline=qualified[j]-baseq[j]))
    radii=pd.DataFrame(radius_rows)
    main = radii[(radii.N==cfg["primary_size"]) & (radii.weighting=="any")]
    baseline = main[(main.scenario=="baseline") & (main.eta==cfg["eta_base"])]
    size_main = radii[(radii.weighting=="any") & (radii.scenario=="baseline") & (radii.eta==cfg["eta_base"]) & radii.N.map(admitted)]
    # Size cells without range support remain visibly labeled; they carry no usable behavioral radius.
    size_main=size_main.merge(pd.DataFrame(support_rows),on=["call","context","N"],validate="one_to_one",suffixes=("","_observed"))
    acoustic=pd.DataFrame(acoustic_rows)
    tables.update(scene_support=pd.DataFrame(support_rows),index_curves=pd.DataFrame(curve_rows),
                  baseline_radii=baseline,all_scenario_radii=radii,group_size_sensitivity=size_main,
                  critical_eta=pd.DataFrame(eta_rows),noise_acoustic=acoustic,
                  noise_qualified_response=pd.DataFrame(qualified_rows),radius_uncertainty_diagnostics=pd.DataFrame(diagnostic_rows))
    for sub in ["tables","figures"]:(out/sub).mkdir(parents=True,exist_ok=True)
    for table,frame in tables.items():frame.to_csv(out/"tables"/f"{table}.csv",index=False,float_format="%.12g")
    plots(out, tables, cfg)
    reports(out, tables, cfg, name)
    check_frozen(lock)
    files=[*sorted((out/"tables").glob("*.csv")),*sorted((out/"figures").iterdir()),out/"33_Q4结果报告.md",out/"34_Q4方法与建议.md"]
    manifest = dict(frozen_at_utc=pd.Timestamp.now(tz="UTC").isoformat(), input_lock_sha256=sha(SOURCE/"design_lock.json"),
                    config_sha256=lock["config_sha256"],selected_frozen_Q3_model=name,
                    main_result_hashes={str(p.relative_to(out)):sha(p) for p in files},
                    code_sha256=sha(SOURCE/"run_q4.py"),reference_opened_before_freeze=False, Q1_Q2_Q3_rerun=False)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(baseline[["call","context","R_F_native_display","R_U_display","R_effective_display"]].to_string(index=False))
    print(validation.to_string(index=False))


def plots(out,t,cfg):
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False})
    palette={"flat":"#0072B2","mod":"#D55E00","tv":"#009E73"}
    def save(fig,name):
        fig.tight_layout()
        for ext in ["png","pdf","svg"]:fig.savefig(out/"figures"/f"{name}.{ext}",dpi=160,bbox_inches="tight")
        plt.close(fig)
    fig, axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,context in zip(axes,CONTEXTS):
        ss=t["index_curves"].query("N == 8 and weighting == 'any' and context == @context")
        for call in CALLS:
            v=ss[ss.call==call]
            if len(v):ax.plot(v.distance_m,v["index"],label=call,color=palette[call])
        if context=="searching":ax.text(.98,.04,"mod: outside group-size support",transform=ax.transAxes,ha="right",fontsize=8)
        ax.axhline(1,color=".45",ls="--");ax.set(title=context,xlabel="Distance (m)");ax.legend()
    axes[0].set_ylabel("Communication index (threshold = 1)")
    save(fig,"q4_01_index")
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for call in CALLS:
        a=t["noise_acoustic"]
        s=a[(a.call==call)&a.relative_loss.eq(0)].sort_values("tau")
        axes[0].plot(s.tau,s.R_F_native_m,"o-",color=palette[call],label=call)
        s=a[(a.call==call)&a.tau.eq(cfg["tau_base"])].sort_values("relative_loss")
        axes[1].plot(s.relative_loss*100,s.R_F_native_m,"o-",color=palette[call],label=call)
    axes[0].set(xlabel="Fidelity threshold",ylabel="Acoustic scenario radius (m)")
    axes[1].set(xlabel="Relative fidelity loss (%)")
    axes[0].legend()
    save(fig,"q4_02_noise")
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,context in zip(axes,CONTEXTS):
        for i,call in enumerate(CALLS):
            for j,size in enumerate(cfg["sizes"]):
                r=t["group_size_sensitivity"].query("call == @call and context == @context and N == @size").iloc[0]
                x=i+(j-1)*.19
                if pd.isna(r.R_effective_m):
                    ax.plot(x,3,"x",color=palette[call]);ax.annotate("NA",(x,3),xytext=(0,5),textcoords="offset points",ha="center",fontsize=7)
                else:
                    marker="^" if r.R_effective_status=="upper_unresolved" else ["o","s","D"][j]
                    ax.plot(x,r.R_effective_m,marker,color=palette[call])
        ax.set(title=context,xticks=range(3),xticklabels=CALLS,xlim=(-.45,2.45),ylim=(0,260))
    axes[0].set_ylabel("Supported effective radius (m)")
    fig.text(.5,0,"Within each call: N=8, N=4, N=2 from left to right. Triangle: lower bound. NA: no supported radius.",ha="center",fontsize=9)
    save(fig,"q4_03_group_size")


def reports(out,t,cfg,model):
    b=t["baseline_radii"]
    def compact(value,status):
        if status=="upper_unresolved":return f"≥{value:g}"
        if status=="crossing":return f"{value:.1f}"
        return "无支持" if status=="no_support" else "未达标"
    rows=[]
    for r in b.itertuples():
        vals=[compact(getattr(r,k+"_m"),getattr(r,k+"_status")) for k in ["R_F_native","R_U","R_effective"]]
        rows.append("|"+"|".join([r.call,r.context,*vals])+"|")
    a=t["noise_acoustic"]
    def losses(s):
        return "/".join(f"{-a[(a.call==c)&(a.scenario==s)].iloc[0].delta_from_baseline_m:.1f}" for c in CALLS)
    report=f"""# Q4结果

主情景 N=8，τ=η=.5。距离单位m，≥为下界，域外待核。有效距离限共同支持域。

|叫声|情境|声学|行为|有效|
|---|---|---:|---:|---:|
{chr(10).join(rows)}

按flat/mod/tv，τ升至.6分别缩短{losses('threshold_0.6')}m，升至.7缩短{losses('threshold_0.7')}m。保真度相对降20%缩短{losses('relative_loss_0.20')}m。声学达标组响应概率随门槛收紧降低或持平，原组响应概率固定。两者是情景结果，无法估计噪声下实际行为变化。

N=2、4通过原expID留出覆盖检查，纳入规模表。每格列明实际验证条数，范围筛查不能保证联合样本密度。mod/searching的N=8超出规模支持。临界η及无解原因见critical_eta.csv。Q3点预测来自冻结{model}，区间口径见方法。
"""
    (out/"33_Q4结果报告.md").write_text(report)
    method="""# Q4方法与保护建议

指数I=min(F_s/τ,U/η)，I≥1为情景达标。F_s沿用Q2三表征等权，缺乏生态校准；主U=1−P000，各非空组合权重1。靠近优先令含靠近权重1、其余非空.75，偏向空间接近。主U为至少一只响应的概率。数据无法量化响应只数。

R_F原域4–256m，R_U按叫声、情境和规模支持域。有效半径取共同域从下界连续达标的首段，后续回升不续接。末端达标记≥及域外待核。临界η取至已识别R_F的U前缀最小值，另验等距，超支持域留空。控制组无声学半径。

η主.5，网格.3/.5/.7。τ和损失见预锁配置。F_s=(1−δ)F，阈值与相对衰减分开。声学达标组概率为1{F_s≥τ}P(any)。模型族与Q2/Q3点态区间的半径映射仅作诊断，N=2/4无组重采样区间。

回放实验应在觅食情境补足小群体、各声型和近远距离组合，随机交叉背景噪声与对照，按实验组及音轨留组，记录校准声级、海况、逐只响应与观察终止时间。

保护建议：在已识别的近岸觅食热点优先布设被动声学与船流监测。搜索时段试点限制同时进入船数、绕开核心觅食区，并以实测噪声与组响应复核。限速先用当地航速与噪声数据验证。模型半径可作巡查距离情景，设区仍需本地海况、航道安全和独立行为验证。

复现命令见仓库 docs/reproduce.md。输入及生成结果可按 manifest 核查。
"""
    (out/"34_Q4方法与建议.md").write_text(method)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=SOURCE)
    run(parser.parse_args().output.resolve())
