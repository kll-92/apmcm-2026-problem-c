"""Reproducible Problem 1 analysis. Originals are read-only; no Q2--4 fitting.

Run from the repository root with python work/Q1/run_q1.py
"""
from pathlib import Path
from itertools import combinations
from datetime import datetime
import hashlib
import json
import platform
import warnings
import joblib
import runpy

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent.parent
DATA = BASE / 'date'
TABLES = ROOT / 'tables'
FEATURES = ['Duration', 'F01', 'Fpeak', 'Q25', 'Q50', 'Q75']
EXTRAS = ['F02', 'PulseRate']
CLASSES = ['flat', 'mod', 'tv']
PAIRS = list(combinations(CLASSES, 2))
SEED = 20261128
B = 2000
P = 1999
REPEATS = 3
FAMILIES = ['logistic', 'lda', 'forest']
WARNINGS = []


def message(text):
    print(f'[{datetime.now().astimezone().isoformat(timespec="seconds")}] {text}', flush=True)


def hash_inputs():
    return {str(p.relative_to(BASE)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(DATA.iterdir()) if p.is_file()}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_table(name, records):
    table = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    table.to_csv(TABLES / name, index=False, float_format='%.12g')
    return table


def holm(p):
    return multipletests(np.asarray(p, float), method='holm')[1]


def interval(values):
    return np.quantile(np.asarray(values, float), [.025, .975])


def valid_splits(y, groups, n_splits, seed):
    """Search seeds using label support only, never feature values or scores."""
    for offset in range(100):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + offset)
        splits = list(splitter.split(np.zeros((len(y), 1)), y, groups))
        if all(len(np.unique(y[a])) == len(np.unique(y[b])) == len(CLASSES) for a, b in splits):
            for a, b in splits:
                assert not set(groups[a]) & set(groups[b])
            assert sorted(np.concatenate([b for _, b in splits])) == list(range(len(y)))
            return splits, seed + offset
    raise ValueError('No supported grouped split; lower fold count before fitting, do not use random row splits.')


def models():
    return {
        'logistic': (Pipeline([('scale', StandardScaler()),
                              ('model', LogisticRegression(class_weight='balanced', max_iter=5000,
                                                           random_state=SEED, tol=1e-7))]),
                     {'model__C': [.01, .1, 1., 10.]}),
        'lda': (Pipeline([('scale', StandardScaler()),
                         ('model', LinearDiscriminantAnalysis(solver='lsqr', priors=[1/3]*3))]),
                {'model__shrinkage': ['auto', .2, .8]}),
        'forest': (Pipeline([('model', RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                                            max_features=1., n_jobs=1, random_state=SEED))]),
                   {'model__max_depth': [3, 5], 'model__min_samples_leaf': [3, 6]}),
    }


def metric_values(y, pred, probability):
    return dict(accuracy=accuracy_score(y, pred),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, labels=CLASSES, average='macro', zero_division=0),
                log_loss=log_loss(y, probability, labels=CLASSES))


def describe(df):
    out = []
    for kind in CLASSES:
        rows = df[df.CallType == kind]
        for feature in FEATURES + EXTRAS:
            x = rows[feature].dropna()
            out.append(dict(CallType=kind, feature=feature, n_total=len(rows), n_observed=len(x),
                            missing_rate=1-len(x)/len(rows), mean=x.mean(), sd=x.std(ddof=1),
                            q25=x.quantile(.25), median=x.median(), q75=x.quantile(.75),
                            min=x.min(), max=x.max()))
    return write_table('feature_summary.csv', out)


def rank_tests(df):
    x = df[FEATURES].to_numpy(float)
    y = df.CallType.to_numpy()
    date_groups = [np.flatnonzero(df.Date.to_numpy() == date) for date in sorted(df.Date.unique())]
    kw, pairwise = [], []
    for j, feature in enumerate(FEATURES):
        arrays = [x[y == kind, j] for kind in CLASSES]
        h, p = stats.kruskal(*arrays)
        kw.append(dict(feature=feature, H=h, p_raw=p, epsilon2_rank=h/(len(y)-1),
                       eta2_H_adjusted=max(0., (h-len(CLASSES)+1)/(len(y)-len(CLASSES)))))
        for a, b in PAIRS:
            xa, xb = x[y == a, j], x[y == b, j]
            u, p_pair = stats.mannwhitneyu(xa, xb, alternative='two-sided', method='asymptotic')
            delta = 2*u/(len(xa)*len(xb))-1
            # Independent arithmetic check including ties and sign convention.
            direct = np.sign(xa[:, None] - xb[None, :]).mean()
            assert np.isclose(delta, direct)
            pairwise.append(dict(feature=feature, group_a=a, group_b=b, n_a=len(xa), n_b=len(xb),
                                 U=u, p_raw=p_pair, cliff_delta=delta))
    for record, adjusted in zip(kw, holm([r['p_raw'] for r in kw])):
        record['p_holm'] = adjusted
    for record, adjusted in zip(pairwise, holm([r['p_raw'] for r in pairwise])):
        record['p_holm'] = adjusted

    # Restricted permutations hold date-specific class counts fixed.
    ranks = stats.rankdata(x, axis=0)
    correction = np.array([stats.tiecorrect(ranks[:, j]) for j in range(len(FEATURES))])
    counts = np.array([np.sum(y == k) for k in CLASSES])
    def h_from_labels(labels):
        sums = np.array([ranks[labels == k].sum(axis=0) for k in CLASSES])
        return (12/(len(y)*(len(y)+1)) * ((sums*sums)/counts[:, None]).sum(axis=0)
                - 3*(len(y)+1))/correction
    observed = np.array([r['H'] for r in kw])
    assert np.allclose(h_from_labels(y), observed)
    rng = np.random.default_rng(SEED + 1)
    ge = np.zeros(len(FEATURES), int)
    for _ in range(P):
        labels = y.copy()
        for ids in date_groups:
            labels[ids] = rng.permutation(labels[ids])
        ge += h_from_labels(labels) >= observed - 1e-12
    p_date = (ge + 1)/(P + 1)
    for r, value, adjusted in zip(kw, p_date, holm(p_date)):
        r.update(p_date_perm=float(value), p_date_perm_holm=float(adjusted))

    # Date cluster bootstrap conditions on dates as the best available cluster proxy.
    rng = np.random.default_rng(SEED + 2)
    eps_samples = np.full((B, len(FEATURES)), np.nan)
    delta_samples = np.full((B, len(pairwise)), np.nan)
    boot_indices = []
    for b in range(B):
        idx = np.concatenate([date_groups[i] for i in rng.integers(len(date_groups), size=len(date_groups))])
        boot_indices.append(idx)
        xb, yb = x[idx], y[idx]
        if len(np.unique(yb)) != len(CLASSES):
            continue
        for j in range(len(FEATURES)):
            h = stats.kruskal(*[xb[yb == kind, j] for kind in CLASSES]).statistic
            eps_samples[b, j] = h/(len(idx)-1)
            for q, (a, c) in enumerate(PAIRS):
                xa, xc = xb[yb == a, j], xb[yb == c, j]
                u = stats.mannwhitneyu(xa, xc, method='asymptotic').statistic
                delta_samples[b, j*len(PAIRS)+q] = 2*u/(len(xa)*len(xc))-1
        if (b+1) % 500 == 0:
            message(f'Rank effect date bootstrap {b+1}/{B}')
    for j, record in enumerate(kw):
        valid = eps_samples[:, j][np.isfinite(eps_samples[:, j])]
        lo, hi = interval(valid)
        record.update(eps_ci_low=lo, eps_ci_high=hi, bootstrap_valid_n=len(valid))
    for j, record in enumerate(pairwise):
        valid = delta_samples[:, j][np.isfinite(delta_samples[:, j])]
        lo, hi = interval(valid)
        record.update(delta_ci_low=lo, delta_ci_high=hi, bootstrap_valid_n=len(valid))
    kw = write_table('kruskal_wallis.csv', kw)
    pairwise = write_table('mann_whitney.csv', pairwise)
    pmod = df.loc[df.CallType == 'mod', 'PulseRate'].dropna().to_numpy()
    ptv = df.loc[df.CallType == 'tv', 'PulseRate'].dropna().to_numpy()
    pu = stats.mannwhitneyu(pmod, ptv, alternative='two-sided', method='asymptotic')
    write_table('pulse_rate_exploratory.csv', [dict(feature='PulseRate', group_a='mod', group_b='tv',
                n_a=len(pmod), n_b=len(ptv), U=pu.statistic, p_unadjusted=pu.pvalue,
                cliff_delta=2*pu.statistic/(len(pmod)*len(ptv))-1,
                status='Exploratory observed-only comparison; flat undefined; missingness not random')])
    return kw, pairwise, boot_indices


def grouped_classification(df, boot_indices):
    x, y, groups = df[FEATURES].to_numpy(float), df.CallType.to_numpy(), df.Date.to_numpy()
    prediction_rows, folds, tuning, importance, coefs = [], [], [], [], []
    candidate_models = models()
    for repeat in range(REPEATS):
        splits, split_seed = valid_splits(y, groups, 4, SEED + repeat)
        for fold, (train, test) in enumerate(splits):
            message(f'Grouped nested CV repeat={repeat}, fold={fold}, train={len(train)}, test={len(test)}')
            inner, inner_seed = valid_splits(y[train], groups[train], 3, SEED+repeat+1000+fold*100)
            trained = {}
            best_scores = {}
            for family, (model, grid) in candidate_models.items():
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    search = GridSearchCV(model, grid, scoring='f1_macro', cv=inner, refit=True,
                                          n_jobs=1, error_score='raise', return_train_score=True)
                    search.fit(x[train], y[train])
                for w in caught:
                    WARNINGS.append(dict(repeat=repeat, fold=fold, model=family,
                                         category=w.category.__name__, message=str(w.message)))
                    if issubclass(w.category, ConvergenceWarning):
                        raise RuntimeError(f'Unresolved convergence warning in {family}')
                trained[family] = search.best_estimator_
                best_scores[family] = search.best_score_
                for k, params in enumerate(search.cv_results_['params']):
                    tuning.append(dict(repeat=repeat, fold=fold, model=family, params=json.dumps(params),
                                       inner_mean_macro_f1=search.cv_results_['mean_test_score'][k],
                                       inner_sd_macro_f1=search.cv_results_['std_test_score'][k],
                                       selected_within_family=(k == search.best_index_)))
                if 'scale' in search.best_estimator_.named_steps:
                    scaler = search.best_estimator_.named_steps['scale']
                    assert int(scaler.n_samples_seen_) == len(train)
                    assert np.allclose(scaler.mean_, x[train].mean(axis=0))
                if repeat == 0 and family == 'logistic':
                    for ci, kind in enumerate(search.best_estimator_.named_steps['model'].classes_):
                        for j, feature in enumerate(FEATURES):
                            coefs.append(dict(fold=fold, CallType=kind, feature=feature,
                                              standardized_coefficient=search.best_estimator_.named_steps['model'].coef_[ci, j]))
            # Tie breaking by declared family order; no use of outer test performance.
            chosen = max(FAMILIES, key=lambda name: best_scores[name])
            trained['nested_selected'] = trained[chosen]
            trained['dummy'] = DummyClassifier(strategy='most_frequent').fit(x[train], y[train])
            fold_record = dict(repeat=repeat, fold=fold, outer_seed=split_seed, inner_seed=inner_seed,
                               train_n=len(train), test_n=len(test), selected_family=chosen,
                               selected_params=json.dumps(trained[chosen].get_params()['model'].get_params(), default=str),
                               train_dates=';'.join(sorted(set(groups[train]))), test_dates=';'.join(sorted(set(groups[test]))),
                               train_rows=';'.join(map(str, df.iloc[train].row_id)),
                               test_rows=';'.join(map(str, df.iloc[test].row_id)), group_overlap_n=0,
                               preprocessing_training_only=True)
            folds.append(fold_record)
            for name, model in trained.items():
                pred = model.predict(x[test])
                probability = model.predict_proba(x[test])
                assert list(model.classes_) == CLASSES
                assert np.isfinite(probability).all() and np.allclose(probability.sum(axis=1), 1)
                for offset, idx in enumerate(test):
                    prediction_rows.append(dict(model=name, repeat=repeat, fold=fold, row_id=int(df.iloc[idx].row_id),
                            Date=df.iloc[idx].Date, Location=df.iloc[idx].Location, true=y[idx], pred=pred[offset],
                            p_flat=probability[offset, 0], p_mod=probability[offset, 1], p_tv=probability[offset, 2]))
            if repeat == 0:
                perm = permutation_importance(trained[chosen], x[test], y[test], scoring='f1_macro',
                                              n_repeats=20, n_jobs=1, random_state=SEED+500+fold)
                for j, feature in enumerate(FEATURES):
                    for k, value in enumerate(perm.importances[j]):
                        importance.append(dict(feature=feature, fold=fold, permutation=k,
                                               macro_f1_drop=value, test_n=len(test), selected_family=chosen))
    oof = write_table('oof_predictions.csv', prediction_rows)
    write_table('fold_audit.csv', folds)
    write_table('inner_tuning.csv', tuning)
    write_table('logistic_coefficients.csv', coefs)
    imp = write_table('permutation_importance.csv', importance)
    imp_summary = imp.groupby('feature').macro_f1_drop.agg(mean_drop='mean', sd_drop='std').reset_index()
    write_table('importance_summary.csv', imp_summary)
    metric_rows, ci_rows, perclass, gaps, sensitivity = [], [], [], [], []
    for (name, repeat), sub in oof.groupby(['model', 'repeat'], sort=False):
        sub = sub.sort_values('row_id').reset_index(drop=True)
        assert len(sub) == len(df) and sub.row_id.nunique() == len(df)
        yy, pp = sub.true.to_numpy(), sub.pred.to_numpy()
        prob = sub[['p_flat', 'p_mod', 'p_tv']].to_numpy()
        values = metric_values(yy, pp, prob)
        metric_rows.append(dict(model=name, repeat=repeat, n=len(sub), **values))
        if repeat != 0:
            continue
        recalls = recall_score(yy, pp, labels=CLASSES, average=None, zero_division=0)
        for kind, value in zip(CLASSES, recalls):
            perclass.append(dict(model=name, CallType=kind, n=int(np.sum(yy == kind)), recall=value))
        cm = confusion_matrix(yy, pp, labels=CLASSES)
        write_table(f'confusion_{name}.csv', [dict(true=a, pred=b, n=int(cm[i, j]))
                    for i, a in enumerate(CLASSES) for j, b in enumerate(CLASSES)])
        boot_values = []
        for idx in boot_indices:
            if len(np.unique(yy[idx])) != len(CLASSES):
                continue
            boot_values.append(metric_values(yy[idx], pp[idx], prob[idx]))
        for metric, value in values.items():
            lo, hi = interval([b[metric] for b in boot_values])
            ci_rows.append(dict(model=name, metric=metric, value=value, ci_low=lo, ci_high=hi,
                                bootstrap_valid_n=len(boot_values),
                                interval_type='95% date-cluster percentile; conditional on fixed OOF predictions'))
        if name != 'dummy':
            dummy = oof[(oof.model == 'dummy') & (oof['repeat'] == 0)].sort_values('row_id')
            dy, dp = dummy.true.to_numpy(), dummy.pred.to_numpy()
            assert np.array_equal(dy, yy)
            for metric, function in [('macro_f1', lambda a,b:f1_score(a,b,labels=CLASSES,average='macro',zero_division=0)),
                                     ('balanced_accuracy', balanced_accuracy_score)]:
                gap = function(yy, pp) - function(yy, dp)
                vals = [function(yy[idx], pp[idx])-function(yy[idx], dp[idx]) for idx in boot_indices
                        if len(np.unique(yy[idx])) == len(CLASSES)]
                lo, hi = interval(vals)
                gaps.append(dict(model=name, metric=metric, improvement_vs_dummy=gap, ci_low=lo, ci_high=hi))
        # This is a subset evaluation of existing OOF predictions, not a refit.
        ids = sub.Location.to_numpy() == 'FalseBay'
        sensitivity.append(dict(model=name, subset='FalseBay_only_from_same_OOF', n=int(ids.sum()),
                                **metric_values(yy[ids], pp[ids], prob[ids])))
    metrics = write_table('cv_metrics.csv', metric_rows)
    ci = write_table('cv_metrics_ci.csv', ci_rows)
    write_table('per_class_recall.csv', perclass)
    write_table('improvement_vs_dummy.csv', gaps)
    write_table('location_sensitivity.csv', sensitivity)
    stability = metrics.groupby('model')[['accuracy', 'balanced_accuracy', 'macro_f1']].agg(['mean','std','min','max'])
    stability.columns = ['_'.join(column) for column in stability.columns]
    write_table('split_stability.csv', stability.reset_index())
    return metrics, ci, imp_summary


def fit_final_model(df):
    """Fit the reusable classifier; this training score is not a test estimate."""
    x, y, dates = df[FEATURES].to_numpy(float), df.CallType.to_numpy(), df.Date.to_numpy()
    splits, seed = valid_splits(y, dates, 3, SEED+9000)
    searches = {}
    for family, (model, grid) in models().items():
        search = GridSearchCV(model, grid, scoring='f1_macro', cv=splits, n_jobs=1, error_score='raise')
        search.fit(x, y)
        searches[family] = search
    family = max(FAMILIES, key=lambda name: searches[name].best_score_)
    chosen = searches[family]
    info = dict(family=family, params=chosen.best_params_, grouped_tuning_seed=seed,
                tuning_scores={name:search.best_score_ for name,search in searches.items()},
                feature_order=FEATURES, classes=CLASSES, fit_n=len(df),
                training_accuracy=float(accuracy_score(y, chosen.predict(x))),
                evaluation_source='tables/cv_metrics.csv; nested_selected is the selection-procedure test estimate',
                limitations='Weak grouped validation; this all-data fit is not an independent test')
    write_json(ROOT/'final_model_info.json', info)
    joblib.dump(dict(model=chosen.best_estimator_, features=FEATURES, classes=CLASSES,
                     input_units='recorded units', limitations=info['limitations']), ROOT/'final_model.joblib')


def class_intervals(df, boot_indices):
    oof = pd.read_csv(TABLES/'oof_predictions.csv')
    out = []
    for name, sub in oof[oof['repeat'] == 0].groupby('model'):
        sub = sub.sort_values('row_id')
        y, pred = sub.true.to_numpy(), sub.pred.to_numpy()
        for kind in CLASSES:
            values = []
            for idx in boot_indices:
                mask = y[idx] == kind
                if mask.any():
                    values.append(float(np.mean(pred[idx][mask] == kind)))
            lo, hi = interval(values)
            mask = y == kind
            out.append(dict(model=name, CallType=kind, n=int(mask.sum()),
                            recall=float(np.mean(pred[mask] == kind)), ci_low=lo, ci_high=hi,
                            interval_type='95% date-cluster percentile; conditional on fixed OOF predictions'))
    write_table('per_class_recall.csv', out)


def context_tables():
    propagation = []
    for file in sorted(DATA.glob('Data*.csv')):
        if file.name.startswith(('Data01', 'Data02')):
            continue
        kind = 'flat' if '_flat_' in file.name else 'mod' if '_modulated_' in file.name else 'tv'
        measure = 'spectrogram' if 'spectrogram' in file.name else 'amplitude_spectrum' if 'amplitude_spectrum' in file.name else 'envelope'
        data = pd.read_csv(file)
        for column in data:
            a = data[column].dropna()
            propagation.append(dict(CallType=kind, metric=measure, distance=int(column.removesuffix('m')),
                                    n=len(a), mean=a.mean(), sd=a.std(ddof=1), source=file.name, source_column=column))
    propagation = write_table('context_propagation.csv', propagation)
    file = next(DATA.glob('Data02*'))
    df = pd.read_csv(file)
    playback = []
    for kind, rows in df.groupby('CallType', sort=False):
        playback.append(dict(CallType=kind, n=len(rows), response_n=int(rows.ResponseYesNo.sum()),
                             response_rate=rows.ResponseYesNo.mean(), source=file.name,
                             source_columns='CallType;ResponseYesNo',
                             caveat='Unadjusted paired-playback context only; not a causal comparison'))
    return propagation, write_table('context_playback.csv', playback)


def documents(df, kw, pairwise, metrics, ci, importance, propagation, playback):
    # Retain the prespecified repeat-0 analysis; report all repeated splits together.
    runpy.run_path(str(ROOT/'revision/repeated_summary.py'), run_name='__main__')
    repeated = pd.read_csv(TABLES/'cv_repeated_summary.csv').set_index('model')
    repeated_gap = pd.read_csv(TABLES/'cv_repeated_gap.csv')
    primary = metrics[metrics['repeat'] == 0].set_index('model')
    selected = primary.loc['nested_selected']
    iv = ci[(ci.model == 'nested_selected') & (ci.metric == 'macro_f1')].iloc[0]
    significant = kw[kw.p_holm < .05].sort_values('p_holm')
    significant_names = '、'.join(significant.feature) or '无'
    candidates = kw.merge(importance, on='feature')
    candidates['candidate'] = (candidates.p_holm < .05) & (candidates.mean_drop > 0)
    candidates['statistical_candidate'] = candidates.p_holm < .05
    candidates['date_sensitive_candidate'] = (candidates.p_holm >= .05) & (candidates.p_date_perm_holm < .05)
    candidates['conditional_association_candidate'] = candidates.p_date_perm_holm < .05
    candidates['handoff_role'] = np.where(candidates.statistical_candidate, 'Descriptive class signature; not validated as predictive driver',
                               np.where(candidates.date_sensitive_candidate, 'Date-conditional association supported; conventional KW near threshold; retain descriptor', 'No current prioritization'))
    candidates['interpretation'] = 'Exploratory shortlist only; not causal; not used for global feature selection before CV'
    write_table('key_feature_candidates.csv', candidates)
    shortlist = candidates[candidates.candidate].sort_values('mean_drop', ascending=False).feature.tolist()
    text_shortlist = '、'.join(shortlist) or '尚无同时通过统计与预测筛选的指标'
    fpeak = kw[kw.feature == 'Fpeak'].iloc[0]
    f01 = kw[kw.feature == 'F01'].iloc[0]
    fpeak_pair = pairwise[(pairwise.feature == 'Fpeak') & (pairwise.group_a == 'flat') & (pairwise.group_b == 'mod')].iloc[0]
    medians = [df.loc[df.CallType==kind,'Fpeak'].median() for kind in CLASSES]
    rows = '\n'.join(f'|{name}|{repeated.loc[name,"accuracy_mean"]:.3f}±{repeated.loc[name,"accuracy_std"]:.3f}|'
                      f'{repeated.loc[name,"balanced_accuracy_mean"]:.3f}±{repeated.loc[name,"balanced_accuracy_std"]:.3f}|'
                      f'{repeated.loc[name,"macro_f1_mean"]:.3f}±{repeated.loc[name,"macro_f1_std"]:.3f}|'
                      for name in ['forest','dummy','nested_selected'])
    ba_gap = repeated_gap[(repeated_gap.model=='forest') & (repeated_gap.metric=='balanced_accuracy')].iloc[0]
    text = f'''# 第一问结果报告

已完成统计、三分类和追加的探索性二分类对照；有类别关联证据，但尚不能称可靠三分类或确定生态功能。

Data01共{len(df)}条，flat/mod/tv分别为{sum(df.CallType=='flat')}/{sum(df.CallType=='mod')}/{sum(df.CallType=='tv')}条。主分类不使用仅tv有记录的F02或类别相关缺失的PulseRate。声学单位仍待原始测量说明核验。

Fpeak常规KW校正p={fpeak.p_holm:.4f}，flat–mod事后校正p={fpeak_pair.p_holm:.4f}、Cliffδ={fpeak_pair.cliff_delta:.3f}。F01日期条件置换显著（校正p={f01.p_date_perm_holm:.4f}），常规KW校正p={f01.p_holm:.4f}接近阈值。F01始终保留在输入中；它与Fpeak均列观察候选，预测可靠性另评。两检验参考分布不同；日期内标签可交换仍是假设，未知个体相关未被自动消除。

三次日期分组验证的均值±样本SD（不是置信区间）：

|模型|准确率|平衡准确率|macro-F1|
|---|---|---|---|
{rows}

森林均值三项均高于基线，不能概括为“低于基线”。平衡准确率改进的95%配对日期条件区间[{ba_gap.ci_low:.3f},{ba_gap.ci_high:.3f}]仍跨0；区间基于固定测试折预测，不含重训练。原预设repeat0结果保留为诊断，不追认更换主切分；重复不能扩充独立样本量。

各模型完整汇总见[重复表](tables/cv_repeated_summary.csv)。[二分类复核](Q1_复核与二分类.md)区分one-vs-rest与mod对tv直接对照；不得凭一个二分结果替代题设三分类，也不将未达可靠性标准称“绝对不可分”。原件未改。
'''
    (ROOT/'Q1_结果报告.md').write_text(text, encoding='utf-8')
    p128 = propagation[propagation.distance == 128]
    lines = '\n'.join(f'|{kind}|'+'|'.join(f'{p128[(p128.CallType==kind)&(p128.metric==measure)].iloc[0]["mean"]:.3f}'
                       for measure in ['spectrogram','amplitude_spectrum','envelope'])+'|'
                       for kind in CLASSES)
    pb = '\n'.join(f'|{r.CallType}|{r.response_n}/{r.n}|{r.response_rate:.3f}|'
                   for r in playback.itertuples())
    context = f'''# 第一问：功能解释与后续指标

声学显著性与预测重要性支持的是样本内类别差异，不能单凭频谱推断“联络/集结/个体识别”的确定功能。待核：本数据对应的原始海面回放论文；核验实验设计、声音类型及行为解释。

传播数据在128m的原始相关均值（无曲线拟合）：

|叫声|声谱图|振幅谱|包络|
|---|---|---|---|
{lines}

其他距离及n、SD见[tables/context_propagation.csv](tables/context_propagation.csv)。不同图示的排序应分别报告，不把一种相关性的优势扩大为全部通信更稳健；不在本问推通信半径。

回放原始响应比例：

|类型|响应/回放|比例|
|---|---|---|
{pb}

来源为Data02的CallType/ResponseYesNo；自然声/对照按实验配对，情境、距离和音轨未调整。只作为功能假说的观测线索，不作因果结论，不把108次响应当108只企鹅。

后续保留Fpeak与F01观察指标：前者常规/日期条件检验均有证据，后者日期条件显著、常规KW接近阈值；二者不能强称稳定预测因素。依据见[tables/key_feature_candidates.csv](tables/key_feature_candidates.csv)。传播和回放没有逐录音关联键，不能按行拼特征；先以CallType为桥梁，保留三种相关性。F02仅描述tv，PulseRate仅比较观测到的mod/tv，均不填零。
'''
    (ROOT/'Q1_功能与后续指标.md').write_text(context, encoding='utf-8')
    method = f'''# 第一问方法与复现

运行于项目根目录：
`python work/Q1/run_q1.py`
运行render_q1.py生成英文图；依赖/输入SHA256见manifest.json。final_model.joblib为全量拟合，不替代测试。二分类探针命令见[复现说明](../../docs/reproduce.md)。

六个完整特征见配置；模型为加权L2逻辑回归、等先验收缩LDA、浅平衡森林及多数类基线。标准化仅训练折拟合。

外层4折按Date分组，重复{REPEATS}次；内层3折调参及选模型族，指标macro-F1。种子{SEED}；只按类别支持选可行种子。原预设repeat0保留，修订表另列全部重复均值±SD，不追认改变主分析，不扩充独立样本量。

KW秩epsilon²=H/(N−1)；另列η²_H=max(0,(H−k+1)/(N−k))，不混名。两两Cliffδ=2U/(n_a n_b)−1，正号表示a的记录值倾向更大。总体与两两Holm分别覆盖完整特征全族。PulseRate为独立标注的探索性比较，不纳入确认性结论。

日期内置换{P}次；日期整组bootstrap {B}次给95%区间。日期不等于个体；分类区间仅重采样固定OOF。重要性为主重复测试折置换，SD不是CI；相关特征可互相替代。非负秩效应bootstrap下界不能替代显著性检验。

方法核对：[分组验证](https://scikit-learn.org/stable/modules/cross_validation.html)、[秩效应](https://easystats.github.io/effectsize/reference/rank_epsilon_squared.html)。统计/制图流程参考Kassis等(2026) Scientific Agent Skills：[工具来源](https://doi.org/10.48550/arXiv.2609.00065)，不是企鹅生态证据。
'''
    (ROOT/'Q1_方法与复现.md').write_text(method, encoding='utf-8')


def main():
    ROOT.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    inputs = hash_inputs()
    config = dict(protocol='date-grouped nested cross-validation', seed=SEED,
                  main_features=FEATURES, excluded_from_classifier=EXTRAS,
                  outer_folds=4, inner_folds=3, repeated_outer_splits=REPEATS,
                  bootstrap_date_replicates=B, within_date_permutations=P,
                  interval_level=.95, permutation_importance_repeats=20,
                  tuning_score='macro_f1', families=FAMILIES,
                  grids={k:grid for k,(_,grid) in models().items()},
                  primary_repeat=0, importance_and_shortlist_are_exploratory=True,
                  reporting_update='Post-review: display all repeat means/sample SD; original primary repeat remains diagnostic',
                  units='recorded units; Hz/s/pulses-per-s candidates are not confirmed by metadata',
                  bootstrap_scope='conditional on available dates and saved OOF predictions; no refitting',
                  no_later_problem_model_fitted=True)
    write_json(ROOT/'analysis_config.json', config)
    source = next(DATA.glob('Data01*'))
    df = pd.read_csv(source, encoding='utf-8-sig')
    assert set(df.CallType) == set(CLASSES) and df[FEATURES].notna().all().all()
    assert np.isfinite(df[FEATURES].to_numpy(float)).all()
    df.insert(0, 'row_id', np.arange(2, len(df)+2))
    # Preserve source strings: rounded duration values can create artificial rank ties.
    trace = pd.read_csv(source, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    trace.insert(0, 'row_id', np.arange(2, len(trace)+2))
    trace.to_csv(TABLES/'data01_trace.csv', index=False)
    describe(df)
    message('Descriptives saved; starting rank tests and date bootstrap')
    kw, pairwise, boot_indices = rank_tests(df)
    message('Rank tests saved; starting grouped nested classification')
    metrics, ci, importance = grouped_classification(df, boot_indices)
    class_intervals(df, boot_indices)
    fit_final_model(df)
    propagation, playback = context_tables()
    documents(df, kw, pairwise, metrics, ci, importance, propagation, playback)
    assert inputs == hash_inputs(), 'Input changed during analysis'
    write_json(ROOT/'warnings.json', WARNINGS)
    outputs = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(TABLES.iterdir()) if p.is_file()}
    manifest = dict(completed_at=datetime.now().astimezone().isoformat(),
                    python=platform.python_version(), packages={name:module.__version__ for name,module in
                    [('numpy',np),('pandas',pd),('scipy',scipy),('sklearn',sklearn)]},
                    inputs_sha256=inputs, originals_unchanged=True, table_sha256=outputs,
                    config='analysis_config.json', script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    n_calls=len(df), dates_n=df.Date.nunique(), class_counts=df.CallType.value_counts().to_dict(),
                    nested_cv_complete=True, figures_pending=True,
                    caveats=['Unknown individual identity', 'Source units not explicitly stated',
                             'Class-dependent structural missingness', 'No individual call linkage across datasets',
                             'Bootstrap intervals conditional, not full training uncertainty'])
    write_json(ROOT/'manifest.json', manifest)
    message('Analysis complete; all input hashes unchanged')
    print(metrics[metrics['repeat'] == 0].to_string(index=False), flush=True)
    print(kw[['feature','H','p_holm','p_date_perm_holm','epsilon2_rank']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
