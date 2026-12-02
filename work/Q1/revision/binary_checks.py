"""Exploratory Q1 binary checks added after seeing the three-class analysis.

Run from the repository root with python work/Q1/revision/binary_checks.py.
Original date/ inputs and the three-class deliverables are never modified.
"""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import platform
import sys
import warnings

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
Q1 = ROOT.parent
BASE = Q1.parent.parent
DATA = BASE / 'date'
OUT = ROOT / 'binary_outputs'
sys.path.insert(0, str(Q1))
from run_q1 import FEATURES, SEED, FAMILIES

TASKS = ['flat_vs_rest', 'mod_vs_rest', 'tv_vs_rest', 'mod_vs_tv']
REPEATS = 3
B = 2000


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def hashes():
    return {str(p.relative_to(BASE)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(DATA.iterdir()) if p.is_file()}


def models():
    return {
        'logistic': (Pipeline([('scale', StandardScaler()), ('model', LogisticRegression(
            class_weight='balanced', max_iter=5000, random_state=SEED, tol=1e-7))]),
            {'model__C': [.01, .1, 1., 10.]}),
        'lda': (Pipeline([('scale', StandardScaler()), ('model', LinearDiscriminantAnalysis(
            solver='lsqr', priors=[.5, .5]))]), {'model__shrinkage': ['auto', .2, .8]}),
        'forest': (Pipeline([('model', RandomForestClassifier(n_estimators=200,
            class_weight='balanced', max_features=1., n_jobs=1, random_state=SEED))]),
            {'model__max_depth': [3, 5], 'model__min_samples_leaf': [3, 6]}),
    }


def task_data(df, task):
    sub = df[df.CallType.isin(['mod', 'tv'])].copy() if task == 'mod_vs_tv' else df.copy()
    positive = task.split('_vs_')[0]
    return sub.reset_index(drop=True), (sub.CallType.to_numpy() == positive).astype(int)


def supported(splits, y, groups, nclass):
    return all(len(np.unique(y[a])) == len(np.unique(y[b])) == nclass
               and not set(groups[a]) & set(groups[b]) for a, b in splits)


def supported_splits(y, groups, nfold, seed, support_labels=None):
    rejected = []
    for offset in range(1000):
        actual = seed + offset
        splits = list(StratifiedGroupKFold(n_splits=nfold, shuffle=True, random_state=actual).split(
            np.zeros((len(y), 1)), y, groups))
        if supported(splits, y, groups, len(np.unique(y))) and (support_labels is None or
                all(supported([(a[mask[a]], b[mask[b]]) for a, b in splits], target, groups, 2)
                    for mask, target in support_labels)):
            assert sorted(np.concatenate([b for _, b in splits])) == list(range(len(y)))
            return splits, actual, rejected
        rejected.append(dict(seed=actual, reason='train/test label support only'))
    raise RuntimeError('No supported Date split found; do not use scores to choose a seed')


def outer_splits(df, nfold, repeat):
    y, g = df.CallType.to_numpy(), df.Date.to_numpy()
    check_labels = []
    for task in TASKS:
        mask = np.isin(y, ['mod', 'tv']) if task == 'mod_vs_tv' else np.ones(len(y), bool)
        check_labels.append((mask, (y == task.split('_vs_')[0]).astype(int)))
    source = 'three_class_StratifiedGroupKFold'
    rejected = []
    if nfold == 4:
        audit = pd.read_csv(Q1 / 'tables/fold_audit.csv')
        part = audit[audit['repeat'] == repeat].sort_values('fold')
        lookup = {int(r): i for i, r in enumerate(df.row_id)}
        splits = [(np.array([lookup[int(r)] for r in row.train_rows.split(';')]),
                   np.array([lookup[int(r)] for r in row.test_rows.split(';')])) for row in part.itertuples()]
        assert len(splits) == 4
        for (a, b), row in zip(splits, part.itertuples()):
            assert ';'.join(sorted(set(g[a]))) == row.train_dates
            assert ';'.join(sorted(set(g[b]))) == row.test_dates
        good = supported(splits, y, g, 3) and all(supported(
            [(a[mask[a]], b[mask[b]]) for a, b in splits], target, g, 2) for mask, target in check_labels)
        if good:
            return splits, int(part.outer_seed.iloc[0]), [], 'exact_three_class_fold_audit_reuse'
        rejected.append(dict(seed=int(part.outer_seed.iloc[0]), reason='saved outer split lacks binary support'))
        source = 'label_support_only_fallback_from_saved_audit'
    splits, actual, skipped = supported_splits(y, g, nfold, SEED + repeat, check_labels)
    return splits, actual, rejected + skipped, source


def fit_fold(df, task, nfold, repeat, fold, full_train, full_test, outer_seed, source):
    sub, y = task_data(df, task)
    index = {int(r): i for i, r in enumerate(sub.row_id)}
    a = np.array([index[int(r)] for r in df.iloc[full_train].row_id if int(r) in index])
    b = np.array([index[int(r)] for r in df.iloc[full_test].row_id if int(r) in index])
    x, groups = sub[FEATURES].to_numpy(float), sub.Date.to_numpy()
    assert supported([(a, b)], y, groups, 2)
    inner, inner_seed, rejected = supported_splits(y[a], groups[a], 3, SEED + repeat + 1000 + fold*100)
    tuned, scores, tuning, warning_rows = {}, {}, [], []
    for family, (model, grid) in models().items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            search = GridSearchCV(model, grid, scoring='f1_macro', cv=inner, refit=True,
                                  n_jobs=1, error_score='raise')
            search.fit(x[a], y[a])
        for w in caught:
            warning_rows.append(dict(task=task, outer_folds=nfold, repeat=repeat, fold=fold,
                                     model=family, category=w.category.__name__, message=str(w.message)))
            if issubclass(w.category, ConvergenceWarning):
                raise RuntimeError(f'Unresolved convergence warning: {family}')
        tuned[family], scores[family] = search.best_estimator_, float(search.best_score_)
        for i, params in enumerate(search.cv_results_['params']):
            tuning.append(dict(task=task, outer_folds=nfold, repeat=repeat, fold=fold, model=family,
                               params=json.dumps(params), inner_mean_macro_f1=search.cv_results_['mean_test_score'][i],
                               inner_sd_macro_f1=search.cv_results_['std_test_score'][i],
                               selected_within_family=i == search.best_index_))
        if 'scale' in search.best_estimator_.named_steps:
            scale = search.best_estimator_.named_steps['scale']
            assert int(scale.n_samples_seen_) == len(a)
            assert np.allclose(scale.mean_, x[a].mean(axis=0))
    chosen = max(FAMILIES, key=lambda name: scores[name])
    tuned['nested_selected'] = tuned[chosen]
    tuned['dummy'] = DummyClassifier(strategy='most_frequent').fit(x[a], y[a])
    rows = []
    for name, model in tuned.items():
        pred, prob = model.predict(x[b]), model.predict_proba(x[b])
        assert list(model.classes_) == [0, 1]
        assert np.isfinite(prob).all() and np.allclose(prob.sum(axis=1), 1)
        for k, idx in enumerate(b):
            rows.append(dict(task=task, outer_folds=nfold, repeat=repeat, repeat_seed=SEED+repeat,
                             fold=fold, model=name, row_id=int(sub.iloc[idx].row_id), Date=groups[idx],
                             true=int(y[idx]), pred=int(pred[k]), p_negative=prob[k, 0], p_positive=prob[k, 1]))
    audit = dict(task=task, outer_folds=nfold, repeat=repeat, fold=fold, outer_seed=outer_seed,
                 outer_source=source, inner_seed=inner_seed, inner_rejected_seeds=json.dumps(rejected),
                 train_n=len(a), test_n=len(b), train_negative=int((y[a] == 0).sum()),
                 train_positive=int(y[a].sum()), test_negative=int((y[b] == 0).sum()), test_positive=int(y[b].sum()),
                 selected_family=chosen, inner_family_scores=json.dumps(scores),
                 train_dates=';'.join(sorted(set(groups[a]))), test_dates=';'.join(sorted(set(groups[b]))),
                 train_rows=';'.join(map(str, sub.iloc[a].row_id)), test_rows=';'.join(map(str, sub.iloc[b].row_id)),
                 group_overlap_n=0, preprocessing_training_only=True)
    return rows, audit, tuning, warning_rows


def metrics(y, p):
    return dict(accuracy=accuracy_score(y, p), balanced_accuracy=balanced_accuracy_score(y, p),
                macro_f1=f1_score(y, p, labels=[0, 1], average='macro', zero_division=0))


def metrics_from_counts(counts):
    # Last dimension is [TN, FP, FN, TP]; shape may include bootstrap/repeat dimensions.
    tn, fp, fn, tp = np.moveaxis(counts.astype(float), -1, 0)
    return np.stack([(tn+tp)/(tn+fp+fn+tp), .5*(tn/(tn+fp)+tp/(tp+fn)),
                     .5*(2*tn/(2*tn+fn+fp)+2*tp/(2*tp+fn+fp))], axis=-1)


def bootstrap(oof):
    rows = []
    metric_names = ['accuracy', 'balanced_accuracy', 'macro_f1']
    for (task, nfold), block in oof.groupby(['task', 'outer_folds'], sort=False):
        dates = sorted(block.Date.unique())
        rng = np.random.default_rng(SEED + 7000 + TASKS.index(task)*100 + int(nfold))
        weights = rng.multinomial(len(dates), np.full(len(dates), 1/len(dates)), size=B)
        counts = {}
        for name in ['forest', 'nested_selected', 'dummy']:
            a = np.zeros((REPEATS, len(dates), 4), dtype=int)
            part = block[block.model == name]
            for repeat in range(REPEATS):
                for j, date in enumerate(dates):
                    sub = part[(part['repeat'] == repeat) & (part.Date == date)]
                    a[repeat, j] = np.bincount(2*sub.true.to_numpy()+sub.pred.to_numpy(), minlength=4)
            counts[name] = a
        baseline = np.einsum('bd,rdc->brc', weights, counts['dummy'])
        valid = np.all((baseline[..., 0]+baseline[..., 1] > 0) & (baseline[..., 2]+baseline[..., 3] > 0), axis=1)
        base_metrics = metrics_from_counts(baseline[valid]).mean(axis=1)
        for name in ['forest', 'nested_selected']:
            sample = np.einsum('bd,rdc->brc', weights, counts[name])[valid]
            sampled = metrics_from_counts(sample).mean(axis=1)
            point = metrics_from_counts(counts[name].sum(axis=1)).mean(axis=0)
            base_point = metrics_from_counts(counts['dummy'].sum(axis=1)).mean(axis=0)
            for j, metric in enumerate(metric_names):
                lo, hi = np.quantile(sampled[:, j], [.025, .975])
                glo, ghi = np.quantile(sampled[:, j] - base_metrics[:, j], [.025, .975])
                rows.append(dict(task=task, outer_folds=nfold, model=name, metric=metric,
                                 mean_repeat_metric=point[j], ci_low=lo, ci_high=hi,
                                 mean_improvement_vs_dummy=point[j]-base_point[j],
                                 improvement_ci_low=glo, improvement_ci_high=ghi,
                                 bootstrap_valid_n=int(valid.sum()), bootstrap_requested_n=B,
                                 interval_type='95% paired Date-cluster percentile; fixed OOF; metric averaged across 3 repeats'))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    before = hashes()
    write_json(OUT/'config.json', dict(status='Exploratory add-on after inspecting original three-class results',
        original_three_class_requirement_retained=True, user_authorized=True, features=FEATURES,
        tasks={t:dict(positive=t.split('_vs_')[0], negative=('tv' if t == 'mod_vs_tv' else 'other two classes'),
                      data='mod and tv only' if t == 'mod_vs_tv' else 'all original rows') for t in TASKS},
        outer_folds=[4, 5], repeats=REPEATS, seeds=[SEED+i for i in range(REPEATS)], inner_folds=3,
        tuning_metric='macro_f1', family_tie_order=FAMILIES, grids={k:g for k,(_,g) in models().items()},
        forest_trees=200, forest_class_weight='balanced', forest_max_features=1.,
        logistic_class_weight='balanced', lda_priors=[.5, .5],
        outer_rule='4-fold reuse original fold_audit train/test row IDs and Dates exactly if binary support valid; '
                   '5-fold SGKF on original 3-class y shared by all tasks, then restrict direct mod-vs-tv subset',
        support_rule='Change seed solely when train or test lacks required labels; never inspect scores',
        uncertainty='B=2000 paired Date cluster bootstrap, same resampled Dates for models and repeats; fixed OOF; '
                    'average complete-OOF metrics across repeats, not fold-level F1',
        caveats=['Exploratory; no claim of reproducing unknown user script or reported decimals',
                 'Date groups are not known animal identities; bootstrap does not include retraining uncertainty'],
        original_inputs_sha256_before=before))
    source = next(DATA.glob('Data01*'))
    df = pd.read_csv(source, encoding='utf-8-sig')
    df.insert(0, 'row_id', np.arange(2, len(df)+2))
    assert np.isfinite(df[FEATURES].to_numpy(float)).all()
    jobs, split_audit = [], []
    for nfold in [4, 5]:
        for repeat in range(REPEATS):
            splits, seed, rejected, provenance = outer_splits(df, nfold, repeat)
            split_audit.append(dict(outer_folds=nfold, repeat=repeat, seed=seed, source=provenance,
                                    rejected_seeds=rejected))
            for task in TASKS:
                for fold, (train, test) in enumerate(splits):
                    jobs.append((df, task, nfold, repeat, fold, train, test, seed, provenance))
    write_json(OUT/'outer_split_provenance.json', split_audit)
    print(f'{datetime.now().isoformat()} fitting {len(jobs)} binary outer-fold jobs', flush=True)
    results = Parallel(n_jobs=6, verbose=5)(delayed(fit_fold)(*job) for job in jobs)
    oof = pd.DataFrame([row for result in results for row in result[0]])
    audit = pd.DataFrame([result[1] for result in results])
    tuning = pd.DataFrame([row for result in results for row in result[2]])
    warning_rows = [row for result in results for row in result[3]]
    metric_rows = []
    for (task, nfold, repeat, model), part in oof.groupby(['task', 'outer_folds', 'repeat', 'model'], sort=False):
        expected, y = task_data(df, task)
        part = part.sort_values('row_id')
        assert part.row_id.tolist() == sorted(expected.row_id.tolist())
        assert part.row_id.nunique() == len(expected)
        assert np.array_equal(part.true.to_numpy(), y)
        assert np.allclose(part[['p_negative', 'p_positive']].sum(axis=1), 1)
        vals = metrics(part.true.to_numpy(), part.pred.to_numpy())
        confusion_metrics = metrics_from_counts(np.bincount(2*part.true.to_numpy()+part.pred.to_numpy(), minlength=4))
        assert np.allclose(list(vals.values()), confusion_metrics)
        metric_rows.append(dict(task=task, outer_folds=nfold, repeat=repeat, model=model, n=len(part), **vals))
    metric_table = pd.DataFrame(metric_rows)
    summary = metric_table.groupby(['task', 'outer_folds', 'model'])[['accuracy', 'balanced_accuracy', 'macro_f1']].agg(['mean', 'std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    ci = bootstrap(oof)
    for name, table in [('oof_predictions.csv', oof), ('fold_audit.csv', audit), ('inner_tuning.csv', tuning),
                        ('metrics_per_repeat.csv', metric_table), ('repeat_summary.csv', summary.reset_index()),
                        ('paired_date_bootstrap.csv', ci)]:
        table.to_csv(OUT/name, index=False, float_format='%.12g')
    after = hashes()
    assert before == after, 'Original input hash changed'
    write_json(OUT/'warnings.json', warning_rows)
    write_json(OUT/'manifest.json', dict(completed_at=datetime.now().astimezone().isoformat(),
        python=platform.python_version(), packages=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__),
        original_inputs_sha256_before=before, original_inputs_sha256_after=after, originals_unchanged=before == after,
        oof_coverage_and_probabilities_verified=True,
        outputs_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir()) if p.is_file()}))
    print(summary.to_string(), flush=True)
    print(f'{datetime.now().isoformat()} completed; originals unchanged', flush=True)


if __name__ == '__main__':
    main()
