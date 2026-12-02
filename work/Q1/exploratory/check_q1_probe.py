#!/usr/bin/env python3
"""Independently verify the published exploratory Q1 probe tables."""
import hashlib
import json
import os
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
Q1 = HERE.parent
DATA = Q1.parent.parent / 'date/Data01_AfricanPenguins_seasurface_calls_acoustics.csv'
FEATURES = ['Duration', 'F01', 'Fpeak', 'Q25', 'Q50', 'Q75']
SEEDS = {'0-4': range(5), '20261128+': range(20261128, 20261133)}
TASKS = {'flat vs tv': ('flat', 'tv'), 'mod vs tv': ('mod', 'tv'),
         'flat vs mod': ('flat', 'mod'), 'tv vs rest': ('tv', 'flat', 'mod')}


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))


def splits(features, labels, groups, seed):
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    return list(cv.split(features, labels, groups))


def binary_scores(data):
    for seed_set, seeds in SEEDS.items():
        for name, classes in TASKS.items():
            subset = data.loc[data.CallType.isin(classes)]
            x = subset[FEATURES]
            y = subset.CallType.eq(classes[0]).to_numpy(int)
            for date_format in ('calendar_date', 'csv_string'):
                group = subset[date_format].to_numpy()
                for scheme in ('task_specific', 'shared_three_class'):
                    for seed in seeds:
                        if scheme == 'task_specific':
                            folds = splits(x, y, group, seed)
                        else:
                            by_row = np.full(len(data), -1)
                            for k, (_, test) in enumerate(
                                splits(data[FEATURES], data.CallType, data[date_format], seed)
                            ):
                                by_row[test] = k
                            selected = by_row[subset.index]
                            folds = [(np.flatnonzero(selected != k), np.flatnonzero(selected == k))
                                     for k in range(3)]
                        probabilities = np.full(len(subset), np.nan)
                        assigned = np.zeros(len(subset), dtype=int)
                        for train, test in folds:
                            assert set(group[train]).isdisjoint(group[test])
                            model = logit().fit(x.iloc[train], y[train])
                            probabilities[test] = model.predict_proba(x.iloc[test])[:, 1]
                            assigned[test] += 1
                        assert (assigned == 1).all()
                        yield dict(task=name, seed_set=seed_set, seed=seed, date_format=date_format,
                                   split_scheme=scheme, n=len(subset), n_pos=int(y.sum()),
                                   auc=roc_auc_score(y, probabilities))


def multiclass_scores(data):
    estimators = {
        'logit': logit(),
        'rf': RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=0),
        'et': ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, random_state=0),
        'gb': GradientBoostingClassifier(random_state=0),
    }
    x, y, groups = data[FEATURES], data.CallType.to_numpy(), data.calendar_date.to_numpy()
    for seed in SEEDS['0-4']:
        folds = splits(x, y, groups, seed)
        for name, model in estimators.items():
            predictions = np.empty_like(y)
            assigned = np.zeros(len(data), dtype=int)
            for train, test in folds:
                assert set(groups[train]).isdisjoint(groups[test])
                predictions[test] = clone(model).fit(x.iloc[train], y[train]).predict(x.iloc[test])
                assigned[test] += 1
            assert (assigned == 1).all()
            yield dict(model=name, seed=seed, acc=accuracy_score(y, predictions),
                       bal=balanced_accuracy_score(y, predictions),
                       f1=f1_score(y, predictions, average='macro'))


def compare(actual, expected, keys, values):
    left = pd.read_csv(expected).set_index(keys).sort_index()
    right = actual.set_index(keys).sort_index()
    assert right.index.is_unique and left.index.equals(right.index)
    errors = (right[values] - left[values]).abs()
    np.testing.assert_allclose(right[values], left[values], atol=1e-12, rtol=0)
    return {'rows': len(left), 'max_absolute_error': float(errors.max().max())}


def main():
    data = pd.read_csv(DATA)
    data['calendar_date'] = pd.to_datetime(data.Date, format='%d/%m/%Y')
    data['csv_string'] = data.Date
    counts = data.groupby('CallType').size().to_dict()
    assert counts == {'flat': 44, 'mod': 40, 'tv': 24}

    binary = pd.DataFrame(binary_scores(data))
    keys = ['task', 'seed_set', 'date_format', 'split_scheme', 'n', 'n_pos']
    binary_summary = binary.groupby(keys).auc.agg(auc='mean', auc_min='min', auc_max='max').reset_index()
    multi = pd.DataFrame(multiclass_scores(data))
    multi_summary = (multi.groupby('model')
                     .agg(acc=('acc', 'mean'), acc_min=('acc', 'min'), acc_max=('acc', 'max'),
                          bal=('bal', 'mean'), f1=('f1', 'mean')).reset_index())
    binary_file = Q1 / 'tables/exploratory_binary_summary.csv'
    multiclass_file = Q1 / 'tables/exploratory_multiclass_summary.csv'
    binary_result = compare(binary_summary, binary_file, keys,
                            ['auc', 'auc_min', 'auc_max'])
    multi_result = compare(multi_summary, multiclass_file, ['model'],
                           ['acc', 'acc_min', 'acc_max', 'bal', 'f1'])
    audit = {'binary': binary_result, 'multiclass': multi_result,
             'data_sha256': hashlib.sha256(DATA.read_bytes()).hexdigest()}
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == '__main__':
    main()
