"""Recompute repeat-level summaries and paired date bootstrap from saved OOF.

No classifiers are retrained and repetitions never expand the sample size.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'tables'
CLASSES = ['flat', 'mod', 'tv']
METRICS = ['accuracy', 'balanced_accuracy', 'macro_f1']
SEED = 20269928
N_BOOT = 2000


def scores(y, pred):
    cm = np.bincount(3*y+pred, minlength=9).reshape(3, 3)
    row, col = cm.sum(axis=1), cm.sum(axis=0)
    diag = np.diag(cm)
    return np.array([diag.sum()/cm.sum(), (diag/row).mean(),
                     np.divide(2*diag, row+col, out=np.zeros(3), where=(row+col)>0).mean()])


def main():
    data = pd.read_csv(TABLES/'oof_predictions.csv')
    names = sorted(data.model.unique())
    label_map = {label:i for i,label in enumerate(CLASSES)}
    ids = sorted(data.row_id.unique())
    repeats = sorted(data['repeat'].unique())
    reference = data[(data.model=='dummy') & (data['repeat']==repeats[0])].sort_values('row_id')
    y = reference.true.map(label_map).to_numpy()
    dates = reference.Date.to_numpy()
    predictions = {}
    per_repeat = []
    for name in names:
        arrays = []
        for repeat in repeats:
            sub = data[(data.model==name) & (data['repeat']==repeat)].sort_values('row_id')
            assert sub.row_id.tolist()==ids and np.array_equal(sub.true.map(label_map), y)
            p = sub.pred.map(label_map).to_numpy()
            arrays.append(p)
            values = scores(y, p)
            per_repeat.append(dict(model=name, repeat=int(repeat), n=len(y),
                                   **dict(zip(METRICS, values))))
        predictions[name] = np.array(arrays)
    groups = [np.flatnonzero(dates==date) for date in sorted(set(dates))]
    rng = np.random.default_rng(SEED)
    bootstrap = {name:[] for name in names}
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
        if len(np.unique(y[idx])) != len(CLASSES):
            continue
        for name in names:
            bootstrap[name].append(np.mean([scores(y[idx], pred[idx]) for pred in predictions[name]],axis=0))
    summaries, intervals, gaps = [], [], []
    base = np.array([scores(y,pred) for pred in predictions['dummy']])
    for name in names:
        values = np.array([scores(y,pred) for pred in predictions[name]])
        avg, sd = values.mean(axis=0), values.std(axis=0,ddof=1)
        row = dict(model=name, n=len(y), repeats=len(repeats))
        for j, metric in enumerate(METRICS):
            row.update({metric+'_mean':avg[j], metric+'_std':sd[j]})
            lo,hi=np.quantile(np.array(bootstrap[name])[:,j],[.025,.975])
            intervals.append(dict(model=name,metric=metric,value=avg[j],repeat_sd=sd[j],ci_low=lo,ci_high=hi,
                                  scope='95% date bootstrap of repeat-mean fixed OOF scores; no refitting'))
            if name!='dummy':
                delta=np.array(bootstrap[name])[:,j]-np.array(bootstrap['dummy'])[:,j]
                dlo,dhi=np.quantile(delta,[.025,.975])
                gaps.append(dict(model=name,metric=metric,mean_difference_vs_dummy=avg[j]-base[:,j].mean(),
                                 ci_low=dlo,ci_high=dhi,
                                 wins_across_repeats=int(np.sum(values[:,j]>base[:,j])), repeats=len(repeats)))
        summaries.append(row)
    pd.DataFrame(per_repeat).to_csv(TABLES/'review_repeat_metrics.csv',index=False,float_format='%.12g')
    pd.DataFrame(summaries).to_csv(TABLES/'cv_repeated_summary.csv',index=False,float_format='%.12g')
    pd.DataFrame(intervals).to_csv(TABLES/'cv_repeated_ci.csv',index=False,float_format='%.12g')
    pd.DataFrame(gaps).to_csv(TABLES/'cv_repeated_gap.csv',index=False,float_format='%.12g')
    old=pd.read_csv(TABLES/'split_stability.csv').set_index('model')
    for r in summaries:
        for metric in METRICS:
            assert np.isclose(r[metric+'_mean'],old.loc[r['model'],metric+'_mean'])
            assert np.isclose(r[metric+'_std'],old.loc[r['model'],metric+'_std'])
    (ROOT/'revision/repeated_summary_check.json').write_text(json.dumps(dict(
        means_and_sample_sd_match_original=True,n_independent_rows=len(y),n_dates=len(groups),
        repeats=len(repeats),seed=SEED,bootstrap_replicates=N_BOOT,
        valid_bootstrap_replicates=len(bootstrap['dummy']),
        counts_not_pooled_across_repeats=True),indent=2)+'\n')
    print(pd.DataFrame(summaries).to_string(index=False))
    print(pd.DataFrame(gaps).query('model=="forest"').to_string(index=False))


if __name__=='__main__':
    main()
