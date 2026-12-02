#!/usr/bin/env python3
"""Q2: observed correlation fidelity, not auditory recognition probability."""
from pathlib import Path
import argparse, hashlib, json, sys, time, platform, warnings
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import least_squares
from sklearn.isotonic import IsotonicRegression
import sklearn, statsmodels
from statsmodels.gam.api import GLMGam, BSplines
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent.parent
DATA=PROJECT/'date'
D=np.array([4,8,16,32,64,128,256.])
GRID=np.linspace(4,256,1009)  # .25 m numerical plotting grid, not measurement precision
CALLS=['flat','mod','tv']; METRICS=['spectrogram','spectrum','envelope']
MODELS=['isotonic','gam','exponential']; TAUS=[.3,.5,.7]
NUMERICAL_WARNINGS=[]
CFG={'seed':20261129,'bootstrap':1000,'thinning_repeats':200,'ci':[.025,.975],
     'gam_df':4,'gam_degree':3,'gam_alpha':.01,'isotonic_preference_rmse_tolerance':.01,
     'selection':'Global equal-curve mean interior leave-distance-out RMSE; candidates must be bounded and nonincreasing on full-fit grid; prefer isotonic if within 0.01 of best eligible.',
     'fidelity':'clip(mean correlation,0,1); all observed correlations nonnegative; not a probability',
     'radii':'prefix from 4 m continuously >= tau; equality at 256 counts within observed boundary; >256 only if strictly above',
     'interval_scope':'pointwise/conditional, fixed selected family; unknown recording dependencies not estimated',
     'missing_bounds':'unobserved correlations allowed [-1,1], moment bounds only, no filled records'}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def protected():
    paths=list(DATA.rglob('*'))+list((PROJECT/'work'/'Q1').rglob('*'))
    paths += [PROJECT/'2026 APMCM Problem C.pdf'] + [PROJECT/'work'/name for name in ['00_数据契约.md','02_官方方法对照.md','06_方案卡_第2问.md','文献/核心文献9篇_完整题录.csv']]
    return {str(p.relative_to(PROJECT)):sha(p) for p in paths if p.is_file()}
def table(name,rows):
    df=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(ROOT/'tables'/f'{name}.csv',index=False,float_format='%.12g');return df

def load():
    arrays={}; rows=[]; raw=[]
    for j,metric in enumerate(METRICS):
        for i,call in enumerate(CALLS):
            number=3+j*3+i
            files=list(DATA.glob(f'Data{number:02d}_*.csv'));assert len(files)==1
            f=files[0];df=pd.read_csv(f);assert list(df.columns)==[f'{int(x)}m' for x in D]
            assert len(df)==300
            vals=[]
            for col,d in zip(df.columns,D):
                a=df[col].dropna().to_numpy(float);assert len(a)>1 and np.all((a>=-1)&(a<=1))
                vals.append(a)
                rows.append(dict(call=call,metric=metric,distance_m=d,n=len(a),missing_n=len(df)-len(a),missing_rate=1-len(a)/len(df),mean=a.mean(),sd=a.std(ddof=1),median=np.median(a),minimum=a.min(),maximum=a.max(),source_file=f.name,source_column=col,source_rows='2:301 (1-based CSV lines; blanks excluded)'))
                for k,v in enumerate(df[col]):
                    if pd.notna(v):raw.append(dict(call=call,metric=metric,distance_m=d,correlation=v,source_file=f.name,source_column=col,csv_line=k+2))
            arrays[(call,metric)]=vals
    return arrays,table('distance_summary',rows),table('observations',raw)

def fit(model,x,y,n):
    if model=='isotonic':
        m=IsotonicRegression(increasing=False,y_min=0,y_max=1,out_of_bounds='clip').fit(x,y,sample_weight=n)
        return lambda z:m.predict(np.asarray(z)), {'knots':m.X_thresholds_.tolist(),'values':m.y_thresholds_.tolist()}
    if model=='gam':
        bs=BSplines((x/256)[:,None],df=[CFG['gam_df']],degree=[CFG['gam_degree']],knot_kwds=[{'lower_bound':0,'upper_bound':1}])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            m=GLMGam(y,exog=np.ones((len(x),1)),smoother=bs,alpha=CFG['gam_alpha'],var_weights=n).fit()
            edf=float(np.sum(m.edf))
        NUMERICAL_WARNINGS.extend({'model':'gam','message':str(w.message),'category':w.category.__name__,'training_distances':x.tolist()} for w in caught)
        if not np.all(np.isfinite(m.params)):raise RuntimeError('Nonfinite GAM parameters')
        return lambda z:m.predict(exog=np.ones((len(z),1)),exog_smooth=(np.asarray(z)/256)[:,None]), {'params':m.params.tolist(),'edf_sum':edf if np.isfinite(edf) else None}
    def pred(p,z):
        b,a,k=p;return b+(1-b)*a*np.exp(-k*(np.asarray(z)-4)/252)
    res=least_squares(lambda p:np.sqrt(n)*(pred(p,x)-y),[.05,.85,2.],bounds=([0,0,0],[1,1,100]),max_nfev=1000)
    if not res.success:raise RuntimeError(res.message)
    return lambda z:pred(res.x,z), {'params':res.x.tolist(),'success':bool(res.success)}

def radius(y,tau):
    # Prefix definition also handles a nonmonotone comparison curve honestly.
    if y[0]<tau:return 4.,'<4'
    inds=np.flatnonzero(y<tau)
    if not len(inds):return (256.,'>256') if y[-1]>tau+1e-12 else (256.,'within')
    k=int(inds[0]);x0,x1=GRID[k-1:k+1];a,b=y[k-1:k+1]
    return float(x0+(tau-a)*(x1-x0)/(b-a)),'within'

def main():
    global ROOT
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT);args=parser.parse_args()
    ROOT=args.output.resolve()
    started=time.time();before=protected()
    for folder in ['tables','figures']: (ROOT/folder).mkdir(parents=True,exist_ok=True)
    (ROOT/'analysis_config.json').write_text(json.dumps(CFG,indent=2))
    arrays,summary,raw=load();cv=[];params=[];predictions={};comparison=[]
    for (call,metric),arr in arrays.items():
        y=np.array([a.mean() for a in arr]);n=np.array([len(a) for a in arr])
        for model in MODELS:
            f,p=fit(model,D,y,n);g=f(GRID);predictions[call,metric,model]=g
            params.append(dict(call=call,metric=metric,model=model,parameters=p))
            for k,d in enumerate(D):
                keep=np.arange(7)!=k;ff,_=fit(model,D[keep],y[keep],n[keep]);v=float(ff([d])[0])
                cv.append(dict(call=call,metric=metric,model=model,held_distance_m=d,fold_type='interior' if 0<k<6 else 'endpoint_boundary',observed_mean=y[k],predicted_mean=v,n=n[k],squared_mean_error=(v-y[k])**2,raw_mse=float(np.mean((arr[k]-v)**2))))
            part=[r for r in cv if r['call']==call and r['metric']==metric and r['model']==model]
            comparison.append(dict(call=call,metric=metric,model=model,interior_rmse=np.sqrt(np.mean([r['squared_mean_error'] for r in part if r['fold_type']=='interior'])),all_distances_rmse=np.sqrt(np.mean([r['squared_mean_error'] for r in part])),increasing_steps=int(np.sum(np.diff(g)>1e-9)),out_of_bounds=int(np.sum((g<0)|(g>1))),training_mean_rmse=np.sqrt(np.mean((f(D)-y)**2))))
    comp=table('model_comparison',comparison);table('model_cv_predictions',cv)
    scores=comp.groupby('model').agg(score=('interior_rmse','mean'),increasing=('increasing_steps','sum'),outside=('out_of_bounds','sum')).reset_index()
    eligible=scores[(scores.increasing==0)&(scores.outside==0)]
    best=eligible.loc[eligible.score.idxmin(),'model'];iso=float(scores.loc[scores.model=='isotonic','score'].iloc[0])
    chosen='isotonic' if iso<=float(eligible.score.min())+CFG['isotonic_preference_rmse_tolerance'] else best
    table('model_global_scores',scores);print('Selected:',chosen, scores.to_dict('records'),flush=True)
    (ROOT/'model_parameters.json').write_text(json.dumps(params,indent=2))
    rng=np.random.default_rng(CFG['seed']);B=CFG['bootstrap'];boot={};bcmean={};curves={};curve_rows=[]
    for (call,metric),arr in arrays.items():
        n=np.array([len(a) for a in arr]);bm=np.column_stack([a[rng.integers(0,len(a),size=(B,len(a)))].mean(axis=1) for a in arr])
        bcmean[call,metric]=bm;bs=[]
        for y in bm:bs.append(fit(chosen,D,y,n)[0](GRID))
        bs=np.asarray(bs);boot[call,metric]=bs;g=predictions[call,metric,chosen];curves[call,metric]=g
        low,high=np.quantile(bs,CFG['ci'],axis=0)
        curve_rows.extend(dict(call=call,component=metric,distance_m=d,fidelity=v,conditional_low=l,conditional_high=h,model=chosen) for d,v,l,h in zip(GRID,g,low,high))
    np.savez_compressed(ROOT/'tables'/'bootstrap_means.npz',**{f'{c}_{m}':x for (c,m),x in bcmean.items()})
    # Store bootstrap radii rather than enormous grid replicates; family fixed after selection.
    radiusrows=[];bootrows=[];weightsrows=[];missingrows=[];dependrows=[]
    weights=[('equal',np.ones(3)/3)]+[(f'{m}_dominant',np.array([.5 if k==j else .25 for k in range(3)])) for j,m in enumerate(METRICS)]+[(f'drop_{m}',np.array([0 if k==j else .5 for k in range(3)])) for j,m in enumerate(METRICS)]
    bootradii={}
    for call in CALLS:
        mat=np.array([curves[call,m] for m in METRICS]);bm=np.array([boot[call,m] for m in METRICS])
        for method,g,bg in [('equal',mat.mean(axis=0),bm.mean(axis=0)),('weakest',mat.min(axis=0),bm.min(axis=0))]:
            lo,hi=np.quantile(bg,CFG['ci'],axis=0)
            curve_rows.extend(dict(call=call,component=method,distance_m=d,fidelity=v,conditional_low=l,conditional_high=h,model=chosen) for d,v,l,h in zip(GRID,g,lo,hi))
            for tau in TAUS:
                value,status=radius(g,tau);br=[radius(v,tau) for v in bg];nums=np.array([v[0] for v in br]);bootradii[call,method,tau]=nums
                lower,upper=np.quantile(nums,CFG['ci'])
                radiusrows.append(dict(call=call,aggregation=method,tau=tau,scenario={.3:'minimum_potential',.5:'intermediate',.7:'reliable_scenario'}[tau],radius_m=value,radius_status=status,radius_display=status if status!='within' else f'{value:.2f}',conditional_low_clipped_m=lower,conditional_high_clipped_m=upper,bootstrap_below4_rate=np.mean([s=='<4' for _,s in br]),bootstrap_above256_rate=np.mean([s=='>256' for _,s in br]),interval_note='conditional 95%; endpoints clipped, see replicate censor flags'))
                bootrows.extend(dict(call=call,aggregation=method,tau=tau,replicate=i,radius_clipped_m=v,status=s) for i,(v,s) in enumerate(br))
        for label,w in weights:
            g=w@mat
            for tau in TAUS:
                v,s=radius(g,tau);weightsrows.append(dict(call=call,scenario=label,tau=tau,weight_spectrogram=w[0],weight_spectrum=w[1],weight_envelope=w[2],radius_m=v,status=s))
        # Missingness bounds: moments of unobserved correlations [-1,1], not imputed records.
        for label,mode in [('observed_only','obs'),('missing_moment_lower','lo'),('missing_moment_upper','hi')]:
            vals=[]
            for m in METRICS:
                arr=arrays[call,m];n=np.array([len(a) for a in arr]);y=np.array([a.mean() for a in arr])
                if mode!='obs':y=np.clip((n*y+(300-n)*(-1 if mode=='lo' else 1))/300,0,1)
                vals.append(fit(chosen,D,y,n)[0](GRID))
            vals=np.array(vals)
            for method,g in [('equal',vals.mean(0)),('weakest',vals.min(0))]:
                for tau in TAUS:
                    v,s=radius(g,tau);missingrows.append(dict(call=call,scenario=label,aggregation=method,tau=tau,replicate=-1,radius_m=v,status=s,n_per_cell='observed n; moment-bound sensitivity, no imputation'))
        # Delete observed values to equalize n within call, across indicators/distances.
        target=min(len(a) for m in METRICS for a in arrays[call,m])
        for b in range(CFG['thinning_repeats']):
            vals=[]
            for m in METRICS:
                y=np.array([rng.choice(a,target,replace=False).mean() for a in arrays[call,m]])
                vals.append(fit(chosen,D,y,np.repeat(target,7))[0](GRID))
            vals=np.array(vals)
            for method,g in [('equal',vals.mean(0)),('weakest',vals.min(0))]:
                for tau in TAUS:
                    v,s=radius(g,tau);missingrows.append(dict(call=call,scenario='balanced_observed_deletion',aggregation=method,tau=tau,replicate=b,radius_m=v,status=s,n_per_cell=str(target)))
        # Perfectly aligned marginal mean errors: dependence stress, not another confidence interval.
        aligned=[]
        for m in METRICS:
            sortedmeans=np.sort(bcmean[call,m],axis=0);n=np.array([len(a) for a in arrays[call,m]])
            aligned.append(np.array([fit(chosen,D,y,n)[0](GRID) for y in sortedmeans]))
        aligned=np.array(aligned)
        for method,bg in [('equal',aligned.mean(0)),('weakest',aligned.min(0))]:
            for tau in TAUS:
                nums=[radius(g,tau)[0] for g in bg];lo,hi=np.quantile(nums,CFG['ci'])
                dependrows.append(dict(call=call,aggregation=method,tau=tau,scenario='aligned_marginal_errors',low_m=lo,high_m=hi,note='dependence stress only; no measured joint covariance'))
        print('Bootstrap and sensitivities:',call,flush=True)
    radii=pd.DataFrame(radiusrows);wt=pd.DataFrame(weightsrows);missing=pd.DataFrame(missingrows);dep=pd.DataFrame(dependrows)
    for i,r in radii.iterrows():
        candidates=[r.conditional_low_clipped_m,r.conditional_high_clipped_m]
        z=missing[(missing.call==r.call)&(missing.aggregation==r.aggregation)&(missing.tau==r.tau)];candidates+=z.radius_m.tolist()
        z=dep[(dep.call==r.call)&(dep.aggregation==r.aggregation)&(dep.tau==r.tau)];candidates+=z.low_m.tolist()+z.high_m.tolist()
        if r.aggregation=='equal':candidates+=wt[(wt.call==r.call)&(wt.tau==r.tau)].radius_m.tolist()
        radii.loc[i,'sensitivity_low_clipped_m']=min(candidates);radii.loc[i,'sensitivity_high_clipped_m']=max(candidates)
    table('fidelity_curves',curve_rows);table('radius_estimates',radii);table('bootstrap_radii',bootrows)
    table('sensitivity_weights',wt);table('sensitivity_missing',missing);table('sensitivity_dependence',dep)
    render(summary,curves,radii,comp,predictions)
    report(summary,radii,scores,chosen)
    after=protected();assert before==after,'Protected input or Q1 changed'
    (ROOT/'numerical_warnings.json').write_text(json.dumps({'warnings':NUMERICAL_WARNINGS,'note':'statsmodels fitting diagnostics retained; finite parameters and prediction checks required; not suppressed as evidence'},indent=2))
    outputs={str(f.relative_to(ROOT)):sha(f) for f in ROOT.rglob('*') if f.is_file() and f.suffix in ['.csv','.npz','.png','.pdf','.svg','.md','.json'] and f.name not in ['manifest.json','audit_q2.json','Q2_自检.md','reproducibility_check.json','figure_QA.json']}
    manifest={'started_unix':started,'elapsed_seconds':time.time()-started,'config':CFG,'selected_model':chosen,'input_and_Q1_sha256':before,'protected_unchanged':before==after,'output_hashes':outputs,'environment':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'statsmodels':statsmodels.__version__,'matplotlib':matplotlib.__version__},'no_R_replication':True,'no_imputation':True,'code_hashes':{f.name:sha(f) for f in Path(__file__).parent.glob('*.py')}}
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(radii[['call','aggregation','tau','radius_display','conditional_low_clipped_m','conditional_high_clipped_m']].to_string(index=False),flush=True)


def render(summary,curves,radii,comp,predictions):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':170})
    colors={'flat':'#0072B2','mod':'#D55E00','tv':'#009E73'}
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf','svg']:fig.savefig(ROOT/'figures'/f'{name}.{ext}',bbox_inches='tight')
        plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,m in zip(axs,METRICS):
        for c in CALLS:
            s=summary[(summary.call==c)&(summary.metric==m)]
            ax.errorbar(s.distance_m,s['mean'],yerr=s.sd,fmt='o',ms=3,capsize=2,color=colors[c],label=c)
            ax.plot(GRID,curves[c,m],color=colors[c])
        ax.set(xlabel='Distance (m)',title=m.capitalize(),xscale='log',ylim=(-.02,1.03));ax.set_xticks(D,labels=D.astype(int))
    axs[0].set_ylabel('Correlation: observed mean ± sample SD');axs[-1].legend(title='Call');save(fig,'q2_01_fidelity_distance')
    fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,c in zip(axs,CALLS):
        mat=np.array([curves[c,m] for m in METRICS]);ax.plot(GRID,mat.mean(0),label='Equal weights',color=colors[c]);ax.plot(GRID,mat.min(0),'--',color=colors[c],label='Weakest indicator')
        for tau in TAUS:
            ax.axhline(tau,c='.65',lw=.7);r=radii[(radii.call==c)&(radii.aggregation=='equal')&(radii.tau==tau)].iloc[0]
            if r.radius_status=='within':ax.plot(r.radius_m,tau,'o',color=colors[c],ms=4)
        ax.set(title=c,xlabel='Distance (m)',ylim=(0,1),xlim=(4,256))
    axs[0].set_ylabel('Composite fidelity F(d), not probability');axs[-1].legend();save(fig,'q2_02_composite_thresholds')
    fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,tau in zip(axs,TAUS):
        for i,c in enumerate(CALLS):
            for method,offset,marker in [('equal',-.12,'o'),('weakest',.12,'s')]:
                r=radii[(radii.call==c)&(radii.aggregation==method)&(radii.tau==tau)].iloc[0];x=i+offset
                ax.plot([x,x],[r.sensitivity_low_clipped_m,r.sensitivity_high_clipped_m],color=colors[c],alpha=.22,lw=8)
                ax.plot([x,x],[r.conditional_low_clipped_m,r.conditional_high_clipped_m],color=colors[c],lw=2)
                ax.plot(x,r.radius_m,marker,color=colors[c]);
                if r.radius_status!='within':ax.annotate(r.radius_status,(x,r.radius_m),xytext=(2,5),textcoords='offset points',fontsize=8)
        ax.set(title=f'Scenario threshold = {tau}',xticks=range(3),xticklabels=CALLS,ylim=(0,275))
    axs[0].set_ylabel('Radius (m), clipped to observed domain')
    fig.text(.5,-.02,'Circle: equal weights; square: weakest. Thin: conditional 95%; thick pale: sensitivity envelope (not CI).',ha='center',fontsize=9)
    save(fig,'q2_03_radius_intervals')
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for i,model in enumerate(MODELS):
        v=comp[comp.model==model];axs[0].bar(i,v.interior_rmse.mean(),color=['#0072B2','#CC79A7','#D55E00'][i]);axs[0].scatter(np.repeat(i,len(v)),v.interior_rmse,c='k',s=10)
    axs[0].set(xticks=range(3),xticklabels=MODELS,ylabel='Interior leave-distance-out RMSE',xlabel='Model (dots: nine curves)')
    for c in CALLS:
        s=summary[(summary.call==c)&(summary.metric=='spectrogram')]
        for model,style in zip(MODELS,['-','--',':']):
            g=predictions[c,'spectrogram',model];axs[1].plot(D,s['mean'].to_numpy()-np.interp(D,GRID,g),style,color=colors[c],label=f'{c}/{model}')
    axs[1].axhline(0,c='.6',lw=.7);axs[1].set(xlabel='Distance (m)',ylabel='Spectrogram mean residual');axs[1].legend(fontsize=6,ncol=2);save(fig,'q2_04_model_residuals')


def report(summary,radii,scores,chosen):
    def line(c,method,t):
        r=radii[(radii.call==c)&(radii.aggregation==method)&(radii.tau==t)].iloc[0]
        return f'{r.radius_display} [{r.conditional_low_clipped_m:.1f},{r.conditional_high_clipped_m:.1f}]'
    rows='\n'.join(f'|{c}|{line(c,"equal",.3)}|{line(c,"equal",.7)}|{line(c,"weakest",.3)}|{line(c,"weakest",.7)}|' for c in CALLS)
    ranking=radii[(radii.aggregation=='equal')&(radii.tau==.3)].sort_values('radius_m',ascending=False).call.tolist()
    text=f'''# 第二问结果

主模型{chosen}；最低/可靠两档仅为τ=0.3/0.7情景，不是实测识别概率或听觉极限。等权最低档半径排序为{' > '.join(ranking)}，只描述本工作指标。

|叫声|等权最低|等权可靠|最弱最低|最弱可靠|
|---|---|---|---|---|
{rows}

单位m，括号为95%条件重采样区间；<4或>256为观测域外界限，区间端点截在4–256，须结合[越界比例](tables/radius_estimates.csv)读。τ=0.5及全部半径、包络另见该表。

[原始汇总](tables/distance_summary.csv)与[图1](figures/q2_01_fidelity_distance.pdf)展示均值±样本SD，不是均值区间。包络偏低会压缩最弱指标半径；近距离局部升高不能靠平滑隐去，[图4](figures/q2_04_model_residuals.pdf)保留残差。[图2](figures/q2_02_composite_thresholds.pdf)与[图3](figures/q2_03_radius_intervals.pdf)给交点及区间。

权重、删指标、缺测边界/随机删减及依赖压力见tables/sensitivity_*.csv；包络不是置信区间。缺测边界仅改变未知均值的允许范围，不填原数据。缺录音ID，区间不能称总体置信区间，不支持真实听觉阈值或声学到行为因果。未使用水声/铁路参数。
'''
    (ROOT/'Q2_结果报告.md').write_text(text)
    values='；'.join(f'{r.model}={r.score:.4f}' for r in scores.itertuples())
    text=f'''# 第二问方法与复现

Data03–11逐列取有效值，均值与样本SD按Code2口径；保真度为非负相关均值的有界工作指标。没有跨文件按行配对。输入文件哈希见 manifest。

比较加权有界单调回归、Gaussian GAM（三次B样条df=4、固定α=0.01）及b+(1−b)a exp[−k(d−4)/252]（b/a∈[0,1],k≥0）。以有效量为权重，Gaussian拟合均值的参数目标等价于全部点；GAM惩罚和基函数不同，不声称复现R的s(x,k=3)。

内侧留一距离RMSE跨曲线均值：{values}。端点留出另报，单调回归用边界保持，不当域外预测。候选须全域有界不增；单调模型距最优可用模型RMSE不超过预设0.01时优先，选{chosen}，见[比较表](tables/model_comparison.csv)。不把训练残差当验证。

等权F为三曲线平均，保守口径取最小；半径为从4m起持续≥τ的边界。数值网格步长仅计算精度，不是测距精度。B={CFG['bootstrap']}次距离内重采样，固定模型族，95%分位区间仅条件于独立相关值；另对齐边际误差作依赖压力。权重/删指标、未知相关[-1,1]均值边界及{CFG['thinning_repeats']}次平衡随机删减单列，不插补。配置、种子、公式与边界见analysis_config.json和脚本。

根目录复现：
```
python work/Q2/run_q2.py
python work/Q2/revise_q2_reporting.py
```
GAM有效自由度诊断非有限，已记numerical_warnings.json；仅比较有限点预测，不用其推断区间。文献只作背景，不搬参数；区间不含模型选择。
'''
    (ROOT/'Q2_方法与复现.md').write_text(text)

if __name__=='__main__':main()
