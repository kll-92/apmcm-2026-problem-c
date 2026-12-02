"""Reporting-only revision: evaluate saved model parameters; never fit or select."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from statsmodels.gam.api import BSplines
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
D=np.array([4,8,16,32,64,128,256.]);G=np.arange(4,256.25,.25)
CALLS=['flat','mod','tv'];METRICS=['spectrogram','spectrum','envelope'];MODELS=['isotonic','gam','exponential'];TS=[.3,.5,.7]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def cross(y,t):
 if y[0]<t:return 4.,'<4'
 ids=np.flatnonzero(y<t)
 if not len(ids):return 256.,'>256' if y[-1]>t+1e-12 else 'within'
 k=ids[0];return float(G[k-1]+(t-y[k-1])*.25/(y[k]-y[k-1])),'within'
def text(v,s):return s if s!='within' else f'{v:.1f}'
def boundtext(lo,hi,statuses):
 if all(s=='<4' for s in statuses):return '<4'
 if all(s=='>256' for s in statuses):return '>256'
 a='<4' if '<4' in statuses else f'{lo:.1f}'
 b='>256' if '>256' in statuses else f'{hi:.1f}'
 return f'{a}–{b}'
def curves():
 cfg=json.loads((P/'analysis_config.json').read_text());rows=json.loads((P/'model_parameters.json').read_text());out={}
 bs=BSplines((D/256)[:,None],df=[cfg['gam_df']],degree=[cfg['gam_degree']],knot_kwds=[{'lower_bound':0,'upper_bound':1}]);design=np.column_stack([np.ones(len(G)),bs.transform((G/256)[:,None])])
 for r in rows:
  p=r['parameters'];m=r['model']
  if m=='isotonic':y=np.interp(G,p['knots'],p['values'])
  elif m=='gam':y=design@np.array(p['params'])
  else:
   b,a,k=p['params'];y=b+(1-b)*a*np.exp(-k*(G-4)/252)
  assert np.isfinite(y).all();out[r['call'],r['metric'],m]=y
 return out

def main():
 inputs = [
  'analysis_config.json', 'model_parameters.json', 'tables/radius_estimates.csv',
  'tables/sensitivity_missing.csv', 'tables/sensitivity_weights.csv',
  'tables/sensitivity_dependence.csv', 'tables/bootstrap_radii.csv',
 ]
 frozen = {name: sha(P / name) for name in inputs}
 c=curves();rows=[]
 for model in MODELS:
  for call in CALLS:
   mat=np.array([c[call,m,model] for m in METRICS])
   for agg,y in [('equal',mat.mean(0)),('weakest',mat.min(0))]:
    for tau in TS:
     v,s=cross(y,tau);rows.append(dict(model=model,call=call,aggregation=agg,tau=tau,radius_clipped_m=v,radius_status=s,radius_display=text(v,s),scope='saved full-fit model; no refit; not a confidence interval'))
 family=pd.DataFrame(rows);assert len(family)==54
 family.to_csv(P/'tables/model_family_radius_sensitivity.csv',index=False,float_format='%.12g')
 old=pd.read_csv(P/'tables/radius_estimates.csv');missing=pd.read_csv(P/'tables/sensitivity_missing.csv');weights=pd.read_csv(P/'tables/sensitivity_weights.csv');dep=pd.read_csv(P/'tables/sensitivity_dependence.csv');boot=pd.read_csv(P/'tables/bootstrap_radii.csv')
 mainrows=[];bounds=[];assumptions=[]
 for r in old.itertuples():
  key=(family.call==r.call)&(family.aggregation==r.aggregation)&(family.tau==r.tau);f=family[key]
  b=boot[(boot.call==r.call)&(boot.aggregation==r.aggregation)&(boot.tau==r.tau)]
  ci=boundtext(r.conditional_low_clipped_m,r.conditional_high_clipped_m,b.status.tolist())
  if r.radius_status=='<4':ci='<4' # no fake [4,4]; fraction is separately reported
  if r.radius_status=='>256':ci='>256'
  mainrows.append(dict(call=r.call,aggregation=r.aggregation,tau=r.tau,point=text(r.radius_m,r.radius_status),conditional_95=ci,model_family_range=boundtext(f.radius_clipped_m.min(),f.radius_clipped_m.max(),f.radius_status.tolist()),below4_rate=r.bootstrap_below4_rate,above256_rate=r.bootstrap_above256_rate,model_family_min_clipped_m=f.radius_clipped_m.min(),model_family_max_clipped_m=f.radius_clipped_m.max(),note='conditional interval excludes model-family and missingness uncertainty'))
  z=missing[(missing.call==r.call)&(missing.aggregation==r.aggregation)&(missing.tau==r.tau)]
  lo=z[z.scenario=='missing_moment_lower'].iloc[0];hi=z[z.scenario=='missing_moment_upper'].iloc[0]
  bounds.append(dict(title='identification bound under adversarial missingness',call=r.call,aggregation=r.aggregation,tau=r.tau,lower_clipped_m=lo.radius_m,upper_clipped_m=hi.radius_m,lower_status=lo.status,upper_status=hi.status,bound_display=boundtext(lo.radius_m,hi.radius_m,[lo.status,hi.status]),scope='fixed isotonic family and monotone projection; unknown correlations in [-1,1]; not confidence interval; no imputed records'))
  vals=[r.conditional_low_clipped_m,r.conditional_high_clipped_m]
  vals+=z[z.scenario=='balanced_observed_deletion'].radius_m.tolist()
  dp=dep[(dep.call==r.call)&(dep.aggregation==r.aggregation)&(dep.tau==r.tau)];vals+=dp.low_m.tolist()+dp.high_m.tolist()
  if r.aggregation=='equal':vals+=weights[(weights.call==r.call)&(weights.tau==r.tau)].radius_m.tolist()
  assumptions.append(dict(call=r.call,aggregation=r.aggregation,tau=r.tau,lower_clipped_m=min(vals),upper_clipped_m=max(vals),scope='weight,drop-indicator,balanced deletion,dependence stress,conditional bootstrap; EXCLUDES adversarial missingness and model families'))
 view=pd.DataFrame(mainrows);view.to_csv(P/'tables/main_radius_table.csv',index=False)
 pd.DataFrame(bounds).to_csv(P/'tables/identification_bound_adversarial_missingness.csv',index=False,float_format='%.12g')
 pd.DataFrame(assumptions).to_csv(P/'tables/assumption_sensitivity_ranges.csv',index=False,float_format='%.12g')
 # Identify ordering changes without assuming the desired conclusion.
 ranks=[]
 for (model,agg,tau),z in family.groupby(['model','aggregation','tau']):
  z=z.set_index('call');ranks.append(dict(model=model,aggregation=agg,tau=tau,flat_shortest=bool(z.loc['flat','radius_clipped_m']<=z.radius_clipped_m.min()+1e-9),tv_minus_mod_m=float(z.loc['tv','radius_clipped_m']-z.loc['mod','radius_clipped_m'])))
 (P/'revision').mkdir(exist_ok=True)
 (P/'revision/rank_checks.json').write_text(json.dumps(ranks,indent=2))
 # Main report: equal-weight view, all aggregations and censor rates in machine-readable table.
 lines=[]
 for r in view[(view.aggregation=='equal')&view.tau.isin([.3,.7])].itertuples():lines.append(f'|{r.call}/{r.tau}|{r.point}|{r.conditional_95}|{r.model_family_range}|')
 report='''# 第二问结果（修订）

flat 明显最短；mod 与 tv 接近，排序不稳健。这是情景判断，不保证各口径严格同序；主模型/τ未改，相关度非识别概率。

等权口径，单位m；τ=.3/.7分别为最低/严格情景：

|叫声/τ|点估计|条件95%|模型族范围|
|---|---|---|---|
'''+ '\n'.join(lines)+'''

模型族范围为三模型极差，非95%区间。[全口径主表](tables/main_radius_table.csv)含τ=.5、最弱指标和below4 rate；域外只写<4或>256。

缺测最坏边界另见[identification bound under adversarial missingness](tables/identification_bound_adversarial_missingness.csv)：未知相关允许[-1,1]，固定单调投影，不插补，不称sensitivity envelope。[其余假设范围](tables/assumption_sensitivity_ranges.csv)另列权重/删指标、随机删减和依赖压力；旧合并包络仅作历史诊断。

[图3](figures/q2_03_radius_intervals.pdf)分开条件区间/模型族范围。图1为均值±样本SD；图4右栏仅spectrogram代表性残差，全指标误差见model_comparison.csv。

条件区间仅基于距离内独立重采样、固定模型族；缺录音ID，不能称总体置信区间。不能确定真实听觉阈值或声学到行为因果。
'''
 (P/'Q2_结果报告.md').write_text(report)
 fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True);colors={'flat':'#0072B2','mod':'#D55E00','tv':'#009E73'}
 for ax,tau in zip(axs,TS):
  for i,call in enumerate(CALLS):
   for agg,off,mark in [('equal',-.12,'o'),('weakest',.12,'s')]:
    r=old[(old.call==call)&(old.aggregation==agg)&(old.tau==tau)].iloc[0];f=family[(family.call==call)&(family.aggregation==agg)&(family.tau==tau)];x=i+off
    ax.plot([x,x],[f.radius_clipped_m.min(),f.radius_clipped_m.max()],c=colors[call],alpha=.25,lw=9)
    if r.radius_status=='within':
     ax.plot([x,x],[r.conditional_low_clipped_m,r.conditional_high_clipped_m],c=colors[call],lw=2)
     ax.plot(x,r.radius_m,mark,c=colors[call])
    else:
     ax.plot(x,r.radius_m,'v' if r.radius_status=='<4' else '^',c=colors[call]);ax.annotate(r.radius_status,(x,r.radius_m),xytext=(1,6),textcoords='offset points',fontsize=8)
  ax.set(title=f'Scenario threshold = {tau}',xticks=range(3),xticklabels=CALLS,ylim=(0,275))
 axs[0].set_ylabel('Radius (m), domain-censored')
 fig.text(.5,-.01,'Circle: equal; square: weakest. Thin: conditional 95%; pale: model family range (not CI). Triangle: censored.',ha='center',fontsize=9)
 fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(P/'figures'/f'q2_03_radius_intervals.{ext}',dpi=170,bbox_inches='tight')
 plt.close(fig)
 assert all(sha(P/f)==h for f,h in frozen.items())
 manifest=json.loads((P/'manifest.json').read_text())
 manifest['reporting_revision']={'script':'revise_q2_reporting.py','no_main_pipeline_rerun':True,'no_model_reselection':True}
 for f in list((P/'tables').iterdir())+list((P/'figures').iterdir())+[P/'Q2_结果报告.md',P/'Q2_方法与复现.md',P/'Q2_图注.md']:
  if f.is_file():manifest['output_hashes'][str(f.relative_to(P))]=sha(f)
 manifest['code_hashes']={f.name:sha(f) for f in P.glob('*.py')}
 (P/'manifest.json').write_text(json.dumps(manifest,indent=2))
 print(view.to_string(index=False));print('report characters',len(report))
if __name__=='__main__':main()
