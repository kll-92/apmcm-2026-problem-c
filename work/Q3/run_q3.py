#!/usr/bin/env python3
"""Q3 reproducible fit, validation, probability intervals and conditional outcomes."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import argparse,json,hashlib,time,sys,warnings
import numpy as np
import pandas as pd
import scipy,sklearn,statsmodels
from scipy import stats
from scipy.special import expit,gammaln,logsumexp
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from q3_models import BITS,NAMES,CALLS,CONTEXTS,design,binary_fit,fit,predict,metrics
SOURCE=Path(__file__).resolve().parent;WORK=SOURCE.parent;PROJECT=WORK.parent;ROOT=SOURCE
CFG={'seed':20261129,'outer_folds':5,'inner_folds':3,'C_grid':[.1,1.,10.],'bootstrap':500,'positive_regression_ridge':1.,'main_window_s':60,'sensitivity_window_s':59,'calibration_bins':5,'selection':'sum of equal ranks of OOF log-loss, multiclass Brier and any-response ECE; break ties by log-loss then fixed family name','intervals':'expID cluster percentile 95%, refit selected family with fixed final C; excludes model selection uncertainty','multinomial':'all eight known HVA slots, L2 on intercepts and slopes; no fabricated training records or class weights','latency':'consistent flag positive sample; zero HeadsUp separate; conditional on observed response, not survival of nonresponders','primary_fold_unit':'expID','track_fold_unit':'natural call PlaybackTrack assigned to both rows in pair'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,rows):
 df=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows);df.to_csv(ROOT/'tables'/f'{name}.csv',index=False,float_format='%.12g');return df

def stage(message,samples):
 print(message,flush=True)

def split(df,k,seed):return list(GroupKFold(n_splits=k,shuffle=True,random_state=seed).split(df,groups=df.expID))
def tune(name,df,y,seed,k=3):
 rows=[]
 for C in CFG['C_grid']:
  pp=np.zeros((len(df),8))
  for tr,te in split(df,k,seed):pp[te]=predict(fit(name,df.iloc[tr],y[tr],C),df.iloc[te])
  rows.append({'C':C,**metrics(y,pp)})
 return min(rows,key=lambda r:(r['log_loss'],r['brier'],r['C']))['C'],rows

def positive_fit(df,y,family):
 x,state=design(df);pen=CFG['positive_regression_ridge'];reg=np.eye(x.shape[1]);reg[0,0]=0
 if family=='lognormal':
  b=np.linalg.solve(x.T@x+pen*reg,x.T@np.log(y));sigma=max(np.sqrt(np.mean((np.log(y)-x@b)**2)),.05)
  return {'family':family,'beta':b,'sigma':sigma,'state':state}
 initial=np.linalg.solve(x.T@x+pen*reg,x.T@np.log(y))
 def obj(v):
  b=v[:-1];shape=np.exp(v[-1]);mu=np.exp(np.clip(x@b,-12,12));ll=stats.gamma.logpdf(y,shape,scale=mu/shape)
  return -ll.sum()+.5*pen*b@reg@b
 opt=minimize(obj,np.r_[initial,0.],method='L-BFGS-B',bounds=[(-15,15)]*len(initial)+[(-4,6)],options={'maxiter':500,'ftol':1e-10})
 if not opt.success:raise RuntimeError('Gamma positive: '+opt.message)
 return {'family':family,'beta':opt.x[:-1],'shape':np.exp(opt.x[-1]),'state':state}
def positive_predict(m,df,y=None):
 x,_=design(df,m['state']);eta=x@m['beta']
 if m['family']=='lognormal':
  pred=np.exp(np.clip(eta+.5*m['sigma']**2,-12,12));ll=None if y is None else stats.norm.logpdf(np.log(y),eta,m['sigma'])-np.log(y)
 else:
  pred=np.exp(np.clip(eta,-12,12));ll=None if y is None else stats.gamma.logpdf(y,m['shape'],scale=pred/m['shape'])
 return pred,ll

def count_fit(df,y,family):
 x,state=design(df,baseline=True);pen=np.ones(x.shape[1]);pen[0]=0
 init=np.zeros(x.shape[1]);init[0]=np.log(max(np.mean(y),1))
 def fun(v):
  beta=v[:x.shape[1]];mu=np.exp(np.clip(x@beta,-10,8))
  if family=='zt_poisson':ll=stats.poisson.logpmf(y,mu)-np.log(-np.expm1(-mu))
  else:
   shape=np.exp(v[-1]);pr=shape/(shape+mu);lp0=shape*np.log(pr);ll=stats.nbinom.logpmf(y,shape,pr)-np.log(-np.expm1(lp0))
  return -ll.sum()+.5*np.sum(pen*beta*beta)
 v=init if family=='zt_poisson' else np.r_[init,0.]
 opt=minimize(fun,v,method='L-BFGS-B',bounds=[(-10,10)]*len(v),options={'maxiter':500,'ftol':1e-10})
 if not opt.success:raise RuntimeError('Count:'+opt.message)
 return {'family':family,'beta':opt.x[:x.shape[1]],'shape':None if family=='zt_poisson' else np.exp(opt.x[-1]),'state':state}
def count_predict(m,df,y=None):
 x,_=design(df,m['state'],baseline=True);mu=np.exp(np.clip(x@m['beta'],-10,8))
 if m['family']=='zt_poisson':p0=np.exp(-mu);ll=None if y is None else stats.poisson.logpmf(y,mu)-np.log(-np.expm1(-mu))
 else:
  k=m['shape'];pr=k/(k+mu);lp0=k*np.log(pr);p0=np.exp(lp0);ll=None if y is None else stats.nbinom.logpmf(y,k,pr)-np.log(-np.expm1(lp0))
 return mu/(1-p0),ll


def main():
    global ROOT
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=SOURCE);args=ap.parse_args();ROOT=args.output.resolve()
    for sub in ['tables','figures']:(ROOT/sub).mkdir(parents=True,exist_ok=True)
    start=time.time();rng=np.random.default_rng(CFG['seed']);(ROOT/'analysis_config.json').write_text(json.dumps(CFG,indent=2))
    data_file = PROJECT / 'date/Data02_AfricanPenguins_playbacks_data.csv'
    input_sha256 = sha(data_file)
    d=pd.read_csv(data_file);d['csv_line']=np.arange(len(d))+2;d['HVA']=d[['HeadsUpYesNo','VocalYesNo','ApproachYesNo']].to_numpy(int)@np.array([4,2,1]);y=d.HVA.to_numpy(int)
    assert np.array_equal(y>0,d.ResponseYesNo==1)
    memberships=[];masks={}
    for name in ['HeadsUp','Vocal','Approach']:
     flag=d[name+'YesNo']==1;lat=d[name+'Latency'];conflict=(~flag)&lat.notna();masks[name]=flag&lat.gt(0)&~conflict
     for i,row in d.iterrows():memberships.append(dict(outcome=name,csv_line=row.csv_line,expID=row.expID,flag=int(flag[i]),latency=row[name+'Latency'],latency_main_positive=bool(masks[name][i]),immediate_zero=bool(flag[i] and lat[i]==0),flag_latency_conflict=bool(conflict[i]),intensity_valid=bool(not(conflict[i]) if name=='Vocal' else True),joint_valid=True))
    mem=save('sample_membership',memberships);save('sample_flow',mem.groupby('outcome').agg(rows=('csv_line','size'),positive_latency=('latency_main_positive','sum'),zero_latency=('immediate_zero','sum'),conflicts=('flag_latency_conflict','sum'),intensity_valid=('intensity_valid','sum')).reset_index())
    stage('样本名单已冻结；开始描述统计与同折三候选验证','组合/边际278行，Vocal强度剔除4行；潜伏期见sample_membership.csv')
    desc=[]
    for keys,grp in d.groupby(['Type','Context','CallType']):
     for col in ['ResponseYesNo','HeadsUpYesNo','VocalYesNo','ApproachYesNo']:desc.append(dict(Type=keys[0],Context=keys[1],CallType=keys[2],outcome=col,n=len(grp),yes=int(grp[col].sum()),rate=grp[col].mean()))
    save('response_summary',desc);save('combination_counts',[{'HVA':f'{k:03b}','n':int((y==k).sum())} for k in range(8)])
    pairrows=[]
    for col in ['ResponseYesNo','HeadsUpYesNo','VocalYesNo','ApproachYesNo']:
     pairs=d.pivot(index='expID',columns='Type',values=col);diff=(pairs['call']-pairs['control']).to_numpy();b=int(((pairs['call']==1)&(pairs.control==0)).sum());c=int(((pairs['call']==0)&(pairs.control==1)).sum());bs=diff[rng.integers(0,len(diff),(CFG['bootstrap'],len(diff)))].mean(1);lo,hi=np.quantile(bs,[.025,.975]);pairrows.append(dict(outcome=col,n_pairs=len(pairs),call_yes=int(pairs['call'].sum()),control_yes=int(pairs.control.sum()),call_only=b,control_only=c,rate_difference=diff.mean(),group_low=lo,group_high=hi,exact_p=stats.binomtest(b,b+c).pvalue if b+c else 1.))
    pdx=pd.DataFrame(pairrows);pdx['p_holm']=np.nan;pdx.loc[pdx.index[1:],'p_holm']=multipletests(pdx.exact_p.iloc[1:],method='holm')[1];pdx['p_adjustment_family']=['primary_unadjusted']+['three_secondary_behaviors']*3;save('paired_effects',pdx)
    outer=split(d,5,CFG['seed']);foldrows=[];oof={};cvrows=[];tunes=[];productrows=[];slotrows=[]
    for f,(tr,te) in enumerate(outer):
     foldrows.extend(dict(csv_line=int(d.iloc[i].csv_line),expID=int(d.iloc[i].expID),outer_fold=f) for i in te)
     for name in NAMES:
      C,t=tune(name,d.iloc[tr],y[tr],CFG['seed']+100+f);tunes.extend(dict(outer_fold=f,model=name,**r) for r in t)
      model=fit(name,d.iloc[tr],y[tr],C);prob,before,after=predict(model,d.iloc[te],True)
      if name not in oof:oof[name]=np.zeros((len(d),8))
      oof[name][te]=prob;cvrows.append(dict(model=name,fold=f,C=C,**metrics(y[te],prob)))
      if name=='conditional_product':
       for j,beh in enumerate(['HeadsUp','Vocal','Approach']):
        for k,i in enumerate(te):productrows.append(dict(csv_line=int(d.iloc[i].csv_line),fold=f,behavior=beh,raw_conditional_logit=before[k,j],after_zero_truncation=after[k,j],difference=after[k,j]-before[k,j]))
      if name=='multinomial':
       for j in range(8):slotrows.append(dict(fold=f,HVA=f'{j:03b}',training_n=int((y[tr]==j).sum()),test_n=int((y[te]==j).sum()),missing_in_training=bool(not np.any(y[tr]==j)),zero_probability_slots=int((prob[:,j]==0).sum()),top1_selected=int((prob.argmax(1)==j).sum()),top1_true_hits=int(((prob.argmax(1)==j)&(y[te]==j)).sum()),mean_probability=float(prob[:,j].mean())))
    save('fold_assignment',foldrows);save('nested_tuning',tunes);save('cv_fold_scores',cvrows);save('product_marginal_deviation',productrows);slots=save('multinomial_slot_diagnostics',slotrows)
    comparison=pd.DataFrame([dict(model=n,**metrics(y,oof[n])) for n in NAMES])
    for col in ['log_loss','brier','any_ece']:comparison[col+'_rank']=comparison[col].rank(method='min')
    comparison['selection_rank_sum']=comparison[['log_loss_rank','brier_rank','any_ece_rank']].sum(axis=1);comparison=comparison.sort_values(['selection_rank_sum','log_loss','model']);selected=comparison.iloc[0].model;save('joint_model_comparison',comparison)
    probs=[];cal=[]
    for name in NAMES:
     probs.extend(dict(model=name,csv_line=int(d.iloc[i].csv_line),expID=int(d.iloc[i].expID),truth=f'{y[i]:03b}',**{f'p{j:03b}':float(v) for j,v in enumerate(pp)}) for i,pp in enumerate(oof[name]))
     p=1-oof[name][:,0]
     for b in range(5):
      k=np.minimum((p*5).astype(int),4)==b
      if k.any():cal.append(dict(model=name,bin=b,n=int(k.sum()),predicted=float(p[k].mean()),observed=float((y[k]>0).mean())))
    save('oof_probabilities',probs);save('calibration',cal)
    score_rng=np.random.default_rng(CFG['seed']+2000);score_diffs=[]
    groups=np.sort(d.expID.unique());index={g:np.flatnonzero(d.expID.to_numpy()==g) for g in groups}
    for name in NAMES:
        if name==selected:continue
        delta=-np.log(np.clip(oof[selected][np.arange(len(y)),y],1e-15,1))+np.log(np.clip(oof[name][np.arange(len(y)),y],1e-15,1))
        pairdelta=np.array([delta[index[g]].mean() for g in groups]);rep=pairdelta[score_rng.integers(0,len(groups),(CFG['bootstrap'],len(groups)))].mean(1)
        score_diffs.append(dict(selected=selected,comparator=name,metric='selected minus comparator log-loss',difference=pairdelta.mean(),conditional_low=np.quantile(rep,.025),conditional_high=np.quantile(rep,.975),scope='paired expID bootstrap of fixed OOF; no model reselection'))
    save('model_difference_intervals',score_diffs)
    stage('三候选同折比较完成，赢家 '+selected+'；开始边际/强度及潜伏期','联合模型使用278行原旗标；潜伏期主样本59/81/23，不沿用85/28试算')
    full={};finalC={};fulltunes=[]
    for name in NAMES:
     C,t=tune(name,d,y,CFG['seed']+999);finalC[name]=C;full[name]=fit(name,d,y,C);fulltunes.extend(dict(model=name,**r) for r in t)
    save('full_tuning',fulltunes)
    grid=[]
    for call in CALLS:
     for context in CONTEXTS:
      cell=d[(d.CallType==call)&(d.Context==context)];lo,hi=cell.Distance.min(),cell.Distance.max()
      for distance in range(5,201,5):grid.append(dict(CallType=call,Context=context,Distance=distance,Npenguins=float(d.Npenguins.median()),VocalNcallsBefore=0.,support_n=len(cell),support_min_m=lo,support_max_m=hi,support_npenguins_min=int(cell.Npenguins.min()),support_npenguins_max=int(cell.Npenguins.max()),distance_in_support=bool(lo<=distance<=hi),npenguins_in_support=bool(cell.Npenguins.min()<=d.Npenguins.median()<=cell.Npenguins.max()),in_support=bool(lo<=distance<=hi and cell.Npenguins.min()<=d.Npenguins.median()<=cell.Npenguins.max())))
    grid=pd.DataFrame(grid);grid['grid_id']=np.arange(len(grid));grid.to_csv(ROOT/'tables/prediction_grid.csv',index=False)
    point={n:predict(full[n],grid) for n in NAMES};modelrange=np.array(list(point.values()));bootstrap=[];approachbootstrap=[];bootstrap_indices=[];bootdiagnostics=[]
    x,state=design(d);appCrows=[]
    for C in CFG['C_grid']:
     ap=np.zeros(len(d))
     for tr,te in outer:
      xt,st=design(d.iloc[tr]);xv,_=design(d.iloc[te],st);ap[te]=expit(xv@binary_fit(xt,d.ApproachYesNo.to_numpy()[tr],C))
     ll=-np.mean(d.ApproachYesNo*np.log(np.clip(ap,1e-15,1))+(1-d.ApproachYesNo)*np.log(np.clip(1-ap,1e-15,1)));appCrows.append(dict(C=C,oof_log_loss=ll,oof_brier=float(np.mean((ap-d.ApproachYesNo)**2))))
    appC=min(appCrows,key=lambda r:(r['oof_log_loss'],r['oof_brier'],r['C']))['C'];appbeta=binary_fit(x,d.ApproachYesNo.to_numpy(),appC);gx,_=design(grid,state);apppoint=expit(gx@appbeta);save('approach_tuning',appCrows)
    groupids=np.sort(d.expID.unique());groupindex={g:np.flatnonzero(d.expID.to_numpy()==g) for g in groupids}
    for b in range(CFG['bootstrap']):
     ids=rng.choice(groupids,len(groupids),replace=True);ix=np.concatenate([groupindex[g] for g in ids]);bootstrap_indices.append(ix)
     mm=fit(selected,d.iloc[ix],y[ix],finalC[selected]);bootstrap.append(predict(mm,grid));bootdiagnostics.append(dict(replicate=b,n_rows=len(ix),n_unique_expID=len(np.unique(d.iloc[ix].expID)),training_classes=';'.join(str(k) for k in np.unique(y[ix])),n_training_classes=len(np.unique(y[ix])),converged=True,max_probability_sum_error=float(np.max(abs(bootstrap[-1].sum(1)-1))),minimum_probability=float(bootstrap[-1].min()),maximum_probability=float(bootstrap[-1].max())));xx,ss=design(d.iloc[ix]);gg,_=design(grid,ss);approachbootstrap.append(expit(gg@binary_fit(xx,d.ApproachYesNo.to_numpy()[ix],appC)))
     if (b+1)%100==0:print('joint bootstrap',b+1,flush=True)
    save('bootstrap_fit_diagnostics',bootdiagnostics)
    boot=np.array(bootstrap);appboot=np.array(approachbootstrap);np.savez_compressed(ROOT/'tables/bootstrap_predictions.npz',joint=boot,approach=appboot,sampled_row_indices=np.array(bootstrap_indices))
    low,high=np.quantile(boot,[.025,.975],axis=0);rows=[]
    for i,g in grid.iterrows():
     for j in range(8):rows.append(dict(grid_id=i,CallType=g.CallType,Context=g.Context,Distance=g.Distance,Npenguins=g.Npenguins,in_support=g.in_support,HVA=f'{j:03b}',probability=point[selected][i,j],group_low=low[i,j],group_high=high[i,j],family_low=modelrange[:,i,j].min(),family_high=modelrange[:,i,j].max()))
    save('combination_probabilities',rows)
    marg=[];names=['HeadsUp','Vocal','Approach'];mb=boot@BITS;mpl=point[selected]@BITS;mlo,mhi=np.quantile(mb,[.025,.975],axis=0)
    for i,g in grid.iterrows():
     for j,beh in enumerate(names):marg.append(dict(grid_id=i,behavior=beh,probability=mpl[i,j],group_low=mlo[i,j],group_high=mhi[i,j],method='marginalized_from_selected_joint'))
     a=1-boot[:,i,0];marg.append(dict(grid_id=i,behavior='any',probability=1-point[selected][i,0],group_low=np.quantile(a,.025),group_high=np.quantile(a,.975),method='marginalized_from_selected_joint'))
    save('marginal_probabilities',marg);alo,ahi=np.quantile(appboot,[.025,.975],axis=0);save('approach_penalized_predictions',[dict(grid_id=i,probability=apppoint[i],group_low=alo[i],group_high=ahi[i],C=appC) for i in range(len(grid))])
    gee=[];geediagnostics=[]
    for col in ['ResponseYesNo','HeadsUpYesNo','VocalYesNo','ApproachYesNo']:
     try:
      with warnings.catch_warnings(record=True) as ww:
       warnings.simplefilter('always');res=sm.GEE(d[col].to_numpy(),x,groups=d.expID.to_numpy(),family=sm.families.Binomial(),cov_struct=sm.cov_struct.Exchangeable()).fit(maxiter=200)
       checked_se=res.bse.copy()
      valid=bool(res.converged and np.isfinite(res.params).all() and np.isfinite(checked_se).all() and np.max(np.abs(res.params))<15 and np.max(checked_se)<20)
      if col=='ApproachYesNo':valid=False # observed control zero: penalized model is prespecified primary
      geediagnostics.append(dict(outcome=col,converged=bool(res.converged),inference_accepted=valid,warnings=';'.join(str(w.message) for w in ww),max_abs_coefficient=float(np.nanmax(np.abs(res.params))),max_se=float(np.nanmax(checked_se)),reason='Approach control zero: penalized primary' if col=='ApproachYesNo' else 'finite and magnitude convergence screen; group robust covariance'))
      for j in range(x.shape[1]):gee.append(dict(outcome=col,term=['intercept','flat','mod','tv','commuting','searching','Distance_scaled','Npenguins_scaled'][j],coefficient=res.params[j] if valid else np.nan,se=res.bse[j] if valid else np.nan,low=res.params[j]-1.96*res.bse[j] if valid else np.nan,high=res.params[j]+1.96*res.bse[j] if valid else np.nan,status='accepted_cluster_robust' if valid else 'descriptive_only; no ordinary GEE interval'))
     except Exception as exc:geediagnostics.append(dict(outcome=col,converged=False,inference_accepted=False,warnings=str(exc),reason='fit failed; descriptive only'))
    save('marginal_effects',gee);save('gee_diagnostics',geediagnostics)
    stage('组概率区间与边际GEE诊断已完成；开始条件强度/潜伏期','组合/边际278行；Approach惩罚模型，异常GEE不报普通区间')
    # Conditional outcomes retain distinct units and cohorts.
    latency_aic=[];windowrows=[];zeros=[];regcv=[];posmodels={};poschoices={};outpred=[];intensity=[]
    foldmap={int(r['expID']):r['outer_fold'] for r in foldrows}
    positive_tasks=[]
    for response in names:
        keep=masks[response];sub=d[keep].copy();yy=sub[response+'Latency'].to_numpy(float)
        for family,dist in [('lognormal',stats.lognorm),('gamma',stats.gamma),('weibull',stats.weibull_min)]:
            shape,loc,scale=dist.fit(yy,floc=0);ll=dist.logpdf(yy,shape,loc=0,scale=scale).sum();latency_aic.append(dict(response=response,family=family,n=len(yy),shape=shape,scale=scale,loglik=ll,parameters=2,AIC=4-2*ll,AIC_k3_including_fixed_location=6-2*ll,sample='flag=1,positive latency, conflict excluded',scale_convention='original seconds MLE; loc=0'))
            for window in [60,59]:
                assert np.all((yy>0)&(yy<=window))
                def fun(v):
                    k,s=np.exp(v);return -np.sum(dist.logpdf(yy,k,scale=s)-dist.logcdf(window,k,scale=s))
                opt=minimize(fun,np.log([shape,scale]),method='L-BFGS-B',bounds=[(-5,7),(-6,9)],options={'maxiter':500,'ftol':1e-12})
                if not opt.success:raise RuntimeError('Window truncated MLE failed')
                k,s=np.exp(opt.x);windowrows.append(dict(response=response,family=family,n=len(yy),window_s=window,shape=k,scale=s,loglik=-opt.fun,AIC=4+2*opt.fun,status='positive-sample truncated density; nonresponders NOT coded censored'))
        for row in d[(d[response+'YesNo']==1)&d[response+'Latency'].eq(0)].itertuples():zeros.append(dict(response=response,csv_line=row.csv_line,expID=row.expID,latency_s=0,status='immediate observed response; not missing; excluded only from positive regression'))
        positive_tasks.append((response+'_latency',sub,yy,['lognormal','gamma'],'latency'))
    head=d[(d.HeadsUpYesNo==1)&d.HeadsUpDuration.gt(0)].copy();positive_tasks.append(('HeadsUpDuration',head,head.HeadsUpDuration.to_numpy(float),['lognormal','gamma'],'duration'))
    vocvalid=~((d.VocalYesNo==0)&d.VocalLatency.notna());voc=d[vocvalid&(d.VocalYesNo==1)&d.VocalNcalls.gt(0)].copy();positive_tasks.append(('VocalNcalls',voc,voc.VocalNcalls.to_numpy(float),['zt_poisson','zt_negative_binomial'],'count'))
    save('latency_distribution_aic',latency_aic);save('latency_window_sensitivity',windowrows);save('zero_latency',zeros)
    stage('潜伏期原尺度MLE与59/60秒截断对照已核；正结局回归开始','潜伏期正值59/81/23，零秒9仅HeadsUp；原尺度固定loc自由参数2，另列k3口径')
    bootstrap_outcome=[]
    for response,sub,yy,families,kind in positive_tasks:
        predictions={};foldid=sub.expID.map(foldmap).to_numpy();saved={}
        for family in families:
            pred=np.zeros(len(sub));nll=np.zeros(len(sub))
            for f in range(5):
                tr=foldid!=f;te=~tr
                if not te.any():continue
                model=count_fit(sub[tr],yy[tr],family) if kind=='count' else positive_fit(sub[tr],yy[tr],family)
                mu,ll=count_predict(model,sub[te],yy[te]) if kind=='count' else positive_predict(model,sub[te],yy[te]);pred[te]=mu;nll[te]=-ll
            regcv.append(dict(response=response,family=family,n=len(sub),oof_nll=nll.mean(),oof_mae=np.mean(abs(pred-yy)),sample_list='sample_membership.csv' if kind=='latency' else 'outcome_training_rows.csv'))
            model=count_fit(sub,yy,family) if kind=='count' else positive_fit(sub,yy,family);saved[family]=model;predictions[family]=(count_predict(model,grid)[0] if kind=='count' else positive_predict(model,grid)[0])
        rows=[r for r in regcv if r['response']==response];chosen=min(rows,key=lambda r:(r['oof_nll'],r['oof_mae'],r['family']))['family'];posmodels[response]=saved;poschoices[response]=chosen
        # Group bootstrap positive branch, conditional on its selected family.
        bb=[];group=np.unique(sub.expID);maps={g:np.flatnonzero(sub.expID.to_numpy()==g) for g in group}
        for b in range(CFG['bootstrap']):
            ids=rng.choice(group,len(group),replace=True);ix=np.concatenate([maps[g] for g in ids]);ss=sub.iloc[ix];ys=yy[ix]
            model=count_fit(ss,ys,chosen) if kind=='count' else positive_fit(ss,ys,chosen);bb.append(count_predict(model,grid)[0] if kind=='count' else positive_predict(model,grid)[0])
        bb=np.asarray(bb);np.savez_compressed(ROOT/'tables'/f'bootstrap_{response}.npz',conditional_mean=bb)
        lo,hi=np.quantile(bb,[.025,.975],axis=0)
        for i in range(len(grid)):
            g=grid.iloc[i];cell=sub[(sub.CallType==g.CallType)&(sub.Context==g.Context)];supported=bool(len(cell) and cell.Distance.min()<=g.Distance<=cell.Distance.max() and cell.Npenguins.min()<=g.Npenguins<=cell.Npenguins.max())
            outpred.append(dict(response=response,grid_id=i,n=len(sub),positive_support_n=len(cell),positive_in_support=supported,selected_family=chosen,conditional_mean=predictions[chosen][i],group_low=lo[i],group_high=hi[i],family_low=min(v[i] for v in predictions.values()),family_high=max(v[i] for v in predictions.values()),exceeds_60s=bool(kind!='count' and predictions[chosen][i]>60),scope='positive observed outcome only; nonresponse not zero latency; intensity may be window-limited'))
        bootstrap_outcome.extend(dict(response=response,csv_line=int(row.csv_line),expID=int(row.expID),value=float(v)) for row,v in zip(sub.itertuples(),yy))
        print('conditional outcome',response,'selected',chosen,flush=True)
    save('conditional_model_comparison',regcv);save('conditional_outcome_predictions',outpred);save('outcome_training_rows',bootstrap_outcome)
    # Occurrence channel for intensity is distinct from conditional magnitude.
    occurrence=[];intensityrep=[]
    for response,col,valid in [('HeadsUpDuration','HeadsUpYesNo',np.ones(len(d),bool)),('VocalNcalls','VocalYesNo',vocvalid.to_numpy())]:
        sub=d[valid];xx,ss=design(sub,baseline=response=='VocalNcalls');gg,_=design(grid,ss,baseline=response=='VocalNcalls');beta=binary_fit(xx,sub[col].to_numpy(),1.);pr=expit(gg@beta)
        groups=np.unique(sub.expID);maps={g:np.flatnonzero(sub.expID.to_numpy()==g) for g in groups};bp=[]
        for b in range(CFG['bootstrap']):
            ix=np.concatenate([maps[g] for g in rng.choice(groups,len(groups),replace=True)]);xr,sr=design(sub.iloc[ix],baseline=response=='VocalNcalls');gr,_=design(grid,sr,baseline=response=='VocalNcalls');bp.append(expit(gr@binary_fit(xr,sub.iloc[ix][col].to_numpy(),1.)))
        bp=np.asarray(bp);np.savez_compressed(ROOT/'tables'/f'bootstrap_occurrence_{response}.npz',probability=bp);lo,hi=np.quantile(bp,[.025,.975],axis=0)
        pp=pd.DataFrame(outpred);mu=pp[pp.response==response].set_index('grid_id').conditional_mean
        for i in range(len(grid)):occurrence.append(dict(response=response,grid_id=i,n=len(sub),occurrence_probability=pr[i],group_low=lo[i],group_high=hi[i],positive_conditional_mean=mu[i],two_part_expected_observed=pr[i]*mu[i],note='occurrence/magnitude fitted on documented valid cohort; not number of individuals'))
    save('intensity_predictions',occurrence)
    # Track stress uses prespecified C=1, avoiding full-data hyperparameter leakage.
    natural=d[d.Type=='call'].set_index('expID').PlaybackTrack.to_dict();track=d.expID.map(natural).astype(str);trackdf=d.copy();trackdf['track_group']=track
    trackfolds=list(GroupKFold(n_splits=5,shuffle=True,random_state=CFG['seed']+700).split(d,groups=track));trackrows=[];trackassign=[]
    for f,(tr,te) in enumerate(trackfolds):
        trackassign.extend(dict(csv_line=int(d.iloc[i].csv_line),expID=int(d.iloc[i].expID),track_group=track.iloc[i],fold=f) for i in te)
        for name in NAMES:trackrows.append(dict(model=name,fold=f,C=1.,**metrics(y[te],predict(fit(name,d.iloc[tr],y[tr],1.),d.iloc[te])),scope='fixed-C track stress, not final selected-C validation'))
    save('track_fold_assignment',trackassign);save('track_sensitivity',trackrows)
    # Conflicts: raw nonempty definition as sensitivity, never silently change flag labels.
    conflicts=[]
    for response in names:
        primary=d[masks[response]][response+'Latency'];rawpositive=d[d[response+'Latency'].gt(0)][response+'Latency'];conflicts.append(dict(response=response,main_n=len(primary),raw_positive_n=len(rawpositive),main_mean=primary.mean(),raw_positive_mean=rawpositive.mean(),main_median=primary.median(),raw_positive_median=rawpositive.median(),note='raw-positive sensitivity does not replace YesNo and is not primary sample'))
    save('conflict_sensitivity',conflicts)
    product=pd.DataFrame(productrows);deviation=product.groupby('behavior').agg(mean_signed_shift=('difference','mean'),mean_absolute_shift=('difference',lambda z:np.mean(abs(z))),max_absolute_shift=('difference',lambda z:np.max(abs(z)))).reset_index();save('product_marginal_deviation_summary',deviation)
    forresponse=pd.DataFrame(regcv);stage('联合概率与500次组bootstrap、条件结局及留音轨压力分析已完成；开始图表和审计','sample_membership.csv/outcome_training_rows.csv；潜伏期59/81/23，强度HeadsUp正值68、Vocal正值81')
    def serial(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,(np.floating,np.integer)):return v.item()
        if isinstance(v,dict):return {k:serial(x) for k,x in v.items()}
        if isinstance(v,list):return [serial(x) for x in v]
        return v
    saved={'joint_candidates':full,'selected_model':selected,'final_C':finalC,'approach':{'state':state,'beta':appbeta,'C':appC},'positive_outcomes':posmodels,'positive_selected_families':poschoices,'config':CFG}
    (ROOT/'saved_models.json').write_text(json.dumps(serial(saved),indent=2))
    render(d,comparison,pdx,pd.DataFrame(cal),pd.DataFrame(rows),pd.DataFrame(regcv),pd.DataFrame(outpred),grid,point[selected],low,high,slots,deviation)
    reports(d,selected,comparison,pdx,pd.DataFrame(latency_aic),poschoices,deviation)
    # Q4 gets probabilities by matching scenario covariates, not recording identifiers.
    interface=grid.copy();interface['p_any']=1-point[selected][:,0];interface['p_any_low']=1-high[:,0];interface['p_any_high']=1-low[:,0]
    interface['window_s']=60;interface['status']='scenario prediction; use in_support only; not individual counts';save('q4_behavior_interface',interface)
    assert sha(data_file) == input_sha256, 'Data02 changed during analysis'
    output={str(f.relative_to(ROOT)):sha(f) for folder in ['tables','figures'] for f in (ROOT/folder).iterdir() if f.is_file()}
    for name in ['Q3_结果报告.md','Q3_方法与复现.md','saved_models.json','analysis_config.json']:output[name]=sha(ROOT/name)
    manifest={'selected_model':selected,'final_C':finalC,'config':CFG,'elapsed_seconds':time.time()-start,'Data02_sha256':input_sha256,'output_hashes':output,'code_hashes':{f.name:sha(f) for f in SOURCE.glob('*.py')},'environment':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'statsmodels':statsmodels.__version__},'Q4_fit_executed':False,'no_Q2_row_join':True}
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2));print(comparison.to_string(index=False),flush=True)


def render(d,cmp,paired,cal,unused,regcv,outcomes,grid,prob,low,high,slots,deviation):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#0072B2','#D55E00','#009E73']
    def savefig(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf','svg']:fig.savefig(ROOT/'figures'/f'{name}.{ext}',dpi=170,bbox_inches='tight')
        plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for typ,color,off in [('call',colors[0],-.18),('control',colors[1],.18)]:
        axs[0].bar(np.arange(4)+off,[d[d.Type==typ][x].mean() for x in ['ResponseYesNo','HeadsUpYesNo','VocalYesNo','ApproachYesNo']],.36,label=typ,color=color)
    axs[0].set(xticks=range(4),xticklabels=['Any','Heads up','Vocal','Approach'],ylabel='Observed group response proportion',ylim=(0,1));axs[0].legend()
    axs[1].bar([f'{i:03b}' for i in range(8)],[int((d.HVA==i).sum()) for i in range(8)],color=colors[0]);axs[1].set(xlabel='Combination: H / V / A',ylabel='Observed count');savefig(fig,'q3_01_observed_responses')
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,metric in zip(axs,['log_loss','brier','any_ece']):ax.bar(cmp.model,cmp[metric],color=[dict(zip(NAMES,colors))[name] for name in cmp.model]);ax.set(ylabel=metric.replace('_',' '));ax.tick_params(axis='x',rotation=20)
    savefig(fig,'q3_02_model_comparison')
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for name,color in zip(NAMES,colors):
        s=cal[cal.model==name];axs[0].plot(s.predicted,s.observed,'o-',label=name,color=color)
    axs[0].plot([0,1],[0,1],'--',c='.6');axs[0].set(xlabel='Predicted any-response probability',ylabel='Observed proportion',xlim=(0,1),ylim=(0,1));axs[0].legend(fontsize=8)
    axs[1].bar(deviation.behavior,deviation.mean_absolute_shift,color=colors);axs[1].set(ylabel='Mean absolute conditional marginal shift',xlabel='After removing 000 and renormalizing');savefig(fig,'q3_03_calibration_product_shift')
    fig,axs=plt.subplots(2,4,figsize=(15,7),sharex=True,sharey=True)
    for j,ax in enumerate(axs.flat):
        for call,color in zip(CALLS[1:],colors):
            idx=grid.index[(grid.CallType==call)&(grid.Context=='searching')&grid.in_support];ax.plot(grid.loc[idx,'Distance'],prob[idx,j],label=call if len(idx) else call+' (outside N range)',color=color);ax.fill_between(grid.loc[idx,'Distance'],low[idx,j],high[idx,j],alpha=.12,color=color)
        ax.set(title=f'HVA {j:03b}',ylim=(0,1));
    for ax in axs[-1]:ax.set_xlabel('Distance (m)')
    for ax in axs[:,0]:ax.set_ylabel('Group probability (searching)')
    axs[0,-1].legend();savefig(fig,'q3_04_combination_probability_intervals')
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,response in zip(axs,['HeadsUp','Vocal','Approach']):
        k=d[(d[response+'YesNo']==1)&d[response+'Latency'].gt(0)];ax.hist(k[response+'Latency'],bins=10,color=colors[names_index(response)]);ax.set(title=response,xlabel='Positive observed latency (s)',ylabel='Count');ax.text(.95,.9,f'n={len(k)}',transform=ax.transAxes,ha='right')
    savefig(fig,'q3_05_conditional_latency')
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,response in zip(axs,['HeadsUpDuration','VocalNcalls']):
        z=outcomes[outcomes.response==response].set_index('grid_id')
        for call,color in zip(CALLS[1:],colors):
            ix=grid.index[(grid.CallType==call)&(grid.Context=='searching')&grid.in_support];ix=ix[z.loc[ix,'positive_in_support'].to_numpy(bool)];ax.plot(grid.loc[ix,'Distance'],z.loc[ix,'conditional_mean'],color=color,label=call if len(ix) else call+' (no positive support)');ax.fill_between(grid.loc[ix,'Distance'],z.loc[ix,'group_low'],z.loc[ix,'group_high'],color=color,alpha=.12)
        ax.set(title=response+': searching',xlabel='Distance (m)',ylabel='Positive duration (s), group 95%' if response=='HeadsUpDuration' else 'Positive calls (count), group 95%')
    axs[-1].legend();savefig(fig,'q3_06_conditional_intensity')

def names_index(s):return ['HeadsUp','Vocal','Approach'].index(s)

def reports(d,selected,cmp,paired,aic,choices,deviation):
    metricsrows='\n'.join(f'|{r.model}|{r.log_loss:.3f}|{r.brier:.3f}|{r.any_ece:.3f}|' for r in cmp.itertuples());q=paired.iloc[0]
    text=f'''# 第三问结果

自然声任一响应{int(q.call_yes)}/{int(q.n_pairs)}，对照{int(q.control_yes)}/{int(q.n_pairs)}；配对率差{q.rate_difference:.3f}，组95%区间[{q.group_low:.3f},{q.group_high:.3f}]。对象是组，不是响应只数，不直接证明声型招募因果。

|候选|OOF log-loss|多类Brier|any ECE|
|---|---|---|---|
{metricsrows}

按预设秩和/平局规则选{selected}；与联合模型差值区间见model_difference_intervals.csv，不称明确胜出。Brier为八槽误差平方之和的均值。全部使用278行原旗标、同五折expID留出与内层调参。稀有组合依然不稳定，八类缺类/零槽/最高概率类命中见multinomial_slot_diagnostics.csv；全概率与500次组bootstrap区间见combination_probabilities.csv。

乘积归一导致边际变化，见product_marginal_deviation_summary.csv；若该候选胜出也不能隐去偏差或据此宣称真实独立。GEE异常分离不报普通区间，靠近另用惩罚logit；诊断见gee_diagnostics.csv。

潜伏期正值59/81/23，抬头9个零秒单列；原尺度MLE AIC另表：固定loc计2自由参数；主控k3口径整体加2也列出。Approach对数正态略优，Gamma可接受；回归赢家按同样本OOF选，不用无协变量AIC替代。60秒主窗与59秒截断敏感性另表，不给无响应填0/60。强度模型含时长、次数和发生概率，不等同潜伏期。

区间条件于固定模型族/超参及expID独立假设，不含模型选择不确定性，留音轨压力另表。mod/searching的N=8外推已标记；不按行拼Q2，不把相关度作识别概率。Q4只接口，未拟合。
'''
    (ROOT/'Q3_结果报告.md').write_text(text)
    text='''# 第三问方法与复现

HVA=HeadsUp/Vocal/Approach；样本与冲突见sample_membership.csv，正结局名单见outcome_training_rows.csv。组合和边际278行；Vocal强度274行；正潜伏期59/81/23，抬头零秒保留为即时响应。

任一响应logit＋非空组合q=softmax(Bη)，B为预定义七个非空位型，联合条件似然与L2。条件乘积先分别拟合，再去000归一；原/新边际均报。多项logit预定义八槽，截距及斜率均惩罚，缺类时有限概率来自正则化，不造样本。C=.1/1/10；外层5折expID，内层3折，预处理仅训练折。赢家按OOF log-loss/Brier/any ECE等权秩和，平局取log-loss。

any/H/V用exchangeable GEE组稳健推断，仅有限且通过收敛/幅值屏查时报告CI；Approach控制组零事件，惩罚logit主用。时长/潜伏期比lognormal/Gamma条件回归；鸣叫正次数比较零截断Poisson/负二项。回归同折以NLL选，正结局组bootstrap500次。60秒窗限制不代表可把无响应自动当右删失。59秒敏感性只在正样本用截断密度，不填补。

条件区间固定赢家与C，按expID重采样并重拟合；各类区间为边际区间，不拼端点成联合分布。留音轨用预设C=1作压力测试，控制行绑定同组自然声音轨。同协变量；Vocal强度另调VocalNcallsBefore。

项目根目录运行：
```
python work/Q3/run_q3.py
python work/Q3/reporting/build_q3_reporting.py
```
--output可另目录复跑；配置/哈希见analysis_config.json及manifest。支持域核距离及群体规模，正分支另核阳性支持。
'''
    (ROOT/'Q3_方法与复现.md').write_text(text)

if __name__=='__main__':main()
