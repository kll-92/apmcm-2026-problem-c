"""Three prespecified joint candidates; no external fitted parameters."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
BITS=np.array([[int(j) for j in f'{i:03b}'] for i in range(8)])
NAMES=['joint','conditional_product','multinomial']
CALLS=['control','flat','mod','tv'];CONTEXTS=['after','commuting','searching']

def design(df,state=None,baseline=False):
    vals=df[['Distance','Npenguins']].to_numpy(float)
    if baseline:vals=np.column_stack((vals,df.VocalNcallsBefore.to_numpy(float)))
    if state is None:state={'mean':vals.mean(0).tolist(),'sd':np.where(vals.std(0)>0,vals.std(0),1).tolist()}
    z=(vals-np.array(state['mean']))/np.array(state['sd'])
    x=np.column_stack([np.ones(len(df))]+[(df.CallType==a).to_numpy(float) for a in CALLS[1:]]+[(df.Context==a).to_numpy(float) for a in CONTEXTS[1:]]+[z[:,k] for k in range(z.shape[1])])
    return x,state

def binary_fit(x,y,C):
    def fun(b):
        z=x@b;return np.logaddexp(0,z).sum()-y@z+.5*np.dot(b,b)/C,x.T@(expit(z)-y)+b/C
    opt=minimize(fun,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':1e-11,'gtol':1e-6})
    if not opt.success:raise RuntimeError('binary:'+opt.message)
    return opt.x

def fit(name,df,labels,C):
    x,state=design(df);n,p=x.shape;y=np.asarray(labels,int);pos=y>0
    if name=='multinomial':
        def fun(v):
            b=v.reshape(p,8);z=x@b;q=np.exp(z-logsumexp(z,axis=1)[:,None]);q[np.arange(n),y]-=1
            loss=np.sum(logsumexp(z,axis=1)-z[np.arange(n),y])+.5*np.sum(b*b)/C
            return loss,(x.T@q+b/C).ravel()
        opt=minimize(fun,np.zeros(p*8),jac=True,method='L-BFGS-B',options={'maxiter':600,'ftol':1e-11,'gtol':1e-6})
        if not opt.success:raise RuntimeError('multinomial:'+opt.message)
        return {'name':name,'C':C,'state':state,'beta':opt.x.reshape(p,8),'training_classes':np.unique(y).tolist()}
    anybeta=binary_fit(x,pos.astype(float),C);xp=x[pos];yp=BITS[y[pos]]
    if name=='joint':
        def fun(v):
            b=v.reshape(p,3);eta=xp@b;z=eta@BITS[1:].T;q=np.exp(z-logsumexp(z,axis=1)[:,None]);loss=np.sum(logsumexp(z,axis=1)-np.sum(eta*yp,axis=1))+.5*np.sum(b*b)/C
            return loss,(xp.T@(q@BITS[1:]-yp)+b/C).ravel()
        opt=minimize(fun,np.zeros(p*3),jac=True,method='L-BFGS-B',options={'maxiter':600,'ftol':1e-11,'gtol':1e-6})
        if not opt.success:raise RuntimeError('conditional joint:'+opt.message)
        beta=opt.x.reshape(p,3)
    else:beta=np.column_stack([binary_fit(xp,yp[:,j],C) for j in range(3)])
    return {'name':name,'C':C,'state':state,'beta':beta,'anybeta':anybeta,'training_classes':np.unique(y).tolist()}

def predict(model,df,details=False):
    x,_=design(df,model['state']);z=x@model['beta']
    if model['name']=='multinomial':prob=np.exp(z-logsumexp(z,axis=1)[:,None]);return (prob,None,None) if details else prob
    anyp=expit(x@model['anybeta']);before=expit(z)
    if model['name']=='joint':scores=z@BITS[1:].T
    else:scores=np.log(np.clip(before,1e-15,1))@BITS[1:].T+np.log(np.clip(1-before,1e-15,1))@(1-BITS[1:]).T
    cond=np.exp(scores-logsumexp(scores,axis=1)[:,None]);prob=np.column_stack((1-anyp,anyp[:,None]*cond))
    return (prob,before,cond@BITS[1:]) if details else prob

def metrics(y,prob):
    y=np.asarray(y,int);one=np.eye(8)[y];anyy=(y>0).astype(float);anyprob=1-prob[:,0]
    bins=np.minimum((anyprob*5).astype(int),4);ece=0
    for b in range(5):
        keep=bins==b
        if keep.any():ece+=keep.mean()*abs(anyprob[keep].mean()-anyy[keep].mean())
    return {'log_loss':float(-np.log(np.maximum(prob[np.arange(len(y)),y],1e-15)).mean()),'brier':float(np.sum((prob-one)**2,axis=1).mean()),'any_log_loss':float(-np.mean(anyy*np.log(np.clip(anyprob,1e-15,1))+(1-anyy)*np.log(np.clip(1-anyprob,1e-15,1)))),'any_brier':float(np.mean((anyprob-anyy)**2)),'any_ece':float(ece),'top1_accuracy':float(np.mean(prob.argmax(1)==y))}
