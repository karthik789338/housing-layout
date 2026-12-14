#!/usr/bin/env python3
"""E10b.4: participant-weighted predictive distribution comparison.
Use development and validation only; test remains untouched. No clinical risk model.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist, pdist

GROUP=['age_group','condition']; NQ=512
FEATURES={
 'trials':['metadata_speed_mps'],
 'contacts':['early_peak_mu_50N','mu_stance_p95_50N'],
 'cycles':['stride_m','stride_s','pelvis_speed_mps','MT1_central_swing_min_static_relative_mm','MT5_central_swing_min_static_relative_mm','early_peak_mu_50N']}
SIGNED={'MT1_central_swing_min_static_relative_mm','MT5_central_swing_min_static_relative_mm'}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v): p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def require(ok,msg):
    if not ok: raise ValueError(msg)
def weights(d):
    n=d.groupby('subject')['subject'].transform('size').to_numpy(float)
    w=1/n; return w/w.sum()
def clean(d,col):
    x=pd.to_numeric(d[col],errors='coerce'); mask=np.isfinite(x)
    if col not in SIGNED: mask &= x>0
    return d.loc[mask].assign(**{col:x.loc[mask]})
def wquant(x,w,q):
    i=np.argsort(x); c=np.cumsum(w[i]); c[-1]=1
    return x[i][np.searchsorted(c,q,side='left')]
def fits(x,w,signed):
    m=float(w@x); v=float(w@((x-m)**2)); sd=np.sqrt(v)
    result={'empirical':{'values':x.tolist(),'weights':w.tolist()}}
    if sd>1e-12:
        if signed: result['normal']={'loc':m,'scale':float(sd)}
        else:
            l=np.log(x); lm=float(w@l); ls=float(np.sqrt(w@((l-lm)**2)))
            if ls>1e-12: result['lognormal']={'s':ls,'scale':float(np.exp(lm))}
            result['gamma_moments']={'a':m*m/v,'scale':v/m}
    return result

def quantiles(name,p,q):
    if name=='empirical': return wquant(np.array(p['values']),np.array(p['weights']),q)
    if name=='normal': return stats.norm.ppf(q,**p)
    if name=='lognormal': return stats.lognorm.ppf(q,**p)
    return stats.gamma.ppf(q,**p)
def crps(y,s):
    # E|X-y| - .5 E|X-X'|, equal-weight quantile approximation
    s=np.sort(s); n=len(s)
    halfpair=np.dot(2*np.arange(n)-n+1,s)/(n*n)
    return np.abs(y[:,None]-s).mean(axis=1)-halfpair

def read(base,split):
    m=json.loads((base/'manifest.json').read_text()); require(m['split']==split and m['limit'] is None,'not a full requested split')
    p=pd.read_csv(base/'participant_split.csv'); ids=set(p.loc[p['split']==split,'Subject'])
    require(len(ids)==(24 if split=='development' else 9),'wrong participant count')
    frames={k:pd.read_csv(base/(k+'.csv')) for k in ['trials','contacts','cycles','qc']}
    require(set(frames['trials'].subject)==ids,'trial participant mismatch')
    require(set(m['participants'])==ids,'manifest participant mismatch')
    for k,d in frames.items(): require(set(d.subject)<=ids,k+' leakage')
    require(not frames['trials'].trial.duplicated().any(),'duplicate trial')
    return m,p,frames

def run(dev,val,out):
    require(not out.exists() or not any(out.iterdir()),'output exists; choose a new directory')
    dm,dp,D=read(dev,'development'); vm,vp,V=read(val,'validation')
    require(dp.equals(vp),'participant assignments differ')
    for k in ['parameters','source_sha256','script_sha256']: require(dm[k]==vm[k],k+' changed')
    require(not set(D['trials'].subject)&set(V['trials'].subject),'participant overlap')
    out.mkdir(parents=True,exist_ok=True)
    qs=(np.arange(NQ)+.5)/NQ; allfits=[]; scores=[]; audit=[]; qc=[]; joint=[]; banks=[]
    for split,F in [('development',D),('validation',V)]:
        for key,g in F['trials'].groupby(GROUP+['subject']):
            qc.append(dict(zip(GROUP+['subject'],key),split=split,trials=len(g),passed=int((g.force_status=='PASS').sum()),annotated=int((g.force_status=='ANNOTATED_ISSUE').sum()),contacts=int(g.contacts.sum()),cycles=int(g.cycles.sum())))
        for key,g in F['qc'].groupby(['stage','reason']): audit.append({'split':split,'stage':key[0],'reason':key[1],'count':len(g)})
    for source,cols in FEATURES.items():
        for key,dg in D[source].groupby(GROUP):
            vg=V[source].loc[(V[source].age_group==key[0])&(V[source].condition==key[1])]
            for col in cols:
                d=clean(dg,col); v=clean(vg,col)
                if d.subject.nunique()<2 or v.empty: continue
                x=d[col].to_numpy(float); y=v[col].to_numpy(float); w=weights(d); vw=weights(v)
                for name,p in fits(x,w,col in SIGNED).items():
                    s=quantiles(name,p,qs); low,high=quantiles(name,p,np.array([.05,.95])); losses=crps(y,s)
                    base=dict(source=source,age_group=key[0],condition=key[1],feature=col,model=name)
                    allfits.append({**base,'parameters':p,'development_n':len(d),'development_participants':int(d.subject.nunique())})
                    scores.append({**base,'development_n':len(d),'development_participants':d.subject.nunique(),'validation_n':len(v),'validation_participants':v.subject.nunique(),'development_mean':w@x,'validation_mean':vw@y,'predicted_mean':s.mean(),'validation_crps':vw@losses,'coverage_90':vw@((y>=low)&(y<=high)),'q05':low,'q95':high})
    # Joint complete-cycle empirical bank; does not merge unrelated contact records.
    cols=FEATURES['cycles']; rng=np.random.default_rng(2033)
    for key,d in D['cycles'].groupby(GROUP):
        v=V['cycles'].loc[(V['cycles'].age_group==key[0])&(V['cycles'].condition==key[1])]
        for col in cols: d=clean(d,col); v=clean(v,col)
        if d.subject.nunique()<2 or v.empty: continue
        w=weights(d); vw=weights(v); x=d[cols].to_numpy(float); y=v[cols].to_numpy(float)
        mean=w@x; sd=np.sqrt(w@((x-mean)**2)); sd=np.maximum(sd,1e-9)
        z=(x-mean)/sd; yz=(y-mean)/sd
        # Exact weighted empirical energy score vs deterministic seeded independent marginal draws.
        es=cdist(yz,z)@w-.5*(w@cdist(z,z)@w)
        independent=np.column_stack([rng.choice(z[:,j],size=2048,p=w) for j in range(len(cols))])
        es_ind=cdist(yz,independent).mean(axis=1)-pdist(independent).sum()/len(independent)**2
        joint.append({'age_group':key[0],'condition':key[1],'development_n':len(d),'validation_n':len(v),'development_participants':d.subject.nunique(),'validation_participants':v.subject.nunique(),'joint_empirical_energy_score':vw@es,'independent_marginals_energy_score':vw@es_ind})
        banks.append(d.assign(sampling_weight_within_group=w))
    s=pd.DataFrame(scores); require(not s.empty,'no evaluable distributions')
    s.to_csv(out/'validation_scores.csv',index=False)
    best=s.sort_values(['validation_crps','model']).groupby(['source']+GROUP+['feature'],as_index=False).first(); best.to_csv(out/'validation_best_models.csv',index=False)
    pd.DataFrame(qc).to_csv(out/'participant_coverage.csv',index=False); pd.DataFrame(audit).to_csv(out/'qc_reason_counts.csv',index=False)
    pd.DataFrame(joint).to_csv(out/'joint_validation.csv',index=False)
    if banks: pd.concat(banks).to_csv(out/'development_joint_cycle_bank.csv',index=False)
    dump(out/'development_fits.json',allfits)
    # Compare force demand of all accepted contacts vs contacts attached to complete cycles.
    rows=[]
    for split,F in [('development',D),('validation',V)]:
        for key,g in F['contacts'].groupby(GROUP):
            c=F['cycles'].loc[(F['cycles'].age_group==key[0])&(F['cycles'].condition==key[1])]
            g=clean(g,'early_peak_mu_50N'); c=clean(c,'early_peak_mu_50N')
            if len(g) and len(c): rows.append(dict(age_group=key[0],condition=key[1],split=split,all_contact_mean=weights(g)@g.early_peak_mu_50N.to_numpy(),cycle_start_contact_mean=weights(c)@c.early_peak_mu_50N.to_numpy(),all_contact_participants=g.subject.nunique(),cycle_participants=c.subject.nunique()))
    pd.DataFrame(rows).to_csv(out/'cycle_selection_audit.csv',index=False)
    inputs={str(b/k):sha(b/k) for b in [dev,val] for k in ['manifest.json','participant_split.csv','trials.csv','contacts.csv','cycles.csv','qc.csv']}
    dump(out/'manifest.json',{'inputs':inputs,'script_sha256':sha(Path(__file__)),'quantile_count':NQ,'joint_seed':2033,'test_used':False,'methods':'participant-equal weights within age/condition; CRPS quantile approximation; gamma method of moments; joint complete-cycle empirical energy score vs independent marginal draws'})
    summary={'development_participants':24,'validation_participants':9,'model_scores':len(s),'evaluated_feature_groups':len(best),'best_model_counts':{str(k):int(v) for k,v in best.model.value_counts().items()},'joint_groups':len(joint),'test_used':False,'limitations':'Exploratory model selection on small validation cohort; repeated measurements not independent participants. No uncertainty intervals or clinical calibration. Clearance is signed static-relative marker proxy. Joint bank conditional on accepted complete cycles. No automatic adoption of validation winners; test remains untouched.'}
    dump(out/'summary.json',summary); print(json.dumps(summary,indent=2)); print(best[['source']+GROUP+['feature','model','validation_crps','coverage_90']].to_string(index=False))

def self_test():
    d=pd.DataFrame({'subject':[1,1,2],'x':[1.,3.,5.]}); w=weights(d); assert np.allclose(w,[.25,.25,.5]); assert np.isclose(w@d.x,3.5)
    assert np.allclose(crps(np.array([0.,2.]),np.ones(512)),[1.,1.]); assert np.allclose(crps(np.array([0.,1.,2.]),np.array([0.,2.])),[.5,.5,.5])
    for n,p in fits(d.x.to_numpy(),w,False).items(): assert np.isfinite(quantiles(n,p,np.array([.05,.5,.95]))).all()
    assert 'normal' in fits(np.array([-1.,0.,2.]),w,True)
    print('[PASS] participant weights, CRPS controls, positive and signed distributions')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--development',type=Path,default=Path('results/E10/empirical_gait_development')); p.add_argument('--validation',type=Path,default=Path('results/E10/empirical_gait_validation')); p.add_argument('--output',type=Path,default=Path('results/E10/empirical_distribution_pilot')); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test()
    else: run(a.development,a.validation,a.output)
