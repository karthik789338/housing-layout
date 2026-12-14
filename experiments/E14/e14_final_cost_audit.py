#!/usr/bin/env python3
"""Read-only sensitivity of frozen E14 decisions; writes only a new audit folder.
No re-selection, no simulator execution, no clinical inference.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

PAIR=['house_index','bed_id','toilet_id']; KEY=PAIR+['profile']
MET=['slip_mean_deficit','trip_proxy_count','correction_excess_m','pitch_disturbance_radps','attenuation_weighted_exceedance_index']
WEIGHTS={'original_equal_five':np.ones(5)/5,'equal_slip_and_contact_families':np.array([.5,.125,.125,.125,.125]),'slip_and_trip_only':np.array([.5,.5,0,0,0])}
EPS=1e-10

def need(ok,msg):
    if not ok: raise ValueError(msg)
def bools(s): return s.astype(str).str.lower().eq('true')
def check(a,b,scale,target,w):
    return bool(np.all((a/scale)@w <= (1-target)*((b/scale)@w)+EPS) and np.all(a<=b+EPS))
def summarize(g,passcol):
    h=g.groupby('house_index')[passcol].mean(); p=g[g[passcol]]; c=p.groupby('house_index')[['reference_cost','cost_usd']].mean(); diff=c.reference_cost-c.cost_usd
    lo=hi=np.nan
    if len(diff)>=2:
        v=diff.to_numpy(); rng=np.random.default_rng(2037); lo,hi=np.quantile(v[rng.integers(len(v),size=(2000,len(v)))].mean(axis=1),[.025,.975])
    return dict(contexts=len(g),both_pass=len(p),houses_with_matches=len(c),house_equal_pass_rate=h.mean(),cheaper_both_pass=int((p.reference_cost>p.cost_usd+EPS).sum()),mean_shared_cost=c.reference_cost.mean(),mean_personal_cost=c.cost_usd.mean(),mean_savings=diff.mean(),savings_percent=100*diff.mean()/c.reference_cost.mean() if c.reference_cost.mean()>EPS else np.nan,bootstrap_low=lo,bootstrap_high=hi)
def run(root,out):
    need(not out.exists(),'audit output already exists; select new --output')
    f=root/'replay'; dtype={k:str for k in ['candidate_id','reference_id','baseline_id']}
    q=pd.read_csv(f/'matched_cost_savings.csv.gz',dtype=dtype)
    q=q[(q.screen=='component_guard')&(q.cost_level=='central')&(q.policy=='personal_all')&(q.comparator=='shared_all')].copy()
    need(len(q)>0 and not q.duplicated(KEY+['target']).any(),'invalid matched contexts')
    q['both_pass']=bools(q.both_pass);q['replay_pass']=bools(q.replay_pass);q['reference_pass']=bools(q.reference_pass)
    s=pd.read_csv(root/'scales.csv').set_index(KEY);need(s.index.is_unique,'duplicate scales')
    paths=sorted((f/'houses').glob('*.csv.gz'));need(paths,'no replay house scores')
    idxcols=['candidate_id','profile','model','scenario']; scores=pd.concat([pd.read_csv(p,usecols=idxcols+MET,dtype={'candidate_id':str}) for p in paths],ignore_index=True)
    need(not scores.duplicated(idxcols).any(),'duplicate scores')
    lookup={}
    for k,g in scores.groupby(idxcols[:2],sort=False):
        a=g.sort_values(idxcols[2:]);need(len(a)==12 and np.isfinite(a[MET]).all().all(),'incomplete score grid');lookup[k]=a[MET].to_numpy()
    rows=[]; detail=[]
    for r in q.to_dict('records'):
        p=r['profile']; pk=tuple(r[k] for k in KEY); scale=s.loc[pk,MET].to_numpy(float);need(np.isfinite(scale).all() and (scale>0).all(),'invalid scale')
        b=lookup[r['baseline_id'],p]; a=lookup.get((r['candidate_id'],p)); c=lookup.get((r['reference_id'],p)); target=r['target']
        for name,w in WEIGHTS.items():
            ap=a is not None and check(a,b,scale,target,w); cp=c is not None and check(c,b,scale,target,w)
            if name=='original_equal_five':need(ap==r['replay_pass'] and cp==r['reference_pass'],'original replay mismatch')
            rows.append({k:r[k] for k in KEY+['target','cost_usd','reference_cost']}|dict(weighting=name,personal_pass=ap,shared_pass=cp,both_pass=ap and cp))
        if target==.5 and a is not None:
            for j,m in enumerate(MET):
                detail.append({k:r[k] for k in KEY}|dict(metric=m,original_both_pass=r['both_pass'],baseline_raw=b[:,j].mean(),personal_raw=a[:,j].mean(),shared_raw=c[:,j].mean() if c is not None else np.nan,baseline_normalized=(b[:,j]/scale[j]).mean(),personal_normalized=(a[:,j]/scale[j]).mean(),max_personal_minus_baseline=(a[:,j]-b[:,j]).max()))
    z=pd.DataFrame(rows); sums=[]
    for (w,t),g in z.groupby(['weighting','target']):
        for name,h in [('all_profiles',g),('excluding_low_clearance',g[g.profile!='low_clearance_scenario'])]:
            sums.append(dict(weighting=w,target=t,profile_set=name,personal_pass_rate=h.replay_pass.mean() if 'replay_pass' in h else h.personal_pass.mean(),shared_pass_rate=h.shared_pass.mean(),**summarize(h,'both_pass')))
    d=pd.DataFrame(detail); matched=d[d.original_both_pass].groupby(['profile','metric','house_index'])[['baseline_raw','personal_raw','shared_raw','baseline_normalized','personal_normalized','max_personal_minus_baseline']].mean().groupby(['profile','metric']).mean().reset_index()
    out.mkdir(parents=True); result=pd.DataFrame(sums);result.to_csv(out/'weighting_and_profile_sensitivity.csv',index=False);matched.to_csv(out/'matched_component_means.csv',index=False);z.to_csv(out/'frozen_context_audit.csv.gz',index=False,compression='gzip')
    print(result.round(4).to_string(index=False));print('\n50% matched component means:');print(matched.round(5).to_string(index=False));print('\nPost-hoc diagnostic only: same frozen designs, no new optimality claim.')

def selftest():
    b=np.ones((12,5));a=b.copy();a[:,1:]=0
    assert check(a,b,np.ones(5),.75,WEIGHTS['original_equal_five'])
    assert not check(a,b,np.ones(5),.75,WEIGHTS['equal_slip_and_contact_families'])
    assert check(a,b,np.ones(5),.5,WEIGHTS['equal_slip_and_contact_families'])
    a[:,0]=1.1;assert not check(a,b,np.ones(5),.1,WEIGHTS['original_equal_five'])
    print('[PASS] original composite, family weighting and component guard')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--root',type=Path,default=Path('results/E14/independent_housing/results/E14/fixed_occupant_cost'));p.add_argument('--output',type=Path,default=Path('results/E14/final_cost_audit'));a=p.parse_args();selftest() if a.self_test else run(a.root,a.output)
