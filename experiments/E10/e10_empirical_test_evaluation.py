#!/usr/bin/env python3
"""Freeze E10b.4 predictions, then evaluate untouched WBDS test participants.
Run from repository root alongside e10_empirical_distribution_pilot.py.
No refitting or test-driven model selection. Conditional gait predictions only.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist,pdist
import e10_empirical_distribution_pilot as m

BASE=Path('results/E10')
PILOT=BASE/'empirical_distribution_pilot'
DEV=BASE/'empirical_gait_development'
VAL=BASE/'empirical_gait_validation'
TEST=BASE/'empirical_gait_test'
OUT=BASE/'empirical_test_evaluation'
KEY=['source','age_group','condition','feature','model']

def readj(p): return json.loads(p.read_text())
def verify(hashes):
    for p,h in hashes.items(): m.require(m.sha(Path(p))==h,'changed input: '+p)
def freeze():
    m.require(not TEST.exists() or not any(TEST.iterdir()),'test output already exists; cannot claim prospective freeze')
    m.require(not OUT.exists() or not any(OUT.iterdir()),'freeze output already exists')
    pm=readj(PILOT/'manifest.json'); verify(pm['inputs'])
    m.require(pm['script_sha256']==m.sha(Path(m.__file__)),'distribution code changed')
    m.require(pm['test_used'] is False,'pilot test flag')
    dm,dp,D=m.read(DEV,'development'); vm,vp,V=m.read(VAL,'validation')
    m.require(dp.equals(vp),'split differs')
    for k in ['parameters','source_sha256','script_sha256']: m.require(dm[k]==vm[k],k+' differs')
    f=readj(PILOT/'development_fits.json'); best=pd.read_csv(PILOT/'validation_best_models.csv')
    scores=pd.read_csv(PILOT/'validation_scores.csv')
    expected=scores.sort_values(['validation_crps','model']).groupby(KEY[:-1],as_index=False).first()
    m.require(set(map(tuple,best[KEY].to_numpy()))==set(map(tuple,expected[KEY].to_numpy())),'best rows differ from validation scores')
    lookup={tuple(r[k] for k in KEY):r for r in f}
    m.require(len(best)==54 and len(lookup)==len(f),'unexpected fit coverage')
    selected=[]
    for row in best[KEY].itertuples(index=False,name=None):
        for role,name in [('validation_selected',row[-1]),('empirical_reference','empirical')]:
            r=lookup[(*row[:-1],name)]; selected.append({**r,'role':role})
    files=['manifest.json','development_fits.json','validation_best_models.csv','validation_scores.csv','development_joint_cycle_bank.csv','joint_validation.csv']
    hashes={**pm['inputs'],**{str(PILOT/k):m.sha(PILOT/k) for k in files},str(Path(m.__file__)):m.sha(Path(m.__file__)),str(Path(__file__)):m.sha(Path(__file__))}
    OUT.mkdir(parents=True,exist_ok=True)
    m.dump(OUT/'frozen_predictions.json',selected)
    hashes[str(OUT/'frozen_predictions.json')]=m.sha(OUT/'frozen_predictions.json')
    m.dump(OUT/'frozen_manifest.json',{'inputs':hashes,'test_subjects':sorted(int(x) for x in dp.loc[dp.split=='test','Subject']),'extraction_parameters':dm['parameters'],'extraction_script_sha256':dm['script_sha256'],'source_sha256':dm['source_sha256'],'quantiles':m.NQ,'joint_seed':2033,'joint_draws':2048,'policy':'development-only fits; validation-selected winner and empirical reference, both joint approaches; no test refitting'})
    print('[PASS] Frozen',len(selected),'marginal predictions and both joint approaches; test output not present')

def evaluate():
    fm=readj(OUT/'frozen_manifest.json'); verify(fm['inputs'])
    dst=OUT/'test'; m.require(not dst.exists() or not any(dst.iterdir()),'test results already exist')
    tm,tp,T=m.read(TEST,'test'); dp=pd.read_csv(DEV/'participant_split.csv')
    m.require(dp.equals(tp),'test split assignment differs')
    m.require(sorted(tm['participants'])==fm['test_subjects'],'wrong test cohort')
    for k,fk in [('parameters','extraction_parameters'),('script_sha256','extraction_script_sha256'),('source_sha256','source_sha256')]: m.require(tm[k]==fm[fk],k+' changed')
    preds=readj(OUT/'frozen_predictions.json'); qs=(np.arange(fm['quantiles'])+.5)/fm['quantiles']; rows=[]; people=[]
    for r in preds:
        d=T[r['source']]; d=m.clean(d[(d.age_group==r['age_group'])&(d.condition==r['condition'])],r['feature'])
        base={k:r[k] for k in KEY+['role']}; p=r['parameters']; s=m.quantiles(r['model'],p,qs); lo,hi=m.quantiles(r['model'],p,np.array([.05,.95]))
        if d.empty:
            rows.append({**base,'status':'NO_TEST_MEASUREMENTS','test_n':0,'test_participants':0}); continue
        y=d[r['feature']].to_numpy(float); w=m.weights(d); loss=m.crps(y,s); inside=(y>=lo)&(y<=hi)
        rows.append({**base,'status':'PASS','test_n':len(d),'test_participants':d.subject.nunique(),'test_mean':w@y,'test_crps':w@loss,'coverage_90':w@inside,'q05':lo,'q95':hi})
        for subject,g in d.assign(loss=loss,inside=inside).groupby('subject'): people.append({**base,'subject':subject,'n':len(g),'crps':g.loss.mean(),'coverage_90':g.inside.mean()})
    bank=pd.read_csv(PILOT/'development_joint_cycle_bank.csv'); cols=m.FEATURES['cycles']; rng=np.random.default_rng(fm['joint_seed']); joint=[]; jointpeople=[]
    for key,d in bank.groupby(m.GROUP):
        v=T['cycles']; v=v[(v.age_group==key[0])&(v.condition==key[1])]
        for col in cols: d=m.clean(d,col); v=m.clean(v,col)
        w=m.weights(d); x=d[cols].to_numpy(float); mean=w@x; sd=np.maximum(np.sqrt(w@((x-mean)**2)),1e-9); z=(x-mean)/sd
        # Generate even for empty test groups, preserving fixed RNG order.
        n=fm['joint_draws']; independent=np.column_stack([rng.choice(z[:,j],size=n,p=w) for j in range(len(cols))])
        base=dict(age_group=key[0],condition=key[1],test_n=len(v),test_participants=v.subject.nunique())
        if v.empty: joint.append({**base,'status':'NO_TEST_MEASUREMENTS'}); continue
        y=(v[cols].to_numpy(float)-mean)/sd; vw=m.weights(v)
        es=cdist(y,z)@w-.5*(w@cdist(z,z)@w)
        ei=cdist(y,independent).mean(axis=1)-pdist(independent).sum()/n**2
        joint.append({**base,'status':'PASS','joint_empirical_energy_score':vw@es,'independent_marginals_energy_score':vw@ei,'joint_minus_independent':vw@(es-ei)})
        for subject,g in v.assign(joint=es,independent=ei).groupby('subject'): jointpeople.append({**base,'subject':subject,'n':len(g),'joint_es':g.joint.mean(),'independent_es':g.independent.mean()})
    r=pd.DataFrame(rows); j=pd.DataFrame(joint); passed=r[r.status=='PASS']; pivot=passed.pivot(index=KEY[:-1],columns='role',values='test_crps').dropna(); diff=pivot.validation_selected-pivot.empirical_reference
    dst.mkdir(parents=True,exist_ok=True)
    r.to_csv(dst/'test_marginal_scores.csv',index=False); pd.DataFrame(people).to_csv(dst/'test_participant_scores.csv',index=False); j.to_csv(dst/'test_joint_scores.csv',index=False); pd.DataFrame(jointpeople).to_csv(dst/'test_joint_participant_scores.csv',index=False)
    pivot.assign(selected_minus_empirical=diff).to_csv(dst/'test_model_comparisons.csv')
    m.dump(dst/'manifest.json',{'freeze_sha256':m.sha(OUT/'frozen_manifest.json'),'test_inputs':{str(TEST/k):m.sha(TEST/k) for k in ['manifest.json','participant_split.csv','trials.csv','contacts.csv','cycles.csv','qc.csv']}})
    summary={'test_participants':len(fm['test_subjects']),'marginal_predictions':len(r),'passed_predictions':len(passed),'paired_feature_groups':len(diff),'selected_better':int((diff< -1e-12).sum()),'empirical_better':int((diff>1e-12).sum()),'tied':int((abs(diff)<=1e-12).sum()),'joint_groups':len(j),'joint_groups_with_measurements':int((j.status=='PASS').sum()),'limitations':'Small participant cohort; scores conditional on accepted records, same study, no clinical fall validation. No pooled CRPS across incompatible units. No test refitting. Joint score independent comparator is a fixed Monte Carlo approximation.'}
    m.dump(dst/'summary.json',summary); print(json.dumps(summary,indent=2)); print(j.to_string(index=False))

def selftest():
    m.self_test(); p={'values':[1.,3.],'weights':[.5,.5]}; q=(np.arange(m.NQ)+.5)/m.NQ
    assert np.allclose(m.crps(np.array([1.,2.,3.]),m.quantiles('empirical',p,q)),.5)
    z=np.array([[0.,0.],[1.,1.]]); w=np.array([.5,.5]); es=cdist(z,z)@w-.5*(w@cdist(z,z)@w)
    assert np.allclose(es,np.sqrt(2)/4)
    print('[PASS] frozen-score numerical controls')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--stage',choices=['freeze','evaluate']); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: selftest()
    elif a.stage=='freeze': freeze()
    elif a.stage=='evaluate': evaluate()
    else: p.error('select --stage or --self-test')
