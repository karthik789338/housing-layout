#!/usr/bin/env python3
"""Frozen 12-house Radiance subset: paired hazard/economic sensitivity, direct vs two-bounce light.
Run from held-out housing workspace. No model fitting, design reselection, or prior output edits.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import e14_budget_lifecycle as bl
mc,opt,old=bl.mc,bl.opt,bl.old
RAD=Path('results/E14/radiance_verification')
E11=Path('results/E11/furnished_retrofit')
BUD=Path('results/E14/budget_lifecycle')
OUT=Path('results/E14/reflected_light_sensitivity')
LIMIT='Post-hoc sensitivity of the frozen 12-house optical subset only; paired common random numbers; no clinical, measured optical or population validation. Uses assumed diffuse reflectance and two ambient bounces, not a universal correction. Same installation flux, activation and contrast, fixed costs, frozen per-context scales. Economic results conditional on existing central medical assumptions.'
need=bl.need

def run(out,n,seed):
    need(n>=512,'at least 512 replicates');need(not out.exists() or not any(out.iterdir()),'output exists; preserve it')
    v=pd.read_csv(RAD/'verification.csv');need(len(v)==48 and (v.status=='PASS').all(),'expected complete frozen lighting subset')
    dec=pd.read_csv(BUD/'replay/decisions_replay.csv.gz');dec=dec[(dec.weighting=='equal_families')&(dec.budget_usd==1000)&dec.policy.isin(['nominal','lifecycle_mean'])];ctx=bl.CTX
    sc=pd.read_csv(BUD/'scales.csv').set_index(ctx);need(sc.index.is_unique,'duplicate scales')
    sel=dec.set_index(ctx+['policy']);need(sel.index.is_unique,'duplicate selections')
    keys=set(zip(v.candidate_id,v.radius_m));records={}
    with (E11/'candidates.jsonl').open() as f:
        for line in f:
            r=json.loads(line);k=(r['candidate_id'],r['radius_m'])
            if k in keys:need(k not in records,'duplicate route');records[k]=r
    need(set(records)==keys,'missing selected route');banks=old.banks();profiles={p[0]:p for p in mc.PROFILES};rows=[];inputs={str(p):mc.sha(p) for p in [RAD/'verification.csv',RAD/'manifest.json',BUD/'scales.csv',BUD/'replay/decisions_replay.csv.gz',E11/'candidates.jsonl',Path(__file__)]}
    for key,g in v.groupby(ctx,sort=True):
        need(set(g.role)=={'baseline','nominal','lifecycle_mean','lighting_20lux_control'},'missing role')
        p=profiles[key[-1]];rr=[records[r.candidate_id,r.radius_m] for r in g.itertuples()];pair=(key[0],(key[1],key[2]));steps=max(16,math.ceil(max(r['route_length_m'] for r in rr)/.125)+2);rng=np.random.default_rng(mc.seedfor(seed,key[0],(key[1],key[2]),key[-1]));u=np.clip(rng.random((4,n,steps)),1e-9,1-1e-9);gaits={m:banks.gait(p,m,u) for m in mc.MODELS}
        for r,vr in zip(rr,g.itertuples()):
            k=(r['candidate_id'],r['radius_m']);path=RAD/f'{k[0]}_r{int(k[1]*100)}'/'profile.csv';inputs[str(path)]=mc.sha(path);z=pd.read_csv(path);env=mc.environment(r)
            need(mc.sha(r['lighting']['profile'])==vr.profile_sha256 and mc.sha(r['geometry_path'])==vr.geometry_sha256,'lighting provenance mismatch')
            need(len(z)==len(env['d']) and np.allclose(z.distance_m,env['d'],atol=1e-8,rtol=0) and np.allclose(z.e11_lux,env['lux'],atol=1e-8,rtol=1e-8),'route or flux mismatch');need(np.isfinite(z.radiance_diffuse_lux).all() and (z.radiance_diffuse_lux>=0).all(),'bad reflected light')
            cost=0. if vr.role=='baseline' else (float(sel.loc[(*key,vr.role),'cost_usd']) if vr.role in ('nominal','lifecycle_mean') else np.nan)
            if vr.role in ('nominal','lifecycle_mean'):need(sel.loc[(*key,vr.role),'candidate_id']==vr.candidate_id,'frozen design mismatch')
            for mode,lux in [('direct',env['lux']),('diffuse',z.radiance_diffuse_lux.to_numpy(float))]:
                ee=env|{'lux':lux}
                for model in mc.MODELS:
                    for s in mc.SCENARIOS:
                        score=mc.evaluate(ee,gaits[model],p,s,banks,seed,pair,n)
                        rows.append(dict(zip(ctx,key))|dict(role=vr.role,candidate_id=r['candidate_id'],lighting=mode,model=model,scenario=s,cost_usd=cost,**score))
        print(key[0],'paired light evaluation complete',flush=True)
    out.mkdir(parents=True,exist_ok=True);d=pd.DataFrame(rows);d.to_csv(out/'scenario_scores.csv',index=False);index=pd.MultiIndex.from_product([opt.MODELS,opt.SCENARIOS],names=['model','scenario']);rec=[];w=bl.WEIGHTS['equal_families'];met=opt.METRICS
    for key,g in d.groupby(ctx+['lighting'],sort=True):
        scale=sc.loc[key[:-1],met].to_numpy(float);need(np.all(scale>0),'bad frozen scale');b=g[g.role=='baseline'].set_index(['model','scenario']).reindex(index)[met].to_numpy(float);need(np.isfinite(b).all(),'baseline missing');base=(b/scale*w).sum(-1)
        for role,a in g.groupby('role'):
            raw=a.set_index(['model','scenario']).reindex(index)[met].to_numpy(float);need(np.isfinite(raw).all(),'missing scenario');loss=(raw/scale*w).sum(-1);mr,wr,_,pos=bl.reductions(loss[None,:],base);cost=float(a.cost_usd.iloc[0]);mean=float(mr[0]);worst=float(wr[0]) if np.isfinite(wr[0]) else np.nan;coef=bl.ANNUAL*bl.COEFF*bl.FACTOR;rec.append(dict(zip(ctx+['lighting'],key))|dict(role=role,cost_usd=cost,mean_reduction=mean,worst_reduction=worst,valid_worst=bool(np.isfinite(worst)),positive_baseline=pos,component_guard=bool(np.all(raw<=b+bl.EPS)),mean_npv=coef*np.clip(mean,-1,1)-cost,worst_npv=coef*np.clip(worst,-1,1)-cost,**{m:float(raw[:,i].mean()) for i,m in enumerate(met)}))
    q=pd.DataFrame(rec);q.to_csv(out/'context_results.csv',index=False);cols=['cost_usd','mean_reduction','worst_reduction','valid_worst','positive_baseline','component_guard','mean_npv','worst_npv']+met;q.groupby(['lighting','role'])[cols].mean().to_csv(out/'summary.csv');a=q[q.lighting=='diffuse'].set_index(ctx+['role']);b=q[q.lighting=='direct'].set_index(ctx+['role']);delta=a[cols[:3]+['mean_npv','worst_npv']+met]-b[cols[:3]+['mean_npv','worst_npv']+met];delta.reset_index().to_csv(out/'paired_difference.csv',index=False);delta.groupby('role').mean().to_csv(out/'paired_summary.csv');mc.dump(out/'manifest.json',dict(inputs=inputs,seed=seed,replicates=n,houses=int(d.house_index.nunique()),scenario_rows=len(d),journey_scenario_evaluations=len(d)*n,limitations=LIMIT));print((out/'summary.csv').read_text())

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',type=Path,default=OUT);a.add_argument('--replicates',type=int,default=512);a.add_argument('--seed',type=int,default=2050);a.add_argument('--self-test',action='store_true');v=a.parse_args()
    if v.self_test:bl.selftest();print('[PASS] frozen reduction and economic coefficient checks')
    else:run(v.output,v.replicates,v.seed)
