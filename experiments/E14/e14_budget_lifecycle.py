#!/usr/bin/env python3
"""E14 finite-bank single-occupant budget and conditional lifecycle optimization.
Run from either original project root or independent housing workspace. No earlier outputs modified.
"""
import argparse, multiprocessing
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
import e14_single_occupant as so
opt,mc,old=so.opt,so.mc,so.old
OUT=Path('results/E14/budget_lifecycle'); PAIR=opt.PAIR; CTX=PAIR+['profile']; MET=opt.METRICS
EPS=1e-10; BUDGETS=(0,100,250,500,1000,2500,5000,10000,20000)
POLICIES=('no_retrofit','fixed_package','best_single','nominal','environmental_robust','robust','guarded','lifecycle_mean','lifecycle_worst')
WEIGHTS=so.WEIGHTS; ANNUAL=1493.; DISCOUNT=.03; YEARS=10
FACTOR=sum((1+DISCOUNT)**-t for t in range(1,YEARS+1)); COEFF=.3*.5*.5
LIMIT='Single-occupant finite-bank optimization with fixed development normalization and central illustrative construction rates. Post-hoc housing protocol; replay uses fresh simulation draws, not clinical validation. Equal-family and equal-five weights are engineering assumptions. No-retrofit fallback always allowed; fixed package can be unavailable or unaffordable. Worst reduction is undefined for positive candidate loss in a zero-baseline scenario (counts as target failure); no positive baseline means no positive reduction credit. Guard is componentwise estimated-mean non-worsening, not clinical equivalence. Economic selection is conditional on assumed transfer and cost response, comparable constant 2023 dollars, no maintenance or mortality. Acute gross savings in 2018 USD reported separately, not additive. Payer shares population-level allocations, not claims. Reference-preserving screen not full compliance.'
need=so.need; sha=so.sha; read=so.read; dump=so.dump; check=so.check

def reductions(a,b):
    # a [design,scenario], b [scenario]; strict zero-baseline handling.
    pos=b>EPS
    mean=1-a.sum(1)/b.sum() if b.sum()>EPS else np.zeros(len(a))
    invalid=(a[:,~pos]>EPS).any(1)
    worst=(1-a[:,pos]/b[pos]).min(1) if pos.any() else np.zeros(len(a))
    worst=np.where(invalid,-np.inf,worst)
    nominal=1-a[:,opt.NOM]/b[opt.NOM] if b[opt.NOM]>EPS else np.where(a[:,opt.NOM]<=EPS,0.,-np.inf)
    return mean,worst,nominal,bool(pos.any())

def choose(raw,cost,ids,bi,scale,w,single,env,fixed,budget):
    loss=(raw/scale*w).sum(-1);mean,worst,nom,positive=reductions(loss,loss[bi]);ok=cost<=budget+EPS
    guard=(raw<=raw[bi]+EPS).all((1,2)); always=np.arange(len(ids))==bi
    def best(score,mask):
        ix=np.flatnonzero(ok&(mask|always));return min(ix,key=lambda j:(-float(score[j]),float(cost[j]),j!=bi,ids[j]))
    # No retrofit is the explicit fallback for restricted policies; not an unavailable selection.
    fixedj=bi if fixed is None or not ok[fixed] else fixed
    economic_mean=ANNUAL*FACTOR*COEFF*np.clip(mean,-1,1)-cost
    economic_worst=ANNUAL*FACTOR*COEFF*np.clip(worst,-1,1)-cost
    allmask=np.ones(len(ids),bool)
    js=[bi,fixedj,best(worst,single),best(nom,allmask),best(worst,env),best(worst,allmask),best(worst,guard),best(economic_mean,allmask),best(economic_worst,allmask)]
    return js,mean,worst,nom,guard,positive

def freeze(out):
    need(not out.exists() or not any(out.iterdir()),'output exists; preserve it')
    prior=so.OUT;pm=read(prior/'manifest.json');check(pm['inputs']);check({str(prior/k):v for k,v in pm['artifacts'].items()})
    cat,records,scores,_=opt.load();c=pd.read_csv(so.E13/'candidate_costs.csv');c=c[(c.scope=='route_rooms')&(c.cost_level=='central')];need(not c.candidate_id.duplicated().any(),'duplicate cost');cost=c.set_index('candidate_id').cost_usd;need(np.isfinite(cost).all() and (cost>=0).all(),'bad cost')
    geo={cid:{r['radius_m']:r for r in rr} for cid,rr in records.items()};meta={cid:rr[0] for cid,rr in records.items()};base={tuple(r[k] for k in PAIR):cid for cid,r in meta.items() if r['baseline']}
    coverage=pd.read_csv(prior/'coverage.csv');scales=pd.read_csv(prior/'scales.csv').set_index(CTX);groups=scores.groupby(CTX,sort=True);rows=[]
    for r in coverage[coverage.status=='INCLUDED'].itertuples(index=False):
        ctx=tuple(getattr(r,k) for k in CTX);p=ctx[-1];rad=opt.PROFILES[p];bid=base[ctx[:-1]];ss=groups.get_group(ctx)
        ids=sorted(i for i in ss.candidate_id.unique() if i in cost.index and rad in geo[i] and opt.preserve(geo[bid][rad]['reference_checks'],geo[i][rad]['reference_checks']));need(len(ids)==r.candidates and bid in ids,'candidate bank changed')
        ix=pd.MultiIndex.from_product([ids,opt.MODELS,opt.SCENARIOS],names=['candidate_id','model','scenario']);raw=ss.set_index(ix.names).reindex(ix)[MET].to_numpy(float).reshape(len(ids),12,5);need(np.isfinite(raw).all(),'missing score')
        scale=scales.loc[ctx,MET].to_numpy(float);need(np.all(scale>0),'bad scale');bi=ids.index(bid);cc=cost.loc[ids].to_numpy(float);need(abs(cc[bi])<EPS,'baseline cost not zero')
        chg=[opt.changes(meta[i]) for i in ids];single=np.array([len(x)==1 for x in chg]);env=np.array([not(set(x)&{'X1','X2'}) for x in chg]);fixed=next((j for j,i in enumerate(ids) if tuple(meta[i][k] for k in opt.KEYS)==so.STANDARD),None)
        for name,w in WEIGHTS.items():
            for budget in BUDGETS:
                js,mean,worst,nom,guard,positive=choose(raw,cc,ids,bi,scale,w,single,env,fixed,budget)
                for pol,j in zip(POLICIES,js):
                    rows.append(dict(zip(CTX,ctx))|dict(weighting=name,budget_usd=budget,policy=pol,baseline_id=bid,candidate_id=ids[j],cost_usd=float(cc[j]),changed_variables='+'.join(chg[j]),fixed_available=fixed is not None,fallback=bool(j==bi and pol!='no_retrofit'),development_mean_reduction=float(mean[j]),development_worst_reduction=float(worst[j]) if np.isfinite(worst[j]) else None,development_guard=bool(guard[j]),development_positive_baseline=positive))
    need(rows,'no rows');out.mkdir(parents=True);pd.DataFrame(rows).to_csv(out/'decisions.csv.gz',index=False,compression='gzip');scales.reset_index().to_csv(out/'scales.csv',index=False);coverage.to_csv(out/'coverage.csv',index=False)
    inputs=dict(pm['inputs']);inputs.update({str(prior/k):v for k,v in pm['artifacts'].items()});inputs.update({str(p):sha(p) for p in [prior/'manifest.json',opt.E12/'scores.csv.gz',Path(__file__),Path(so.__file__)]})
    dump(out/'manifest.json',dict(inputs=inputs,artifacts={k:sha(out/k) for k in ['decisions.csv.gz','scales.csv','coverage.csv']},development_seed=pm['development_seed'],budgets=list(BUDGETS),weights={k:v.tolist() for k,v in WEIGHTS.items()},economic_selection=dict(annual=ANNUAL,alpha=.3,transfer=.5,medical_multiplier=.5,years=YEARS,discount=DISCOUNT),limitations=LIMIT));print('frozen',len(rows), 'rows',flush=True)

def housemean(z,keys,cols):
    return z.groupby(keys+['house_index'])[cols].mean().groupby(keys).mean().reset_index()

def report(z,rep):
    keys=['weighting','budget_usd','policy'];cols=['cost_usd','mean_reduction','worst_reduction','valid_worst','positive_baseline','component_guard','fallback','retrofit_selected']+[f'pass_{t}' for t in (10,25,50,75)]+[f'guard_pass_{t}' for t in (10,25,50,75)]
    for group,name in [(keys,'budget_summary.csv'),(keys+['profile'],'budget_by_profile.csv')]:
        a=housemean(z,group,cols);a=a.merge(z.groupby(group).size().rename('contexts').reset_index(),on=group);a.to_csv(rep/name,index=False)
    # Fixed budget matched differences, all contexts; no conditioning on success.
    ctx=CTX+['weighting','budget_usd'];r=z[z.policy=='robust'][ctx+['cost_usd','mean_reduction','worst_reduction','pass_10','pass_25','pass_50','pass_75']];q=z[z.policy!='robust'].merge(r,on=ctx,suffixes=('','_robust'),validate='many_to_one');q['extra_cost_robust']=q.cost_usd_robust-q.cost_usd;q['mean_gain_robust']=q.mean_reduction_robust-q.mean_reduction;q['worst_gain_robust']=q.worst_reduction_robust-q.worst_reduction
    for t in (10,25,50,75):q[f'robust_only_{t}']=q[f'pass_{t}_robust']&~q[f'pass_{t}'];q[f'other_only_{t}']=q[f'pass_{t}']&~q[f'pass_{t}_robust']
    housemean(q,keys,['extra_cost_robust','mean_gain_robust','worst_gain_robust']+[f'{p}_only_{t}' for p in ('robust','other') for t in (10,25,50,75)]).to_csv(rep/'matched_budget.csv',index=False)
    # Separate all-healthcare scenario (2023 USD) and acute encounter scenario (2018 USD).
    # q values are assumed encounter rates per fall, not observed probabilities.
    shares=np.array([66.4,4.4,12.7]);shares/=shares.sum();econ=[];prof=[]
    for name,alpha,transfer,med in [('zero',.3,0.,0.),('central',.3,.5,.5),('optimistic',.5,1.,1.),('adverse',.3,.5,-.5)]:
        x=z.copy();r=x.mean_reduction.clip(-1,1);effect=alpha*transfer*r;me=med*effect
        x['annual_falls_before']=.5;x['annual_falls_after']=.5*(1-effect);x['annual_prob_before']=1-np.exp(-.5);x['annual_prob_after']=1-np.exp(-x.annual_falls_after)
        x['annual_medical_before']=ANNUAL;x['annual_medical_after']=ANNUAL*(1-me);x['annual_gross_savings']=ANNUAL*me;x['medicare_gross']=x.annual_gross_savings*shares[0];x['medicaid_gross']=x.annual_gross_savings*shares[1];x['acute_before_2018']=.5*(.1*1104+.05*18412);x['acute_after_2018']=x.acute_before_2018*(1-me);x['acute_gross_2018']=x.acute_before_2018-x.acute_after_2018
        for years in (5,10):
            f=sum((1+DISCOUNT)**-t for t in range(1,years+1));x['net_present_savings']=x.annual_gross_savings*f-x.cost_usd;x['positive_npv']=x.net_present_savings>EPS;x['worst_based_npv']=(ANNUAL*med*alpha*transfer*x.worst_reduction.clip(-1,1)*f-x.cost_usd) if med>=0 else np.nan;x['break_even_medical_reduction']=x.cost_usd/(ANNUAL*f)
            c=['cost_usd','annual_falls_before','annual_falls_after','annual_prob_before','annual_prob_after','annual_medical_before','annual_medical_after','annual_gross_savings','net_present_savings','positive_npv','worst_based_npv','break_even_medical_reduction','medicare_gross','medicaid_gross','acute_before_2018','acute_after_2018','acute_gross_2018']
            for group,acc in [(keys,econ),(keys+['profile'],prof)]:acc.append(housemean(x,group,c).assign(economic_scenario=name,years=years,alpha=alpha,transfer=transfer,medical_multiplier=med))
    pd.concat(econ,ignore_index=True).to_csv(rep/'economic_summary.csv',index=False);pd.concat(prof,ignore_index=True).to_csv(rep/'economic_by_profile.csv',index=False)
    dump(rep/'economic_sources.json',dict(acute_reference='Reider et al., Injury 55 (2024) 111199, Table 2, DOI 10.1016/j.injury.2023.111199',acute_ed_2018=1104,acute_inpatient_2018=18412,assumed_encounters_per_fall=[.1,.05],annual_falls_assumed=.5,population_spending_reference='https://pmc.ncbi.nlm.nih.gov/articles/PMC13044968/',annual_population_spending_2023=ANNUAL,cochrane_reference='https://pubmed.ncbi.nlm.nih.gov/36893804/',limitations=LIMIT))

def replay(out,n,seed,workers):
    m=read(out/'manifest.json');check(m['inputs']);check({str(out/k):v for k,v in m['artifacts'].items()});need(seed!=m['development_seed'] and n>=512 and workers>=1,'invalid replay config')
    d=pd.read_csv(out/'decisions.csv.gz',keep_default_na=False);keys={(c,opt.PROFILES[p]) for c,p in zip(d.candidate_id,d.profile)}|{(c,opt.PROFILES[p]) for c,p in zip(d.baseline_id,d.profile)};rr=defaultdict(list);seen=set()
    with (opt.E11/'candidates.jsonl').open() as f:
        for line in f:
            r=json.loads(line);k=(r['candidate_id'],r['radius_m'])
            if k in keys:need(k not in seen,'duplicate route');seen.add(k);rr[int(r['house_index'])].append(r)
    need(seen==keys,'missing routes');rep=out/'replay';rep.mkdir(exist_ok=True);mf=rep/'manifest.json';cfg=dict(freeze=sha(out/'manifest.json'),seed=seed,replicates=n,keys=len(keys))
    if mf.exists():need(read(mf)==cfg,'replay config changed')
    else:need(not any(rep.iterdir()),'replay directory not empty');dump(mf,cfg)
    (rep/'houses').mkdir(exist_ok=True);mc._BANKS=old.banks();tasks=[(rep,n,seed,i,r) for i,r in sorted(rr.items())]
    if workers==1:s=[mc.run_house(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:s=list(pool.map(mc.run_house,tasks))
    cols=['candidate_id','profile','model','scenario']+MET;scores=pd.concat([pd.read_csv(rep/'houses'/f"{x['house_index']}.csv.gz",usecols=cols) for x in s],ignore_index=True);need(not scores.duplicated(cols[:4]).any(),'duplicate replay score');ix=pd.MultiIndex.from_product([opt.MODELS,opt.SCENARIOS],names=['model','scenario']);lookup={k:g.set_index(['model','scenario']).reindex(ix)[MET].to_numpy(float) for k,g in scores.groupby(['candidate_id','profile'],sort=False)};need(all(np.isfinite(a).all() for a in lookup.values()),'missing replay data')
    sc=pd.read_csv(out/'scales.csv').set_index(CTX);cache={};rows=[]
    for r in d.to_dict('records'):
        ctx=tuple(r[k] for k in CTX);p=ctx[-1];cid,bid,w=r['candidate_id'],r['baseline_id'],r['weighting'];k=(cid,bid,p,w)
        if k not in cache:
            a,b=lookup[cid,p],lookup[bid,p];scale=sc.loc[ctx,MET].to_numpy(float);al=(a/scale*WEIGHTS[w]).sum(-1);bl=(b/scale*WEIGHTS[w]).sum(-1);mean,worst,nom,pos=reductions(al[None,:],bl);guard=bool(np.all(a<=b+EPS));valid=bool(np.isfinite(worst[0]));v=dict(mean_reduction=float(mean[0]),worst_reduction=float(worst[0]) if valid else np.nan,valid_worst=valid,positive_baseline=pos,component_guard=guard,retrofit_selected=cid!=bid)
            for t in (10,25,50,75):
                passed=bool(pos and np.all(al<=(1-t/100)*bl+EPS));v[f'pass_{t}']=passed;v[f'guard_pass_{t}']=passed and guard
            cache[k]=v
        rows.append(r|cache[k])
    z=pd.DataFrame(rows);need((z.cost_usd<=z.budget_usd+EPS).all(),'budget exceeded');z.to_csv(rep/'decisions_replay.csv.gz',index=False,compression='gzip');report(z,rep);dump(rep/'summary.json',dict(houses=len(rr),contexts=int(z[CTX].drop_duplicates().shape[0]),decision_rows=len(z),score_rows=len(scores),journey_scenario_evaluations=len(scores)*n,limitations=LIMIT));print((rep/'summary.json').read_text())

def selftest():
    raw=np.ones((4,12,5));raw[1]=.8;raw[1,opt.NOM]=.2;raw[2]=.6;raw[3]=.3;cc=np.array([0.,50.,100.,500.]);mask=np.array([False,True,True,False]);js,*_=choose(raw,cc,['b','a','c','d'],0,np.ones(5),WEIGHTS['equal_families'],mask,mask,None,100);assert js[:7]==[0,0,2,1,2,2,2];assert js[-2:]==[2,2];js,*_=choose(raw,cc,['b','a','c','d'],0,np.ones(5),WEIGHTS['equal_families'],mask,mask,None,0);assert js==[0]*9;mean,worst,_,_=reductions(np.array([[1.,.1]+[0.]*10,[0.]*12]),np.array([1.]+[0.]*11));assert np.isneginf(worst[0]) and worst[1]==1;assert abs(.5*(.1*1104+.05*18412)-515.5)<EPS
    print('[PASS] budget feasibility, nominal/robust selection, lifecycle selection, zero baseline and acute cost')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['freeze','replay']);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--replicates',type=int,default=512);p.add_argument('--seed',type=int,default=2045);p.add_argument('--workers',type=int,default=8);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:selftest()
    elif a.stage=='freeze':freeze(a.output)
    elif a.stage=='replay':replay(a.output,a.replicates,a.seed,a.workers)
    else:p.error('choose stage')
