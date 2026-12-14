#!/usr/bin/env python3
"""E14 single-occupant reassessment. Run from development root OR held-out workspace.
Freeze before replay. No changes to earlier files. Clinical/economic projections conditional only.
"""
import argparse, json, sys, multiprocessing
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
for f in (HERE.parent/'E12',HERE.parent/'E13',HERE):sys.path.insert(0,str(f))
import e12_furnished_monte_carlo as mc
import e13_furnished_pareto as opt
import e14_fixed_occupant_cost as old
OUT=Path('results/E14/single_occupant'); E13=Path('results/E13/furnished_pareto')
PAIR=opt.PAIR; MET=opt.METRICS; EPS=1e-10
WEIGHTS={'equal_families':np.array([.5,.125,.125,.125,.125]),'equal_five':np.ones(5)/5}
TARGETS=(.1,.25,.5,.75); LEVELS=('low','central','high')
POLICIES=('no_retrofit','fixed_threshold_light','best_single','nominal','environmental_robust','robust','guarded')
STANDARD=tuple([0.,0.,0.,'existing',10.,2.,'manual','none',.30,'abrupt','existing','standard'])
LIMIT='Single occupant; common per-occupant feasible bank only. Post-hoc protocol revision following previous housing results; fresh seeds test simulation stability, not untouched external clinical validation. All proxies and weights nonclinical. Fixed package is illustrative, not a certified conventional practice. Existing reference-preserving screen is not full compliance. Costs illustrative; economic scenarios assume comparable real dollar units and no causal calibration.'
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return mc.sha(p)
def read(p):return mc.readj(p)
def dump(p,x):mc.dump(p,x)
def check(d):
    for p,h in d.items():need(Path(p).is_file() and sha(p)==h,'input changed '+p)
def choices(raw,cost,ids,base,weights,target,single,env,fixed,scale):
    loss=(raw/scale*weights).sum(-1);b=loss[base];ok=loss<=(1-target)*b+EPS
    valid=np.any(b>EPS);allok=ok.all(1)&valid;guard=(raw<=raw[base]+EPS).all((1,2))
    def pick(mask):
        i=np.flatnonzero(mask);return None if not len(i) else min(i,key=lambda j:(float(cost[j]),ids[j]))
    return [base,fixed,pick(allok&single),pick(ok[:,opt.NOM]&(b[opt.NOM]>EPS)),pick(allok&env),pick(allok),pick(allok&guard)],loss

def freeze(out):
    need(not out.exists() or not any(out.iterdir()),'existing output; preserve it')
    m=read(E13/'manifest.json');check(m['inputs']);need(sha(E13/'frozen_decisions.csv.gz')==m['decisions_sha256'],'E13 frozen hash mismatch')
    cat,records,scores,_=opt.load();c=pd.read_csv(E13/'candidate_costs.csv');c=c[c.scope=='route_rooms'];cost=c.pivot(index='candidate_id',columns='cost_level',values='cost_usd');need(np.isfinite(cost[list(LEVELS)]).all().all() and (cost[list(LEVELS)]>=0).all().all(),'bad costs')
    geo={cid:{r['radius_m']:r for r in rr} for cid,rr in records.items()};meta={cid:rr[0] for cid,rr in records.items()};base={tuple(r[k] for k in PAIR):cid for cid,r in meta.items() if r['baseline']}
    groups=scores.groupby(PAIR+['profile'],sort=True);rows=[];coverage=[];scales=[]
    for pk,g in cat[cat.baseline==True].groupby(PAIR,sort=True):
        for p,rad in opt.PROFILES.items():
            context=(*pk,p);bid=base.get(pk);reason='INCLUDED';ids=[]
            if bid is None or rad not in geo[bid]:reason='NO_FEASIBLE_BASELINE'
            elif context not in groups.groups:reason='NO_SCORES'
            else:
                ss=groups.get_group(context);ids=sorted(i for i in ss.candidate_id.unique() if i in cost.index and rad in geo[i] and opt.preserve(geo[bid][rad]['reference_checks'],geo[i][rad]['reference_checks']))
                if bid not in ids:reason='NO_COSTED_BASELINE'
            coverage.append(dict(zip(PAIR+['profile'],context))|dict(status=reason,candidates=len(ids)))
            if reason!='INCLUDED':continue
            ix=pd.MultiIndex.from_product([ids,opt.MODELS,opt.SCENARIOS],names=['candidate_id','model','scenario']);raw=ss.set_index(ix.names).reindex(ix)[MET].to_numpy(float).reshape(len(ids),12,5);need(np.isfinite(raw).all(),'missing scores')
            scale=raw.max(axis=(0,1));scale=np.where(scale>0,scale,1.);scales.append(dict(zip(PAIR+['profile'],context))|dict(zip(MET,scale.tolist())))
            bi=ids.index(bid);chg=[opt.changes(meta[i]) for i in ids];single=np.array([len(x)==1 for x in chg]);env=np.array([not(set(x)&{'X1','X2'}) for x in chg]);fixed=next((j for j,i in enumerate(ids) if tuple(meta[i][k] for k in opt.KEYS)==STANDARD),None)
            for name,w in WEIGHTS.items():
                for t in TARGETS:
                    for lev in LEVELS:
                        cc=cost.loc[ids,lev].to_numpy(float);ii,loss=choices(raw,cc,ids,bi,w,t,single,env,fixed,scale)
                        for pol,j in zip(POLICIES,ii):
                            rows.append(dict(zip(PAIR+['profile'],context))|dict(weighting=name,target=t,cost_level=lev,policy=pol,baseline_id=bid,candidate_id='' if j is None else ids[j],cost_usd=None if j is None else float(cc[j]),changed_variables='' if j is None else '+'.join(chg[j]),development_all_pass=False if j is None else bool(np.any(loss[bi]>EPS) and np.all(loss[j]<=(1-t)*loss[bi]+EPS)),development_nominal_pass=False if j is None else bool(loss[bi,opt.NOM]>EPS and loss[j,opt.NOM]<=(1-t)*loss[bi,opt.NOM]+EPS)))
        print('freeze',pk,flush=True)
    need(rows,'no contexts');out.mkdir(parents=True);pd.DataFrame(rows).to_csv(out/'decisions.csv.gz',index=False,compression='gzip');pd.DataFrame(scales).to_csv(out/'scales.csv',index=False);pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    ins=dict(m['inputs']);ins.update(read(opt.E12/'manifest.json')['inputs']);ins.update({str(p):sha(p) for p in [E13/'candidate_costs.csv',E13/'manifest.json',Path(__file__),Path(mc.__file__),Path(opt.__file__),Path(old.__file__)]})
    dump(out/'manifest.json',dict(inputs=ins,artifacts={k:sha(out/k) for k in ['decisions.csv.gz','scales.csv','coverage.csv']},weights={k:v.tolist() for k,v in WEIGHTS.items()},standard=list(STANDARD),development_seed=read(opt.E12/'manifest.json')['seed'],limitations=LIMIT))
    print(pd.DataFrame(coverage).status.value_counts().to_string());print('frozen rows',len(rows))

def replay(out,n,seed,workers):
    m=read(out/'manifest.json');check(m['inputs']);check({str(out/k):v for k,v in m['artifacts'].items()});need(seed!=m['development_seed'] and n>=512 and workers>=1,'invalid replay settings')
    d=pd.read_csv(out/'decisions.csv.gz',keep_default_na=False);d.cost_usd=pd.to_numeric(d.cost_usd,errors='coerce');keys={(c,opt.PROFILES[p]) for r in d.itertuples() for c,p in [(r.baseline_id,r.profile),(r.candidate_id,r.profile)] if c}
    rr=defaultdict(list);seen=set()
    with (opt.E11/'candidates.jsonl').open() as f:
        for line in f:
            r=json.loads(line);k=(r['candidate_id'],r['radius_m'])
            if k in keys:need(k not in seen,'duplicate route');seen.add(k);rr[int(r['house_index'])].append(r)
    need(seen==keys,'missing route');rep=out/'replay';rep.mkdir(exist_ok=True);mf=rep/'manifest.json';cfg=dict(freeze=sha(out/'manifest.json'),seed=seed,replicates=n,keys=len(keys))
    if mf.exists():need(read(mf)==cfg,'replay config changed')
    else:need(not any(rep.iterdir()),'replay output not empty');dump(mf,cfg)
    (rep/'houses').mkdir(exist_ok=True);mc._BANKS=old.banks();tasks=[(rep,n,seed,i,r) for i,r in sorted(rr.items())]
    if workers==1:s=[mc.run_house(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:s=list(pool.map(mc.run_house,tasks))
    cols=['candidate_id','profile','model','scenario']+MET; scores=pd.concat([pd.read_csv(rep/'houses'/f"{x['house_index']}.csv.gz",usecols=cols) for x in s],ignore_index=True);need(not scores.duplicated(cols[:4]).any(),'duplicate replay score')
    ix=pd.MultiIndex.from_product([opt.MODELS,opt.SCENARIOS],names=['model','scenario']);lookup={k:g.set_index(['model','scenario']).reindex(ix)[MET].to_numpy(float) for k,g in scores.groupby(['candidate_id','profile'],sort=False)};need(all(np.isfinite(a).all() for a in lookup.values()),'missing replay data')
    sc=pd.read_csv(out/'scales.csv').set_index(PAIR+['profile']);rows=[];cache={}
    for r in d.to_dict('records'):
        k=(r['candidate_id'],r['baseline_id'],r['profile'],r['weighting'],r['target']);cid,bid,p,w,t=k
        if k not in cache:
            v=dict(replay_pass=False,component_guard=False,guarded_pass=False,mean_reduction=np.nan,worst_reduction=np.nan)
            if cid:
                scale=sc.loc[tuple(r[x] for x in PAIR)+ (p,),MET].to_numpy(float);a=lookup[cid,p];b=lookup[bid,p];al=(a/scale*WEIGHTS[w]).sum(-1);bl=(b/scale*WEIGHTS[w]).sum(-1);ok=bool(np.any(bl>EPS) and np.all(al<=(1-t)*bl+EPS));guard=bool(np.all(a<=b+EPS));positive=bl>EPS;worst=float(np.min(1-al[positive]/bl[positive])) if positive.any() and not np.any((~positive)&(al>EPS)) else np.nan
                v=dict(replay_pass=ok,component_guard=guard,guarded_pass=ok and guard,mean_reduction=float(1-al.sum()/bl.sum()) if bl.sum()>EPS else np.nan,worst_reduction=worst)
            cache[k]=v
        rows.append(r|cache[k])
    z=pd.DataFrame(rows);z['selected']=z.candidate_id.ne('');z['passing_cost']=z.cost_usd.where(z.replay_pass);z.to_csv(rep/'decisions_replay.csv.gz',index=False,compression='gzip')
    kk=['weighting','target','cost_level','policy'];aggregate(z,kk).to_csv(rep/'policy_summary.csv',index=False);aggregate(z,kk+['profile']).to_csv(rep/'profile_summary.csv',index=False)
    ctx=PAIR+['profile','weighting','target','cost_level'];ref=z[z.policy=='robust'][ctx+['replay_pass','cost_usd']].rename(columns={'replay_pass':'robust_pass','cost_usd':'robust_cost'});q=z[z.policy!='robust'].merge(ref,on=ctx,validate='many_to_one');q['both_pass']=q.replay_pass&q.robust_pass;q['robust_savings']=(q.cost_usd-q.robust_cost).where(q.both_pass);q['robust_only']=q.robust_pass&~q.replay_pass;q['reference_only']=q.replay_pass&~q.robust_pass;q['reference_matched_cost']=q.cost_usd.where(q.both_pass);q['robust_matched_cost']=q.robust_cost.where(q.both_pass)
    cols2=['both_pass','robust_only','reference_only','robust_savings','reference_matched_cost','robust_matched_cost'];a=q.groupby(kk+['house_index'])[cols2].mean().groupby(kk).mean();a=a.join(q.groupby(kk).agg(contexts=('policy','size'),matched=('both_pass','sum'))).reset_index();a['robust_savings_pct']=100*a.robust_savings/a.reference_matched_cost.replace(0,np.nan);a.to_csv(rep/'matched_vs_robust.csv',index=False)
    dump(rep/'summary.json',dict(houses=len(rr),score_rows=len(scores),journey_scenario_evaluations=len(scores)*n,decision_rows=len(z),limitations=LIMIT));print((rep/'summary.json').read_text())

def aggregate(z,keys):
    cols=['selected','replay_pass','guarded_pass','cost_usd','passing_cost','mean_reduction','worst_reduction'];h=z.groupby(keys+['house_index'])[cols].mean().groupby(keys).mean();return h.join(z.groupby(keys).agg(contexts=('policy','size'),passes=('replay_pass','sum'))).reset_index()

def economic(out):
    rep=out/'replay';d=pd.read_csv(rep/'decisions_replay.csv.gz');d=d[(d.cost_level=='central')&d.selected].copy();need(len(d)>0,'no decisions');# Not conditioning on replay success. Missing mappings separately counted.
    # All amounts in hypothetical constant 2023 dollars; construction price basis not empirically verified.
    shares=np.array([66.4,4.4,12.7]);shares/=shares.sum();keys=['weighting','target','policy'];rows=[];profiles=[]
    for alpha in (.1,.3,.5):
        for transfer in (0.,.5,1.):
            for med in (-.5,0.,.5,1.):
                for years in (5,10):
                    z=d.copy();r=z.mean_reduction.clip(-1,1);effect=alpha*transfer*r;medeffect=med*effect;z['annual_falls_before']=.5;z['annual_falls_after']=.5*(1-effect);z['annual_prob_before']=1-np.exp(-.5);z['annual_prob_after']=1-np.exp(-z.annual_falls_after);z['annual_medical_before']=1493.;z['annual_medical_after']=1493*(1-medeffect);z['annual_gross_savings']=1493*medeffect;factor=sum(1/1.03**t for t in range(1,years+1));z['net_present_savings']=z.annual_gross_savings*factor-z.cost_usd;z['break_even_medical_reduction']=z.cost_usd/(1493*factor);z['medicare_gross']=z.annual_gross_savings*shares[0];z['medicaid_gross']=z.annual_gross_savings*shares[1];z['private_gross']=z.annual_gross_savings*shares[2];z['mapped']=r.notna();cols=['mapped','cost_usd','annual_falls_before','annual_falls_after','annual_prob_before','annual_prob_after','annual_medical_before','annual_medical_after','annual_gross_savings','net_present_savings','break_even_medical_reduction','medicare_gross','medicaid_gross','private_gross'];h=z.groupby(keys+['house_index'])[cols].mean().groupby(keys).mean().reset_index();h=h.assign(alpha=alpha,transfer=transfer,medical_multiplier=med,years=years,discount=.03);rows.append(h); hp=z.groupby(keys+['profile','house_index'])[cols].mean().groupby(keys+['profile']).mean().reset_index();profiles.append(hp.assign(alpha=alpha,transfer=transfer,medical_multiplier=med,years=years,discount=.03))
    pd.concat(rows,ignore_index=True).to_csv(rep/'economic_scenarios.csv',index=False)
    pd.concat(profiles,ignore_index=True).to_csv(rep/'economic_by_profile.csv',index=False)
    # External whole-home intervention reference, not assigned to SafeRetrofit designs. Acute care only, 2018 USD.
    ext=[]
    for label,rate,rr in [('general_trial',1.319,.74),('high_risk_trial',1.847,.62)]:
        for q in [(0.07,.03),(.10,.05)]:
            for medrr in (.58,.91,1.,1.43):
                before=rate*(q[0]*1112+q[1]*18658);ext.append(dict(population=label,annual_falls_before=rate,fall_rate_ratio=rr,annual_falls_after=rate*rr,assumed_ed_per_fall=q[0],assumed_ip_per_fall=q[1],medical_rate_ratio=medrr,acute_cost_before_2018_usd=before,acute_cost_after_2018_usd=before*medrr,gross_acute_savings_2018_usd=before*(1-medrr)))
    pd.DataFrame(ext).to_csv(rep/'external_acute_benchmarks.csv',index=False)
    dump(rep/'economic_assumptions.json',dict(population_spending_2023=1493,payer_shares=dict(zip(['Medicare','Medicaid','private'],shares.tolist())),annual_falls=.5,fall_probability_model='Poisson illustrative, not calibrated to BRFSS',discount=.03,source_urls=['https://pmc.ncbi.nlm.nih.gov/articles/PMC13044968/','https://pmc.ncbi.nlm.nih.gov/articles/PMC11829734/','https://pmc.ncbi.nlm.nih.gov/articles/PMC9998238/'],limitations='Uncalibrated transfer assumptions. Payer allocations use aggregate rounded spending shares, not patient claims. 2023 spending scenario and 2018 acute costs are separate, not additive. Net assumes construction costs in comparable constant 2023 dollars, no maintenance, mortality, move-out or cost escalation. No-benefit and adverse medical scenarios included. Not realized savings.'))
    print('economic scenario summaries saved')

def selftest():
    raw=np.ones((3,12,5));raw[1]=.6;raw[1,opt.NOM]=.4;raw[2]=.4;cc=np.array([0.,50.,100.]);mask=np.array([False,True,True]);i,_=choices(raw,cc,['b','a','c'],0,WEIGHTS['equal_families'],.5,mask,mask,None,np.ones(5));assert i==[0,None,2,1,2,2,2];assert all(abs(w.sum()-1)<EPS for w in WEIGHTS.values());assert abs(1493*.3*.5*.5-111.975)<EPS;print('[PASS] nominal vs robust, fixed package unavailable, guards and economic arithmetic')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['freeze','replay','economic']);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--replicates',type=int,default=512);p.add_argument('--seed',type=int,default=2041);p.add_argument('--workers',type=int,default=8);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:selftest()
    elif a.stage=='freeze':freeze(a.output)
    elif a.stage=='replay':replay(a.output,a.replicates,a.seed,a.workers)
    elif a.stage=='economic':economic(a.output)
    else:p.error('choose stage')
