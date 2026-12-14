#!/usr/bin/env python3
"""E14: freeze minimum-cost fixed-occupant hazard-target decisions; fresh Monte Carlo replay.
Run from SafeRetrofit root in .venv-biomechanics. No model refitting, no new houses in this script.
"""
import argparse, json, sys, math, multiprocessing
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

# Reuse exact development code rather than implement a different simulator.
for folder in ('E12','E13'):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/folder))
import e12_furnished_monte_carlo as mc
import e13_furnished_pareto as opt

E13=Path('results/E13/furnished_pareto'); E11=opt.E11; E12=opt.E12; E10=mc.E10
OUT=Path('results/E14/fixed_occupant_cost')
TARGETS=(.10,.25,.50,.75); LEVELS=('low','central','high'); SCREENS=('composite','component_guard')
POLICIES=('personal_all','personal_no_width_changes','personal_single','shared_all')
PROFILES=list(opt.PROFILES); METRICS=opt.METRICS; PAIR=opt.PAIR; EPS=1e-10
LIMIT=('Fixed development houses, frozen selection and new Monte Carlo draws only. Same empirical development participants and simulator; not independent housing or clinical validation. '
       'Targets refer to relative reductions in equally weighted normalized hazard proxies in EVERY model-scenario combination. Zero reference means require zero candidate composite. '
       'Component guard requires no increase in each of five proxy means versus baseline; not statistical equivalence. Cost rates illustrative. No-width-change restriction excludes X1/X2, not all construction. '
       'All selections from common modeled-reference-preserving bank; missing targets retained. No annual injury cost, clinical fall probability or full code certification. No selection on replay results.')

def need(ok,msg):
    if not ok: raise ValueError(msg)
def read(p): return mc.readj(p)
def sha(p): return mc.sha(p)
def dump(p,v): mc.dump(p,v)
def check_hashes(d):
    for p,h in d.items(): need(Path(p).is_file() and sha(p)==h,'source changed: '+p)
def pkey(r): return tuple(r[k] for k in PAIR)
def boolcol(s):
    return s if s.dtype==bool else s.astype(str).str.lower().eq('true')

def target_masks(raw, base_i, scale, target, screen):
    # candidate x profile x model-scenario x metric; normalization frozen from development.
    base=raw[base_i]; loss=(raw/scale[None,:,None,:]).mean(axis=-1); b=loss[base_i]
    mask=np.all(loss <= (1-target)*b[None,:,:]+EPS,axis=2)
    if screen=='component_guard':mask &= np.all(raw<=base[None,:,:,:]+EPS,axis=(2,3))
    return mask,loss

def select(ids,cost,mask):
    ix=np.flatnonzero(mask)
    return None if not len(ix) else min(ix,key=lambda i:(float(cost[i]),ids[i]))

def freeze(out):
    need(not out.exists() or not any(out.iterdir()),'freeze output exists; preserve it, use fresh output')
    m=read(E13/'manifest.json');check_hashes(m['inputs']);need(sha(E13/'frozen_decisions.csv.gz')==m['decisions_sha256'],'E13 decisions changed')
    cat,records,scores,s=opt.load()
    costs=pd.read_csv(E13/'candidate_costs.csv',dtype={'candidate_id':str}); costs=costs[costs.scope=='route_rooms'];need(not costs.duplicated(['candidate_id','cost_level']).any(),'duplicate cost')
    cost=costs.pivot(index='candidate_id',columns='cost_level',values='cost_usd');need(np.isfinite(cost[list(LEVELS)]).all().all() and (cost[list(LEVELS)]>=0).all().all(),'invalid cost')
    scales=pd.read_csv(E13/'normalization_scales.csv').set_index(PAIR+['profile']); coverage=pd.read_csv(E13/'pair_coverage.csv');common_expected={pkey(r):int(r['common_candidates']) for r in coverage.to_dict('records') if r['status']=='MATCHED_COMMON_POOL'}
    baseline={pkey(rr[0]):cid for cid,rr in records.items() if rr[0]['baseline']}
    geom={cid:{r['radius_m']:r for r in rr} for cid,rr in records.items()}; metadata={cid:rr[0] for cid,rr in records.items()}
    rows=[];scalerows=[];requested=[];poolrows=[]
    for pk,ss in scores.groupby(PAIR,sort=True):
        if pk not in common_expected:continue
        bid=baseline[pk];br=geom[bid];ids=sorted(c for c in ss.candidate_id.unique() if c in cost.index and all(rad in geom[c] and rad in br and opt.preserve(br[rad]['reference_checks'],geom[c][rad]['reference_checks']) for rad in set(opt.PROFILES.values())))
        need(len(ids)==common_expected[pk] and bid in ids,'common pool mismatch '+str(pk))
        idx=pd.MultiIndex.from_product([ids,PROFILES,opt.MODELS,opt.SCENARIOS],names=['candidate_id','profile','model','scenario'])
        raw=ss.set_index(idx.names).reindex(idx)[METRICS].to_numpy(float).reshape(len(ids),len(PROFILES),len(opt.MS),len(METRICS));need(np.isfinite(raw).all(),'missing score')
        scale=np.stack([scales.loc[(*pk,p),METRICS].to_numpy(float) for p in PROFILES]);need(np.allclose(opt.normalized(raw)[1],scale,rtol=1e-9,atol=1e-12),'normalization differs')
        for p,v in zip(PROFILES,scale):scalerows.append(dict(zip(PAIR,pk))|dict(profile=p,**dict(zip(METRICS,map(float,v)))))
        base_i=ids.index(bid); no_width=np.array([not(set(opt.changes(metadata[c]))&{'X1','X2'}) for c in ids]); single=np.array([len(opt.changes(metadata[c]))<=1 for c in ids]);
        for c in ids:poolrows.append(dict(zip(PAIR,pk))|dict(candidate_id=c,baseline_id=bid))
        for target in TARGETS:
            for screen in SCREENS:
                mask,loss=target_masks(raw,base_i,scale,target,screen)
                for level in LEVELS:
                    cc=cost.loc[ids,level].to_numpy(float);shared=select(ids,cc,mask.all(axis=1));
                    for j,p in enumerate(PROFILES):
                        options=[select(ids,cc,mask[:,j]),select(ids,cc,mask[:,j]&no_width),select(ids,cc,mask[:,j]&single),shared]
                        for policy,i in zip(POLICIES,options):
                            row=dict(zip(PAIR,pk))|dict(profile=p,target=target,screen=screen,cost_level=level,policy=policy,baseline_id=bid,candidate_id='' if i is None else ids[i],development_feasible=i is not None,cost_usd=None if i is None else float(cc[i]),shared_candidate_id='' if shared is None else ids[shared],shared_cost_usd=None if shared is None else float(cc[shared]),development_baseline_loss=float(loss[base_i,j].mean()),development_selected_loss=None if i is None else float(loss[i,j].mean()),changed_variables='' if i is None else '+'.join(opt.changes(metadata[ids[i]])),common_candidates=len(ids))
                            rows.append(row)
        print('frozen',pk,flush=True)
    need(bool(rows),'no comparable pairs');out.mkdir(parents=True)
    d=pd.DataFrame(rows);d.to_csv(out/'target_decisions.csv.gz',index=False,compression='gzip');pd.DataFrame(scalerows).to_csv(out/'scales.csv',index=False)
    pd.DataFrame(poolrows).to_csv(out/'common_pool.csv.gz',index=False,compression='gzip')
    # Existing E13 guarded decisions, including unchanged, retained for matched replay.
    g=pd.read_csv(E13/'frozen_decisions.csv.gz',dtype={'candidate_id':str,'shared_candidate_id':str});g=g[g.policy=='personal_guarded_cheapest'].copy();need(len(g)>0,'missing E13 guarded records');g.to_csv(out/'guarded_decisions.csv.gz',index=False,compression='gzip')
    f=[E13/'manifest.json',E13/'frozen_decisions.csv.gz',E13/'candidate_costs.csv',E13/'pair_coverage.csv',E13/'normalization_scales.csv',E12/'manifest.json',E12/'scores.csv.gz',E11/'candidates.jsonl',Path(__file__),Path(mc.__file__),Path(opt.__file__)]
    ins={str(p):sha(p) for p in f};ins.update(m['inputs']);ins.update(read(E12/'manifest.json')['inputs'])
    artifacts={name:sha(out/name) for name in ('target_decisions.csv.gz','scales.csv','common_pool.csv.gz','guarded_decisions.csv.gz')}
    dump(out/'frozen_manifest.json',dict(inputs=ins,artifacts=artifacts,targets=list(TARGETS),screens=list(SCREENS),policies=list(POLICIES),cost_levels=list(LEVELS),development_seed=read(E12/'manifest.json')['seed'],limitations=LIMIT))
    summary=dict(pairs=len(common_expected),target_decisions=len(d),feasible=int(d.development_feasible.sum()),guarded_decisions=len(g),limitations=LIMIT)
    dump(out/'freeze_summary.json',summary); print(json.dumps(summary,indent=2))
    target_report(d,None,out/'development_target_summary.csv')

def target_report(d, test, path):
    keys=['screen','target','cost_level','policy'];z=d.copy();z['development_feasible']=boolcol(z.development_feasible)
    if test is not None:z['replay_pass']=boolcol(z.replay_pass)
    # Each context = pair/profile. For each house aggregate coverage; costs conditional on success.
    z['selected_cost']=z.cost_usd.where(z.development_feasible)
    if test is not None:z['passing_cost']=z.cost_usd.where(z.replay_pass)
    cols=['development_feasible','selected_cost']+(['replay_pass','passing_cost'] if test is not None else [])
    h=z.groupby(keys+['house_index'])[cols].mean();a=h.groupby(keys)[cols].mean().reset_index()
    b=z.groupby(keys).size().rename('contexts').reset_index();a=a.merge(b,on=keys)
    a.to_csv(path,index=False)

def banks():
    dist=E10/'empirical_distribution_pilot';dev=E10/'empirical_gait_development';haz=E10/'hazard_model';c=pd.read_csv(dev/'contacts.csv');cy=pd.read_csv(dist/'development_joint_cycle_bank.csv');impact=pd.read_csv(haz/'conditional_impact_bank.csv.gz');split=pd.read_csv(dev/'participant_split.csv');ids=set(split.loc[split.split=='development','Subject']);need(set(c.subject)<=ids and set(cy.subject)<=ids and set(impact.subject)<=ids,'participant leakage')
    return mc.Banks(c,cy,read(dist/'development_fits.json'),pd.read_csv(dist/'validation_best_models.csv'),impact)

def evaluate_target(a,b,scale,target,screen):
    loss=(a/scale).mean(axis=-1);bl=(b/scale).mean(axis=-1)
    # Ratios only when baseline composite positive; zero baselines require no increase.
    margin=loss-(1-target)*bl; guard=bool(np.all(a<=b+EPS));ok=bool(np.all(margin<=EPS)) and (screen!='component_guard' or guard)
    return dict(replay_pass=ok,replay_component_guard=guard,replay_baseline_loss=float(bl.mean()),replay_selected_loss=float(loss.mean()),replay_mean_reduction=float(1-loss.mean()/bl.mean()) if bl.mean()>EPS else np.nan,replay_max_target_violation=float(max(0.,margin.max())),replay_max_component_increase=float(np.max(a-b)))

def replay(out,n,seed,workers):
    m=read(out/'frozen_manifest.json');check_hashes(m['inputs']);check_hashes({str(out/k):v for k,v in m['artifacts'].items()});need(seed!=m['development_seed'] and n>=128 and workers>=1,'fresh seed and >=128 replicates required')
    d=pd.read_csv(out/'target_decisions.csv.gz',keep_default_na=False,dtype={'candidate_id':str,'baseline_id':str,'shared_candidate_id':str});d['cost_usd']=pd.to_numeric(d.cost_usd,errors='coerce');d['shared_cost_usd']=pd.to_numeric(d.shared_cost_usd,errors='coerce');g=pd.read_csv(out/'guarded_decisions.csv.gz',dtype={'candidate_id':str,'shared_candidate_id':str});
    keys=set()
    for r in d.itertuples():
        rad=opt.PROFILES[r.profile];keys.add((r.baseline_id,rad));
        if r.candidate_id:keys.add((r.candidate_id,rad))
    for r in g.itertuples():
        rad=opt.PROFILES[r.profile];keys.add((r.candidate_id,rad));keys.add((r.shared_candidate_id,rad))
    records=defaultdict(list);seen=set()
    with (E11/'candidates.jsonl').open() as f:
        for line in f:
            r=json.loads(line);k=(r['candidate_id'],r['radius_m'])
            if k in keys:need(k not in seen,'duplicate route record');seen.add(k);records[int(r['house_index'])].append(r)
    need(seen==keys,'missing frozen route records')
    rep=out/'replay';rep.mkdir(exist_ok=True);manifest=dict(freeze_sha256=sha(out/'frozen_manifest.json'),replicates=n,seed=seed,keys=len(keys),limitations=LIMIT)
    mp=rep/'manifest.json'
    if mp.exists():need(read(mp)==manifest,'replay settings changed; preserve original')
    else:need(not any(rep.iterdir()),'replay not empty');dump(mp,manifest)
    (rep/'houses').mkdir(exist_ok=True);mc._BANKS=banks();tasks=[(rep,n,seed,pid,rr) for pid,rr in sorted(records.items())]
    if workers==1: summaries=[mc.run_house(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:summaries=list(pool.map(mc.run_house,tasks))
    cols=['candidate_id','profile','model','scenario']+METRICS
    scores=pd.concat([pd.read_csv(rep/'houses'/f"{s['house_index']}.csv.gz",usecols=cols) for s in summaries],ignore_index=True);need(not scores.duplicated(cols[:4]).any(),'duplicate replay score');lookup={}
    idx=pd.MultiIndex.from_product([opt.MODELS,opt.SCENARIOS],names=['model','scenario'])
    for k,z in scores.groupby(['candidate_id','profile'],sort=False):
        a=z.set_index(['model','scenario']).reindex(idx)[METRICS].to_numpy(float);need(np.isfinite(a).all(),'incomplete replay score');lookup[k]=a
    scale=pd.read_csv(out/'scales.csv').set_index(PAIR+['profile']);results=[];cache={}
    for r in d.to_dict('records'):
        p=r['profile'];cid=r['candidate_id'];bid=r['baseline_id'];k=(cid,bid,p,r['target'],r['screen']);
        if not cid: v=dict(replay_pass=False,replay_component_guard=False,replay_baseline_loss=np.nan,replay_selected_loss=np.nan,replay_mean_reduction=np.nan,replay_max_target_violation=np.nan,replay_max_component_increase=np.nan)
        else:
            if k not in cache:cache[k]=evaluate_target(lookup[cid,p],lookup[bid,p],scale.loc[(*pkey(r),p),METRICS].to_numpy(float),r['target'],r['screen'])
            v=cache[k]
        results.append(r|v)
    z=pd.DataFrame(results);z.to_csv(rep/'target_replay.csv.gz',index=False,compression='gzip');target_report(z,True,rep/'target_summary.csv')
    # Fixed-occupant matched costs against three equally screened comparators.
    ctx=PAIR+['profile','target','screen','cost_level']; comparisons=[]
    for comparator in ('shared_all','personal_single','personal_no_width_changes'):
        ref=z[z.policy==comparator][ctx+['candidate_id','cost_usd','replay_pass']].rename(columns={'candidate_id':'reference_id','cost_usd':'reference_cost','replay_pass':'reference_pass'})
        chosen=z[z.policy!='shared_all'] if comparator=='shared_all' else z[z.policy=='personal_all']
        q=chosen.merge(ref,on=ctx,validate='many_to_one');q['comparator']=comparator;q['both_pass']=q.replay_pass&q.reference_pass;q['paired_savings_usd']=(q.reference_cost-q.cost_usd).where(q.both_pass);q['cheaper_both_pass']=q.both_pass & (q.paired_savings_usd>EPS);comparisons.append(q)
    q=pd.concat(comparisons,ignore_index=True);q.to_csv(rep/'matched_cost_savings.csv.gz',index=False,compression='gzip')
    def paired_summary(keys):
        summ=[]
        for k,t in q.groupby(keys):
            h=t.groupby('house_index').agg(both_pass=('both_pass','mean'),cheaper_both_pass=('cheaper_both_pass','mean'),savings=('paired_savings_usd','mean'));p=t[t.both_pass];hc=p.groupby('house_index')[['reference_cost','cost_usd']].mean();refcost=float(hc.reference_cost.mean()) if len(hc) else np.nan;pcost=float(hc.cost_usd.mean()) if len(hc) else np.nan
            # Descriptive cluster resampling of the matched development houses only.
            diff=(hc.reference_cost-hc.cost_usd).to_numpy();lo=hi=np.nan
            if len(diff)>=2:
                rng=np.random.default_rng(2037);ci=np.quantile(diff[rng.integers(0,len(diff),(2000,len(diff)))].mean(axis=1),[.025,.975]);lo,hi=map(float,ci)
            summ.append(dict(zip(keys,k))|dict(contexts=len(t),both_pass=int(t.both_pass.sum()),cheaper_both_pass=int(t.cheaper_both_pass.sum()),house_equal_both_pass_rate=float(h.both_pass.mean()),house_equal_cheaper_rate=float(h.cheaper_both_pass.mean()),houses_with_matched_pass=len(hc),mean_reference_cost_usd=refcost,mean_personal_cost_usd=pcost,mean_savings_usd=refcost-pcost,savings_percent=100*(refcost-pcost)/refcost if refcost>EPS else np.nan,conditional_house_bootstrap_q025_usd=lo,conditional_house_bootstrap_q975_usd=hi))
        return pd.DataFrame(summ)
    kk=['screen','target','cost_level','policy','comparator'];paired_summary(kk).to_csv(rep/'matched_cost_summary.csv',index=False);paired_summary(kk+['profile']).to_csv(rep/'matched_cost_by_profile.csv',index=False)
    # Verify whether one shared design still meets the target for all seven profiles.
    sh=z[z.policy=='shared_all'].groupby(PAIR+['screen','target','cost_level']).agg(profiles=('profile','size'),all_profiles_pass=('replay_pass','all')).reset_index();need((sh.profiles==len(PROFILES)).all(),'shared profile coverage');sh.to_csv(rep/'shared_all_profiles_replay.csv',index=False)
    # Independently replay the original strict E13 guard; no replacement chosen on test.
    cache2={};rows=[]
    for r in g.to_dict('records'):
        k=(r['candidate_id'],r['shared_candidate_id'],r['profile']);
        if k not in cache2:
            delta=lookup[k[0],k[2]]-lookup[k[1],k[2]];cache2[k]=(bool(np.all(delta<=EPS)),delta.max(axis=0))
        ok,delta=cache2[k];rows.append(r|dict(replay_nonworse=ok,replay_cheaper_nonworse=ok and r['savings_usd']>EPS,**{f'replay_{c}_max_delta':float(v) for c,v in zip(METRICS,delta)}))
    gd=pd.DataFrame(rows);gd.to_csv(rep/'guarded_replay.csv.gz',index=False,compression='gzip');gd['cheaper']=gd.savings_usd>EPS;gd['verified_savings_usd']=gd.savings_usd.where(gd.replay_cheaper_nonworse,0.)
    a=gd.groupby(['scope','cost_level','house_index'])[['cheaper','replay_cheaper_nonworse','verified_savings_usd']].mean().groupby(['scope','cost_level']).mean();b=gd.groupby(['scope','cost_level']).agg(decisions=('policy','size'),development_cheaper=('cheaper','sum'),replay_cheaper_nonworse_count=('replay_cheaper_nonworse','sum'));a.join(b).reset_index().to_csv(rep/'guarded_replay_summary.csv',index=False)
    result=dict(houses=len(records),selected_route_records=len(seen),replay_score_rows=len(scores),replicates=n,journey_scenario_evaluations=len(scores)*n,target_context_policy_rows=len(z),development_feasible=int(boolcol(z.development_feasible).sum()),replay_pass=int(z.replay_pass.sum()),guarded_development_cheaper=int(gd.cheaper.sum()),guarded_replay_cheaper_nonworse=int(gd.replay_cheaper_nonworse.sum()),limitations=LIMIT)
    dump(rep/'summary.json',result);print(json.dumps(result,indent=2))

def selftest():
    # Two profiles, two conditions, two metrics; cheaper candidate A only qualifies for profile 1.
    raw=np.array([[[[1.,1.],[1.,1.]],[[1.,1.],[1.,1.]]],[[[.4,.4],[.4,.4]],[[.9,.9],[.9,.9]]],[[[.5,.5],[.5,.5]],[[.5,.5],[.5,.5]]]])
    scale=np.ones((2,2));mask,_=target_masks(raw,0,scale,.5,'component_guard');assert mask.tolist()==[[False,False],[True,False],[True,True]];assert select(['base','A','B'],np.array([0.,100.,200.]),mask[:,0])==1;assert select(['base','A','B'],np.array([0.,100.,200.]),mask.all(axis=1))==2
    assert evaluate_target(raw[1,0],raw[0,0],scale[0],.5,'component_guard')['replay_pass'];assert not evaluate_target(raw[1,1],raw[0,1],scale[1],.5,'component_guard')['replay_pass'];assert not evaluate_target(np.array([[0.,.01]]),np.zeros((1,2)),np.ones(2),.1,'composite')['replay_pass']
    print('[PASS] fixed occupant target, shared vs personal minimum cost, component guard, zero baseline, frozen replay scoring')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['freeze','replay']);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--replicates',type=int,default=512);p.add_argument('--seed',type=int,default=2036);p.add_argument('--workers',type=int,default=8);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:selftest()
    elif a.stage=='freeze':freeze(a.output)
    elif a.stage=='replay':replay(a.output,a.replicates,a.seed,a.workers)
    else:p.error('choose --stage freeze or --stage replay')
