#!/usr/bin/env python3
"""E13: finite-bank cost and robust multiobjective decisions (no clinical probability).
Run from SafeRetrofit root. Read-only E11/E12; exact nondominance, matched comparisons.
"""
import argparse, hashlib, json, math
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from shapely.geometry import shape

E11=Path('results/E11/furnished_retrofit')
E12=Path('results/E12/furnished_monte_carlo')
E09=Path('results/E09/procthor_furnished_navigation')
OUT=Path('results/E13/furnished_pareto')
KEYS=[f'X{i}' for i in range(1,13)]
BASE=[0.,0.,.012,'existing',1.,2.,'manual','none',.30,'abrupt','existing','standard']
PAIR=['house_index','bed_id','toilet_id']
PROFILES={'older_comfortable':.2,'older_slow':.2,'low_clearance_scenario':.2,'reduced_vision_scenario':.2,'reduced_balance_scenario':.2,'cane_scenario':.25,'walker_scenario':.35}
MODELS=['legacy_input_reference','empirical_marginals','validation_selected','joint_cycles']
SCENARIOS=['A_horizontal','B_inclined','C_vertical']
MS=[(m,s) for m in MODELS for s in SCENARIOS]
NOM=MS.index(('empirical_marginals','B_inclined'))
METRICS=['slip_mean_deficit','trip_proxy_count','correction_excess_m','pitch_disturbance_radps','attenuation_weighted_exceedance_index']
BUDGETS=[0,100,250,500,1000,2500,5000,10000,20000,40000]
COST_LEVELS=['low','central','high']; SCOPES=['route_rooms','whole_house_price_only']
# Reuse E06 illustrative rate assumptions; NOT new market estimates.
RATES={'door_widening':[500,1200,2500],'threshold':[50,125,300], 'grab_bar':[75,150,400], 'light_replace':[75,150,300], 'light_new':[150,300,650], 'light_remove':[25,75,150], 'control':[100,200,350], 'contrast':[15,40,100], 'floor_base':[100,125,150], 'traction':[10,30,60], 'impact':[50,196,511], 'rug_remove':[0,25,75], 'rug_secure':[15,40,100]}
LIMIT='Illustrative incremental USD rates reused/adapted from E06, not bids or current market estimates. X1 reroutes without building work; X2 not structurally approved. X10 changes bathroom finish, charged as floor work. X8 prices union of modeled features across feasible routes. Whole-house pricing holds the route-targeted hazard estimates fixed, so is a cost-only scope counterfactual, not a safety comparison of whole-house installation. No annual injury or lifecycle cost. Exact finite candidate bank, not global continuous optimum. Proxies not fall probabilities; screens preserve modeled checks only; no full compliance. Common-pool policy comparison excludes pairs without all seven baseline profiles; scenario scores are conditional, not probability-weighted. No paired episode records, no claims of statistical equivalence; strict guard applies only to estimated scenario means. Development houses only.'
EPS=1e-10

def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def pair(r):return tuple(r[k] for k in PAIR)
def changes(r):return [k for k,b in zip(KEYS,BASE) if r[k]!=b]
def match(a,b,tol=.01):
    a=np.asarray(a,float).reshape(-1,2);b=np.asarray(b,float).reshape(-1,2)
    edges=[list(np.flatnonzero(np.linalg.norm(b-x,axis=1)<=tol)) for x in a]; assigned={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in assigned or augment(assigned[j],seen):assigned[j]=i;return True
        return False
    return sum(augment(i,set()) for i in range(len(a)))

def preserve(old,new):
    for k,v in old.items():
        w=new.get(k,'UNKNOWN')
        if v.startswith('MEETS') and not w.startswith('MEETS'):return False
        if not v.startswith('BELOW') and w.startswith('BELOW'):return False
    return True

def qty(r,b,room_areas,whole_area,bath_id,features,lights,base_lights,scope):
    c=set(changes(r)); q=dict.fromkeys(RATES,0.)
    if not c:return q
    z=r['quantity'];scope_rooms=set(z['route_room_ids']);need(scope_rooms<=room_areas.keys(),'missing floor room')
    area=sum(room_areas[k] for k in scope_rooms);need(abs(area-z['route_room_area_m2'])<1e-5,'area mismatch')
    q['door_widening']=z['widened_doors'];q['threshold']=z['thresholds'] if 'X3' in c else 0
    q['grab_bar']=z['proposed_bars'] if 'X4' in c else 0
    if 'X7' in c:q['control']=1
    if 'X8' in c:q['contrast']=len(features)
    old=base_lights['source_xy'];new=lights['source_xy'];m=match(old,new)
    q['light_new']=len(new)-m;q['light_remove']=len(old)-m
    if 'X5' in c or abs(r['lighting']['flux_per_source_lm']-b['lighting']['flux_per_source_lm'])>1e-6:q['light_replace']=m
    # Floor scope is union, never double-charge base floor for X9+X10+X12.
    floor_rooms=set(room_areas) if scope=='whole_house_price_only' else scope_rooms
    traction_rooms=(set(floor_rooms) if 'X9' in c else set())|({bath_id} if 'X10' in c else set())
    impact_rooms=set(floor_rooms) if 'X12' in c else set()
    need((traction_rooms|impact_rooms)<=room_areas.keys(),'bathroom scope missing')
    q['floor_base']=sum(room_areas[k] for k in traction_rooms|impact_rooms)
    q['traction']=sum(room_areas[k] for k in traction_rooms)
    q['impact']=sum(room_areas[k] for k in impact_rooms)*({'standard':0.,'moderate':.20/.35,'high':1.}[r['X12']])
    if 'X11' in c:
        need(z['rug_present'],'rug intervention without rug')
        q['rug_remove' if r['X11']=='removed' else 'rug_secure']=1
    need(all(math.isfinite(v) and v>=0 for v in q.values()),'invalid quantity')
    return q

def pareto(a):
    # Exact nondominance. Equal points remain on the front (different designs).
    return np.array([not np.any(np.all(a<=x+EPS,axis=1)&np.any(a<x-EPS,axis=1)) for x in a])
def choose(ids,cost,score,mask):
    ix=np.flatnonzero(mask);need(len(ix)>0,'no feasible choice')
    return min(ix,key=lambda i:(round(float(score[i]),12),round(float(cost[i]),8),ids[i]))
def normalized(a):
    # a: candidate x profile x model-scenario x metric. Fixed within pair; not per budget.
    scale=a.max(axis=(0,2),keepdims=True);scale=np.where(scale>0,scale,1.)
    return a/scale,scale.reshape(a.shape[1],a.shape[3])

def load():
    s=read(E12/'summary.json');m=read(E12/'manifest.json')
    need(sha(E12/'scores.csv.gz')==s['scores_sha256'],'E12 scores hash mismatch')
    for p,h in m['inputs'].items():need(sha(p)==h,'E12 input changed: '+p)
    cat=pd.read_csv(E11/'candidate_catalog.csv');passcat=cat[cat.status=='PASS'].copy();need(len(passcat)==s['feasible_route_records'],'E11 counts changed')
    expected=set(zip(passcat.candidate_id,passcat.radius_m));need(len(expected)==len(passcat),'duplicate catalog rows')
    records=defaultdict(list);seen=set()
    with (E11/'candidates.jsonl').open() as f:
        for line in f:
            r=json.loads(line);k=(r['candidate_id'],r['radius_m']);need(k in expected and k not in seen,'candidate geometry key mismatch');seen.add(k);records[r['candidate_id']].append(r)
    need(seen==expected,'missing E11 records')
    cols=PAIR+['candidate_id','radius_m','baseline','profile','model','scenario','replicates']+METRICS
    scores=pd.read_csv(E12/'scores.csv.gz',usecols=cols)
    need(len(scores)==s['profile_model_scenario_rows'],'scores count mismatch')
    need(not scores.duplicated(['candidate_id','profile','model','scenario']).any(),'duplicate score')
    need(set(zip(scores.candidate_id,scores.radius_m))==expected,'score/catalog mismatch')
    need((scores.replicates==s['replicates_per_row']).all(),'replicate mismatch')
    need(np.isfinite(scores[METRICS].to_numpy()).all() and (scores[METRICS]>=-EPS).all().all(),'invalid score')
    need(set(scores.profile)==set(PROFILES) and set(scores.model)==set(MODELS) and set(scores.scenario)==set(SCENARIOS),'factor mismatch')
    need((scores.radius_m==scores.profile.map(PROFILES)).all(),'profile radius mismatch')
    cnt=scores.groupby(['candidate_id','radius_m']).size();need(all(n==12*sum(v==r for v in PROFILES.values()) for (_,r),n in cnt.items()),'incomplete factorial')
    return cat,records,scores,s

def run(out):
    need(not out.exists() or not any(out.iterdir()),'output not empty; use new directory')
    cat,records,scores,summary=load();out.mkdir(parents=True,exist_ok=True)
    baseline={pair(rr[0]):sorted(rr,key=lambda r:r['radius_m']) for rr in records.values() if rr[0]['baseline']}
    route_csv=pd.read_csv(E09/'routes.csv');route_csv=route_csv[route_csv.scenario=='furnished'];bath={tuple(r[k] for k in PAIR):r.toilet_room for _,r in route_csv.iterrows()}
    geo={};light={};costrows=[];qrows=[];audit=[];costs={};recmap={};screen={};metadata={}
    def get(cache,p):
        if p not in cache:cache[p]=read(p)
        return cache[p]
    for cid,rr in sorted(records.items()):
        rr=sorted(rr,key=lambda r:r['radius_m']);r=rr[0];pk=pair(r);metadata[cid]=r
        recmap[cid]={v['radius_m']:v for v in rr}
        if pk not in baseline:audit.append(dict(zip(PAIR,pk))|dict(candidate_id=cid,status='NO_FEASIBLE_BASELINE_FOR_COST'));continue
        bb=baseline[pk];b=bb[0];br={v['radius_m']:v for v in bb}
        # Fixed physical quantity and light positions across feasible radii.
        ll=get(light,r['lighting']['profile'])
        for v in rr:
            need(v['quantity']==r['quantity'],'quantity changed with radius '+cid)
            need(v['installed_threshold_door_ids']==r['installed_threshold_door_ids'],'threshold scope changed '+cid)
            need(get(light,v['lighting']['profile'])['source_xy']==ll['source_xy'],'light positions changed '+cid)
            need(abs(v['lighting']['flux_per_source_lm']-r['lighting']['flux_per_source_lm'])<1e-7,'flux changed '+cid)
            screen[cid,v['radius_m']]=v['radius_m'] in br and preserve(br[v['radius_m']]['reference_checks'],v['reference_checks'])
        # Contrast work priced over union of features in modeled journeys.
        feats=set()
        for v in rr:
            feats|={('door',d['id']) for d in v['door_crossings'] if d['threshold_height_m']>0}
            feats|={('low',d['id']) for d in v['low_features'] if d['height_m']>0}
            if v['rug_intervals_m'] and v['rug_height_m']>0:feats.add(('rug','standardized'))
        g=get(geo,r['geometry_path']);areas={x['id']:shape(x['polygon']).area for x in g['rooms']};whole=sum(areas.values());bl=get(light,b['lighting']['profile'])
        costs[cid]={}
        for scope in SCOPES:
            q=qty(r,b,areas,whole,bath[pk],feats,ll,bl,scope)
            qrows.append(dict(zip(PAIR,pk))|dict(candidate_id=cid,scope=scope,**q))
            for j,level in enumerate(COST_LEVELS):
                c=sum(q[k]*RATES[k][j] for k in RATES);costs[cid][scope,level]=c
                costrows.append(dict(zip(PAIR,pk))|dict(candidate_id=cid,scope=scope,cost_level=level,cost_usd=c,baseline=r['baseline'],changed_variables='+'.join(changes(r)),route_room_area_m2=r['quantity']['route_room_area_m2'],whole_floor_area_m2=whole))
    pd.DataFrame(costrows).to_csv(out/'candidate_costs.csv',index=False);pd.DataFrame(qrows).to_csv(out/'quantity_takeoff.csv',index=False)
    pd.DataFrame(audit,columns=PAIR+['candidate_id','status']).to_csv(out/'cost_exclusions.csv',index=False)
    dump(out/'cost_rates.json',dict(levels=COST_LEVELS,rates=RATES,source='E06 illustrative scenario rates, rug securing added as assumption; no market-price claim',limitations=LIMIT))
    # Matched single-variable analysis: each physical alternative vs same pair/profile/model/scenario baseline.
    single={cid:(changes(r)[0],str(r[changes(r)[0]])) for cid,r in metadata.items() if len(changes(r))==1}
    keys=PAIR+['profile','model','scenario'];bb=scores[scores.baseline][keys+METRICS].rename(columns={k:k+'_baseline' for k in METRICS})
    alt=scores[scores.candidate_id.isin(single)].copy();alt['variable']=alt.candidate_id.map(lambda c:single[c][0]);alt['level']=alt.candidate_id.map(lambda c:single[c][1]);a=alt.merge(bb,on=keys,how='inner',validate='many_to_one')
    for k in METRICS:a[k]=a[k]-a[k+'_baseline']
    kk=['variable','level','profile','model','scenario'];house=a.groupby(kk+['house_index'],as_index=False)[METRICS].mean();effects=house.groupby(kk)[METRICS].mean().join(house.groupby(kk).size().rename('houses')).join(a.groupby(kk).size().rename('matched_pairs')).reset_index();effects.to_csv(out/'matched_single_variable_effects.csv',index=False);matched_rows=len(a)
    # Per-profile Pareto fronts across all costed, reference-preserving feasible candidates.
    front=[];dec=[];pairaudit=[];scale_rows=[];policies=['no_retrofit','shared_robust','personal_robust','personal_nominal','personal_guarded_cheapest'];pps=list(PROFILES)
    for pk,ss in scores.groupby(PAIR,sort=True):
        pairdict=dict(zip(PAIR,pk));byprof={};ids_byprof={}
        for p,sp in ss.groupby('profile',sort=True):
            ids=sorted(c for c in sp.candidate_id.unique() if c in costs and screen.get((c,PROFILES[p]),False))
            if not ids:continue
            idx=pd.MultiIndex.from_product([ids,MODELS,SCENARIOS],names=['candidate_id','model','scenario'])
            a=sp.set_index(['candidate_id','model','scenario']).reindex(idx)[METRICS].to_numpy().reshape(len(ids),len(MS),len(METRICS));need(np.isfinite(a).all(),'missing profile score')
            byprof[p]=a;ids_byprof[p]=ids
            worst=a.max(axis=1)
            for scope in SCOPES:
                for level in COST_LEVELS:
                    c=np.array([costs[i][scope,level] for i in ids]);keep=pareto(np.column_stack([c,worst]))
                    for i in np.flatnonzero(keep):front.append(pairdict|dict(profile=p,scope=scope,cost_level=level,candidate_id=ids[i],cost_usd=c[i],**{k:float(v) for k,v in zip(METRICS,worst[i])}))
        common=sorted(set.intersection(*(set(ids_byprof[p]) for p in pps))) if all(p in ids_byprof for p in pps) else []
        if not common or not any(metadata[c]['baseline'] for c in common):pairaudit.append(pairdict|dict(status='NO_ALL_PROFILE_REFERENCE_POOL',common_candidates=len(common)));continue
        pairaudit.append(pairdict|dict(status='MATCHED_COMMON_POOL',common_candidates=len(common)))
        raw=np.stack([byprof[p][[ids_byprof[p].index(c) for c in common]] for p in pps],axis=1)
        base_i=next(i for i,c in enumerate(common) if metadata[c]['baseline']);z,scale=normalized(raw);loss=z.mean(axis=3) # candidate x profile x scenario
        for p,v in zip(pps,scale):scale_rows.append(pairdict|dict(profile=p,**dict(zip(METRICS,map(float,v)))))
        for scope in SCOPES:
            for level in COST_LEVELS:
                cost=np.array([costs[c][scope,level] for c in common]);
                for budget in BUDGETS:
                    feasible=cost<=budget+EPS;need(feasible.any(),'baseline should cost zero')
                    oracle=loss[feasible].min(axis=0);regret=loss-oracle[None,:,:]
                    shared=choose(common,cost,regret.mean(axis=1).max(axis=1),feasible)
                    for j,p in enumerate(pps):
                        robust=choose(common,cost,regret[:,j,:].max(axis=1),feasible)
                        nominal=choose(common,cost,loss[:,j,NOM],feasible)
                        # Preserve all estimated objective means in all scenarios against the shared choice.
                        guard=feasible & np.all(raw[:,j,:,:]<=raw[shared,j,:,:]+EPS,axis=(1,2))
                        guarded=choose(common,cost,cost,guard)
                        for policy,i in zip(policies,[base_i,shared,robust,nominal,guarded]):
                            delta=raw[i,j]-raw[shared,j];row=pairdict|dict(profile=p,scope=scope,cost_level=level,budget_usd=budget,policy=policy,candidate_id=common[i],shared_candidate_id=common[shared],cost_usd=float(cost[i]),shared_cost_usd=float(cost[shared]),savings_usd=float(cost[shared]-cost[i]),mean_normalized_loss=float(loss[i,j].mean()),baseline_normalized_loss=float(loss[base_i,j].mean()),worst_normalized_regret=float(regret[i,j].max()),shared_worst_normalized_regret=float(regret[shared,j].max()),changed=bool(i!=shared),nonworse_all_proxy_means=bool(np.all(delta<=EPS)),strict_proxy_improvement=bool(np.any(delta < -EPS)),common_candidates=len(common),affordable_candidates=int(feasible.sum()))
                            row.update({k+'_max_delta':float(v) for k,v in zip(METRICS,delta.max(axis=0))});dec.append(row)
        print(pk,'common',len(common),'decisions',len(dec),flush=True)
    pd.DataFrame(front).to_csv(out/'pareto_fronts.csv.gz',index=False,compression='gzip');pd.DataFrame(pairaudit).to_csv(out/'pair_coverage.csv',index=False);pd.DataFrame(scale_rows).to_csv(out/'normalization_scales.csv',index=False)
    d=pd.DataFrame(dec);need(not d.empty,'no common decision contexts');d.to_csv(out/'frozen_decisions.csv.gz',index=False,compression='gzip')
    d['cheaper']=d.savings_usd>EPS;d['cheaper_nonworse']=d.cheaper & d.nonworse_all_proxy_means;d['regret_delta']=d.worst_normalized_regret-d.shared_worst_normalized_regret
    aggkeys=['scope','cost_level','policy'];mcols=['cost_usd','shared_cost_usd','savings_usd','mean_normalized_loss','baseline_normalized_loss','worst_normalized_regret','regret_delta','changed','cheaper','cheaper_nonworse','nonworse_all_proxy_means']
    # Equal house weighting for reported means; pair/occupant/budget equal within house.
    h=d.groupby(aggkeys+['house_index'])[mcols].mean();report=h.groupby(aggkeys).mean().join(d.groupby(aggkeys).size().rename('decisions')).join(d.groupby(aggkeys).cheaper_nonworse.sum().rename('cheaper_nonworse_count')).reset_index();report.to_csv(out/'policy_summary.csv',index=False)
    d.groupby(aggkeys+['budget_usd','profile'])[mcols].mean().reset_index().to_csv(out/'budget_profile_summary.csv',index=False)
    # Scope price difference for same route-targeted design, NOT a separate physical evaluation.
    c=pd.DataFrame(costrows);w=c.pivot(index=['candidate_id','cost_level'],columns='scope',values='cost_usd').reset_index();w['pricing_difference_usd']=w.whole_house_price_only-w.route_rooms;w.to_csv(out/'scope_price_comparison.csv',index=False)
    files=[E11/'candidate_catalog.csv',E11/'candidates.jsonl',E12/'manifest.json',E12/'summary.json',E12/'scores.csv.gz',E09/'routes.csv',Path(__file__)]+[Path(p) for p in geo]+[Path(p) for p in light]
    dump(out/'manifest.json',dict(inputs={str(p):sha(p) for p in files},budgets=BUDGETS,metrics=METRICS,models=MODELS,scenarios=SCENARIOS,profiles=PROFILES,normalization='per pair/profile/objective max over common candidate bank and all scenarios; equal objective weights',nominal_model_scenario=MS[NOM],policy_names=policies,guard_tolerance=EPS,decisions_sha256=sha(out/'frozen_decisions.csv.gz'),limitations=LIMIT))
    result=dict(houses=int(scores.house_index.nunique()),costed_designs=len(costs),uncosted_designs=len(audit),cost_rows=len(costrows),matched_single_variable_rows=matched_rows,pareto_rows=len(front),common_pairs=sum(x['status']=='MATCHED_COMMON_POOL' for x in pairaudit),excluded_pairs=sum(x['status']!='MATCHED_COMMON_POOL' for x in pairaudit),decision_rows=len(d),guarded_cheaper_nonworse=int(d.loc[d.policy=='personal_guarded_cheapest','cheaper_nonworse'].sum()),limitations=LIMIT)
    dump(out/'summary.json',result);print(json.dumps(result,indent=2))

def selftest():
    assert match([[0,0],[1,1]],[[1,1],[0,0]])==2
    assert pareto(np.array([[0,2],[1,1],[2,2],[0,2]])).tolist()==[True,True,False,True]
    assert preserve({'a':'MEETS_X','b':'UNKNOWN'},{'a':'MEETS_X','b':'UNKNOWN'})
    assert not preserve({'a':'MEETS_X'},{'a':'UNKNOWN'})
    r=dict(zip(KEYS,BASE));r.update(X9=.6,X10='matched',X12='high',quantity=dict(route_room_ids=['a','b'],route_room_area_m2=30.,widened_doors=0,thresholds=1,proposed_bars=0,rug_present=True),lighting={'flux_per_source_lm':10})
    b=dict(r,lighting={'flux_per_source_lm':10});l={'source_xy':[[0,0]]};q=qty(r,b,{'a':20.,'b':10.,'c':40.},70.,'b',set(),l,l,'route_rooms');assert q['floor_base']==30 and q['impact']==30 and q['traction']==30
    assert qty(r,b,{'a':20.,'b':10.,'c':40.},70.,'b',set(),l,l,'whole_house_price_only')['floor_base']==70
    a=np.zeros((3,2,12,5));a[0]=2;a[1]=1;z,sc=normalized(a);assert np.all(z[1]==.5)
    assert choose(['a','b','c'],np.array([0.,5.,3.]),np.array([1.,0.,0.]),np.ones(3,bool))==2
    print('[PASS] fixed-source matching, exact Pareto dominance, reference screen, floor-cost union, normalization and budget selection')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--output',type=Path,default=OUT);a=p.parse_args();selftest() if a.self_test else run(a.output)
