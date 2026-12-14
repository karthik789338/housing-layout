"""E08a: targeted model-parameter stress test of surviving cost-saving decisions.
Run from SafeRetrofit root. No reselection, new trajectories, or clinical claims.
"""
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'E05'))
import e05_uncertainty_pilot as unc

HOLD=Path('results/E06/holdout_pilot')
SAFE=Path('results/E07/accessibility_pilot')
OUT=Path('results/E08/parameter_stress_pilot')
EPS=1e-9
KEYS=['layout','profile','personalized_intervention','population_intervention']
# Capacity and friction-demand multipliers are crossed; edge/lateral demand
# weights are varied one at a time at nominal capacity and friction demand.
STRESS=[(f'capacity_{c:g}_friction_{f:g}',c,f,1.,1.) for c,f in itertools.product((.5,1.,1.5),(.8,1.,1.2))]
STRESS += [(f'edge_weight_{w:g}',1.,1.,w,1.) for w in (.5,2.)]
STRESS += [(f'lateral_weight_{w:g}',1.,1.,1.,w) for w in (.5,2.)]
BASE='capacity_1_friction_1'
LIMITS=('Targeted post-hoc parameter sensitivity on seed-2028 saved step records, not a new independent test. '
 'Multipliers are hypothetical stress levels, not calibrated distributions. Capacity and friction-demand multipliers are crossed; '
 'edge and lateral normalized demand weights are varied separately, not actual gait, detection, clearance adaptation or lateral-position changes. '
 'Fixed geometry, route, vision response, original stochastic draws and material assignments; no reselection or full-pool optimization. '
 'Unknown surfaces receive no attenuation credit. No original E04 bounds are asserted for altered parameters. '
 'Paired Monte Carlo SE is descriptive, not inference over homes or people. '
 'Only surviving decision alternatives and other profiles in their layouts are examined; no clinical equivalence or full compliance.')
need=unc.need

def prepare(m,r,n,params):
    keys=['replicate','step_index']
    m=m.sort_values(keys).reset_index(drop=True);r=r.sort_values(keys).reset_index(drop=True)
    a=unc.arrays(m,r,n,params)
    a['available']=m.available_mu.to_numpy(float)
    a['edge']=m.max_clearance_deficit_mm.to_numpy(float)/float(params['edge_scale_mm'])
    a['lateral']=r.lateral_deficit_m.to_numpy(float)/float(params['lateral_scale_m'])
    return a

def evaluate(a,q,alpha,stress):
    _,c,f,e,l=stress
    mu=np.min(np.where(a['membership'],np.asarray(q)[None,:],np.inf),axis=1)
    mu=np.where(a['hard'],a['available'],mu)
    need(np.isfinite(mu).all() and (mu>=0).all(),'Invalid assigned friction')
    slip=np.maximum(0.,a['demand']*f-mu)/a['fs']
    demand=np.maximum.reduce([slip,a['edge']*e,a['lateral']*l])
    excess=np.maximum(0.,demand-a['cap']*c)
    rid=a['rid'];n=a['n'];idx=np.flatnonzero(excess>0)
    first=np.full(n,len(rid),dtype=int);np.minimum.at(first,rid[idx],idx)
    occ=first<len(rid);impact=np.zeros(n)
    impact[occ]=np.where(a['hard'][first[occ]],1-alpha,1.)
    return np.column_stack([occ.astype(float),np.bincount(rid,weights=excess,minlength=n),impact])

def self_test():
    a=dict(rid=np.array([0,0,1]),n=2,hard=np.array([False,True,True]),unknown=np.array([True,False,False]),membership=np.array([[True,False,False],[False]*3,[False]*3]),available=np.array([np.nan,.15,.3]),demand=np.array([.3,.3,.1]),known=np.array([0.,.15,0.]),fs=.1,cap=np.ones(3),edge=np.zeros(3),lateral=np.zeros(3),other=np.zeros(3),lo=np.array([0.,.5,0.]),hi=np.array([2.,.5,0.]))
    base=next(s for s in STRESS if s[0]==BASE)
    for q in unc.SCENARIOS:
        unc.close(evaluate(a,q,.35,base),unc.evaluate(a,q,.35),'Nominal regression')
    unc.close(evaluate(a,(.15,.3,.3),.35,base)[:,2],[1.,0.],'Unknown first event')
    unc.close(evaluate(a,(.6,.3,.3),.35,base)[:,2],[.65,0.],'Hard first event')
    low=evaluate(a,(.6,.3,.3),.35,('low',.5,1.,1.,1.));high=evaluate(a,(.6,.3,.3),.35,('high',1.5,1.,1.,1.))
    need((low[:,:2]>=high[:,:2]).all(),'Capacity monotonicity')
    a['edge'][2]=.75
    need(evaluate(a,(.6,.3,.3),0.,('edge',1.,1.,2.,1.))[1,0]==1,'Edge weight test')
    need(len(STRESS)==13 and len({x[0] for x in STRESS})==13,'Stress design')
    print('[PASS] nominal regression across 27 material scenarios, first event, capacity, edge weighting, stress design')

def main(h,safe,out):
    need(not out.exists(),'Use a new output directory')
    d=h/'replay';analysis=h/'analysis';hashes={}
    def read(p):
        hashes[str(p)]=unc.sha(p);return unc.read(p)
    def csv(p):
        hashes[str(p)]=unc.sha(p);return pd.read_csv(p)
    sm=read(analysis/'summary.json');ss=read(safe/'summary.json');n=sm['replicates']
    need(sm['seed']==2028 and n==1000 and sm['environment_regression_checks']==532,'Expected verified full holdout')
    dec=csv(safe/'safeguarded_decisions.csv')
    changed=dec[dec.personalized_intervention!=dec.population_intervention]
    unique=changed[KEYS].drop_duplicates()
    need(len(dec)==ss['comparisons']==280 and len(changed)==ss['safeguarded_changed'] and len(unique)==ss['safeguarded_unique_changed'] and len(unique)>0,'Safeguarded coverage mismatch')
    need((changed.lost_rule_features==0).all(),'Lost protected checks')
    costs=csv(h/'frozen_costs.csv');scores=csv(analysis/'holdout_scenario_scores.csv')
    need(len(costs)==76 and len(scores)==14364 and not scores.duplicated(['candidate_id','profile','scenario']).any(),'Input coverage mismatch')
    rec=read(d/'recovery'/'summary.json');imp=read(d/'impact'/'summary.json');mech=read(d/'mechanisms'/'summary.json')
    for stage in (rec,imp,mech):need(stage['seed']==sm['seed'] and stage['status']=={'PASS':532},'Incomplete holdout stage')
    params=read(d/'recovery'/'recovery_parameters.json')['parameters']
    at=csv(d/'impact'/'impact_summary.csv').set_index(['candidate_id','profile']);need(at.index.is_unique,'Duplicate impact record')
    # Verify against saved downstream provenance before using step files.
    source_hash=read(analysis/'input_sha256.json')
    score_lookup=scores.set_index(['candidate_id','profile','scenario'])
    profiles=sorted(scores.profile.unique());need(profiles==[f'P{i}' for i in range(1,8)],'Profile coverage')
    plans=unique[['layout','personalized_intervention','population_intervention']].drop_duplicates()
    rows=[];reg=0;used=set()
    for plan in plans.itertuples(index=False):
        lay,pop,shared=plan.layout,plan.personalized_intervention,plan.population_intervention
        c=costs[costs.layout==lay].set_index('intervention');need(c.index.is_unique,'Candidate identity')
        for profile in profiles:
            arrays=[];alphas=[];ids=[]
            for intervention in (pop,shared):
                cid=c.loc[intervention,'candidate_id'];ident=cid+'_'+profile;ids.append(cid);used.add(ident)
                mp=d/'mechanisms'/'steps'/f'{ident}.csv.gz';rp=d/'recovery'/'steps'/f'{ident}.csv.gz'
                for p,manifest in ((mp,rec['input_sha256']),(rp,imp['input_sha256'])):
                    digest=unc.verify_hash(p,manifest);need(source_hash.get(str(p))==digest,'Holdout analysis provenance mismatch '+str(p));hashes[str(p)]=digest
                a=prepare(pd.read_csv(mp),pd.read_csv(rp),n,params)
                need(len(a['rid'])==at.loc[(cid,profile),'steps'],'Step count mismatch')
                arrays.append(a);alphas.append(float(at.loc[(cid,profile),'hard_floor_attenuation']))
            selected=bool(((unique.layout==lay)&(unique.profile==profile)&(unique.personalized_intervention==pop)&(unique.population_intervention==shared)).any())
            for stress in STRESS:
                for q in unc.SCENARIOS:
                    sc=unc.scenario_name(q);v=[evaluate(a,q,alpha,stress) for a,alpha in zip(arrays,alphas)]
                    if stress[0]==BASE:
                        for a,alpha,x,cid in zip(arrays,alphas,v,ids):
                            unc.close(x,unc.evaluate(a,q,alpha),'Nominal episode replay mismatch')
                            unc.close(x.mean(axis=0),score_lookup.loc[(cid,profile,sc),list(unc.METRICS)].to_numpy(float),'Saved holdout score mismatch');reg+=1
                    delta=v[0]-v[1];mean=delta.mean(axis=0);se=delta.std(axis=0,ddof=1)/np.sqrt(n)
                    row=dict(layout=lay,profile=profile,personalized_intervention=pop,population_intervention=shared,original_safeguarded_change=selected,stress=stress[0],capacity_multiplier=stress[1],friction_demand_multiplier=stress[2],edge_demand_weight=stress[3],lateral_demand_weight=stress[4],material_scenario=sc,replicates=n,cost_savings_usd=float(c.loc[shared,'cost_central_usd']-c.loc[pop,'cost_central_usd']),personal_mean_impact=float(v[0][:,2].mean()),shared_mean_impact=float(v[1][:,2].mean()),positive_impact_loss_episodes=int((delta[:,2]>EPS).sum()),negative_impact_loss_episodes=int((delta[:,2]<-EPS).sum()))
                    for i,k in enumerate(unc.METRICS):row[k+'_loss']=float(mean[i]);row[k+'_mc_se']=float(se[i])
                    rows.append(row)
            print(lay,profile,pop,shared,'PASS',flush=True)
    df=pd.DataFrame(rows);group=KEYS+['original_safeguarded_change','stress']
    env=df.groupby(group,sort=True).agg(material_scenarios=('material_scenario','size'),min_impact_loss=('impact_loss','min'),max_impact_loss=('impact_loss','max'),mean_impact_loss=('impact_loss','mean'),max_occurrence_loss=('occurrence_loss','max'),max_severity_loss=('severity_loss','max'),scenarios_with_impact_loss=('impact_loss',lambda x:int((x>EPS).sum())),scenarios_with_impact_gain=('impact_loss',lambda x:int((x< -EPS).sum())),positive_loss_episode_evaluations=('positive_impact_loss_episodes','sum')).reset_index()
    env['impact_relation']=[unc.relation(-hi,-lo) for lo,hi in zip(env.min_impact_loss,env.max_impact_loss)]
    selected=env[env.original_safeguarded_change];nom=selected[selected.stress==BASE];need((nom.max_impact_loss.abs()<=EPS).all() and (nom.min_impact_loss.abs()<=EPS).all(),'Original selected impact equality not reproduced')
    report=dict(unique_selected_pairs=len(unique),decision_alternative_pairs=len(plans),profiles_per_alternative_pair=len(profiles),step_files_reused=len(used)*2,stress_settings=len(STRESS),material_scenarios=len(unc.SCENARIOS),scenario_comparisons=len(df),nominal_score_regression_checks=reg,selected_pair_stress_envelopes=len(selected),selected_pair_stress_envelopes_with_loss=int((selected.max_impact_loss>EPS).sum()),selected_pair_stress_envelopes_with_severity_loss=int((selected.max_severity_loss>EPS).sum()),selected_pairs_with_any_impact_loss=len(selected[selected.max_impact_loss>EPS].drop_duplicates(KEYS)),max_selected_impact_loss=float(selected.max_impact_loss.max()),limitations=LIMITS)
    out.mkdir(parents=True,exist_ok=False);df.to_csv(out/'stress_scenarios.csv',index=False);env.to_csv(out/'stress_envelopes.csv',index=False);selected.to_csv(out/'selected_pair_envelopes.csv',index=False);unc.dump(out/'input_sha256.json',hashes);unc.dump(out/'summary.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--holdout',type=Path,default=HOLD);p.add_argument('--safe',type=Path,default=SAFE);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--self-test',action='store_true');a=p.parse_args();self_test() if a.self_test else main(a.holdout,a.safe,a.output)
