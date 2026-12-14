"""E07b: exploratory matched-budget baseline and component comparisons.
Run from SafeRetrofit root; requires completed E07a. No new simulation.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'E06'))
import e07_accessibility_pilot as acc
import e06_optimization_pilot as opt

OUT=Path('results/E07/baseline_pilot')
POLICIES=('shared_robust','personal_robust','checklist_only','reference_P1_robust','personal_nominal','personal_grid_mean','personal_additive','personal_single_only','no_retrofit_reference')
LIMITS=('Exploratory analysis after inspection of seed-2028; no new independent validation. '
 'All active policies use central cost, same affordable pool and rule-feature safeguard relative to original shared solution. '
 'No-retrofit is a descriptive reference and may violate safeguard. Single-only falls back to shared if no eligible single/reference exists; reported separately. '
 'Checklist-only minimizes remaining modeled shortfall count, then cost; not a clinical guideline. '
 'Reference-P1 selects with P1 scores only. Additive predicts combined impact as J_A+J_B-J_0 clipped to [0,1], using development scores; evaluations use actual combined scores. '
 'All regret values use same full affordable oracle, not policy-restricted or hindsight-selected decisions. '
 'No clinical equivalence, code compliance, construction feasibility, measured prices or external generalization. '
 'Budget rows repeat underlying occupants and decisions; no significance tests treating them as independent.')
need=opt.need

def additive(z,names):
    a=z.copy(); idx={v:i for i,v in enumerate(names)}; base=idx['B0']; clipped=0; total=0
    for i,name in enumerate(names):
        if '+' not in name: continue
        parts=name.split('+'); need(len(parts)==2 and all(p in idx for p in parts),'Missing individual component '+name)
        raw=z[idx[parts[0]]]+z[idx[parts[1]]]-z[base]
        clipped+=int(((raw<0)|(raw>1)).sum()); total+=raw.size
        a[i]=np.clip(raw,0,1)
    return a,clipped,total

def tensor(table,ids,lay):
    ix=pd.MultiIndex.from_product([ids,opt.PROFILES,opt.SCENARIOS],names=['candidate_id','profile','scenario'])
    x=table[table.layout==lay].set_index(ix.names).reindex(ix).impact.to_numpy(float)
    need(np.isfinite(x).all() and ((x>=-opt.EPS)&(x<=1+opt.EPS)).all(),'Invalid impact tensor')
    return x.reshape(len(ids),7,27)

def evaluate(c,dev,test,ev,budgets):
    rows=[]; clip=total=0
    for lay,g in c.groupby('layout',sort=True):
        g=g.sort_values('candidate_id').reset_index(drop=True)
        ids=g.candidate_id.to_numpy(); names=g.intervention.to_numpy(); costs=g.cost_central_usd.to_numpy(float)
        counts=g.below_reference_count.to_numpy(int); base=int(np.flatnonzero(names=='B0')[0]); a=tensor(dev,ids,lay); b=tensor(test,ids,lay)
        add,nclip,ntotal=additive(a,names);clip+=nclip;total+=ntotal
        for budget in budgets:
            allowed=np.flatnonzero(costs<=budget+opt.EPS); need(base in allowed,'Missing affordable reference')
            obj,_=opt.objectives(a[allowed]); tobj,_=opt.objectives(b[allowed]); v=obj['minimax_regret']; tv=tobj['minimax_regret']
            shared=allowed[opt.choose(v.mean(axis=1),costs[allowed],ids[allowed])]
            eligible=np.array([i for i in allowed if not acc.losses(ev[ids[i]],ev[ids[shared]])],int)
            need(shared in eligible,'Shared not eligible')
            # True development/holdout regret indexed by absolute candidate index.
            av=np.full((len(ids),7),np.nan);bv=av.copy();av[allowed]=v;bv[allowed]=tv
            # Additive surrogate uses identical full affordable set to form its own predicted oracle.
            pred,_=opt.objectives(add[allowed]); pv=np.full_like(av,np.nan);pv[allowed]=pred['minimax_regret']
            def choose(values,pool=eligible):return int(pool[opt.choose(values[pool],costs[pool],ids[pool])])
            check=choose(counts);refp=choose(av[:,0]);single=np.array([i for i in eligible if '+' not in names[i]],int)
            for p,profile in enumerate(opt.PROFILES):
                personal=choose(av[:,p]); fallback=len(single)==0
                picks=dict(shared_robust=shared,personal_robust=personal,checklist_only=check,reference_P1_robust=refp,
                           personal_nominal=choose(a[:,p,opt.SCENARIOS.index(opt.NOMINAL)]),personal_grid_mean=choose(a[:,p].mean(axis=1)),
                           personal_additive=choose(pv[:,p]),personal_single_only=shared if fallback else choose(av[:,p],single),no_retrofit_reference=base)
                need(av[personal,p]<=av[shared,p]+opt.EPS,'Personal regret worse than shared')
                for policy,i in picks.items():
                    lost=acc.losses(ev[ids[i]],ev[ids[shared]])
                    need(i in allowed and (not lost or policy=='no_retrofit_reference'),'Invalid choice '+policy)
                    delta=b[i,p]-b[shared,p]; dp=b[i,p]-b[personal,p]
                    rows.append(dict(layout=lay,profile=profile,budget_usd=float(budget),policy=policy,candidate_id=ids[i],intervention=names[i],shared_intervention=names[shared],personal_intervention=names[personal],cost_usd=float(costs[i]),cost_savings_vs_shared=float(costs[shared]-costs[i]),cost_difference_vs_personal=float(costs[i]-costs[personal]),eligible_candidates=len(eligible),single_only_fallback=bool(policy=='personal_single_only' and fallback),lost_protected_checks=len(lost),below_reference_count=int(counts[i]),development_regret=float(av[i,p]),holdout_regret=float(bv[i,p]),holdout_regret_loss_vs_shared=float(bv[i,p]-bv[shared,p]),holdout_regret_loss_vs_personal=float(bv[i,p]-bv[personal,p]),holdout_mean_impact=float(b[i,p].mean()),holdout_mean_impact_loss_vs_shared=float(delta.mean()),holdout_mean_impact_loss_vs_personal=float(dp.mean()),holdout_max_scenario_loss_vs_shared=float(delta.max()),holdout_scenario_losses_vs_shared=int((delta>opt.EPS).sum()),holdout_scenario_losses_vs_personal=int((dp>opt.EPS).sum()),holdout_scenario_equal_vs_shared=bool((abs(delta)<=opt.EPS).all()),holdout_scenario_equal_vs_personal=bool((abs(dp)<=opt.EPS).all()),changed_vs_shared=bool(i!=shared)))
        print(lay,'PASS',flush=True)
    return pd.DataFrame(rows),clip,total

def aggregate(d,keys):
    return d.groupby(keys,sort=True).agg(comparisons=('profile','size'),changed_vs_shared=('changed_vs_shared','sum'),mean_cost_usd=('cost_usd','mean'),mean_cost_savings_vs_shared=('cost_savings_vs_shared','mean'),mean_cost_difference_vs_personal=('cost_difference_vs_personal','mean'),mean_holdout_regret=('holdout_regret','mean'),mean_regret_loss_vs_shared=('holdout_regret_loss_vs_shared','mean'),mean_regret_loss_vs_personal=('holdout_regret_loss_vs_personal','mean'),mean_impact_loss_vs_shared=('holdout_mean_impact_loss_vs_shared','mean'),mean_impact_loss_vs_personal=('holdout_mean_impact_loss_vs_personal','mean'),cases_with_scenario_loss_vs_shared=('holdout_scenario_losses_vs_shared',lambda x:int((x>0).sum())),cases_with_scenario_loss_vs_personal=('holdout_scenario_losses_vs_personal',lambda x:int((x>0).sum())),equal_scenarios_vs_shared=('holdout_scenario_equal_vs_shared','sum'),cases_losing_checks=('lost_protected_checks',lambda x:int((x>0).sum())),single_fallbacks=('single_only_fallback','sum')).reset_index()

def main(args):
    c,dev,hashes=opt.load(args.cost);h=args.holdout;s=args.accessibility
    # E07a verified exact input provenance; repeat the checks before consuming data.
    for p,digest in acc.read(s/'input_sha256.json').items():need(opt.sha(Path(p))==digest,'E07a source changed '+p);hashes[p]=digest
    prior=pd.read_csv(s/'safeguarded_decisions.csv');summary=acc.read(s/'summary.json');test=pd.read_csv(h/'analysis'/'holdout_scenario_scores.csv')
    need(len(c)==76 and len(prior)==summary['comparisons']==280,'Unexpected candidate/decision coverage')
    need(len(test)==len(c)*189 and not test.duplicated(['candidate_id','profile','scenario']).any(),'Holdout score coverage')
    ev={r.candidate_id:acc.evidence(h/'integrated'/'candidates'/r.candidate_id,r.candidate_id,r.below_reference_count) for r in c.itertuples(index=False)}
    d,clip,total=evaluate(c,dev,test,ev,opt.BUDGETS)
    need(len(d)==280*len(POLICIES),'Decision coverage mismatch')
    q=d[d.policy=='personal_robust'].merge(prior,on=acc.KEYS,validate='one_to_one',suffixes=('_new','_old'));need(len(q)==280,'Prior decision coverage mismatch')
    need((q.intervention==q.personalized_intervention).all() and (q.shared_intervention==q.population_intervention).all(),'E07a selection regression')
    for x,y in [('cost_savings_vs_shared','cost_savings_usd'),('holdout_mean_impact_loss_vs_shared','holdout_mean_impact_loss')]:need(np.allclose(q[x],q[y],atol=1e-9,rtol=0),'E07a metric regression '+x)
    unique=d[d.changed_vs_shared].drop_duplicates(['policy','layout','profile','intervention','shared_intervention'])
    for p in (s/'summary.json',s/'safeguarded_decisions.csv',s/'input_sha256.json',h/'analysis'/'holdout_scenario_scores.csv'):hashes[str(p)]=opt.sha(p)
    args.output.mkdir(parents=True,exist_ok=False)
    for name,df in [('policy_decisions',d),('policy_summary',aggregate(d,['policy'])),('budget_policy_summary',aggregate(d,['policy','budget_usd'])),('unique_changed_decisions',unique)]:df.to_csv(args.output/(name+'.csv'),index=False)
    report=dict(candidates=len(c),primary_contexts=40,policies=list(POLICIES),decisions=len(d),comparisons_per_policy=280,e07a_regression_checks=len(q),additive_combination_values=total,additive_clipped_values=clip,single_only_fallbacks=int(d.single_only_fallback.sum()),unique_changed_by_policy=unique.groupby('policy').size().to_dict(),limitations=LIMITS)
    opt.write(args.output/'input_sha256.json',hashes);opt.write(args.output/'summary.json',report);print(json.dumps(report,indent=2))

def self_test():
    names=['B0','X3','X11','X3+X11'];z=np.ones((4,7,27))*.5;z[1]=.2;z[2]=.2;z[3]=.1
    a,n,t=additive(z,names);assert np.all(a[3]==0) and n==t==189
    c=pd.DataFrame([dict(layout='mock',candidate_id=x,intervention=x,cost_central_usd=i*10,below_reference_count=2 if i==0 else 1 if i<3 else 0) for i,x in enumerate(names)])
    k=('rule','door');r=('rule','rug');bad='BELOW_REFERENCE';good='MEETS_MODELED_DIMENSION'
    ev={names[0]:{k:bad,r:bad},names[1]:{k:good,r:bad},names[2]:{k:bad,r:good},names[3]:{k:good,r:good}}
    s=pd.DataFrame([dict(layout='mock',candidate_id=x,profile=p,scenario=sc,impact=z[i,j,k]) for i,x in enumerate(names) for j,p in enumerate(opt.PROFILES) for k,sc in enumerate(opt.SCENARIOS)])
    d,_,_=evaluate(c,s,s,ev,[0,30]);assert len(d)==2*7*len(POLICIES)
    q=d[d.budget_usd==30];assert q[q.policy=='personal_single_only'].single_only_fallback.all();assert (q[q.policy!='no_retrofit_reference'].lost_protected_checks==0).all();assert (q[q.policy=='no_retrofit_reference'].lost_protected_checks==2).all();assert (d.cost_usd<=d.budget_usd).all();assert len(aggregate(d,['policy']))==len(POLICIES)
    # Different profile preferences with the same rule inventory; personal and shared differ.
    z[1,:3]=.1;z[1,3:]=.5;z[2,:3]=.5;z[2,3:]=.1;z[3]=.4
    s['impact']=z.flatten();ev={x:{k:good,r:good} for x in names};d,_,_=evaluate(c,s,s,ev,[20]);assert d[d.policy=='personal_robust'].changed_vs_shared.sum()==3
    print('[PASS] additive clipping, common safeguard, affordability, single fallback, profile-specific choices, aggregation (synthetic fixtures)')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cost',type=Path,default=opt.INPUT);p.add_argument('--holdout',type=Path,default=acc.HOLD);p.add_argument('--accessibility',type=Path,default=acc.OUT);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--self-test',action='store_true');a=p.parse_args();self_test() if a.self_test else main(a)
