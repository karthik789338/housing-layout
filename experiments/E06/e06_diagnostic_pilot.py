"""E06b diagnostic: audit null personalization, common optima and cost equivalence.
Uses saved E06a/E06b data only; alternative endpoints are exploratory.
Run from SafeRetrofit root, alongside e06_optimization_pilot.py.
"""
import argparse, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import e06_optimization_pilot as opt

EPS=opt.EPS
METRICS=('impact','occurrence','severity')
LIMITS=('Post-hoc diagnostic on the existing E05 simulation sample; no independent validation. '
        'Alternative endpoints are exploratory and retain all original model assumptions. '
        'Common optima use the existing numerical tolerance; scenario-wise equality is only '
        'equality of estimated scenario means, not episode-wise or clinical equivalence. '
        'All budgets and cost levels are repeated decision contexts. No full compliance or construction claims.')

def diagnose(c,s,budgets):
    contexts=[]; rows=[]; common=[]
    for layout,f in c.groupby('layout',sort=True):
        f=f.sort_values('candidate_id').reset_index(drop=True)
        ids=f.candidate_id.to_numpy(); names=f.intervention.to_numpy()
        ix=pd.MultiIndex.from_product([ids,opt.PROFILES,opt.SCENARIOS],names=['candidate_id','profile','scenario'])
        z=s[s.layout==layout].set_index(ix.names).reindex(ix)
        opt.need(not z[list(METRICS)].isna().any().any(),'Missing score tensor')
        tensors={m:z[m].to_numpy(float).reshape(len(f),7,27) for m in METRICS}
        for level in opt.LEVELS:
            costs=f[f'cost_{level}_usd'].to_numpy(float)
            for budget in budgets:
                allowed=np.flatnonzero(costs<=budget+EPS)
                ac=costs[allowed]; ai=ids[allowed]; an=names[allowed]
                for metric in METRICS:
                    v=tensors[metric][allowed]; objs,reg=opt.objectives(v)
                    for rule in opt.RULES:
                        val=objs[rule]; best=val.min(axis=0)
                        ties=val<=best[None,:]+EPS
                        both=ties.all(axis=1)
                        pop=opt.choose(val.mean(axis=1),ac,ai)
                        meta=dict(layout=layout,cost_level=level,budget_usd=budget,metric=metric,rule=rule)
                        contexts.append(dict(**meta,affordable_candidates=len(allowed),common_optima=int(both.sum()),common_interventions=';'.join(an[both]),population_intervention=an[pop],population_is_common_optimum=bool(both[pop]),mean_oracle_gap=float((val[pop]-best).mean()),max_oracle_gap=float((val[pop]-best).max())))
                        for k in np.flatnonzero(both):
                            common.append(dict(**meta,intervention=an[k],candidate_id=ai[k],cost_usd=ac[k]))
                        for p,profile in enumerate(opt.PROFILES):
                            personal=opt.choose(val[:,p],ac,ai)
                            delta=v[pop,p]-v[personal,p]
                            saving=float(ac[pop]-ac[personal]); gain=float(val[pop,p]-val[personal,p]); equal=bool(np.all(np.abs(delta)<=EPS)); nonworse=bool(np.all(delta>=-EPS))
                            if gain>EPS: category='STRICT_OBJECTIVE_GAIN'
                            elif saving>EPS and equal: category='CHEAPER_EQUAL_SCENARIO_MEANS'
                            elif saving>EPS and nonworse: category='CHEAPER_NONWORSE_SCENARIO_MEANS'
                            elif saving>EPS: category='CHEAPER_SCENARIO_TRADEOFF'
                            elif personal==pop: category='SAME_SELECTION'
                            else: category='OTHER_OBJECTIVE_TIE'
                            rows.append(dict(**meta,profile=profile,personalized_intervention=an[personal],population_intervention=an[pop],personalized_cost_usd=ac[personal],population_cost_usd=ac[pop],cost_savings_usd=saving,objective_gain=gain,strict_gain=bool(gain>EPS),different_selection=bool(personal!=pop),scenario_mean_equal=equal,scenario_nonworse=nonworse,scenario_wins=int((delta>EPS).sum()),scenario_losses=int((delta<-EPS).sum()),mean_endpoint_gain=float(delta.mean()),max_absolute_scenario_difference=float(np.abs(delta).max()),category=category,personal_optima=int(ties[:,p].sum())))
    return pd.DataFrame(contexts),pd.DataFrame(rows),pd.DataFrame(common)

def verify_original(rows,original,layout=None):
    old=pd.read_csv(original/'personalization_comparisons.csv')
    old=old[old.screen=='all_modeled'].copy()
    if layout: old=old[old.layout.str.startswith('layout_'+layout+'_')]
    new=rows[rows.metric=='impact']
    keys=['layout','profile','cost_level','budget_usd','rule']
    a=new.merge(old,on=keys,suffixes=('_new','_old'),validate='one_to_one')
    opt.need(len(a)==len(new)==len(old),'Original comparison coverage mismatch')
    for field in ('personalized_intervention','population_intervention','scenario_wins','scenario_losses','different_selection'):
        opt.need((a[field+'_new']==a[field+'_old']).all(),f'Original mismatch: {field}')
    for field in ('objective_gain','personalized_cost_usd','population_cost_usd'):
        opt.need(np.allclose(a[field+'_new'],a[field+'_old'],atol=EPS,rtol=0),f'Original mismatch: {field}')
    opt.need(np.allclose(a.mean_endpoint_gain,a.mean_impact_gain,atol=EPS,rtol=0),'Original impact mean mismatch')
    return len(a)

def main(a):
    c,s,hashes=opt.load(a.input,a.layout)
    prior=json.loads((a.original/'summary.json').read_text())
    budgets=tuple(prior['budgets']); opt.need(len(budgets)==len(set(budgets)) and 0 in budgets,'Invalid prior budget grid')
    ctx,r,common=diagnose(c,s,budgets)
    checked=verify_original(r,a.original,a.layout)
    primary=r[(r.metric=='impact')&(r.rule=='minimax_regret')&(r.cost_level=='central')]
    pc=ctx[(ctx.metric=='impact')&(ctx.rule=='minimax_regret')&(ctx.cost_level=='central')]
    changed=primary[primary.different_selection]
    summaries=r.groupby(['metric','rule','cost_level']).agg(comparisons=('strict_gain','size'),strict_gains=('strict_gain','sum'),different_selections=('different_selection','sum'),mean_objective_gain=('objective_gain','mean'),mean_endpoint_gain=('mean_endpoint_gain','mean'),mean_cost_savings_usd=('cost_savings_usd','mean'),scenario_mean_equal=('scenario_mean_equal','sum')).reset_index()
    by=primary.groupby(['layout','budget_usd']).agg(comparisons=('profile','size'),strict_gains=('strict_gain','sum'),different_selections=('different_selection','sum'),mean_cost_savings_usd=('cost_savings_usd','mean'),scenario_mean_equal=('scenario_mean_equal','sum')).reset_index()
    a.output.mkdir(parents=True,exist_ok=False)
    for name,df in [('context_diagnostics',ctx),('decision_diagnostics',r),('common_optima',common),('endpoint_summary',summaries),('primary_layout_budget_summary',by),('primary_changed_decisions',changed)]:df.to_csv(a.output/(name+'.csv'),index=False)
    report=dict(original_impact_comparisons_reproduced=checked,primary_contexts=len(pc),primary_contexts_with_common_optimum=int((pc.common_optima>0).sum()),primary_population_common_optimum=int(pc.population_is_common_optimum.sum()),primary_comparisons=len(primary),primary_strict_gains=int(primary.strict_gain.sum()),primary_changed_decisions=len(changed),primary_changed_categories=changed.category.value_counts().to_dict(),primary_changed_scenario_mean_equal=int(changed.scenario_mean_equal.sum()),primary_changed_scenario_nonworse=int(changed.scenario_nonworse.sum()),primary_changed_with_scenario_losses=int((changed.scenario_losses>0).sum()),primary_mean_cost_savings_usd=float(primary.cost_savings_usd.mean()),diagnostic_decisions=len(r),limitations=LIMITS)
    opt.write(a.output/'summary.json',report)
    hashes.update({str(a.original/n):opt.sha(a.original/n) for n in ('summary.json','personalization_comparisons.csv')});opt.write(a.output/'input_sha256.json',hashes)
    print(json.dumps(report,indent=2))

def self_test():
    # Shared robust optimum with profile-specific cheaper ties, plus a distinct severity optimum.
    c=pd.DataFrame([dict(candidate_id=f'c{i}',layout='layout_A_mock',intervention=n,below_reference_count=0,full_compliance='UNKNOWN',construction_feasibility='UNKNOWN',**{f'cost_{l}_usd':cost for l in opt.LEVELS}) for i,(n,cost) in enumerate([('B0',0),('X3',25),('X9',100)])])
    z=[]
    for i,row in c.iterrows():
        for p,profile in enumerate(opt.PROFILES):
            for sc in opt.SCENARIOS:
                imp=0.5 if i==0 else (0.1 if i==2 or p<3 else 0.4)
                sev=0.5 if i==0 else (0.1 if (i==1 and p<3) or (i==2 and p>=3) else 0.4)
                z.append(dict(**row.to_dict(),profile=profile,scenario=sc,impact=imp,occurrence=imp,severity=sev))
    s=pd.DataFrame(z)
    ctx,r,_=diagnose(c,s,[0,100]); q=r[(r.metric=='impact')&(r.cost_level=='central')&(r.rule=='minimax_regret')&(r.budget_usd==100)]
    assert q.strict_gain.sum()==0 and q.different_selection.sum()==3
    assert (q.category=='CHEAPER_EQUAL_SCENARIO_MEANS').sum()==3
    v=ctx[(ctx.metric=='impact')&(ctx.budget_usd==100)];assert (v.common_optima==1).all()
    v=ctx[(ctx.metric=='severity')&(ctx.budget_usd==100)];assert (v.common_optima==0).all()
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);inp=root/'cost';inp.mkdir();c.to_csv(inp/'candidate_costs.csv',index=False);s.to_csv(inp/'costed_scenario_scores.csv',index=False);opt.write(inp/'summary.json',dict(candidates=len(c),score_rows=len(s)))
        original=root/'original';opt.main(argparse.Namespace(input=inp,output=original,layout=None,budgets=[0,100]));main(argparse.Namespace(input=inp,original=original,output=root/'diagnostic',layout=None));assert json.loads((root/'diagnostic'/'summary.json').read_text())['primary_changed_scenario_mean_equal']==3
    print('[PASS] common optimum, cheaper equivalent ties, alternative endpoint, original optimizer replay and file integration')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=opt.INPUT);p.add_argument('--original',type=Path,default=opt.OUT);p.add_argument('--output',type=Path,default=Path('results/E06/diagnostic_pilot'));p.add_argument('--layout',choices=list('ABCD'));p.add_argument('--self-test',action='store_true');a=p.parse_args();self_test() if a.self_test else main(a)
