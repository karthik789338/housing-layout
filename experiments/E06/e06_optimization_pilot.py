"""E06b: exact finite-pool cost-constrained personalized decision analysis.
Run from SafeRetrofit root. No clinical or construction recommendations.
"""
import argparse, hashlib, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

INPUT=Path('results/E06/cost_pilot')
OUT=Path('results/E06/optimization_pilot')
LEVELS=('low','central','high')
PROFILES=tuple(f'P{i}' for i in range(1,8))
SCENARIOS=tuple(f'rug_{r}_door_{d}_transition_{t}' for r in (15,30,60) for d in (15,30,60) for t in (15,30,60))
NOMINAL='rug_30_door_30_transition_30'
BUDGETS=(0,100,250,500,1000,2000,4000,8000,12000,22000)
SCREENS=('all_modeled','count_nonincrease')
RULES=('nominal_impact','grid_mean_impact','minimax_regret')
EPS=1e-10
LIMITS=('Exact enumeration only within 76 selected synthetic designs; no global parametric optimum. '
 'All scores use the E05 development realizations and uncalibrated hazard proxies; not falls, injuries or expected medical costs. '
 'The 27 material scenarios have no estimated probabilities; grid mean is an equal-weight descriptive average. '
 'Costs are illustrative scenarios. High-cost affordability holds only within the stated cost grid. '
 'Partial reference-count screen checks count nonincrease, not individual rule preservation or compliance. '
 'Full compliance and construction feasibility remain unknown. Equal-weight seven-profile population is hypothetical. '
 'Personalized same-objective gains are in-sample oracle comparisons, not independent effectiveness evidence. '
 'No inference over independent humans or homes; budget/scenario rows are repeated evaluations.')

def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def choose(objective,cost,ids):
    # Tie tolerance only for score; then lower cost, then stable candidate identifier.
    ties=np.flatnonzero(objective<=objective.min()+EPS)
    return min(ties,key=lambda i:(cost[i],ids[i]))
def pareto_mask(a):
    # Keep equal objective vectors; a point must be strictly better in at least one objective.
    return np.array([not np.any(np.all(a<=v+EPS,axis=1)&np.any(a<v-EPS,axis=1)) for v in a])
def objectives(impact):
    # shape: candidate, profile, scenario; oracle uses identical affordable set.
    regret=np.maximum(0,impact-impact.min(axis=0,keepdims=True))
    return {'nominal_impact':impact[:,:,SCENARIOS.index(NOMINAL)],'grid_mean_impact':impact.mean(axis=2),'minimax_regret':regret.max(axis=2)},regret

def load(root,layout=None):
    cp=root/'candidate_costs.csv';sp=root/'costed_scenario_scores.csv';jp=root/'summary.json'
    c=pd.read_csv(cp);s=pd.read_csv(sp);j=json.loads(jp.read_text())
    need(len(c)==j['candidates'] and len(s)==j['score_rows'],'Cost input summary mismatch')
    need(c.candidate_id.is_unique and not c.duplicated(['layout','intervention']).any(),'Duplicate candidate')
    need(not s.duplicated(['candidate_id','profile','scenario']).any(),'Duplicate score')
    need(set(c.candidate_id)==set(s.candidate_id),'Candidate coverage mismatch')
    fields=['candidate_id','layout','intervention','below_reference_count','full_compliance','construction_feasibility']+[f'cost_{l}_usd' for l in LEVELS]
    check=s[fields].drop_duplicates().merge(c[fields],on='candidate_id',suffixes=('_s','_c'),validate='one_to_one')
    need(len(check)==len(c),'Inconsistent repeated candidate metadata')
    for f in fields[1:]:
        a,b=check[f+'_s'],check[f+'_c'];need(np.allclose(a,b,rtol=0,atol=EPS) if f.startswith('cost_') else a.equals(b),f'Metadata mismatch {f}')
    if layout:
        c=c[c.layout.str.startswith('layout_'+layout+'_')].copy();s=s[s.candidate_id.isin(c.candidate_id)].copy()
    need(len(c)>0,'No candidates')
    cost=c[[f'cost_{l}_usd' for l in LEVELS]].to_numpy(float)
    need(np.isfinite(cost).all() and (cost>=0).all() and (np.diff(cost,axis=1)>=-EPS).all(),'Invalid costs')
    need(np.isfinite(s[['impact','occurrence','severity']].to_numpy()).all(),'Nonfinite scores')
    need(((s[['impact','occurrence']]>=-EPS)&(s[['impact','occurrence']]<=1+EPS)).all().all() and (s.severity>=-EPS).all(),'Score ranges')
    need(set(s.profile)==set(PROFILES) and set(s.scenario)==set(SCENARIOS),'Profile/scenario grid mismatch')
    need(s.groupby('candidate_id').size().eq(7*27).all(),'Incomplete score grid')
    need((c.below_reference_count>=0).all() and (c.below_reference_count%1==0).all(),'Invalid reference counts')
    need(c[c.intervention=='B0'].groupby('layout').size().eq(1).all() and c[c.intervention=='B0'].layout.nunique()==c.layout.nunique(),'Missing/duplicate baseline')
    need((c.loc[c.intervention=='B0',[f'cost_{l}_usd' for l in LEVELS]]==0).all().all(),'Baseline not free')
    return c,s,{str(p):sha(p) for p in (cp,sp,jp)}

def analyze(c,s,budgets):
    fronts=[];decisions=[];comparisons=[];coverage=[];all_scores=[]
    for lay,frame in c.groupby('layout',sort=True):
        frame=frame.sort_values('candidate_id').reset_index(drop=True)
        ids=frame.candidate_id.to_numpy();names=frame.intervention.to_numpy();base=int(np.flatnonzero(names=='B0')[0]);counts=frame.below_reference_count.to_numpy()
        ix=pd.MultiIndex.from_product([ids,PROFILES,SCENARIOS],names=['candidate_id','profile','scenario'])
        scores=s[s.layout==lay].set_index(ix.names).reindex(ix)
        need(not scores[['impact','occurrence','severity']].isna().any().any(),'Incomplete tensor')
        tensors={m:scores[m].to_numpy(float).reshape(len(ids),7,27) for m in ('impact','occurrence','severity')}
        for screen in SCREENS:
            mask=np.ones(len(ids),bool) if screen=='all_modeled' else counts<=counts[base]
            eligible=np.flatnonzero(mask);need(base in eligible,'Baseline missing')
            for level in LEVELS:
                costs=frame[f'cost_{level}_usd'].to_numpy(float)
                # Pareto regret uses full eligible pool (no budget) as explicit reference.
                obj,reg=objectives(tensors['impact'][eligible])
                for p,profile in enumerate(PROFILES):
                    v=np.column_stack([costs[eligible],obj['grid_mean_impact'][:,p],obj['minimax_regret'][:,p]])
                    front=pareto_mask(v)
                    for k,i in enumerate(eligible):
                        fronts.append(dict(layout=lay,profile=profile,screen=screen,cost_level=level,candidate_id=ids[i],intervention=names[i],cost_usd=costs[i],grid_mean_impact=v[k,1],max_regret_full_eligible_pool=v[k,2],worst_impact=tensors['impact'][i,p].max(),pareto=bool(front[k]),below_reference_count=int(counts[i]),full_compliance=frame.iloc[i].full_compliance,construction_feasibility=frame.iloc[i].construction_feasibility))
                for budget in budgets:
                    allowed=np.flatnonzero(mask & (costs<=budget+EPS));need(base in allowed,'No reference within budget')
                    z=tensors['impact'][allowed];obj,reg=objectives(z);ac=costs[allowed];ai=ids[allowed]
                    b=int(np.flatnonzero(allowed==base)[0]);coverage.append(dict(layout=lay,screen=screen,cost_level=level,budget_usd=budget,affordable_candidates=len(allowed),affordable_active=int(len(allowed)-1),affordable_zero_below_reference_count=int((counts[allowed]==0).sum())))
                    for rule in RULES:
                        values=obj[rule];population=choose(values.mean(axis=1),ac,ai)
                        for p,profile in enumerate(PROFILES):
                            personal=choose(values[:,p],ac,ai)
                            meta=dict(layout=lay,profile=profile,screen=screen,cost_level=level,budget_usd=budget,rule=rule,affordable_candidates=len(allowed))
                            for policy,k in [('personalized',personal),('occupant_independent',population),('no_retrofit',b)]:
                                i=allowed[k];impact=z[k,p];delta=z[b,p]-impact
                                decisions.append(dict(**meta,policy=policy,candidate_id=ids[i],intervention=names[i],cost_usd=ac[k],cost_high_usd=frame.iloc[i].cost_high_usd,affordable_high=bool(frame.iloc[i].cost_high_usd<=budget+EPS),objective=float(values[k,p]),grid_mean_impact=float(impact.mean()),worst_impact=float(impact.max()),nominal_impact=float(impact[SCENARIOS.index(NOMINAL)]),max_regret=float(reg[k,p].max()),grid_mean_occurrence=float(tensors['occurrence'][i,p].mean()),grid_mean_severity=float(tensors['severity'][i,p].mean()),improvement_min=float(delta.min()),improvement_max=float(delta.max()),below_reference_count=int(counts[i]),full_compliance=frame.iloc[i].full_compliance,construction_feasibility=frame.iloc[i].construction_feasibility))
                            gain=float(values[population,p]-values[personal,p]);need(gain>=-EPS,'Personalized objective worse than pooled')
                            delta=z[population,p]-z[personal,p]
                            comparisons.append(dict(**meta,personalized_intervention=names[allowed[personal]],population_intervention=names[allowed[population]],different_selection=bool(personal!=population),strict_objective_gain=bool(gain>EPS),objective_gain=gain,mean_impact_gain=float(delta.mean()),min_scenario_impact_gain=float(delta.min()),max_scenario_impact_gain=float(delta.max()),scenario_wins=int((delta>EPS).sum()),scenario_losses=int((delta<-EPS).sum()),scenario_ties=int((abs(delta)<=EPS).sum()),max_regret_gain=float(reg[population,p].max()-reg[personal,p].max()),cost_difference_usd=float(ac[personal]-ac[population]),personalized_cost_usd=float(ac[personal]),population_cost_usd=float(ac[population])))
        print(lay,'PASS',flush=True)
    return tuple(pd.DataFrame(x) for x in (fronts,decisions,comparisons,coverage))

def main(args):
    c,s,hashes=load(args.input,args.layout);budgets=tuple(sorted(set(args.budgets)))
    need(budgets and min(budgets)>=0 and all(np.isfinite(budgets)),'Invalid budgets')
    f,d,g,cov=analyze(c,s,budgets)
    # Summaries aggregate repeated decision contexts, not independent samples.
    keys=['screen','cost_level','budget_usd','rule']
    by=g.groupby(keys).agg(comparisons=('objective_gain','size'),different_selections=('different_selection','sum'),strict_gains=('strict_objective_gain','sum'),mean_objective_gain=('objective_gain','mean'),mean_impact_gain=('mean_impact_gain','mean'),mean_max_regret_gain=('max_regret_gain','mean'),mean_cost_difference_usd=('cost_difference_usd','mean')).reset_index()
    primary=g[(g.screen=='all_modeled')&(g.cost_level=='central')&(g.rule=='minimax_regret')]
    p=by[(by.screen=='all_modeled')&(by.cost_level=='central')&(by.rule=='minimax_regret')]
    args.output.mkdir(parents=True,exist_ok=False)
    for name,df in [('pareto_candidates',f),('budget_decisions',d),('personalization_comparisons',g),('budget_coverage',cov),('budget_summary',by),('primary_budget_summary',p)]:df.to_csv(args.output/(name+'.csv'),index=False)
    write(args.output/'input_sha256.json',hashes)
    report=dict(candidates=len(c),layouts=int(c.layout.nunique()),profiles=7,material_scenarios=27,budgets=list(budgets),screens=list(SCREENS),cost_levels=list(LEVELS),rules=list(RULES),pareto_candidate_rows=len(f),pareto_front_rows=int(f.pareto.sum()),budget_contexts=len(cov),decision_rows=len(d),personalization_comparisons=len(g),primary_comparisons=len(primary),primary_different_selections=int(primary.different_selection.sum()),primary_strict_objective_gains=int(primary.strict_objective_gain.sum()),primary_mean_max_regret_gain=float(primary.max_regret_gain.mean()),primary_mean_impact_gain=float(primary.mean_impact_gain.mean()),candidates_zero_below_reference_count=int((c.below_reference_count==0).sum()),full_compliance=c.full_compliance.value_counts().to_dict(),limitations=LIMITS)
    write(args.output/'summary.json',report);print(json.dumps(report,indent=2))

def self_test():
    a=np.array([[0,1,1],[1,.5,.5],[2,.5,.5],[1,.5,.5]])
    assert pareto_mask(a).tolist()==[True,True,False,True]
    assert choose(np.array([1.,1.]),np.array([2.,1.]),['a','b'])==1
    z=np.ones((3,7,27))*.5;z[1,:3,:]=.1;z[2,3:,:]=.1
    o,r=objectives(z);assert np.allclose(o['minimax_regret'][0],.4);assert np.allclose(r.min(axis=0),0)
    rows=[];scores=[]
    for i,name in enumerate(['B0','X9','X11']):
        meta=dict(candidate_id=f'c{i}',layout='layout_A_mock',intervention=name,below_reference_count=2 if i!=2 else 3,full_compliance='UNKNOWN',construction_feasibility='UNKNOWN',cost_low_usd=i*50.,cost_central_usd=i*100.,cost_high_usd=i*150.)
        rows.append(meta)
        for p,profile in enumerate(PROFILES):
            for j,sc in enumerate(SCENARIOS):scores.append(dict(**meta,profile=profile,scenario=sc,impact=z[i,p,j],occurrence=z[i,p,j],severity=z[i,p,j]))
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);pd.DataFrame(rows).to_csv(root/'candidate_costs.csv',index=False);pd.DataFrame(scores).to_csv(root/'costed_scenario_scores.csv',index=False);write(root/'summary.json',dict(candidates=3,score_rows=len(scores)))
        c,s,_=load(root);f,d,g,cov=analyze(c,s,[0,200,300]);assert len(g)==1*2*3*3*7*3;assert len(d)==3*len(g);assert (d.cost_usd<=d.budget_usd+EPS).all()
        q=g[(g.screen=='all_modeled')&(g.cost_level=='central')&(g.budget_usd==200)&(g.rule=='minimax_regret')];assert q.strict_objective_gain.sum()==3
        assert not (d[(d.screen=='count_nonincrease')].intervention=='X11').any()
        assert not g[g.budget_usd==0].strict_objective_gain.any()
        main(argparse.Namespace(input=root,output=root/'out',layout=None,budgets=[0,200,300]));assert (root/'out'/'primary_budget_summary.csv').is_file()
    print('[PASS] Pareto dominance and duplicates, tie breaking, budget-specific regret, personalized comparison, screen, affordability, complete mock file integration')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=INPUT);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--layout',choices=list('ABCD'));p.add_argument('--budgets',nargs='+',type=float,default=BUDGETS);p.add_argument('--self-test',action='store_true');a=p.parse_args();self_test() if a.self_test else main(a)
