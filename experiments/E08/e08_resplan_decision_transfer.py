"""E08b.5: freeze budget decisions on seed 2030, evaluate on seed 2031.
Run from project root. Illustrative costs and modeled hazard proxies only.
"""
import argparse, hashlib, json, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from shapely.geometry import shape
NAMES=('B0','X9','X11','X9+X11')
BUDGETS=(0,100,250,500,1000,2000,4000,8000,12000,22000,40000)
LEVELS=('low','central','high')
RATES={'floor_replacement':[100,125,150],'traction_finish_premium':[10,30,60],'rug_removal':[0,25,75]}
POLICIES=('shared_robust','personal_robust','personal_nominal','personal_guarded','rug_only_if_affordable','no_retrofit')
BASE='capacity_1_friction_1'; EPS=1e-9
DEV=Path('results/E08/resplan_hazard_transfer'); TEST=Path('results/E08/resplan_hazard_holdout'); OUT=Path('results/E08/resplan_decision_transfer'); RET=Path('results/E08/resplan_retrofit_pilot')
LIMIT='Exploratory decision study following seed-2030 inspection. Same simulator and housing cohort, independent stochastic seed only. Costs reuse E06 illustrative USD rates over entire modeled walkable floor area; not measured prices. Equal profile weighting among feasible profiles in each plan. Guard requires no observed development occurrence or severity increase relative to shared robust, not safety certification. No accessibility or clinical claims; no probability distribution over uncertainty grid. Budget and scenario rows are repeated evaluations, not independent people or houses.'
def need(x,msg):
    if not bool(x):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def load(root,seed):
    m=read(root/'manifest.json');s=read(root/'summary.json');need(m['seed']==s['seed']==seed and s['errors']==0 and s['replicates']==m['replicates'],'Wrong seed or failed run')
    d=pd.read_csv(root/'scenario_scores.csv');c=pd.read_csv(root/'profile_catalog.csv');k=['plan_id','profile','intervention'];sk=k+['stress','material_scenario']
    need(len(d)==s['scenario_scores'] and not d.duplicated(sk).any() and not c.duplicated(k).any(),'Score coverage')
    need(set(map(tuple,d[k].drop_duplicates().to_numpy()))==set(map(tuple,c.loc[c.status=='PASS',k].to_numpy())),'Catalog coverage')
    need(d.groupby(k).size().eq(117).all() and d.replicates.eq(m['replicates']).all(),'Incomplete grid')
    need(np.isfinite(d[['occurrence','severity','impact']]).all().all() and d.impact.between(0,1).all() and (d.severity>=0).all() and np.array_equal(d.impact,d.occurrence),'Bad endpoint')
    grid=sorted((x[0],f'rug_{round(100*q[0]):02d}_door_{round(100*q[1]):02d}') for x in m['stress'] for q in m['material_grid']);need(len(set(grid))==117,'Manifest grid')
    groups={}
    for pid,f in d.groupby('plan_id'):
        prof=sorted(f.profile.unique()); idx=pd.MultiIndex.from_product([prof,NAMES],names=['profile','intervention']); cols=pd.MultiIndex.from_tuples(grid,names=['stress','material_scenario'])
        z=[]
        for metric in ['impact','severity']:
            a=f.pivot(index=['profile','intervention'],columns=['stress','material_scenario'],values=metric).reindex(index=idx,columns=cols).to_numpy().reshape(len(prof),4,117);need(np.isfinite(a).all(),'Missing factorial');z.append(a)
        need((z[0][:,1]<=z[0][:,0]+EPS).all() and (z[0][:,3]<=z[0][:,2]+EPS).all(),'Friction monotonicity')
        groups[int(pid)]=(prof,*z)
    return m,s,c,grid,groups

def costs(ret):
    r=[json.loads(l) for l in (ret/'candidate_routes.jsonl').read_text().splitlines() if l.strip()];areas={};rows=[]
    for c in r:
        pid=int(c['plan_id']);g=shape(c['free']);need(g.is_valid and g.area>0 and c['units']=='m','Invalid area');area=g.area
        if pid in areas:need(abs(areas[pid]-area)<1e-7,'Area changed')
        areas[pid]=area
    result={}
    for pid,a in sorted(areas.items()):
        result[pid]={}
        for level,i in zip(LEVELS,range(3)):
            f=a*(RATES['floor_replacement'][i]+RATES['traction_finish_premium'][i]);r=RATES['rug_removal'][i];v=np.array([0,f,r,f+r]);result[pid][level]=v
            for name,c in zip(NAMES,v):rows.append(dict(plan_id=pid,intervention=name,cost_level=level,walkable_area_m2=a,cost_usd=float(c)))
    return result,rows

def choose(obj,cost,idx):
    best=min(obj[i] for i in idx);ties=[i for i in idx if obj[i]<=best+EPS];return min(ties,key=lambda i:(cost[i],i))
def decisions(groups,grid,price):
    nominal=[i for i,k in enumerate(grid) if k[0]==BASE];need(len(nominal)==9,'Nominal grid');rows=[]
    for pid,(profiles,j,sev) in groups.items():
        for level in LEVELS:
            c=price[pid][level]
            for budget in BUDGETS:
                eligible=np.flatnonzero(c<=budget+EPS);oracle=j[:,eligible,:].min(axis=1);reg=j-oracle[:,None,:];worst=reg.max(axis=2);shared=choose(reg.mean(axis=0).max(axis=1),c,eligible)
                for p,pn in enumerate(profiles):
                    personal=choose(worst[p],c,eligible);nom=choose(j[p][:,nominal].mean(axis=1),c,eligible)
                    safe=[i for i in eligible if (j[p,i]<=j[p,shared]+EPS).all() and (sev[p,i]<=sev[p,shared]+EPS).all()]
                    guard=choose(worst[p],c,safe)
                    for pol,i in zip(POLICIES,(shared,personal,nom,guard,(2 if 2 in eligible else 0),0)):
                        rows.append(dict(plan_id=pid,profile=pn,cost_level=level,budget_usd=budget,policy=pol,intervention=NAMES[i],shared_intervention=NAMES[shared],cost_usd=float(c[i]),savings_vs_shared=float(c[shared]-c[i]),eligible_count=len(eligible),development_worst_regret=float(worst[p,i]),development_max_impact_loss=float((j[p,i]-j[p,shared]).max()),development_max_severity_loss=float((sev[p,i]-sev[p,shared]).max())))
    return pd.DataFrame(rows)
def evaluate(d,groups,price):
    rows=[]
    for r in d.to_dict('records'):
        pid=int(r['plan_id']);p,j,s=groups[pid];k=p.index(r['profile']);i=NAMES.index(r['intervention']);b=NAMES.index(r['shared_intervention']);c=price[pid][r['cost_level']];el=np.flatnonzero(c<=r['budget_usd']+EPS);need(i in el and b in el and abs(c[i]-r['cost_usd'])<EPS,'Frozen decision cost mismatch');oracle=j[k,el].min(axis=0);delta=j[k,i]-j[k,b];ds=s[k,i]-s[k,b]
        rows.append(dict(**r,holdout_worst_regret=float((j[k,i]-oracle).max()),holdout_shared_worst_regret=float((j[k,b]-oracle).max()),holdout_mean_impact_loss=float(delta.mean()),holdout_max_impact_loss=float(delta.max()),holdout_max_severity_loss=float(ds.max()),holdout_any_loss=bool((delta>EPS).any() or (ds>EPS).any()),holdout_impact_loss_scenarios=int((delta>EPS).sum()),holdout_severity_loss_scenarios=int((ds>EPS).sum())))
    return pd.DataFrame(rows)
def aggregate(d):
    rows=[]
    for (level,pol),g in d.groupby(['cost_level','policy']):
        changed=g.intervention!=g.shared_intervention;cheaper=g.savings_vs_shared>EPS
        row=dict(cost_level=level,policy=pol,decisions=len(g),changed=int(changed.sum()),cheaper=int(cheaper.sum()),mean_cost_usd=float(g.cost_usd.mean()),mean_savings_usd=float(g.savings_vs_shared.mean()),unique_cheaper_groups=int(g.loc[cheaper,['plan_id','profile']].drop_duplicates().shape[0]))
        if 'holdout_any_loss' in g:row.update(holdout_loss_rows=int(g.holdout_any_loss.sum()),cheaper_with_loss=int((cheaper&g.holdout_any_loss).sum()),unique_cheaper_groups_with_loss=int(g.loc[cheaper&g.holdout_any_loss,['plan_id','profile']].drop_duplicates().shape[0]),mean_holdout_regret=float(g.holdout_worst_regret.mean()),max_holdout_impact_loss=float(g.holdout_max_impact_loss.max()),max_holdout_severity_loss=float(g.holdout_max_severity_loss.max()))
        rows.append(row)
    return pd.DataFrame(rows)
def self_test():
    grid=[(BASE if i<9 else 'stress',str(i)) for i in range(117)];j=np.zeros((2,4,117));j[0,0]=.4;j[0,1]=.2;j[0,2]=.1;j[0,3]=.1;j[1,0]=.8;j[1,1]=.4;j[1,2]=.6;j[1,3]=.1
    price={1:{l:np.array([0,1000,25,1025]) for l in LEVELS}};groups={1:(['P1','P2'],j,j.copy())};d=decisions(groups,grid,price);need(len(d)==2*3*len(BUDGETS)*len(POLICIES),'Decision coverage');g=d[(d.cost_level=='central')&(d.budget_usd==2000)&(d.profile=='P1')];need(g[g.policy=='personal_guarded'].intervention.item()=='X11','Expected safe cost saving');need(g[g.policy=='shared_robust'].intervention.item()=='X9+X11','Shared decision');e=evaluate(d,groups,price);need(not e[e.policy=='personal_guarded'].holdout_any_loss.any(),'Guard regression');j2=j.copy();j2[0,2,116]=.2;e=evaluate(d,{1:(['P1','P2'],j2,j2)},price);need(e[e.policy=='personal_guarded'].holdout_any_loss.any(),'Must detect fresh loss');print('[PASS] Budget constraints, shared vs personalized, guard, frozen holdout loss detection')
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['freeze','evaluate'],default='freeze');p.add_argument('--dev',type=Path,default=DEV);p.add_argument('--test',type=Path,default=TEST);p.add_argument('--retrofit',type=Path,default=RET);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test();return
    m,s,cat,grid,g=load(a.dev,2030);need(s['selected_plans']==50 and len(g)==48 and sum(len(x[0]) for x in g.values())==333,'Unexpected cohort');price,cr=costs(a.retrofit);need(set(price)==set(g),'Cost coverage');inputs={str(x):sha(x) for x in [a.dev/'manifest.json',a.dev/'summary.json',a.dev/'scenario_scores.csv',a.dev/'profile_catalog.csv',a.retrofit/'candidate_routes.jsonl',Path(__file__)]};out=a.output
    if a.stage=='freeze':
        need(not out.exists(),'Output exists; preserve frozen decisions');out.mkdir(parents=True);d=decisions(g,grid,price);d.to_csv(out/'frozen_decisions.csv',index=False);pd.DataFrame(cr).to_csv(out/'candidate_costs.csv',index=False);aggregate(d).to_csv(out/'development_policy_summary.csv',index=False);write(out/'frozen_manifest.json',dict(inputs=inputs,decisions_sha256=sha(out/'frozen_decisions.csv'),rates=RATES,budgets=BUDGETS,policies=POLICIES,test_seed=2031,limitations=LIMIT));print(json.dumps(dict(decisions=len(d),groups=333,policies=POLICIES,budgets=BUDGETS,limitations=LIMIT),indent=2));return
    f=read(out/'frozen_manifest.json');need(f['inputs']==inputs and f['decisions_sha256']==sha(out/'frozen_decisions.csv'),'Frozen input changed');tm,ts,tc,tgrid,tg=load(a.test,2031);need({k:v for k,v in m.items() if k!='seed'}=={k:v for k,v in tm.items() if k!='seed'},'Holdout environment or model changed');need(grid==tgrid and cat.equals(tc) and set(g)==set(tg),'Holdout coverage changed');d=pd.read_csv(out/'frozen_decisions.csv');e=evaluate(d,tg,price);dest=out/'holdout';need(not dest.exists(),'Holdout output already exists');dest.mkdir();e.to_csv(dest/'decision_evaluation.csv',index=False);agg=aggregate(e);agg.to_csv(dest/'policy_summary.csv',index=False);write(dest/'summary.json',dict(decisions=len(e),groups=333,holdout_seed=2031,holdout_inputs={str(a.test/k):sha(a.test/k) for k in ('manifest.json','summary.json','scenario_scores.csv','profile_catalog.csv')},limitations=LIMIT));print(agg.to_string(index=False))
if __name__=='__main__':main()
