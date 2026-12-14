"""E05b: paired finite-scenario uncertainty analysis of completed E05a.
No clinical risk or measured material properties. Run from project root.
Reads existing mechanism/recovery steps and preserves all nominal model bounds.
"""
import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('results/E05/controlled_pilot/replay')
OUT = Path('results/E05/uncertainty_pilot')
LEVELS = (.15, .30, .60)
CLASSES = ('rug', 'door_interface', 'transition_interface')
SCENARIOS = list(itertools.product(LEVELS, repeat=3))
METRICS = ('occurrence', 'severity', 'impact')
EPS = 1e-9
LIMITS = ('Finite sensitivity grid, not a probability distribution or exhaustive uncertainty bound. '
          'Each unknown surface class is assigned the same hypothetical static friction coefficient '
          'across reference and retrofit; overlapping classes use the minimum coefficient. '
          'Known hard-floor friction, nominal lateral deviations, detection, clearance adaptation '
          'and recovery capacity are retained. Unknown impact surfaces receive no attenuation credit. '
          'All values are uncalibrated modeled proxies, not fall or injury rates. '
          'Monte Carlo standard errors quantify paired simulation sampling only. '
          'No costs, new retrofit combinations, or independent clinical evidence.')

def need(ok, msg):
    if not bool(ok):
        raise ValueError(msg)

def close(a,b,msg):
    need(np.allclose(a,b,rtol=1e-8,atol=1e-8,equal_nan=False),msg)

def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d): p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def bools(s):
    x=s.astype(str).str.lower()
    need(x.isin(['true','false','0','1']).all(),'Invalid Boolean')
    return x.isin(['true','1']).to_numpy()

def scenario_name(q): return 'rug_%02d_door_%02d_transition_%02d'%tuple(round(100*x) for x in q)

def arrays(m,r,n,params):
    keys=['replicate','step_index']
    m=m.sort_values(keys).reset_index(drop=True); r=r.sort_values(keys).reset_index(drop=True)
    need(len(m)==len(r)>0,'Mechanism/recovery length mismatch')
    need(m[keys].equals(r[keys]),'Step IDs mismatch')
    rid=m.replicate.to_numpy(int); k=m.step_index.to_numpy(int)
    need(np.array_equal(m.replicate,rid) and np.array_equal(m.step_index,k),'Noninteger IDs')
    need(((rid>=0)&(rid<n)).all() and np.array_equal(m.groupby('replicate').cumcount(),k),'Invalid step ordering')
    need((np.bincount(rid,minlength=n)>0).all(),'Missing replicate')
    close(m.end_m,r.end_m,'Route contact mismatch');close(m.end_time_s,r.end_time_s,'Step time mismatch')
    names=m.surface.astype(str).to_numpy();need(np.array_equal(names,r.surface.astype(str)),'Surface mismatch')
    unknown=bools(m.friction_unresolved);need(np.array_equal(unknown,bools(r.friction_unresolved)),'Friction status mismatch')
    hard=names=='hard_floor';need(np.array_equal(~hard,unknown),'Surface and friction status mismatch')
    tags=[set(x.split('+')) if x!='hard_floor' else set() for x in names]
    need(all(t.issubset(CLASSES) for t in tags),'Unknown surface class; review before assigning')
    membership=np.array([[c in t for c in CLASSES] for t in tags],dtype=bool)
    demand=m.friction_demand.to_numpy(float);avail=m.available_mu.to_numpy(float)
    known=np.where(hard,np.maximum(0.,demand-avail),0.)
    need(np.isfinite(demand).all() and (demand>=0).all() and np.isfinite(avail[hard]).all() and (avail[hard]>=0).all(),'Invalid friction')
    close(known,r.slip_deficit_lower,'Known friction replay mismatch')
    close(np.where(unknown,demand,known),r.slip_deficit_upper,'Unknown friction bound mismatch')
    cap=r.capacity.to_numpy(float);edge=m.max_clearance_deficit_mm.to_numpy(float);lat=r.lateral_deficit_m.to_numpy(float)
    need(np.isfinite(np.column_stack([cap,edge,lat])).all() and (cap>0).all() and (edge>=0).all() and (lat>=0).all(),'Invalid physical proxies')
    fs=float(params['friction_scale']);ts=float(params['edge_scale_mm']);ls=float(params['lateral_scale_m'])
    need(min(fs,ts,ls)>0,'Invalid normalizers')
    other=np.maximum(edge/ts,lat/ls)
    lo=np.maximum(0.,np.maximum(known/fs,other)-cap)
    hi=np.maximum(0.,np.maximum(np.where(unknown,demand,known)/fs,other)-cap)
    close(lo,r.excess_lower,'Nominal lower replay mismatch');close(hi,r.excess_upper,'Nominal upper replay mismatch')
    return dict(rid=rid,k=k,hard=hard,unknown=unknown,membership=membership,demand=demand,known=known,cap=cap,other=other,fs=fs,lo=lo,hi=hi,n=n)

def evaluate(a,q,alpha):
    # Minimum coefficient for coincident unresolved contact classes is a sensitivity assumption.
    mu=np.min(np.where(a['membership'],np.array(q)[None,:],np.inf),axis=1)
    slip=np.where(a['unknown'],np.maximum(0.,a['demand']-mu),a['known'])
    excess=np.maximum(0.,np.maximum(slip/a['fs'],a['other'])-a['cap'])
    need(((excess>=a['lo']-1e-8)&(excess<=a['hi']+1e-8)).all(),'Scenario escapes original step bounds')
    rid=a['rid']; n=a['n']; mask=excess>0
    # The first selected step in each sorted journey is the hypothetical unit-force event.
    first=np.full(n,len(rid),dtype=int);idx=np.flatnonzero(mask)
    np.minimum.at(first,rid[idx],idx)
    occurrence=first<len(rid);impact=np.zeros(n)
    impact[occurrence]=np.where(a['hard'][first[occurrence]],1-alpha,1.)
    severity=np.bincount(rid,weights=excess,minlength=n)
    return np.column_stack([occurrence.astype(float),severity,impact])

def pair_means(base,trial):
    d=base-trial
    return d.mean(axis=0),d.std(axis=0,ddof=1)/np.sqrt(len(d)) if len(d)>1 else np.zeros(3)

def relation(lo,hi):
    if lo>EPS:return 'STRICT_IMPROVEMENT_ALL_GRID'
    if hi< -EPS:return 'STRICT_WORSENING_ALL_GRID'
    if lo>=-EPS and hi<=EPS:return 'TIED_ALL_GRID'
    if lo>=-EPS:return 'NONWORSE_ALL_GRID'
    if hi<=EPS:return 'NONBETTER_ALL_GRID'
    return 'SIGN_REVERSAL_ACROSS_GRID'

def verify_hash(p,manifest):
    expected=manifest.get(str(p));need(expected is not None,f'Missing provenance for {p}')
    need(sha(p)==expected,f'Input hash mismatch: {p}')
    return expected

def self_test():
    m=pd.DataFrame(dict(replicate=[0,0,1,1,2,2],step_index=[0,1]*3,end_m=[.5,1.]*3,end_time_s=[.5,1.]*3,
      surface=['rug','hard_floor','door_interface+transition_interface','hard_floor','hard_floor','hard_floor'],
      friction_unresolved=[True,False,True,False,False,False],friction_demand=[.3,.4,.3,.4,.1,.1],
      available_mu=[np.nan,.1,np.nan,.1,.3,.3],max_clearance_deficit_mm=[0.]*6))
    r=m[['replicate','step_index','end_m','end_time_s','surface','friction_unresolved']].copy()
    r['capacity']=1.;r['lateral_deficit_m']=0.;r['slip_deficit_lower']=[0,.3,0,.3,0,0];r['slip_deficit_upper']=[.3,.3,.3,.3,0,0]
    for b in ['lower','upper']:r['excess_'+b]=np.maximum(0.,r['slip_deficit_'+b]/.1-1.)
    a=arrays(m,r,3,dict(friction_scale=.1,edge_scale_mm=10.,lateral_scale_m=.05))
    low=evaluate(a,(.15,.15,.60),.35);high=evaluate(a,(.60,.60,.60),.35)
    close(low[:,2],[1,1,0],'Unknown first contact / overlap')
    close(high[:,2],[.65,.65,0],'Later hard-floor first contact')
    close(low[:,0],high[:,0],'Occurrence test')
    standard=evaluate(a,(.60,.60,.60),0.);close(high[:,:2],standard[:,:2],'Underlayment invariance')
    need((high[:,2]<=standard[:,2]).all(),'Attenuation monotonicity')
    need(relation(-.1,.2)=='SIGN_REVERSAL_ACROSS_GRID' and relation(0,.2)=='NONWORSE_ALL_GRID','Relation test')
    d,se=pair_means(standard,high);close(d,[0,0,.7/3],'Paired difference')
    need(len({scenario_name(q) for q in SCENARIOS})==27,'Grid uniqueness')
    print('[PASS] step alignment, nominal replay, first-event selection, overlap handling, original bounds, paired differences, X12 invariance, 27 scenarios')

def run(root,out,layout):
    need(not out.exists() or not any(out.iterdir()),'Use a new or empty output directory')
    sm=read(root/'summary.json');recs=read(root/'recovery'/'summary.json');imp=read(root/'impact'/'summary.json')
    mech=read(root/'mechanisms'/'summary.json');params=read(root/'recovery'/'recovery_parameters.json')['parameters']
    need(sm['seed']==recs['seed']==imp['seed']==mech['seed'],'Seed mismatch')
    need(all(x['status']=={'PASS':sm['pairs']} for x in [recs,imp,mech]),'Source pipeline not fully verified')
    key=['candidate_id','profile','layout','label']
    recpath=root/'recovery'/'recovery_summary.csv';imppath=root/'impact'/'impact_summary.csv'
    hashes={str(recpath):verify_hash(recpath,imp['input_sha256']),str(imppath):sha(imppath)}
    rec=pd.read_csv(recpath);impact=pd.read_csv(imppath)
    fields=['mean_sum_excess_lower','mean_sum_excess_upper']
    table=impact.merge(rec[key+fields],on=key,validate='one_to_one')
    need(len(table)==sm['pairs'] and (table.status=='PASS').all() and table.journeys.sum()==sm['journeys'],'Input totals mismatch')
    need(table.steps.sum()==imp['steps'],'Step totals mismatch')
    if layout:table=table[table.layout.str.startswith('layout_'+layout+'_')]
    need(not table.empty,'No selected layout')
    table['intervention']=table.label.map(lambda x:'B0' if x=='reference_scenario' else x.removeprefix('only_'))
    need(table.intervention.isin(['B0']+['X'+str(i) for i in range(1,13)]).all(),'Unexpected candidate label')
    need(not table.duplicated(['layout','profile','intervention']).any(),'Duplicate design')
    out.mkdir(parents=True,exist_ok=True)
    scores=[];comparisons=[];rankings=[];checks=0
    for (lay,profile),g in table.groupby(['layout','profile'],sort=True):
        need(len(g[g.intervention=='B0'])==1,'Missing reference');n=int(g.journeys.iloc[0]);need((g.journeys==n).all(),'Unpaired journey counts')
        data={};ids={}
        for row in g.itertuples(index=False):
            ident=f'{row.candidate_id}_{row.profile}'
            mp=root/'mechanisms'/'steps'/f'{ident}.csv.gz';rp=root/'recovery'/'steps'/f'{ident}.csv.gz'
            hashes[str(mp)]=verify_hash(mp,recs['input_sha256']);hashes[str(rp)]=verify_hash(rp,imp['input_sha256'])
            a=arrays(pd.read_csv(mp),pd.read_csv(rp),n,params)
            need(len(a['rid'])==row.steps,'Step total mismatch')
            alpha=float(row.hard_floor_attenuation);need(0<=alpha<=1,'Invalid attenuation')
            v=np.stack([evaluate(a,q,alpha) for q in SCENARIOS]);means=v.mean(axis=1)
            lo=np.array([row.any_exceedance_lower,row.mean_sum_excess_lower,row.mean_unit_impact_proxy_lower])
            hi=np.array([row.any_exceedance_upper,row.mean_sum_excess_upper,row.mean_unit_impact_proxy_upper])
            need(((means>=lo-1e-8)&(means<=hi+1e-8)).all(),'Scenario mean escapes original model bounds')
            name=row.intervention;data[name]=v;ids[name]=row.candidate_id
            for q,avg in zip(SCENARIOS,means):scores.append(dict(layout=lay,profile=profile,intervention=name,candidate_id=row.candidate_id,scenario=scenario_name(q),**dict(zip(METRICS,avg))))
        base=data['B0'];need('X12' in data,'Missing attenuation control')
        close(base[:,:,:2],data['X12'][:,:,:2],'X12 changed occurrence/severity');need((data['X12'][:,:,2]<=base[:,:,2]+EPS).all(),'X12 worsened impact');checks+=1
        for name,v in data.items():
            if name=='B0':continue
            for j,q in enumerate(SCENARIOS):
                delta,se=pair_means(base[j],v[j]);comparisons.append(dict(layout=lay,profile=profile,intervention=name,candidate_id=ids[name],scenario=scenario_name(q),**{'delta_'+k:float(x) for k,x in zip(METRICS,delta)},**{'mc_se_'+k:float(x) for k,x in zip(METRICS,se)}))
        # Include doing nothing and preserve ties. Equal weighting is not a probability model.
        for j,q in enumerate(SCENARIOS):
            vals={k:float(v[j,:,2].mean()) for k,v in data.items()};best=min(vals.values())
            winners=sorted(k for k,v in vals.items() if v<=best+EPS)
            for k,v in vals.items():rankings.append(dict(layout=lay,profile=profile,scenario=scenario_name(q),intervention=k,impact=v,best_impact=best,regret=v-best,is_best=k in winners,unique_best=len(winners)==1 and k in winners))
        print(lay,profile,'PASS',flush=True)
    s=pd.DataFrame(scores);c=pd.DataFrame(comparisons);r=pd.DataFrame(rankings)
    envelope=[]
    for keys,g in c.groupby(['layout','profile','intervention']):
        entry=dict(zip(['layout','profile','intervention'],keys));need(len(g)==27,'Incomplete grid')
        for metric in METRICS:
            vals=g['delta_'+metric];lo=float(vals.min());hi=float(vals.max())
            entry.update({metric+'_min':lo,metric+'_max':hi,metric+'_relation':relation(lo,hi),metric+'_positive_scenarios':int((vals>EPS).sum())})
        envelope.append(entry)
    env=pd.DataFrame(envelope)
    decisions=r.groupby(['layout','profile','intervention']).agg(best_scenarios=('is_best','sum'),unique_best_scenarios=('unique_best','sum'),max_regret=('regret','max'),mean_impact_over_grid=('impact','mean')).reset_index()
    # Strict preference reversal: for a common pair of interventions, different profiles have opposite strict orderings under same scenario.
    reversals=[]
    for (lay,scenario),g in r.groupby(['layout','scenario']):
        p=g.pivot(index='profile',columns='intervention',values='impact')
        for x,y in itertools.combinations(p.columns,2):
            d=p[x]-p[y];px=d[d<-EPS].index.tolist();py=d[d>EPS].index.tolist()
            if px and py:reversals.append(dict(layout=lay,scenario=scenario,intervention_a=x,intervention_b=y,profiles_prefer_a=';'.join(px),profiles_prefer_b=';'.join(py)))
    s.to_csv(out/'scenario_scores.csv',index=False);c.to_csv(out/'paired_comparisons.csv',index=False);env.to_csv(out/'scenario_envelopes.csv',index=False)
    r.to_csv(out/'scenario_rankings.csv',index=False);decisions.to_csv(out/'decision_stability.csv',index=False)
    pd.DataFrame(reversals,columns=['layout','scenario','intervention_a','intervention_b','profiles_prefer_a','profiles_prefer_b']).to_csv(out/'preference_reversals.csv',index=False)
    report=dict(pairs=len(table),journeys_reused=int(table.journeys.sum()),steps_reused=int(table.steps.sum()),grid_scenarios=27,score_rows=len(s),comparison_rows=len(c),intervention_pairs=len(env),x12_invariance_checks=checks,impact_relations=dict(Counter(env.impact_relation)),reversal_rows=len(reversals),limitations=LIMITS)
    dump(out/'summary.json',report);dump(out/'input_sha256.json',hashes);dump(out/'scenario_parameters.json',dict(levels=LEVELS,classes=CLASSES,scenarios={scenario_name(q):dict(zip(CLASSES,q)) for q in SCENARIOS},limitations=LIMITS));print(json.dumps(report,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=ROOT);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--layout',choices=list('ABCD'));p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test();return
    run(a.input,a.output,a.layout)
if __name__=='__main__':main()
