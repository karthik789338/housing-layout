"""E07a: post-hoc rule-feature audit and accessibility-preserving selection.
Run from project root. Existing partial dimensional checks only, not compliance.
Select from seed-2027 data; seed-2028 data already inspected, hence exploratory.
"""
import argparse, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "E06"))
import e06_optimization_pilot as opt

HOLD = Path('results/E06/holdout_pilot')
OUT = Path('results/E07/accessibility_pilot')
BAD = {'BELOW_REFERENCE','BELOW_REFERENCE_REQUIREMENT'}
UNKNOWN = {'UNKNOWN','NOT_EVALUATED'}
GOOD = {'MEETS_MODELED_DIMENSION','PROXY_MEETS'}
KEYS = ['layout','profile','budget_usd']
LIMITS = ('Post-hoc exploratory analysis following inspection of seed-2028 results. '
          'Only existing modeled rule-feature statuses are protected, not dimensional margins, '
          'actual installed doors, full accessibility, construction feasibility or clinical outcomes. '
          'Removed rug/flat transition count as absent raised features only. '
          'Unknown checks remain unknown. Shared policy is original development minimax decision; '
          'safeguarded personal choices use development scores and same affordable oracle. '
          'No new independent validation or calibrated noninferiority margin. Costs are illustrative; '
          'budget contexts repeat the same underlying comparisons.')
need=opt.need

def read(p): return json.loads(p.read_text())

def evidence(folder, cid, count):
    c=read(folder/'candidate.json'); need(c['candidate_id']==cid,'Candidate mismatch')
    r=pd.read_csv(folder/'rule_evidence.csv',dtype={'rule':str,'feature':str})
    need(not r.duplicated(['rule','feature']).any(),'Duplicate rule-feature key '+cid)
    need(set(r.status)<=BAD|UNKNOWN|GOOD|{'MEASURED_PROXY'},'Unexpected rule status')
    need(int(r.status.isin(BAD).sum())==count==c['accessibility']['below_reference_count'],'Shortfall count mismatch '+cid)
    need(c['accessibility']['full_compliance']=='UNKNOWN','Unexpected compliance status')
    d={(x.rule,x.feature):x.status for x in r.itertuples(index=False)}
    features={x['name'] for x in c['floor_features']}
    for feature,var,absent in [('rug_proxy','X11','removed'),('transition_strip','X10','matched')]:
        key=('303.2/303.3',feature)
        if key not in d:
            need(c['variables'][var]==absent and feature not in features,'Missing raised-feature evidence '+cid+' '+feature)
            d[key]='REMOVED_RAISED_FEATURE'
        else:
            need(feature in features and c['variables'][var]!=absent,'Inconsistent raised-feature evidence '+cid)
    return d

def losses(new,ref):
    need(set(new)==set(ref),'Unmatched rule-feature inventory')
    # Protect achieved modeled dimension checks and avoid newly failing or unknown checks.
    return sorted(k for k in ref if (new[k] in BAD and ref[k] not in BAD)
                  or (new[k] in UNKNOWN and ref[k] not in UNKNOWN)
                  or (ref[k] in GOOD|{'REMOVED_RAISED_FEATURE'} and new[k] not in GOOD|{'REMOVED_RAISED_FEATURE'}))

def audit(c,dev,test,frozen,ev):
    rows=[];trans=[];saf=[]
    for lay,g in c.groupby('layout'):
        g=g.sort_values('candidate_id').reset_index(drop=True)
        ids=g.candidate_id.to_numpy(); names=g.intervention.to_numpy(); costs=g.cost_central_usd.to_numpy(float)
        ix=pd.MultiIndex.from_product([ids,opt.PROFILES,opt.SCENARIOS],names=['candidate_id','profile','scenario'])
        def tensor(table):
            x=table[table.layout==lay].set_index(ix.names).reindex(ix).impact.to_numpy(float)
            need(np.isfinite(x).all() and ((x>=-opt.EPS)&(x<=1+opt.EPS)).all(),'Invalid impact tensor')
            return x.reshape(len(ids),7,27)
        a,b=tensor(dev),tensor(test)
        for budget,f in frozen[frozen.layout==lay].groupby('budget_usd'):
            need(set(f.profile)==set(opt.PROFILES) and len(f)==7,'Frozen profile coverage')
            allowed=np.flatnonzero(costs<=budget+opt.EPS)
            obj,reg=opt.objectives(a[allowed]); val=obj['minimax_regret']; tobj,_=opt.objectives(b[allowed]); tv=tobj['minimax_regret']
            shared=opt.choose(val.mean(axis=1),costs[allowed],ids[allowed]); j=allowed[shared]
            eligible=np.array([k for k,i in enumerate(allowed) if not losses(ev[ids[i]],ev[ids[j]])],int)
            need(shared in eligible,'Shared candidate excluded')
            for p,profile in enumerate(opt.PROFILES):
                r=f[f.profile==profile].iloc[0]; personal=opt.choose(val[:,p],costs[allowed],ids[allowed]); i=allowed[personal]
                need(names[i]==r.personalized_intervention and names[j]==r.population_intervention,'Frozen policy reproduction failed')
                need(np.isclose(costs[i],r.personalized_cost_usd,atol=1e-7,rtol=0) and np.isclose(costs[j],r.population_cost_usd,atol=1e-7,rtol=0),'Frozen cost mismatch')
                lost=losses(ev[ids[i]],ev[ids[j]]);changed=i!=j
                meta=dict(layout=lay,profile=profile,budget_usd=float(budget),population_intervention=names[j])
                delta=b[i,p]-b[j,p]
                rows.append(dict(**meta,personalized_intervention=names[i],changed=bool(changed),cost_savings_usd=float(costs[j]-costs[i]),lost_rule_features=len(lost),no_lost_rule_features=not lost,holdout_mean_impact_loss=float(delta.mean()),holdout_max_scenario_loss=float(delta.max())))
                if changed:
                    for rule,feature in sorted(ev[ids[j]]):
                        old,new=ev[ids[j]][rule,feature],ev[ids[i]][rule,feature]
                        if old!=new:trans.append(dict(**meta,personalized_intervention=names[i],rule=rule,feature=feature,population_status=old,personalized_status=new,lost_protected_check=(rule,feature) in lost))
                k=eligible[opt.choose(val[eligible,p],costs[allowed][eligible],ids[allowed][eligible])]; z=allowed[k]
                need(not losses(ev[ids[z]],ev[ids[j]]),'Safeguard failed')
                need(val[k,p]<=val[shared,p]+opt.EPS,'Shared objective unexpectedly better')
                delta=b[z,p]-b[j,p]
                saf.append(dict(**meta,personalized_intervention=names[z],changed=bool(z!=j),eligible_candidates=len(eligible),cost_savings_usd=float(costs[j]-costs[z]),personalized_cost_usd=float(costs[z]),population_cost_usd=float(costs[j]),development_regret_gain=float(val[shared,p]-val[k,p]),holdout_regret_gain=float(tv[shared,p]-tv[k,p]),holdout_mean_impact_loss=float(delta.mean()),holdout_max_scenario_loss=float(delta.max()),holdout_scenario_means_equal=bool((abs(delta)<=opt.EPS).all()),holdout_scenario_losses=int((delta>opt.EPS).sum()),lost_rule_features=0))
    return pd.DataFrame(rows),pd.DataFrame(trans,columns=KEYS+['population_intervention','personalized_intervention','rule','feature','population_status','personalized_status','lost_protected_check']),pd.DataFrame(saf)

def main(args):
    c,dev,hashes=opt.load(args.cost); h=args.holdout
    m=read(h/'frozen_manifest.json'); need(m['seed']==2028 and m['replicates']==1000,'Unexpected holdout manifest')
    # Verify frozen source files, not the very large step records (already checked in E06d).
    for p,d in m['input_sha256'].items():need(opt.sha(Path(p))==d,'Frozen source changed '+p)
    analysis=h/'analysis'; summary=read(analysis/'summary.json'); need(summary['environment_regression_checks']==len(c)*7 and summary['seed']==2028 and summary['frozen_decisions']==280,'Incomplete holdout')
    test=pd.read_csv(analysis/'holdout_scenario_scores.csv');frozen=pd.read_csv(h/'frozen_decisions.csv')
    for path in (h/'frozen_manifest.json',h/'frozen_decisions.csv',analysis/'summary.json',analysis/'holdout_scenario_scores.csv',analysis/'frozen_decision_evaluation.csv'):
        hashes[str(path)]=opt.sha(path)
    for table in (dev,test):
        need(len(table)==len(c)*189 and not table.duplicated(['candidate_id','profile','scenario']).any(),'Invalid score coverage')
        chk=table[['candidate_id','layout','intervention']].drop_duplicates().merge(c[['candidate_id','layout','intervention']],on='candidate_id',suffixes=('_a','_b'),validate='one_to_one')
        need(len(chk)==len(c) and (chk.layout_a==chk.layout_b).all() and (chk.intervention_a==chk.intervention_b).all(),'Score identity mismatch')
    need(len(frozen)==280 and not frozen.duplicated(KEYS).any(),'Frozen coverage')
    ev={}
    for row in c.itertuples(index=False):
        folder=h/'integrated'/'candidates'/row.candidate_id
        ev[row.candidate_id]=evidence(folder,row.candidate_id,row.below_reference_count)
        for name in ('candidate.json','rule_evidence.csv'):hashes[str(folder/name)]=opt.sha(folder/name)
    a,t,s=audit(c,dev,test,frozen,ev)
    need(len(a)==len(s)==280 and int(a.changed.sum())==summary['changed_decisions'],'Original comparison mismatch')
    old=pd.read_csv(analysis/'frozen_decision_evaluation.csv');check=a.merge(old,on=KEYS,suffixes=('_new','_old'),validate='one_to_one');need(len(check)==280,'Original holdout coverage')
    for col in ('personalized_intervention','population_intervention'):need((check[col+'_new']==check[col+'_old']).all(),'Original choice mismatch')
    for col in ('cost_savings_usd','mean_impact_loss'):
        x=check['cost_savings_usd_new'] if col=='cost_savings_usd' else check['holdout_mean_impact_loss'];y=check['cost_savings_usd_old'] if col=='cost_savings_usd' else check['mean_impact_loss'];need(np.allclose(x,y,atol=1e-9,rtol=0),'Original holdout result mismatch '+col)
    changed=a[a.changed]; safe=s[s.changed]
    unique=['layout','profile','personalized_intervention','population_intervention']
    by=s.groupby('budget_usd').agg(comparisons=('profile','size'),changed=('changed','sum'),mean_cost_savings_usd=('cost_savings_usd','mean'),mean_holdout_impact_loss=('holdout_mean_impact_loss','mean'),cases_with_scenario_loss=('holdout_scenario_losses',lambda q:int((q>0).sum()))).reset_index()
    report=dict(candidates=len(c),comparisons=len(a),original_changed=len(changed),original_changed_with_lost_checks=int((changed.lost_rule_features>0).sum()),original_unique_changed_with_lost_checks=len(changed[changed.lost_rule_features>0].drop_duplicates(unique)),original_changed_without_lost_checks=int((changed.lost_rule_features==0).sum()),original_mean_savings_usd=float(a.cost_savings_usd.mean()),safeguarded_changed=len(safe),safeguarded_unique_changed=len(safe.drop_duplicates(unique)),safeguarded_mean_savings_usd=float(s.cost_savings_usd.mean()),safeguarded_changed_with_scenario_losses=int((safe.holdout_scenario_losses>0).sum()),safeguarded_changed_equal_scenario_means=int(safe.holdout_scenario_means_equal.sum()),safeguarded_mean_holdout_regret_gain=float(s.holdout_regret_gain.mean()),limitations=LIMITS)
    args.output.mkdir(parents=True,exist_ok=False)
    for name,df in [('original_rule_audit',a),('rule_transitions',t),('safeguarded_decisions',s),('budget_summary',by)]:df.to_csv(args.output/(name+'.csv'),index=False)
    opt.write(args.output/'input_sha256.json',hashes);opt.write(args.output/'summary.json',report);print(json.dumps(report,indent=2))

def self_test():
    k=('303','threshold');r=('303','rug')
    assert losses({k:'BELOW_REFERENCE',r:'REMOVED_RAISED_FEATURE'},{k:'MEETS_MODELED_DIMENSION',r:'BELOW_REFERENCE'})==[k]
    assert not losses({k:'MEETS_MODELED_DIMENSION',r:'REMOVED_RAISED_FEATURE'},{k:'BELOW_REFERENCE',r:'BELOW_REFERENCE'})
    c=pd.DataFrame([dict(layout='mock',candidate_id=x,intervention=x,cost_central_usd=i*10) for i,x in enumerate(['B0','X11','X3+X11'])]);ev={'B0':{k:'BELOW_REFERENCE',r:'BELOW_REFERENCE'},'X11':{k:'BELOW_REFERENCE',r:'REMOVED_RAISED_FEATURE'},'X3+X11':{k:'MEETS_MODELED_DIMENSION',r:'REMOVED_RAISED_FEATURE'}}
    scores=[];f=[]
    for p,profile in enumerate(opt.PROFILES):
        for x in c.candidate_id:
            for sc in opt.SCENARIOS:scores.append(dict(layout='mock',candidate_id=x,profile=profile,scenario=sc,impact=0.5 if x=='B0' else (0.2 if x=='X11' and p==6 else 0.0)))
        f.append(dict(layout='mock',profile=profile,budget_usd=20,personalized_intervention='X11' if p<6 else 'X3+X11',population_intervention='X3+X11',personalized_cost_usd=10 if p<6 else 20,population_cost_usd=20))
    a,t,s=audit(c,pd.DataFrame(scores),pd.DataFrame(scores),pd.DataFrame(f),ev);assert a.changed.sum()==6 and a.lost_rule_features.sum()==6 and not s.changed.any() and len(t)==6
    with tempfile.TemporaryDirectory() as td:
        folder=Path(td);rec=dict(candidate_id='a',accessibility=dict(below_reference_count=1,full_compliance='UNKNOWN'),floor_features=[],variables={'X10':'matched','X11':'removed'});opt.write(folder/'candidate.json',rec);pd.DataFrame([dict(rule='303.2/303.3/404.2.5',feature='door',status='BELOW_REFERENCE_REQUIREMENT')]).to_csv(folder/'rule_evidence.csv',index=False);e=evidence(folder,'a',1);assert e['303.2/303.3','rug_proxy']=='REMOVED_RAISED_FEATURE'
    print('[PASS] feature-level protection, removed features, frozen choice reproduction, safeguarded selection, holdout evaluation (synthetic fixtures)')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cost',type=Path,default=opt.INPUT);p.add_argument('--holdout',type=Path,default=HOLD);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--self-test',action='store_true');a=p.parse_args();self_test() if a.self_test else main(a)
