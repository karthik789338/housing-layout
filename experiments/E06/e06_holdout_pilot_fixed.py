"""E06 fresh-seed evaluation of frozen primary decisions; run from project root.
No selection on evaluation data. Same synthetic layouts and assumed parameters.
"""
import argparse, json, sys, subprocess, tempfile, shutil
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta
import e06_optimization_pilot as opt
sys.path.insert(0,str(Path('experiments/E05').resolve()))
import e05_uncertainty_pilot as unc
sys.path.insert(0,str(Path('experiments/E02').resolve()))
import e02_gait_pilot as gait
from shapely.geometry import shape

ROOTS=[Path('results/E05/controlled_pilot'),Path('results/E05/interaction_pilot')]
DIAG=Path('results/E06/diagnostic_pilot')
OUT=Path('results/E06/holdout_pilot')
LIMITS=('Fresh Monte Carlo realizations of the same synthetic simulator, not independent homes or humans. '
        'Frozen central-cost minimax-regret decisions; no test-set reselection. Test oracle for regret only. '
        'The simultaneous one-sided bounds use Clopper-Pearson on positive episode-level impact differences; '
        'since impact loss is bounded by one, these conservatively bound expected signed loss. '
        'Family comprises unique changed profile-layout-decision-pair/scenario tests in this run, not repeated budgets. '
        'No clinical equivalence, validated cost, full compliance or external generalization.')
need=opt.need
PARAMETERS=('routes/occupant_profiles.json','visibility/visibility_parameters.json','mechanisms/mechanism_parameters.json','recovery/recovery_parameters.json','impact/impact_parameters.json')

def freeze(out,layout,seed,n):
    c,s,hashes=opt.load(opt.INPUT,layout)
    diag=unc.read(DIAG/'summary.json'); need(diag['primary_contexts']==40 and diag['primary_comparisons']==280,'Unexpected diagnostic design')
    for path,digest in unc.read(DIAG/'input_sha256.json').items():
        need(opt.sha(Path(path))==digest,'Diagnostic source changed: '+path)
    p=DIAG/'decision_diagnostics.csv';r=pd.read_csv(p)
    r=r[(r.metric=='impact')&(r.rule=='minimax_regret')&(r.cost_level=='central')&r.layout.isin(c.layout)].copy()
    need(len(r)==c.layout.nunique()*70 and not r.duplicated(['layout','profile','budget_usd']).any(),'Frozen decision coverage')
    # Cross-check every frozen choice against original E06b output, including costs.
    oldpath=opt.OUT/'personalization_comparisons.csv';old=pd.read_csv(oldpath)
    old=old[(old.screen=='all_modeled')&(old.cost_level=='central')&(old.rule=='minimax_regret')&old.layout.isin(c.layout)]
    keys=['layout','profile','budget_usd'];a=r.merge(old,on=keys,suffixes=('_d','_o'),validate='one_to_one')
    need(len(a)==len(r)==len(old),'Original decision coverage')
    for k in ('personalized_intervention','population_intervention'):
        need((a[k+'_d']==a[k+'_o']).all(),'Frozen decision mismatch '+k)
    for k in ('personalized_cost_usd','population_cost_usd'):
        need(np.allclose(a[k+'_d'],a[k+'_o'],atol=opt.EPS,rtol=0),'Frozen cost mismatch')
    # Verify original optimization and all integrated geometry/optical inputs against saved provenance.
    hashes.update({str(p):opt.sha(p),str(oldpath):opt.sha(oldpath)})
    tables=[];sources={};development_seeds=set()
    for root in ROOTS:
        replay=root/'replay';sm=unc.read(replay/'summary.json');development_seeds.add(sm['seed'])
        routes=unc.read(replay/'routes'/'summary.json')['input_sha256'];src=root/'integrated';tablepath=src/'integrated_candidates.csv'
        hashes[str(tablepath)]=unc.verify_hash(tablepath,routes)
        feature=Path('results/E01/fixture_pilot/candidate_features.jsonl');hashes[str(feature)]=unc.verify_hash(feature,routes)
        for rel in PARAMETERS:
            q=replay/rel;hashes[str(q)]=opt.sha(q)
        tab=pd.read_csv(tablepath);tab=tab[tab.candidate_id.isin(c.candidate_id)].copy();tables.append(tab)
        for cid in tab.candidate_id:
            folder=src/'candidates'/cid;need(cid not in sources,'Duplicate candidate')
            sources[cid]=folder
            for name in ('candidate.json','route_illuminance.csv','installed.oct','dark.oct'):
                q=folder/name; hashes[str(q)]=unc.verify_hash(q,routes) if str(q) in routes else opt.sha(q)
                if name in ('candidate.json','route_illuminance.csv'):need(str(q) in routes,'Missing geometry provenance')
    need(development_seeds=={2027} and seed not in {2026,2027},'Use a fresh seed')
    t=pd.concat(tables,ignore_index=True);need(t.candidate_id.is_unique and set(t.candidate_id)==set(c.candidate_id),'Candidate set changed')
    check=t[['candidate_id','layout','intervention']].merge(c[['candidate_id','layout','intervention']],on='candidate_id',suffixes=('_g','_c'),validate='one_to_one')
    need((check.layout_g==check.layout_c).all() and (check.intervention_g==check.intervention_c).all(),'Candidate labels differ')
    out.mkdir(parents=True,exist_ok=False);dest=out/'integrated';(dest/'candidates').mkdir(parents=True)
    for cid,folder in sources.items(): (dest/'candidates'/cid).symlink_to(folder.resolve(),target_is_directory=True)
    t.to_csv(dest/'integrated_candidates.csv',index=False);c.to_csv(out/'frozen_costs.csv',index=False);r.to_csv(out/'frozen_decisions.csv',index=False)
    # Freeze exact input table and decisions before evaluation.
    for q in (dest/'integrated_candidates.csv',out/'frozen_costs.csv',out/'frozen_decisions.csv'):hashes[str(q)]=opt.sha(q)
    opt.write(out/'frozen_manifest.json',dict(seed=seed,replicates=n,layout=layout,candidates=len(c),decisions=len(r),input_sha256=hashes,limitations=LIMITS))

def verify_frozen(out):
    m=unc.read(out/'frozen_manifest.json')
    for p,d in m['input_sha256'].items():need(opt.sha(Path(p))==d,'Frozen input changed: '+p)
    return m

def frozen_route_env(record, profile, light_table):
    """Build the existing gait model inputs from saved, verified route artifacts."""
    line=shape(record['route']);free=shape(record['free']);L=line.length
    need(record['units']=='m' and record['schema_version']==1 and record['route_status'] in ('RETAINED','REPLANNED'),'Invalid frozen route schema')
    radius=float(profile['radius_m']);clearance=line.distance(free.boundary)
    need(line.geom_type=='LineString' and line.is_valid and free.is_valid and free.covers(line) and L>0,'Invalid frozen route geometry')
    need(abs(L-record['route_length_m'])<=gait.EPS and abs(clearance-record['clearance_m'])<=gait.EPS and clearance+gait.EPS>=radius and abs(record['radius_m']-radius)<=gait.EPS,'Frozen route dimensions mismatch')
    ends,known=gait.validate_partition(record['surface_segments'],L)
    d=light_table.distance_m.to_numpy(float);lux=light_table.active_lux.to_numpy(float)
    need(len(d)>=2 and np.isfinite(d).all() and np.isfinite(lux).all() and (lux>=0).all() and abs(d[0])<=gait.EPS and abs(d[-1]-L)<=gait.EPS and (np.diff(d)>0).all(),'Invalid frozen light profile')
    xy=np.array([line.interpolate(float(v)).coords[0] for v in d])
    need(np.allclose(xy,light_table[['x_m','y_m']].to_numpy(float),atol=gait.EPS,rtol=0),'Frozen lighting/path mismatch')
    delay=float(record['lighting']['activation_delay_s']);mu=float(record['material']['hard_floor_static_mu'])
    need(np.isfinite(delay) and delay>=0 and np.isfinite(mu) and mu>0,'Invalid frozen material or activation')
    return dict(L=L,clearance=clearance,ends=ends,known=known,d=d,lux=lux,delay=delay,mu=mu)

def replay_frozen_routes(out, dest, manifest):
    """Copy the precise development environment; regenerate only gait draws.
    Original E03 provenance authenticates each development route and light profile.
    No Radiance calls and no change to the original physics or random sampling.
    """
    c=pd.read_csv(out/'frozen_costs.csv');seed=manifest['seed'];n=manifest['replicates'];expected=len(c)*7
    need(seed not in (2026,2027),'Fresh seed required')
    rows=[];sens=[];hashes={};copied={};zcache={};seen=set();profile_registry=None
    dest.mkdir(parents=True,exist_ok=False);(dest/'routes').mkdir();(dest/'episodes').mkdir()
    for root in ROOTS:
        old=root/'replay';rr=old/'routes';vs=old/'visibility'/'summary.json'
        hashes[str(vs)]=unc.verify_hash(vs,unc.read(old/'mechanisms'/'summary.json')['input_sha256'])
        report=unc.read(vs);need(report['seed']==2027 and report.get('failed_controls',0)==0 and set(report['status'])=={'PASS'},'Development visibility not verified')
        provenance=report['input_sha256']
        for q in (rr/'route_summary.csv',rr/'summary.json',rr/'occupant_profiles.json'):
            hashes[str(q)]=unc.verify_hash(q,provenance)
        old_summary=unc.read(rr/'summary.json');need(old_summary['seed']==2027,'Unexpected development route seed')
        registry=unc.read(rr/'occupant_profiles.json');need(registry['profiles']==gait.PROFILES,'Occupant profile implementation changed')
        if profile_registry is None:profile_registry=registry;shutil.copyfile(rr/'occupant_profiles.json',dest/'occupant_profiles.json')
        else:need(profile_registry==registry,'Development profile registries differ')
        tab=pd.read_csv(rr/'route_summary.csv');tab=tab[tab.candidate_id.isin(c.candidate_id)]
        need(not tab.duplicated(['candidate_id','profile']).any(),'Duplicate development pair')
        for row in tab.to_dict('records'):
            cid=row['candidate_id'];pid=row['profile'];ident=cid+'_'+pid;lay=row['layout']
            need(ident not in seen and pid in gait.PROFILES and row['status'] in ('RETAINED','REPLANNED'),'Invalid development pair');seen.add(ident)
            folder=rr/'routes'/ident;rp=folder/'route.json';lp=folder/'route_illuminance.csv'
            for q in (rp,lp):hashes[str(q)]=unc.verify_hash(q,provenance)
            record=unc.read(rp);p=registry['profiles'][pid]
            need(record['candidate_id']==cid and record['profile']==pid and record['layout']==lay and record['label']==row['label'] and record['route_status']==row['status'],'Frozen route identity mismatch')
            source=root/'integrated'/'candidates'/cid/'candidate.json'
            need(record['source_candidate_sha256']==opt.sha(source)==manifest['input_sha256'].get(str(source)),'Frozen source candidate changed')
            env=frozen_route_env(record,p,pd.read_csv(lp));need(abs(env['L']-row['route_length_m'])<=gait.EPS,'Frozen route summary mismatch')
            if lay not in zcache:zcache[lay]=gait.draws(seed,lay,n,256)
            z=zcache[lay];episode=gait.simulate(env,p,z);stats=gait.summarize(episode)
            # Preserve static columns from verified E02 summary, replace every stochastic metric.
            need(set(stats).issubset(row),'Development gait summary schema changed')
            row.update(stats);rows.append(row)
            target=dest/'routes'/ident;target.mkdir()
            for q in (rp,lp):
                target_file=target/q.name;shutil.copyfile(q,target_file)
                copied[str(target_file)]=opt.sha(target_file);need(copied[str(target_file)]==hashes[str(q)],'Frozen environment copy mismatch')
            episode.to_csv(dest/'episodes'/f'{ident}.csv',index=False)
            meta={k:v for k,v in row.items() if k not in stats and k!='status'}
            prev=None
            for mu in (.15,.30,.60):
                ss=gait.summarize(gait.simulate(env,p,z,mu));negative=ss['negative_margin_contacts']
                need(prev is None or negative<=prev,'Friction monotonicity failure');prev=negative
                sens.append(dict(**meta,route_status=row['status'],test_mu=mu,**ss))
            print(ident,'FROZEN_ENVIRONMENT',flush=True)
    need(seen=={cid+'_'+p for cid in c.candidate_id for p in opt.PROFILES} and len(rows)==expected,'Frozen route coverage mismatch')
    df=pd.DataFrame(rows);df.to_csv(dest/'route_summary.csv',index=False)
    pd.DataFrame(sens).to_csv(dest/'friction_sensitivity.csv',index=False)
    pd.DataFrame(columns=['candidate_id','profile','error']).to_csv(dest/'errors.csv',index=False)
    opt.write(dest/'frozen_environment_sha256.json',dict(development_inputs=hashes,copied_environment=copied))
    summary=dict(candidates=len(c),requested_pairs=expected,status=dict(Counter(df.status)),replicates_per_feasible_pair=n,simulated_journeys=expected*n,seed=seed,grid_step_m=.05,friction_sensitivity_rows=len(sens),input_sha256=hashes,environment_mode='EXACT_DEVELOPMENT_ROUTE_AND_ILLUMINATION_REUSE',limitations='Fixed development path, material and optical profile; fresh gait draws only. No new route search or Radiance tracing. No clinical validation.')
    opt.write(dest/'summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='input_sha256'},indent=2))

def replay(out):
    m=verify_frozen(out);seed=m['seed'];n=m['replicates'];expected=m['candidates']*7
    d=out/'replay';d.mkdir(exist_ok=False);routes=d/'routes';vis=d/'visibility';mech=d/'mechanisms';rec=d/'recovery';impact=d/'impact';commands=[]
    opts=['--replicates',n,'--seed',seed]
    def stage(path,args,output,route=False):
        cmd=[sys.executable,str(Path('experiments')/path)]+list(map(str,args));commands.append(cmd);opt.write(d/'commands.json',commands)
        print('RUN',path,flush=True);subprocess.run(cmd,check=True);r=unc.read(output/'summary.json')
        need(r['requested_pairs']==expected and r['seed']==seed,'Replay coverage/seed mismatch')
        if route:need(sum(r['status'].get(k,0) for k in ('RETAINED','REPLANNED'))==expected,'Unresolved route')
        else:need(r['status']=={'PASS':expected} and r.get('failed_controls',0)==0,'Stage failed')
        need(r['simulated_journeys' if route else 'journeys']==expected*n,'Journey mismatch')
    print('RUN frozen E02 route and lighting replay',flush=True)
    replay_frozen_routes(out,routes,m)
    stage('E03/e03_visibility_pilot.py',['--input',routes,'--output',vis,*opts],vis)
    stage('E04/e04_mechanism_pilot.py',['--route-input',routes,'--visibility-input',vis,'--output',mech,*opts],mech)
    stage('E04/e04_recovery_pilot.py',['--input',mech,'--route-input',routes,'--output',rec,'--seed',seed],rec)
    stage('E04/e04_impact_pilot.py',['--input',rec,'--route-input',routes,'--output',impact],impact)
    verify_environment(out)
    opt.write(d/'summary.json',dict(pairs=expected,journeys=expected*n,replicates=n,seed=seed,environment_mode='EXACT_DEVELOPMENT_ROUTE_AND_ILLUMINATION_REUSE'))

def verify_environment(out):
    # Model definitions and actual paths must be invariant across simulation seeds.
    d=out/'replay';c=pd.read_csv(out/'frozen_costs.csv');count=0
    for root in ROOTS:
        old=root/'replay'
        for rel in PARAMETERS:
            need(unc.read(old/rel)==unc.read(d/rel),'Model parameters changed: '+rel)
        orig=pd.read_csv(root/'integrated'/'integrated_candidates.csv')
        for cid in orig[orig.candidate_id.isin(c.candidate_id)].candidate_id:
            for profile in opt.PROFILES:
                ident=cid+'_'+profile
                a=old/'routes'/'routes'/ident;b=d/'routes'/'routes'/ident
                # Exact byte equality is required, including lighting metadata and all samples.
                for name in ('route.json','route_illuminance.csv'):
                    need(opt.sha(a/name)==opt.sha(b/name),'Frozen environment changed: '+ident+' '+name)
                count+=1
    need(count==len(c)*7,'Environment regression coverage mismatch')
    return count

def upper_positive(k,n,alpha):
    # For D = personal - shared in [-1,1], E[D] <= P(D>0).
    return 1.0 if k==n else float(beta.ppf(1-alpha,k+1,n-k))

def evaluate(c,r,values):
    # values[(layout,profile)][intervention] = array [27,n,3], columns occurrence/severity/impact.
    changed=r[r.personalized_intervention!=r.population_intervention]
    pairkeys=['layout','profile','personalized_intervention','population_intervention']
    unique=changed[pairkeys].drop_duplicates();family=len(unique)*27;alpha=.05/max(1,family)
    pairs=[];rows=[];scenario_rows=[];cache={}
    for row in r.itertuples(index=False):
        key=(row.layout,row.profile,row.personalized_intervention,row.population_intervention)
        data=values[key[:2]];p=data[key[2]][:,:,2];b=data[key[3]][:,:,2];n=p.shape[1]
        d=p-b;means=d.mean(axis=1);changed_flag=key[2]!=key[3]
        if key not in cache:
            k=(d>opt.EPS).sum(axis=1);negative=(d<-opt.EPS).sum(axis=1)
            # No tolerance in confidence event: mathematical bound uses D>0 exactly.
            upper=np.array([upper_positive(int(x),n,alpha) for x in (d>0).sum(axis=1)]) if changed_flag else np.zeros(27)
            cache[key]=(k,negative,upper)
            if changed_flag:
                for j,sc in enumerate(opt.SCENARIOS):
                    scenario_rows.append(dict(zip(pairkeys,key),scenario=sc,replicates=n,mean_impact_loss=float(means[j]),mc_se=float(d[j].std(ddof=1)/np.sqrt(n)),positive_episode_losses=int(k[j]),negative_episode_losses=int(negative[j]),upper_expected_loss_95_familywise=float(upper[j])))
                pairs.append(dict(zip(pairkeys,key),max_mean_impact_loss=float(means.max()),mean_impact_loss=float(means.mean()),all_scenario_means_equal=bool(np.all(np.abs(means)<=opt.EPS)),all_episode_impacts_equal=bool(np.all(np.abs(d)<=opt.EPS)),any_scenario_mean_loss=bool((means>opt.EPS).any()),max_upper_expected_loss_95_familywise=float(upper.max())))
        k,negative,upper=cache[key]
        affordable=c[(c.layout==row.layout)&(c.cost_central_usd<=row.budget_usd+opt.EPS)]
        need(key[2] in set(affordable.intervention) and key[3] in set(affordable.intervention),'Frozen decision not affordable')
        # Oracle estimated on holdout, only for regret evaluation; no policy is changed.
        oracle=np.stack([data[x][:,:,2].mean(axis=1) for x in affordable.intervention]).min(axis=0)
        pr=float((p.mean(axis=1)-oracle).max());br=float((b.mean(axis=1)-oracle).max())
        pp=affordable.set_index('intervention');pc=float(pp.loc[key[2],'cost_central_usd']);bc=float(pp.loc[key[3],'cost_central_usd'])
        rows.append(dict(zip(pairkeys,key),budget_usd=row.budget_usd,different_selection=changed_flag,cost_savings_usd=bc-pc,personalized_cost_usd=pc,population_cost_usd=bc,personalized_below_reference_count=int(pp.loc[key[2],'below_reference_count']),population_below_reference_count=int(pp.loc[key[3],'below_reference_count']),holdout_personalized_max_regret=pr,holdout_population_max_regret=br,holdout_regret_gain=br-pr,mean_impact_loss=float(means.mean()),max_scenario_mean_loss=float(means.max()),scenario_mean_losses=int((means>opt.EPS).sum()),scenario_mean_wins=int((means<-opt.EPS).sum()),all_scenario_means_equal=bool(np.all(np.abs(means)<=opt.EPS)),all_episode_impacts_equal=bool(np.all(np.abs(d)<=opt.EPS)),max_upper_expected_loss_95_familywise=float(upper.max())))
    return pd.DataFrame(rows),pd.DataFrame(pairs),pd.DataFrame(scenario_rows),family

def analyze(out):
    m=verify_frozen(out);d=out/'replay';sm=unc.read(d/'summary.json');n=m['replicates'];expected=m['candidates']*7
    need(sm['seed']==m['seed'] and sm['pairs']==expected and sm['journeys']==expected*n,'Invalid evaluation replay')
    need(unc.read(d/'routes'/'summary.json').get('environment_mode')=='EXACT_DEVELOPMENT_ROUTE_AND_ILLUMINATION_REUSE','Use corrected frozen-environment replay')
    environment_checks=verify_environment(out)
    rec=unc.read(d/'recovery'/'summary.json');imp=unc.read(d/'impact'/'summary.json');mech=unc.read(d/'mechanisms'/'summary.json')
    for s in (rec,imp,mech):need(s['status']=={'PASS':expected} and s['seed']==m['seed'],'Replay stage not verified')
    params=unc.read(d/'recovery'/'recovery_parameters.json')['parameters'];rp=d/'recovery'/'recovery_summary.csv';unc.verify_hash(rp,imp['input_sha256'])
    keys=['candidate_id','profile','layout','label'];fields=['mean_sum_excess_lower','mean_sum_excess_upper'];table=pd.read_csv(d/'impact'/'impact_summary.csv').merge(pd.read_csv(rp)[keys+fields],on=keys,validate='one_to_one')
    need(len(table)==expected and table.journeys.sum()==expected*n and table.steps.sum()==imp['steps'],'Replay totals')
    c=pd.read_csv(out/'frozen_costs.csv');r=pd.read_csv(out/'frozen_decisions.csv');table=table.merge(c[['candidate_id','intervention']],on='candidate_id',validate='many_to_one')
    need(len(table)==expected and not table.duplicated(['layout','profile','intervention']).any(),'Score table coverage')
    hashes={};values={};scores=[]
    for (lay,profile),g in table.groupby(['layout','profile']):
        group={}
        for row in g.itertuples(index=False):
            ident=row.candidate_id+'_'+row.profile;mp=d/'mechanisms'/'steps'/f'{ident}.csv.gz';rp=d/'recovery'/'steps'/f'{ident}.csv.gz'
            hashes[str(mp)]=unc.verify_hash(mp,rec['input_sha256']);hashes[str(rp)]=unc.verify_hash(rp,imp['input_sha256'])
            a=unc.arrays(pd.read_csv(mp),pd.read_csv(rp),n,params);need(len(a['rid'])==row.steps,'Step mismatch')
            v=np.stack([unc.evaluate(a,q,float(row.hard_floor_attenuation)) for q in unc.SCENARIOS]);avg=v.mean(axis=1)
            lo=np.array([row.any_exceedance_lower,row.mean_sum_excess_lower,row.mean_unit_impact_proxy_lower]);hi=np.array([row.any_exceedance_upper,row.mean_sum_excess_upper,row.mean_unit_impact_proxy_upper]);need(((avg>=lo-1e-8)&(avg<=hi+1e-8)).all(),'Scenario outside bounds')
            group[row.intervention]=v
            for sc,a0 in zip(opt.SCENARIOS,avg):scores.append(dict(layout=lay,profile=profile,candidate_id=row.candidate_id,intervention=row.intervention,scenario=sc,**dict(zip(unc.METRICS,a0))))
        need(set(group)==set(c[c.layout==lay].intervention),'Incomplete candidate pool')
        values[lay,profile]=group;print(lay,profile,'SCORED',flush=True)
    rows,pairs,scenarios,family=evaluate(c,r,values);changed=rows[rows.different_selection]
    dest=out/'analysis';dest.mkdir(exist_ok=False)
    for name,f in [('holdout_scenario_scores',pd.DataFrame(scores)),('frozen_decision_evaluation',rows),('unique_changed_pairs',pairs),('changed_pair_scenarios',scenarios)]:f.to_csv(dest/(name+'.csv'),index=False)
    budget=rows.groupby('budget_usd').agg(comparisons=('profile','size'),changed=('different_selection','sum'),mean_cost_savings_usd=('cost_savings_usd','mean'),mean_holdout_regret_gain=('holdout_regret_gain','mean'),mean_impact_loss=('mean_impact_loss','mean'),cases_with_scenario_mean_loss=('scenario_mean_losses',lambda x:int((x>0).sum()))).reset_index();budget.to_csv(dest/'budget_summary.csv',index=False)
    report=dict(environment_regression_checks=environment_checks,seed=m['seed'],replicates=n,candidates=len(c),pairs=expected,journeys=expected*n,score_rows=len(scores),frozen_decisions=len(rows),changed_decisions=len(changed),unique_changed_pairs=len(pairs),familywise_tests=family,changed_scenario_mean_equal=int(changed.all_scenario_means_equal.sum()),changed_episode_equal=int(changed.all_episode_impacts_equal.sum()),changed_with_scenario_mean_loss=int((changed.scenario_mean_losses>0).sum()),changed_with_more_reference_shortfalls=int((changed.personalized_below_reference_count>changed.population_below_reference_count).sum()),mean_cost_savings_usd=float(rows.cost_savings_usd.mean()),mean_holdout_regret_gain=float(rows.holdout_regret_gain.mean()),mean_impact_loss=float(rows.mean_impact_loss.mean()),max_changed_upper_expected_loss_95_familywise=float(changed.max_upper_expected_loss_95_familywise.max()) if len(changed) else None,limitations=LIMITS)
    opt.write(dest/'summary.json',report);opt.write(dest/'input_sha256.json',hashes);print(json.dumps(report,indent=2))

def self_test():
    n=100;c=pd.DataFrame([dict(layout='layout_A_mock',intervention=x,cost_central_usd=y,below_reference_count=z) for x,y,z in [('B0',0,3),('X11',25,2),('X3+X11',150,1)]])
    r=pd.DataFrame([dict(layout='layout_A_mock',profile='P1',personalized_intervention='X11',population_intervention='X3+X11',budget_usd=b) for b in (250,500)])
    v=np.zeros((27,n,3));base=v.copy();base[:,:,2]=.5;personal=v.copy();personal[0,0,2]=1
    d={('layout_A_mock','P1'):{'B0':base,'X11':personal,'X3+X11':v}}
    rows,pairs,sc,family=evaluate(c,r,d);assert family==27 and len(pairs)==1 and len(rows)==2 and len(sc)==27
    assert (rows.cost_savings_usd==125).all() and (rows.scenario_mean_losses==1).all() and np.allclose(rows.holdout_regret_gain,-.01)
    assert np.isclose(upper_positive(0,n,.05),1-.05**(1/n)) and upper_positive(1,n,.05)>upper_positive(0,n,.05)
    d[('layout_A_mock','P1')]['X11']=v.copy();rows,pairs,sc,family=evaluate(c,r,d);assert rows.all_episode_impacts_equal.all() and (rows.max_upper_expected_loss_95_familywise>0).all()
    print('[PASS] frozen decision evaluation, repeated-budget deduplication, regret oracle, scenario/episode equality, loss bounds')
    test_frozen_routes()

def test_frozen_routes():
    from shapely.geometry import LineString, box, mapping
    global ROOTS
    previous=ROOTS
    try:
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);ROOTS=[base/'dev'];root=ROOTS[0];old=root/'replay';rr=old/'routes';(rr/'routes').mkdir(parents=True);(old/'visibility').mkdir();(old/'mechanisms').mkdir()
            cid='mock';lay='layout_A_mock';source=root/'integrated'/'candidates'/cid/'candidate.json';source.parent.mkdir(parents=True);opt.write(source,{'candidate_id':cid})
            out=base/'out';out.mkdir();pd.DataFrame([dict(candidate_id=cid,layout=lay)]).to_csv(out/'frozen_costs.csv',index=False)
            opt.write(rr/'occupant_profiles.json',dict(profiles=gait.PROFILES,source_doi=gait.DOI));opt.write(rr/'summary.json',dict(seed=2027))
            hashes={};rows=[]
            for pid,p in gait.PROFILES.items():
                rec=dict(candidate_id=cid,profile=pid,layout=lay,label='mock',units='m',schema_version=1,route_status='RETAINED',radius_m=p['radius_m'],route=mapping(LineString([(0,0),(2,0)])),free=mapping(box(-1,-1,3,1)),route_length_m=2.,clearance_m=1.,surface_segments=[dict(start_m=0.,end_m=2.,length_m=2.,surface='hard_floor')],lighting=dict(activation_delay_s=.5),material=dict(hard_floor_static_mu=.3),source_candidate_sha256=opt.sha(source))
                lights=pd.DataFrame(dict(distance_m=[0.,2.],x_m=[0.,2.],y_m=[0.,0.],sensor_z_m=[.03,.03],on_raised_feature=[False,False],active_lux=[1.,2.]))
                f=rr/'routes'/(cid+'_'+pid);f.mkdir();opt.write(f/'route.json',rec);lights.to_csv(f/'route_illuminance.csv',index=False)
                for q in (f/'route.json',f/'route_illuminance.csv'):hashes[str(q)]=opt.sha(q)
                env=frozen_route_env(rec,p,lights);ep=gait.simulate(env,p,gait.draws(2027,lay,10,256));rows.append(dict(candidate_id=cid,profile=pid,layout=lay,label='mock',status='RETAINED',route_length_m=2.,**gait.summarize(ep)))
            pd.DataFrame(rows).to_csv(rr/'route_summary.csv',index=False)
            for q in (rr/'route_summary.csv',rr/'summary.json',rr/'occupant_profiles.json'):hashes[str(q)]=opt.sha(q)
            vs=old/'visibility'/'summary.json';opt.write(vs,dict(seed=2027,failed_controls=0,status={'PASS':7},input_sha256=hashes));opt.write(old/'mechanisms'/'summary.json',dict(input_sha256={str(vs):opt.sha(vs)}))
            m=dict(seed=2028,replicates=12,input_sha256={str(source):opt.sha(source)})
            dest=out/'routes';replay_frozen_routes(out,dest,m)
            assert unc.read(dest/'summary.json')['simulated_journeys']==84
            for pid,p in gait.PROFILES.items():
                ident=cid+'_'+pid
                for name in ('route.json','route_illuminance.csv'):assert opt.sha(rr/'routes'/ident/name)==opt.sha(dest/'routes'/ident/name)
                ep=pd.read_csv(dest/'episodes'/f'{ident}.csv');env=frozen_route_env(unc.read(dest/'routes'/ident/'route.json'),p,pd.read_csv(dest/'routes'/ident/'route_illuminance.csv'))
                expected=gait.simulate(env,p,gait.draws(2028,lay,12,256));assert np.allclose(ep.travel_time_s,expected.travel_time_s)
            bad=rr/'routes'/'mock_P1'/'route_illuminance.csv';bad.write_text(bad.read_text()+'\n')
            try:replay_frozen_routes(out,out/'bad',m)
            except ValueError as exc:assert 'hash mismatch' in str(exc)
            else:raise AssertionError('Tampered light profile accepted')
    finally:ROOTS=previous
    print('[PASS] seven-pair frozen-route mock integration, exact light reuse, fresh gait, provenance rejection')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['freeze','replay','analyze','all'],default='all');p.add_argument('--layout',choices=list('ABCD'));p.add_argument('--output',type=Path,default=OUT);p.add_argument('--seed',type=int,default=2028);p.add_argument('--replicates',type=int,default=1000);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test()
    else:
        need(2<=a.replicates<=5000000//256,'Invalid replicate count')
        if a.stage in ('freeze','all'):freeze(a.output,a.layout,a.seed,a.replicates)
        if a.stage in ('replay','all'):replay(a.output)
        if a.stage in ('analyze','all'):analyze(a.output)
