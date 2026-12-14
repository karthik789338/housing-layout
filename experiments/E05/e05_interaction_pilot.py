"""E05c: selected two-variable factorial interventions; paired uncertainty analysis.
Run from SafeRetrofit root. No modification of existing results. Simulation proxies only.
"""
import argparse, json, math, shutil, subprocess, sys, tempfile
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import e05_controlled_pilot as ctl
import e05_uncertainty_pilot as unc

joint,light,mat=ctl.joint,ctl.light,ctl.mat
need=unc.need
BASE=ctl.BASE
PAIRS=(('X3','X5'),('X5','X8'),('X5','X7'),('X9','X11'),('X9','X12'),('X3','X11'),('X1','X2'))
CONTROL=Path('results/E05/controlled_pilot')
GRID=Path('results/E05/uncertainty_pilot')
OUT=Path('results/E05/interaction_pilot')
LIMITS=('Selected two-factor interventions, not full factorial design. Same development seed and replicates as E05a/b, not independent validation. '
        'Finite hypothetical friction grid, fixed other model assumptions, no attenuation credit for unknown surfaces. '
        'Interaction is departure from additivity on a selected modeled metric; saturation and first-event logic can generate nonadditivity. '
        'No clinical fall/injury probabilities, cost matching, full compliance or real-home retrofit.')

def plan(manifest,s,m,requests,layout=None):
    control={(j['layout'],j['intervention']):j for j in manifest['jobs']}
    jobs=[];skips=[]
    for lay in sorted({k[0] for k in control}):
        if layout and not lay.startswith('layout_'+layout+'_'):continue
        for a,b in PAIRS:
            name=a+'+'+b
            if (lay,a) not in control or (lay,b) not in control:
                need('X1' in (a,b) and lay.startswith(('layout_A_','layout_D_')),'Missing required control')
                skips.append(dict(layout=lay,intervention=name,reason='X1 not applicable'));continue
            v=BASE.copy();v[a]=ctl.CHANGES[a];v[b]=ctl.CHANGES[b]
            cid=ctl.choose_structure(requests,lay,v)
            need(cid in s.index,'Unverified structural design')
            fid=f"{cid}_{v['X4']}_{v['X10']}_{v['X11']}"
            mid=f"{fid}__{v['X9']}__{v['X12']}"
            need(mid in m.index and m.loc[mid,'status']=='PASS','Unverified material design '+mid)
            job=dict(material_id=mid,label='combo_'+a+'_'+b,target=v['X5'],spacing=v['X6'],activation=v['X7'],contrast=v['X8'])
            key=joint.candidate_key(job)
            # Remove one non-optical change to locate an exact installed optical counterpart.
            fixed=[x for x in (a,b) if x in ctl.FIXED_INSTALLATION]
            src=None
            if fixed:
                change=fixed[-1];other=b if change==a else a
                src=control[lay,other]
                need(all(v[k]==src['variables'][k] for k in BASE if k!=change),'Invalid optical control')
            jobs.append(dict(layout=lay,intervention=name,a=a,b=b,variables=v,job=job,candidate_id=key,optical_source=src['candidate_id'] if src else None))
    keys=[j['candidate_id'] for j in jobs]
    need(keys and len(set(keys))==len(keys) and not set(keys)&{j['candidate_id'] for j in control.values()},'Duplicate or no-op combination')
    return jobs,skips

def clone(entry,source,row,m,dest_root):
    src=source/'candidates'/entry['optical_source'];dst=dest_root/'candidates'/entry['candidate_id']
    c=unc.read(src/'candidate.json');job=entry['job'];mr=m.loc[job['material_id']]
    need(c['candidate_id']==entry['optical_source'] and c['structural_id']==mr.structural_id and c['fixture_design_id']==mr.fixture_design_id,'Optical counterpart geometry mismatch')
    need(all(c['variables'][k]==entry['variables'][k] for k in BASE if k not in ctl.FIXED_INSTALLATION),'Optical parameters changed')
    material=mat.material_design(c['fixture_design_id'],c['surface_segments'],mr.X9,mr.X12)
    for k in ('hard_floor_static_mu','hard_floor_force_attenuation','hard_floor_peak_force_ratio','hard_floor_route_m','unknown_surface_route_m'):
        need(math.isclose(float(mr[k]),material[k],abs_tol=ctl.EPS),'Material mismatch '+k)
    need(material['material_id']==job['material_id'],'Material identity mismatch')
    shutil.copytree(src,dst)
    c.update(candidate_id=entry['candidate_id'],label=job['label'],material_id=job['material_id'],material=material)
    c['variables'].update(X7=job['activation'],X9=mr.X9,X12=mr.X12)
    f=pd.read_csv(dst/'route_illuminance.csv');delay=light.DELAYS[job['activation']]
    c['lighting'].update(activation_delay_s=delay,profile_method='REUSED_IDENTICAL_INSTALLATION',**light.exposure(f.distance_m.to_numpy(),f.active_lux.to_numpy(),delay))
    c['fixed_installation_source_candidate']=entry['optical_source'];joint.write(dst/'candidate.json',c)
    for name in ('installed.oct','route_illuminance.csv'):
        need(unc.sha(src/name)==unc.sha(dst/name),'Optical data changed')
    r=dict(row);r.update(candidate_id=entry['candidate_id'],label=job['label'],material_id=job['material_id'],X7=job['activation'],X9=mr.X9,X12=mr.X12)
    return r

def generate(root,selected):
    import pyradiance as pr
    from saferetrofit.lighting import engine
    paths=[joint.STRUCT/'candidates.csv',joint.STRUCT/'requested_designs.csv',joint.FIX/'candidate_features.jsonl',joint.MAT/'material_candidates.csv',joint.MAT/'route_surface_segments.jsonl',joint.MAT/'summary.json']
    manifest=unc.read(CONTROL/'design_manifest.json');gs=unc.read(CONTROL/'generation_summary.json')
    need(gs['passed']==gs['requested']==50 and gs['errors']==0,'E05a incomplete')
    hashes={str(p):unc.verify_hash(p,manifest['source_sha256']) for p in paths}
    need(math.isclose(engine.SOURCE_RADIUS,light.RADIUS),'Source radius mismatch')
    s=pd.read_csv(paths[0]);s=s[(s.status=='PASS')&(s.ifc_status=='PASS')].set_index('candidate_id',drop=False)
    m=pd.read_csv(paths[3]).set_index('material_id',drop=False);req=pd.read_csv(paths[1])
    need(s.index.is_unique and m.index.is_unique,'Duplicate inputs')
    jobs,skips=plan(manifest,s,m,req,selected)
    f=joint.read_jsonl(paths[2],'design_id');parts=joint.read_jsonl(paths[4],'fixture_design_id')
    source=CONTROL/'integrated';base=pd.read_csv(source/'integrated_candidates.csv').set_index('candidate_id',drop=False)
    # Reused optical files must match those originally consumed by E02.
    route_manifest=unc.read(CONTROL/'replay'/'routes'/'summary.json')['input_sha256']
    for e in jobs:
        if e['optical_source']:
            p=source/'candidates'/e['optical_source']
            for name in ('candidate.json','route_illuminance.csv','installed.oct'):
                q=p/name
                # E02 records hashes for its actual input files; require recorded ones to match.
                hashes[str(q)]=unc.sha(q)
                if name!='installed.oct' or str(q) in route_manifest:
                    need(str(q) in route_manifest and hashes[str(q)]==route_manifest[str(q)],'Optical source changed or provenance missing')
    root.mkdir(parents=True,exist_ok=False);out=root/'integrated';out.mkdir()
    joint.write(root/'design_manifest.json',dict(jobs=jobs,excluded=skips,source_sha256=hashes,limitations=LIMITS))
    rows=[];errors=[]
    for e in jobs:
        try:
            if e['optical_source']:r=clone(e,source,base.loc[e['optical_source']].to_dict(),m,out)
            else:r=joint.run_case(e['job'],s,m,req,f,parts,out,engine,pr)
            need(r['candidate_id']==e['candidate_id'] and r['status']=='PASS' and r['target_status']=='ATTAINED','Generation verification failed')
            # Structural aliases can differ from requested values; retain actual candidate and requested design separately.
            c=unc.read(out/'candidates'/e['candidate_id']/'candidate.json')
            need(all(c['variables'][k]==e['variables'][k] for k in BASE if k not in ('X1','X2','X3')),'Nonstructural variable mismatch')
            need({k:e['variables'][k] for k in ('X1','X2','X3')} in c['structural_request_aliases'],'Structural alias mismatch')
            rows.append(dict(r,intervention=e['intervention']));print(e['layout'],e['intervention'],'PASS',flush=True)
        except Exception as ex:
            errors.append(dict(layout=e['layout'],intervention=e['intervention'],error=repr(ex)));print(e['layout'],e['intervention'],'ERROR',repr(ex),flush=True)
    pd.DataFrame(rows).to_csv(out/'integrated_candidates.csv',index=False)
    pd.DataFrame(errors,columns=['layout','intervention','error']).to_csv(root/'generation_errors.csv',index=False)
    result=dict(requested=len(jobs),passed=len(rows),errors=len(errors),not_applicable=len(skips),fixed_installation_controls=sum(bool(j['optical_source']) for j in jobs),by_layout=dict(Counter(x['layout'] for x in rows)),limitations=LIMITS)
    joint.write(root/'generation_summary.json',result);print(json.dumps(result,indent=2));need(not errors,'Generation incomplete')

def replay(root):
    gs=unc.read(root/'generation_summary.json');need(gs['passed']==gs['requested'] and gs['errors']==0,'Incomplete generation')
    prior=unc.read(CONTROL/'replay'/'summary.json');seed=prior['seed'];n=prior['replicates'];expected=gs['passed']*7
    d=root/'replay';d.mkdir(exist_ok=False);commands=[]
    routes=d/'routes';vis=d/'visibility';mech=d/'mechanisms';rec=d/'recovery';impact=d/'impact'
    opts=['--replicates',n,'--seed',seed]
    def stage(path,args,out,route=False):
        cmd=[sys.executable,str(Path('experiments')/path)]+list(map(str,args));commands.append(cmd);joint.write(d/'commands.json',commands)
        subprocess.run(cmd,check=True);r=unc.read(out/'summary.json');need(r['requested_pairs']==expected,'Pair count mismatch')
        if route:need(sum(r['status'].get(k,0) for k in ('RETAINED','REPLANNED'))==expected,'Unresolved route; do not silently exclude')
        else:need(r['status']=={'PASS':expected} and r.get('failed_controls',0)==0,'Stage failed')
        need(r['seed']==seed and r.get('simulated_journeys' if route else 'journeys')==expected*n,'Seed/journey mismatch')
    stage('E02/e02_route_pilot.py',['--input',root/'integrated','--output',routes,*opts],routes,True)
    stage('E03/e03_visibility_pilot.py',['--input',routes,'--output',vis,*opts],vis)
    stage('E04/e04_mechanism_pilot.py',['--route-input',routes,'--visibility-input',vis,'--output',mech,*opts],mech)
    stage('E04/e04_recovery_pilot.py',['--input',mech,'--route-input',routes,'--output',rec,'--seed',seed],rec)
    stage('E04/e04_impact_pilot.py',['--input',rec,'--route-input',routes,'--output',impact],impact)
    joint.write(d/'summary.json',dict(pairs=expected,journeys=expected*n,replicates=n,seed=seed,limitations=LIMITS))

def source_data(root):
    sm=unc.read(root/'summary.json');rs=unc.read(root/'recovery'/'summary.json');im=unc.read(root/'impact'/'summary.json');ms=unc.read(root/'mechanisms'/'summary.json')
    need(all(x['status']=={'PASS':sm['pairs']} and x['seed']==sm['seed'] for x in (rs,im,ms)),'Unverified replay')
    params=unc.read(root/'recovery'/'recovery_parameters.json')['parameters']
    recpath=root/'recovery'/'recovery_summary.csv';unc.verify_hash(recpath,im['input_sha256'])
    r=pd.read_csv(recpath);i=pd.read_csv(root/'impact'/'impact_summary.csv')
    fields=['mean_sum_excess_lower','mean_sum_excess_upper'];k=['candidate_id','profile','layout','label']
    table=i.merge(r[k+fields],on=k,validate='one_to_one').set_index(['candidate_id','profile'])
    need(len(table)==sm['pairs'] and table.journeys.sum()==sm['journeys'] and table.steps.sum()==im['steps'],'Replay totals mismatch')
    return root,sm,rs,im,params,table

def series(src,cid,p,hashes):
    root,sm,rs,im,params,table=src;row=table.loc[cid,p];ident=cid+'_'+p
    mp=root/'mechanisms'/'steps'/f'{ident}.csv.gz';rp=root/'recovery'/'steps'/f'{ident}.csv.gz'
    hashes[str(mp)]=unc.verify_hash(mp,rs['input_sha256']);hashes[str(rp)]=unc.verify_hash(rp,im['input_sha256'])
    a=unc.arrays(pd.read_csv(mp),pd.read_csv(rp),int(row.journeys),params);need(len(a['rid'])==row.steps,'Step count mismatch')
    v=np.stack([unc.evaluate(a,q,float(row.hard_floor_attenuation)) for q in unc.SCENARIOS]);avg=v.mean(axis=1)
    lo=np.array([row.any_exceedance_lower,row.mean_sum_excess_lower,row.mean_unit_impact_proxy_lower]);hi=np.array([row.any_exceedance_upper,row.mean_sum_excess_upper,row.mean_unit_impact_proxy_upper])
    need(((avg>=lo-1e-8)&(avg<=hi+1e-8)).all(),'Scenario outside original bounds')
    return v

def interaction(base,a,b,ab):
    # Positive means combined reduction exceeds sum of separate reductions.
    d=a+b-ab-base
    return d.mean(axis=1),d.std(axis=1,ddof=1)/np.sqrt(d.shape[1]) if d.shape[1]>1 else np.zeros((d.shape[0],d.shape[2]))

def analyze(root):
    old=source_data(CONTROL/'replay');new=source_data(root/'replay')
    need(old[1]['seed']==new[1]['seed'] and old[1]['replicates']==new[1]['replicates'] and old[4]==new[4],'Unpaired seed, replicate count or parameters')
    g=unc.read(GRID/'summary.json');need(g['pairs']==old[1]['pairs'] and g['grid_scenarios']==27,'Incorrect E05b inputs')
    # Check previous E05b means and material grid rather than silently substituting controls.
    stored=pd.read_csv(GRID/'scenario_scores.csv').set_index(['candidate_id','profile','scenario']);need(stored.index.is_unique,'Duplicate E05b scores')
    scenario_ids=[unc.scenario_name(q) for q in unc.SCENARIOS]
    control={(j['layout'],j['intervention']):j['candidate_id'] for j in unc.read(CONTROL/'design_manifest.json')['jobs']}
    jobs=unc.read(root/'design_manifest.json')['jobs'];hashes={};rows=[];scores=[];checks=0
    for lay in sorted({e['layout'] for e in jobs}):
        for p in ['P'+str(k) for k in range(1,8)]:
            cache={}
            def get(name):
                if name not in cache:
                    cid=control[lay,name];v=series(old,cid,p,hashes)
                    expected=stored.loc[[(cid,p,s) for s in scenario_ids],list(unc.METRICS)].to_numpy(float)
                    unc.close(v.mean(axis=1),expected,'E05b control regression');cache[name]=v
                return cache[name]
            base=get('B0')
            for e in [j for j in jobs if j['layout']==lay]:
                a=get(e['a']);b=get(e['b']);ab=series(new,e['candidate_id'],p,hashes)
                if e['intervention']=='X9+X12':
                    unc.close(a[:,:,:2],ab[:,:,:2],'Combined X12 changed occurrence/severity');need((ab[:,:,2]<=a[:,:,2]+unc.EPS).all(),'Combined X12 worsened impact');checks+=1
                ix,se=interaction(base,a,b,ab);means=ab.mean(axis=1);m0=base.mean(axis=1);ma=a.mean(axis=1);mb=b.mean(axis=1)
                for k,s in enumerate(scenario_ids):
                    meta=dict(layout=lay,profile=p,intervention=e['intervention'],a=e['a'],b=e['b'],candidate_id=e['candidate_id'],scenario=s)
                    row=meta.copy()
                    for t,metric in enumerate(unc.METRICS):
                        row.update({metric+'_base':m0[k,t],metric+'_a':ma[k,t],metric+'_b':mb[k,t],metric+'_ab':means[k,t],metric+'_interaction':ix[k,t],metric+'_interaction_mc_se':se[k,t],metric+'_improvement':m0[k,t]-means[k,t],metric+'_increment_over_best_single':min(ma[k,t],mb[k,t])-means[k,t]})
                    rows.append(row);scores.append(dict(layout=lay,profile=p,intervention=e['intervention'],candidate_id=e['candidate_id'],scenario=s,**dict(zip(unc.METRICS,means[k]))))
            print(lay,p,'PASS',flush=True)
    d=pd.DataFrame(rows);sc=pd.DataFrame(scores);need(len(d)==len(jobs)*7*27,'Incomplete interaction grid')
    envelopes=[]
    for keys,f in d.groupby(['layout','profile','intervention']):
        r=dict(zip(['layout','profile','intervention'],keys));need(len(f)==27,'Incomplete grid')
        for metric in unc.METRICS:
            for field in ('interaction','improvement','increment_over_best_single'):
                v=f[metric+'_'+field];lo=float(v.min());hi=float(v.max());r.update({metric+'_'+field+'_min':lo,metric+'_'+field+'_max':hi,metric+'_'+field+'_relation':unc.relation(lo,hi)})
        envelopes.append(r)
    env=pd.DataFrame(envelopes);out=root/'analysis';out.mkdir(exist_ok=False)
    d.to_csv(out/'interaction_scenarios.csv',index=False);sc.to_csv(out/'combination_scores.csv',index=False);env.to_csv(out/'interaction_envelopes.csv',index=False)
    # Candidate pool for E06; include original controls for selected layouts.
    old_scores=stored.reset_index();pool=pd.concat([old_scores[old_scores.layout.isin(sc.layout.unique())][sc.columns],sc],ignore_index=True)
    need(not pool.duplicated(['layout','profile','scenario','intervention']).any(),'Duplicate pool decision')
    pool['regret']=pool.impact-pool.groupby(['layout','profile','scenario']).impact.transform('min')
    pool.to_csv(out/'expanded_scenario_scores.csv',index=False)
    dec=pool.groupby(['layout','profile','intervention']).agg(max_regret=('regret','max'),mean_impact_over_grid=('impact','mean')).reset_index();dec.to_csv(out/'expanded_decision_stability.csv',index=False)
    joint.write(out/'input_sha256.json',hashes)
    report=dict(combinations=len(jobs),new_pairs=new[1]['pairs'],new_journeys=new[1]['journeys'],grid_scenarios=27,interaction_rows=len(d),interaction_envelopes=len(env),x12_invariance_checks=checks,impact_interaction_relations=dict(Counter(env.impact_interaction_relation)),impact_increment_relations=dict(Counter(env.impact_increment_over_best_single_relation)),expanded_score_rows=len(pool),limitations=LIMITS)
    joint.write(out/'summary.json',report);print(json.dumps(report,indent=2))

def self_test():
    z=np.ones((27,4,3));a=z-.1;b=z-.2;ab=z-.3
    x,se=interaction(z,a,b,ab);unc.close(x,np.zeros((27,3)),'Additive control');unc.close(se,np.zeros((27,3)),'Paired SE control')
    x,_=interaction(z,a,b,ab-.05);unc.close(x,np.full((27,3),.05),'Positive interaction')
    x,_=interaction(z,a,b,ab+.05);unc.close(x,np.full((27,3),-.05),'Negative interaction')
    rows=[];req=[];materials=[];jobs=[]
    for lay in ['layout_'+k+'_test' for k in 'ABCD']:
        for var in ['B0']+list(ctl.CHANGES):
            if var=='X1' and lay[7] in 'AD':continue
            v=BASE.copy()
            if var!='B0':v[var]=ctl.CHANGES[var]
            cid=lay+str(tuple(v[x] for x in ('X1','X2','X3')));fid=f"{cid}_{v['X4']}_{v['X10']}_{v['X11']}";mid=f"{fid}__{v['X9']}__{v['X12']}"
            job=dict(material_id=mid,label=var,target=v['X5'],spacing=v['X6'],activation=v['X7'],contrast=v['X8']);jobs.append(dict(layout=lay,intervention=var,variables=v,candidate_id=joint.candidate_key(job)))
        for a,b in PAIRS:
            if 'X1' in (a,b) and lay[7] in 'AD':continue
            v=BASE.copy();v[a]=ctl.CHANGES[a];v[b]=ctl.CHANGES[b];cid=lay+str(tuple(v[x] for x in ('X1','X2','X3')))
            rows.append(dict(candidate_id=cid));req.append(dict(layout=lay,candidate_id=cid,target_status='ATTAINED_MODELED_TARGETS',target_corridor_m=v['X1'],target_door_m=v['X2'],target_max_threshold_m=v['X3']))
            fid=f"{cid}_{v['X4']}_{v['X10']}_{v['X11']}";materials.append(dict(material_id=f"{fid}__{v['X9']}__{v['X12']}",status='PASS'))
    s=pd.DataFrame(rows).drop_duplicates().set_index('candidate_id');m=pd.DataFrame(materials).drop_duplicates().set_index('material_id')
    selected,skips=plan(dict(jobs=jobs),s,m,pd.DataFrame(req));need(len(selected)==26 and len(skips)==2,'Design count');need(sum(bool(x['optical_source']) for x in selected)==12,'Fixed controls count')
    need(all(sum(j['variables'][k]!=BASE[k] for k in BASE)==2 for j in selected),'Not exactly two interventions')
    need(len(plan(dict(jobs=jobs),s,m,pd.DataFrame(req),'C')[0])==7,'Layout C count')
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);source=root/'source';dest=root/'dest'
        e=next(j for j in selected if j['intervention']=='X9+X12')
        src=source/'candidates'/e['optical_source'];src.mkdir(parents=True)
        fid=e['job']['material_id'].split('__')[0];cid=fid.split('_existing_large_existing')[0]
        segments=[dict(surface='hard_floor',start_m=0.,end_m=2.,length_m=2.)]
        v=BASE.copy();v['X9']=ctl.CHANGES['X9']
        material=mat.material_design(fid,segments,v['X9'],v['X12'])
        c=dict(candidate_id=e['optical_source'],label='only_X9',structural_id=cid,fixture_design_id=fid,material_id=material['material_id'],material=material,surface_segments=segments,variables=v,lighting=dict(sources=[dict(flux_lm=10.)]))
        joint.write(src/'candidate.json',c)
        pd.DataFrame(dict(distance_m=[0.,2.],active_lux=[1.,1.])).to_csv(src/'route_illuminance.csv',index=False)
        (src/'installed.oct').write_bytes(b'mock optical scene')
        mr=mat.material_design(fid,segments,e['variables']['X9'],e['variables']['X12']);mr['structural_id']=cid
        table=pd.DataFrame([mr]).set_index('material_id',drop=False)
        r=clone(e,source,dict(candidate_id=c['candidate_id'],label=c['label'],material_id=material['material_id'],**v),table,dest)
        new=unc.read(dest/'candidates'/e['candidate_id']/'candidate.json')
        need(new['variables']==e['variables'] and new['material']['hard_floor_force_attenuation']==.35 and r['candidate_id']==e['candidate_id'],'Mock optical clone mismatch')
    print('[PASS] Exact optical clone (mock files)')
    print('[PASS] 26 unique two-variable designs, 2 exclusions, 12 optical controls, additive/positive/negative interaction, paired SE')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['generate','replay','analyze','all'],default='all');p.add_argument('--layout',choices=list('ABCD'));p.add_argument('--output',type=Path,default=OUT);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test();return
    if a.stage in ('generate','all'):generate(a.output,a.layout)
    if a.stage in ('replay','all'):replay(a.output)
    if a.stage in ('analyze','all'):analyze(a.output)
if __name__=='__main__':main()
