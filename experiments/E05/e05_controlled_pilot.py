"""E05a: controlled one-variable retrofit design and end-to-end replay.
Run from SafeRetrofit root. Does not modify E01-E04 outputs.
All outcomes are uncalibrated simulation proxies, not clinical risk.
"""
import argparse
import copy
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'E01'))
import e01_integrated_pilot as joint
import e01_lighting_pilot as light
import e01_material_pilot as mat

DEFAULT = Path('results/E05/controlled_pilot')
BASE = dict(X1=None,X2=None,X3=None,X4='existing',X5=1.,X6=2.,X7='manual',X8='none',X9='intermediate',X10='large',X11='existing',X12='standard')
CHANGES = {'X1':1.2,'X2':1.,'X3':0.,'X4':'toilet','X5':20.,'X6':1.,'X7':'motion','X8':'high','X9':'high','X10':'matched','X11':'removed','X12':'impact_absorbing'}
FIXED_INSTALLATION = {'X7','X9','X12'}
EPS=1e-7
LIMITS = ('Synthetic one-variable intervention scenarios, not causal human evidence. X5/X6/X8 preserve target/spacing/contrast as specified, '
          'with flux resized when needed; geometry changes also resize flux to keep the same target. X7/X9/X12 preserve installation exactly. '
          'X4 has no nominal support bonus. X1 unavailable for A/D. No prices, clinical fall/injury rates, full compliance or real-home retrofit.')


def need(condition, message):
    if not condition: raise ValueError(message)


def match_target(series,value):
    return series.isna() if value is None else np.isclose(series.to_numpy(float),value,atol=EPS,rtol=0,equal_nan=False)


def choose_structure(requests,layout,v):
    mask=(requests.layout==layout)&(requests.target_status=='ATTAINED_MODELED_TARGETS')
    for x,col in [('X1','target_corridor_m'),('X2','target_door_m'),('X3','target_max_threshold_m')]:
        mask &= match_target(requests[col],v[x])
    ids=requests.loc[mask,'candidate_id'].unique()
    need(len(ids)==1,f'{layout}: structural target maps to {len(ids)} IDs: {v}')
    return ids[0]


def make_jobs(s,m,requests,selected=None):
    jobs=[];skips=[]
    for layout,group in s.groupby('layout',sort=True):
        if selected and not layout.startswith('layout_'+selected+'_'):continue
        b=group[group.baseline.astype(str).str.lower()=='true']
        need(len(b)==1,f'{layout}: baseline ambiguous')
        baseline=b.iloc[0].candidate_id
        for var in ['B0']+list(CHANGES):
            if var=='X1' and not layout.startswith(('layout_B_','layout_C_')):
                skips.append(dict(layout=layout,intervention=var,status='NOT_APPLICABLE',reason='No widening template for layout'));continue
            v=BASE.copy()
            if var!='B0':v[var]=CHANGES[var]
            cid=choose_structure(requests,layout,v)
            need(cid in s.index,f'Unknown structural candidate {cid}')
            need((cid!=baseline)==(var in ('X1','X2','X3')),f'{layout}/{var}: unexpected structural change or no-op')
            fid=f"{cid}_{v['X4']}_{v['X10']}_{v['X11']}"
            mid=f"{fid}__{v['X9']}__{v['X12']}"
            need(mid in m.index and m.loc[mid,'status']=='PASS',f'Unverified material design: {mid}')
            label='reference_scenario' if var=='B0' else 'only_'+var
            job=dict(material_id=mid,label=label,target=v['X5'],spacing=v['X6'],activation=v['X7'],contrast=v['X8'])
            jobs.append(dict(layout=layout,intervention=var,variables=v,job=job,candidate_id=joint.candidate_key(job)))
    need(jobs and len({x['candidate_id'] for x in jobs})==len(jobs),'No jobs or duplicate design IDs')
    return jobs,skips


def clone_fixed(entry,base_entry,base_row,m,out):
    """Exact optical control for activation/friction/attenuation-only changes."""
    job=entry['job'];key=entry['candidate_id']; var=entry['intervention']; old=out/'candidates'/base_entry['candidate_id']; dest=out/'candidates'/key
    c=json.loads((old/'candidate.json').read_text());mr=m.loc[job['material_id']]
    need(mr.structural_id==c['structural_id'] and mr.fixture_design_id==c['fixture_design_id'],'Fixed installation geometry mismatch')
    need(all(entry['variables'][x]==base_entry['variables'][x] for x in BASE if x!=var),'Multiple design inputs changed')
    material=mat.material_design(c['fixture_design_id'],c['surface_segments'],mr.X9,mr.X12)
    for k in ('hard_floor_static_mu','hard_floor_force_attenuation','hard_floor_peak_force_ratio','hard_floor_route_m','unknown_surface_route_m'):
        need(math.isclose(float(mr[k]),material[k],abs_tol=EPS),'Material CSV mismatch: '+k)
    need(material['material_id']==job['material_id'],'Material identity mismatch')
    shutil.copytree(old,dest)
    c.update(candidate_id=key,label=job['label'],material_id=job['material_id'],material=material)
    c['variables'].update(X7=job['activation'],X9=mr.X9,X12=mr.X12)
    f=pd.read_csv(dest/'route_illuminance.csv');delay=light.DELAYS[job['activation']]
    c['lighting'].update(activation_delay_s=delay,profile_method='REUSED_IDENTICAL_INSTALLATION',**light.exposure(f.distance_m.to_numpy(),f.active_lux.to_numpy(),delay))
    c['fixed_installation_source_candidate']=base_entry['candidate_id']
    joint.write(dest/'candidate.json',c)
    row=copy.deepcopy(base_row);row.update(candidate_id=key,label=job['label'],material_id=job['material_id'],X7=job['activation'],X9=mr.X9,X12=mr.X12)
    return row


def generate(root,selected):
    import pyradiance as pr
    from saferetrofit.lighting import engine
    need(math.isclose(engine.SOURCE_RADIUS,light.RADIUS),'Source radius mismatch')
    paths=[joint.STRUCT/'candidates.csv',joint.STRUCT/'requested_designs.csv',joint.FIX/'candidate_features.jsonl',joint.MAT/'material_candidates.csv',joint.MAT/'route_surface_segments.jsonl',joint.MAT/'summary.json']
    manifest=json.loads(paths[-1].read_text())
    for path,h in manifest['source_sha256'].items():need(joint.sha(Path(path))==h,'Upstream source changed: '+path)
    s=pd.read_csv(paths[0]);s=s[(s.status=='PASS')&(s.ifc_status=='PASS')].set_index('candidate_id',drop=False)
    m=pd.read_csv(paths[3]).set_index('material_id',drop=False);requests=pd.read_csv(paths[1])
    need(s.index.is_unique and m.index.is_unique,'Duplicate source IDs')
    jobs,skips=make_jobs(s,m,requests,selected)
    f=joint.read_jsonl(paths[2],'design_id');parts=joint.read_jsonl(paths[4],'fixture_design_id')
    root.mkdir(parents=True,exist_ok=False);out=root/'integrated';out.mkdir()
    joint.write(root/'design_manifest.json',dict(jobs=jobs,excluded=skips,source_sha256={str(p):joint.sha(p) for p in paths},limitations=LIMITS))
    rows=[];baselines={};errors=[]
    for entry in jobs:
        try:
            var=entry['intervention'];layout=entry['layout']
            if var in FIXED_INSTALLATION:
                b,br=baselines[layout];r=clone_fixed(entry,b,br,m,out)
            else:r=joint.run_case(entry['job'],s,m,requests,f,parts,out,engine,pr)
            need(r['candidate_id']==entry['candidate_id'] and r['status']=='PASS' and r['target_status']=='ATTAINED','Candidate or target verification failed')
            if var=='B0':baselines[layout]=(entry,r)
            r=dict(r,intervention=var);rows.append(r)
            print(layout,var,r['candidate_id'],'PASS',flush=True)
        except Exception as exc:
            errors.append(dict(layout=entry['layout'],intervention=entry['intervention'],candidate_id=entry['candidate_id'],error=repr(exc)))
            print(entry['layout'],entry['intervention'],'ERROR',repr(exc),flush=True)
    pd.DataFrame(rows).to_csv(out/'integrated_candidates.csv',index=False)
    pd.DataFrame(errors,columns=['layout','intervention','candidate_id','error']).to_csv(root/'generation_errors.csv',index=False)
    pd.DataFrame(skips,columns=['layout','intervention','status','reason']).to_csv(root/'excluded.csv',index=False)
    result=dict(requested=len(jobs),passed=len(rows),errors=len(errors),not_applicable=len(skips),fixed_installation_controls=sum(x['intervention'] in FIXED_INSTALLATION for x in rows),by_layout=dict(Counter(x['layout'] for x in rows)),limitations=LIMITS)
    joint.write(root/'generation_summary.json',result);print(json.dumps(result,indent=2))
    need(not errors,'Candidate generation failed; inspect generation_errors.csv')


def replay(root,n,seed):
    gs=json.loads((root/'generation_summary.json').read_text());need(gs['requested']==gs['passed'] and gs['errors']==0,'Generation incomplete')
    need(not (root/'replay').exists(),'Replay already exists; use a fresh output or preserve/rename replay directory')
    d=root/'replay';d.mkdir();commands=[]
    routes=d/'routes';vis=d/'visibility';mech=d/'mechanisms';rec=d/'recovery';impact=d/'impact'
    opts=['--replicates',str(n),'--seed',str(seed)]
    def stage(path,args,output,route=False):
        cmd=[sys.executable,str(Path('experiments')/path)]+list(map(str,args));commands.append(cmd)
        joint.write(d/'commands.json',commands)
        print('RUN',path,flush=True);subprocess.run(cmd,check=True)
        report=json.loads((output/'summary.json').read_text())
        expected=gs['passed']*7
        need(report['requested_pairs']==expected,'Unexpected pair count')
        counts=report['status']
        if route:need(sum(counts.get(k,0) for k in ('RETAINED','REPLANNED'))==expected,'Unresolved routes; inspect route summary; do not silently exclude')
        else:need(counts=={'PASS':expected} and report.get('failed_controls',0)==0,'Stage verification failure')
        need(report.get('simulated_journeys' if route else 'journeys')==expected*n,'Journey count mismatch')
    stage('E02/e02_route_pilot.py',['--input',root/'integrated','--output',routes,*opts],routes,True)
    stage('E03/e03_visibility_pilot.py',['--input',routes,'--output',vis,*opts],vis)
    stage('E04/e04_mechanism_pilot.py',['--route-input',routes,'--visibility-input',vis,'--output',mech,*opts],mech)
    stage('E04/e04_recovery_pilot.py',['--input',mech,'--route-input',routes,'--output',rec,'--seed',seed],rec)
    stage('E04/e04_impact_pilot.py',['--input',rec,'--route-input',routes,'--output',impact],impact)
    compare(root,d,n,seed)


def compare(root,d,n,seed):
    design=pd.read_csv(root/'integrated'/'integrated_candidates.csv')[['candidate_id','intervention']]
    k=['candidate_id','profile','layout','label']
    r=pd.read_csv(d/'recovery'/'recovery_summary.csv');i=pd.read_csv(d/'impact'/'impact_summary.csv')
    metrics=['any_exceedance_lower','any_exceedance_upper','mean_sum_excess_lower','mean_sum_excess_upper']
    impact_cols=['mean_unit_impact_proxy_lower','mean_unit_impact_proxy_upper']
    f=r[k+metrics].merge(i[k+impact_cols],on=k,validate='one_to_one').merge(design,on='candidate_id',validate='many_to_one')
    need(len(f)==len(design)*7,'Missing comparison pairs')
    base=f[f.intervention=='B0'][['layout','profile']+metrics+impact_cols]
    g=f.merge(base,on=['layout','profile'],suffixes=('','_base'),validate='many_to_one')
    for m in metrics+impact_cols:g['delta_'+m]=g[m+'_base']-g[m]
    # Conservative bounds for improvement across unknown friction/first-event location.
    for key,lo,hi in [('occurrence','any_exceedance_lower','any_exceedance_upper'),('severity','mean_sum_excess_lower','mean_sum_excess_upper'),('impact','mean_unit_impact_proxy_lower','mean_unit_impact_proxy_upper')]:
        g[key+'_improvement_min']=g[lo+'_base']-g[hi]
        g[key+'_improvement_max']=g[hi+'_base']-g[lo]
        g[key+'_bound_relation']=np.where(g[key+'_improvement_min']>EPS,'GUARANTEED_MODEL_IMPROVEMENT',np.where(g[key+'_improvement_max']<-EPS,'GUARANTEED_MODEL_WORSENING','UNRESOLVED_OR_TIED'))
        g.loc[g.intervention=='B0',[key+'_improvement_min',key+'_improvement_max']]=0
        g.loc[g.intervention=='B0',key+'_bound_relation']='REFERENCE'
    # Underlayment alone must not change modeled occurrence or recovery burden.
    x=g[g.intervention=='X12'];need(np.allclose(x[['delta_'+m for m in metrics]],0,atol=EPS,rtol=0),'X12 occurrence/recovery invariance failed')
    g.to_csv(d/'controlled_comparisons.csv',index=False)
    # Assumption-specific ranking, not a recommendation and not cost-matched.
    rank=g[g.intervention!='B0'].copy()
    rank['rank_by_lower_bound_impact_reduction']=rank.groupby(['layout','profile'])['delta_mean_unit_impact_proxy_lower'].rank(method='min',ascending=False)
    rank.sort_values(['layout','profile','rank_by_lower_bound_impact_reduction','intervention']).to_csv(d/'exploratory_rankings.csv',index=False)
    summary=dict(candidates=len(design),pairs=len(g),journeys=len(g)*n,seed=seed,replicates=n,controlled_comparisons=len(rank),x12_invariance_checks=len(x),impact_bound_relations=rank.impact_bound_relation.value_counts().to_dict(),limitations=LIMITS+' Lower-bound rankings are exploratory and may reverse under uncertainty; no cost matching. Conservative improvement bounds are not statistical confidence intervals.')
    joint.write(d/'summary.json',summary);print(json.dumps(summary,indent=2))


def self_test():
    import tempfile
    rows=[];req=[];material=[]
    for layout in ['layout_A_test','layout_B_test','layout_C_test','layout_D_test']:
        for var in ['B0','X1','X2','X3']:
            if var=='X1' and layout[7] in 'AD':continue
            v=BASE.copy()
            if var!='B0':v[var]=CHANGES[var]
            cid=layout+'_'+var
            rows.append(dict(layout=layout,candidate_id=cid,baseline=var=='B0'))
            req.append(dict(layout=layout,candidate_id=cid,target_status='ATTAINED_MODELED_TARGETS',target_corridor_m=v['X1'],target_door_m=v['X2'],target_max_threshold_m=v['X3']))
        for var in ['B0']+list(CHANGES):
            if var=='X1' and layout[7] in 'AD':continue
            v=BASE.copy()
            if var!='B0':v[var]=CHANGES[var]
            cid=layout+'_'+(var if var in ('X1','X2','X3') else 'B0')
            mid=f"{cid}_{v['X4']}_{v['X10']}_{v['X11']}__{v['X9']}__{v['X12']}"
            material.append(dict(material_id=mid,status='PASS'))
    s=pd.DataFrame(rows).set_index('candidate_id',drop=False);m=pd.DataFrame(material).drop_duplicates().set_index('material_id');jobs,skips=make_jobs(s,m,pd.DataFrame(req))
    assert len(jobs)==50 and len(skips)==2
    assert Counter(j['layout'] for j in jobs)=={'layout_A_test':12,'layout_B_test':13,'layout_C_test':13,'layout_D_test':12}
    for j in jobs:assert sum(j['variables'][k]!=BASE[k] for k in BASE)==(j['intervention']!='B0')
    assert len(make_jobs(s,m,pd.DataFrame(req),'C')[0])==13
    # Mock summary integration and X12 invariance.
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);d=root/'replay';(root/'integrated').mkdir();(d/'recovery').mkdir(parents=True);(d/'impact').mkdir()
        selected=[j for j in jobs if j['layout']=='layout_A_test' and j['intervention'] in ('B0','X12')]
        pd.DataFrame([dict(candidate_id=j['candidate_id'],intervention=j['intervention']) for j in selected]).to_csv(root/'integrated'/'integrated_candidates.csv',index=False)
        r=[];i=[]
        for j in selected:
            for p in range(1,8):
                meta=dict(candidate_id=j['candidate_id'],profile=f'P{p}',layout=j['layout'],label=j['job']['label'])
                r.append(dict(**meta,any_exceedance_lower=.2,any_exceedance_upper=.9,mean_sum_excess_lower=.1,mean_sum_excess_upper=1.))
                factor=.65 if j['intervention']=='X12' else 1.
                i.append(dict(**meta,mean_unit_impact_proxy_lower=.2*factor,mean_unit_impact_proxy_upper=.9))
        pd.DataFrame(r).to_csv(d/'recovery'/'recovery_summary.csv',index=False);pd.DataFrame(i).to_csv(d/'impact'/'impact_summary.csv',index=False)
        compare(root,d,10,2027)
        assert len(pd.read_csv(d/'controlled_comparisons.csv'))==14
    # Mock fixed-installation clone, including exact preservation of optical data.
    with tempfile.TemporaryDirectory() as td:
        out=Path(td);b=next(j for j in jobs if j['layout']=='layout_A_test' and j['intervention']=='B0')
        old=out/'candidates'/b['candidate_id'];old.mkdir(parents=True)
        fid=b['job']['material_id'].split('__')[0];segments=[dict(surface='hard_floor',start_m=0.,end_m=2.,length_m=2.)]
        bm=mat.material_design(fid,segments,'intermediate','standard')
        c=dict(candidate_id=b['candidate_id'],label=b['job']['label'],structural_id=fid.split('_existing_large_existing')[0],fixture_design_id=fid,material_id=bm['material_id'],material=bm,surface_segments=segments,variables=BASE.copy(),lighting=dict(activation_delay_s=light.DELAYS['manual'],sources=[dict(flux_lm=10.)]))
        joint.write(old/'candidate.json',c)
        pd.DataFrame(dict(distance_m=[0.,2.],active_lux=[1.,1.])).to_csv(old/'route_illuminance.csv',index=False)
        (old/'installed.oct').write_bytes(b'mock frozen octree')
        br=dict(candidate_id=b['candidate_id'],label=b['job']['label'],material_id=bm['material_id'],**BASE,status='PASS',target_status='ATTAINED')
        for var in FIXED_INSTALLATION:
            j=next(j for j in jobs if j['layout']==b['layout'] and j['intervention']==var)
            mr=mat.material_design(fid,segments,j['variables']['X9'],j['variables']['X12']);mr['structural_id']=c['structural_id']
            table=pd.DataFrame([mr]).set_index('material_id',drop=False)
            clone_fixed(j,b,br,table,out)
            dest=out/'candidates'/j['candidate_id'];cl=json.loads((dest/'candidate.json').read_text())
            assert cl['variables']==j['variables'] and cl['material']['material_id']==j['job']['material_id']
            assert cl['lighting']['sources']==c['lighting']['sources']
            assert (dest/'installed.oct').read_bytes()==(old/'installed.oct').read_bytes()
            assert (dest/'route_illuminance.csv').read_bytes()==(old/'route_illuminance.csv').read_bytes()
    print('[PASS] Exact optical control for X7, X9, X12 (mock files)')
    print('[PASS] 50 unique controlled designs, two explicit exclusions, one-variable mapping, comparison integration and X12 invariance')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--stage',choices=['generate','replay','all'],default='generate');p.add_argument('--layout',choices=list('ABCD'));p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--replicates',type=int,default=1000);p.add_argument('--seed',type=int,default=2027);a=p.parse_args()
    if a.self_test:self_test();return
    need(a.replicates>0 and a.replicates*256<=5_000_000,'Invalid replicate count')
    if a.stage in ('generate','all'):generate(a.output,a.layout)
    if a.stage in ('replay','all'):replay(a.output,a.replicates,a.seed)

if __name__=='__main__':main()
