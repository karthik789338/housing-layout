"""E01e: on-demand joint retrofit candidate generation, from verified E01a-d.
Run from SafeRetrofit root. All light profiles recomputed for chosen geometry.
No clinical risk, cost, structural feasibility or full code compliance implied.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import yaml
from shapely.geometry import shape

import e01_lighting_pilot as light
import e01_material_pilot as mat
import e01_structural_pilot as structural

STRUCT=Path('results/E01/structural_pilot')
FIX=Path('results/E01/fixture_pilot')
MAT=Path('results/E01/material_pilot')
OUT=Path('results/E01/integrated_pilot')
EPS=1e-7


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def optional(x):
    return None if pd.isna(x) else float(x)


def read_jsonl(path,key):
    records={}
    for text in path.read_text().splitlines():
        r=json.loads(text); k=r[key]
        if k in records: raise ValueError(f'Duplicate {key}: {k}')
        records[k]=r
    return records


def select_pilot(s,m):
    """Three deliberately distinct configurations per layout, no risk selection."""
    jobs=[]
    for i,(layout,g) in enumerate(s.groupby('layout',sort=True)):
        base=g[g.baseline.astype(str).str.lower()=='true']
        if len(base)!=1: raise ValueError(f'{layout}: expected one baseline')
        b=base.iloc[0]
        # Threshold-only upgrade: same opening and floor area, 6 mm threshold.
        mid=g[(abs(g.room_area_m2-b.room_area_m2)<EPS)&(abs(g.min_modeled_opening_m-b.min_modeled_opening_m)<EPS)&(abs(g.max_threshold_m-.006)<EPS)]
        if len(mid)!=1: raise ValueError(f'{layout}: threshold-only case ambiguous')
        # Select maximum modeled corridor/door width and zero thresholds.
        hi=g.sort_values(['room_area_m2','min_modeled_opening_m','max_threshold_m','candidate_id'],ascending=[False,False,True,True]).iloc[0]
        scenarios=[(b,'reference_scenario','existing','large','existing','intermediate','standard',1.,2.,'manual','none'),
                   (mid.iloc[0],'threshold_and_fixture','toilet','small','secured','low','impact_absorbing',[5.,10.,20.,5.][i%4],1.,'motion','moderate'),
                   (hi,'combined_upgrade','additional','matched','removed','high','impact_absorbing',50.,.5,'continuous','high')]
        for row,label,x4,x10,x11,x9,x12,target,spacing,activation,contrast in scenarios:
            fid=f'{row.candidate_id}_{x4}_{x10}_{x11}'
            mid_id=f'{fid}__{x9}__{x12}'
            if mid_id not in m.index: raise ValueError(f'Missing {mid_id}')
            jobs.append(dict(material_id=mid_id,label=label,target=target,spacing=spacing,activation=activation,contrast=contrast))
    return jobs


def candidate_key(job):
    data={k:job[k] for k in ('material_id','target','spacing','activation','contrast')}
    return 'joint_'+hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:20]


def request_aliases(requests,cid):
    r=requests[(requests.candidate_id==cid)&(requests.target_status=='ATTAINED_MODELED_TARGETS')]
    if r.empty:raise ValueError('No attained structural target mapping')
    aliases=[dict(X1=optional(q.target_corridor_m),X2=optional(q.target_door_m),X3=optional(q.target_max_threshold_m)) for q in r.itertuples(index=False)]
    # Choose a deterministic minimal intervention request, keep all aliases.
    aliases.sort(key=lambda a:(sum(v is not None for v in a.values()),tuple(-1 if v is None else v for v in a.values())))
    return aliases


def validate_segments(saved,actual,L):
    if len(saved)!=len(actual):raise ValueError('Surface partition count differs')
    for a,b in zip(saved,actual):
        if a['surface']!=b['surface'] or any(abs(float(a[k])-float(b[k]))>EPS for k in ('start_m','end_m','length_m')):raise ValueError('Surface interval differs')
    if not actual or abs(sum(x['length_m'] for x in actual)-L)>EPS:raise ValueError('Incomplete route partition')


def run_case(job, s, m, requests, features, partitions, out, engine, pr):
    key=candidate_key(job); dest=out/'candidates'/key; dest.mkdir(parents=True,exist_ok=True)
    mr=m.loc[job['material_id']]; cid=mr.structural_id; fid=mr.fixture_design_id; rid=mr.route_id
    sr=s.loc[cid]; feat=features[fid]; part=partitions[fid]
    cp=STRUCT/'configs'/f'{cid}.yaml';rp=STRUCT/'routes'/f'{cid}.json';ip=STRUCT/'ifc'/f'{cid}.ifc';mp=FIX/'routes'/f'{rid}.json'
    h=hashlib.sha256(cp.read_bytes()+rp.read_bytes()).hexdigest(); model=json.loads(mp.read_text()); cfg=yaml.safe_load(cp.read_text())
    if not (sr.status==sr.ifc_status==mr.status==model['status']==feat['status']=='PASS'):raise ValueError('Upstream failure')
    if not (h==model['source_sha256']==feat['source_sha256']==part['source_sha256']):raise ValueError('Source hash mismatch')
    if not (model['route_id']==feat['route_id']==part['route_id']==rid and part['structural_id']==cid and model['units']==feat['units']==part['units']=='m'):raise ValueError('Route identity/units mismatch')
    line=shape(model['route']);free=shape(model['free']); L=line.length
    if not free.is_valid or not free.covers(line) or line.distance(free.boundary)<model['radius_m']-EPS:raise ValueError('Insufficient clearance')
    if abs(L-float(mr.route_length_m))>EPS:raise ValueError('Material route length mismatch')
    segments=mat.segment_route(line,cfg,feat);validate_segments(part['segments'],segments,L)
    material=mat.material_design(fid,segments,mr.X9,mr.X12)
    for field in ('hard_floor_static_mu','hard_floor_force_attenuation','hard_floor_peak_force_ratio','hard_floor_route_m','unknown_surface_route_m'):
        if not math.isclose(float(mr[field]),material[field],abs_tol=EPS):raise ValueError('Material mismatch: '+field)
    # Use the actual candidate IFC and actual furnished scene, never baseline profiles.
    geom,tops=light.geometry(cfg,model,feat,ip,engine)
    d,pts,flag=light.sample_route(line,tops)
    ds,xy=light.positions(line,free,job['spacing'])
    contrast=job['contrast'];target=job['target']; delay=light.DELAYS[job['activation']]
    dark=light.trace(light.scene_text(geom,contrast,[],0.,engine),dest/'dark',pts,engine,pr)
    if dark.max()>1e-6:raise ValueError('Dark control failed')
    ref=light.trace(light.scene_text(geom,contrast,xy,light.REF_FLUX,engine),dest/'reference',pts,engine,pr)
    required,flux=light.flux_for_target(target,light.mean_on_route(d,ref)); predicted=ref*flux/light.REF_FLUX
    actual=light.trace(light.scene_text(geom,contrast,xy,flux,engine),dest/'installed',pts,engine,pr)
    expected_mean=light.mean_on_route(d,predicted); achieved=light.mean_on_route(d,actual)
    err=abs(achieved-expected_mean)/max(expected_mean,1e-12)
    nrmse=float(np.sqrt(np.mean((actual-predicted)**2))/max(expected_mean,1e-12))
    if err>.05 or nrmse>.10:raise ValueError(f'Retrace disagreement: mean={err}, nrmse={nrmse}')
    target_status='ATTAINED' if abs(achieved-target)<=.05*target else 'TARGET_NOT_ATTAINED'
    if not np.isfinite(actual).all() or achieved<=0:raise ValueError('Invalid light profile')
    # Preserve pointwise active illumination and separate activation model for E02/E03.
    pd.DataFrame(dict(distance_m=d,x_m=pts[:,0],y_m=pts[:,1],sensor_z_m=pts[:,2],on_raised_feature=flag,reference_lux=ref,predicted_lux=predicted,active_lux=actual)).to_csv(dest/'route_illuminance.csv',index=False)
    aliases=request_aliases(requests,cid)
    variables=dict(**aliases[0],X4=mr.X4,X5=target,X6=job['spacing'],X7=job['activation'],X8=contrast,X9=mr.X9,X10=mr.X10,X11=mr.X11,X12=mr.X12)
    actual_structure=dict(min_sampled_corridor_m=optional(sr.min_sampled_corridor_m),min_modeled_opening_m=float(sr.min_modeled_opening_m),max_threshold_m=float(sr.max_threshold_m),room_area_m2=float(sr.room_area_m2))
    # Screen only modeled dimensions, including newly raised floor features.
    rules=structural.evidence(cfg,free,line)
    for o in feat['floor_features']:
        height=float(o['z_max_m']-o['z_min_m'])
        rules.append(dict(rule='303.2/303.3',feature=o['name'],value_m=height,reference_m=structural.VERT_MAX,status='MEETS_MODELED_DIMENSION' if height<=structural.VERT_MAX+EPS else 'BELOW_REFERENCE_REQUIREMENT',note='Assumed vertical prism; no bevel modeled; no installed-product or applicability evidence.'))
    below=sum(r['status'] in ('BELOW_REFERENCE','BELOW_REFERENCE_REQUIREMENT') for r in rules)
    unknown=sum(r['status'] in ('UNKNOWN','NOT_EVALUATED') for r in rules)
    pd.DataFrame(rules).to_csv(dest/'rule_evidence.csv',index=False)
    record=dict(schema_version=1,candidate_id=key,label=job['label'],layout=mr.layout,structural_id=cid,fixture_design_id=fid,material_id=job['material_id'],variables=variables,structural_request_aliases=aliases,effective_structure=actual_structure,units='m',route=model['route'],free=model['free'],radius_m=model['radius_m'],route_length_m=L,clearance_m=line.distance(free.boundary),objects=model['objects'],floor_features=feat['floor_features'],doorways=cfg['doors'],surface_segments=segments,material=material,lighting=dict(target_status=target_status,profile='route_illuminance.csv',profile_method='RETRACED_AT_SELECTED_TARGET',sources=[dict(x_m=x,y_m=y,z_m=engine.SOURCE_HEIGHT,arc_distance_m=float(v),flux_lm=flux) for (x,y),v in zip(xy,ds)],required_flux_per_source_lm=required,installed_flux_per_source_lm=flux,total_flux_lm=flux*len(xy),active_mean_lux=achieved,active_min_lux=float(actual.min()),active_uniformity=float(actual.min()/achieved),mean_relative_error=err,normalized_rmse=nrmse,dark_max_lux=float(dark.max()),activation_delay_s=delay,feature_reflectance=light.REFLECTANCE[contrast],reference_speed_mps=light.SPEED,**light.exposure(d,actual,delay)),accessibility=dict(status='PARTIAL_REFERENCE_SCREEN_ONLY',below_reference_count=below,unknown_or_not_evaluated_count=unknown,full_compliance='UNKNOWN'),input_sha256={str(p):sha(p) for p in (cp,rp,ip,mp)},limitations='Synthetic scenario; no construction/electrical feasibility, installed door evidence, clinical validation, full compliance, fixture-inclusive IFC or real-plan retrofits; floor friction and attenuation are scenarios; non-hard-floor properties unknown; no fall or injury probability.')
    write(dest/'candidate.json',record)
    return dict(candidate_id=key,label=job['label'],layout=mr.layout,material_id=job['material_id'],**variables,status='PASS',target_status=target_status,route_length_m=L,clearance_m=record['clearance_m'],source_count=len(xy),total_flux_lm=flux*len(xy),active_mean_lux=achieved,active_min_lux=float(actual.min()),mean_relative_error=err,normalized_rmse=nrmse,hard_floor_fraction=material['hard_floor_fraction'],below_reference_count=below,unknown_count=unknown,full_compliance='UNKNOWN')


def self_test():
    from shapely.geometry import LineString,box
    d=[dict(start_m=0.,end_m=2.,length_m=2.,surface='hard_floor')]
    validate_segments(d,d,2.)
    try:validate_segments(d,[dict(d[0],surface='rug')],2.)
    except ValueError:pass
    else:raise AssertionError('Mismatch accepted')
    j=dict(material_id='a',label='a',target=10.,spacing=1.,activation='motion',contrast='moderate')
    assert candidate_key(j)==candidate_key(dict(j,label='b')) and candidate_key(j)!=candidate_key(dict(j,target=20.))
    r=pd.DataFrame([dict(candidate_id='a',target_status='ATTAINED_MODELED_TARGETS',target_corridor_m=None,target_door_m=.9,target_max_threshold_m=.006),dict(candidate_id='a',target_status='ATTAINED_MODELED_TARGETS',target_corridor_m=None,target_door_m=None,target_max_threshold_m=.006)])
    assert request_aliases(r,'a')[0]==dict(X1=None,X2=None,X3=.006)
    s=pd.DataFrame([dict(layout='layout_A',candidate_id=k,baseline=k=='b',room_area_m2=20.,min_modeled_opening_m=w,max_threshold_m=t) for k,w,t in [('b',.91,.012),('m',.91,.006),('h',1.,0.)]])
    ids=['b_existing_large_existing__intermediate__standard','m_toilet_small_secured__low__impact_absorbing','h_additional_matched_removed__high__impact_absorbing']
    jobs=select_pilot(s,pd.DataFrame(index=ids));assert [j['material_id'] for j in jobs]==ids
    light.self_test();mat.self_test()
    print('[PASS] joint ID determinism, structural aliases, paired selection, partition mismatch rejection')


def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--layout',choices=['A','B','C','D']);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--material-id');p.add_argument('--target',type=float,choices=light.TARGETS,default=10.);p.add_argument('--spacing',type=float,choices=light.SPACINGS,default=1.);p.add_argument('--activation',choices=light.DELAYS,default='motion');p.add_argument('--contrast',choices=light.REFLECTANCE,default='moderate');a=p.parse_args()
    if a.self_test:self_test();return
    import pyradiance as pr
    from saferetrofit.lighting import engine
    if not math.isclose(engine.SOURCE_RADIUS,light.RADIUS):raise ValueError('Source radius mismatch')
    manifest=json.loads((MAT/'summary.json').read_text())
    for path,h in manifest['source_sha256'].items():
        if sha(Path(path))!=h:raise ValueError('E01d source changed: '+path)
    s=pd.read_csv(STRUCT/'candidates.csv');m=pd.read_csv(MAT/'material_candidates.csv').set_index('material_id',drop=False);requests=pd.read_csv(STRUCT/'requested_designs.csv')
    assert s.candidate_id.is_unique and m.index.is_unique
    s=s[(s.status=='PASS')&(s.ifc_status=='PASS')]
    if a.layout:s=s[s.layout.str.startswith('layout_'+a.layout+'_')]
    if a.material_id:
        if a.material_id not in m.index or m.loc[a.material_id,'structural_id'] not in set(s.candidate_id):raise ValueError('Unknown or excluded material ID')
        jobs=[dict(material_id=a.material_id,label='on_demand',target=a.target,spacing=a.spacing,activation=a.activation,contrast=a.contrast)]
    else:jobs=select_pilot(s,m)
    if not jobs:raise ValueError('No jobs')
    features=read_jsonl(FIX/'candidate_features.jsonl','design_id');parts=read_jsonl(MAT/'route_surface_segments.jsonl','fixture_design_id');s=s.set_index('candidate_id',drop=False)
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    write(out/'requested_jobs.json',jobs)
    rows=[]
    for job in jobs:
        try:r=run_case(job,s,m,requests,features,parts,out,engine,pr)
        except Exception as exc:r=dict(candidate_id=candidate_key(job),material_id=job['material_id'],label=job['label'],status='ERROR',error=repr(exc))
        rows.append(r);print(r['candidate_id'],r['status'],r.get('target_status',''),r.get('error',''),flush=True)
    pd.DataFrame(rows).to_csv(out/'integrated_candidates.csv',index=False)
    passed=[r for r in rows if r['status']=='PASS']; targets=Counter(r['target_status'] for r in passed)
    summary=dict(requested=len(jobs),status=dict(Counter(r['status'] for r in rows)),target_status=dict(targets),verified_joint_candidates=len(passed),all_targets_attained=len(passed)==len(jobs) and targets['ATTAINED']==len(jobs),max_mean_relative_error=max((r['mean_relative_error'] for r in passed),default=None),max_normalized_rmse=max((r['normalized_rmse'] for r in passed),default=None),source_sha256={str(p):sha(p) for p in [STRUCT/'candidates.csv',STRUCT/'requested_designs.csv',FIX/'candidate_features.jsonl',MAT/'material_candidates.csv',MAT/'route_surface_segments.jsonl',MAT/'summary.json']},limitations='Joint synthetic pilot only; all selected targets independently retraced; partial reference checks, not compliance certification; no cost or risk model; no ResPlan retrofit, full IFC fixture integration or field validation.')
    write(out/'summary.json',summary);print(json.dumps(summary,indent=2))
    if len(passed)!=len(jobs):raise SystemExit(1)

if __name__=='__main__':main()
