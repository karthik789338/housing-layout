"""E08b.4a: fixed-installation Radiance transfer on ResPlan X9/X11 factorial.
Run from SafeRetrofit root. No new measured photometry or clinical validation.
"""
import argparse, csv, hashlib, json, math, sys, tempfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from shapely.geometry import shape, LineString, box, mapping, Point

for p in ('scripts/datasets','experiments/E01'):
    sys.path.insert(0,str(Path.cwd()/p))
import e01_lighting_pilot as light
import resplan_lighting_pilot as rl
from resplan_build_ifc import load_plan

IN=Path('results/E08/resplan_retrofit_pilot')
OUT=Path('results/E08/resplan_lighting_transfer')
RADII=(.2,.25,.35)
NAMES=('B0','X9','X11','X9+X11')
LIMIT=('Dataset-derived unfurnished geometry; assumed optical properties and idealized 2.5 m disk sources. '
       'Source spacing at most 2 m along nominal 0.20 m route, 1 lx active mean target on B0 nominal route only, '
       '2 s simultaneous activation delay, feature reflectance 0.30, two ambient bounces. '
       'Same installed source positions and flux for all variants and occupant radii in a plan; X9 does not change optics. '
       'Rug geometry and sensor height change for X11; not separately calibrated to target. '
       'No measured illumination, glare, doors, furniture, threshold heights, clinical outcomes or full compliance.')

def need(ok,msg):
    if not ok:raise ValueError(msg)
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');t.replace(p)
def table(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def source_check(records):
    hashes=records[0]['source_hashes']
    need(all(r['source_hashes']==hashes for r in records),'Inconsistent source hashes')
    for p,h in hashes.items():need(digest(p)==h,f'Source changed: {p}')
    return hashes

def group(records):
    by=defaultdict(dict)
    for r in records:
        need(r['status']=='PASS' and r['units']=='m' and r['radius_m'] in RADII,'Invalid candidate record')
        rad=r['radius_m']; name=r['intervention'];need(name in NAMES and name not in by[rad],'Duplicate or invalid intervention')
        by[rad][name]=r
    need(.2 in by,'No nominal route')
    for rad,b in by.items():
        need(set(b)==set(NAMES),'Incomplete factorial')
        a=b['B0'];line=shape(a['route']);free=shape(a['free'])
        need(free.is_valid and line.is_valid and free.covers(line) and line.distance(free.boundary)>=rad-1e-7,'Invalid route')
        need(abs(line.length-a['route_length_m'])<=1e-7,'Route length mismatch')
        for name,r in b.items():
            need(r['route']==a['route'] and r['free']==a['free'],'Changed route or free geometry')
            need(r['floor_features']==(a['floor_features'] if name in ('B0','X9') else []),'Incorrect rug geometry')
            need(r['hard_floor_static_mu']==(.6 if name in ('X9','X9+X11') else .3),'Incorrect friction')
    return by

def process(records,folder,engine,pr,trace=light.trace,geometry=rl.make_geometry):
    hashes=source_check(records);by=group(records);a=by[.2]['B0'];model=load_plan(Path(a['geometry_path']));mesh=read(a['mesh_path'])
    need(mesh['layout']==a['layout'] and mesh['units']=='m','Mesh identity mismatch')
    need(model['free'].equals(shape(a['free'])),'Walkable region mismatch')
    line=shape(a['route']);free=shape(a['free']);need(model['route'].equals_exact(line,1e-7),'Nominal route mismatch')
    ds,xy=light.positions(line,free,2.)
    base=geometry(mesh,model,engine)
    rug=a['floor_features'];need(len(rug)==1 and abs(rug[0]['z_max_m']-.012)<1e-9,'Unexpected rug')
    present=base
    for i,o in enumerate(rug):
        for j,face in enumerate(light.prism_faces(o)):present+=engine.polygon(f'rug_{i}_{j}','feature',face)
    geom={'existing':present,'removed':base}
    samples={};tops=[(shape(o['footprint']),o['z_max_m']) for o in rug]
    for mode in geom:
        samples[mode]={rad:light.sample_route(shape(b['B0']['route']),tops if mode=='existing' else []) for rad,b in sorted(by.items())}
    d,p,_=samples['existing'][.2]
    ref=trace(light.scene_text(present,'none',xy,100.,engine),folder/'reference',p,engine,pr)
    required,flux=light.flux_for_target(1.,light.mean_on_route(d,ref))
    rows=[];out=[];profiles={};files={}
    for mode in geom:
        s=samples[mode];allp=np.concatenate([v[1] for v in s.values()])
        dark=trace(light.scene_text(geom[mode],'none',[],0.,engine),folder/f'{mode}_dark',allp,engine,pr)
        need(float(dark.max())<1e-6,'Nonzero dark profile')
        active=trace(light.scene_text(geom[mode],'none',xy,flux,engine),folder/f'{mode}_active',allp,engine,pr)
        offset=0
        for rad,(dist,pts,flag) in s.items():
            v=active[offset:offset+len(dist)];offset+=len(dist)
            mean=light.mean_on_route(dist,v);need(mean>0,'Zero active route illumination')
            if mode=='existing' and rad==.2:need(abs(mean-1.)<=.05,'Baseline target not attained')
            path=folder/f'{mode}_r{int(round(rad*100)):02d}.csv'
            pd.DataFrame(dict(distance_m=dist,x_m=pts[:,0],y_m=pts[:,1],sensor_z_m=pts[:,2],on_raised_feature=flag,active_lux=v)).to_csv(path,index=False)
            files[str(path)]=digest(path)
            info=dict(profile=str(path),profile_sha256=files[str(path)],active_mean_lux=mean,active_min_lux=float(v.min()),active_max_lux=float(v.max()),dark_max_lux=float(dark.max()),activation_delay_s=2.,feature_reflectance=.30,profile_method='FIXED_INSTALLATION_RETRACED',installation_sources=[dict(x_m=x,y_m=y,z_m=engine.SOURCE_HEIGHT,arc_distance_m=float(d0),flux_lm=flux) for d0,(x,y) in zip(ds,xy)],required_flux_per_source_lm=required,installed_flux_per_source_lm=flux,total_flux_lm=flux*len(xy),baseline_target_lux=1.,target_status='ATTAINED' if mode=='existing' and rad==.2 else 'FIXED_INSTALLATION_NOT_RETARGETED')
            profiles[mode,rad]=info
            for name,r in by[rad].items():
                if r['X11']!=mode:continue
                rows.append(dict(plan_id=r['plan_id'],radius_m=rad,candidate_id=r['candidate_id'],intervention=name,status='PASS',profile=str(path),source_count=len(xy),total_flux_lm=flux*len(xy),active_mean_lux=mean,active_min_lux=float(v.min()),target_status=info['target_status']))
                out.append(dict(r,lighting=info))
    need(len(out)==len(records) and len(profiles)==2*len(by),'Output coverage mismatch')
    # All scene inputs/compiled octrees remain on disk, hashed with the profiles.
    for p in folder.iterdir():
        if p.suffix in ('.rad','.oct'):files[str(p)]=digest(p)
    return dict(rows=rows,records=out,files=files,source_hashes=hashes)

def self_test():
    free=box(0,0,6,3);line=LineString([(1,1.5),(5,1.5)]);rug=[dict(footprint=mapping(box(1.4,1.2,2.,1.8)),z_min_m=0.,z_max_m=.012)]
    records=[]
    for rad in RADII:
        for name in NAMES:
            records.append(dict(status='PASS',units='m',radius_m=rad,intervention=name,route=mapping(line),free=mapping(free),route_length_m=4.,floor_features=rug if name in ('B0','X9') else [],hard_floor_static_mu=.6 if name in ('X9','X9+X11') else .3))
    need(len(group(records))==3,'Factorial grouping')
    d,xy=light.positions(line,free,2.);need(len(xy)==3,'Source spacing')
    d,p,flag=light.sample_route(line,[(shape(rug[0]['footprint']),.012)]);need(flag.any() and abs(p[:,2].max()-.042)<1e-12,'Sensor height')
    _,p2,_=light.sample_route(line,[]);need(np.allclose(p2[:,2],.03),'Removed rug sensor height')
    need(light.flux_for_target(1.,5.)==(20.,20.),'Flux scaling')
    bad=[dict(r) for r in records];bad[1]['hard_floor_static_mu']=.3
    try:group(bad)
    except ValueError:pass
    else:raise AssertionError('Incorrect friction accepted')
    print('[PASS] Factorial grouping, route geometry, source placement, sensor heights, flux scaling, invalid assignment rejection')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=IN);ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--limit',type=int);ap.add_argument('--resume',action='store_true');ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:self_test();return
    import pyradiance as pr
    from saferetrofit.lighting import engine
    inp=a.input/'candidate_routes.jsonl';catalog=a.input/'candidate_verification.csv'
    allrows=list(csv.DictReader(catalog.open()));records=[json.loads(x) for x in inp.read_text().splitlines() if x.strip()];ids=list(dict.fromkeys(int(r['plan_id']) for r in allrows));ids=ids[:a.limit] if a.limit else ids
    records=[r for r in records if r['plan_id'] in ids];allrows=[r for r in allrows if int(r['plan_id']) in ids]
    key=lambda r:(int(r['plan_id']),float(r['radius_m']),r['candidate_id'])
    need(len({key(r) for r in records})==len(records) and {key(r) for r in records}=={key(r) for r in allrows if r['status']=='PASS'},'Candidate catalog mismatch')
    by=defaultdict(list)
    for r in records:by[r['plan_id']].append(r)
    manifest=dict(inputs={str(p):digest(p) for p in (inp,catalog)},code={str(Path(m.__file__)):digest(m.__file__) for m in (light,rl,engine)},script_sha256=digest(__file__),ids=ids,limitations=LIMIT)
    a.output.mkdir(parents=True,exist_ok=True);mf=a.output/'manifest.json'
    if mf.exists():need(a.resume and read(mf)==manifest,'Use --resume with identical inputs or a new output directory')
    else:need(not a.resume,'No manifest to resume');write(mf,manifest)
    rows=[];out=[];errors=[]
    for pid in ids:
        if not by[pid]:continue
        folder=a.output/'plans'/str(pid);folder.mkdir(parents=True,exist_ok=True);cp=folder/'checkpoint.json'
        if cp.exists():
            q=read(cp);need(source_check(by[pid])==q['source_hashes'],'Checkpoint source mismatch')
            for path,h in q['files'].items():need(digest(path)==h,'Checkpoint artifact changed')
            need({key(r) for r in q['records']}=={key(r) for r in by[pid]},'Checkpoint coverage changed')
        else:
            try:q=process(by[pid],folder,engine,pr);write(cp,q)
            except Exception as e:
                errors.append(dict(plan_id=pid,error=repr(e)));print(pid,'FAIL',repr(e),flush=True);continue
        rows.extend(q['rows']);out.extend(q['records']);print(pid,'PASS',len(q['records']),flush=True)
    got={key(r) for r in rows}
    for r in allrows:
        if key(r) not in got:rows.append(dict(plan_id=int(r['plan_id']),radius_m=float(r['radius_m']),candidate_id=r['candidate_id'],intervention=r['intervention'],status='LIGHTING_FAILED' if r['status']=='PASS' else r['status']))
    need(len(rows)==len(allrows),'Final coverage mismatch')
    table(a.output/'lighting_verification.csv',rows);table(a.output/'errors.csv',errors or [dict(plan_id='',error='')])
    with (a.output/'illuminated_candidate_routes.jsonl').open('w') as f:
        for r in out:f.write(json.dumps(r,allow_nan=False)+'\n')
    summary=dict(selected_plans=len(ids),eligible_plans=len([p for p in ids if by[p]]),lighting_passed_plans=len({r['plan_id'] for r in out}),requested_candidate_routes=len(allrows),eligible_candidate_routes=len(records),status=dict(Counter(r['status'] for r in rows)),unique_profiles=len({r['lighting']['profile'] for r in out}),baseline_targets_attained=sum(r['intervention']=='B0' and r['radius_m']==.2 for r in out),failed_plans=errors,limitations=LIMIT)
    write(a.output/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
