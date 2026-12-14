"""E02b: occupant-specific route recovery with fixed retrofit installation.
Run from SafeRetrofit root. Preserve E01/E02a. No actual fall probabilities.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from shapely.geometry import Point, LineString, shape, mapping, box

# E01 and E02 scripts installed in neighboring experiment directories.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'E01'))
import e01_fixture_pilot as fixture
import e01_material_pilot as material
import e01_lighting_pilot as light
import e02_gait_pilot as gait

ROOT = Path('results/E01/integrated_pilot')
OUT = Path('results/E02/route_pilot')
FEATURES = Path('results/E01/fixture_pilot/candidate_features.jsonl')
EPS = 1e-7


def choose_route(free, original, radius, grid, step):
    """Retain verified path when feasible; otherwise keep endpoints fixed."""
    clearance = original.distance(free.boundary)
    if free.covers(original) and clearance >= radius + fixture.MARGIN - EPS:
        return 'RETAINED', original
    status, line, _ = fixture.clearance_route(
        free, Point(original.coords[0]), Point(original.coords[-1]),
        grid, radius=radius, step=step)
    if status != 'PASS':
        return status, None
    if (not free.covers(line) or line.distance(free.boundary) < radius + fixture.MARGIN - EPS):
        # Polygonal buffer arcs may slightly underapproximate circular clearance.
        # Retry with a conservative 0.2 mm extra erosion, then check exact distance.
        status, line, _ = fixture.clearance_route(
            free, Point(original.coords[0]), Point(original.coords[-1]),
            grid, radius=radius+.0002, step=step)
        if status != 'PASS' or not free.covers(line) or line.distance(free.boundary) < radius + fixture.MARGIN - EPS:
            return 'SWEEP_FAILED', None
    if (Point(line.coords[0]).distance(Point(original.coords[0])) > EPS or
        Point(line.coords[-1]).distance(Point(original.coords[-1])) > EPS):
        raise ValueError('Route endpoints changed')
    return 'REPLANNED', line


def route_features(c, feat, line):
    """Recompute crossings from physical features, never old arc coordinates."""
    if feat['design_id'] != c['fixture_design_id'] or feat['status'] != 'PASS' or feat['units'] != 'm':
        raise ValueError('Fixture identity or status mismatch')
    if feat['floor_features'] != c['floor_features']:
        raise ValueError('Fixture geometry mismatch')
    updated = dict(feat)
    updated['transition_intervals_m'] = fixture.route_intervals(line, shape(feat['transition_interface']))
    rugs = [shape(o['footprint']) for o in c['floor_features'] if o['name'] == 'rug_proxy']
    if len(rugs) > 1:
        raise ValueError('Unexpected multiple rugs')
    updated['rug_intervals_m'] = fixture.route_intervals(line, rugs[0]) if rugs else []
    segments = material.segment_route(line, {'doors': c['doorways']}, updated)
    ends, known = gait.validate_partition(segments, line.length)
    tops = [(shape(o['footprint']), float(o['z_max_m'])) for o in c['floor_features']]
    for d in c['doorways']:
        if float(d['threshold_m']) > 0:
            tops.append((material.threshold_footprint(d), float(d['threshold_m'])))
    return updated, segments, ends, known, tops


def read_features(path):
    result = {}
    for text in path.read_text().splitlines():
        obj = json.loads(text)
        if obj['design_id'] in result:
            raise ValueError('Duplicate feature record')
        result[obj['design_id']] = obj
    return result


def trace_fixed_installation(folder, points):
    # Octrees already verified by E01e. Do NOT reposition or rescale luminaires.
    from saferetrofit.lighting import engine
    paths = [folder / 'installed.oct', folder / 'dark.oct']
    for p in paths:
        if not p.is_file() or p.stat().st_size == 0:
            raise ValueError(f'Missing E01 octree: {p}')
    active, dark = [np.asarray(engine.trace_illuminance(p, points, ambient_bounces=2), float) for p in paths]
    for arr in (active, dark):
        if arr.shape != (len(points),) or not np.isfinite(arr).all() or np.any(arr < 0):
            raise ValueError('Invalid retraced illumination')
    if dark.max() > 1e-6:
        raise ValueError('Darkness control failed')
    return active, float(dark.max()), {str(p):gait.digest(p) for p in paths}


def update_env(env, line, feat, mode, folder, trace=trace_fixed_installation):
    c=env['c']; L=line.length
    updated, segments, ends, known, tops = route_features(c,feat,line)
    if mode == 'RETAINED':
        original=pd.read_csv(folder / c['lighting']['profile'])
        d=original.distance_m.to_numpy(float)
        pts=original[['x_m','y_m','sensor_z_m']].to_numpy(float)
        lux=original.active_lux.to_numpy(float)
        flag=original.on_raised_feature.to_numpy()
        dark=float(c['lighting']['dark_max_lux']); hashes={}
        if ends.shape != env['ends'].shape or not np.allclose(ends,env['ends'],atol=EPS,rtol=0) or not np.array_equal(known,env['known']):
            raise ValueError('Retained-route material mismatch')
    else:
        d,pts,flag=light.sample_route(line,tops)
        lux,dark,hashes=trace(folder,pts)
    if abs(d[-1]-L)>EPS or np.any(np.diff(d)<=0):
        raise ValueError('New route sample mismatch')
    clearance=line.distance(shape(c['free']).boundary)
    e=dict(env,L=L,clearance=clearance,ends=ends,known=known,d=d,lux=lux)
    profile=pd.DataFrame(dict(distance_m=d,x_m=pts[:,0],y_m=pts[:,1],sensor_z_m=pts[:,2],on_raised_feature=flag,active_lux=lux))
    return e, updated, segments, profile, dark, hashes


def self_test():
    from resplan_pilot import grid_route
    domain=box(0,0,4,1.6).union(box(2.4,0,4,4))
    old=LineString([(0.5,.7),(2.42,.7),(2.6,2.1),(3.1,3.4)])
    assert domain.covers(old) and old.distance(domain.boundary)<.35
    status,new=choose_route(domain,old,.35,grid_route,.05)
    assert status=='REPLANNED' and new.distance(domain.boundary)>=.35
    assert list(new.coords)[0]==list(old.coords)[0] and list(new.coords)[-1]==list(old.coords)[-1]
    assert choose_route(domain,new,.2,grid_route,.05)[0]=='RETAINED'
    assert choose_route(domain,old,.8,grid_route,.05)[0]=='NO_ANCHOR_CLEARANCE'
    d=box(0,0,2,2).union(box(3,0,5,2)); bad=LineString([(1,1),(4,1)])
    assert choose_route(d,bad,.2,grid_route,.05)[0]=='DISCONNECTED'
    c=dict(fixture_design_id='f',floor_features=[dict(name='rug_proxy',footprint=mapping(box(1,-.2,1.5,.2)),z_max_m=.012)],doorways=[dict(center=[2,0],width=1.,orientation='vertical',threshold_m=.006)])
    feat=dict(design_id='f',status='PASS',units='m',floor_features=c['floor_features'],transition_interface=mapping(box(3,-.2,3.1,.2)))
    l1=LineString([(0,0),(4,0)]);l2=LineString([(0,.3),(4,.3)])
    _,s1,_,k1,tops=route_features(c,feat,l1);_,s2,_,k2,_=route_features(c,feat,l2)
    assert any(x['surface']=='rug' for x in s1) and not any(x['surface']=='rug' for x in s2)
    ds,pts,_=light.sample_route(l1,tops)
    assert pts[:,2].max()>.03 and abs(ds[-1]-4)<EPS
    # Mock fixed-light retrace and run inherited gait on the newly sampled route.
    c.update(free=mapping(box(-1,-1,5,1)))
    env=dict(c=c,L=4.,clearance=.5,delay=.5,mu=.3)
    def fake_trace(folder,points):
        return points[:,0]+1,0.,{}
    e,_,_,profile,_,_=update_env(env,l2,feat,'REPLANNED',Path('.'),fake_trace)
    assert np.allclose(profile.active_lux,profile.x_m+1)
    ep=gait.simulate(e,gait.PROFILES['P6'],gait.draws(2026,'test',10,256))
    assert len(ep)==10 and (ep.unknown_floor_contacts+ep.known_floor_contacts==ep.steps).all()
    print('[PASS] route recovery, endpoint preservation, retention, anchor and disconnection status, surface recomputation, sensor elevation, mock retrace and gait integration')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test',action='store_true');ap.add_argument('--input',type=Path,default=ROOT)
    ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--features',type=Path,default=FEATURES)
    ap.add_argument('--layout',choices=list('ABCD'));ap.add_argument('--replicates',type=int,default=1000)
    ap.add_argument('--seed',type=int,default=2026);ap.add_argument('--step',type=float,default=.05)
    ap.add_argument('--max-steps',type=int,default=256);a=ap.parse_args()
    if a.self_test:
        # AWS path; local self-test can also locate sibling resplan_pilot.py.
        sys.path.insert(0,str(Path('scripts/datasets').resolve()));self_test();return
    if not (0.01<=a.step<=.1 and 1<=a.replicates and 1<=a.max_steps<=4096 and a.replicates*a.max_steps<=5_000_000):
        raise ValueError('Invalid sample/grid parameters')
    grid=fixture.get_grid();table=pd.read_csv(a.input/'integrated_candidates.csv')
    if not table.candidate_id.is_unique:raise ValueError('Duplicate candidates')
    if a.layout:table=table[table.layout.str.startswith('layout_'+a.layout+'_')]
    if table.empty:raise ValueError('No selected candidates')
    features=read_features(a.features);out=a.output;out.mkdir(parents=True,exist_ok=True)
    (out/'episodes').mkdir(exist_ok=True);(out/'routes').mkdir(exist_ok=True)
    rows=[];sensitivity=[];errors=[];hashes={str(p):gait.digest(p) for p in (a.input/'integrated_candidates.csv',a.features)}
    gait.dump(out/'occupant_profiles.json',dict(profiles=gait.PROFILES,source_doi=gait.DOI))
    for _,row in table.iterrows():
        cid=row.candidate_id
        try:
            if row.status!='PASS' or row.target_status!='ATTAINED':raise ValueError('Upstream failure')
            env=gait.load_candidate(a.input,row);hashes.update(env['hashes']);c=env['c']
            feat=features[c['fixture_design_id']];free=shape(c['free']);old=shape(c['route'])
            folder=a.input/'candidates'/cid;z=gait.draws(a.seed,row.layout,a.replicates,a.max_steps)
        except Exception as exc:
            errors.append(dict(candidate_id=cid,profile='',error=repr(exc)))
            for pid in gait.PROFILES:rows.append(dict(candidate_id=cid,layout=row.layout,label=row.label,profile=pid,status='INPUT_ERROR'))
            continue
        cache={}
        for pid,p in gait.PROFILES.items():
            radius=p['radius_m'];meta=dict(candidate_id=cid,layout=row.layout,label=row.label,profile=pid,radius_m=radius,original_clearance_m=env['clearance'],original_route_length_m=env['L'])
            try:
                if radius not in cache:
                    mode,line=choose_route(free,old,radius,grid,a.step)
                    if line is None:cache[radius]=(mode,None)
                    else:cache[radius]=(mode,(line,update_env(env,line,feat,mode,folder)))
                mode,data=cache[radius]
                if data is None:
                    rows.append(dict(**meta,status=mode));print(cid,pid,mode,flush=True);continue
                line,(e,f,segments,profile,dark,hh)=data;hashes.update(hh)
                ep=gait.simulate(e,p,z);stats=gait.summarize(ep)
                ident=f'{cid}_{pid}';dest=out/'routes'/ident;dest.mkdir(exist_ok=True)
                profile.to_csv(dest/'route_illuminance.csv',index=False)
                hard=sum(x['length_m'] for x in segments if x['surface']=='hard_floor')
                mean=light.mean_on_route(e['d'],e['lux'])
                record=dict(schema_version=1,record_type='occupant_route',candidate_id=cid,profile=pid,layout=row.layout,label=row.label,units='m',route_status=mode,radius_m=radius,route=mapping(line),free=c['free'],route_length_m=e['L'],clearance_m=e['clearance'],original_route=c['route'],variables=c['variables'],objects=c['objects'],doorways=c['doorways'],floor_features=c['floor_features'],transition_interface=f['transition_interface'],transition_intervals_m=f['transition_intervals_m'],rug_intervals_m=f['rug_intervals_m'],surface_segments=segments,material=dict(c['material'],hard_floor_route_m=hard,unknown_surface_route_m=e['L']-hard,route_length_m=e['L'],hard_floor_fraction=hard/e['L']),lighting=dict(profile='route_illuminance.csv',installation_sources=c['lighting']['sources'],activation_delay_s=e['delay'],feature_reflectance=c['lighting']['feature_reflectance'],active_mean_lux=mean,active_min_lux=float(e['lux'].min()),dark_max_lux=dark,profile_method='REUSED_IDENTICAL_PATH' if mode=='RETAINED' else 'RETRACED_FIXED_INSTALLATION'),source_candidate_sha256=env['hashes'][str(folder/'candidate.json')],octree_sha256=hh)
                gait.dump(dest/'route.json',record)
                ep.to_csv(out/'episodes'/f'{ident}.csv',index=False)
                details=dict(route_length_m=e['L'],clearance_m=e['clearance'],clearance_surplus_m=e['clearance']-radius,active_mean_lux=mean,active_min_lux=float(e['lux'].min()),hard_floor_fraction=hard/e['L'])
                prev=None
                for mu in (.15,.30,.60):
                    ss=gait.summarize(gait.simulate(e,p,z,mu));n=ss['negative_margin_contacts']
                    if prev is not None and n>prev:raise ValueError('Friction monotonicity failure')
                    prev=n;sensitivity.append(dict(**meta,**details,route_status=mode,test_mu=mu,**ss))
                rows.append(dict(**meta,**details,status=mode,**stats));print(cid,pid,mode,flush=True)
            except Exception as exc:
                errors.append(dict(candidate_id=cid,profile=pid,error=repr(exc)));rows.append(dict(**meta,status='ERROR'));print(cid,pid,'ERROR',repr(exc),flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'route_summary.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(out/'friction_sensitivity.csv',index=False)
    pd.DataFrame(errors,columns=['candidate_id','profile','error']).to_csv(out/'errors.csv',index=False)
    counts=Counter(df.status);report=dict(candidates=len(table),requested_pairs=len(rows),status=dict(counts),replicates_per_feasible_pair=a.replicates,simulated_journeys=(counts['RETAINED']+counts['REPLANNED'])*a.replicates,seed=a.seed,grid_step_m=a.step,friction_sensitivity_rows=len(sensitivity),input_sha256=hashes,limitations='Retain existing route where feasible; otherwise geometric circular-footprint replanning with fixed endpoints and fixed lighting installation; no comfort optimization, aid biomechanics, transfer, return journey, clinical risk or field validation. Unresolved grid search is not proof of inaccessibility.')
    gait.dump(out/'summary.json',report);print(json.dumps({k:v for k,v in report.items() if k!='input_sha256'},indent=2))
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
