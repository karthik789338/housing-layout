"""SafeRetrofit E00.8 metric correction; place beside resplan_pilot.py.
Uses area-derived estimates, not surveyed dimensions. Original data unchanged.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from shapely.affinity import affine_transform
from shapely.geometry import box, Point, LineString, MultiPolygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
import resplan_pilot as pilot

GROSS_KEYS = ('bedroom','bathroom','living','kitchen','storage','stair',
              'balcony','wall','door','window','front_door')
METHOD = 'listed_gross_area_over_gross_polygon_union'
COMMIT = 'e2b78fe069aee1ab1e1828a612743f308e3c32a7'


def normalize(plan, multiplier=1.0):
    polygons = [p for key in GROSS_KEYS for p in pilot.parts(plan.get(key))]
    if not polygons or any(not p.is_valid for p in polygons):
        raise ValueError('Missing or invalid gross geometry')
    gross = unary_union(polygons)
    area = float(plan['area'])
    if not math.isfinite(area) or area <= 0 or gross.area <= 0:
        raise ValueError('Invalid reference or geometry area')
    xmin, ymin, xmax, ymax = gross.bounds
    scale = math.sqrt(area/gross.area) * multiplier
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid scale')
    transform = [scale,0,0,scale,-scale*xmin,-scale*ymin]
    def convert(value):
        if isinstance(value, BaseGeometry):
            return affine_transform(value, transform)
        if isinstance(value, tuple):
            return tuple(convert(v) for v in value)
        if isinstance(value, list):
            return [convert(v) for v in value]
        return value
    normalized = {k:convert(v) for k,v in plan.items()}
    raw_depth = float(plan.get('wall_depth', float('nan')))
    depth = raw_depth*scale if math.isfinite(raw_depth) else None
    if depth is not None:
        normalized['wall_depth'] = depth
    transformed = affine_transform(gross, transform)
    if not math.isclose(transformed.area, area*multiplier**2, rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError('Scale area consistency failed')
    inner = plan.get('inner')
    alternative = math.sqrt(area/inner.area) if isinstance(inner, BaseGeometry) and inner.area > 0 else None
    meta = dict(scale_method=METHOD, meters_per_raw_unit=scale, scale_multiplier=multiplier,
                raw_gross_area=gross.area, listed_area_m2=area,
                estimated_gross_area_m2=transformed.area,
                estimated_width_m=(xmax-xmin)*scale, estimated_height_m=(ymax-ymin)*scale,
                estimated_wall_depth_m=depth, raw_origin_x=xmin,raw_origin_y=ymin,
                alternative_inner_scale=alternative)
    return normalized,meta


# Keep exactly the existing routing logic, but limit its grid to the
# connected component containing both anchors. Do not alter acceptance rules.
_original_grid = pilot.grid_route

def component_grid(safe,start,goal,step):
    components = [p for p in pilot.parts(safe) if p.covers(start) and p.covers(goal)]
    if not components:
        return None,'DISCONNECTED'
    return _original_grid(components[0],start,goal,step)


def run_plan(plan, radius, multiplier):
    normalized,meta=normalize(plan,multiplier)
    old=pilot.grid_route
    pilot.grid_route=component_grid
    try:
        report,features=pilot.run_plan(normalized,radius,(.1,.05))
    finally:
        pilot.grid_route=old
    # Report full-domain and selected component sizes for diagnosing remaining grid limits.
    rooms,_,_,_,free,_=pilot.prepare(normalized)
    safe,start,goal,_,_,reason=pilot.setup_navigation(rooms,free,radius)
    for tag,step in [('coarse',.1),('fine',.05)]:
        comps=[] if reason else [p for p in pilot.parts(safe) if p.covers(start) and p.covers(goal)]
        if comps:
            x1,y1,x2,y2=comps[0].bounds
            report[f'{tag}_component_grid_cells']=(math.ceil((x2-x1)/step)+1)*(math.ceil((y2-y1)/step)+1)
    return {**meta,**report},features


def self_test():
    pilot.self_test()
    # 3 m rooms, 0.2 m wall, 0.9 m open doorway; area 18.6 m2.
    metric={'id':1,'area':18.6,'wall_depth':.2,'bedroom':box(0,0,3,3),
            'bathroom':box(3.2,0,6.2,3),'door':box(3,1.05,3.2,1.95),
            'wall':unary_union([box(3,0,3.2,1.05),box(3,1.95,3.2,3)])}
    raw={k:affine_transform(v,[20,0,0,20,100,200]) if isinstance(v,BaseGeometry) else v for k,v in metric.items()}
    raw['wall_depth']=4.
    a,_=run_plan(metric,.2,1.); b,_=run_plan(raw,.2,1.)
    assert a['fine_status']==b['fine_status']=='PASS',(a,b)
    assert math.isclose(b['meters_per_raw_unit'],.05,abs_tol=1e-10)
    assert math.isclose(a['fine_length_m'],b['fine_length_m'],abs_tol=1e-7)
    assert math.isclose(b['estimated_wall_depth_m'],.2,abs_tol=1e-10)
    assert math.isclose(b['estimated_gross_area_m2'],18.6,abs_tol=1e-8)
    # Separate faraway polygon cannot make a bent route exceed capacity.
    bent=unary_union([box(0,0,4,1),box(3,0,4,4)])
    domain=MultiPolygon([bent,box(1000,1000,1001,1001)])
    route,status=component_grid(domain,Point(.5,.5),Point(3.5,3.5),.05)
    assert status=='PASS' and bent.covers(LineString(route))
    print('[PASS] metric recovery, translation invariance, area consistency, connected-component grid')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--plots',type=int,default=8)
    parser.add_argument('--scale-multiplier',type=float,default=1.)
    parser.add_argument('--output',default='results/datasets/resplan_metric_pilot')
    args=parser.parse_args()
    if args.self_test: self_test();return
    if not math.isfinite(args.scale_multiplier) or args.scale_multiplier<=0 or args.plots<0:parser.error('Invalid parameters')
    from inspect_resplan import GeometryUnpickler
    root=Path('data/external/ResPlan')
    prior=Path('results/datasets/resplan_pilot/selected_ids.json')
    selection=json.loads(prior.read_text())
    ids=list(map(int,selection['ids'])); radius=float(selection['radius_m'])
    assert selection['split']=='train' and len(set(ids))==len(ids)==50
    assert selection['steps_m']==[.1,.05] and radius==.2
    train=set(map(int,json.loads((root/'split.json').read_text())['train']))
    assert set(ids)<=train
    import subprocess
    commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    assert commit==COMMIT, f'Unexpected ResPlan revision: {commit}'
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    if (out/'pilot_summary.json').exists(): raise FileExistsError('Output already exists; select a new --output directory to preserve results')
    geo=out/'geometry';geo.mkdir(exist_ok=True)
    figs=out/'figures';figs.mkdir(exist_ok=True)
    (out/'selected_ids.json').write_text(json.dumps({**selection,'scale_method':METHOD,'scale_multiplier':args.scale_multiplier,'source_commit':commit},indent=2))
    with (root/'ResPlan.pkl').open('rb') as f: data=GeometryUnpickler(f).load()
    selected=set(ids); plans={int(p['id']):p for p in data if int(p['id']) in selected}
    assert set(plans)==selected
    rows=[]
    for index,pid in enumerate(ids):
        row={'plan_id':pid,'split':'train'}
        try:
            report,features=run_plan(plans[pid],radius,args.scale_multiplier)
        except (ValueError,shapely.errors.GEOSException) as exc:
            row.update(coarse_status='GEOMETRY_REJECTED',fine_status='GEOMETRY_REJECTED',error=str(exc))
        else:
            row.update(report)
            artifact={'type':'FeatureCollection','properties':{'source':'ResPlan','plan_id':pid,'units':'m','metric_estimated':True,'license':'CC BY 4.0','attribution':'Mohamed Abouagour and Eleftherios Garyfallidis, ResPlan','commit':commit,'scale_method':METHOD,'meters_per_raw_unit':report['meters_per_raw_unit'],'raw_origin':[report['raw_origin_x'],report['raw_origin_y']],'scale_multiplier':args.scale_multiplier},'features':features}
            (geo/f'{pid}.geojson').write_text(json.dumps(artifact,allow_nan=False))
            if index<args.plots:pilot.plot(features,figs/f'{pid}.png',pid,row['fine_status'])
        rows.append(row)
        print(f'[{index+1}/{len(ids)}] {pid}: {row["coarse_status"]} / {row["fine_status"]}',flush=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (out/'pilot_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    old={int(r['plan_id']):r['fine_status'] for r in csv.DictReader((prior.parent/'pilot_summary.csv').open())}
    changes=Counter(f'{old[r["plan_id"]]} -> {r["fine_status"]}' for r in rows)
    def stats(key):
        v=[r[key] for r in rows if r.get(key) is not None]
        return {'count':len(v),'min':float(min(v)),'median':float(np.median(v)),'max':float(max(v))} if v else None
    summary={'selected':len(ids),'scale_method':METHOD,'scale_multiplier':args.scale_multiplier,
             'fine_status':dict(Counter(r['fine_status'] for r in rows)),
             'coarse_status':dict(Counter(r['coarse_status'] for r in rows)),
             'resolution_disagreements':sum(r['coarse_status']!=r['fine_status'] for r in rows),
             'old_to_new_fine_status':dict(changes),
             'scale_statistics':stats('meters_per_raw_unit'),'wall_depth_m':stats('estimated_wall_depth_m'),
             'fine_route_length_m':stats('fine_length_m'),'fine_component_grid_cells':stats('fine_component_grid_cells'),
             'paired_length_change_pct':stats('length_change_pct')}
    (out/'pilot_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
