"""SafeRetrofit E01a: structural retrofit candidates and limited dimensional screening.
Run from project root; never overwrites baseline housing configs or models.
Targets are minimum clear widths (X1/X2) and maximum threshold height (X3).
All dimensions in meters. Reference screening, not a legal compliance determination.
"""
import argparse
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from shapely.geometry import LineString, Point, Polygon, box, shape
from shapely.ops import unary_union

OUT = Path('results/E01/structural_pilot')
EPS = 1e-7
# ADA published metric reference dimensions (not applicability determinations).
WALK_MIN = .915
DOOR_MIN = .815
VERT_MAX = .00635
REGISTRY = {
    'X1': {'name':'corridor minimum clear width (m)', 'levels':[.915,1.05,1.20], 'stage':'E01a: B/C templates only'},
    'X2': {'name':'minimum modeled doorway opening (m)', 'levels':[.815,.900,1.000], 'stage':'E01a: synthetic'},
    'X3': {'name':'maximum vertical threshold height (m)', 'levels':[0,.003,.006,.012], 'stage':'E01a: synthetic'},
    'X4': {'name':'grab-bar configuration', 'levels':['existing','toilet','additional'], 'stage':'pending fixture geometry and support model'},
    'X5': {'name':'target path illuminance (lux)', 'levels':[1,5,10,20,50], 'stage':'pending luminaire sizing and Radiance verification'},
    'X6': {'name':'luminaire spacing (m)', 'levels':[.5,1,2], 'stage':'pending lighting generator'},
    'X7': {'name':'lighting activation', 'levels':['manual','motion','continuous'], 'stage':'pending time-dependent lighting'},
    'X8': {'name':'edge contrast', 'levels':['none','moderate','high'], 'stage':'pending material and visibility model'},
    'X9': {'name':'floor friction', 'levels':None, 'stage':'pending measured/material-specific friction distributions'},
    'X10': {'name':'floor transition', 'levels':['matched','small','large'], 'stage':'pending material/height transition model'},
    'X11': {'name':'rug configuration', 'levels':['existing','secured','removed'], 'stage':'pending rug geometry and material model'},
    'X12': {'name':'underlayment', 'levels':['standard','impact_absorbing'], 'stage':'pending injury severity model'},
}


def fingerprint(cfg):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True,allow_nan=False).encode()).hexdigest()


def mutate(base, x1, x2, x3, thickness):
    c=copy.deepcopy(base)
    rooms={s['name']:s for s in c['spaces']}
    doors={d['name']:d for d in c['doors']}
    layout=base['name']
    def widen_y(room, target):
        w=max(room['h'],target+thickness)
        if w>room['h']+EPS:
            room['y']=round(room['y']-(w-room['h'])/2,9)
            room['h']=round(w,9)
    if x1 is not None:
        if layout=='layout_B_straight_hall':
            widen_y(rooms['hall'],x1)
        elif layout=='layout_C_turning_corridor':
            a,b=rooms['hall_1'],rooms['hall_2']
            if x1+thickness>min(a['h'],b['w'])+EPS:
                old_top=b['y']+b['h']
                widen_y(a,x1)
                w=max(b['w'],x1+thickness)
                b['x']=round(b['x']-(w-b['w'])/2,9)
                b['w']=round(w,9)
                b['y']=min(b['y'],a['y'])
                b['h']=round(old_top-b['y'],9)
                a['w']=round(b['x']-a['x'],9)
                doors['d_h1_h2']['center'][0]=b['x']
        else:
            raise ValueError('X1 has no implemented widening template for '+layout)
    for door in doors.values():
        if x2 is not None: door['width']=max(door['width'],x2)
        if x3 is not None: door['threshold_m']=min(door['threshold_m'],x3)
    return c


def intervals(line, domain, center):
    """Length of connected line interval containing center (not total disjoint length)."""
    g=line.intersection(domain)
    parts=[g] if g.geom_type=='LineString' else list(getattr(g,'geoms',[]))
    matches=[p.length for p in parts if p.geom_type=='LineString' and p.distance(center)<=EPS]
    return max(matches,default=0.)


def evidence(cfg, free, route):
    rows=[]
    def add(rule, feature, value, reference, status, note):
        rows.append(dict(rule=rule,feature=feature,value_m=value,reference_m=reference,status=status,note=note))
    def minimum(rule, feature, value, reference, note, proxy=False):
        # A near-equality floating-point tolerance, not a construction tolerance.
        status=('PROXY_MEETS' if proxy else 'MEETS_MODELED_DIMENSION') if value+EPS>=reference else 'BELOW_REFERENCE'
        add(rule,feature,value,reference,status,note)
    for s in cfg['spaces']:
        if s['type'] not in {'hall','corridor'} and s['name'] not in {'hall','hall_1','hall_2'}: continue
        x,y,w,h=[s[k] for k in ('x','y','w','h')]
        along_x=s['name']!='hall_2'
        vals=[]
        for fraction in (.25,.5,.75):
            if along_x:
                p=Point(x+w*fraction,y+h/2); line=LineString([(p.x,y),(p.x,y+h)])
            else:
                p=Point(x+w/2,y+h*fraction); line=LineString([(x,p.y),(x+w,p.y)])
            vals.append(intervals(line,free,p))
        minimum('403.5.1',s['name'],min(vals),WALK_MIN,'Three straight cross-sections; no continuous width/turn/narrow-segment exception test',True)
    if not any(r['rule']=='403.5.1' for r in rows):
        add('403.5.1','route',None,WALK_MIN,'NOT_EVALUATED','No dedicated corridor template; room/closet route width not assessed')
    for d in cfg['doors']:
        x,y=d['center']; w=d['width']; p=Point(x,y)
        if d['orientation']=='vertical': line=LineString([(x,y-w/2),(x,y+w/2)])
        else: line=LineString([(x-w/2,y),(x+w/2,y)])
        opening=intervals(line,free,p)
        minimum('404.2.3_opening_proxy',d['name'],opening,DOOR_MIN,'Modeled unobstructed opening; actual door leaf/stops/hardware unknown',True)
        add('404.2.3',d['name'],None,DOOR_MIN,'UNKNOWN','Actual clear width with installed door not established')
        t=float(d['threshold_m'])
        # Exporter models a rectangular solid: no bevel is present.
        add('303.2/303.3/404.2.5',d['name'],t,VERT_MAX,'MEETS_MODELED_DIMENSION' if t<=VERT_MAX+EPS else 'BELOW_REFERENCE_REQUIREMENT','Vertical box; above vertical limit requires bevel or other valid transition; no exceptions assumed')
    for rule,note in [('404.2.4','Door operation, swing and maneuvering clearance'),('304','Turning space'),('302','Stable, firm, slip-resistant surface evidence'),('604.5/609','Fixture-specific grab-bar placement and structural capacity')]:
        add(rule,'layout',None,None,'UNKNOWN',note)
    add('route_clearance_proxy','route',float(route.distance(free.boundary)),None,'MEASURED_PROXY','Centerline clearance radius, NOT accessible route width or wheelchair maneuvering')
    return rows


def project_geometry(cfg):
    from saferetrofit.housing.core import shortest_route
    from saferetrofit.housing.geometry import wall_segments,solid_wall_footprint,validate_geometry
    r=shortest_route(cfg)
    validate_geometry(cfg,r)
    line=LineString(r['waypoints'])
    walls=unary_union([solid_wall_footprint(w) for w in wall_segments(cfg)])
    rooms=unary_union([box(s['x'],s['y'],s['x']+s['w'],s['y']+s['h']) for s in cfg['spaces']])
    free=rooms.difference(walls)
    if not free.is_valid or free.is_empty or line.difference(free).length>EPS:
        raise ValueError('Invalid or obstructed centerline')
    return r,line,walls,free


def verify_ifc(cfg,path,walls):
    import ifcopenshell
    import ifcopenshell.geom
    from saferetrofit.housing.ifc_export import export_ifc
    export_ifc(cfg,path)
    f=ifcopenshell.open(str(path))
    settings=ifcopenshell.geom.settings();settings.set('use-world-coords',True);settings.set('weld-vertices',True)
    # Keep shape result alive while copying mesh arrays (IfcOpenShell ownership).
    def verts_faces(e):
        result=ifcopenshell.geom.create_shape(settings,e)
        return np.array(result.geometry.verts,float).reshape(-1,3).copy(),np.array(result.geometry.faces,int).reshape(-1,3).copy()
    assert len(f.by_type('IfcSpace'))==len(cfg['spaces'])
    assert len(f.by_type('IfcDoor'))==len(cfg['doors'])
    assert len(f.by_type('IfcOpeningElement'))==len(cfg['doors'])
    assert len(f.by_type('IfcRelVoidsElement'))==len(cfg['doors'])
    assert len(f.by_type('IfcRelFillsElement'))==len(cfg['doors'])
    widths=[]
    for e in f.by_type('IfcOpeningElement'):
        v,_=verts_faces(e); widths.append(float(np.ptp(v[:,:2],axis=0).max()))
    assert np.allclose(sorted(widths),sorted(d['width'] for d in cfg['doors']),rtol=0,atol=1e-5)
    heights=[]
    for e in f.by_type('IfcBuildingElementProxy'):
        if e.Representation:
            v,_=verts_faces(e); heights.append(float(np.ptp(v[:,2])))
    expected=sorted(d['threshold_m'] for d in cfg['doors'] if d['threshold_m']>0)
    assert len(heights)==len(expected) and np.allclose(sorted(heights),expected,rtol=0,atol=1e-6)
    bottom=[]
    for e in f.by_type('IfcWall'):
        v,faces=verts_faces(e)
        for face in faces:
            t=v[face]
            if np.max(np.abs(t[:,2]))<1e-6:
                p=Polygon(t[:,:2]);
                if p.area>0: bottom.append(p)
    assert bottom,'No wall bottom faces'
    delta=unary_union(bottom).symmetric_difference(walls).area
    if delta>max(1e-5,walls.area*1e-5): raise ValueError(f'IFC wall footprint discrepancy {delta}')
    return delta


def real_baseline():
    root=Path('results/datasets/resplan_3d_pilot')
    ifc=pd.read_csv(root/'ifc_verification.csv'); blend=pd.read_csv(root/'blender_verification.csv')
    selected=json.loads((root/'selection.json').read_text())['selected_ids']
    eligible=set(ifc.loc[ifc.status=='PASS','plan_id']) & set(blend.loc[blend.status=='PASS','plan_id'])
    rows=[]
    for pid in selected:
        if pid not in eligible:
            rows.append(dict(plan_id=pid,status='EXCLUDED',reason='IFC or Blender not verified'));continue
        try:
            data=json.loads((Path('results/datasets/resplan_topology_pilot/geometry')/f'{pid}.geojson').read_text())
            assert data['properties']['units']=='m' and data['properties']['metric_estimated'] is True
            fs=[(f['properties'],shape(f['geometry'])) for f in data['features']]
            free,=[g for p,g in fs if p['layer']=='walkable']; route,=[g for p,g in fs if p['layer']=='route' and p['resolution']=='fine']
            assert free.is_valid and free.covers(route)
            doors=[g for p,g in fs if p['layer']=='door' and p['accepted'] and g.intersection(route).length>EPS]
            rows.append(dict(plan_id=pid,status='MEASURED_PROXY',route_length_m=route.length,route_min_radial_clearance_m=route.distance(free.boundary),route_intersected_accepted_door_polygons=len(doors),route_width_rule='UNKNOWN',door_clear_width_rule='UNKNOWN',threshold_rule='UNKNOWN',reason='Estimated metric geometry; no door leaves, threshold heights or continuous width measurement'))
        except Exception as e: rows.append(dict(plan_id=pid,status='ERROR',reason=repr(e)))
    return rows


def self_test():
    b=dict(name='layout_B_straight_hall',units='m',spaces=[dict(name='hall',type='hall',x=4.,y=1.4,w=2.2,h=1.2)],doors=[dict(name='d',width=.91,threshold_m=.012,center=[4.,2.],orientation='vertical')])
    old=fingerprint(b); new=mutate(b,1.2,1.,.003,.12)
    assert fingerprint(b)==old and abs(new['spaces'][0]['h']-1.32)<EPS
    assert new['doors'][0]['width']==1. and new['doors'][0]['threshold_m']==.003
    assert fingerprint(mutate(b,.915,.815,.012,.12))==old
    c=dict(name='layout_C_turning_corridor',spaces=[dict(name='hall_1',x=4.,y=1.4,w=1.8,h=1.2),dict(name='hall_2',x=5.8,y=1.4,w=1.2,h=2.4)],doors=[dict(name='d_h1_h2',width=.91,threshold_m=0,center=[5.8,2.],orientation='vertical')])
    c2=mutate(c,1.2,1.,.006,.12);a,h=c2['spaces']
    assert abs(a['x']+a['w']-h['x'])<EPS and abs(h['y']+h['h']-3.8)<EPS
    assert abs(c2['doors'][0]['center'][0]-h['x'])<EPS
    assert c2['doors'][0]['threshold_m']==0
    domain=box(0,0,10,1).difference(box(4,.6,6,1))
    assert abs(intervals(LineString([(5,0),(5,1)]),domain,Point(5,.5))-.6)<EPS
    r=evidence(b,box(3.5,1.46,6.2,2.54),LineString([(4.1,2),(6,2)]))
    assert any(row['rule']=='404.2.3' and row['status']=='UNKNOWN' for row in r)
    assert any(row['rule'].startswith('303') and row['status']=='BELOW_REFERENCE_REQUIREMENT' for row in r)
    b0=mutate(b,None,None,0,.12)
    assert any(row['rule'].startswith('303') and row['status']=='MEETS_MODELED_DIMENSION' for row in evidence(b0,box(3.5,1.46,6.2,2.54),LineString([(4.1,2),(6,2)])))
    print('[PASS] immutable baseline, B/C widening, non-worsening caps, cross-section measurement, missing door evidence, vertical threshold screening')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--skip-ifc',action='store_true');args=ap.parse_args()
    if args.self_test: self_test();return
    from saferetrofit.housing.geometry import WALL_THICKNESS
    out=args.output
    for d in ('configs','ifc','routes'): (out/d).mkdir(parents=True,exist_ok=True)
    (out/'variable_registry.json').write_text(json.dumps(REGISTRY,indent=2))
    rows=[]; requests=[]; rules=[]
    paths=sorted(Path('configs/housing').glob('layout_*.yaml')); assert len(paths)==4
    for path in paths:
        base=yaml.safe_load(path.read_text()); original=fingerprint(base); seen={}
        x1=[None]+REGISTRY['X1']['levels'] if base['name'] in {'layout_B_straight_hall','layout_C_turning_corridor'} else [None]
        # Exhaustive structural target combinations, deduplicated by resulting geometry.
        for a,b,c in itertools.product(x1,[None]+REGISTRY['X2']['levels'],[None]+REGISTRY['X3']['levels']):
            cfg=mutate(base,a,b,c,WALL_THICKNESS); key=fingerprint(cfg); candidate=base['name']+'_'+key[:12]
            requests.append(dict(layout=base['name'],candidate_id=candidate,target_corridor_m=a,target_door_m=b,max_threshold_m=c))
            if key in seen: continue
            seen[key]=candidate
            row=dict(layout=base['name'],candidate_id=candidate,baseline=key==original,status='FAIL',ifc_status='NOT_RUN',baseline_sha256=original)
            try:
                r,line,walls,free=project_geometry(cfg)
                ev=evidence(cfg,free,line)
                # Requested width targets are verified independently of reference dimensions.
                cr=[q['value_m'] for q in ev if q['rule']=='403.5.1' and q['value_m'] is not None]
                dr=[q['value_m'] for q in ev if q['rule']=='404.2.3_opening_proxy']
                for q in ev: rules.append(dict(candidate_id=candidate,layout=base['name'],**q))
                cfg['name']=candidate
                (out/'configs'/f'{candidate}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
                (out/'routes'/f'{candidate}.json').write_text(json.dumps(dict(route=r,free=free.__geo_interface__,wall_footprint=walls.__geo_interface__),indent=2))
                row.update(route_length_m=line.length,route_clearance_radius_m=line.distance(free.boundary),min_sampled_corridor_m=min(cr) if cr else None,min_modeled_opening_m=min(dr),max_threshold_m=max(d['threshold_m'] for d in cfg['doors']),room_area_m2=sum(s['w']*s['h'] for s in cfg['spaces']),wall_footprint_m2=walls.area,reference_below_count=sum(q['status'] in {'BELOW_REFERENCE','BELOW_REFERENCE_REQUIREMENT'} for q in ev),unknown_count=sum(q['status']=='UNKNOWN' for q in ev),status='GEOMETRY_PASS')
                if not args.skip_ifc:
                    p=out/'ifc'/f'{candidate}.ifc'
                    try:
                        row['ifc_wall_footprint_error_m2']=verify_ifc(cfg,p,walls);row['ifc_status']='PASS';row['status']='PASS'
                    except Exception as e:
                        row.update(status='IFC_FAILED',ifc_status='FAIL',error=repr(e))
                        if p.exists(): p.rename(p.with_suffix('.failed.ifc'))
            except Exception as e: row.update(status='GEOMETRY_FAILED',error=repr(e))
            rows.append(row); print(candidate,row['status'],row.get('error',''),flush=True)
        assert fingerprint(base)==original
    df=pd.DataFrame(rows); df.to_csv(out/'candidates.csv',index=False)
    rq=pd.DataFrame(requests).merge(df.reindex(columns=['candidate_id','status','min_sampled_corridor_m','min_modeled_opening_m','max_threshold_m']),on='candidate_id',validate='many_to_one')
    available=rq.status.isin(['PASS','GEOMETRY_PASS'])
    # Compare target and actual threshold columns explicitly after merge.
    attained=((rq.target_corridor_m.isna() | (rq.min_sampled_corridor_m>=rq.target_corridor_m-EPS)) & (rq.target_door_m.isna() | (rq.min_modeled_opening_m>=rq.target_door_m-EPS)) & (rq.max_threshold_m_x.isna() | (rq.max_threshold_m_y<=rq.max_threshold_m_x+EPS)))
    rq['target_status']=np.where(~available,'CANDIDATE_FAILED',np.where(attained,'ATTAINED_MODELED_TARGETS','TARGET_NOT_ATTAINED'))
    rq=rq.rename(columns={'max_threshold_m_x':'target_max_threshold_m','max_threshold_m_y':'actual_max_threshold_m'})
    rq.to_csv(out/'requested_designs.csv',index=False)
    pd.DataFrame(rules).to_csv(out/'rule_evidence.csv',index=False)
    real=pd.DataFrame(real_baseline()); real.to_csv(out/'resplan_baseline_audit.csv',index=False)
    summary=dict(requested_designs=len(rq),unique_candidates=len(df),request_target_status=rq.target_status.value_counts().to_dict(),candidate_status=df.status.value_counts().to_dict(),ifc_status=df.ifc_status.value_counts().to_dict(),by_layout={k:v.status.value_counts().to_dict() for k,v in df.groupby('layout')},real_baseline_status=real.status.value_counts().to_dict(),limitations='Structural synthetic templates only; X1 may expand exterior envelope; no structural feasibility, full compliance, installed door hardware, furnishing or clinical verification; X4-X12 registry only; real plans read-only.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
    if df.status.isin(['GEOMETRY_FAILED','IFC_FAILED','FAIL']).any() or (real.status=='ERROR').any(): raise SystemExit(1)

if __name__=='__main__':main()
