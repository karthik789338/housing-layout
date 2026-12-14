#!/usr/bin/env python3
"""E09 furnished navigation using provisional centered asset boxes, open-door scenario.
Not a live collision or code-compliance certificate. All bed/toilet approach pairs retained.
"""
import argparse, csv, json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon, LineString, Point, MultiPoint, mapping
from shapely.ops import unary_union, nearest_points
import e09_procthor_inventory as inv
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/datasets'))
import resplan_pilot as nav
RADII=(.20,.25,.35); WALL=.12; JAMB=.03; MARGIN=.0001

def require(b,msg):
    if not b: raise ValueError(msg)
def xz(p):return np.array([float(p['x']),float(p['z'])])
def rect(r):return Polygon([(float(p['x']),float(p['z'])) for p in r['floorPolygon']])
def wallline(w):
    p=w['polygon']; y=min(float(q['y']) for q in p)
    v=[xz(q) for q in p if abs(float(q['y'])-y)<1e-6]
    require(len(v)==2 and np.linalg.norm(v[1]-v[0])>1e-6,'wall bottom not a segment')
    return LineString(v)
def opening(d,w):
    # ProcTHOR hole coordinates are local to wall0, in order of wall polygon bottom edge.
    a,b=np.asarray(w.coords); L=w.length; q=d['holePolygon']; lo=min(float(p['x']) for p in q); hi=max(float(p['x']) for p in q)
    require(-1e-5<=lo<hi<=L+1e-5,'door hole outside wall0')
    require(min(float(p['y']) for p in q)<=.02,'raised opening unsupported')
    lo=max(0.,lo)+JAMB;hi=min(L,hi)-JAMB
    require(hi>lo,'opening too narrow for modeled jamb')
    return LineString([a+(b-a)*lo/L,a+(b-a)*hi/L])
def bbox(r):
    dims=np.array([float(r[k]) for k in ('dx_m','dy_m','dz_m')]);pos=np.array([float(r[k]) for k in ('x_m','y_m','z_m')]);rot=np.array([float(r[k]) for k in ('rx_deg','ry_deg','rz_deg')]);
    require(np.isfinite(np.r_[dims,pos,rot]).all() and (dims>0).all(),'invalid asset box')
    corners=np.array([[a,b,c] for a in (-.5,.5) for b in (-.5,.5) for c in (-.5,.5)])*dims
    p=Rotation.from_euler('zxy',rot[[2,0,1]],degrees=True).apply(corners)+pos
    return MultiPoint(p[:,[0,2]]).convex_hull,float(p[:,1].min()),float(p[:,1].max())
def make_model(h,objects):
    rooms={r['id']:(r['roomType'],rect(r)) for r in h['rooms']}; floors=unary_union([v[1] for v in rooms.values()]); require(floors.is_valid and floors.area>0,'invalid floor')
    y0=float(h['rooms'][0]['floorPolygon'][0]['y']); walls={w['id']:(w,wallline(w)) for w in h['walls']};
    # Cut only the paired wall sides, never punch arbitrary openings in all walls.
    cuts={k:[] for k in walls}; doors=[]; issues=[]
    for d in h.get('doors',[]):
        if d.get('room0')==d.get('room1') or not all(d.get(k) in rooms for k in ('room0','room1')):continue
        try:
            k,l=d['wall0'],d['wall1'];a,b=walls[k][1],walls[l][1]; line=opening(d,a)
            require(b.buffer(1e-5).covers(line),'paired wall does not cover hole')
            cut=line.buffer(WALL/2+.002,cap_style=2)
            for r in (d['room0'],d['room1']):require(cut.intersection(rooms[r][1]).area>1e-6,'opening misses room')
            cuts[k].append(cut);cuts[l].append(cut);doors.append((d['id'],line, d.get('openness')))
        except (KeyError,ValueError,TypeError) as e:issues.append({'door_id':d.get('id'),'error':str(e)})
    barriers=[]
    for k,(w,line) in walls.items():
        if w.get('empty',False):continue
        g=line.buffer(WALL/2,cap_style=2)
        if cuts[k]:g=g.difference(unary_union(cuts[k]))
        barriers.append(g)
    bare=floors.difference(unary_union(barriers)); require(bare.is_valid,'invalid bare space')
    blocking=[]; low=[]; furniture=[]; fixtures=[]
    for r in objects:
        require(r['status']=='BOX_DIMENSIONS_AND_POSE','unresolved object')
        p,b,t=bbox(r); typ=r['object_type'].lower(); rr={'id':r['object_id'],'type':r['object_type'],'zmin_m':b-y0,'zmax_m':t-y0}
        # Low items remain exposure features; elevated objects above envelope excluded.
        is_block=t>y0+.03 and b<y0+1.8
        is_low=y0<t<=y0+.03 and b<y0+.03
        if is_block:blocking.append(p)
        if is_low:low.append(p)
        furniture.append((p,{**rr,'blocking':is_block,'low_feature':is_low}))
        if typ in ('bed','toilet'):
            wanted='bedroom' if typ=='bed' else 'bathroom'
            options=[(rid,g.intersection(p).area) for rid,(kind,g) in rooms.items() if kind.lower()==wanted]
            if options:
                rid,overlap=max(options,key=lambda v:v[1]);
                if overlap>0:fixtures.append((typ,r['object_id'],rid,p))
    free=bare.difference(unary_union(blocking));require(free.is_valid,'invalid furnished space')
    return rooms,bare,free,furniture,fixtures,doors,issues,low

def approach(free,room,p):
    # Same fixed anchor used across radii and both scenarios. Prefer clearance for largest envelope.
    for rad in (.35,.20):
        s=free.buffer(-(rad+MARGIN),quad_segs=32).intersection(room).intersection(p.buffer(.80))
        ps=nav.parts(s)
        if ps:
            g=max(ps,key=lambda v:v.area); q=g.representative_point()
            if p.distance(q)<=.80+1e-7:return q,rad
    return None,None

def route(free,start,goal,rad):
    if start is None or goal is None:return None,'NO_APPROACH_ANCHOR',None
    safe=free.buffer(-(rad+MARGIN),quad_segs=32); comps=[g for g in nav.parts(safe) if g.covers(start) and g.covers(goal)]
    if not comps:return None,'DISCONNECTED_OR_ANCHOR_CLEARANCE',None
    for step in (.10,.05):
        xy,status=nav.grid_route(comps[0],start,goal,step)
        if xy:
            # Greedy line-of-sight shortcut, every segment verified.
            out=[xy[0]]; i=0
            while i<len(xy)-1:
                j=len(xy)-1
                while j>i+1 and not comps[0].covers(LineString([xy[i],xy[j]])):j-=1
                out.append(xy[j]);i=j
            line=LineString(out);require(comps[0].covers(line) and free.covers(line),'route geometry invalid');require(line.distance(free.boundary)>=rad-1e-7,'route clearance failed')
            return line,'PASS',step
    return None,status,step

def run(out):
    src=Path('results/E09/procthor_inventory'); aud=Path('results/E09/procthor_asset_audit'); a=json.loads((aud/'summary.json').read_text());
    for n,d in a['source_sha256'].items():require(inv.sha(src/n)==d,'source changed '+n)
    items=[json.loads(x) for x in (src/'pilot_houses.jsonl').read_text().splitlines()]; poses=list(csv.DictReader((aud/'object_poses.csv').open()));require(len(poses)==a['objects'],'pose count')
    require(not out.exists() or not any(out.iterdir()),'output nonempty');out.mkdir(parents=True,exist_ok=True);(out/'geometry').mkdir()
    rows=[];houses=[];errs=[]
    for item in items:
        pid=item['house_index'];h=item['house'];local=[r for r in poses if int(r['house_index'])==pid]
        try:
            rooms,bare,free,furn,fixtures,doors,issues,low=make_model(h,local)
            for issue in issues:errs.append({'house_index':pid,**issue})
            anchors={id:approach(free,rooms[rid][1],p) for typ,id,rid,p in fixtures}; beds=[z for z in fixtures if z[0]=='bed'];toilets=[z for z in fixtures if z[0]=='toilet'];
            feats=[nav.feature(p,layer='room',id=k,room_type=t) for k,(t,p) in rooms.items()]+[nav.feature(p,layer='object',**r) for p,r in furn]+[nav.feature(bare,layer='bare_free'),nav.feature(free,layer='furnished_free')]+[nav.feature(p,layer='door',id=id,source_openness=op) for id,p,op in doors]
            n=0
            for _,bid,br,_ in beds:
                for _,tid,tr,_ in toilets:
                    start,sr=anchors[bid];goal,gr=anchors[tid];n+=1
                    for rad in RADII:
                        for scenario,space in [('bare',bare),('furnished',free)]:
                            line,status,step=route(space,start,goal,rad);row=dict(house_index=pid,bed_id=bid,toilet_id=tid,bed_room=br,toilet_room=tr,radius_m=rad,scenario=scenario,status=status,grid_m=step,route_length_m=line.length if line is not None else None,min_clearance_m=line.distance(space.boundary) if line is not None else None,low_feature_crossings=sum(line.intersects(p) for p in low) if line is not None else None,start_x=start.x if start is not None else None,start_z=start.y if start is not None else None,goal_x=goal.x if goal is not None else None,goal_z=goal.y if goal is not None else None)
                            rows.append(row)
                            if line is not None:feats.append(nav.feature(line,layer='route',**row))
            houses.append(dict(house_index=pid,status='MODELED' if n else 'NO_BED_TOILET_PAIR',rooms=len(rooms),objects=len(local),doors=len(doors),door_issues=len(issues),beds=len(beds),toilets=len(toilets),pairs=n,bare_area_m2=bare.area,furnished_area_m2=free.area))
            inv.dump(out/'geometry'/f'{pid}.geojson',dict(type='FeatureCollection',properties=dict(house_index=pid,units='m',coordinate_plane='XZ',full_compliance='UNKNOWN',model='provisional centered asset boxes; fully open doorway holes with assumed jambs'),features=feats))
        except (ValueError,KeyError,TypeError) as e:houses.append(dict(house_index=pid,status='GEOMETRY_REJECTED'));errs.append(dict(house_index=pid,error=str(e)))
        print(pid,houses[-1]['status'],flush=True)
    def write(n,r,default):inv.write(out/n,r,list(dict.fromkeys(k for v in r for k in v)) or default)
    write('routes.csv',rows,['house_index','status']);write('house_summary.csv',houses,['house_index','status']);write('errors.csv',errs,['house_index','error'])
    inv.dump(out/'manifest.json',dict(source_sha256={str(p):inv.sha(p) for p in [src/'pilot_houses.jsonl',aud/'object_poses.csv',aud/'summary.json',Path(__file__)]},radii_m=RADII,wall_thickness_m=WALL,jamb_margin_m=JAMB,model='centered oriented asset boxes, no collision certification'))
    s=dict(houses=len(houses),house_status=dict(Counter(r['status'] for r in houses)),route_requests=len(rows),route_status={s:dict(Counter(r['status'] for r in rows if r['scenario']==s)) for s in ('bare','furnished')},furnished_pass_houses=len({r['house_index'] for r in rows if r['scenario']=='furnished' and r['status']=='PASS'}),issues=len(errs),limitations='Fully open door scenario; wall thickness and jamb assumed; centered asset boxes provisional, pivot and collision mesh unverified; low objects treated as exposure not obstacles; approach anchors are geometric proxies not transfer compliance; grid failure not proof of impossibility; no full ADA certification.')
    inv.dump(out/'summary.json',s);print(json.dumps(s,indent=2))
def test():
    w=LineString([(2,0),(2,3)]); d={'holePolygon':[{'x':.8,'y':0},{'x':2.,'y':2.}]};assert abs(opening(d,w).length-1.14)<1e-9
    from shapely.geometry import box
    f=box(0,0,4,4).difference(box(1.8,0,2.2,3));line,s,_=route(f,Point(1,1),Point(3,1),.2);assert s=='PASS' and line.distance(f.boundary)>=.2-1e-7
    assert route(box(0,0,2,2).difference(box(.9,0,1.1,2)),Point(.5,1),Point(1.5,1),.2)[0] is None
    print('[PASS] wall-relative opening, detour and disconnected route')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--output',type=Path,default=Path('results/E09/procthor_furnished_navigation'));a=p.parse_args();test() if a.self_test else run(a.output)
