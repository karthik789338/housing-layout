#!/usr/bin/env python3
"""E11: constrained 12-variable furnished retrofit design bank. Run from project root.
Conditional planning geometry, not structural approval, measured lighting or clinical risk.
X1 reroutes to a requested width (no wall relocation); X2 geometrically widens annotated
interior holes; X3/X11 are standardized synthetic overlays; X4 support locations are proxies.
One physical design per bed/toilet pair, fixed light installation and localized retrofit scope across occupant radii.
"""
import argparse, copy, csv, hashlib, itertools, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from shapely.geometry import Point, LineString, box, shape, mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
sys.path.insert(0,str(Path.cwd()/'experiments/E09'))
import e09_procthor_furnished_navigation as n
import e09_procthor_inventory as inv
BASE=(0.,0.,.012,'existing',1.,2.,'manual','none',.30,'abrupt','existing','standard')
LEVELS=((0.,.915,1.05,1.2),(0.,.815,.9,1.),(.012,0.,.003,.006),('existing','toilet','additional'),(1.,5.,10.,20.,50.),(2.,1.,.5),('manual','motion','continuous'),('none','moderate','high'),(.30,.15,.45,.60,.80),('abrupt','moderate','matched'),('existing','secured','removed'),('standard','moderate','high'))
KEYS=tuple(f'X{i}' for i in range(1,13)); RADII=(.2,.25,.35)
LIMIT='Provisional asset boxes and assumed walls/open doors. X1 width achieved by rerouting only, no corridor wall relocation. X2 opening enlargement is geometric, not structural approval. Synthetic thresholds/rug and wet-floor mismatch, support positions not verified mounts. Direct point-source lighting with box occlusion, no indirect light/glare/photometric validation. Fixed design per bed-toilet pair, not a whole-house simultaneous installation. Baseline friction .30 outside selected rooms; attenuation only on selected floor area. Direct lighting ignores low-overlay optical geometry. No rug intervention where standardized rug cannot be placed. Full compliance UNKNOWN.'

def need(b,m):
    if not b: raise ValueError(m)
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:18]
def designs(count,seed):
    d=[BASE]
    for k,levels in enumerate(LEVELS):
        for v in levels:
            if v!=BASE[k]: a=list(BASE);a[k]=v;d.append(tuple(a))
    # Explicit mechanism interactions and upgrades; preserve the same candidate bank for all pairs.
    for ks in [(0,1),(2,4),(2,7),(4,5),(4,6),(4,7),(8,9),(8,10),(8,11),(2,10),(3,4)]:
        for a,b in itertools.product(LEVELS[ks[0]][1:],LEVELS[ks[1]][1:]):
            x=list(BASE);x[ks[0]]=a;x[ks[1]]=b;d.append(tuple(x))
    d=list(dict.fromkeys(d)); rng=np.random.default_rng(seed)
    for _ in range(count):d.append(tuple(levels[int(rng.integers(len(levels)))] for levels in LEVELS))
    return list(dict.fromkeys(d))
def widen(h,target):
    h=copy.deepcopy(h); walls={w['id']:n.wallline(w) for w in h['walls']}; rooms={r['id'] for r in h['rooms']}; changes=[]
    for d in h.get('doors',[]):
        if d.get('room0')==d.get('room1') or not {d.get('room0'),d.get('room1')}<=rooms:continue
        w=walls[d['wall0']];old=n.opening(d,w); need(old.length>0,'bad opening')
        if target<=old.length+1e-7:continue
        q=d['holePolygon'];lo=min(p['x'] for p in q);hi=max(p['x'] for p in q); width=target+2*n.JAMB;mid=(lo+hi)/2
        if width>w.length-0.10 or mid-width/2<.05 or mid+width/2>w.length-.05:raise ValueError('requested door width not geometrically feasible')
        for p in q:p['x']=mid+(float(p['x'])-mid)*width/(hi-lo)
        changes.append(dict(id=d['id'],old_width_m=old.length,new_width_m=target))
    return h,changes

def rug_for(line,free,room,doors):
    if line is None:return None
    for d in np.arange(.4,min(line.length,1.6),.1):
        q=line.interpolate(float(d));p=box(q.x-.30,q.y-.30,q.x+.30,q.y+.30)
        if free.covers(p) and room.covers(p) and not any(p.intersects(g.buffer(.15)) for _,g,_ in doors):return p
    return None

def intervals(line,p):
    g=line.intersection(p)
    def parts(g):
        if g.geom_type=='LineString':return [g]
        return [s for t in getattr(g,'geoms',[]) for s in parts(t)]
    return [[min(line.project(Point(t.coords[0])),line.project(Point(t.coords[-1]))),max(line.project(Point(t.coords[0])),line.project(Point(t.coords[-1])))] for t in parts(g) if t.length>1e-8]
def placement(line,spacing):
    ds=np.linspace(0,line.length,math.ceil(line.length/spacing)+1); pts=np.array([line.interpolate(float(d)).coords[0] for d in ds]);return ds,pts

def optical(line,sources,obstacles):
    # Point lights of isotropic intensity (1 lumen / 4pi sr). Horizontal sensor.
    d=np.linspace(0,line.length,math.ceil(line.length/.15)+1);xy=np.array([line.interpolate(float(x)).coords[0] for x in d]); z=.03; H=2.5
    delta=sources[None,:,:]-xy[:,None,:];dist2=np.sum(delta**2,axis=2)+(H-z)**2; v=(H-z)/(4*np.pi*dist2**1.5)
    # A segment intersecting an extruded bounding footprint at a blocking height is occluded.
    if obstacles:
        polys=[p for p,b,t in obstacles]; tree=STRtree(polys)
        for i,a in enumerate(xy):
            for j,b in enumerate(sources):
                if v[i,j]==0 or np.linalg.norm(b-a)<1e-10:continue
                ray=LineString([a,b]);L=ray.length
                for k in tree.query(ray,predicate='intersects'):
                    p,lo,hi=obstacles[int(k)];hit=ray.intersection(p)
                    coords=[]
                    def visit(g):
                        if hasattr(g,'geoms'):
                            for part in g.geoms:visit(part)
                        elif not g.is_empty:coords.extend(g.coords)
                    visit(hit)
                    if not coords:continue
                    zs=[z+(H-z)*ray.project(Point(c))/L for c in coords]
                    if max(zs)>=lo and min(zs)<=hi:v[i,j]=0;break
    return d,xy,v.sum(axis=1)
def mean(d,v):return float(np.trapezoid(v,d)/d[-1]) if hasattr(np,'trapezoid') else float(np.trapz(v,d)/d[-1])
def supports(line,bare,toilet,mode):
    if mode=='existing':return []
    # Nearest modeled wall points; mounting and reachability remain unknown.
    ds=[line.length] if mode=='toilet' else list(np.linspace(0,line.length,max(2,math.ceil(line.length/2)+1)))
    from shapely.ops import nearest_points
    result=[]
    for s in ds:
        q=line.interpolate(float(s)); p=nearest_points(q,bare.boundary)[1]
        if q.distance(p)<=.60 and not any(p.distance(Point(a['xy']))<.3 for a in result):result.append(dict(xy=list(p.coords[0]),arc_m=float(s),distance_m=q.distance(p),status='PROPOSED_SUPPORT_UNKNOWN_MOUNT'))
    return result

def run(out,count,seed):
    root=Path('results/E09/procthor_furnished_navigation'); src=Path('results/E09/procthor_inventory'); aud=Path('results/E09/procthor_asset_audit')
    m=json.loads((root/'manifest.json').read_text());
    for p,h in m['source_sha256'].items():need(inv.sha(Path(p))==h,'changed E09 source '+p)
    items={r['house_index']:r['house'] for r in map(json.loads,(src/'pilot_houses.jsonl').read_text().splitlines())}; poses=defaultdict(list)
    for r in csv.DictReader((aud/'object_poses.csv').open()):poses[int(r['house_index'])].append(r)
    pairs=defaultdict(dict); baseline={}
    for r in csv.DictReader((root/'routes.csv').open()):
        if r['scenario']!='furnished':continue
        pid=int(r['house_index']);key=(r['bed_id'],r['toilet_id']);pairs[pid][key]=r;baseline[pid,key,float(r['radius_m'])]=r
    ds=designs(count,seed);need(not out.exists() or not any(out.iterdir()),'output nonempty');out.mkdir(parents=True,exist_ok=True)
    (out/'profiles').mkdir();(out/'geometry').mkdir()
    manifest=dict(inputs={str(p):inv.sha(p) for p in [root/'manifest.json',root/'routes.csv',src/'pilot_houses.jsonl',aud/'object_poses.csv',Path(__file__),Path(n.__file__)]},geometry_inputs={str(root/'geometry'/f'{pid}.geojson'):inv.sha(root/'geometry'/f'{pid}.geojson') for pid in items},levels=dict(zip(KEYS,LEVELS)),designs=[dict(zip(KEYS,v)) for v in ds],seed=seed,limitations=LIMIT)
    inv.dump(out/'manifest.json',manifest)
    rows=[];err=[]; counts=Counter();profile_count=0; geometries=0
    with (out/'candidates.jsonl').open('w') as f:
        for pid,h in sorted(items.items()):
            models={};model_errors={}
            for target in LEVELS[1]:
                try:
                    hh,changes=widen(h,target);rooms,bare,free,furn,fixtures,doors,issues,low=n.make_model(hh,poses[pid]);need(not issues,'door geometry issues'); floors=unary_union([p for _,p in rooms.values()]); obstacles=[(floors.difference(bare),0.,2.7)]+[(p,max(0.,r['zmin_m']),r['zmax_m']) for p,r in furn if r['zmax_m']>.03];obstacles=[(p,b,t) for p,b,t in obstacles if not p.is_empty and t>b]; gp=out/'geometry'/f'{pid}_w{target:g}.json'; inv.dump(gp,dict(house_index=pid,door_target_m=target,rooms=[dict(id=k,type=t,polygon=mapping(p)) for k,(t,p) in rooms.items()],bare=mapping(bare),free=mapping(free),objects=[dict(r,footprint=mapping(p)) for p,r in furn],doors=[dict(id=k,line=mapping(p),width_m=p.length) for k,p,_ in doors],door_changes=changes));geometries+=1;models[target]=(rooms,bare,free,furn,fixtures,doors,low,changes,obstacles,str(gp))
                except (ValueError,KeyError,TypeError) as e:model_errors[target]=str(e)
            need(0. in models,'baseline geometry unavailable')
            for key,r in sorted(pairs[pid].items()):
                start=Point(float(r['start_x']),float(r['start_z']));goal=Point(float(r['goal_x']),float(r['goal_z']));br=r['bed_room'];tr=r['toilet_room']; cache={}; optical_cache={}; fixed_cache={}; rug=None
                orig=models[0.]; origline,st,_=n.route(orig[2],start,goal,.2)
                rug=rug_for(origline,orig[2],orig[0][br][1],orig[5])
                for v in ds:
                    x=dict(zip(KEYS,v));cid=digest([pid,key,v]);target=x['X2']; base=dict(house_index=pid,bed_id=key[0],toilet_id=key[1],candidate_id=cid,baseline=v==BASE,**x)
                    for rad in RADII:
                        row=dict(base,radius_m=rad,status='NOT_EVALUATED')
                        try:
                            if target not in models:raise ValueError('DOOR_GEOMETRY: '+model_errors[target])
                            rooms,bare,free,furn,fixtures,doors,low,changes,obstacles,gp=models[target]; width=x['X1']; needrad=max(rad,width/2); ck=(target,needrad)
                            if ck not in cache:cache[ck]=n.route(free,start,goal,needrad)
                            line,status,grid=cache[ck];row['status']=status
                            if line is None:rows.append(row);counts[status]+=1;continue
                            # Light installation fixed on smallest-envelope route satisfying requested X1.
                            nk=(target,max(.2,width/2))
                            if nk not in cache:cache[nk]=n.route(free,start,goal,nk[1])
                            nominal,_,_=cache[nk];need(nominal is not None,'no nominal route')
                            fixedkey=(target,width,x['X4'])
                            if fixedkey not in fixed_cache:
                                route_rooms=[rid for rid,(t,p) in rooms.items() if nominal.intersection(p).length>1e-7]
                                area=sum(rooms[k][1].area for k in route_rooms)
                                installed_doors=[did for did,g,_ in doors if nominal.intersects(g)]
                                # Door widening applies to all changed doors; other threshold work is nominal-route localized.
                                installed_doors=sorted(set(installed_doors)|{z['id'] for z in changes})
                                supp=supports(nominal,bare,None,x['X4'])
                                fixed_cache[fixedkey]=(route_rooms,area,installed_doors,supp)
                            route_rooms,area,installed_doors,supp=fixed_cache[fixedkey]
                            if x['X4']!='existing' and not supp:raise ValueError('NO_PROPOSED_SUPPORT_LOCATION')
                            if x['X11']!='existing' and rug is None:raise ValueError('SYNTHETIC_RUG_NOT_AVAILABLE')
                            optkey=(target,nominal.wkb_hex,line.wkb_hex,x['X6']);
                            if optkey not in optical_cache:
                                _,xy=placement(nominal,x['X6']);d,pts,ref=optical(line,xy,obstacles);nd,_,nr=optical(nominal,xy,obstacles) if not nominal.equals(line) else (d,pts,ref); refmean=mean(nd,nr);need(refmean>0,'zero direct illumination'); profile=out/'profiles'/f'{digest([pid,key,optkey])}.json';inv.dump(profile,dict(distance_m=d.tolist(),xy=pts.tolist(),lux_per_lumen_per_source=ref.tolist(),source_xy=xy.tolist(),nominal_mean_lux_per_lumen=refmean,method='DIRECT_ISOTROPIC_BOX_OCCLUSION'));optical_cache[optkey]=(str(profile),d,ref,refmean,len(xy));profile_count+=1
                            profile,d,ref,refmean,nlights=optical_cache[optkey];flux=min(x['X5']/refmean,1000.);lux=ref*flux
                            cross=[]
                            for did,g,_ in doors:
                                if line.intersects(g):cross.append(dict(id=did,width_m=g.length,intervals_m=intervals(line,g.buffer(.06,cap_style=2)),threshold_height_m=x['X3'] if did in installed_doors else .012))
                            # Fixed synthetic rug; other low features remain unchanged.
                            rh={'existing':.012,'secured':.006,'removed':0.}[x['X11']];rugint=intervals(line,rug) if rug is not None and rh>0 else []
                            lows=[dict(id=r['id'],height_m=r['zmax_m'],intervals_m=intervals(line,p)) for p,r in furn if r['low_feature'] and line.intersects(p)]
                            bathroom=rooms[tr][1];bathint=intervals(line,bathroom);bathmu=max(.05,x['X9']-{'matched':0.,'moderate':.10,'abrupt':.15}[x['X10']]); clear=line.distance(free.boundary);need(clear>=needrad-1e-7,'clearance mismatch')
                            # Reference dimensions only, not full compliance. Door openings are provisional.
                            checks=dict(route_width='MEETS_CONSERVATIVE_REFERENCE' if 2*clear>=.915 else 'BELOW_CONSERVATIVE_REFERENCE',door_opening='MEETS_MODELED_REFERENCE' if all(z['width_m']>=.815-1e-7 for z in cross) else 'BELOW_MODELED_REFERENCE',threshold='MEETS_HEIGHT_ONLY' if all(z['threshold_height_m']<=.006 for z in cross) else 'UNKNOWN_BEVEL',grab_bar='UNKNOWN',turning_transfer='UNKNOWN',applicability='UNKNOWN')
                            # Cost takeoff: route rooms for localized flooring (not entire house); all X2 changes count.
                            floor_scope=unary_union([rooms[k][1] for k in route_rooms]); floor_intervals=intervals(line,floor_scope);delay={'manual':2.,'motion':.5,'continuous':0.}[x['X7']]
                            record=dict(row,status='PASS',route=mapping(line),geometry_path=gp,route_length_m=line.length,min_clearance_m=clear,grid_m=grid,door_crossings=cross,door_changes=changes,low_features=lows,rug_footprint=mapping(rug) if rug is not None else None,rug_intervals_m=rugint,rug_height_m=rh if rug is not None else 0.,bathroom_intervals_m=bathint,floor_upgrade_intervals_m=floor_intervals,floor_mu=x['X9'],unmodified_floor_mu=.30,bathroom_mu=bathmu,grab_supports=[dict(a,route_distance_m=line.distance(Point(a['xy'])),route_arc_m=line.project(Point(a['xy']))) for a in supp],installed_threshold_door_ids=installed_doors,lighting=dict(profile=profile,flux_per_source_lm=flux,source_count=nlights,active_mean_lux=mean(d,lux),active_min_lux=float(lux.min()),activation_delay_s=delay,contrast=x['X8'],nominal_target_attained=abs(flux*refmean-x['X5'])<=.05*x['X5']),impact_attenuation={'standard':0.,'moderate':.20,'high':.35}[x['X12']],quantity=dict(route_room_area_m2=area,route_room_ids=route_rooms,widened_doors=len(changes),thresholds=len(installed_doors),proposed_bars=len(supp),light_count=nlights,rug_present=rug is not None),reference_checks=checks,full_compliance='UNKNOWN')
                            f.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n');row.update(status='PASS',route_length_m=line.length,min_clearance_m=clear,active_mean_lux=record['lighting']['active_mean_lux'],route_room_area_m2=area,reference_below=sum(s.startswith('BELOW') for s in checks.values()),baseline_e09_status=baseline[pid,key,rad]['status']);rows.append(row);counts['PASS']+=1
                        except (ValueError,KeyError,TypeError) as e:row.update(status='REJECTED',error=str(e));rows.append(row);counts['REJECTED']+=1;err.append(dict(candidate_id=cid,radius_m=rad,error=str(e)))
            print(pid,dict(counts),flush=True)
    def write(p,rr,default):inv.write(out/p,rr,list(dict.fromkeys(k for r in rr for k in r)) or default)
    write('candidate_catalog.csv',rows,['candidate_id','status']);write('rejections.csv',err,['candidate_id','error'])
    summary=dict(houses=len(items),bed_toilet_pairs=sum(map(len,pairs.values())),designs_per_pair=len(ds),requested=len(rows),status=dict(counts),geometry_models=geometries,lighting_profiles=profile_count,baseline_pass=sum(r['baseline'] and r['status']=='PASS' for r in rows),baseline_recovered_or_lost=sum(r['baseline'] and (r['status']=='PASS')!=(baseline[r['house_index'],(r['bed_id'],r['toilet_id']),r['radius_m']]['status']=='PASS') for r in rows),limitations=LIMIT)
    inv.dump(out/'summary.json',summary);print(json.dumps(summary,indent=2))

def test():
    ds=designs(4,2034); assert ds[0]==BASE and all(set(v[i] for v in ds)==set(l) for i,l in enumerate(LEVELS));line=LineString([(1,1),(3,1)]);_,xy=placement(line,1.);d,p,v=optical(line,xy,[]);assert (v>0).all() and mean(d,v)>0
    _,_,blocked=optical(line,np.array([[4.,1.]]),[(box(3.4,0,3.6,2),0.,3.)]);assert np.all(blocked==0)
    assert intervals(line,box(1.5,.5,2.5,1.5))==[[.5,1.5]]
    print('[PASS] all 12 levels, direct light, occlusion, route intervals')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('results/E11/furnished_retrofit'));p.add_argument('--random-designs',type=int,default=24);p.add_argument('--seed',type=int,default=2034);p.add_argument('--self-test',action='store_true');a=p.parse_args();test() if a.self_test else run(a.output,a.random_designs,a.seed)
