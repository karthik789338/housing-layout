"""SafeRetrofit E00.9: export a fixed, diverse development subset to IFC4.
Run from project root, after resplan_topology_pilot.py. No geometry repairs.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import shape, Polygon, LineString, box, mapping
from shapely.ops import unary_union
from shapely.geometry.polygon import orient

BASE = Path('results/datasets/resplan_topology_pilot')
OUT = Path('results/datasets/resplan_3d_pilot')
HEIGHT = 2.70
SLAB = 0.15
RADIUS = 0.20


def parts(g):
    if g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [p for q in getattr(g, 'geoms', []) for p in parts(q)]


def load_plan(path):
    data = json.loads(path.read_text())
    props = data['properties']
    assert props['units'] == 'm' and props['metric_estimated'] is True
    assert props['scale_multiplier'] == 1.0
    feats = [(f['properties'], shape(f['geometry'])) for f in data['features']]
    assert all(g.is_valid and not g.is_empty for _, g in feats)
    def layer(k):
        return [(p,g) for p,g in feats if p['layer']==k]
    free, = [g for _,g in layer('walkable')]
    route, = [g for p,g in layer('route') if p['resolution']=='fine']
    assert free.covers(route)
    assert route.distance(free.boundary) >= RADIUS - 1e-7
    rooms = layer('room')
    barriers = layer('barrier')
    doors = layer('door')
    # Preserve accepted doorway polygons as semantic metadata, not invented door leaves.
    # Treat all annotated barriers as solid full-height proxies (including windows/stairs).
    # This is intentionally conservative and is not an as-built reconstruction.
    occupied = unary_union([g for _,g in barriers])
    if free.intersection(occupied).area > 1e-7:
        raise ValueError('Walkable area overlaps barriers')
    if not occupied.is_valid:
        raise ValueError('Invalid barrier union; no repair attempted')
    # Simplification here is for the selection feature only, never the exported route.
    coords = np.array(route.simplify(.10).coords)
    vectors = np.diff(coords,axis=0)
    angles = [math.degrees(math.atan2(abs(a[0]*b[1]-a[1]*b[0]),np.dot(a,b)))
              for a,b in zip(vectors,vectors[1:]) if np.linalg.norm(a)>0 and np.linalg.norm(b)>0]
    stats = dict(plan_id=int(props['plan_id']), walkable_area_m2=free.area,
                 room_count=len(rooms), accepted_doors=sum(p['accepted'] for p,_ in doors),
                 route_length_m=route.length, turns_over_30deg=sum(a>30 for a in angles))
    return dict(props=props,rooms=rooms,barriers=barriers,doors=doors,free=free,
                occupied=occupied,route=route,stats=stats)


def select(models,n):
    ids=sorted(models)
    X=np.array([[v for k,v in models[i]['stats'].items() if k!='plan_id'] for i in ids],float)
    sd=X.std(axis=0); Z=(X-X.mean(axis=0))/np.where(sd>0,sd,1)
    chosen=[int(np.argmin(np.linalg.norm(Z,axis=1)))]
    while len(chosen)<min(n,len(ids)):
        d=np.min(np.linalg.norm(Z[:,None,:]-Z[chosen][None,:,:],axis=2),axis=1)
        d[chosen]=-1
        chosen.append(int(np.argmax(d)))
    return [ids[i] for i in chosen]


def create_ifc(model, path):
    import ifcopenshell
    import ifcopenshell.api as api
    import ifcopenshell.geom
    import ifcopenshell.util.shape as us
    f=api.run('project.create_file',version='IFC4')
    def new(cls,name):
        return api.run('root.create_entity',f,ifc_class=cls,name=name)
    project=new('IfcProject','SafeRetrofit / ResPlan')
    units=[api.run('unit.add_si_unit',f,unit_type=t) for t in ('LENGTHUNIT','AREAUNIT','VOLUMEUNIT')]
    api.run('unit.assign_unit',f,units=units)
    context=api.run('context.add_context',f,context_type='Model')
    body=api.run('context.add_context',f,context_type='Model',context_identifier='Body',target_view='MODEL_VIEW',parent=context)
    def aggregate(a,b):
        api.run('aggregate.assign_object',f,relating_object=a,products=[b])
    site=new('IfcSite','Dataset-derived site (not geolocated)')
    building=new('IfcBuilding',f"ResPlan {model['stats']['plan_id']}")
    storey=new('IfcBuildingStorey','Assumed single floor')
    aggregate(project,site); aggregate(site,building); aggregate(building,storey)
    building.Description=json.dumps(model['props'],sort_keys=True)
    for obj in (site,building,storey):
        api.run('geometry.edit_object_placement',f,product=obj,matrix=np.eye(4),is_si=True)
    expected={}
    def solid(name,cls,g,z,h,semantic=False):
        assert g.is_valid and g.area>0
        g=orient(g,sign=1.0)
        outer=list(g.exterior.coords)
        holes=[list(r.coords) for r in g.interiors]
        if holes:
            profile=api.run('profile.add_arbitrary_profile_with_voids',f,outer_profile=outer,inner_profiles=holes)
        else:
            profile=api.run('profile.add_arbitrary_profile',f,profile=outer)
        rep=api.run('geometry.add_profile_representation',f,context=body,profile=profile,depth=h,cardinal_point=None)
        obj=new(cls,name)
        if semantic:
            aggregate(storey,obj)
        else:
            api.run('spatial.assign_container',f,relating_structure=storey,products=[obj])
        if cls=='IfcSlab':obj.PredefinedType='FLOOR'
        api.run('geometry.assign_representation',f,product=obj,representation=rep)
        matrix=np.eye(4);matrix[2,3]=z
        api.run('geometry.edit_object_placement',f,product=obj,matrix=matrix,is_si=True)
        expected[name]=(g,z,h,semantic)
    for i,(p,g) in enumerate(model['rooms']):
        for j,q in enumerate(parts(g)):
            solid(f"space_{p['name']}_{i}_{j}",'IfcSpace',q,0,HEIGHT,True)
    # Floor covers the modeled walkable region; no fictitious gap bridging.
    for i,g in enumerate(parts(model['free'])):
        solid(f'floor_{i}','IfcSlab',g,-SLAB,SLAB)
    # Partition overlapping barrier labels deterministically. Geometry union is unchanged.
    prior=Polygon()
    for kind in ('wall','window','front_door','stair'):
        group=unary_union([g for p,g in model['barriers'] if p['category']==kind])
        remainder=group.difference(prior)
        if not remainder.is_valid:raise ValueError(f'Invalid {kind} footprint after partition')
        for i,g in enumerate(parts(remainder)):
            solid(f'{kind}_{i}','IfcWall' if kind=='wall' else 'IfcBuildingElementProxy',g,0,HEIGHT)
        prior=prior.union(group)
    if prior.symmetric_difference(model['occupied']).area>1e-7:
        raise ValueError('Barrier partition differs from source union')
    f.write(str(path))
    reopened=ifcopenshell.open(str(path))
    settings=ifcopenshell.geom.settings();settings.set('use-world-coords',True);settings.set('weld-vertices',True)
    actual={e.Name:e for e in reopened.by_type('IfcProduct') if e.Representation}
    assert set(actual)==set(expected)
    meshes=[]; errors=[]; footprint_errors=[]
    for name,(g,z,h,semantic) in expected.items():
        e=actual[name]; result=ifcopenshell.geom.create_shape(settings,e)
        v=np.array(result.geometry.verts,float).reshape(-1,3)
        faces=np.array(result.geometry.faces,int).reshape(-1,3)
        assert len(v)>0 and len(faces)>0 and np.isfinite(v).all()
        volume=float(us.get_volume(result.geometry)); err=abs(volume-g.area*h)
        if not math.isclose(volume,g.area*h,rel_tol=1e-4,abs_tol=1e-6):
            raise ValueError(f'{name}: volume {volume} != {g.area*h}')
        # Check actual bottom-face footprint, including holes and nonrectangular outlines.
        bottom=[]
        for face in faces:
            tri=v[face]
            if np.all(np.abs(tri[:,2]-z)<1e-6):
                poly=Polygon(tri[:,:2]);
                if poly.area>0:bottom.append(poly)
        if not bottom:raise ValueError(f'{name}: no bottom faces')
        footprint=unary_union(bottom)
        delta=footprint.symmetric_difference(g).area
        if delta>max(1e-6,g.area*1e-5) or abs(v[:,2].max()-(z+h))>1e-6:
            raise ValueError(f'{name}: footprint/height mismatch ({delta})')
        errors.append(err);footprint_errors.append(delta)
        if not semantic:
            meshes.append(dict(name=name,guid=e.GlobalId,ifc_class=e.is_a(),vertices=v.tolist(),faces=faces.tolist(),volume_m3=volume,bounds_min=v.min(axis=0).tolist(),bounds_max=v.max(axis=0).tolist()))
    return meshes,dict(ifc_spaces=len(reopened.by_type('IfcSpace')),physical_meshes=len(meshes),max_volume_error_m3=max(errors),max_footprint_error_m2=max(footprint_errors))


def self_test():
    import tempfile
    a=box(0,0,3,3);b=box(3.2,0,6.2,3);door=box(3,1,3.2,2)
    walls=[box(3,0,3.2,1),box(3,2,3.2,3)]
    free=unary_union([a,b,door]);route=LineString([(1,1.5),(5,1.5)])
    props=dict(plan_id=1,units='m',metric_estimated=True,scale_multiplier=1.0)
    feats=[({'layer':'room','name':'bedroom_1','category':'bedroom'},a),({'layer':'room','name':'bathroom_1','category':'bathroom'},b),({'layer':'door','accepted':True},door),({'layer':'walkable'},free),({'layer':'route','resolution':'fine'},route)]+[({'layer':'barrier','category':'wall'},w) for w in walls]
    # Additional barrier with a polygon hole, separate from route, exercises void profiles.
    ring=box(0,4,3,7).difference(box(1,5,2,6));feats.append(({'layer':'barrier','category':'wall'},ring))
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'1.geojson';path.write_text(json.dumps(dict(properties=props,features=[dict(properties=p,geometry=mapping(g)) for p,g in feats])))
        m=load_plan(path); assert select({1:m},1)==[1]
        if __import__('importlib.util', fromlist=['find_spec']).find_spec('ifcopenshell'):
            meshes,report=create_ifc(m,Path(d)/'test.ifc');assert report['ifc_spaces']==2 and meshes
            print('[PASS] IFC roundtrip, nonrectangular floor, polygon hole, geometry comparison')
        else: print('[SKIP] IFC roundtrip: IfcOpenShell not installed in this runtime')
    print('[PASS] metric geometry ingestion, route clearance and subset selection')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--limit',type=int,default=10);ap.add_argument('--output',type=Path,default=OUT);args=ap.parse_args()
    if args.self_test:self_test();return
    assert args.limit>0
    out=args.output
    if (out/'selection.json').exists():raise FileExistsError('Use a fresh output directory to preserve previous experiment')
    for sub in ('ifc','meshes'):(out/sub).mkdir(parents=True,exist_ok=True)
    ids=json.loads((BASE/'stable_ids.json').read_text());assert len(ids)==len(set(ids))
    models={}; rows=[]
    for pid in ids:
        try:models[pid]=load_plan(BASE/'geometry'/f'{pid}.geojson')
        except Exception as e:rows.append(dict(plan_id=pid,status='INPUT_REJECTED',error=repr(e)))
    if len(models)<args.limit:raise ValueError('Too few eligible plans')
    chosen=select(models,args.limit)
    (out/'selection.json').write_text(json.dumps(dict(stable_candidates=ids,eligible_candidates=sorted(models),selected_ids=chosen,method='z-score centroid then greedy maximin',features=list(next(iter(models.values()))['stats'])[1:]),indent=2))
    for pid in chosen:
        m=models[pid]; name=f'resplan_{pid}'; path=out/'ifc'/f'{name}.ifc'; row=dict(m['stats'])
        try:
            meshes,report=create_ifc(m,path)
            data=dict(layout=name,units='m',source_ifc=str(path),objects=meshes,spaces=[],doors=[],route=dict(waypoints=list(m['route'].coords),length_m=m['route'].length),preview_furniture=[],provenance=m['props'],assumptions=dict(wall_height_m=HEIGHT,slab_depth_m=SLAB,barriers='full-height opaque proxies; no modeled door leaves or furniture'))
            (out/'meshes'/f'{name}_mesh.json').write_text(json.dumps(data,allow_nan=False))
            row.update(report,status='PASS')
        except Exception as e:
            row.update(status='IFC_FAILED',error=repr(e))
            # A failed IFC file must not be consumed downstream.
            if path.exists():path.rename(path.with_suffix('.failed.ifc'))
        rows.append(row);print(pid,row['status'],row.get('error',''),flush=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (out/'ifc_verification.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    print('Selected:',chosen,'Passed:',sum(r['status']=='PASS' for r in rows),'/',len(chosen))
    if any(r['status']!='PASS' for r in rows):raise SystemExit(1)

if __name__=='__main__':main()
