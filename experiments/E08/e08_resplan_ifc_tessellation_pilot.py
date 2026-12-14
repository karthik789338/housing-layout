"""Held-out ResPlan IFC conversion audit. No repair or replacement of failed plans.
Run from SafeRetrofit root. Per-plan isolated workers and resumable checkpoints.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil

sys.path.insert(0, str(Path.cwd()/'scripts'/'datasets'))
import resplan_build_ifc as adapter

# Original driver and load_plan are retained; the only construction change is
# the representation of each extruded polygon. No source-coordinate snapping.
import importlib.util
import numpy as np
from shapely import constrained_delaunay_triangles
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from collections import defaultdict
parts=adapter.parts
HEIGHT=adapter.HEIGHT
SLAB=adapter.SLAB


def mesh_edges(faces):
    edges=defaultdict(list)
    for face in faces:
        for a,b in zip(face, list(face[1:])+[face[0]]):
            edges[tuple(sorted((int(a),int(b))))].append((int(a),int(b)))
    return edges


def prism_mesh(g, h):
    if not g.is_valid or g.is_empty or g.area<=0 or h<=0:
        raise ValueError('Invalid prism source')
    tris=list(constrained_delaunay_triangles(g).geoms)
    if not tris or any(t.geom_type!='Polygon' or t.area<=0 for t in tris):
        raise ValueError('Invalid constrained triangulation')
    union=unary_union(tris)
    tol=max(1e-10, g.area*1e-10)
    if union.symmetric_difference(g).area>tol or abs(sum(t.area for t in tris)-g.area)>tol:
        raise ValueError('Triangulation changes footprint or overlaps')
    index={}; xy=[]; caps=[]
    for tri in tris:
        coords=list(orient(tri,sign=1.).exterior.coords)[:-1]
        if len(coords)!=3:raise ValueError('Nontriangular cap')
        ids=[]
        for pt in coords:
            pt=tuple(map(float,pt[:2]))
            if pt not in index:index[pt]=len(xy);xy.append(pt)
            ids.append(index[pt])
        if len(set(ids))!=3:raise ValueError('Degenerate cap')
        caps.append(ids)
    n=len(xy)
    vertices=np.asarray([(x,y,z) for z in (0.,float(h)) for x,y in xy],float)
    faces=[]
    for a,b,c in caps:faces.extend([(c,b,a),(a+n,b+n,c+n)])
    for occurrences in mesh_edges(caps).values():
        if len(occurrences)==1:
            a,b=occurrences[0]
            faces.extend([(a,b,b+n),(a,b+n,a+n)])
        elif len(occurrences)!=2 or occurrences[0]!=occurrences[1][::-1]:
            raise ValueError('Nonmanifold cap or inconsistent winding')
    faces=np.asarray(faces,dtype=int)
    for occurrences in mesh_edges(faces).values():
        if len(occurrences)!=2 or occurrences[0]!=occurrences[1][::-1]:
            raise ValueError('Prism not closed and consistently oriented')
    # Compute signed volume with local origin to reduce cancellation.
    tri=(vertices-vertices.mean(axis=0))[faces]
    if np.any(np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)==0):
        raise ValueError('Degenerate prism triangle')
    volume=float(np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()/6.)
    if not math.isclose(volume,g.area*h,rel_tol=1e-9,abs_tol=1e-9):
        raise ValueError(f'Pre-export signed volume mismatch: {volume} != {g.area*h}')
    return vertices,faces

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
        vertices, faces = prism_mesh(g, h)
        points = f.create_entity('IfcCartesianPointList3D', CoordList=vertices.tolist())
        mesh = f.create_entity('IfcTriangulatedFaceSet', Coordinates=points,
                               Closed=True, CoordIndex=(faces+1).tolist())
        rep = f.create_entity('IfcShapeRepresentation', ContextOfItems=body,
                              RepresentationIdentifier='Body',
                              RepresentationType='Tessellation', Items=[mesh])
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
        top = [Polygon(v[face,:2]) for face in faces
               if np.all(np.abs(v[face,2]-(z+h))<1e-6)
               and Polygon(v[face,:2]).area>0]
        if not top or unary_union(top).symmetric_difference(g).area>max(1e-6,g.area*1e-5):
            raise ValueError(f'{name}: top footprint mismatch')
        errors.append(err);footprint_errors.append(delta)
        if not semantic:
            meshes.append(dict(name=name,guid=e.GlobalId,ifc_class=e.is_a(),vertices=v.tolist(),faces=faces.tolist(),volume_m3=volume,bounds_min=v.min(axis=0).tolist(),bounds_max=v.max(axis=0).tolist()))
    return meshes,dict(ifc_spaces=len(reopened.by_type('IfcSpace')),physical_meshes=len(meshes),max_volume_error_m3=max(errors),max_footprint_error_m2=max(footprint_errors))



adapter.create_ifc = create_ifc


BASE=Path('results/E08/resplan_holdout_pilot')
OUT=Path('results/E08/resplan_ifc_tessellation_pilot')
LIMIT=('Nominal estimated geometry only; alternative IFC4 tessellation adapter assumes 2.7 m height, '
       '0.15 m slab and opaque full-height barrier proxies. No coordinate repair, no replacements, '
       'no furniture, door leaves, material measurements, construction feasibility or '
       'compliance. Constrained triangulated prism; original volume and footprint tolerances retained; additional pre-export signed volume, edge winding and top footprint checks. IFC roundtrip verifies modeled geometry, not as-built accuracy. '
       'Only nominal exported plans attempted; all selected plans retained in denominator.')

def need(ok,msg):
    if not ok: raise ValueError(msg)

def read(p): return json.loads(p.read_text())
def write(p,o):
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(o,indent=2,allow_nan=False)); t.replace(p)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def source(base):
    mf=read(base/'manifest.json'); s=read(base/'summary.json'); ids=list(map(int,mf['ids']))
    need(mf['split']=='test' and len(ids)==len(set(ids))==mf['n']==s['selected_plans'],'Invalid test manifest')
    stable=set(s['stable_ids']); exported=set(s['nominal_exported_ids'])
    need(stable<=set(ids) and exported<=set(ids),'Unexpected summary IDs')
    need(len(stable)==s['stable_all_radii_scales_grids'],'Stable count mismatch')
    need(s['scenario_rows']==9*len(ids),'Unexpected scenario count')
    rows={}; hashes={str(base/f):digest(base/f) for f in ('manifest.json','summary.json','route_scenarios.csv')}
    with (base/'route_scenarios.csv').open() as f:
        for r in csv.DictReader(f):
            k=(int(r['plan_id']),float(r['radius_m']),float(r['scale_multiplier']))
            need(k not in rows,'Duplicate route scenario'); rows[k]=r
    need(set(rows)=={(i,r,m) for i in ids for r in (.2,.25,.35) for m in (.95,1.,1.05)},'Scenario coverage mismatch')
    actual_stable={i for i in ids if all(rows[i,r,m][t+'_status']=='PASS' for r in (.2,.25,.35) for m in (.95,1.,1.05) for t in ('fine','coarse'))}
    need(actual_stable==stable,'Stable IDs mismatch')
    need({i for i in ids if rows[i,.2,1.]['metric_export_status']=='PASS'}==exported,'Export IDs mismatch')
    records=[]
    for i in ids:
        r=rows[i,.2,1.]; p=base/'geometry'/f'{i}.geojson'
        rec=dict(plan_id=i,navigation_stable=i in stable,nominal_route_status=r['fine_status'],metric_export_status=r['metric_export_status'] or 'NOT_EXPORTED',metric_invalid_feature_indices=r.get('metric_invalid_feature_indices',''),route_length_m=float(r['fine_length_m']) if r['fine_length_m'] else None,route_clearance_m=float(r['fine_clearance_m']) if r['fine_clearance_m'] else None,exported=i in exported)
        if i in exported:
            need(p.is_file(),f'Missing geometry {i}'); hashes[str(p)]=digest(p); rec['geometry_sha256']=hashes[str(p)]
        records.append(rec)
    return records,hashes

def worker(src,dest,pid,length,clearance):
    m=adapter.load_plan(src)
    need(m['stats']['plan_id']==pid,'Plan ID mismatch')
    need(math.isclose(m['route'].length,length,rel_tol=1e-7,abs_tol=1e-7),'Route length changed')
    need(math.isclose(m['route'].distance(m['free'].boundary),clearance,rel_tol=1e-7,abs_tol=1e-7),'Route clearance changed')
    name=f'resplan_{pid}'; path=dest/f'{name}.ifc'
    meshes,report=adapter.create_ifc(m,path)
    data=dict(layout=name,units='m',source_ifc=path.name,objects=meshes,spaces=[],doors=[],route=dict(waypoints=list(m['route'].coords),length_m=m['route'].length),preview_furniture=[],provenance=m['props'],assumptions=dict(wall_height_m=adapter.HEIGHT,slab_depth_m=adapter.SLAB,barriers='full-height opaque proxies; no modeled door leaves or furniture',representation='IfcTriangulatedFaceSet'))
    mesh=dest/f'{name}_mesh.json';write(mesh,data)
    write(dest/'report.json',dict(status='PASS',**m['stats'],**report,artifact_sha256={p.name:digest(p) for p in (path,mesh)}))

def validate_report(row, folder):
    if row['status']=='PASS':
        expected={f"resplan_{row['plan_id']}.ifc",f"resplan_{row['plan_id']}_mesh.json"}
        need(set(row['artifact_sha256'])==expected,'Missing artifact hashes')
        for n,h in row['artifact_sha256'].items():need(digest(folder/n)==h,'Artifact changed: '+n)

def run(base,out,resume=False,limit=None):
    import ifcopenshell # fail before creating outputs if dependency absent
    records,hashes=source(base)
    if limit is not None:
        need(1<=limit<=len(records),'Invalid smoke size'); records=records[:limit]
    manifest=dict(records=records,input_sha256=hashes,script_sha256=digest(Path(__file__)),adapter_sha256=digest(Path(adapter.__file__)),ifcopenshell_version=ifcopenshell.version,scope='full' if limit is None else 'smoke_prefix')
    if resume:need(read(out/'manifest.json')==manifest,'Resume manifest mismatch')
    else:out.mkdir(parents=True,exist_ok=False);write(out/'manifest.json',manifest)
    for n in ('plans','checkpoints','worker_logs','failed_attempts'):(out/n).mkdir(exist_ok=True)
    results=[]
    for j,rec in enumerate(records,1):
        i=rec['plan_id']; cp=out/'checkpoints'/f'{i}.json';folder=out/'plans'/str(i)
        if cp.exists():
            row=read(cp);need(all(row[k]==v for k,v in rec.items()),'Checkpoint mismatch');validate_report(row,folder)
        elif not rec['exported']:
            row=dict(rec,status='NOT_ATTEMPTED_EXPORT_UNAVAILABLE');write(cp,row)
        else:
            # If killed after moving worker output but before writing checkpoint, preserve orphan output.
            if folder.exists():
                orphan=Path(tempfile.mkdtemp(prefix=f'{i}_orphan_',dir=out/'failed_attempts'));folder.rename(orphan/'artifacts')
            tmp=Path(tempfile.mkdtemp(prefix=f'{i}_',dir=out/'failed_attempts'))
            src=base/'geometry'/f'{i}.geojson'
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(src),str(tmp),str(i),str(rec['route_length_m']),str(rec['route_clearance_m'])]
            log=out/'worker_logs'/f'{i}.log'
            with log.open('a') as f:
                proc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
            if proc.returncode==0:
                report=read(tmp/'report.json');need(report['plan_id']==i and report['status']=='PASS','Bad worker report')
                # Keep original route evidence; report uses separately calculated route length.
                report['ifc_route_length_m']=report.pop('route_length_m')
                row=dict(rec,**{k:v for k,v in report.items() if k!='plan_id'});validate_report(row,tmp);tmp.rename(folder)
            else:
                row=dict(rec,status='IFC_FAILED',worker_returncode=proc.returncode,worker_log=str(log),failed_artifacts=str(tmp))
            write(cp,row)
        results.append(row); print(f'[{j}/{len(records)}] {i}: {row["status"]}',flush=True)
    # No failed attempt is silently omitted.
    fields=list(dict.fromkeys(k for r in results for k in r))
    with (out/'ifc_verification.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:json.dumps(v,sort_keys=True) if isinstance(v,dict) else v for k,v in r.items()} for r in results])
    passed=[r for r in results if r['status']=='PASS'];attempted=sum(r['exported'] for r in results)
    summary=dict(selected_plans=len(results),nominal_exported=attempted,ifc_attempted=attempted,ifc_passed=len(passed),status=dict(Counter(r['status'] for r in results)),navigation_stable=sum(r['navigation_stable'] for r in results),stable_and_exported=sum(r['navigation_stable'] and r['exported'] for r in results),stable_and_ifc_passed=sum(r['navigation_stable'] for r in passed),ifc_passed_ids=[r['plan_id'] for r in passed],max_volume_error_m3=max((r['max_volume_error_m3'] for r in passed),default=None),max_footprint_error_m2=max((r['max_footprint_error_m2'] for r in passed),default=None),limitations=LIMIT)
    write(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

def self_test():
    for g in [box(0,0,2,3), Polygon([(0,0),(4,0),(4,1),(1,1),(1,4),(0,4)]),
              box(0,0,5,5).difference(box(1,1,2,3)),
              Polygon([(0,0),(1,0),(2,0),(2,2),(0,2)]),
              box(1e5,1e5,1e5+3,1e5+4)]:
        v,f=prism_mesh(g,2.7)
        need(len(v)>0 and len(f)>0,'Empty mesh')
    print('PASS: convex, concave, hole, collinear and translated prism tests')
    adapter.self_test()
    with tempfile.TemporaryDirectory() as t:
        root=Path(t); (root/'geometry').mkdir()
        write(root/'manifest.json',dict(split='test',ids=[1,2],n=2));write(root/'summary.json',dict(selected_plans=2,stable_ids=[1,2],stable_all_radii_scales_grids=2,nominal_exported_ids=[1],scenario_rows=18))
        write(root/'geometry/1.geojson',{})
        rows=[dict(plan_id=i,radius_m=r,scale_multiplier=m,fine_status='PASS',coarse_status='PASS',fine_length_m=3,fine_clearance_m=.5,metric_export_status=('PASS' if i==1 else 'INVALID_TRANSFORMED_FEATURE') if (r,m)==(.2,1.) else '') for i in (1,2) for r in (.2,.25,.35) for m in (.95,1.,1.05)]
        with (root/'route_scenarios.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        records,_=source(root);need(len(records)==2 and records[0]['exported'] and not records[1]['exported'],'Denominator test failed')
        need(records[1]['navigation_stable'],'Navigation/export distinction failed')
    print('PASS: source coverage and navigation/export distinction')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=BASE);ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--resume',action='store_true');ap.add_argument('--limit',type=int);ap.add_argument('--self-test',action='store_true');ap.add_argument('--worker',nargs=5,help=argparse.SUPPRESS);a=ap.parse_args()
    if a.worker:
        src,dest,i,l,c=a.worker;worker(Path(src),Path(dest),int(i),float(l),float(c))
    elif a.self_test:self_test()
    else:run(a.input,a.output,a.resume,a.limit)
