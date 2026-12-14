"""E08b.2c: final bounded recovery of the fixed ResPlan cohort.
Keep the existing 40 IFC successes; do not modify the original experiment.
Retry equivalent coordinate transform and 2.5 cm grid only where diagnosed.
Retry the three degenerate prisms with direct edge differences; no snapping,
triangle deletion, or relaxed geometric tolerance. Failed layouts stay in ledger.
"""
import argparse
import csv
import json
import math
import sys
import subprocess
import tempfile
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path.cwd() / 'scripts/datasets'))
import e08_resplan_holdout_pilot as h
import e08_resplan_ifc_tessellation_pilot as t
import resplan_topology_pilot as topo
import numpy as np
from shapely.affinity import affine_transform, translate, scale
from shapely.geometry import LineString, Polygon, box, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely import constrained_delaunay_triangles

BASE = Path('results/E08/resplan_holdout_pilot')
PREV = Path('results/E08/resplan_ifc_tessellation_pilot')
OUT = Path('results/E08/resplan_geometry_recovery')
DATA = Path('data/external/ResPlan/ResPlan.pkl')
TRANSFORM_IDS = {6369, 2069, 13018, 15432, 14070, 4756}
TRIANGLE_IDS = {12426, 5417, 16280}
ROUTE_ID = 407
need, read, write, digest = t.need, t.read, t.write, t.digest
mesh_edges = t.mesh_edges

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
    # Direct edge subtraction avoids rounding vertices twice.
    edges1 = vertices[faces[:,1]] - vertices[faces[:,0]]
    edges2 = vertices[faces[:,2]] - vertices[faces[:,0]]
    cross = np.cross(edges1, edges2)
    if not np.isfinite(cross).all() or np.any(np.all(cross == 0, axis=1)):
        raise ValueError('Degenerate prism triangle')
    volume=float(np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()/6.)
    if not math.isclose(volume,g.area*h,rel_tol=1e-9,abs_tol=1e-9):
        raise ValueError(f'Pre-export signed volume mismatch: {volume} != {g.area*h}')
    return vertices,faces

def metric_export(model, anchors, result, path, pid, grid_m):
    """Call the original exporter, changing only the affine arithmetic order."""
    row, safe, routes = result
    s = row['meters_per_raw_unit']; x0,y0 = model['origin']
    evidence = []
    def alternate(g, matrix):
        need(g.is_valid and not g.is_empty,'Invalid source feature')
        a = affine_transform(g, matrix)
        b = scale(translate(g, xoff=-x0, yoff=-y0), xfact=s, yfact=s, origin=(0,0))
        d = float(a.hausdorff_distance(b))
        area = abs(b.area - g.area*s*s)
        need(math.isfinite(d) and d <= 1e-9, 'Transformation coordinate discrepancy')
        need(area <= max(1e-9, g.area*s*s*1e-10), 'Transformation area discrepancy')
        evidence.append(dict(original_valid=bool(a.is_valid), alternate_valid=bool(b.is_valid),
                             hausdorff_m=d, area_error_m2=area))
        return b
    old = topo.affine_transform
    try:
        topo.affine_transform = alternate
        features = topo.export(model,anchors,result,path,pid)
    finally:
        topo.affine_transform = old
    if features:
        data = read(path)
        data['properties'].update(recovery_transform='translate_then_scale',
                                  actual_fine_route_grid_m=grid_m,
                                  route_resolution_note='fine is adapter label; actual grid recorded separately')
        write(path,data)
        # Independent validation in actual serialized metric coordinates.
        m=t.adapter.load_plan(path)
        need(math.isclose(m['route'].length,row['fine_length_m'],rel_tol=1e-7,abs_tol=1e-7),'Route length changed')
        need(math.isclose(m['route'].distance(m['free'].boundary),row['fine_clearance_m'],rel_tol=1e-7,abs_tol=1e-7),'Route clearance changed')
    return features, evidence


def recover_export(plan, pid, row_old, path):
    model=topo.prepare_once(plan); anchors=topo.fixed_anchors(model)
    row,safe,routes=h.evaluate(model,anchors,.20,1.)
    need(row['fine_status']==row_old['nominal_route_status'],'Original route status not reproduced')
    grid_m=.05
    if pid==ROUTE_ID:
        need(row['connectivity']=='CONNECTED' and row['fine_status']=='GRID_NO_PATH','Unexpected route failure')
        coords,status=h.component_grid(safe,*anchors,.025/model['scale'])
        if status!='PASS' or not coords:
            raise ValueError('Finer grid search: '+status)
        line=LineString(coords); clearance=line.distance(model['free'].boundary)*model['scale']
        need(model['free'].covers(line) and clearance>=.20-1e-8,'Finer route continuous clearance failed')
        routes['fine']=line
        row.update(fine_status='PASS',fine_length_m=line.length*model['scale'],fine_clearance_m=clearance)
        grid_m=.025
    else:
        need(row['fine_status']=='PASS','Unexpected original navigation status')
        for k,l in [('fine_length_m','route_length_m'),('fine_clearance_m','route_clearance_m')]:
            need(math.isclose(row[k],row_old[l],rel_tol=1e-7,abs_tol=1e-7),'Original route evidence not reproduced')
    feats, evidence=metric_export(model,anchors,(row,safe,routes),path,pid,grid_m)
    return row, evidence, grid_m, bool(feats)


def artifact_record(row, folder, src):
    t.validate_report(row,folder)
    pid=row['plan_id']
    return dict(geometry_path=str(src),geometry_sha256=digest(src),
                ifc_path=str(folder/f'resplan_{pid}.ifc'),mesh_path=str(folder/f'resplan_{pid}_mesh.json'),
                artifact_sha256=row['artifact_sha256'])


def run(out, resume):
    import ifcopenshell
    manifest=read(BASE/'manifest.json'); ids=manifest['ids']
    need(len(ids)==len(set(ids))==50 and manifest['split']=='test','Unexpected cohort')
    records, hashes=t.source(BASE)
    old={i:read(PREV/'checkpoints'/f'{i}.json') for i in ids}
    recs={r['plan_id']:r for r in records}
    need(all(all(old[i][k]==v for k,v in recs[i].items()) for i in ids),'Original input records changed')
    need({i for i,r in old.items() if r['status']!='PASS'}==TRANSFORM_IDS|TRIANGLE_IDS|{ROUTE_ID},'Unexpected failure cohort')
    need(all(old[i]['status']=='IFC_FAILED' for i in TRIANGLE_IDS),'Unexpected IFC failure status')
    need(all(not old[i]['exported'] for i in TRANSFORM_IDS|{ROUTE_ID}),'Unexpected export status')
    for i in ids:
        cp=PREV/'checkpoints'/f'{i}.json'; hashes[str(cp)]=digest(cp)
        if old[i]['status']=='PASS': t.validate_report(old[i], PREV/'plans'/str(i))
    # Original holdout input hashes must still match, including the dataset.
    for key,value in manifest['input_sha256'].items():
        f=Path(key); need(digest(f)==value,'Holdout input changed: '+key); hashes[key]=value
    for f in [Path(__file__),Path(t.__file__),Path(t.adapter.__file__),PREV/'summary.json',PREV/'manifest.json']:
        hashes[str(f)]=digest(f)
    run_manifest=dict(ids=ids, input_sha256=hashes, ifcopenshell_version=ifcopenshell.version,
                      transform_ids=sorted(TRANSFORM_IDS),triangle_ids=sorted(TRIANGLE_IDS),route_id=ROUTE_ID)
    if resume: need(read(out/'manifest.json')==run_manifest,'Recovery manifest mismatch')
    else:
        out.mkdir(parents=True,exist_ok=False);write(out/'manifest.json',run_manifest)
    for sub in ('geometry','plans','checkpoints','worker_logs','failed_attempts','diagnostics'):
        (out/sub).mkdir(exist_ok=True)
    from inspect_resplan import GeometryUnpickler
    with DATA.open('rb') as f: data=GeometryUnpickler(f).load()
    targets=TRANSFORM_IDS|{ROUTE_ID}; plans={}
    for p in data:
        i=int(p['id'])
        if i in targets:
            need(i not in plans,'Duplicate dataset ID');plans[i]=p
    need(set(plans)==targets,'Recovery dataset plans missing')
    results=[]
    for i in ids:
        prev=old[i]; cp=out/'checkpoints'/f'{i}.json'
        row=dict(plan_id=i,original_status=prev['status'],original_navigation_stable=prev['navigation_stable'],
                 original_nominal_route_status=prev['nominal_route_status'],original_metric_export_status=prev['metric_export_status'])
        if cp.exists():
            row=read(cp)
            if row['status']=='PASS':
                need(digest(Path(row['geometry_path']))==row['geometry_sha256'],'Geometry checkpoint changed')
                t.validate_report(row,Path(row['ifc_path']).parent)
        elif prev['status']=='PASS':
            row.update(status='PASS',method='REUSE_TESSELLATION',route_grid_m=.05,
                       route_length_m=prev['route_length_m'],route_clearance_m=prev['route_clearance_m'])
            row.update(artifact_record(prev,PREV/'plans'/str(i),BASE/'geometry'/f'{i}.geojson'))
            write(cp,row)
        else:
            row['method']='DIRECT_EDGE_TRIANGLE_RETRY' if i in TRIANGLE_IDS else ('FINER_GRID_AND_TRANSFORM' if i==ROUTE_ID else 'EQUIVALENT_TRANSFORM')
            try:
                if i in TRIANGLE_IDS:
                    src=BASE/'geometry'/f'{i}.geojson'; l=prev['route_length_m']; c=prev['route_clearance_m']; grid=.05
                else:
                    src=out/'geometry'/f'{i}.geojson'
                    if src.exists(): src.unlink() # only own uncommitted recovery output
                    rr, ev, grid, valid=recover_export(plans[i],i,prev,src)
                    write(out/'diagnostics'/f'{i}.json',dict(route=rr,transform_evidence=ev,actual_grid_m=grid))
                    if not valid: raise ValueError('Equivalent transformation remains invalid: '+rr['metric_invalid_feature_indices'])
                    l,c=rr['fine_length_m'],rr['fine_clearance_m']
                row.update(route_grid_m=grid,route_length_m=l,route_clearance_m=c,geometry_path=str(src),geometry_sha256=digest(src))
            except Exception as e:
                row.update(status='EXPORT_RECOVERY_FAILED',error=f'{type(e).__name__}: {e}')
            else:
                folder=out/'plans'/str(i)
                if folder.exists():
                    orphan=Path(tempfile.mkdtemp(prefix=f'{i}_orphan_',dir=out/'failed_attempts'));folder.rename(orphan/'artifacts')
                tmp=Path(tempfile.mkdtemp(prefix=f'{i}_',dir=out/'failed_attempts'))
                log=out/'worker_logs'/f'{i}.log'
                cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(src),str(tmp),str(i),str(l),str(c)]
                with log.open('a') as f: rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
                if rc==0:
                    report=read(tmp/'report.json');need(report['plan_id']==i and report['status']=='PASS','Invalid worker report')
                    t.validate_report(report,tmp);tmp.rename(folder)
                    row.update(status='PASS',**artifact_record(report,folder,src))
                    row.update(max_volume_error_m3=report['max_volume_error_m3'],max_footprint_error_m2=report['max_footprint_error_m2'])
                else: row.update(status='IFC_RECOVERY_FAILED',worker_returncode=rc,worker_log=str(log),failed_artifacts=str(tmp))
            write(cp,row)
        results.append(row);print(f'{i}: {row["status"]} ({row["method"]})',flush=True)
    fields=list(dict.fromkeys(k for r in results for k in r))
    with (out/'recovery_verification.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:json.dumps(v,sort_keys=True) if isinstance(v,dict) else v for k,v in r.items()} for r in results])
    passed=[r for r in results if r['status']=='PASS']; recovered=[r for r in passed if r['original_status']!='PASS']
    summary=dict(selected_plans=len(ids),original_passed=sum(r['status']=='PASS' for r in old.values()),final_passed=len(passed),recovered=len(recovered),recovered_ids=[r['plan_id'] for r in recovered],status=dict(Counter(r['status'] for r in results)),regressions=sum(r['original_status']=='PASS' and r['status']!='PASS' for r in results),original_navigation_stable_and_final_passed=sum(r['original_navigation_stable'] for r in passed),remaining_ids=[r['plan_id'] for r in results if r['status']!='PASS'],limitations='Post-hoc targeted recovery; original 40 successes reused, not rerun. Same source polygons and original IFC tolerances; alternative arithmetic only, no snapping or deletion. Plan 407 recovery nominal radius only; original navigation stability unchanged. No measured building geometry, compliance or clinical validation.')
    write(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


def self_test():
    for g in [box(0,0,2,3),Polygon([(0,0),(4,0),(4,1),(1,1),(1,4),(0,4)]),box(0,0,5,5).difference(box(1,1,2,3)),Polygon([(0,0),(1,0),(2,0),(2,2),(0,2)])]:
        v,f=prism_mesh(g,2.7);need(len(v)>0 and len(f)>0,'Empty mesh')
    # Triangle whose near-origin differences vanish after centering at x=1.
    v=np.array([[0.,0.,0.],[1e-20,0.,0.],[0.,1e-20,0.]])
    centered=v-np.array([1.,1.,0.]);need(np.all(np.cross(centered[1]-centered[0],centered[2]-centered[0])==0),'Cancellation control failed')
    need(np.any(np.cross(v[1]-v[0],v[2]-v[0])!=0),'Direct edge control failed')
    plan=dict(id=1,area=18.6,bedroom=box(100,200,103,203),bathroom=box(103.2,200,106.2,203),door=box(103,201.05,103.2,201.95),wall=unary_union([box(103,200,103.2,201.05),box(103,201.95,103.2,203)]))
    m=topo.prepare_once(plan);a=topo.fixed_anchors(m);result=h.evaluate(m,a,.20,1.)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'1.geojson';feats,ev=metric_export(m,a,result,p,1,.05)
        need(feats and all(x['alternate_valid'] for x in ev),'Alternative export failed')
        need(read(p)['properties']['actual_fine_route_grid_m']==.05,'Missing grid provenance')
    print('PASS: prism tests, cancellation control, equivalent metric export and route verification')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--resume',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--worker',nargs=5,help=argparse.SUPPRESS);a=ap.parse_args()
    if a.worker:
        src,dest,i,l,c=a.worker;t.prism_mesh=prism_mesh;t.worker(Path(src),Path(dest),int(i),float(l),float(c))
    elif a.self_test:self_test()
    else:run(a.output,a.resume)
