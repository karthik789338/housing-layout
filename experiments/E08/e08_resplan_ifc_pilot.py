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

BASE=Path('results/E08/resplan_holdout_pilot')
OUT=Path('results/E08/resplan_ifc_pilot')
LIMIT=('Nominal estimated geometry only; original IFC adapter assumes 2.7 m height, '
       '0.15 m slab and opaque full-height barrier proxies. No repair, no replacements, '
       'no furniture, door leaves, material measurements, construction feasibility or '
       'compliance. IFC roundtrip verifies modeled geometry, not as-built accuracy. '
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
    data=dict(layout=name,units='m',source_ifc=path.name,objects=meshes,spaces=[],doors=[],route=dict(waypoints=list(m['route'].coords),length_m=m['route'].length),preview_furniture=[],provenance=m['props'],assumptions=dict(wall_height_m=adapter.HEIGHT,slab_depth_m=adapter.SLAB,barriers='full-height opaque proxies; no modeled door leaves or furniture'))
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
