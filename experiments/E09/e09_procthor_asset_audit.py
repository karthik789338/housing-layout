#!/usr/bin/env python3
"""E09a.2: source asset dimensions and pose coverage. No collision certification."""
import argparse,csv,hashlib,json,math
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import e09_procthor_inventory as inv

def registry(data):
    out={}
    for typ,assets in data.items():
        if not isinstance(assets,list): raise ValueError('unexpected database schema')
        for a in assets:
            k=a['assetId']; b=a.get('boundingBox',{})
            try:
                dims=np.array([float(b[x]) for x in 'xyz']); valid=bool(np.isfinite(dims).all() and (dims>0).all())
            except (KeyError,TypeError,ValueError): dims=np.full(3,np.nan);valid=False
            if k in out: raise ValueError('duplicate asset: '+k)
            out[k]=(a.get('objectType',typ),dims,valid)
    return out

def vec(p):
    v=np.array([float(p[k]) for k in 'xyz']);
    if not np.isfinite(v).all(): raise ValueError('nonfinite pose')
    return v

def extent(dims,rotation):
    # Unity Euler applies z, then x, then y extrinsically. Dimensions are local box sizes.
    r=Rotation.from_euler('zxy',rotation[[2,0,1]],degrees=True).as_matrix()
    return np.abs(r)@dims

def run(root,source,out):
    if out.exists() and any(out.iterdir()):raise ValueError('output directory not empty')
    db=root/'asset-database.json'; rev=(root/'asset_source_revision.txt').read_text().strip()
    expected=(root/'asset_SHA256SUMS').read_text().split()[0];assert inv.sha(db)==expected
    reg=registry(json.loads(db.read_text())); houses=[json.loads(s) for s in (source/'pilot_houses.jsonl').read_text().splitlines()]
    selected={int(r['house_index']) for r in csv.DictReader((source/'pilot_selection.csv').open())};assert len(houses)==len(selected) and {r['house_index'] for r in houses}==selected
    counts=Counter(); rows=[]; arows=[]; hrows=[]; doors=[]
    for item in houses:
        i=item['house_index']; h=item['house']; local=[]
        for o in inv.objects(h.get('objects',[])):
            k=o.get('assetId','UNKNOWN');counts[k]+=1; a=reg.get(k); r={'house_index':i,'object_id':o.get('id','UNKNOWN'),'asset_id':k}
            if a is None:r['status']='MISSING_ASSET'
            elif not a[2]:r['status']='INVALID_DIMENSIONS'
            else:
                typ,dims,_=a;r.update(object_type=typ,dx_m=dims[0],dy_m=dims[1],dz_m=dims[2])
                try:
                    p=vec(o['position']);rot=vec(o['rotation']);e=extent(dims,rot);r.update(x_m=p[0],y_m=p[1],z_m=p[2],rx_deg=rot[0],ry_deg=rot[1],rz_deg=rot[2],box_extent_x_m=e[0],box_extent_y_m=e[1],box_extent_z_m=e[2],status='BOX_DIMENSIONS_AND_POSE')
                except (ValueError,KeyError,TypeError):r['status']='INVALID_POSE'
            rows.append(r);local.append(r)
        for d in h.get('doors',[]):
            k=d.get('assetId','UNKNOWN'); a=reg.get(k); rr={'house_index':i,'door_id':d.get('id'),'asset_id':k,'room0':d.get('room0'),'room1':d.get('room1'),'asset_status':'FOUND' if a and a[2] else 'UNRESOLVED','openness':d.get('openness'),'openable':d.get('openable')}
            try:
                q=np.stack([vec(p) for p in d['holePolygon']]);rr.update(hole_local_width_m=float(np.ptp(q[:,0])),hole_local_height_m=float(np.ptp(q[:,1])))
            except (ValueError,KeyError,TypeError):rr['hole_status']='INVALID'
            else:rr['hole_status']='POSITIVE_DIMENSIONS' if rr['hole_local_width_m']>0 and rr['hole_local_height_m']>0 else 'INVALID'
            doors.append(rr)
        hrows.append({'house_index':i,'objects':len(local),'resolved_dimensions_pose':sum(r['status']=='BOX_DIMENSIONS_AND_POSE' for r in local),'unresolved':sum(r['status']!='BOX_DIMENSIONS_AND_POSE' for r in local)})
    orig={r['asset_id']:int(r['count']) for r in csv.DictReader((source/'pilot_asset_ids.csv').open())};assert dict(counts)==orig,'pilot object count mismatch'
    for k,n in sorted(counts.items()):
        a=reg.get(k);arows.append(dict(asset_id=k,instances=n,object_type=a[0] if a else '',status='FOUND' if a and a[2] else 'UNRESOLVED',dx_m=a[1][0] if a and a[2] else '',dy_m=a[1][1] if a and a[2] else '',dz_m=a[1][2] if a and a[2] else ''))
    out.mkdir(parents=True,exist_ok=True)
    def write(name,rr): inv.write(out/name,rr,list(dict.fromkeys(k for r in rr for k in r)))
    for name,rr in [('object_poses.csv',rows),('asset_coverage.csv',arows),('house_coverage.csv',hrows),('door_audit.csv',doors)]:write(name,rr)
    s=dict(houses=len(houses),registry_assets=len(reg),pilot_assets=len(counts),resolved_assets=sum(r['status']=='FOUND' for r in arows),objects=len(rows),object_status=dict(Counter(r['status'] for r in rows)),houses_all_objects_resolved=sum(r['unresolved']==0 for r in hrows),doors=len(doors),door_asset_status=dict(Counter(r['asset_status'] for r in doors)),door_hole_status=dict(Counter(r['hole_status'] for r in doors)),asset_revision=rev,asset_sha256=expected,source_sha256={n:inv.sha(source/n) for n in ['pilot_houses.jsonl','pilot_selection.csv','pilot_asset_ids.csv','summary.json']},limitations='Generation database local dimensions, not live collision geometry. Asset revision compatibility, box pivot offset and articulated state not verified. Rotated extents are provisional; no world bounds, furniture footprint or path feasibility claimed. Door holes local dimensions, not clear openings.')
    inv.dump(out/'summary.json',s);print(json.dumps(s,indent=2))

def test():
    r=registry({'Bed':[{'assetId':'a','boundingBox':{'x':1,'y':2,'z':3}}]});assert r['a'][2];assert np.allclose(extent(r['a'][1],np.array([0,90,0])),[3,2,1]);assert not registry({'Bed':[{'assetId':'b'}]})['b'][2];print('[PASS] asset schema, missing dimensions, rotation extent')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('data/external/ProcTHOR'));p.add_argument('--source',type=Path,default=Path('results/E09/procthor_inventory'));p.add_argument('--output',type=Path,default=Path('results/E09/procthor_asset_audit'));p.add_argument('--self-test',action='store_true');a=p.parse_args();test() if a.self_test else run(a.root,a.source,a.output)
