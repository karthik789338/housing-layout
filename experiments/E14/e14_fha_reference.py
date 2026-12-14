#!/usr/bin/env python3
"""E14: schematic FHA Design Manual p.4.3 reference case and partial route audit.
Dimensions, fixtures and door locations are explicit assumptions, not digitized measurements.
Run from project root. Existing results are never modified. No legal certification.
"""
import argparse,csv,hashlib,json,os,subprocess,sys
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from shapely.geometry import box,shape,LineString,Point
from shapely.ops import unary_union

SOURCE='https://www.huduser.gov/publications/pdf/fairhousing/fairch4.pdf'
LIMIT='Schematic reconstruction of HUD manual p.4.3 topology, not an exact scale drawing. Room dimensions, wall thickness, fixture boxes, door locations, synthetic thresholds and rug, friction and lighting are assumed. Modeled openings exclude assumed jambs but do not resolve a real door leaf, hardware or 90-degree opening. Route screen is conservative and excludes modeled doorway vicinity; it is not a compliance certificate. Full dwelling access, fixtures, maneuvering, slopes, surface properties, grab-bar reinforcement, jurisdiction and legal applicability remain UNKNOWN. No clinical validation.'
PID=20001

def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def read(p):return json.loads(Path(p).read_text())
def xyz(x,z,y=0):return dict(x=float(x),y=float(y),z=float(z))
def dimensions():
    # The HUD drawing shows living/dining/kitchen to the left, bedroom to the
    # right, bath below bedroom, two bath entrances. Storage is simplified.
    rooms={'living':('LivingRoom',(0,4,3,7.5)), 'dining':('DiningRoom',(0,2.6,3,4)),
           'kitchen':('Kitchen',(0,0,3,2.6)), 'hall':('Hallway',(3,0,4.2,7.5)),
           'bedroom':('Bedroom',(4.2,2.6,8,7.5)), 'bathroom':('Bathroom',(4.2,0,8,2.6))}
    # Width values are assumed *clear* model openings, not nominal door leaf sizes.
    connections=[('hall','bedroom','bed_hall', (4.2,5.3),.815),
                 ('hall','bathroom','bath_hall',(4.2,1.4),.815),
                 ('bedroom','bathroom','bath_bed',(6.35,2.6),.815)]
    # Open interfaces in common spaces; split shared wall segments consistently.
    open_pairs={frozenset(x) for x in [('living','dining'),('living','hall'),('dining','hall'),('dining','kitchen'),('kitchen','hall')]}
    objects=[('bed','Bed',6.75,5.7,1.55,.65,2.05),('wardrobe','Wardrobe',4.65,3.65,.55,2.,1.3),
             ('toilet','Toilet',6.15,.48,.43,.75,.65),('vanity','Sink',4.85,.5,.9,.8,.55),('tub','Bathtub',7.52,1.25,.7,.6,1.85),
             ('sofa','Sofa',.55,5.9,.8,.85,2.0),('table','DiningTable',1.3,3.3,1.1,.75,.65),('counter','CounterTop',.6,.4,1.,.9,.6)]
    return rooms,connections,open_pairs,objects

def make():
    rooms,con,opens,obs=dimensions();h={'rooms':[],'walls':[],'doors':[],'objects':[]};segments={};xs=sorted({v for _,(x0,y0,x1,y1) in rooms.values() for v in (x0,x1)});ys=sorted({v for _,(x0,y0,x1,y1) in rooms.values() for v in (y0,y1)})
    for rid,(kind,(x0,y0,x1,y1)) in rooms.items():
        h['rooms'].append(dict(id=rid,roomType=kind,floorPolygon=[xyz(x0,y0),xyz(x1,y0),xyz(x1,y1),xyz(x0,y1)]))
        for z in (y0,y1):
            xx=[x for x in xs if x0<=x<=x1]
            for a,b in zip(xx,xx[1:]):segments.setdefault(((a,z),(b,z)),[]).append(rid)
        for x in (x0,x1):
            yy=[y for y in ys if y0<=y<=y1]
            for a,b in zip(yy,yy[1:]):segments.setdefault(((x,a),(x,b)),[]).append(rid)
    # Coalesce adjacent collinear shared segments when their room pair agrees;
    # needed to keep a single wall available for door widening.
    groups={}
    for (a,b),rr in segments.items():
        horiz=a[1]==b[1];key=(horiz,a[1] if horiz else a[0],tuple(sorted(rr)))
        groups.setdefault(key,[]).append((a[0] if horiz else a[1],b[0] if horiz else b[1]))
    segs=[]
    for (hor,c,rr),ss in sorted(groups.items()):
        merged=[]
        for lo,hi in sorted(ss):
            if merged and abs(lo-merged[-1][1])<1e-8:merged[-1][1]=hi
            else:merged.append([lo,hi])
        for lo,hi in merged:
            a,b=((lo,c),(hi,c)) if hor else ((c,lo),(c,hi));segs.append((a,b,rr))
    for i,(a,b,rr) in enumerate(segs):
        ids={}
        for rid in rr:
            wid=f'w{i}_{rid}';ids[rid]=wid;h['walls'].append(dict(id=wid,roomId=rid,empty=frozenset(rr) in opens,polygon=[xyz(*a),xyz(*b),xyz(*b,y=2.7),xyz(*a,y=2.7)]))
        ln=LineString([a,b]);
        for r0,r1,did,xy,w in con:
            if set(rr)!={r0,r1} or ln.distance(Point(xy))>1e-8:continue
            mid=ln.project(Point(xy));half=(w+.06)/2
            need(mid-half>=.05 and mid+half<=ln.length-.05,'opening does not fit '+did)
            h['doors'].append(dict(id=did,room0=r0,room1=r1,wall0=ids[r0],wall1=ids[r1],holePolygon=[xyz(mid-half,0),xyz(mid+half,0,y=2.1)],openness=1.))
    need(len(h['doors'])==len(con),'missing modeled door')
    poses=[]
    for oid,typ,x,z,dx,dy,dz in obs:
        poses.append(dict(house_index=PID,object_id=oid,object_type=typ,status='BOX_DIMENSIONS_AND_POSE',x_m=x,y_m=dy/2,z_m=z,dx_m=dx,dy_m=dy,dz_m=dz,rx_deg=0,ry_deg=0,rz_deg=0))
    return h,poses

def threshold(height,beveled=None,slope=None):
    if height<=.00635+1e-9:return 'MEETS_MODELED_HEIGHT'
    if height>.0127+1e-9:return 'UNKNOWN_RAMP_REQUIRED'
    if beveled is None or slope is None:return 'UNKNOWN_BEVEL'
    return 'MEETS_MODELED_HEIGHT_AND_BEVEL' if beveled and slope<=.5 else 'BELOW_MODELED_BEVEL'

def audit(work):
    base=work/'results/E11/furnished_retrofit';out=work/'reference_audit';out.mkdir(exist_ok=False);rows=[];geo={}
    for line in (base/'candidates.jsonl').open():
        r=json.loads(line);gpath=r['geometry_path'];gp=Path(gpath);gp=gp if gp.is_absolute() else work/gp
        if gpath not in geo:geo[gpath]=read(gp)
        g=geo[gpath];ln=shape(r['route']);free=shape(g['free']);door_geoms=[shape(d['line']) for d in g['doors']];doorzone=unary_union([x.buffer(.60) for x in door_geoms]);away=ln.difference(doorzone);clear=away.distance(free.boundary)*2 if not away.is_empty else None
        checks=[]
        def add(rule,source,status,measured=None,minimum=None,note=''):
            checks.append(dict(candidate_id=r['candidate_id'],radius_m=r['radius_m'],baseline=r['baseline'],rule=rule,source=source,status=status,measured_m=measured,reference_m=minimum,note=note))
        add('FHA_R4_ROUTE_WIDTH','HUD 4.4','UNKNOWN' if clear is None else ('MEETS_CONSERVATIVE_MODEL' if clear>=.9144-1e-7 else 'BELOW_CONSERVATIVE_SCREEN'),clear,.9144,'2x minimum route-center clearance outside 0.60 m doorway buffers; failure is not legal noncompliance')
        # All three schematic interior openings, including both bathroom doors.
        for d in g['doors']:
            w=float(d['width_m']);add('FHA_R3_DOOR_'+d['id'],'HUD 3.5, 4.4','MEETS_MODELED_OPENING' if w>=.8128-1e-7 else 'BELOW_NOMINAL_MODEL',w,.8128,'Strict nominal target without permitted nominal tolerance; actual leaf/hardware and clear opening unverified')
        for d in r['door_crossings']:
            add('FHA_R4_THRESHOLD_'+d['id'],'HUD 4.4–4.5',threshold(d['threshold_height_m']),d['threshold_height_m'],.00635,'Model does not encode bevel or ramp; other thresholds not measured')
        add('ADA_403_5_1_ROUTE_WIDTH_REFERENCE','2010 ADA 403.5.1','UNKNOWN' if clear is None else ('MEETS_CONSERVATIVE_MODEL' if clear>=.915-1e-7 else 'BELOW_CONSERVATIVE_SCREEN'),clear,.915,'Engineering reference only; not a coverage finding; narrow segment exceptions not evaluated')
        for d in g['doors']:
            w=float(d['width_m']);add('ADA_404_2_3_DOOR_'+d['id'],'2010 ADA 404.2.3','MEETS_MODELED_OPENING' if w>=.815-1e-7 else 'BELOW_MODELED_OPENING',w,.815,'90-degree leaf geometry not verified')
        for rule,source in [('FULL_DWELLING_ROUTE','HUD 4.3'),('FIXTURE_CLEAR_FLOOR_SPACES','HUD Ch.7'),('GRAB_BAR_REINFORCEMENT','HUD Ch.6'),('ADA_MANEUVERING_TURNING_TRANSFER','2010 ADA 304, 404, 603–604'),('SURFACE_SLOPE_AND_SLIP_RESISTANCE','2010 ADA 302, 403'),('ICC_A117_1_ADOPTED_EDITION','Jurisdiction/edition not specified'),('LEGAL_APPLICABILITY','FHA and ADA scoping')]:add(rule,source,'UNKNOWN')
        rows.extend(checks)
    df=pd.DataFrame(rows);df.to_csv(out/'provision_evidence.csv',index=False);df.groupby(['rule','status']).size().rename('records').reset_index().to_csv(out/'rule_summary.csv',index=False);df[df.baseline].to_csv(out/'baseline_evidence.csv',index=False)
    dump(out/'summary.json',dict(evidence_rows=len(df),candidate_radius_records=int(df[['candidate_id','radius_m']].drop_duplicates().shape[0]),status=df.status.value_counts().to_dict(),full_compliance='UNKNOWN',limitations=LIMIT))

def prepare(root,work):
    need(not work.exists() or not any(work.iterdir()),'workspace already exists; preserve it')
    work.mkdir(parents=True,exist_ok=True);(work/'results').mkdir();
    for name in ('experiments','scripts','data'):
        if (root/name).exists():(work/name).symlink_to(root/name,target_is_directory=True)
    if (root/'results/E10').exists():(work/'results/E10').symlink_to(root/'results/E10',target_is_directory=True)
    src=work/'results/E09/procthor_inventory';src.mkdir(parents=True);aud=work/'results/E09/procthor_asset_audit';aud.mkdir();h,poses=make();(src/'pilot_houses.jsonl').write_text(json.dumps(dict(house_index=PID,house=h))+'\n');pd.DataFrame(poses).to_csv(aud/'object_poses.csv',index=False);dump(aud/'summary.json',dict(objects=len(poses),source_sha256={'pilot_houses.jsonl':sha(src/'pilot_houses.jsonl')},source='MANUAL_SCHEMATIC_BOXES_NOT_PROCTHOR_ASSETS'))
    rooms,con,_,_=dimensions();dump(work/'reference_assumptions.json',dict(source=SOURCE,printed_pages=['4.3','4.4','4.5'],case_id=PID,rooms_m={k:dict(type=v[0],bounds=list(v[1])) for k,v in rooms.items()},door_assumptions=con,limitations=LIMIT))

def run(root,work,workers,geometry_only=False):
    def execute(name,args=(),bio=False,marker=None):
        p=root/'experiments'/name;python=root/('.venv-biomechanics/bin/python' if bio else '.venv/bin/python');
        if marker and (work/marker).is_file():print('EXISTS',marker,flush=True);return
        print('RUN',name,*args,flush=True);subprocess.run([str(python),'-u',str(p),*map(str,args)],cwd=work,check=True)
        if marker:need((work/marker).is_file(),'missing output '+marker)
    execute('E09/e09_procthor_furnished_navigation.py',marker='results/E09/procthor_furnished_navigation/summary.json')
    execute('E11/e11_furnished_retrofit.py',('--seed',2034,'--random-designs',24),marker='results/E11/furnished_retrofit/summary.json')
    if not (work/'reference_audit/summary.json').exists():audit(work)
    if geometry_only:return
    dev=read(root/'results/E11/furnished_retrofit/manifest.json');local=read(work/'results/E11/furnished_retrofit/manifest.json');need(local['designs']==dev['designs'] and local['levels']==dev['levels'],'candidate bank differs')
    execute('E12/e12_furnished_monte_carlo.py',('--seed',2051,'--replicates',128,'--workers',1),True,'results/E12/furnished_monte_carlo/summary.json')
    execute('E13/e13_furnished_pareto.py',marker='results/E13/furnished_pareto/summary.json')
    execute('E14/e14_single_occupant.py',('--stage','freeze'),True,'results/E14/single_occupant/manifest.json')
    execute('E14/e14_budget_lifecycle.py',('--stage','freeze'),True,'results/E14/budget_lifecycle/manifest.json')
    execute('E14/e14_budget_lifecycle.py',('--stage','replay','--seed',2052,'--replicates',512,'--workers',1),True,'results/E14/budget_lifecycle/replay/summary.json')
    dump(work/'case_summary.json',dict(reference=read(work/'reference_assumptions.json'),navigation=read(work/'results/E09/procthor_furnished_navigation/summary.json'),generation=read(work/'results/E11/furnished_retrofit/summary.json'),audit=read(work/'reference_audit/summary.json'),optimization=read(work/'results/E14/budget_lifecycle/replay/summary.json'),limitations=LIMIT));print((work/'case_summary.json').read_text())

def selftest():
    h,p=make();assert len(h['rooms'])==6 and len(h['doors'])==3 and len(p)==8;assert threshold(.006)=='MEETS_MODELED_HEIGHT' and threshold(.012)=='UNKNOWN_BEVEL' and threshold(.012,True,.5)=='MEETS_MODELED_HEIGHT_AND_BEVEL' and threshold(.012,False,1)=='BELOW_MODELED_BEVEL';assert threshold(.02)=='UNKNOWN_RAMP_REQUIRED';print('[PASS] schematic topology and threshold evidence classification')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--stage',choices=['prepare','geometry','run']);a.add_argument('--self-test',action='store_true');a.add_argument('--workspace',type=Path,default=Path('results/E14/fha_reference'));v=a.parse_args();root=Path.cwd().resolve();work=v.workspace.resolve()
    if v.self_test:selftest()
    elif v.stage=='prepare':prepare(root,work)
    elif v.stage in ('geometry','run'):need((work/'reference_assumptions.json').is_file(),'prepare first');run(root,work,1,v.stage=='geometry')
    else:a.error('specify stage or self-test')
