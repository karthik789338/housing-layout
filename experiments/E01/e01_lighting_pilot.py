"""E01c lighting design pilot. Run from SafeRetrofit root.
Uses verified E01a IFC and E01b furnished routes. No input files modified.
Assumed optical properties, source geometry and activation times are scenarios,
not field measurements or clinical thresholds.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon, MultiPoint, shape, box

STRUCT = Path('results/E01/structural_pilot')
FIX = Path('results/E01/fixture_pilot')
OUT = Path('results/E01/lighting_pilot')
TARGETS = (1., 5., 10., 20., 50.)
SPACINGS = (.5, 1., 2.)
REFLECTANCE = {'none': .30, 'moderate': .15, 'high': .05}
DELAYS = {'manual': 2., 'motion': .5, 'continuous': 0.}
SPEED = .75
REF_FLUX = 100.
MAX_FLUX = 1000.
RADIUS = .05
SENSOR_OFFSET = .03


def mean_on_route(d, v):
    return float(np.trapezoid(v, d) / d[-1])


def positions(line, free, spacing):
    ds = np.linspace(0., line.length, math.ceil(line.length / spacing) + 1)
    xy = [tuple(line.interpolate(float(d)).coords[0]) for d in ds]
    if not all(free.covers(Point(p).buffer(RADIUS + .001)) for p in xy):
        raise ValueError('source projection lacks clearance')
    if any(math.dist(a,b) <= 2*RADIUS for a,b in itertools.combinations(xy,2)):
        raise ValueError('source disks overlap')
    assert np.diff(ds).max() <= spacing + 1e-9
    return ds, xy


def flux_for_target(target, ref_mean):
    if not math.isfinite(ref_mean) or ref_mean <= 0:
        raise ValueError('reference scene has zero or invalid mean')
    required = REF_FLUX * target / ref_mean
    return required, min(required, MAX_FLUX)


def below_length(d, v, threshold):
    """Exact integral of below-threshold indicator for piecewise linear samples."""
    total = 0.
    for a,b,x,y in zip(d[:-1],d[1:],v[:-1],v[1:]):
        if x < threshold and y < threshold: total += b-a
        elif x < threshold <= y: total += (b-a)*(threshold-x)/(y-x)
        elif y < threshold <= x: total += (b-a)*(threshold-y)/(x-y)
    return float(total)


def exposure(d, lux, delay, speed=SPEED):
    # All sources switch on together. No switch-off on this outbound route.
    on = min(d[-1], max(0., delay*speed))
    active_d = np.unique(np.r_[on, d[d>on]])
    active_v = np.interp(active_d,d,lux)
    integral = float(np.trapezoid(active_v,active_d)) if len(active_d)>1 else 0.
    return dict(on_distance_m=float(on), travel_time_s=float(d[-1]/speed),
                unlit_time_s=float(on/speed), experienced_mean_lux=integral/d[-1],
                experienced_distance_below_5lux_m=on+below_length(active_d,active_v,5.),
                experienced_min_lux=0. if on>0 else float(lux.min()))


def material(name,rho):
    return f'\nvoid plastic {name}\n0\n0\n5 {rho} {rho} {rho} 0 0\n'


def prism_faces(o):
    """E01b objects are rectangular prisms. Reject any different representation."""
    p=shape(o['footprint']); x,y,X,Y=p.bounds
    if p.geom_type!='Polygon' or not p.equals(box(x,y,X,Y)):
        raise ValueError('nonrectangular fixture requires explicit meshing')
    z,Z=o['z_min_m'],o['z_max_m']
    if Z<=z: raise ValueError('nonpositive fixture height')
    a,b,c,d=(x,y,z),(X,y,z),(X,Y,z),(x,Y,z)
    A,B,C,D=(x,y,Z),(X,y,Z),(X,Y,Z),(x,Y,Z)
    return [(d,c,b,a),(A,B,C,D),(a,b,B,A),(b,c,C,B),(c,d,D,C),(d,a,A,D)]


def geometry(cfg, model, feat, ifc_path, engine):
    import ifcopenshell
    import ifcopenshell.geom
    f=ifcopenshell.open(str(ifc_path))
    settings=ifcopenshell.geom.settings(); settings.set('use-world-coords',True); settings.set('weld-vertices',True)
    objects=[]; tops=[]
    for cls,mat in [('IfcWall','wall'),('IfcSlab','floor'),('IfcBuildingElementProxy','feature')]:
        for e in f.by_type(cls):
            if not e.Representation: continue
            result=ifcopenshell.geom.create_shape(settings,e)
            v=np.array(result.geometry.verts,float).reshape(-1,3).copy()
            faces=np.array(result.geometry.faces,int).reshape(-1,3).copy()
            if len(v)==0 or len(faces)==0 or not np.isfinite(v).all(): raise ValueError('invalid IFC mesh')
            objects.append((v,faces,mat))
            if mat=='feature':
                tops.append((MultiPoint(v[:,:2]).convex_hull,float(v[:,2].max())))
    text=''.join(material(n,r) for n,r in [('wall',.75),('floor',.30),('ceiling',.80),('furniture',.35),('fixture',.55),('bar',.40)])
    # Feature material added separately for each contrast scenario.
    for i,(v,faces,mat) in enumerate(objects):
        for j,face in enumerate(faces):
            tri=v[face]
            if np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0]))/2>1e-12:
                text+=engine.polygon(f'mesh_{i}_{j}',mat,tri)
    for i,room in enumerate(cfg['spaces']):
        x,y,w,h=[room[k] for k in ('x','y','w','h')]
        text+=engine.polygon(f'ceiling_{i}','ceiling',[(x,y,2.7),(x,y+h,2.7),(x+w,y+h,2.7),(x+w,y,2.7)])
    for i,o in enumerate(model['objects']+feat['floor_features']):
        mat={'furniture':'furniture','fixture':'fixture','grab_bar_proxy':'bar','traversable_floor_feature':'feature'}[o['kind']]
        for j,face in enumerate(prism_faces(o)):
            text+=engine.polygon(f'fixture_{i}_{j}',mat,face)
        if mat=='feature': tops.append((shape(o['footprint']),o['z_max_m']))
    return text,tops


def sample_route(line, tops):
    d=np.linspace(0.,line.length,math.ceil(line.length/.10)+1)
    pts=[];rho_flag=[]
    for s in d:
        p=line.interpolate(float(s)); hits=[z for foot,z in tops if foot.covers(p)]
        pts.append([p.x,p.y,max(hits,default=0.)+SENSOR_OFFSET]);rho_flag.append(bool(hits))
    return d,np.asarray(pts),np.asarray(rho_flag)


def scene_text(geom, contrast, xy, flux, engine):
    text=material('feature',REFLECTANCE[contrast])+geom
    for i,(x,y) in enumerate(xy): text+=engine.disk_light(f'light_{i}',x,y,flux)
    return text


def trace(text,path,points,engine,pr):
    path=path.with_suffix('.rad');path.write_text(text)
    octree=path.with_suffix('.oct');octree.write_bytes(pr.oconv(str(path),frozen=True))
    v=engine.trace_illuminance(octree,points,ambient_bounces=2)
    if v.shape!=(len(points),) or not np.isfinite(v).all() or np.any(v<0): raise ValueError('invalid illuminance array')
    return v


def self_test():
    from shapely.geometry import LineString
    l=LineString([(1,1),(3,1),(3,3)])
    d,p=positions(l,box(0,0,4,4),.5);assert len(p)==9 and d[-1]==4
    assert flux_for_target(10,5)==(200.,200.)
    assert flux_for_target(50,1)==(5000.,1000.)
    d=np.array([0.,2.,4.]);v=np.array([2.,6.,10.]);assert below_length(d,v,5)==1.5
    assert exposure(d,v,0)['experienced_mean_lux']==6.
    assert exposure(d,v,2,speed=1)['experienced_mean_lux']==4.
    assert exposure(d,v,10)['experienced_distance_below_5lux_m']==4.
    ds,pts,flag=sample_route(l,[(box(1.4,.8,1.6,1.2),.012)]);assert abs(pts[:,2].max()-.042)<1e-12 and flag.any()
    o={'footprint':box(0,0,1,2).__geo_interface__,'z_min_m':0,'z_max_m':.1};assert len(prism_faces(o))==6
    assert REFLECTANCE['none']>REFLECTANCE['moderate']>REFLECTANCE['high']
    print('[PASS] placement, flux scaling/cap, exact threshold exposure, activation, elevated sensors, fixture prism, reflectance scenarios')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--output',type=Path,default=OUT);ap.add_argument('--layout',choices=['A','B','C','D']);ap.add_argument('--all-structural',action='store_true');ap.add_argument('--grab',choices=['existing','toilet','additional'],default='existing');ap.add_argument('--transition',choices=['matched','small','large'],default='large');ap.add_argument('--rug',choices=['existing','secured','removed'],default='existing');args=ap.parse_args()
    if args.self_test: self_test();return
    import yaml
    import pyradiance as pr
    from saferetrofit.lighting import engine
    if not math.isclose(engine.SOURCE_RADIUS,RADIUS): raise ValueError('source radius mismatch')
    out=args.output
    for sub in ['scenes','profiles','designs','figures']:(out/sub).mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df=pd.read_csv(STRUCT/'candidates.csv');df=df[(df.status=='PASS')&(df.ifc_status=='PASS')]
    if not args.all_structural:df=df[df.baseline.astype(str).str.lower()=='true']
    if args.layout:df=df[df.layout.str.startswith('layout_'+args.layout+'_')]
    if df.empty:raise ValueError('No selected structural candidates')
    records={}
    for s in (FIX/'candidate_features.jsonl').read_text().splitlines():
        r=json.loads(s);records[r['design_id']]=r
    verification=[];cases=[]
    for row in df.itertuples(index=False):
        cid=row.candidate_id;rid=f'{cid}_{args.grab}';did=f'{rid}_{args.transition}_{args.rug}'
        model=json.loads((FIX/'routes'/f'{rid}.json').read_text());feat=records[did]
        assert model['status']==feat['status']=='PASS' and model['source_sha256']==feat['source_sha256']
        cp=STRUCT/'configs'/f'{cid}.yaml';rp=STRUCT/'routes'/f'{cid}.json';assert hashlib.sha256(cp.read_bytes()+rp.read_bytes()).hexdigest()==model['source_sha256']
        cfg=yaml.safe_load(cp.read_text());line=shape(model['route']);free=shape(model['free']);assert free.covers(line) and line.distance(free.boundary)>=model['radius_m']-1e-7
        geom,tops=geometry(cfg,model,feat,STRUCT/'ifc'/f'{cid}.ifc',engine)
        d,pts,flag=sample_route(line,tops)
        # Dark control once per structure. No ambient sky or external sources.
        dark=trace(scene_text(geom,'none',[],0.,engine),out/'scenes'/f'{did}_dark',pts,engine,pr)
        if dark.max()>1e-6:raise ValueError('dark control failed')
        fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
        for (spacing,ax),contrast in itertools.product(zip(SPACINGS,axes),REFLECTANCE):
            key=f'{did}_s{spacing:g}_{contrast}';vr=dict(layout=row.layout,structural_id=cid,fixture_design_id=did,scene_id=key,spacing_m=spacing,contrast=contrast,status='ERROR')
            try:
                ds,xy=positions(line,free,spacing)
                text=scene_text(geom,contrast,xy,REF_FLUX,engine)
                ref=trace(text,out/'scenes'/f'{key}_ref',pts,engine,pr)
                m=mean_on_route(d,ref); required,flux=flux_for_target(10.,m)
                predicted=ref*flux/REF_FLUX
                actual=trace(scene_text(geom,contrast,xy,flux,engine),out/'scenes'/f'{key}_check10',pts,engine,pr)
                actual_mean=mean_on_route(d,actual);pred_mean=mean_on_route(d,predicted)
                err=abs(actual_mean-pred_mean)/max(pred_mean,1e-12)
                nrmse=float(np.sqrt(np.mean((actual-predicted)**2))/max(pred_mean,1e-12))
                vr.update(status='PASS' if err<=.05 and nrmse<=.10 else 'SCALING_CHECK_FAILED',reference_mean_lux=m,check_flux_per_source_lm=flux,check_mean_lux=actual_mean,mean_relative_error=err,normalized_rmse=nrmse,source_count=len(xy),max_arc_spacing_m=float(np.diff(ds).max()),dark_max_lux=float(dark.max()))
                if vr['status']!='PASS':raise ValueError('scaled reference does not match direct retrace within declared tolerances')
                profile=pd.DataFrame(dict(distance_m=d,x_m=pts[:,0],y_m=pts[:,1],sensor_z_m=pts[:,2],on_raised_feature=flag,reference_lux=ref,check10_retraced_lux=actual))
                for target in TARGETS:
                    required,flux=flux_for_target(target,m);lux=ref*flux/REF_FLUX
                    if target==10.:lux=actual.copy() # measured simulation rather than scaled estimate
                    achieved=mean_on_route(d,lux);profile[f'active_target_{target:g}_lux']=lux
                    (out/'designs'/f'{key}_target{target:g}.rad').write_text(scene_text(geom,contrast,xy,flux,engine))
                    for activation,delay in DELAYS.items():
                        cases.append(dict(layout=row.layout,structural_id=cid,fixture_design_id=did,scene_id=key,X5=target,X6=spacing,X7=activation,X8=contrast,feature_reflectance=REFLECTANCE[contrast],source_count=len(xy),required_flux_per_source_lm=required,installed_flux_per_source_lm=flux,total_flux_lm=flux*len(xy),target_status='ATTAINED' if abs(achieved-target)<=.05*target else 'TARGET_NOT_ATTAINED',active_mean_lux=achieved,active_min_lux=float(lux.min()),active_max_lux=float(lux.max()),active_uniformity=float(lux.min()/achieved),active_distance_below_5lux_m=below_length(d,lux,5.),route_length_m=line.length,reference_speed_mps=SPEED,activation_delay_s=delay,profile_method='RETRACED' if target==10. else 'LINEAR_SCALED',**exposure(d,lux,delay)))
                profile.to_csv(out/'profiles'/f'{key}.csv',index=False)
                (out/'designs'/f'{key}_sources.json').write_text(json.dumps(dict(scene_id=key,source_positions=[dict(x_m=x,y_m=y,z_m=engine.SOURCE_HEIGHT,arc_distance_m=float(s)) for (x,y),s in zip(xy,ds)],source_radius_m=RADIUS,reference_flux_lm=REF_FLUX,feature_reflectance=REFLECTANCE[contrast],activation_delays_s=DELAYS),indent=2))
                ax.plot(d,actual,label=contrast);ax.set_title(f'Max spacing {spacing:g} m');ax.set_xlabel('Route distance (m)');ax.grid(alpha=.2)
            except Exception as e:
                if vr['status']!='SCALING_CHECK_FAILED':vr['status']='ERROR'
                vr['error']=repr(e)
            verification.append(vr);print(key,vr['status'],vr.get('error',''),flush=True)
        axes[0].set_ylabel('Active illuminance (lux)');axes[-1].legend();fig.suptitle(row.layout+' — 10 lux target, direct retrace');fig.tight_layout();fig.savefig(out/'figures'/f'{did}.png',dpi=160);plt.close(fig)
    vdf=pd.DataFrame(verification);cdf=pd.DataFrame(cases);vdf.to_csv(out/'scene_verification.csv',index=False);cdf.to_csv(out/'lighting_candidates.csv',index=False)
    summary=dict(structural_candidates=len(df),expected_scene_families=len(df)*9,scene_status=vdf.status.value_counts().to_dict(),expected_designs=len(df)*9*15,generated_designs=len(cdf),target_status=cdf.target_status.value_counts().to_dict() if len(cdf) else {},max_check_mean_relative_error=float(vdf.mean_relative_error.max()) if 'mean_relative_error' in vdf and vdf.mean_relative_error.notna().any() else None,max_check_normalized_rmse=float(vdf.normalized_rmse.max()) if 'normalized_rmse' in vdf and vdf.normalized_rmse.notna().any() else None,fixture_scenario=dict(grab=args.grab,transition=args.transition,rug=args.rug),assumptions='Synthetic only; one fixture scenario per run; ceiling-projected idealized disks, equal flux per source; max 1000 lm each; contrast is whole raised-feature reflectance, not measured edge luminance; 2 ambient bounces; dark start with deterministic all-source activation delay; outbound only; four targets estimated by linear scaling, 10 lux independently retraced; no glare, clinical risk, electrical feasibility or field validation.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
    if not (vdf.status=='PASS').all() or len(cdf)!=summary['expected_designs']:raise SystemExit(1)

if __name__=='__main__': main()
