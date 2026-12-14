#!/usr/bin/env python3
"""E10c.3a rotation-enabled contact benchmark. Not an articulated human model."""
import argparse,itertools,json,math,hashlib,traceback
from pathlib import Path
import numpy as np
import pandas as pd
import e10_contact_mechanics_pilot as base
M=base.MASS; R=base.RADIUS; I=.4*M*R**2; G=base.G; T=base.T
VX=[1.,3.,4.,5.,6.]; VY=[.1,.4,.7]; MUS=base.MUS

def metrics(t,x,y,theta,u,v,w,vx,vy,floor):
    r=base.summarize(t,x,y,u,v,vx,vy,floor)
    base.require(np.isfinite(w).all() and np.isfinite(theta).all(),'nonfinite rotation')
    base.require(abs(w[0])<1e-7 and abs(theta[0])<1e-7,'initial spin')
    e=.5*M*(u*u+v*v)+.5*I*w*w+M*G*y
    r.update(final_spin_radps=float(w[-1]),peak_abs_spin_radps=float(np.abs(w).max()),angular_impulse_Nms=float(I*w[-1]),final_surface_slip_speed_mps=float(u[-1]+R*w[-1]),mechanical_energy_change_J=float(e[-1]-e[0]),max_mechanical_energy_increase_J=float((e-e[0]).max()),final_angle_rad=float(theta[-1]))
    return r

def run_case(osim,vx,vy,mu,res,floor,out):
    acc,step=base.RESOLUTIONS[res]; model=osim.Model();model.setName('rotating_sphere');model.setGravity(osim.Vec3(0,-G,0));zero=osim.Vec3(0)
    body=osim.Body('sphere',M,zero,osim.Inertia(I));joint=osim.FreeJoint('planar',model.getGround(),zero,zero,body,zero,zero)
    for i,n in enumerate(['rx','ry','rz','tx','ty','tz']):
        c=joint.upd_coordinates(i);c.setName(n);c.setDefaultLocked(i in (0,1,5));c.setDefaultValue(R+base.GAP if i==4 else 0.);c.setDefaultSpeedValue(vx if i==3 else -vy if i==4 else 0.)
    model.addBody(body);model.addJoint(joint)
    model.addContactGeometry(osim.ContactHalfSpace(osim.Vec3(0,floor,0),osim.Vec3(0,0,-math.pi/2),model.getGround(),'ground_contact'));model.addContactGeometry(osim.ContactSphere(R,zero,body,'sphere_contact'))
    f=osim.HuntCrossleyForce();f.setName('contact_force');f.addGeometry('ground_contact');f.addGeometry('sphere_contact');f.setStiffness(base.STIFFNESS);f.setDissipation(base.DISSIPATION);f.setStaticFriction(mu);f.setDynamicFriction(mu);f.setViscousFriction(0.);f.setTransitionVelocity(base.TRANSITION);model.addForce(f)
    state=model.initSystem();model.printToXML(str(out/'model.osim'));m=osim.Manager(model);m.setIntegratorAccuracy(acc);m.setIntegratorMaximumStepSize(step);m.initialize(state);m.integrate(T);tab=m.getStatesTable();t=np.asarray(tab.getIndependentColumn(),float)
    def col(n,s):
        path=model.getCoordinateSet().get(n).getAbsolutePathString()+s;c=tab.getDependentColumn(path);return np.asarray(c.to_numpy() if hasattr(c,'to_numpy') else [c.get(i) for i in range(len(t))],float).reshape(-1)
    x,y,a,u,v,w=[col(n,s) for s in ['/value','/speed'] for n in ['tx','ty','rz']]
    r=metrics(t,x,y,a,u,v,w,vx,vy,floor);np.savetxt(out/'trajectory.csv',np.c_[t,x,y,a,u,v,w],delimiter=',',header='time_s,x_m,y_m,angle_rad,vx_mps,vy_mps,spin_radps',comments='')
    checks={'energy_bound':r['max_mechanical_energy_increase_J']<=.01,'normal_impulse_nonnegative':r['normal_impulse_Ns']>=-.001}
    if floor<-.5:checks['free_flight']=abs(x[-1]-vx*T)<1e-5 and abs(y[-1]-(R+base.GAP-vy*T-.5*G*T*T))<1e-5 and abs(r['normal_impulse_Ns'])<1e-4
    else:checks['contact']=r['normal_impulse_Ns']>.01 and 0<r['max_penetration_m']<.03
    if mu==0:checks['frictionless']=np.max(np.abs(u-vx))<1e-5 and np.max(np.abs(w))<1e-5
    elif floor==0:checks['rotation_response']=r['angular_impulse_Nms']<0 and r['tangential_impulse_Ns']<0
    return {**r,**checks,'status':'PASS' if all(checks.values()) else 'QC_FAIL'}

def selftest():
    t=np.linspace(0,T,201); z=np.zeros_like(t);r=metrics(t,t,R+base.GAP-.1*t-.5*G*t*t,z,np.ones_like(t),-.1-G*t,z,1.,.1,-1.);assert abs(r['mechanical_energy_change_J'])<1e-10 and abs(r['angular_impulse_Nms'])<1e-10
    # Ideal rigid-sphere rolling impulse reference, not a Hunt-Crossley fit.
    j=-1/(1/M+R*R/I);u=1+j/M;w=R*j/I;assert abs(u+R*w)<1e-12;assert abs(I*w-R*j)<1e-12;print('[PASS] free-flight energy, angular momentum and ideal rolling reference')

def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.self_test:selftest();return
    import opensim as osim
    src=Path('results/E10/foot_trajectory_pilot');s=json.loads((src/'summary.json').read_text());assert s['errors']==0 and s['development_only'] and s['marker_records']==1166
    df=pd.read_csv(src/'marker_features.csv');assert len(df)==s['marker_records']
    out=a.output or Path('results/E10/rotational_contact_'+('smoke' if a.smoke else 'pilot'));base.require(not out.exists() or not any(out.iterdir()),'output directory not empty');out.mkdir(parents=True,exist_ok=True)
    jobs=[(1.,.1,0.,'fine',-1.)]+([(4.,.4,mu,'fine',0.) for mu in [0.,.3,.8]] if a.smoke else list(itertools.product(VX,VY,MUS,base.RESOLUTIONS,[0.])))
    base.dump(out/'manifest.json',dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),baseline_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),trajectory_source_sha256={n:hashlib.sha256((src/n).read_bytes()).hexdigest() for n in ['summary.json','marker_features.csv']},opensim=osim.GetVersion(),jobs=jobs,mass_kg=M,radius_m=R,inertia_kg_m2=I,marker_forward_speed_row_quantiles=df.forward_velocity_at_min_mps.quantile([.05,.5,.95]).to_dict(),marker_max_downward_speed_row_quantiles=df.central_max_downward_speed_mps.quantile([.05,.5,.95]).to_dict(),limitations='Synthetic sphere with planar translation and spin. Speed grid informed by marker measurements, not true collision velocity. Stiffness, mass, inertia and contact geometry hypothetical; no body destabilization or clinical inference.'))
    rows=[];errors=[]
    for i,(vx,vy,mu,res,floor) in enumerate(jobs):
        d=out/f'case_{i:03d}';d.mkdir(); k=dict(case=i,vx=vx,downward_speed=vy,mu=mu,resolution=res,floor_y_m=floor)
        try:r={**k,**run_case(osim,vx,vy,mu,res,floor,d)}
        except Exception as e:r={**k,'status':'ERROR'};errors.append({**k,'error':str(e)});(d/'error.txt').write_text(traceback.format_exc())
        rows.append(r);print(f'[{i+1}/{len(jobs)}] {k} {r["status"]}',flush=True);base.write(out/'cases.csv',rows);base.write(out/'errors.csv',errors,list(k)+['error'])
        if a.smoke and r['status']!='PASS':break
    by={(r['vx'],r['downward_speed'],r['mu'],r['resolution']):r for r in rows if r['status']=='PASS' and r['floor_y_m']==0.};conv=[];trends=[]
    for vx,vy,mu in itertools.product(VX,VY,MUS):
        c=by.get((vx,vy,mu,'coarse'));f=by.get((vx,vy,mu,'fine'))
        if c and f:
            du=abs(c['final_vx_mps']-f['final_vx_mps']);dv=abs(c['final_vy_mps']-f['final_vy_mps']);dw=abs(c['final_spin_radps']-f['final_spin_radps']);dp=abs(c['max_penetration_m']-f['max_penetration_m']);conv.append(dict(vx=vx,downward_speed=vy,mu=mu,dvx=du,dvy=dv,dspin=dw,dpenetration=dp,status='PASS' if max(du,dv)<=.01 and dw<=.2 and dp<=.0005 else 'QC_FAIL'))
    for vx,vy in itertools.product(VX,VY):
        for lo,hi in zip(MUS,MUS[1:]):
            c=by.get((vx,vy,lo,'fine'));f=by.get((vx,vy,hi,'fine'))
            if c and f:trends.append(dict(vx=vx,downward_speed=vy,mu_low=lo,mu_high=hi,delta_translation_m=f['final_x_m']-c['final_x_m'],delta_abs_angular_impulse_Nms=abs(f['angular_impulse_Nms'])-abs(c['angular_impulse_Nms']),delta_abs_tangential_impulse_Ns=abs(f['tangential_impulse_Ns'])-abs(c['tangential_impulse_Ns'])))
    if conv:base.write(out/'convergence.csv',conv)
    if trends:base.write(out/'friction_trends.csv',trends)
    s=dict(requested=len(jobs),executed=len(rows),passed=sum(r['status']=='PASS' for r in rows),qc_fail=sum(r['status']=='QC_FAIL' for r in rows),errors=len(errors),convergence_pairs=len(conv),convergence_passed=sum(r['status']=='PASS' for r in conv),friction_trend_pairs=len(trends),limitations='Rotating sphere numerical benchmark, not a human foot or whole-body balance model. No fall probability.')
    base.dump(out/'summary.json',s);print(json.dumps(s,indent=2));base.require(s['passed']==len(jobs) and (a.smoke or s['convergence_passed']==len(VX)*len(VY)*len(MUS)),'benchmark QC failed')
if __name__=='__main__':main()
