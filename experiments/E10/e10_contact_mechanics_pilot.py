#!/usr/bin/env python3
"""E10c.1 numerical contact benchmark, not a human gait or fall model.
Run in .venv-biomechanics. No external inputs or test cohort data.
"""
import argparse, csv, hashlib, itertools, json, math, traceback
from pathlib import Path
import numpy as np

MASS=2.0; RADIUS=.05; G=9.81; T=.20; GAP=.005
MUS=[0.,.15,.30,.45,.60,.80]; VX=[.5,1.,1.5]; VY=[.1,.4]
STIFFNESS=1e6; DISSIPATION=.5; TRANSITION=.01
RESOLUTIONS={'coarse':(1e-5,.001),'fine':(1e-7,.00025)}

def require(ok,msg):
    if not ok: raise ValueError(msg)
def dump(p,d): p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def write(p,rows,fields=None):
    if fields is None: fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def summarize(t,x,y,u,v,vx,vy,floor):
    require(len(t)>=2 and all(len(q)==len(t) for q in [x,y,u,v]),'trajectory length mismatch')
    require(np.isfinite(np.stack([t,x,y,u,v])).all(),'nonfinite trajectory')
    require(abs(t[0])<1e-8 and abs(t[-1]-T)<1e-7 and np.all(np.diff(t)>0),'time coverage')
    require(abs(x[0])<1e-7 and abs(y[0]-(RADIUS+GAP))<1e-7,'initial positions')
    require(abs(u[0]-vx)<1e-7 and abs(v[0]+vy)<1e-7,'initial velocities')
    penetration=np.maximum(0,floor+RADIUS-y)
    # Momentum balance: no other horizontal force and gravity is the only other vertical force.
    jx=MASS*(u-vx); jy=MASS*(v+vy+G*t)
    energy=.5*MASS*(u*u+v*v)+MASS*G*y
    return dict(final_x_m=float(x[-1]),final_y_m=float(y[-1]),final_vx_mps=float(u[-1]),final_vy_mps=float(v[-1]),
      tangential_impulse_Ns=float(jx[-1]),normal_impulse_Ns=float(jy[-1]),
      max_abs_tangential_impulse_Ns=float(np.max(np.abs(jx))),max_penetration_m=float(penetration.max()),
      vx_loss_mps=float(vx-u[-1]),mechanical_energy_change_J=float(energy[-1]-energy[0]),
      max_mechanical_energy_increase_J=float(np.max(energy-energy[0])),samples=len(t))

def run_case(osim,vx,vy,mu,resolution,floor,out):
    acc,step=RESOLUTIONS[resolution]
    model=osim.Model(); model.setName('contact_benchmark'); model.setGravity(osim.Vec3(0,-G,0))
    body=osim.Body('sphere',MASS,osim.Vec3(0),osim.Inertia(.4*MASS*RADIUS**2))
    zero=osim.Vec3(0)
    joint=osim.FreeJoint('translation',model.getGround(),zero,zero,body,zero,zero)
    names=['rx','ry','rz','tx','ty','tz']
    for i,name in enumerate(names):
        c=joint.upd_coordinates(i); c.setName(name)
        c.setDefaultLocked(i in (0,1,2,5))
        c.setDefaultValue(RADIUS+GAP if i==4 else 0.)
        c.setDefaultSpeedValue(vx if i==3 else -vy if i==4 else 0.)
    model.addBody(body); model.addJoint(joint)
    model.addContactGeometry(osim.ContactHalfSpace(osim.Vec3(0,floor,0),osim.Vec3(0,0,-math.pi/2),model.getGround(),'ground_contact'))
    model.addContactGeometry(osim.ContactSphere(RADIUS,zero,body,'sphere_contact'))
    force=osim.HuntCrossleyForce(); force.setName('contact_force')
    force.addGeometry('ground_contact'); force.addGeometry('sphere_contact')
    force.setStiffness(STIFFNESS); force.setDissipation(DISSIPATION)
    force.setStaticFriction(mu); force.setDynamicFriction(mu); force.setViscousFriction(0.)
    force.setTransitionVelocity(TRANSITION); model.addForce(force)
    state=model.initSystem()
    coords=model.getCoordinateSet(); cx=coords.get('tx'); cy=coords.get('ty')
    px=cx.getAbsolutePathString(); py=cy.getAbsolutePathString()
    model.printToXML(str(out/'model.osim'))
    manager=osim.Manager(model); manager.setIntegratorAccuracy(acc); manager.setIntegratorMaximumStepSize(step)
    manager.initialize(state); manager.integrate(T)
    table=manager.getStatesTable()
    t=np.asarray(table.getIndependentColumn(),float)
    def col(name):
        c=table.getDependentColumn(name)
        return np.asarray(c.to_numpy() if hasattr(c,'to_numpy') else [c.get(i) for i in range(len(t))],float).reshape(-1)
    x,y,u,v=[col(p+s) for p,s in [(px,'/value'),(py,'/value'),(px,'/speed'),(py,'/speed')]]
    r=summarize(t,x,y,u,v,vx,vy,floor)
    np.savetxt(out/'trajectory.csv',np.column_stack([t,x,y,u,v]),delimiter=',',header='time_s,x_m,y_m,vx_mps,vy_mps',comments='')
    checks={'energy_nonincrease':r['max_mechanical_energy_increase_J']<=.01,'horizontal_no_acceleration':float(u.max())<=vx+.001,'normal_impulse_nonnegative':r['normal_impulse_Ns']>=-.001}
    if floor<-.5:
        checks['free_flight']=abs(x[-1]-vx*T)<1e-5 and abs(y[-1]-(RADIUS+GAP-vy*T-.5*G*T*T))<1e-5 and abs(v[-1]+vy+G*T)<1e-5 and abs(r['normal_impulse_Ns'])<1e-4
    else:
        checks['contact_detected']=r['normal_impulse_Ns']>.01 and 0<r['max_penetration_m']<.03
    if mu==0: checks['frictionless_horizontal']=np.max(np.abs(u-vx))<1e-5
    return {**r,**checks,'status':'PASS' if all(checks.values()) else 'QC_FAIL'}

def selftest():
    t=np.linspace(0,T,201); vx=1.; vy=.1
    x=vx*t;y=RADIUS+GAP-vy*t-.5*G*t*t
    r=summarize(t,x,y,np.full_like(t,vx),-vy-G*t,vx,vy,-1.)
    require(abs(r['normal_impulse_Ns'])<1e-12 and abs(r['tangential_impulse_Ns'])<1e-12,'free flight impulse')
    require(abs(r['mechanical_energy_change_J'])<1e-12,'energy balance')
    print('[PASS] Analytical free-flight and impulse postprocessing checks (no OpenSim execution)')

def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.self_test: selftest();return
    import opensim as osim
    out=a.output or Path('results/E10/contact_mechanics_'+('smoke' if a.smoke else 'pilot'))
    require(not out.exists() or not any(out.iterdir()),'Output directory not empty; use a new output path')
    out.mkdir(parents=True,exist_ok=True)
    jobs=[(1.,.1,0.,'fine',-1.)]
    if a.smoke: jobs += [(1.,.1,mu,'fine',0.) for mu in [0.,.3,.8]]
    else: jobs+=list(itertools.product(VX,VY,MUS,RESOLUTIONS,[0.]))
    dump(out/'manifest.json',dict(version=osim.GetVersion(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),mass_kg=MASS,radius_m=RADIUS,gravity_mps2=G,initial_gap_m=GAP,duration_s=T,stiffness_parameter=STIFFNESS,dissipation_parameter=DISSIPATION,transition_velocity_mps=TRANSITION,resolutions=RESOLUTIONS,jobs=jobs,limitations='Synthetic translation-only sphere; no rotation, human body, muscles, obstacle edge, clinical data, or fall prediction. Friction coefficients and contact properties are hypothetical.'))
    rows=[]; errors=[]
    for i,(vx,vy,mu,res,floor) in enumerate(jobs):
        d=out/f'case_{i:03d}';d.mkdir()
        base=dict(case=i,initial_vx_mps=vx,initial_downward_speed_mps=vy,mu=mu,resolution=res,floor_y_m=floor)
        try: r={**base,**run_case(osim,vx,vy,mu,res,floor,d)}
        except Exception as e:
            r={**base,'status':'ERROR'};errors.append({**base,'error':str(e)});(d/'error.txt').write_text(traceback.format_exc())
        rows.append(r);print(f'[{i+1}/{len(jobs)}] {base} {r["status"]}',flush=True)
        write(out/'cases.csv',rows);write(out/'errors.csv',errors,fields=list(base)+['error'])
        if a.smoke and r['status']!='PASS': break
    conv=[]; trends=[]
    ok=[r for r in rows if r['status']=='PASS' and r['floor_y_m']==0.]
    by={(r['initial_vx_mps'],r['initial_downward_speed_mps'],r['mu'],r['resolution']):r for r in ok}
    for vx,vy,mu in itertools.product(VX,VY,MUS):
        c=by.get((vx,vy,mu,'coarse'));f=by.get((vx,vy,mu,'fine'))
        if c and f:
            dv=abs(c['final_vx_mps']-f['final_vx_mps']);dy=abs(c['final_vy_mps']-f['final_vy_mps']);dp=abs(c['max_penetration_m']-f['max_penetration_m'])
            conv.append(dict(vx=vx,downward_speed=vy,mu=mu,final_vx_difference_mps=dv,final_vy_difference_mps=dy,penetration_difference_m=dp,status='PASS' if dv<=.01 and dy<=.01 and dp<=.0005 else 'QC_FAIL'))
    for vx,vy in itertools.product(VX,VY):
        group=[by[(vx,vy,mu,'fine')] for mu in MUS if (vx,vy,mu,'fine') in by]
        for lo,hi in zip(group,group[1:]):
            trends.append(dict(vx=vx,downward_speed=vy,mu_low=lo['mu'],mu_high=hi['mu'],displacement_change_m=hi['final_x_m']-lo['final_x_m'],tangential_impulse_magnitude_change_Ns=abs(hi['tangential_impulse_Ns'])-abs(lo['tangential_impulse_Ns'])))
    if conv: write(out/'convergence.csv',conv)
    if trends: write(out/'friction_trends.csv',trends)
    summary=dict(requested=len(jobs),executed=len(rows),passed=sum(r['status']=='PASS' for r in rows),qc_fail=sum(r['status']=='QC_FAIL' for r in rows),errors=len(errors),convergence_pairs=len(conv),convergence_passed=sum(r['status']=='PASS' for r in conv),friction_trend_pairs=len(trends),limitations='Numerical contact verification only; no human fall or trip probability. Impulses inferred from momentum balance; endpoint displacement and impulse depend on chosen horizon.')
    dump(out/'summary.json',summary);print(json.dumps(summary,indent=2))
    if summary['passed']!=len(jobs) or (not a.smoke and summary['convergence_passed']!=36): raise SystemExit(1)
if __name__=='__main__': main()
