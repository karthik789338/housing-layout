#!/usr/bin/env python3
"""E10c.3b: planar two-body impulse dynamics, conditional on hypothetical contact.
No stance-foot constraint, muscle control, anatomical foot geometry or clinical fall outcome.
Development WBDS marker crossings drive initial velocities, not observed collisions.
"""
import argparse, hashlib, itertools, json, math
from pathlib import Path
import numpy as np
import pandas as pd

G=9.81
MUS=(0.,.15,.30,.45,.60,.80)
ANGLES=(0.,45.,90.) # surface normal rotated from upward toward backward
FRACTIONS=(.12,.16,.20) # hypothetical swing limb mass fraction
H=.35 # hypothetical rest-body COM above hip, m
EPS=1e-9

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def require(ok,msg):
    if not ok: raise ValueError(msg)

def cross(a,b): return a[0]*b[1]-a[1]*b[0]

def model(mass,L,hipvx,footvx,footvy,fraction):
    # q=(hip x,hip y,rest-body angle,swing-limb relative angle).
    # Rest body includes torso, head, arms and other limb as a lumped segment.
    # Initial rest-body angle and angular speed are zero. Hip vertical speed is zero.
    rel=footvx-hipvx
    require(rel>0 and footvy<0 and mass>0 and L>0,'unsupported initial velocity or anthropometry')
    phi=math.atan2(footvy,rel)
    u=np.array([hipvx,0.,0.,math.hypot(rel,footvy)/L])
    ml=mass*fraction; mb=mass-ml
    rb=np.array([0.,H]); rl=.45*L*np.array([math.sin(phi),-math.cos(phi)])
    rf=L*np.array([math.sin(phi),-math.cos(phi)])
    ib=mb*.35**2; il=ml*L**2/12
    B=np.array([[1.,0.,-H,0.],[0.,1.,0.,0.]])
    S=np.array([[1.,0.,-rl[1],-rl[1]],[0.,1.,rl[0],rl[0]]])
    J=np.array([[1.,0.,-rf[1],-rf[1]],[0.,1.,rf[0],rf[0]]])
    a=np.array([0.,0.,1.,0.]); b=np.array([0.,0.,1.,1.])
    M=mb*(B.T@B)+ml*(S.T@S)+ib*np.outer(a,a)+il*np.outer(b,b)
    require(np.linalg.eigvalsh(M).min()>0,'nonpositive mass matrix')
    require(np.allclose(J@u,[footvx,footvy],atol=1e-10),'initial contact velocity mismatch')
    com=(mb*rb+ml*rl)/mass
    C=(mb*B+ml*S)/mass
    # Whole-system angular momentum about instantaneous COM, not torso torque alone.
    Lrow=mb*((rb-com)[0]*B[1]-(rb-com)[1]*B[0])+ml*((rl-com)[0]*S[1]-(rl-com)[1]*S[0])+ib*a+il*b
    return M,J,u,C,Lrow,rf-com,phi

def solve(M,J,u,mu,angle):
    rad=math.radians(angle)
    n=np.array([-math.sin(rad),math.cos(rad)])
    t=np.array([math.cos(rad),math.sin(rad)])
    R=np.stack([n,t]); A=R@J; v=A@u
    W=A@np.linalg.solve(M,A.T)
    if v[0]>=-EPS:
        return u.copy(),np.zeros(2),v,v,'NO_APPROACH',n,t
    # Perfectly plastic normal impact: post-normal velocity=0.
    # Stick if feasible; otherwise try the two Coulomb sliding directions.
    p=np.linalg.solve(W,-v)
    if p[0]>=-EPS and abs(p[1])<=mu*p[0]+EPS:
        mode='STICK'
    else:
        candidates=[]
        for sign in (-1.,1.):
            d=np.array([1.,-mu*sign]); den=(W@d)[0]
            if den<=EPS:continue
            q=d*(-v[0]/den); post=v+W@q
            if q[0]>=0 and sign*post[1]>=-EPS:
                candidates.append((q,'SLIDE'))
        require(bool(candidates),'no admissible Coulomb impact solution')
        p,mode=min(candidates,key=lambda item:.5*item[0]@W@item[0]+v@item[0])
    post=v+W@p; up=u+np.linalg.solve(M,A.T@p)
    require(abs(post[0])<1e-7 and p[0]>=-EPS,'normal complementarity failed')
    require(abs(p[1])<=mu*p[0]+1e-7,'friction cone failed')
    require(.5*up@M@up<=.5*u@M@u+1e-7,'passive impact increased energy')
    return up,p,v,post,mode,n,t

def evaluate(mass,L,hipvx,footvx,footvy,fraction,mu,angle):
    M,J,u,C,Lrow,r,phi=model(mass,L,hipvx,footvx,footvy,fraction)
    up,p,pre,post,mode,n,t=solve(M,J,u,mu,angle)
    j=p[0]*n+p[1]*t; dcom=C@(up-u); dh=float(Lrow@(up-u))
    require(np.linalg.norm(mass*dcom-j)<1e-7,'linear momentum residual')
    require(abs(dh-cross(r,j))<1e-7,'angular momentum residual')
    return dict(contact_mode=mode,limb_angle_rad=phi,normal_impulse_Ns=float(p[0]),tangential_impulse_Ns=float(p[1]),world_impulse_x_Ns=float(j[0]),world_impulse_y_Ns=float(j[1]),pre_normal_mps=float(pre[0]),pre_tangent_mps=float(pre[1]),post_normal_mps=float(post[0]),post_tangent_mps=float(post[1]),com_delta_vx_mps=float(dcom[0]),com_delta_vy_mps=float(dcom[1]),rest_body_delta_pitch_radps=float(up[2]-u[2]),swing_limb_delta_spin_radps=float((up[2]+up[3])-(u[2]+u[3])),whole_body_angular_impulse_Nms=dh,energy_loss_J=float(.5*(u@M@u-up@M@up)))

def selftest():
    # Diagonal point-mass contact has closed form: normal impulse=m*vdown,
    # tangential impulse=-min(m*vx,mu*normal impulse).
    for mu in MUS:
        up,p,v,post,mode,n,t=solve(2*np.eye(2),np.eye(2),np.array([1.,-.4]),mu,0.)
        assert np.allclose(p,[.8,-min(2.,mu*.8)])
        assert abs(up[1])<1e-12
    # Exercise broad articulated range, check exact momentum and energy balances.
    for v,d,f,mu,ang in itertools.product([2.,4.,6.],[-.05,-.4,-.7],FRACTIONS,MUS,ANGLES):
        evaluate(70.,.85,.9,v,d,f,mu,ang)
    # No-approach condition and ideal sticking control.
    assert solve(np.eye(2),np.eye(2),np.array([1.,.1]),.3,0.)[4]=='NO_APPROACH'
    assert solve(np.eye(2),np.eye(2),np.array([.1,-1.]),.8,0.)[4]=='STICK'
    print('[PASS] analytical impulse controls, friction cone, passive energy, linear/angular momentum, articulated parameter grid')

def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--output',type=Path,default=Path('results/E10/articulated_contact'));p.add_argument('--limit',type=int);a=p.parse_args()
    if a.self_test:selftest();return
    src=Path('results/E10/foot_trajectory_pilot'); gait=Path('results/E10/empirical_gait_development'); rot=Path('results/E10/rotational_contact_pilot'); meta=Path('data/external/Biomechanics/Fukuchi2018/WBDSinfo.xlsx')
    s=json.loads((src/'summary.json').read_text()); r=json.loads((rot/'summary.json').read_text());require(s['development_only'] and s['errors']==0 and r['passed']==181 and r['convergence_passed']==90,'prerequisites')
    for name,h in s['source_sha256'].items():require(sha(gait/name)==h,'gait source changed: '+name)
    cr=pd.read_csv(src/'level_crossings.csv'); features=pd.read_csv(src/'marker_features.csv'); require(len(cr)==s['crossings'] and len(features)==s['marker_records'],'source counts')
    keys=['cycle_id','subject','age_group','condition','trial','side','marker']; d=cr.merge(features[keys+['pelvis_speed_mps','early_peak_mu_50N']],on=keys,validate='many_to_one')
    require(len(d)==len(cr),'unmatched crossings')
    # First downward crossing per marker/level/cycle, no data-dependent effect selection.
    d=d.sort_values('time_s').drop_duplicates(keys+['relative_level_mm']).sort_values(['cycle_id','marker','relative_level_mm'])
    md=pd.read_excel(meta); md=md[md.FileName.isin(d.trial)].copy();require(not md.FileName.duplicated().any(),'duplicate metadata');md=md[['FileName','Subject','Mass','LegLength']]
    d=d.merge(md,left_on=['trial','subject'],right_on=['FileName','Subject'],validate='many_to_one',how='left');require(d[['Mass','LegLength']].notna().all().all(),'missing anthropometry')
    split=pd.read_csv(gait/'participant_split.csv');require(set(d.subject)<=set(split[split.split=='development'].Subject),'non-development participant')
    if a.limit:d=d.head(a.limit)
    out=a.output;require(not out.exists() or not any(out.iterdir()),'output not empty');out.mkdir(parents=True,exist_ok=True)
    rows=[];errors=[];excluded=[]
    for i,z in enumerate(d.itertuples(index=False)):
        key={k:getattr(z,k) for k in keys}; key.update(crossing_id=i,relative_level_mm=z.relative_level_mm,marker_vx=z.forward_velocity_mps,marker_vy=z.vertical_velocity_mps,pelvis_vx=z.pelvis_speed_mps,required_mu=z.early_peak_mu_50N,mass_kg=float(z.Mass),leg_length_m=float(z.LegLength))
        if not (0<float(z.LegLength)<2 and 20<float(z.Mass)<250 and z.forward_velocity_mps>z.pelvis_speed_mps and z.vertical_velocity_mps<0):excluded.append({**key,'reason':'unsupported input for straight-link reconstruction'});continue
        for f,angle,mu in itertools.product(FRACTIONS,ANGLES,MUS):
            k={**key,'limb_mass_fraction':f,'surface_angle_deg':angle,'mu':mu}
            try:rows.append({**k,**evaluate(float(z.Mass),float(z.LegLength),z.pelvis_speed_mps,z.forward_velocity_mps,z.vertical_velocity_mps,f,mu,angle)})
            except ValueError as e:errors.append({**k,'error':str(e)})
        if (i+1)%100==0:print(f'[{i+1}/{len(d)}] cases={len(rows)} errors={len(errors)}',flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(out/'cases.csv.gz',index=False);pd.DataFrame(errors,columns=list(rows[0].keys())+['error'] if rows else ['error']).to_csv(out/'errors.csv',index=False);pd.DataFrame(excluded,columns=list(key)+['reason']).to_csv(out/'excluded_crossings.csv',index=False)
    require(len(frame)>0,'no usable cases')
    frame['abs_angular_impulse_Nms']=frame.whole_body_angular_impulse_Nms.abs();frame['abs_pitch_change_radps']=frame.rest_body_delta_pitch_radps.abs();frame['abs_post_tangent_mps']=frame.post_tangent_mps.abs()
    metrics=['abs_angular_impulse_Nms','abs_pitch_change_radps','abs_post_tangent_mps','com_delta_vx_mps','energy_loss_J']
    groups=['age_group','condition','marker','relative_level_mm','limb_mass_fraction','surface_angle_deg','mu']
    by=frame.groupby(groups+['subject'])[metrics].mean().reset_index();by.groupby(groups)[metrics].mean().join(by.groupby(groups).subject.nunique().rename('participants')).to_csv(out/'participant_weighted_means.csv')
    pairkeys=['crossing_id','limb_mass_fraction','surface_angle_deg']; compare=[]
    for metric in metrics:
        piv=frame.pivot(index=pairkeys,columns='mu',values=metric)
        for lo,hi in zip(MUS,MUS[1:]):
            delta=(piv[hi]-piv[lo]).dropna()
            for ang,vals in delta.groupby(level='surface_angle_deg'):
                compare.append(dict(metric=metric,surface_angle_deg=ang,mu_low=lo,mu_high=hi,pairs=len(vals),increased=int((vals>1e-6).sum()),decreased=int((vals< -1e-6).sum()),tied=int((abs(vals)<=1e-6).sum()),mean_change=float(vals.mean())))
    pd.DataFrame(compare).to_csv(out/'friction_trends.csv',index=False)
    manifest=dict(script_sha256=sha(Path(__file__)),sources={str(x):sha(x) for x in [src/'summary.json',src/'level_crossings.csv',src/'marker_features.csv',rot/'summary.json',gait/'participant_split.csv',meta]},limb_mass_fractions=FRACTIONS,surface_angles_deg=ANGLES,friction=MUS,rest_body_com_height_m=H,rest_body_gyration_radius_m=.35,normal_restitution=0.,limit=a.limit,method='Planar rigid two-body instantaneous impact; exact mass matrix; Coulomb stick/slip impulse; development marker crossings conditional on assumed contact; no stance support.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    summary=dict(input_crossings=len(cr),selected_crossings=len(d),excluded_crossings=len(excluded),requested_cases=(len(d)-len(excluded))*len(FRACTIONS)*len(ANGLES)*len(MUS),passed_cases=len(rows),errors=len(errors),participants=int(frame.subject.nunique()),contact_modes=frame.contact_mode.value_counts().to_dict(),limitations='Unconstrained two-body impulse approximation, not OpenSim musculoskeletal trajectory or standing recovery. No observed collision; static-relative marker levels not obstacle heights. Hypothetical morphology and surface angles, no clinical probability. Momentum and energy checks are numerical verification only.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2));require(not errors,'some contact cases failed QC; inspect errors')
if __name__=='__main__': main()
