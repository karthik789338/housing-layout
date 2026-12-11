"""E00 real-plan lighting integration. Run from SafeRetrofit root.
Consumes only verified IFC + Blender outputs. No geometry repair.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point, Polygon, LineString, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from resplan_build_ifc import load_plan, parts

ROOT = Path('results/datasets/resplan_3d_pilot')
BASE = Path('results/datasets/resplan_topology_pilot')
OUT = ROOT / 'lighting'


def ceiling_triangles(domain):
    assert domain.is_valid and not domain.is_empty
    triangles = [orient(t, sign=-1.0) for p in parts(domain)
                 for t in shapely.constrained_delaunay_triangles(p).geoms]
    assert triangles and all(t.area > 0 and len(t.exterior.coords)==4 for t in triangles)
    tol = max(1e-8, domain.area*1e-9)
    assert unary_union(triangles).symmetric_difference(domain).area <= tol
    assert abs(sum(t.area for t in triangles)-domain.area) <= tol
    return triangles


def grid_points(free, spacing=.20):
    x0,y0,x1,y1=free.bounds
    x,y=np.meshgrid(np.arange(x0+spacing/2,x1,spacing),np.arange(y0+spacing/2,y1,spacing))
    xy=np.column_stack([x.ravel(),y.ravel()])
    xy=xy[shapely.contains_xy(free,xy[:,0],xy[:,1])]
    assert len(xy)>0
    return np.column_stack([xy,np.full(len(xy),.03)])


def configurations(route):
    a,b=map(tuple,(route.coords[0],route.coords[-1]))
    return {'T0_dark':[], 'T1_bedroom': [(*a,100.)],
            'T2_distributed':[(*a,50.),(*b,50.)]}


def make_geometry(data, model, engine):
    # Source IFC mesh triangles, plus an explicitly assumed ceiling over the
    # modeled footprint. No rectangular approximation and no filled holes.
    text=engine.MATERIALS
    for i,obj in enumerate(data['objects']):
        v=np.asarray(obj['vertices'],float)
        mat='floor' if obj['ifc_class']=='IfcSlab' else 'wall'
        for j,f in enumerate(obj['faces']):
            tri=v[f]
            if np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0]))/2 <= 1e-12:
                continue
            text+=engine.polygon(f'mesh_{i}_{j}',mat,tri)
    domain=model['free'].union(model['occupied'])
    for i,t in enumerate(ceiling_triangles(domain)):
        text+=engine.polygon(f'ceiling_{i}','ceiling',[(x,y,2.70) for x,y in list(t.exterior.coords)[:-1]])
    return text


def self_test():
    domain=box(0,0,5,5).difference(box(1,1,2,2)).difference(box(4,3,5,5))
    ts=ceiling_triangles(domain)
    assert abs(sum(t.area for t in ts)-22)<1e-8
    assert all(t.exterior.is_ccw is False for t in ts)
    pts=grid_points(domain)
    assert all(domain.contains(Point(x,y)) for x,y,z in pts)
    cfg=configurations(LineString([(0,0),(1,1)]))
    assert [sum(l[2] for l in v) for v in cfg.values()]==[0,100,100]
    print('[PASS] ceiling with hole, concave footprint, grid exclusion, equal flux')


def plot_map(model, grid, lux, path):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,7))
    for p in parts(model['occupied']):
        ax.plot(*p.exterior.xy,c='0.35',lw=.6)
        for r in p.interiors: ax.plot(*r.xy,c='0.35',lw=.6)
    sc=ax.scatter(grid[:,0],grid[:,1],c=lux,s=8,marker='s',cmap='viridis',vmin=0,vmax=20)
    ax.plot(*model['route'].xy,'r--',lw=1.5,label='Route')
    ax.set(aspect='equal',xlabel='x (m)',ylabel='y (m)',title=path.stem)
    ax.legend();fig.colorbar(sc,ax=ax,label='Horizontal illuminance (lux)',extend='max')
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--plan-id',type=int);ap.add_argument('--output',type=Path,default=OUT);args=ap.parse_args()
    if args.self_test: self_test();return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pyradiance as pr
    from saferetrofit.lighting import engine
    out=args.output
    for sub in ('scenes','profiles','maps','figures'): (out/sub).mkdir(parents=True,exist_ok=True)
    ifc=pd.read_csv(ROOT/'ifc_verification.csv');blend=pd.read_csv(ROOT/'blender_verification.csv')
    selected=json.loads((ROOT/'selection.json').read_text())['selected_ids']
    eligible=set(ifc.loc[ifc.status=='PASS','plan_id']) & set(blend.loc[blend.status=='PASS','plan_id'])
    if args.plan_id is not None:
        if args.plan_id not in eligible: raise ValueError('Plan is not verified')
        selected=[args.plan_id]
    rows=[];exclusions=[]
    for pid in selected:
        if pid not in eligible:
            exclusions.append({'plan_id':pid,'reason':'IFC or Blender not verified'});continue
        name=f'resplan_{pid}'
        try:
            data=json.loads((ROOT/'meshes'/f'{name}_mesh.json').read_text())
            model=load_plan(BASE/'geometry'/f'{pid}.geojson')
            assert data['units']=='m' and data['layout']==name
            assert model['route'].equals_exact(LineString(data['route']['waypoints']),1e-8)
            assert Path(data['source_ifc']).is_file()
            base=make_geometry(data,model,engine)
            dist,points=engine.route_sensors(data)
            grid=grid_points(model['free'])
            assert all(model['free'].covers(Point(x,y)) for x,y,z in points)
            fig,ax=plt.subplots(figsize=(9,4))
            for tag,lights in configurations(model['route']).items():
                key=f'{name}_{tag}'
                row={'plan_id':pid,'configuration':tag,'source_lumens':sum(l[2] for l in lights),'status':'FAIL'}
                try:
                    scene=base+''.join(engine.disk_light(f'source_{i}',x,y,lm) for i,(x,y,lm) in enumerate(lights))
                    rad=out/'scenes'/f'{key}.rad';octree=rad.with_suffix('.oct');rad.write_text(scene)
                    octree.write_bytes(pr.oconv(str(rad),frozen=True));assert octree.stat().st_size>0
                    direct=engine.trace_illuminance(octree,points,ambient_bounces=0)
                    total=engine.trace_illuminance(octree,points,ambient_bounces=2)
                    glux=engine.trace_illuminance(octree,grid,ambient_bounces=2)
                    if not lights: assert max(direct.max(),total.max(),glux.max())<1e-6
                    else: assert direct[0]>0 and total.max()>0 and glux.max()>0
                    pd.DataFrame(dict(distance_m=dist,x_m=points[:,0],y_m=points[:,1],z_m=points[:,2],direct_lux=direct,total_lux=total)).to_csv(out/'profiles'/f'{key}.csv',index=False)
                    pd.DataFrame(dict(x_m=grid[:,0],y_m=grid[:,1],z_m=grid[:,2],illuminance_lux=glux)).to_csv(out/'maps'/f'{key}.csv',index=False)
                    plot_map(model,grid,glux,out/'figures'/f'{key}_map.png')
                    ax.plot(dist,total,label=tag)
                    row.update(engine.summarize_route(dist,total),grid_sensor_count=len(grid),status='PASS')
                except Exception as e: row['error']=repr(e)
                rows.append(row);print(pid,tag,row['status'],row.get('error',''),flush=True)
            ax.axhline(5,ls=':',c='gray',label='5 lx reference');ax.set(xlabel='Route distance (m)',ylabel='Illuminance (lux)',title=name);ax.legend();fig.tight_layout();fig.savefig(out/'figures'/f'{name}_profiles.png',dpi=160);plt.close(fig)
        except Exception as e:
            for tag in ('T0_dark','T1_bedroom','T2_distributed'):
                if not any(r['plan_id']==pid and r['configuration']==tag for r in rows):
                    rows.append(dict(plan_id=pid,configuration=tag,status='FAIL',error=repr(e)))
            print(pid,'GEOMETRY_OR_SETUP_FAILED',repr(e),flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'lighting_summary.csv',index=False)
    (out/'exclusions.json').write_text(json.dumps(exclusions,indent=2))
    expected=3*len(set(selected)&eligible)
    passed=int((df.status=='PASS').sum()) if len(df) else 0
    report=dict(selected=len(selected),eligible=expected//3,expected_cases=expected,passed_cases=passed,failed_cases=expected-passed,excluded=exclusions,assumptions='Unfurnished; opaque barrier proxies; assumed ceiling at 2.70 m; idealized sources; 2 ambient bounces; no field photometric validation.')
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    if not expected or passed!=expected:raise SystemExit(1)

if __name__=='__main__':main()
