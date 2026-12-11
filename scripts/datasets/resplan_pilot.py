"""SafeRetrofit E00.8: conservative polygon-navigation pilot.
Place in scripts/datasets/ beside inspect_resplan.py, run from project root.
No changes to original data or existing synthetic model modules.
"""
import argparse
import csv
import heapq
import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon, Point, LineString, box, mapping
from shapely.ops import unary_union

ROOM_KEYS = ('bedroom', 'bathroom', 'living', 'kitchen', 'storage')
BARRIER_KEYS = ('wall', 'window', 'stair', 'front_door')
EPS = 1e-7


def parts(value):
    if value is None or value.is_empty:
        return []
    if isinstance(value, Polygon):
        return [value]
    if hasattr(value, 'geoms'):
        return [p for g in value.geoms for p in parts(g)]
    # Intersections may contain zero-area point/line fragments.
    if value.geom_type in ('Point', 'LineString', 'LinearRing'):
        return []
    raise ValueError('Unexpected geometry: ' + value.geom_type)


def prepare(plan):
    rooms = [(f'{k}_{i+1}', k, p) for k in ROOM_KEYS
             for i, p in enumerate(parts(plan.get(k)))]
    doors = parts(plan.get('door'))
    barriers = [(k, p) for k in BARRIER_KEYS for p in parts(plan.get(k))]
    for p in [r[2] for r in rooms] + doors + [p for _, p in barriers]:
        if not p.is_valid or not math.isfinite(p.area) or p.area <= 0:
            raise ValueError('Invalid indoor polygon; no automatic repair')
    if not any(k == 'bedroom' for _, k, _ in rooms) or not any(k == 'bathroom' for _, k, _ in rooms):
        raise ValueError('Missing bedroom or bathroom')
    if not any(k == 'wall' for k, _ in barriers):
        raise ValueError('Missing wall geometry')
    # No bridging gaps or carving walls. A door must touch two distinct room polygons.
    accepted = []
    for d in doors:
        contacts = sum(d.intersection(p.buffer(EPS)).area > EPS * 0.01
                       for _, _, p in rooms)
        if contacts >= 2:
            accepted.append(d)
    wall = unary_union([p for k, p in barriers if k == 'wall'])
    room_union = unary_union([p for _, _, p in rooms])
    blocked = unary_union([p for _, p in barriers])
    free = unary_union([room_union, *accepted]).difference(blocked)
    # Retain polygon pieces only; zero-area line fragments are not walkable.
    free = unary_union(parts(free))
    if free.is_empty or not free.is_valid:
        raise ValueError('Empty or invalid walkable polygon')
    return rooms, doors, accepted, barriers, free, {
        'room_count': len(rooms), 'door_count': len(doors),
        'accepted_door_count': len(accepted),
        'door_wall_overlap_m2': unary_union(doors).intersection(wall).area,
        'walkable_area_m2': free.area,
        'nominal_room_area_m2': room_union.area,
    }


def anchor(room, safe):
    # Choose an interior representative point in the largest safe part of the room.
    candidates = parts(room.intersection(safe))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.area).representative_point()


def setup_navigation(rooms, free, radius):
    bed = max((r for r in rooms if r[1] == 'bedroom'), key=lambda r: r[2].area)
    bath = max((r for r in rooms if r[1] == 'bathroom'), key=lambda r: r[2].area)
    safe = free.buffer(-radius, quad_segs=16) if radius else free
    safe = unary_union(parts(safe))
    start = anchor(bed[2], safe)
    goal = anchor(bath[2], safe)
    if start is None or goal is None:
        return safe, start, goal, bed[0], bath[0], 'NO_ANCHOR'
    if not any(p.covers(start) and p.covers(goal) for p in parts(safe)):
        return safe, start, goal, bed[0], bath[0], 'DISCONNECTED'
    return safe, start, goal, bed[0], bath[0], None


def grid_route(safe, start, goal, step):
    # Check every segment in continuous geometry, including diagonals and endpoint links.
    # No 8-neighbor corner cutting. Grid search is approximate, not proof of no path.
    shapely.prepare(safe)
    def valid(a, b):
        if a == b:
            return safe.covers(Point(a))
        return safe.covers(LineString([a, b]))
    a, b = tuple(start.coords[0]), tuple(goal.coords[0])
    if valid(a, b):
        return [a, b], 'PASS'
    xmin, ymin, xmax, ymax = safe.bounds
    nx, ny = math.ceil((xmax-xmin)/step)+1, math.ceil((ymax-ymin)/step)+1
    if nx * ny > 500_000:
        return None, 'GRID_LIMIT'
    xs, ys = xmin + step*np.arange(nx), ymin + step*np.arange(ny)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    mask = shapely.contains_xy(safe, X, Y)
    def xy(node):
        i, j = node
        return (float(xs[i]), float(ys[j]))
    def connections(p):
        i, j = round((p[0]-xmin)/step), round((p[1]-ymin)/step)
        return {(u,v): math.dist(p, xy((u,v)))
                for u in range(max(0,i-3), min(nx,i+4))
                for v in range(max(0,j-3), min(ny,j+4))
                if mask[u,v] and valid(p, xy((u,v)))}
    starts, ends = connections(a), connections(b)
    if not starts or not ends:
        return None, 'GRID_ENDPOINT_UNRESOLVED'
    goal_node = (-1,-1)
    queue, costs, parents = [], {}, {}
    for node, cost in starts.items():
        costs[node], parents[node] = cost, None
        heapq.heappush(queue, (cost+math.dist(xy(node),b),cost,node))
    while queue:
        _, g, node = heapq.heappop(queue)
        if g != costs.get(node):
            continue
        if node == goal_node:
            route = [b]
            node = parents[node]
            while node is not None:
                route.append(xy(node)); node = parents[node]
            route.append(a)
            route.reverse()
            route = [p for i,p in enumerate(route) if i == 0 or p != route[i-1]]
            assert safe.covers(LineString(route))
            return route, 'PASS'
        i,j = node
        neighbors = []
        if node in ends:
            neighbors.append((goal_node,ends[node]))
        for di,dj in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            u,v = i+di,j+dj
            other = (u,v)
            if 0 <= u < nx and 0 <= v < ny and mask[u,v] and valid(xy(node),xy(other)):
                neighbors.append((other,math.dist(xy(node),xy(other))))
        for other,edge in neighbors:
            new = g+edge
            if new < costs.get(other,math.inf):
                costs[other], parents[other] = new, node
                h = 0 if other == goal_node else math.dist(xy(other),b)
                heapq.heappush(queue,(new+h,new,other))
    return None, 'GRID_NO_PATH'


def feature(geom, **properties):
    return {'type':'Feature','properties':properties,'geometry':mapping(geom)}


def run_plan(plan, radius, steps):
    rooms, doors, accepted, barriers, free, report = prepare(plan)
    safe, start, goal, bed, bath, reason = setup_navigation(rooms, free, radius)
    report.update(bedroom=bed,bathroom=bath,safe_area_m2=safe.area,radius_m=radius)
    features = [feature(p, layer='room', name=n, category=k) for n,k,p in rooms]
    features += [feature(p,layer='barrier',category=k) for k,p in barriers]
    features += [feature(p,layer='door',accepted=any(p.equals(q) for q in accepted)) for p in doors]
    features += [feature(free,layer='walkable'),feature(safe,layer='center_space')]
    for label,p in [('start',start),('goal',goal)]:
        if p is not None: features.append(feature(p,layer='anchor',name=label))
    for tag,step in zip(('coarse','fine'),steps):
        route,status = (None,reason) if reason else grid_route(safe,start,goal,step)
        report[f'{tag}_status'] = status
        report[f'{tag}_step_m'] = step
        report[f'{tag}_length_m'] = None
        if route:
            line = LineString(route)
            # Independent continuous footprint check. Radius is a hypothetical disk,
            # not a wheelchair, gait model, or measured occupant dimension.
            swept = line.buffer(radius,quad_segs=16) if radius else line
            outside = swept.difference(free).area if radius else swept.difference(free).length
            if outside > 1e-7:
                report[f'{tag}_status'] = 'SWEEP_FAILED'
                continue
            report[f'{tag}_length_m'] = line.length
            features.append(feature(line,layer='route',resolution=tag))
    report['resolution_agreement'] = report['coarse_status'] == report['fine_status']
    c,f = report['coarse_length_m'],report['fine_length_m']
    report['length_change_pct'] = (100*(c-f)/f) if c is not None and f else None
    return report, features


def plot(features, path, plan_id, status):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from shapely.geometry import shape
    from shapely.plotting import plot_polygon
    colors = {'bedroom':'#9fc7ef','bathroom':'#a7dfcd','living':'#e7dfcc',
              'kitchen':'#f2d79e','storage':'#d3c4eb'}
    fig,ax=plt.subplots(figsize=(9,7))
    for layer in ('room','door','barrier','route','anchor'):
        for feat in features:
            p=feat['properties']
            if p['layer'] != layer: continue
            g=shape(feat['geometry'])
            if layer in ('room','door','barrier'):
                col=colors.get(p.get('category'),'#64748b') if layer=='room' else ('#94a3b8' if layer=='barrier' else '#0d9488' if p['accepted'] else '#f59e0b')
                plot_polygon(g,ax=ax,add_points=False,facecolor=col,edgecolor='#475569',linewidth=.4)
                if layer=='room':
                    c=g.representative_point(); ax.text(c.x,c.y,p['name'],fontsize=6,ha='center')
            elif layer=='route' and p['resolution']=='fine':
                x,y=g.xy; ax.plot(x,y,color='#b91c1c',linewidth=1.8)
            elif layer=='anchor':
                ax.scatter(g.x,g.y,c='#b91c1c',s=20,zorder=5)
    ax.set_aspect('equal'); ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')
    ax.set_title(f'ResPlan {plan_id} | fine-grid status: {status}')
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def self_test():
    # Rooms separated by a 0.2 m wall with a 0.9 m clear gap.
    plan={'bedroom':box(0,0,3,3),'bathroom':box(3.2,0,6.2,3),
          'door':box(3,1.05,3.2,1.95),
          'wall':unary_union([box(3,0,3.2,1.05),box(3,1.95,3.2,3)])}
    report,_=run_plan(plan,.2,(.1,.05)); assert report['fine_status']=='PASS',report
    # Solid wall: door annotation cannot erase a barrier.
    blocked=dict(plan,wall=box(3,0,3.2,3))
    report,_=run_plan(blocked,.2,(.1,.05));assert report['fine_status']=='DISCONNECTED',report
    # Window is not a pedestrian passage.
    window=dict(plan,door=Polygon(),window=plan['door'])
    report,_=run_plan(window,.2,(.1,.05));assert report['fine_status']=='DISCONNECTED',report
    # Bent path exercises grid search and continuous segment checks.
    domain=unary_union([box(0,0,4,1),box(3,0,4,4)])
    route,status=grid_route(domain,Point(.5,.5),Point(3.5,3.5),.1)
    assert status=='PASS' and domain.covers(LineString(route))
    print('[PASS] open doorway, solid wall, window exclusion, bent route')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--limit',type=int,default=50)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--radius',type=float,default=.20)
    p.add_argument('--plots',type=int,default=8)
    args=p.parse_args()
    if args.self_test: self_test();return
    if args.limit < 1 or args.radius < 0 or args.plots < 0: p.error('Invalid parameters')
    # Reuse the previously verified restricted loader, not unrestricted pickle.load.
    from inspect_resplan import GeometryUnpickler
    root=Path('data/external/ResPlan')
    out=Path('results/datasets/resplan_pilot');out.mkdir(parents=True,exist_ok=True)
    geo=out/'geometry';geo.mkdir(exist_ok=True)
    figs=out/'figures';figs.mkdir(exist_ok=True)
    splits=json.loads((root/'split.json').read_text())
    train=sorted(set(map(int,splits['train'])))
    if args.limit > len(train):p.error('limit exceeds train split')
    ids=sorted(map(int,np.random.default_rng(args.seed).choice(train,size=args.limit,replace=False)))
    (out/'selected_ids.json').write_text(json.dumps({'seed':args.seed,'split':'train','ids':ids,'radius_m':args.radius,'steps_m':[.1,.05]},indent=2))
    with (root/'ResPlan.pkl').open('rb') as f:data=GeometryUnpickler(f).load()
    selected=set(ids)
    plans={int(plan['id']):plan for plan in data if int(plan['id']) in selected}
    if set(plans)!=set(ids):raise RuntimeError('Split IDs not matched to dataset IDs')
    rows=[]
    for index,plan_id in enumerate(ids):
        row={'plan_id':plan_id,'split':'train'}
        try:
            report,features=run_plan(plans[plan_id],args.radius,(.1,.05))
        except (ValueError,shapely.errors.GEOSException) as exc:
            row.update(coarse_status='GEOMETRY_REJECTED',fine_status='GEOMETRY_REJECTED',error=str(exc))
        else:
            row.update(report)
            artifact={'type':'FeatureCollection','properties':{'source':'ResPlan','plan_id':plan_id,'units':'m','license':'CC BY 4.0','commit':'e2b78fe069aee1ab1e1828a612743f308e3c32a7','derived_geometry':True},'features':features}
            (geo/f'{plan_id}.geojson').write_text(json.dumps(artifact,allow_nan=False))
            if index < args.plots:plot(features,figs/f'{plan_id}.png',plan_id,row['fine_status'])
        rows.append(row)
        print(f'[{index+1}/{len(ids)}] {plan_id}: {row["coarse_status"]} / {row["fine_status"]}',flush=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (out/'pilot_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    from collections import Counter
    summary={'selected':len(ids),'fine_status':dict(Counter(r['fine_status'] for r in rows)),
             'coarse_status':dict(Counter(r['coarse_status'] for r in rows)),
             'resolution_disagreements':sum(r['coarse_status']!=r['fine_status'] for r in rows),
             'paired_length_change_pct': [r['length_change_pct'] for r in rows if r.get('length_change_pct') is not None]}
    (out/'pilot_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
