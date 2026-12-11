"""Render verified ResPlan IFC meshes using existing SafeRetrofit Blender helpers.
Place in scripts/datasets/, run with Blender from project root.
"""
import json
import sys
from pathlib import Path
import bpy
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import build_blender_scene as b


def main():
    source=b.get_input()
    data=json.loads(source.read_text());name=data['layout']
    assert data['units']=='m' and data['provenance']['metric_estimated']
    root=source.parent.parent
    for sub in ('blender','figures','blender_reports'):(root/sub).mkdir(exist_ok=True)
    b.clear_scene();mats=b.build_materials()
    physical=b.collection('01_IFC_Physical');route=b.collection('02_Route_Overlay')
    report=b.import_physical_meshes(data,physical,mats)
    b.build_route(data,route,mats)
    gpu=b.setup_render()
    mins=[min(o['bounds_min'][i] for o in data['objects']) for i in range(3)]
    maxs=[max(o['bounds_max'][i] for o in data['objects']) for i in range(3)]
    center=Vector(((mins[0]+maxs[0])/2,(mins[1]+maxs[1])/2,0))
    b.setup_lighting(center)
    scene=bpy.context.scene;images=[]
    for mode in ('top','perspective'):
        b.set_camera(data,mode)
        path=root/'figures'/f'{name}_{mode}.png'
        scene.render.filepath=str(path)
        bpy.ops.render.render(write_still=True)
        assert path.exists() and path.stat().st_size>0
        images.append(str(path))
    path=root/'blender'/f'{name}.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    assert path.stat().st_size>0
    result=dict(layout=name,status='PASS',source_ifc=data['source_ifc'],physical_mesh_count=len(report),gpu=gpu,images=images,blend_file=str(path),max_vertex_error_m=max(r['vertex_error_m'] for r in report),max_volume_error_m3=max(r['volume_error_m3'] for r in report),objects=report)
    (root/'blender_reports'/f'{name}.json').write_text(json.dumps(result,indent=2))
    print('[PASS]',name,len(report),'meshes',gpu)

if __name__=='__main__':main()
