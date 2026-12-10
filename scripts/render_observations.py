"""Render one isolated CPU observation per frozen source group."""
import argparse
import json
import os
from pathlib import Path
import resource
import time
import xml.etree.ElementTree as ET

import cv2
import mujoco as mj
import numpy as np
from OpenGL import GL

from ceramic.perception import segment_ceramic
from scripts.compatibility_supervision import asset_directory_name

OUT = Path('outputs/compatibility_study')


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--output', type=Path, default=OUT)
    folder_out = cli.parse_args().output
    if os.environ.get('MUJOCO_GL') != 'egl' or os.environ.get('LIBGL_ALWAYS_SOFTWARE') != '1':
        raise RuntimeError('Run with the verified software EGL backend')
    manifest = folder_out/'observations.json'
    if manifest.exists():
        raise FileExistsError(manifest)
    groups = json.loads((folder_out/'groups.json').read_text())
    base = ET.parse('outputs/calibration/scene.xml')
    records = []
    started = time.perf_counter()
    for index, group in enumerate(groups):
        rng = np.random.default_rng(group['seed'])
        xml = ET.fromstring(ET.tostring(base.getroot()))
        asset, world = xml.find('asset'), xml.find('worldbody')
        body_template = world.find('body')
        for body in world.findall('body'):
            world.remove(body)
        for child in list(asset):
            asset.remove(child)
        for lighting in world.findall('light'):
            grey = rng.uniform(.96, 1.06)
            lighting.set('diffuse', ' '.join(str(min(1., grey*float(c))) for c in lighting.get('diffuse').split()))
        donor_pool = [g for g in groups if g['split'] == group['split'] and g['group'] != group['group']]
        donor = donor_pool[index % len(donor_pool)]
        visible = [(group, i) for i in range(group['count'])]
        if group['case'] in ('missing', 'distractor', 'ambiguous'):
            missing = int(rng.integers(len(visible)))
            removed = {missing}
            if group['case'] == 'ambiguous':
                removed.add((missing+3)%len(visible))
            visible = [(source,i) for source,i in visible if i not in removed]
        if group['case'] == 'distractor':
            visible.append((donor, int(rng.integers(donor['count']))))
        rng.shuffle(visible)
        slots = rng.permutation(9)
        for i, (source, fragment) in enumerate(visible):
            folder = (folder_out/'assets'/asset_directory_name(source['group'])).resolve()
            ET.SubElement(asset, 'texture', name=f'tex{i}', type='2d', file=str(folder/'ornament.png'))
            ET.SubElement(asset, 'material', name=f'mat{i}', texture=f'tex{i}', specular='.35', shininess='.25')
            ET.SubElement(asset, 'mesh', name=f'piece_{i}', file=str(folder/f'fragment_{fragment:02d}.obj'))
            body = ET.fromstring(ET.tostring(body_template))
            slot = int(slots[i])
            xy = .214*(np.array([slot%3, slot//3])-1)+rng.uniform(-.003,.003,2)
            body.attrib.update(name=f'fragment_{i}', pos=f'{xy[0]} {xy[1]} .005', euler=f'0 0 {rng.uniform(-np.pi,np.pi)}')
            body.find('freejoint').set('name', f'free_{i}')
            for geom, role in zip(body.findall('geom'), ('visual', 'collision')):
                geom.attrib.update(name=f'{role}_{i}', mesh=f'piece_{i}')
                if role == 'visual':
                    geom.set('material', f'mat{i}')
            world.append(body)
        model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
        data = mj.MjData(model)
        for _ in range(250):
            mj.mj_step(model,data)
        if not np.isfinite(data.qpos).all():
            raise ValueError(group['group'])
        option = mj.MjvOption()
        option.geomgroup[3] = 0
        with mj.Renderer(model, width=800, height=600) as renderer:
            identity = (GL.glGetString(GL.GL_RENDERER) or b'').decode()
            if not any(s in identity.lower() for s in ('llvmpipe','softpipe','swrast')):
                raise RuntimeError(f'Unverified software renderer: {identity}')
            renderer.update_scene(data,camera='observation',scene_option=option)
            rgb = renderer.render()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data,camera='observation',scene_option=option)
            seg = renderer.render()
        if index % 4 == 1:
            rgb = cv2.GaussianBlur(rgb,(3,3),.55)
        instance = np.zeros(seg.shape[:2],np.uint8)
        for i in range(len(visible)):
            gid = model.geom(f'visual_{i}').id
            instance[(seg[:,:,0]==gid)&(seg[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))] = i+1
        if len(np.unique(instance)) != len(visible)+1:
            raise RuntimeError(f'Missing rendered instance in {group["group"]}')
        directory = folder_out/'rgb'/group['split']
        labels = folder_out/'supervision'/group['split']
        directory.mkdir(parents=True,exist_ok=True)
        labels.mkdir(parents=True,exist_ok=True)
        image_path = directory/f'{asset_directory_name(group["group"])}.png'
        target = labels/f'{asset_directory_name(group["group"])}.npz'
        if image_path.exists() or target.exists():
            raise FileExistsError(group['group'])
        if not cv2.imwrite(str(image_path),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
            raise IOError(image_path)
        ids = [model.body(f'fragment_{i}').id for i in range(len(visible))]
        np.savez_compressed(target, instance=instance, pos=data.xpos[ids,:2], rot=data.xmat[ids].reshape(-1,3,3)[:,:2,:2],
                            asset=[g['group'] for g,_ in visible], fragment=[f for _,f in visible])
        records.append(dict(**group,image=str(image_path),annotation=str(target),visible=len(visible),
                            detected=len(segment_ceramic(rgb)),sources=sorted({g['group'] for g,_ in visible})))
    manifest.write_text(json.dumps(dict(records=records,renderer=identity,seconds=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2),encoding='utf8')
    print(identity, len(records), [(r['group'],r['detected'],r['visible']) for r in records if r['detected']!=r['visible']],flush=True)


if __name__ == '__main__':
    main()
