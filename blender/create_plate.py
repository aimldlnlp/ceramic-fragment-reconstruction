"""Create a deterministic shallow ceramic plate and six complementary pieces."""
import json
import math
import sys
from pathlib import Path
import bpy
import numpy as np

root = Path(__file__).resolve().parents[1]
args = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
def create(out, seed, count=6, *, pilot=False, symmetric=False):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'plate.blend').exists():
        raise FileExistsError(out / 'plate.blend')
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    radius, height, ntex = .10, .006, (256 if pilot else 512)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:ntex, 0:ntex]
    x, y = (xx/(ntex-1)-.5)*2, (yy/(ntex-1)-.5)*2
    r, theta = np.hypot(x, y), np.arctan2(y, x)
    ivory = np.array([.94, .91, .82], dtype=np.float32)
    blue = np.array([.055, .18, .34], dtype=np.float32)
    ring = ((r > .73) & (r < .77)) | ((r > .88) & (r < .905))
    petal = ((r > .36) & (r < .66) & (np.cos((12 if seed == 0 else 8+2*(seed%5))*theta + seed*.17) > .72))
    if pilot and not symmetric:
        petal = ((r < .72) & (np.sin((7+seed%5)*x+2*np.sin(5*y)+seed*.43)
                             + np.cos((6+seed%4)*y-3*x+seed*.23) > .7+seed%3*.18))
    if symmetric:
        petal = ((r > .36) & (r < .66) & (np.cos(2*count*theta + seed*.17) > .72))
    if seed == 404 and not pilot:
        # Continuous original decoration across the plate; never encodes fragment identity.
        petal = ((r < .70) & (np.sin(8*x + 2*np.sin(5*y)) + np.cos(7*y-3*x) > 1.22))
    center = (r < .12) | ((r > .20) & (r < .215))
    pixels = np.empty((ntex, ntex, 4), dtype=np.float32)
    pixels[:, :, :3] = np.where((ring | petal | center)[:, :, None], blue, ivory)
    pixels[:, :, 3] = 1
    image = bpy.data.images.new('Original cobalt ornament', width=ntex, height=ntex, alpha=True)
    image.pixels.foreach_set(pixels.ravel())
    image.filepath_raw = str(out / 'ornament.png')
    image.file_format = 'PNG'
    image.save()

    mat = bpy.data.materials.new('Cobalt and ivory glaze')
    mat.diffuse_color = (.9, .89, .83, 1)
    mat.use_nodes = True
    texture = mat.node_tree.nodes.new('ShaderNodeTexImage')
    texture.image = image
    mat.node_tree.links.new(texture.outputs['Color'], mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'])

    # Each boundary is generated once; neighboring wedges traverse the same points in reverse.
    boundaries = []
    angle_offsets = np.zeros(count) if seed == 0 or symmetric else rng.uniform(-.10, .10, size=count)
    angles = [2*math.pi*i/count + angle_offsets[i] for i in range(count)]
    shared_wobble = np.r_[0, rng.uniform(-.009,.009,4), 0] if symmetric else None
    for i in range(count):
        a = angles[i]
        points = []
        displacements = np.array([0, .009, -.007, .008, -.004, 0]) if seed == 0 else np.r_[0, rng.uniform(-.010, .010, 4), 0]
        if symmetric:
            displacements = shared_wobble
        for j, fraction in enumerate([0, .23, .45, .68, .84, 1]):
            wobble = displacements[j] * (1 if symmetric or i % 2 == 0 else -1)
            points.append((radius*fraction*math.cos(a)-wobble*math.sin(a),
                           radius*fraction*math.sin(a)+wobble*math.cos(a)))
        boundaries.append(points)

    for i in range(count):
        a0, a1 = angles[i], angles[i+1] if i+1<count else angles[0]+2*math.pi
        arc = [(radius*math.cos(a0+(a1-a0)*j/12), radius*math.sin(a0+(a1-a0)*j/12))
               for j in range(1, 12)]
        poly = boundaries[i] + arc + list(reversed(boundaries[(i+1)%count]))[:-1]
        # Last boundary wraps to the common center. Remove any duplicated adjacent vertices.
        poly = [p for k, p in enumerate(poly) if k == 0 or math.dist(p, poly[k-1]) > 1e-9]
        n = len(poly)
        cx, cy = sum(p[0] for p in poly)/n, sum(p[1] for p in poly)/n
        verts = [(px-cx, py-cy, z) for z in (height/2, -height/2) for px, py in poly]
        faces = [tuple(range(n)), tuple(reversed(range(n, 2*n)))]
        faces += [(j, (j+1)%n, (j+1)%n+n, j+n) for j in range(n)]
        mesh = bpy.data.meshes.new(f'fragment_{i:02d}')
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        uv = mesh.uv_layers.new(name='Plate coordinates')
        for face in mesh.polygons:
            for loop_idx in face.loop_indices:
                v = mesh.vertices[mesh.loops[loop_idx].vertex_index].co
                uv.data[loop_idx].uv = ((v.x+cx)/(2*radius)+.5, (v.y+cy)/(2*radius)+.5)
        obj = bpy.data.objects.new(f'fragment_{i:02d}', mesh)
        bpy.context.collection.objects.link(obj)
        obj.location = (cx, cy, 0)
        obj.data.materials.append(mat)
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.wm.obj_export(filepath=str(out / f'fragment_{i:02d}.obj'),
                              export_selected_objects=True, export_uv=True,
                              export_normals=True, export_triangulated_mesh=True,
                              apply_modifiers=True, forward_axis='Y', up_axis='Z')

    bpy.ops.wm.save_as_mainfile(filepath=str(out / 'plate.blend'))
    print('CREATED', out, 'fragments', count)

    if pilot:
        (out/'boundaries.json').write_text(json.dumps(boundaries),encoding='utf8')


if args and args[0] == '--pilot':
    manifest = Path(args[1]).resolve()
    for row in json.loads(manifest.read_text(encoding='utf8')):
        create(manifest.parent / 'assets' / row['group'], row['seed'], row['count'],
               pilot=True, symmetric=row['symmetric'])
else:
    name, seed = (args[0], int(args[1])) if len(args) == 2 else ('plate_001', 0)
    if not name.startswith('plate_') or not name.replace('_', '').isalnum():
        raise ValueError('Asset name must start with plate_ and contain letters, numbers, underscores')
    out = root / 'assets' / name
    create(out, seed)
