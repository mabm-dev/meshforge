"""Worker headless de Blender 4.2+/5.x para MeshForge.

Pensado para ejecutarse en la torre (RTX 5080/5070 Ti) o en un worker GPU en la nube:
    blender --background --factory-startup --python blender_worker.py -- --config config.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def log(msg: str) -> None:
    print(f"[meshforge-blender] {msg}", flush=True)


def parse_args() -> dict:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    return json.loads(Path(args.config).read_text(encoding="utf-8"))


def ensure_material_nodes(mat: bpy.types.Material) -> None:
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True


def configure_cycles(scene: bpy.types.Scene, prefer_gpu: bool = True, samples: int = 16) -> str:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 2
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 2

    if not prefer_gpu:
        scene.cycles.device = "CPU"
        return "CPU"

    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA", "HIP"):
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
            gpu_devices = [d for d in prefs.devices if d.type == backend]
            if gpu_devices:
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                names = ", ".join(d.name for d in gpu_devices)
                return f"GPU:{backend} ({names})"
        except Exception:
            continue

    scene.cycles.device = "CPU"
    return "CPU"


def import_model(filepath: Path) -> bpy.types.Object:
    log(f"Importando {filepath.name}...")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = filepath.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(filepath))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(filepath))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(filepath))
    else:
        raise ValueError(f"Formato no soportado: {ext}")

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("El archivo importado no contiene mallas.")

    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    if len(meshes) > 1:
        bpy.ops.object.join()

    high_obj = bpy.context.view_layer.objects.active
    high_obj.name = "HighPoly"

    for obj in list(bpy.data.objects):
        if obj != high_obj:
            bpy.data.objects.remove(obj, do_unlink=True)

    return high_obj


def normalize_transform(obj: bpy.types.Object, target_height_m: float | None = None) -> dict:
    """Centra X/Y en el origen y apoya la base en Z=0 (suelo en Unity/Blender)."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    bbox = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    xs = [v.x for v in bbox]
    ys = [v.y for v in bbox]
    zs = [v.z for v in bbox]

    cx = (min(xs) + max(xs)) * 0.5
    cy = (min(ys) + max(ys)) * 0.5
    min_z = min(zs)
    height = max(zs) - min_z

    obj.location.x -= cx
    obj.location.y -= cy
    obj.location.z -= min_z
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

    scale_factor = 1.0
    if target_height_m and target_height_m > 0 and height > 1e-6:
        scale_factor = target_height_m / height
        obj.scale = (scale_factor, scale_factor, scale_factor)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    dims = tuple(round(float(d), 4) for d in obj.dimensions)
    diag = float(Vector(obj.dimensions).length)
    return {"dimensions_m": list(dims), "diagonal_m": round(diag, 4), "scale_applied": round(scale_factor, 4)}


def mesh_poly_tri_counts(obj: bpy.types.Object) -> tuple[int, int, int]:
    mesh = obj.data
    verts = len(mesh.vertices)
    polys = len(mesh.polygons)
    tris = sum(max(1, len(p.vertices) - 2) for p in mesh.polygons)
    return verts, polys, tris


def duplicate_object(src: bpy.types.Object, name: str) -> bpy.types.Object:
    dup = src.copy()
    dup.data = src.data.copy()
    dup.name = name
    bpy.context.collection.objects.link(dup)
    return dup


def clean_mesh_geometry(obj: bpy.types.Object, merge_dist: float = 0.0001) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge_dist)
    bmesh.ops.dissolve_degenerate(bm, dist=merge_dist * 0.5, edges=bm.edges)
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def prune_small_components(obj: bpy.types.Object, min_ratio: float = 0.005) -> int:
    """Elimina islas desconectadas minusculas (esquirlas flotantes/ruido de UDF)."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    if not bm.faces:
        bm.free()
        return 0

    visited = set()
    components: list[list[bmesh.types.BMFace]] = []
    for f in bm.faces:
        if f.index in visited:
            continue
        comp = []
        stack = [f]
        visited.add(f.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for edge in cur.edges:
                for nb in edge.link_faces:
                    if nb.index not in visited:
                        visited.add(nb.index)
                        stack.append(nb)
        components.append(comp)

    if len(components) <= 1:
        bm.free()
        return 0

    total_faces = len(bm.faces)
    threshold = max(12, int(total_faces * min_ratio))
    largest = max(components, key=len)
    to_delete = []
    for comp in components:
        if comp is not largest and len(comp) < threshold:
            to_delete.extend(comp)

    removed = len(to_delete)
    if removed > 0:
        bmesh.ops.delete(bm, geom=to_delete, context="FACES")
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
        bm.to_mesh(obj.data)
        obj.data.update()
    bm.free()
    return removed


def _fibonacci_sphere_dirs(n: int = 32) -> list[Vector]:
    dirs = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        y = 1.0 - (i / float(n - 1)) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        dirs.append(Vector((math.cos(theta) * r, math.sin(theta) * r, y)).normalized())
    return dirs


def cull_sealed_interior_faces(obj: bpy.types.Object, diag: float) -> int:
    """Elimina capas interiores selladas invisibles (tipicas de RemeshMesh UDF doble pared).

    Una cara se considera interior sellada SOLO si NINGUN rayo saliente de su hemisferio
    consigue escapar al exterior sin chocar con otra cara de la propia malla.
    Mantiene patios abiertos, ventanas y huecos visibles desde fuera.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    if len(bm.faces) < 100:
        bm.free()
        return 0

    bvh = BVHTree.FromBMesh(bm)
    sphere_dirs = _fibonacci_sphere_dirs(34)
    eps = max(1e-4, diag * 0.0015)

    occluded_faces = []
    for f in bm.faces:
        n = f.normal
        if n.length_squared < 1e-12:
            occluded_faces.append(f)
            continue
        origin = f.calc_center_median() + n * eps
        escaped = False
        # Probar primero la normal exacta (la mayoria de caras exteriores escapan al 1er rayo)
        if bvh.ray_cast(origin, n)[0] is None:
            escaped = True
        else:
            for d in sphere_dirs:
                if d.dot(n) > 0.08:
                    if bvh.ray_cast(origin, d)[0] is None:
                        escaped = True
                        break
        if not escaped:
            occluded_faces.append(f)

    # Seguridad: nunca eliminar mas del 75% de las caras (proteccion frente a mallas invertidas)
    if not occluded_faces or len(occluded_faces) > int(len(bm.faces) * 0.75):
        bm.free()
        return 0

    removed = len(occluded_faces)
    bmesh.ops.delete(bm, geom=occluded_faces, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return removed


def apply_modifier(obj: bpy.types.Object, mod: bpy.types.Modifier) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)


def run_qem_stages(low_obj: bpy.types.Object, end_target: int, stage_log: list[dict], prefix: str) -> None:
    """Reduce en etapas progresivas (~4x por paso) para evitar colapso de silueta."""
    _, _, cur_tris = mesh_poly_tri_counts(low_obj)
    if cur_tris <= end_target:
        return

    targets: list[int] = []
    step = cur_tris
    while step > end_target * 4:
        step = max(end_target, int(step * 0.25))
        targets.append(step)
    if not targets or targets[-1] != end_target:
        targets.append(end_target)

    for idx, stage_target in enumerate(targets, start=1):
        _, _, cur_tris = mesh_poly_tri_counts(low_obj)
        if cur_tris <= stage_target:
            break
        ratio = max(0.01, min(0.99, stage_target / float(cur_tris)))
        log(f"{prefix}_{idx}: {cur_tris:,} -> ~{stage_target:,} tris (ratio={ratio:.4f})")
        mod_c = low_obj.modifiers.new(name=f"{prefix}_{idx}", type="DECIMATE")
        mod_c.decimate_type = "COLLAPSE"
        mod_c.ratio = ratio
        mod_c.use_collapse_triangulate = True
        apply_modifier(low_obj, mod_c)
        v, p, t = mesh_poly_tri_counts(low_obj)
        stage_log.append({"stage": f"{prefix}_{idx}", "target": stage_target, "verts": v, "polys": p, "tris": t})


def configure_shading(obj: bpy.types.Object, sharp_angle_deg: float) -> None:
    """Sombreado suave con aristas duras marcadas en esquinas > sharp_angle_deg.

    Evita los gradientes arcoiris en el Normal Map en esquinas de 90 grados.
    """
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    if sharp_angle_deg > 0:
        try:
            bpy.ops.object.shade_smooth_by_angle(angle=math.radians(sharp_angle_deg), keep_sharp_edges=True)
            return
        except Exception:
            pass
    bpy.ops.object.shade_smooth()


def build_lowpoly(
    high_obj: bpy.types.Object,
    target_faces: int,
    retopo_mode: str,
    planar_angle_deg: float,
    diag: float,
    cull_interior: bool = True,
) -> tuple[bpy.types.Object, list[dict]]:
    low_obj = duplicate_object(high_obj, "LowPoly")
    low_obj.data.materials.clear()
    stage_log: list[dict] = []

    log("Limpiando geometria inicial...")
    clean_mesh_geometry(low_obj, merge_dist=0.00008)
    v, p, t = mesh_poly_tri_counts(low_obj)
    stage_log.append({"stage": "pre_clean", "verts": v, "polys": p, "tris": t})
    log(f"Tras pre-clean: {t:,} tris")

    # 1) Bajada intermedia rapida QEM antes de operaciones costosas
    mid_target = min(120_000, max(target_faces * 8, 60_000))
    if t > mid_target:
        run_qem_stages(low_obj, mid_target, stage_log, "qem_pre")

    # 2) Eliminar esquirlas flotantes y paredes interiores selladas (doble capa UDF)
    debris = prune_small_components(low_obj, min_ratio=0.005)
    if debris:
        v, p, t = mesh_poly_tri_counts(low_obj)
        log(f"Eliminadas {debris:,} caras de esquirlas desconectadas -> {t:,} tris")
        stage_log.append({"stage": "prune_debris", "removed_faces": debris, "verts": v, "polys": p, "tris": t})

    if cull_interior:
        culled = cull_sealed_interior_faces(low_obj, diag)
        if culled:
            debris_after = prune_small_components(low_obj, min_ratio=0.005)
            v, p, t = mesh_poly_tri_counts(low_obj)
            log(f"Eliminadas {culled:,} caras interiores selladas (+{debris_after} residuos) -> {t:,} tris")
            stage_log.append(
                {"stage": "cull_sealed_interior", "removed_faces": culled + debris_after, "verts": v, "polys": p, "tris": t}
            )

    if retopo_mode == "quad_remesh":
        bpy.ops.object.select_all(action="DESELECT")
        low_obj.select_set(True)
        bpy.context.view_layer.objects.active = low_obj
        quad_target = max(500, target_faces // 2)
        log(f"Ejecutando QuadriFlow ({quad_target:,} quads)...")
        bpy.ops.object.quadriflow_remesh(
            use_mesh_symmetry=False,
            use_preserve_sharp=True,
            use_preserve_boundary=True,
            preserve_attributes=False,
            smooth_normals=False,
            mode="FACES",
            target_faces=quad_target,
        )
        sw = low_obj.modifiers.new(name="Shrinkwrap", type="SHRINKWRAP")
        sw.target = high_obj
        sw.wrap_method = "NEAREST_SURFACEPOINT"
        apply_modifier(low_obj, sw)
        v, p, t = mesh_poly_tri_counts(low_obj)
        stage_log.append({"stage": "quadriflow_shrinkwrap", "verts": v, "polys": p, "tris": t})
    elif retopo_mode == "planar_qem":
        if planar_angle_deg > 0:
            log(f"Aplicando Planar Decimate ({planar_angle_deg} deg)...")
            mod_p = low_obj.modifiers.new(name="Planar", type="DECIMATE")
            mod_p.decimate_type = "DISSOLVE"
            mod_p.angle_limit = math.radians(planar_angle_deg)
            mod_p.use_dissolve_boundaries = False
            mod_p.delimit = {"SHARP"}
            apply_modifier(low_obj, mod_p)

            mod_tri = low_obj.modifiers.new(name="Triangulate", type="TRIANGULATE")
            mod_tri.quad_method = "BEAUTY"
            mod_tri.ngon_method = "BEAUTY"
            apply_modifier(low_obj, mod_tri)

            v, p, t = mesh_poly_tri_counts(low_obj)
            stage_log.append({"stage": f"planar_{planar_angle_deg}deg", "verts": v, "polys": p, "tris": t})
            log(f"Tras planar: {t:,} tris")

        run_qem_stages(low_obj, target_faces, stage_log, "qem_final")
    else:
        run_qem_stages(low_obj, target_faces, stage_log, "qem_final")

    clean_mesh_geometry(low_obj, merge_dist=0.00005)
    sharp_deg = 45.0 if retopo_mode == "planar_qem" else (60.0 if retopo_mode == "staged_qem" else 0.0)
    configure_shading(low_obj, sharp_angle_deg=sharp_deg)

    v, p, t = mesh_poly_tri_counts(low_obj)
    stage_log.append({"stage": "final_lowpoly", "verts": v, "polys": p, "tris": t})
    log(f"Low-Poly final: {v:,} verts / {t:,} tris")
    return low_obj, stage_log


def unwrap_lowpoly(low_obj: bpy.types.Object, uv_margin: float = 0.004) -> str:
    """Despliega UVs limpios maximizando densidad de texels y minimizando micro-islas."""
    log("Desplegando UVs limpios...")
    bpy.ops.object.select_all(action="DESELECT")
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj

    while low_obj.data.uv_layers:
        low_obj.data.uv_layers.remove(low_obj.data.uv_layers[0])
    low_obj.data.uv_layers.new(name="UVMap")

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(72.0),
        island_margin=uv_margin,
        area_weight=0.5,
        correct_aspect=True,
        scale_to_bounds=True,
    )
    try:
        bpy.ops.uv.pack_islands(margin=uv_margin, rotate=True)
    except Exception:
        pass
    bpy.ops.object.mode_set(mode="OBJECT")
    return "blender_smart_uv_72deg_packed"


def find_source_channel_socket(mat: bpy.types.Material, channel: str):
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return None

    if channel == "base_color":
        inp = bsdf.inputs.get("Base Color")
        return inp.links[0].from_socket if inp and inp.is_linked else None

    if channel == "orm":
        for sock_name in ("Roughness", "Metallic"):
            inp = bsdf.inputs.get(sock_name)
            if inp and inp.is_linked:
                src_node = inp.links[0].from_node
                if src_node.type in ("SEPARATE_COLOR", "SEPRGB"):
                    col_in = src_node.inputs[0]
                    if col_in.is_linked:
                        return col_in.links[0].from_socket
        return None

    return None


def make_image(name: str, size: int, colorspace: str) -> bpy.types.Image:
    img = bpy.data.images.new(name=name, width=size, height=size, alpha=False)
    img.colorspace_settings.name = colorspace
    return img


def setup_bake_target_material(low_obj: bpy.types.Object) -> tuple[bpy.types.Material, bpy.types.ShaderNodeTexImage]:
    mat = bpy.data.materials.new(name="MeshForge_BakeTarget")
    ensure_material_nodes(mat)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex = nt.nodes.new("ShaderNodeTexImage")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    nt.nodes.active = tex
    low_obj.data.materials.clear()
    low_obj.data.materials.append(mat)
    return mat, tex


def bake_pass(
    high_obj: bpy.types.Object,
    low_obj: bpy.types.Object,
    tex_node: bpy.types.ShaderNodeTexImage,
    img: bpy.types.Image,
    bake_type: str,
    extrusion: float,
    max_ray: float,
    normal_space: str = "opengl",
) -> None:
    log(f"Horneando mapa {bake_type} ({img.size[0]}x{img.size[1]})...")
    tex_node.image = img
    low_obj.data.materials[0].node_tree.nodes.active = tex_node

    scene = bpy.context.scene
    bake = scene.render.bake
    bake.use_selected_to_active = True
    bake.use_cage = False
    bake.cage_extrusion = extrusion
    bake.max_ray_distance = max_ray
    bake.margin = 12
    try:
        bake.margin_type = "EXTEND"
    except Exception:
        pass
    bake.use_clear = True

    if bake_type == "NORMAL":
        bake.normal_space = "TANGENT"
        bake.normal_r = "POS_X"
        bake.normal_g = "NEG_Y" if normal_space == "directx" else "POS_Y"
        bake.normal_b = "POS_Z"

    bpy.ops.object.select_all(action="DESELECT")
    high_obj.select_set(True)
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj

    bpy.ops.object.bake(type=bake_type)


def override_highpoly_with_emission(high_obj: bpy.types.Object, channel: str) -> list[tuple]:
    saved = []
    for mat in high_obj.data.materials:
        if not mat or not mat.node_tree:
            continue
        nt = mat.node_tree
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if not out:
            continue
        surf_in = out.inputs["Surface"]
        prev_socket = surf_in.links[0].from_socket if surf_in.is_linked else None
        src_socket = find_source_channel_socket(mat, channel)

        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 1.0
        if src_socket is not None:
            nt.links.new(src_socket, emit.inputs["Color"])
        elif channel == "orm":
            emit.inputs["Color"].default_value = (1.0, 0.7, 0.0, 1.0)
        else:
            emit.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)

        for link in list(surf_in.links):
            nt.links.remove(link)
        nt.links.new(emit.outputs["Emission"], surf_in)
        saved.append((nt, out, emit, prev_socket))
    return saved


def restore_highpoly_materials(saved: list[tuple]) -> None:
    for nt, out, emit, prev_socket in saved:
        surf_in = out.inputs["Surface"]
        for link in list(surf_in.links):
            nt.links.remove(link)
        if prev_socket is not None:
            nt.links.new(prev_socket, surf_in)
        nt.nodes.remove(emit)


def save_image_png(img: bpy.types.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()


def build_final_pbr_material(
    low_obj: bpy.types.Object,
    albedo_path: Path,
    orm_path: Path,
    normal_path: Path,
) -> None:
    mat = bpy.data.materials.new(name="MeshForge_PBR")
    ensure_material_nodes(mat)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    img_albedo = bpy.data.images.load(str(albedo_path), check_existing=False)
    img_albedo.colorspace_settings.name = "sRGB"
    n_albedo = nt.nodes.new("ShaderNodeTexImage")
    n_albedo.image = img_albedo
    nt.links.new(n_albedo.outputs["Color"], bsdf.inputs["Base Color"])

    img_orm = bpy.data.images.load(str(orm_path), check_existing=False)
    img_orm.colorspace_settings.name = "Non-Color"
    n_orm = nt.nodes.new("ShaderNodeTexImage")
    n_orm.image = img_orm
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(n_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    grp = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    grp.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    n_gltf = nt.nodes.new("ShaderNodeGroup")
    n_gltf.node_tree = grp
    nt.links.new(sep.outputs["Red"], n_gltf.inputs["Occlusion"])

    img_norm = bpy.data.images.load(str(normal_path), check_existing=False)
    img_norm.colorspace_settings.name = "Non-Color"
    n_norm = nt.nodes.new("ShaderNodeTexImage")
    n_norm.image = img_norm
    norm_map = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(n_norm.outputs["Color"], norm_map.inputs["Color"])
    nt.links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])

    low_obj.data.materials.clear()
    low_obj.data.materials.append(mat)


def render_side_by_side_preview(
    high_obj: bpy.types.Object,
    low_obj: bpy.types.Object,
    out_path: Path,
) -> Path:
    """Renderiza una comparativa visual rapida (izquierda High-Poly, derecha Game-Ready)."""
    log("Renderizando comparativa visual High-Poly vs Game-Ready...")
    scene = bpy.context.scene
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(out_path)

    # Fondo estudio neutro
    world = bpy.data.worlds.new("MeshForge_Studio")
    ensure_material_nodes(world)
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.08, 0.09, 0.11, 1.0)
        bg.inputs["Strength"].default_value = 0.8
    scene.world = world

    # Separar High-Poly (izq) y Low-Poly (der)
    width = max(high_obj.dimensions.x, high_obj.dimensions.y, 0.2)
    height = max(high_obj.dimensions.z, 0.2)
    gap = width * 0.72
    orig_high_loc = high_obj.location.copy()
    orig_low_loc = low_obj.location.copy()
    high_obj.location.x = -gap
    low_obj.location.x = gap

    # Camara 3/4 apuntando al centro de ambas piezas
    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens = 50
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    dist = max(width * 2.8, height * 2.1)
    cam_obj.location = Vector((0.0, -dist, height * 0.72))
    target = Vector((0.0, 0.0, height * 0.48))
    direction = (target - cam_obj.location).normalized()
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    # Luz principal + relleno
    sun_data = bpy.data.lights.new("KeySun", type="SUN")
    sun_data.energy = 3.2
    sun_obj = bpy.data.objects.new("KeySun", sun_data)
    bpy.context.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(52), math.radians(15), math.radians(-35))

    bpy.ops.render.render(write_still=True)

    # Restaurar posiciones y limpiar camara/luz
    high_obj.location = orig_high_loc
    low_obj.location = orig_low_loc
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.objects.remove(sun_obj, do_unlink=True)
    return out_path


def export_assets(low_obj: bpy.types.Object, out_dir: Path, stem: str, lod_ratios: list[float]) -> dict:
    log("Exportando GLB + FBX (Unity) + LODs...")
    exports = {}

    def select_only(obj: bpy.types.Object):
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

    select_only(low_obj)
    glb_path = out_dir / f"{stem}_game_ready.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
    )
    exports["glb_lod0"] = str(glb_path)

    select_only(low_obj)
    fbx_path = out_dir / f"{stem}_unity_LOD0.fbx"
    bpy.ops.export_scene.fbx(
        filepath=str(fbx_path),
        use_selection=True,
        axis_forward="-Z",
        axis_up="Y",
        apply_scale_options="FBX_SCALE_ALL",
        bake_space_transform=True,
        path_mode="RELATIVE",
        embed_textures=False,
    )
    exports["fbx_lod0"] = str(fbx_path)

    lod_stats = []
    for idx, ratio in enumerate(lod_ratios):
        if idx == 0 or ratio >= 0.99:
            continue
        lod_obj = duplicate_object(low_obj, f"{stem}_LOD{idx}")
        mod = lod_obj.modifiers.new(name=f"LOD{idx}", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        mod.use_collapse_triangulate = True
        apply_modifier(lod_obj, mod)
        select_only(lod_obj)
        lod_fbx = out_dir / f"{stem}_unity_LOD{idx}.fbx"
        bpy.ops.export_scene.fbx(
            filepath=str(lod_fbx),
            use_selection=True,
            axis_forward="-Z",
            axis_up="Y",
            apply_scale_options="FBX_SCALE_ALL",
            bake_space_transform=True,
            path_mode="RELATIVE",
            embed_textures=False,
        )
        v, p, t = mesh_poly_tri_counts(lod_obj)
        lod_stats.append({"lod": idx, "ratio": ratio, "verts": v, "tris": t, "fbx": str(lod_fbx)})
        bpy.data.objects.remove(lod_obj, do_unlink=True)

    exports["lods"] = lod_stats
    return exports


def main() -> None:
    t0 = time.perf_counter()
    cfg = parse_args()

    input_path = Path(cfg["input_path"]).resolve()
    out_dir = Path(cfg["output_dir"]).resolve()
    tex_dir = out_dir / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    stem = cfg.get("stem") or input_path.stem

    high_obj = import_model(input_path)
    hp_verts, hp_polys, hp_tris = mesh_poly_tri_counts(high_obj)
    log(f"High-Poly cargado: {hp_verts:,} verts / {hp_tris:,} tris")
    norm_info = normalize_transform(high_obj, cfg.get("target_height_m"))
    diag = max(norm_info["diagonal_m"], 0.1)

    low_obj, stage_log = build_lowpoly(
        high_obj=high_obj,
        target_faces=int(cfg["target_faces"]),
        retopo_mode=cfg["retopo_mode"],
        planar_angle_deg=float(cfg.get("planar_angle_deg", 4.0)),
        diag=diag,
        cull_interior=bool(cfg.get("cull_interior", True)),
    )
    uv_engine = unwrap_lowpoly(low_obj, uv_margin=float(cfg.get("uv_margin", 0.004)))

    device_used = configure_cycles(
        bpy.context.scene,
        prefer_gpu=bool(cfg.get("prefer_gpu", True)),
        samples=int(cfg.get("bake_samples", 16)),
    )
    log(f"Motor Cycles: {device_used}")

    tex_size = int(cfg["texture_size"])
    normal_space = cfg.get("normal_space", "opengl")
    extrusion = diag * float(cfg.get("extrusion_ratio", 0.015))
    max_ray = diag * float(cfg.get("max_ray_ratio", 0.05))

    _, bake_tex_node = setup_bake_target_material(low_obj)

    img_albedo = make_image("Bake_Albedo", tex_size, "sRGB")
    saved = override_highpoly_with_emission(high_obj, "base_color")
    bake_pass(high_obj, low_obj, bake_tex_node, img_albedo, "EMIT", extrusion, max_ray)
    restore_highpoly_materials(saved)
    albedo_path = tex_dir / f"{stem}_albedo.png"
    save_image_png(img_albedo, albedo_path)

    img_orm = make_image("Bake_ORM", tex_size, "Non-Color")
    saved = override_highpoly_with_emission(high_obj, "orm")
    bake_pass(high_obj, low_obj, bake_tex_node, img_orm, "EMIT", extrusion, max_ray)
    restore_highpoly_materials(saved)
    orm_path = tex_dir / f"{stem}_orm.png"
    save_image_png(img_orm, orm_path)

    img_normal = make_image("Bake_Normal", tex_size, "Non-Color")
    bake_pass(high_obj, low_obj, bake_tex_node, img_normal, "NORMAL", extrusion, max_ray, normal_space)
    normal_path = tex_dir / f"{stem}_normal.png"
    save_image_png(img_normal, normal_path)

    ao_path = tex_dir / f"{stem}_ao_geo.png"
    if cfg.get("bake_geo_ao", True):
        img_ao = make_image("Bake_AO", max(512, tex_size // 2), "Non-Color")
        bake_pass(high_obj, low_obj, bake_tex_node, img_ao, "AO", extrusion, max_ray)
        save_image_png(img_ao, ao_path)

    build_final_pbr_material(low_obj, albedo_path, orm_path, normal_path)
    exports = export_assets(low_obj, out_dir, stem, cfg.get("generate_lods", [1.0, 0.5, 0.2]))

    preview_path = out_dir / f"{stem}_preview_compare.png"
    if cfg.get("render_preview", True):
        render_side_by_side_preview(high_obj, low_obj, preview_path)
        exports["preview_png"] = str(preview_path)

    lp_verts, lp_polys, lp_tris = mesh_poly_tri_counts(low_obj)
    elapsed = round(time.perf_counter() - t0, 2)
    log(f"Terminado en {elapsed}s")

    result = {
        "status": "ok",
        "elapsed_sec": elapsed,
        "cycles_device": device_used,
        "uv_engine": uv_engine,
        "normalization": norm_info,
        "highpoly": {"verts": hp_verts, "polys": hp_polys, "tris": hp_tris},
        "lowpoly": {"verts": lp_verts, "polys": lp_polys, "tris": lp_tris},
        "reduction_pct": round(100.0 * (1.0 - lp_tris / max(1, hp_tris)), 2),
        "stages": stage_log,
        "textures": {
            "albedo": str(albedo_path),
            "orm": str(orm_path),
            "normal": str(normal_path),
            "ao_geo": str(ao_path) if ao_path.exists() else None,
        },
        "exports": exports,
    }
    Path(cfg["result_path"]).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
