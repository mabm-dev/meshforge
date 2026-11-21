"""Worker headless de Blender 4.2+/5.x para MeshForge (Opcion A: Optimizador Universal Game-Ready).

Soporta cualquier malla 3D High-Poly (TRELLIS.2, Meshy, Tripo3D, Rodin, Polycam, escaneos, sculpts)
en formato .glb / .gltf / .fbx / .obj y produce:
  - Low-Poly optimizado (QEM multi-etapa / QuadriFlow) + LOD1/LOD2
  - Doble canal UV: UVMap (PBR alta densidad, xatlas si disponible) + UVMap_Lightmap (UV2 para Baked GI)
  - Colisionador ligero automatico (<stem>_collider.fbx, convencion UCX_)
  - Baking PBR universal en Cycles GPU (Albedo, ORM unificado, Tangent Normal, Geometric AO)
  - Fusion de AO geometrico en el ORM antes de exportar GLB (WebP) + FBX Unity (-Z/+Y)
  - Metrica matematica de desviacion de silueta (BVH High-Poly <-> Low-Poly)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

# Dependencias opcionales del Python de Blender (p. ej. xatlas) instaladas APARTE con
# `pip install --target <carpeta>`: asi no se toca la instalacion de Blender.
_DEPS_BLENDER = os.environ.get("MESHFORGE_BLENDER_DEPS", "").strip()
if _DEPS_BLENDER and os.path.isdir(_DEPS_BLENDER) and _DEPS_BLENDER not in sys.path:
    sys.path.insert(0, _DEPS_BLENDER)

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


MIN_TRIS_LOD = 300
# xatlas va muy lento con mallas rotas: un cuerpo de TRELLIS que el QEM no pudo bajar (77k tris, 5.377 aristas con
# 3 o mas caras) tardo 361 s con xatlas y 39 s con Smart UV (torre, 20-nov). La lanza (71 de esas aristas) y el escudo
# (136) iban bien. Va en numero, no en %: al bajar triangulos esas aristas se quedan y el % sube sin motivo.
XATLAS_MAX_TRIS = 60_000
XATLAS_MAX_ARISTAS_RARAS = 1_000
# Plan B para mallas rotas (cuerpos de TRELLIS: miles de trozos y aristas con 3+ caras): si el QEM se queda por encima
# del objetivo x UMBRAL_ATASCO_QEM, la base se rehace con voxel remesh (malla cerrada y limpia) y se reduce desde ahi.
# El detalle no se pierde: el bake sigue saliendo del High-Poly original. Voxel = 0,1 % de la diagonal: con el cuerpo
# de prueba (1,43 m) llego a 25k con 0 aristas raras y lo perdido (p99) bajo de 1,57 % a 0,42 %, en ~60 s mas.
UMBRAL_ATASCO_QEM = 1.15
VOXEL_FRACCION_DIAG = 0.001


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


def configure_cycles(scene: bpy.types.Scene, prefer_gpu: bool = True, samples: int = 24) -> str:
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
    return {
        "dimensions_m": list(dims),
        "diagonal_m": round(diag, 4),
        "scale_applied": round(scale_factor, 4),
        "pivot_ground_z": 0.0,
        "rotation_euler": [round(float(a), 6) for a in obj.rotation_euler],
    }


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
    obj.data.validate(verbose=False)
    obj.data.update()


def _fibonacci_sphere_dirs(n: int = 32) -> list[Vector]:
    dirs = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        y = 1.0 - (i / float(n - 1)) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        dirs.append(Vector((math.cos(theta) * r, math.sin(theta) * r, y)).normalized())
    return dirs


def prune_debris_and_enclosed_shells(obj: bpy.types.Object, diag: float, min_ratio: float = 0.004) -> int:
    """Elimina SOLO islas desconectadas minusculas o cascaras completas 100% encerradas.

    Nunca borra caras sueltas de la cascara principal exterior (cero agujeros).
    """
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
    threshold = max(16, int(total_faces * min_ratio))
    largest = max(components, key=len)

    bvh = BVHTree.FromBMesh(bm)
    sphere_dirs = _fibonacci_sphere_dirs(32)
    eps = max(1e-4, diag * 0.0015)

    to_delete = []
    for comp in components:
        if comp is largest:
            continue
        if len(comp) < threshold:
            to_delete.extend(comp)
            continue

        step = max(1, len(comp) // 40)
        sample_faces = comp[::step][:40]
        visible_hits = 0
        for f in sample_faces:
            c = f.calc_center_median()
            for d in sphere_dirs:
                origin = c + d * (diag * 2.0)
                hit_loc, _, _, _ = bvh.ray_cast(origin, -d)
                if hit_loc is not None and (hit_loc - c).length < eps * 6.0:
                    visible_hits += 1
                    break
            if visible_hits > 0:
                break
        if visible_hits == 0:
            to_delete.extend(comp)

    removed = len(to_delete)
    if removed > 0 and removed < int(total_faces * 0.75):
        bmesh.ops.delete(bm, geom=to_delete, context="FACES")
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
        bm.to_mesh(obj.data)
        obj.data.update()
    else:
        removed = 0
    bm.free()
    return removed


def apply_modifier(obj: bpy.types.Object, mod: bpy.types.Modifier) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)


def run_qem_stages(low_obj: bpy.types.Object, end_target: int, stage_log: list[dict], prefix: str) -> None:
    _, _, cur_tris = mesh_poly_tri_counts(low_obj)
    if cur_tris <= end_target:
        return

    targets: list[int] = []
    step = cur_tris
    while step > end_target * 3.5:
        step = max(end_target, int(step * 0.28))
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


def build_lowpoly(
    high_obj: bpy.types.Object,
    target_faces: int,
    retopo_mode: str,
    planar_angle_deg: float,
    diag: float,
) -> tuple[bpy.types.Object, list[dict], bpy.types.Object]:
    low_obj = duplicate_object(high_obj, "LowPoly")
    low_obj.data.materials.clear()
    stage_log: list[dict] = []

    log("Limpiando geometria inicial...")
    clean_mesh_geometry(low_obj, merge_dist=0.00008)
    v, p, t = mesh_poly_tri_counts(low_obj)
    stage_log.append({"stage": "pre_clean", "verts": v, "polys": p, "tris": t})
    log(f"Tras pre-clean: {t:,} tris")

    mid_target = min(150_000, max(target_faces * 5, 80_000))
    if t > mid_target:
        run_qem_stages(low_obj, mid_target, stage_log, "qem_pre")

    removed = prune_debris_and_enclosed_shells(low_obj, diag, min_ratio=0.004)
    if removed:
        v, p, t = mesh_poly_tri_counts(low_obj)
        log(f"Eliminadas {removed:,} caras de cascaras internas/esquirlas -> {t:,} tris")
        stage_log.append({"stage": "prune_enclosed_shells", "removed_faces": removed, "verts": v, "polys": p, "tris": t})

    # Guardamos una copia de la malla intermedia (~80k-150k tris) como base alternativa para LODs.
    base_alta_obj = duplicate_object(low_obj, "BaseAlta_LOD")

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
            log(f"Aplicando Planar Decimate suave ({planar_angle_deg} deg)...")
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
        run_qem_stages(low_obj, target_faces, stage_log, "qem_final")
    else:
        run_qem_stages(low_obj, target_faces, stage_log, "qem_final")

    clean_mesh_geometry(low_obj, merge_dist=0.00004)
    bpy.ops.object.select_all(action="DESELECT")
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj
    bpy.ops.object.shade_smooth()

    v, p, t = mesh_poly_tri_counts(low_obj)
    stage_log.append({"stage": "final_lowpoly", "verts": v, "polys": p, "tris": t})
    log(f"Low-Poly final: {v:,} verts / {t:,} tris")
    return low_obj, stage_log, base_alta_obj


def rehacer_base_con_voxel(
    high_obj: bpy.types.Object,
    target_faces: int,
    diag: float,
    stage_log: list[dict],
    fraccion_diag: float = VOXEL_FRACCION_DIAG,
    *,
    solidify_factor: float = 0.0,
    smooth_iters: int = 0,
    shrinkwrap: bool = False,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Low-Poly a partir de un voxel remesh del High-Poly: cerrado y sin aristas con 3+ caras, asi el QEM si reduce."""
    low = duplicate_object(high_obj, "LowPoly_voxel")
    low.data.materials.clear()
    clean_mesh_geometry(low, merge_dist=0.00008)
    voxel = max(diag * fraccion_diag, 0.0001)

    if solidify_factor > 0.0:
        sol = low.modifiers.new(name="PreVoxelSolidify", type="SOLIDIFY")
        sol.thickness = voxel * solidify_factor
        sol.offset = 0.0
        sol.use_even_offset = True
        apply_modifier(low, sol)
        log(f"Solidify previo a voxel: {sol.thickness * 1000:.2f} mm para proteger laminas finas")

    low.data.remesh_voxel_size = voxel
    low.data.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.select_all(action="DESELECT")
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    log(f"Voxel remesh de la base ({voxel * 1000:.2f} mm)...")
    bpy.ops.object.voxel_remesh()
    if smooth_iters > 0:
        sm = low.modifiers.new(name="PostVoxelSmooth", type="SMOOTH")
        sm.factor = 0.35
        sm.iterations = int(smooth_iters)
        apply_modifier(low, sm)

    v, p, t = mesh_poly_tri_counts(low)
    stage_log.append({"stage": "voxel_remesh", "voxel_mm": round(voxel * 1000, 2), "verts": v, "polys": p, "tris": t})
    mid_target = min(120_000, max(target_faces * 5, 80_000))
    if t > mid_target:
        run_qem_stages(low, mid_target, stage_log, "qem_voxel_pre")
    base_voxel = duplicate_object(low, "BaseAlta_Voxel")
    run_qem_stages(low, target_faces, stage_log, "qem_voxel")
    if shrinkwrap:
        sw = low.modifiers.new(name="VoxelShrinkwrap", type="SHRINKWRAP")
        sw.target = high_obj
        sw.wrap_method = "NEAREST_SURFACEPOINT"
        sw.wrap_mode = "ON_SURFACE"
        apply_modifier(low, sw)
    clean_mesh_geometry(low, merge_dist=0.00004)
    bpy.ops.object.select_all(action="DESELECT")
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    bpy.ops.object.shade_smooth()
    v, p, t = mesh_poly_tri_counts(low)
    stage_log.append({"stage": "final_lowpoly_voxel", "verts": v, "polys": p, "tris": t})
    log(f"Low-Poly desde voxel: {v:,} verts / {t:,} tris")
    return low, base_voxel


def simplificar_desde_atascada(
    low_atascada: bpy.types.Object,
    target_faces: int,
    stage_log: list[dict],
) -> bpy.types.Object:
    """Respaldo sin voxeles: limpia con Planar suave y aplica DECIMATE directo sobre la malla atascada."""
    cand = duplicate_object(low_atascada, "LowPoly_qem_respaldo")
    mod_p = cand.modifiers.new(name="RespaldoPlanar", type="DECIMATE")
    mod_p.decimate_type = "DISSOLVE"
    mod_p.angle_limit = math.radians(2.0)
    mod_p.use_dissolve_boundaries = False
    apply_modifier(cand, mod_p)

    mod_t = cand.modifiers.new(name="RespaldoTri", type="TRIANGULATE")
    mod_t.quad_method = "BEAUTY"
    mod_t.ngon_method = "BEAUTY"
    apply_modifier(cand, mod_t)

    _, _, cur_tris = mesh_poly_tri_counts(cand)
    if cur_tris > target_faces:
        mod_c = cand.modifiers.new(name="RespaldoDecimate", type="DECIMATE")
        mod_c.decimate_type = "COLLAPSE"
        mod_c.ratio = max(0.01, min(0.99, target_faces / float(cur_tris)))
        mod_c.use_collapse_triangulate = True
        apply_modifier(cand, mod_c)

    clean_mesh_geometry(cand, merge_dist=0.00004)
    bpy.ops.object.select_all(action="DESELECT")
    cand.select_set(True)
    bpy.context.view_layer.objects.active = cand
    bpy.ops.object.shade_smooth()
    v, p, t = mesh_poly_tri_counts(cand)
    stage_log.append({"stage": "qem_respaldo", "verts": v, "polys": p, "tris": t})
    log(f"Respaldo DECIMATE directo desde malla atascada: {v:,} verts / {t:,} tris")
    return cand


def measure_surface_deviation(high_obj: bpy.types.Object, low_obj: bpy.types.Object, diag: float) -> dict:
    """Mide desviacion real de silueta Low-Poly <-> High-Poly con BVHTree (en mm y % de diagonal)."""
    log("Midiendo fidelidad geometrica (desviacion BVH High-Poly <-> Low-Poly)...")
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh_high = BVHTree.FromObject(high_obj, depsgraph)

    mesh = low_obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return {"samples": 0, "mean_mm": 0.0, "p95_mm": 0.0, "p99_mm": 0.0, "mean_pct_diag": 0.0, "p99_pct_diag": 0.0}

    step = max(1, n_verts // 4000)
    dists = []
    mat_w = low_obj.matrix_world
    # Blender 5.3: las colecciones de bpy no admiten cortes con paso (`vertices[::step]` da TypeError), se recorre por indice.
    vertices = mesh.vertices
    for indice in range(0, n_verts, step):
        world_p = mat_w @ vertices[indice].co
        _, _, _, d = bvh_high.find_nearest(world_p)
        if d is not None:
            dists.append(float(d))

    if not dists:
        return {"samples": 0, "mean_mm": 0.0, "p95_mm": 0.0, "p99_mm": 0.0, "mean_pct_diag": 0.0, "p99_pct_diag": 0.0}

    arr = np.asarray(dists, dtype=np.float64)
    mean_m = float(np.mean(arr))
    p95_m = float(np.percentile(arr, 95))
    p99_m = float(np.percentile(arr, 99))
    safe_diag = max(diag, 1e-4)
    return {
        "samples": int(len(arr)),
        "mean_mm": round(mean_m * 1000.0, 3),
        "p95_mm": round(p95_m * 1000.0, 3),
        "p99_mm": round(p99_m * 1000.0, 3),
        "mean_pct_diag": round(100.0 * mean_m / safe_diag, 4),
        "p99_pct_diag": round(100.0 * p99_m / safe_diag, 4),
    }


def _cargar_presupuesto():
    """presupuesto.py va junto a este fichero (tambien en la torre): se carga por ruta, sin el paquete meshforge."""
    ruta = Path(__file__).resolve().with_name("presupuesto.py")
    if not ruta.exists():
        return None
    spec = importlib.util.spec_from_file_location("meshforge_presupuesto", ruta)
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo  # las dataclasses lo buscan aqui
    spec.loader.exec_module(modulo)
    return modulo


def _estadisticas_distancias(distancias: list[float], diag: float) -> dict:
    if not distancias:
        return {"samples": 0, "mean_mm": 0.0, "p95_mm": 0.0, "p99_mm": 0.0, "mean_pct_diag": 0.0, "p99_pct_diag": 0.0,
                "max_pct_diag": 0.0}
    arr = np.asarray(distancias, dtype=np.float64)
    safe_diag = max(diag, 1e-4)
    return {
        "samples": int(len(arr)),
        "mean_mm": round(float(arr.mean()) * 1000.0, 3),
        "p95_mm": round(float(np.percentile(arr, 95)) * 1000.0, 3),
        "p99_mm": round(float(np.percentile(arr, 99)) * 1000.0, 3),
        "mean_pct_diag": round(float(arr.mean()) / safe_diag * 100.0, 4),
        "p99_pct_diag": round(float(np.percentile(arr, 99)) / safe_diag * 100.0, 4),
        "max_pct_diag": round(float(arr.max()) / safe_diag * 100.0, 4),
    }


def _coordenadas(obj: bpy.types.Object, max_muestras: int) -> np.ndarray:
    malla = obj.data
    n = len(malla.vertices)
    cos = np.empty(n * 3, dtype=np.float32)
    malla.vertices.foreach_get("co", cos)
    return cos.reshape(-1, 3)[:: max(1, n // max_muestras)]


def medir_desviacion_dos_lados(low_obj: bpy.types.Object, diag: float, bvh_alto: BVHTree, muestra_alto: np.ndarray) -> dict:
    """Desviacion en las DOS direcciones (coordenadas locales: el Low es un duplicado del High, misma transformacion).

    bajo_a_alto: cuanto se aparta la superficie nueva de la original. alto_a_bajo: lo que se ha perdido (una punta,
    un saliente fino), que la medida de un solo lado no ve.
    """
    bajo_a_alto = [d for *_, d in (bvh_alto.find_nearest(c) for c in _coordenadas(low_obj, 6000)) if d is not None]
    bvh_bajo = BVHTree.FromObject(low_obj, bpy.context.evaluated_depsgraph_get())
    alto_a_bajo = [d for *_, d in (bvh_bajo.find_nearest(c) for c in muestra_alto) if d is not None]
    return {"bajo_a_alto": _estadisticas_distancias(bajo_a_alto, diag),
            "alto_a_bajo": _estadisticas_distancias(alto_a_bajo, diag)}


def ajustar_presupuesto_automatico(
    high_obj: bpy.types.Object,
    low_obj: bpy.types.Object,
    diag: float,
    cfg: dict,
) -> tuple[bpy.types.Object, dict | None]:
    """Baja del objetivo del preset mientras la silueta no cambie (ver presupuesto.py). Devuelve el Low elegido."""
    presupuesto = _cargar_presupuesto()
    if presupuesto is None:
        log("Presupuesto automatico: falta presupuesto.py junto al worker; se queda el del preset.")
        return low_obj, None
    tol = presupuesto.tolerancia_desde_config(cfg)
    bvh_alto = BVHTree.FromObject(high_obj, bpy.context.evaluated_depsgraph_get())
    muestra_alto = _coordenadas(high_obj, 12000)
    estado = {"actual": low_obj, "candidato": None}

    def probar(objetivo: int):
        actual = estado["actual"]
        _, _, tris_actuales = mesh_poly_tri_counts(actual)
        candidato = duplicate_object(actual, "LowPoly_candidato")
        mod = candidato.modifiers.new(name="Presupuesto", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.01, min(0.99, objetivo / float(max(1, tris_actuales))))
        mod.use_collapse_triangulate = True
        apply_modifier(candidato, mod)
        clean_mesh_geometry(candidato, merge_dist=0.00004)
        bpy.ops.object.select_all(action="DESELECT")
        candidato.select_set(True)
        bpy.context.view_layer.objects.active = candidato
        bpy.ops.object.shade_smooth()
        estado["candidato"] = candidato
        _, _, tris = mesh_poly_tri_counts(candidato)
        desviacion = medir_desviacion_dos_lados(candidato, diag, bvh_alto, muestra_alto)
        log(f"Presupuesto: {tris:,} tris -> peor media/p99 de silueta "
            f"{max(desviacion['bajo_a_alto']['mean_pct_diag'], desviacion['alto_a_bajo']['mean_pct_diag'])}% / "
            f"{max(desviacion['bajo_a_alto']['p99_pct_diag'], desviacion['alto_a_bajo']['p99_pct_diag'])}% de la diagonal")
        return tris, desviacion

    def resolver(aceptado: bool):
        candidato = estado["candidato"]
        if aceptado:
            bpy.data.objects.remove(estado["actual"], do_unlink=True)
            candidato.name = "LowPoly"
            estado["actual"] = candidato
        else:
            bpy.data.objects.remove(candidato, do_unlink=True)
        estado["candidato"] = None

    _, _, tris_iniciales = mesh_poly_tri_counts(low_obj)
    info = presupuesto.buscar_presupuesto(tris_iniciales, probar, resolver, tol)
    info["modo"] = "auto"
    log(f"Presupuesto automatico: {tris_iniciales:,} -> {info['tris_elegidos']:,} tris")
    return estado["actual"], info


def _try_xatlas_unwrap(low_obj: bpy.types.Object, tex_size: int = 2048, padding_px: int = 4) -> bool:
    """UVMap con xatlas (MIT) si esta disponible: islas mas limpias y atlas mucho mas aprovechado que Smart UV.

    No rehace la malla: triangula (los motores triangulan igual) y escribe la UV de cada esquina en su loop,
    asi que no se parten vertices por las costuras (sin cortes de sombreado ni grietas al sacar los LOD).
    El empaquetado usa la resolucion real de la textura para que el margen sea en pixeles de verdad.
    """
    try:
        import xatlas  # type: ignore
    except ImportError:
        return False

    bm = bmesh.new()
    bm.from_mesh(low_obj.data)
    n_aristas = len(bm.edges)
    raras = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    tris_aprox = sum(len(f.verts) - 2 for f in bm.faces)
    bm.free()
    if tris_aprox > XATLAS_MAX_TRIS or raras > XATLAS_MAX_ARISTAS_RARAS:
        log(f"xatlas omitido: {tris_aprox:,} tris y {raras:,} aristas con 3+ caras de {n_aristas:,} "
            "(malla sin reducir o rota: con xatlas tardaria minutos). Se usa Smart UV.")
        return False

    log("Desplegando UVMap con xatlas (MIT)...")
    tri_mod = low_obj.modifiers.new(name="XatlasTriangulate", type="TRIANGULATE")
    tri_mod.quad_method = "BEAUTY"
    tri_mod.ngon_method = "BEAUTY"
    apply_modifier(low_obj, tri_mod)

    mesh = low_obj.data
    mesh.calc_loop_triangles()
    n_verts = len(mesh.vertices)
    n_tris = len(mesh.loop_triangles)
    if n_tris == 0:
        return False

    verts = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", verts)
    verts = verts.reshape(-1, 3)
    tris = np.empty(n_tris * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    tris = tris.reshape(-1, 3)
    loops = np.empty(n_tris * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("loops", loops)

    atlas = xatlas.Atlas()
    atlas.add_mesh(verts, tris.astype(np.uint32))
    pack = xatlas.PackOptions()
    pack.resolution = int(tex_size)
    pack.padding = int(padding_px)
    pack.bilinear = True
    pack.rotate_charts = True
    atlas.generate(xatlas.ChartOptions(), pack)
    vmapping, indices, uvs = atlas.get_mesh(0)
    indices = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if indices.shape != tris.shape:
        log(f"xatlas devolvio {len(indices)} triangulos para {n_tris}: se usa Smart UV.")
        return False

    # xatlas conserva el orden de los triangulos; cada esquina de salida apunta a su vertice original.
    esquinas = np.asarray(vmapping, dtype=np.int64)[indices]
    if not np.array_equal(esquinas, tris):
        log("xatlas cambio el orden de las esquinas: se usa Smart UV.")
        return False

    uv_por_esquina = np.asarray(uvs, dtype=np.float32)[indices].reshape(-1, 2)
    uv_loops = np.zeros((len(mesh.loops), 2), dtype=np.float32)
    uv_loops[loops] = uv_por_esquina
    uv_layer = mesh.uv_layers.new(name="UVMap")
    uv_layer.data.foreach_set("uv", uv_loops.ravel())
    mesh.update()
    utilizacion = getattr(atlas, "utilization", None)
    if utilizacion is not None:
        try:
            log(f"xatlas: {atlas.chart_count} islas, aprovechamiento del atlas {100.0 * float(utilizacion[0] if hasattr(utilizacion, '__len__') else utilizacion):.1f}%")
        except Exception:
            pass
    return True


def unwrap_lowpoly_dual_uv(
    low_obj: bpy.types.Object,
    uv_margin: float = 0.0025,
    create_lightmap_uv2: bool = True,
    tex_size: int = 2048,
) -> tuple[str, list[str]]:
    """Genera UVMap (PBR alta densidad) + UVMap_Lightmap (UV2 sin solapamientos para Unity GI)."""
    bpy.ops.object.select_all(action="DESELECT")
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj

    while low_obj.data.uv_layers:
        low_obj.data.uv_layers.remove(low_obj.data.uv_layers[0])

    # Margen en pixeles equivalente al de Smart UV (0.0025 de 4096 ~ 10 px), con un minimo de 4.
    padding_px = max(4, int(round(uv_margin * tex_size)))
    if _try_xatlas_unwrap(low_obj, tex_size=tex_size, padding_px=padding_px):
        engine = "xatlas_mit"
    else:
        log("Desplegando UVMap de alta densidad (Blender Smart UV)...")
        low_obj.data.uv_layers.new(name="UVMap")
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(66.0),
            island_margin=uv_margin,
            area_weight=0.75,
            correct_aspect=True,
            scale_to_bounds=True,
        )
        try:
            bpy.ops.uv.pack_islands(margin=uv_margin, rotate=True)
        except Exception:
            pass
        bpy.ops.object.mode_set(mode="OBJECT")
        engine = "blender_smart_uv_hq_packed"

    if create_lightmap_uv2:
        log("Generando canal UV2 (UVMap_Lightmap) con padding seguro para Unity Baked GI...")
        uv2 = low_obj.data.uv_layers.new(name="UVMap_Lightmap")
        low_obj.data.uv_layers.active = uv2
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(66.0),
            island_margin=0.02,
            area_weight=0.5,
            correct_aspect=True,
            scale_to_bounds=True,
        )
        bpy.ops.object.mode_set(mode="OBJECT")

    # Dejar UVMap (canal 0) como activo y renderizable para el bake PBR
    low_obj.data.uv_layers.active_index = 0
    low_obj.data.uv_layers[0].active_render = True
    return engine, [layer.name for layer in low_obj.data.uv_layers]


def _find_occlusion_socket(nt: bpy.types.NodeTree):
    for node in nt.nodes:
        if node.type == "GROUP" and "Occlusion" in node.inputs:
            inp = node.inputs["Occlusion"]
            if inp.is_linked:
                return inp.links[0].from_socket
    return None


def override_highpoly_universal(high_obj: bpy.types.Object, channel: str) -> list[tuple]:
    """Extractor PBR universal: funciona con TRELLIS.2, Meshy, Tripo3D, Rodin, scans, FBX/OBJ y vertex colors."""
    saved = []
    # Si el objeto no tiene ningun material (ej. OBJ/PLY con vertex colors), crear uno temporal
    if not high_obj.data.materials:
        mat = bpy.data.materials.new("MeshForge_TempSource")
        ensure_material_nodes(mat)
        high_obj.data.materials.append(mat)

    has_color_attr = bool(getattr(high_obj.data, "color_attributes", None) and len(high_obj.data.color_attributes) > 0)

    for mat in high_obj.data.materials:
        if not mat:
            continue
        ensure_material_nodes(mat)
        nt = mat.node_tree
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if not out:
            out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)

        surf_in = out.inputs["Surface"]
        prev_socket = surf_in.links[0].from_socket if surf_in.is_linked else None

        created_nodes = []
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 1.0
        created_nodes.append(emit)

        if channel == "base_color":
            bc_in = bsdf.inputs.get("Base Color") if bsdf else None
            if bc_in and bc_in.is_linked:
                nt.links.new(bc_in.links[0].from_socket, emit.inputs["Color"])
            elif has_color_attr:
                vcol = nt.nodes.new("ShaderNodeVertexColor")
                created_nodes.append(vcol)
                nt.links.new(vcol.outputs["Color"], emit.inputs["Color"])
            elif bc_in:
                emit.inputs["Color"].default_value = tuple(bc_in.default_value)
            else:
                emit.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        elif channel == "orm":
            # Caso 1: glTF ORM empaquetado (TRELLIS.2, Meshy GLB, Tripo GLB)
            orm_direct = None
            if bsdf:
                for sname in ("Roughness", "Metallic"):
                    inp = bsdf.inputs.get(sname)
                    if inp and inp.is_linked and inp.links[0].from_node.type in ("SEPARATE_COLOR", "SEPRGB"):
                        sep_in = inp.links[0].from_node.inputs[0]
                        if sep_in.is_linked:
                            orm_direct = sep_in.links[0].from_socket
                            break

            if orm_direct is not None:
                nt.links.new(orm_direct, emit.inputs["Color"])
            else:
                # Caso 2: Texturas separadas o valores escalares (FBX, OBJ, Rodin, Blender sculpts)
                comb = nt.nodes.new("ShaderNodeCombineColor")
                created_nodes.append(comb)

                occ_sock = _find_occlusion_socket(nt)
                if occ_sock is not None:
                    nt.links.new(occ_sock, comb.inputs["Red"])
                else:
                    comb.inputs["Red"].default_value = 1.0

                rough_in = bsdf.inputs.get("Roughness") if bsdf else None
                if rough_in and rough_in.is_linked:
                    nt.links.new(rough_in.links[0].from_socket, comb.inputs["Green"])
                else:
                    comb.inputs["Green"].default_value = float(rough_in.default_value) if rough_in else 0.7

                metal_in = bsdf.inputs.get("Metallic") if bsdf else None
                if metal_in and metal_in.is_linked:
                    nt.links.new(metal_in.links[0].from_socket, comb.inputs["Blue"])
                else:
                    comb.inputs["Blue"].default_value = float(metal_in.default_value) if metal_in else 0.0

                nt.links.new(comb.outputs["Color"], emit.inputs["Color"])

        for link in list(surf_in.links):
            nt.links.remove(link)
        nt.links.new(emit.outputs["Emission"], surf_in)
        saved.append((nt, out, created_nodes, prev_socket))

    return saved


def restore_highpoly_materials(saved: list[tuple]) -> None:
    for nt, out, created_nodes, prev_socket in saved:
        surf_in = out.inputs["Surface"]
        for link in list(surf_in.links):
            nt.links.remove(link)
        if prev_socket is not None:
            nt.links.new(prev_socket, surf_in)
        for node in created_nodes:
            nt.nodes.remove(node)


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
    if bake_type == "NORMAL":
        # Margen corto con ADJACENT_FACES para no mezclar normales entre islas UV vecinas.
        bake.margin = 4
        try:
            bake.margin_type = "ADJACENT_FACES"
        except Exception:
            try:
                bake.margin_type = "EXTEND"
            except Exception:
                pass
        # Fondo neutro (0.5, 0.5, 1.0) para que las zonas fuera de islas UV sean vector (0, 0, +1) y no negro (-1, -1, -1).
        w, h = img.size
        neutral = np.empty((h, w, 4), dtype=np.float32)
        neutral[:, :, 0] = 0.5
        neutral[:, :, 1] = 0.5
        neutral[:, :, 2] = 1.0
        neutral[:, :, 3] = 1.0
        img.pixels.foreach_set(neutral.ravel())
        img.update()
        bake.use_clear = False
        bake.normal_space = "TANGENT"
        bake.normal_r = "POS_X"
        bake.normal_g = "NEG_Y" if normal_space == "directx" else "POS_Y"
        bake.normal_b = "POS_Z"
    else:
        bake.margin = max(16, int(img.size[0] // 64))
        try:
            bake.margin_type = "EXTEND"
        except Exception:
            pass
        bake.use_clear = True

    prev_samples = scene.cycles.samples
    if bake_type == "NORMAL":
        # 1 sample evita que Cycles promedie vectores normales de caras distintas en aristas (lo que acorta su longitud < 1).
        scene.cycles.samples = 1

    bpy.ops.object.select_all(action="DESELECT")
    high_obj.select_set(True)
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj
    try:
        bpy.ops.object.bake(type=bake_type)
    finally:
        scene.cycles.samples = prev_samples


def inpaint_unhit_albedo_inplace(albedo_img: bpy.types.Image, threshold: float = 0.012, max_iters: int = 128) -> dict:
    """Rellena pixeles sin impacto (negro puro en Albedo) propagando el color valido mas cercano.

    No altera ningun pixel con color valido y registra exactamente cuantos pixeles se han rellenado.
    """
    w, h = albedo_img.size
    rgba = np.array(albedo_img.pixels[:], dtype=np.float32).reshape((h, w, 4))
    rgb = rgba[:, :, :3].copy()
    valid = rgb.max(axis=-1) >= threshold
    unhit_initial = int((~valid).sum())
    total_px = int(w * h)
    if unhit_initial == 0 or not np.any(valid):
        return {"filled_pixels": 0, "filled_pct": 0.0, "iterations": 0}

    iters = 0
    for it in range(1, max_iters + 1):
        missing = ~valid
        if not np.any(missing):
            break
        iters = it
        v_pad = np.pad(valid, 1, mode="constant", constant_values=False)
        c_pad = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)

        acc_c = np.zeros_like(rgb)
        acc_n = np.zeros((h, w), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ys = slice(1 + dy, 1 + dy + h)
                xs = slice(1 + dx, 1 + dx + w)
                m = v_pad[ys, xs]
                acc_c += c_pad[ys, xs] * m[:, :, None]
                acc_n += m

        fill = missing & (acc_n > 0)
        if not np.any(fill):
            break
        rgb[fill] = acc_c[fill] / acc_n[fill, None]
        valid[fill] = True

    filled = unhit_initial - int((~valid).sum())
    rgba[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    albedo_img.pixels.foreach_set(rgba.ravel())
    albedo_img.update()
    stats = {
        "filled_pixels": int(filled),
        "filled_pct": round(100.0 * filled / max(1, total_px), 4),
        "iterations": int(iters),
    }
    log(f"Albedo inpaint: rellenados {stats['filled_pixels']:,} pixeles sin impacto ({stats['filled_pct']}%) en {iters} pasos")
    return stats


def measure_normal_image_stats(normal_img: bpy.types.Image) -> dict:
    """Mide estadisticas crudas del Normal Map recien horneado sin modificar ningun pixel."""
    w, h = normal_img.size
    rgba = np.array(normal_img.pixels[:], dtype=np.float32).reshape((h, w, 4))
    raw = rgba[:, :, :3] * 2.0 - 1.0
    raw_len = np.linalg.norm(raw, axis=-1)

    raw_pos_z = float(100.0 * (raw[:, :, 2] > 0.05).mean())
    raw_unit = float(100.0 * ((raw_len >= 0.85) & (raw_len <= 1.15)).mean())
    unhit = (raw_len < 0.25) | (raw_len > 1.45)
    flipped = (~unhit) & (raw[:, :, 2] <= 0.05)

    stats = {
        "raw_positive_z_pct": round(raw_pos_z, 2),
        "raw_unit_valid_pct": round(raw_unit, 2),
        "unhit_pct": round(float(100.0 * unhit.mean()), 2),
        "flipped_pct": round(float(100.0 * flipped.mean()), 2),
    }
    log(
        f"Normal Map (crudo): Z+={stats['raw_positive_z_pct']}% | unit={stats['raw_unit_valid_pct']}% | "
        f"sin impacto={stats['unhit_pct']}% | invertidos={stats['flipped_pct']}%"
    )
    return stats


def blend_ao_into_orm_image(orm_img: bpy.types.Image, ao_img: bpy.types.Image, geo_weight: float = 0.55) -> None:
    """Fusiona el AO geometrico en el canal R de `orm_img` antes de guardar/exportar GLB."""
    ow, oh = orm_img.size
    aw, ah = ao_img.size
    orm_px = np.array(orm_img.pixels[:], dtype=np.float32).reshape((oh, ow, 4))
    ao_px = np.array(ao_img.pixels[:], dtype=np.float32).reshape((ah, aw, 4))[:, :, 0]

    if (aw, ah) != (ow, oh):
        # Reescalado bilineal rapido en numpy puro (sin depender de Pillow dentro de Blender)
        y_idx = np.linspace(0, ah - 1, oh)
        x_idx = np.linspace(0, aw - 1, ow)
        y0 = np.floor(y_idx).astype(np.int32)
        x0 = np.floor(x_idx).astype(np.int32)
        y1 = np.minimum(y0 + 1, ah - 1)
        x1 = np.minimum(x0 + 1, aw - 1)
        wy = (y_idx - y0)[:, None]
        wx = (x_idx - x0)[None, :]
        top = ao_px[y0[:, None], x0[None, :]] * (1.0 - wx) + ao_px[y0[:, None], x1[None, :]] * wx
        bot = ao_px[y1[:, None], x0[None, :]] * (1.0 - wx) + ao_px[y1[:, None], x1[None, :]] * wx
        ao_resized = top * (1.0 - wy) + bot * wy
    else:
        ao_resized = ao_px

    ao_factor = (1.0 - geo_weight) + geo_weight * ao_resized
    orm_px[:, :, 0] = np.clip(orm_px[:, :, 0] * ao_factor, 0.0, 1.0)
    orm_img.pixels.foreach_set(orm_px.ravel())
    orm_img.update()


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


def export_lightweight_collider(low_obj: bpy.types.Object, out_dir: Path, stem: str, max_tris: int = 320) -> dict:
    """Genera un colisionador convexo ultra-ligero (UCX_<stem>) para Unity/Unreal."""
    log("Generando colisionador convexo ligero...")
    col_obj = duplicate_object(low_obj, f"UCX_{stem}")
    col_obj.data.materials.clear()

    bm = bmesh.new()
    bm.from_mesh(col_obj.data)
    res = bmesh.ops.convex_hull(bm, input=bm.verts)
    # Eliminar todo lo que no forme parte de la envolvente convexa
    hull_geom = set(res.get("geom", []))
    unused_verts = [v for v in bm.verts if v not in hull_geom]
    if unused_verts:
        bmesh.ops.delete(bm, geom=unused_verts, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(col_obj.data)
    bm.free()
    col_obj.data.update()

    _, _, tris = mesh_poly_tri_counts(col_obj)
    if tris > max_tris:
        mod = col_obj.modifiers.new(name="ColDecimate", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.05, max_tris / float(tris))
        mod.use_collapse_triangulate = True
        apply_modifier(col_obj, mod)

    bpy.ops.object.select_all(action="DESELECT")
    col_obj.select_set(True)
    bpy.context.view_layer.objects.active = col_obj
    col_path = out_dir / f"{stem}_collider.fbx"
    bpy.ops.export_scene.fbx(
        filepath=str(col_path),
        use_selection=True,
        axis_forward="-Z",
        axis_up="Y",
        apply_scale_options="FBX_SCALE_ALL",
        bake_space_transform=True,
        embed_textures=False,
    )
    v, p, t = mesh_poly_tri_counts(col_obj)
    bpy.data.objects.remove(col_obj, do_unlink=True)
    log(f"Colisionador ligero listo: {v} verts / {t} tris")
    return {"path": str(col_path), "verts": v, "tris": t}


def render_side_by_side_preview(high_obj: bpy.types.Object, low_obj: bpy.types.Object, out_path: Path) -> Path:
    log("Renderizando comparativa visual High-Poly vs Game-Ready...")
    scene = bpy.context.scene
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 800
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(out_path)

    world = bpy.data.worlds.new("MeshForge_Studio")
    ensure_material_nodes(world)
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.08, 0.09, 0.11, 1.0)
        bg.inputs["Strength"].default_value = 0.85
    scene.world = world

    width = max(high_obj.dimensions.x, high_obj.dimensions.y, 0.2)
    height = max(high_obj.dimensions.z, 0.2)
    gap = width * 0.72
    orig_high_loc = high_obj.location.copy()
    orig_low_loc = low_obj.location.copy()
    high_obj.location.x = -gap
    low_obj.location.x = gap

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens = 45
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    dist = max(width * 3.8, height * 2.55)
    cam_obj.location = Vector((0.0, -dist, height * 0.65))
    target = Vector((0.0, 0.0, height * 0.50))
    direction = (target - cam_obj.location).normalized()
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    sun_data = bpy.data.lights.new("KeySun", type="SUN")
    sun_data.energy = 3.2
    sun_obj = bpy.data.objects.new("KeySun", sun_data)
    bpy.context.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(52), math.radians(15), math.radians(-35))

    bpy.ops.render.render(write_still=True)

    high_obj.location = orig_high_loc
    low_obj.location = orig_low_loc
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.objects.remove(sun_obj, do_unlink=True)
    return out_path


def render_lod_preview(
    obj: bpy.types.Object,
    out_path: Path,
    ref_width: float,
    ref_height: float,
) -> Path:
    """Renderiza una vista con textura de un solo nivel de detalle ocultando el resto de mallas."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    scene.render.filepath = str(out_path)
    scene.render.image_settings.file_format = "PNG"

    prev_hide = {}
    for o in bpy.data.objects:
        if o.type == "MESH":
            prev_hide[o.name] = o.hide_render
            o.hide_render = (o != obj)

    world = scene.world or bpy.data.worlds.new("PreviewWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.08, 0.09, 0.11, 1.0)
        bg.inputs["Strength"].default_value = 0.85
    scene.world = world

    width = max(ref_width, 0.2)
    height = max(ref_height, 0.2)
    cam_data = bpy.data.cameras.new("LodPreviewCam")
    cam_data.lens = 45
    cam_obj = bpy.data.objects.new("LodPreviewCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    dist = max(width * 2.4, height * 2.2)
    cam_obj.location = Vector((width * 0.65, -dist, height * 0.65))
    target = Vector((0.0, 0.0, height * 0.50))
    direction = (target - cam_obj.location).normalized()
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    sun_data = bpy.data.lights.new("LodKeySun", type="SUN")
    sun_data.energy = 3.2
    sun_obj = bpy.data.objects.new("LodKeySun", sun_data)
    bpy.context.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(52), math.radians(15), math.radians(-35))

    bpy.ops.render.render(write_still=True)

    for name, hidden in prev_hide.items():
        if name in bpy.data.objects:
            bpy.data.objects[name].hide_render = hidden
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.objects.remove(sun_obj, do_unlink=True)
    return out_path


def _transferir_uv_y_material(src_obj: bpy.types.Object, dst_obj: bpy.types.Object) -> None:
    """Transfiere el mapa UV principal y el material de LOD0 a un LOD generado desde la malla alta."""
    uv_name = src_obj.data.uv_layers[0].name if src_obj.data.uv_layers else "UVMap"
    while dst_obj.data.uv_layers:
        dst_obj.data.uv_layers.remove(dst_obj.data.uv_layers[0])
    dst_obj.data.uv_layers.new(name=uv_name)

    dt = dst_obj.modifiers.new(name="TransferUV", type="DATA_TRANSFER")
    dt.object = src_obj
    dt.use_loop_data = True
    dt.data_types_loops = {"UV"}
    dt.loop_mapping = "POLYINTERP_NEAREST"
    dt.layers_uv_select_src = uv_name
    dt.layers_uv_select_dst = uv_name
    apply_modifier(dst_obj, dt)

    dst_obj.data.materials.clear()
    for mat in src_obj.data.materials:
        dst_obj.data.materials.append(mat)


def export_assets(
    low_obj: bpy.types.Object,
    out_dir: Path,
    stem: str,
    lod_ratios: list[float],
    glb_image_format: str = "WEBP",
    *,
    diag: float = 1.0,
    cfg: dict | None = None,
    bvh_alto: BVHTree | None = None,
    muestra_alto: np.ndarray | None = None,
    base_alta_obj: bpy.types.Object | None = None,
    generate_collider: bool = True,
    lod0_desviacion: dict | None = None,
) -> dict:
    log(f"Exportando GLB ({glb_image_format}) + FBX (Unity) + LODs{' + Collider' if generate_collider else ''}...")
    exports = {}
    cfg = cfg or {}

    def select_only(obj: bpy.types.Object):
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

    select_only(low_obj)
    glb_path = out_dir / f"{stem}_game_ready.glb"
    gltf_kwargs = dict(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
    )
    try:
        bpy.ops.export_scene.gltf(**gltf_kwargs, export_image_format=glb_image_format, export_image_quality=92)
    except TypeError:
        bpy.ops.export_scene.gltf(**gltf_kwargs)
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
    render_lods = bool(cfg.get("render_preview", True))
    ref_w = max(low_obj.dimensions.x, low_obj.dimensions.y, 0.2)
    ref_h = max(low_obj.dimensions.z, 0.2)
    if render_lods:
        lod0_png = out_dir / f"{stem}_LOD0_preview.png"
        render_lod_preview(low_obj, lod0_png, ref_w, ref_h)
        exports["preview_lod0_png"] = str(lod0_png)

    lod_stats = []
    lod_descartados = []
    _, _, tris_lod0 = mesh_poly_tri_counts(low_obj)
    tris_anterior = tris_lod0
    presupuesto = _cargar_presupuesto() if (bvh_alto is not None and muestra_alto is not None) else None

    for idx, ratio in enumerate(lod_ratios):
        if idx == 0 or ratio >= 0.99:
            continue

        objetivo_inicial = max(MIN_TRIS_LOD, int(round(tris_lod0 * float(ratio))))

        if presupuesto is not None and hasattr(presupuesto, "buscar_lod"):
            base_media, base_p99 = (0.0, 0.0)
            if lod0_desviacion is not None:
                base_media, base_p99 = presupuesto.peor_desviacion(lod0_desviacion)
            tol = presupuesto.tolerancia_lod_por_defecto(
                idx, cfg, base_media_pct=base_media, base_p99_pct=base_p99
            )
            estado = {"candidato": None, "elegido": None}

            def _decimar_y_medir(fuente: bpy.types.Object, objetivo: int, transferir_uv: bool) -> tuple[int, dict]:
                cand = duplicate_object(fuente, f"{stem}_LOD{idx}_cand")
                _, _, tris_src = mesh_poly_tri_counts(cand)
                if tris_src > objetivo:
                    if transferir_uv and tris_src > objetivo * 4:
                        run_qem_stages(cand, objetivo, [], f"lod{idx}_alta")
                    else:
                        mod = cand.modifiers.new(name=f"LOD{idx}", type="DECIMATE")
                        mod.decimate_type = "COLLAPSE"
                        mod.ratio = max(0.01, min(0.99, objetivo / float(max(1, tris_src))))
                        mod.use_collapse_triangulate = True
                        apply_modifier(cand, mod)
                clean_mesh_geometry(cand, merge_dist=0.00004)
                select_only(cand)
                bpy.ops.object.shade_smooth()
                if transferir_uv:
                    _transferir_uv_y_material(low_obj, cand)
                estado["candidato"] = cand
                _, _, tris_cand = mesh_poly_tri_counts(cand)
                desv = medir_desviacion_dos_lados(cand, diag, bvh_alto, muestra_alto)
                return tris_cand, desv

            def probar_lod0(objetivo: int):
                return _decimar_y_medir(low_obj, objetivo, transferir_uv=False)

            probar_base_alta = None
            if base_alta_obj is not None:
                def probar_base_alta(objetivo: int):
                    return _decimar_y_medir(base_alta_obj, objetivo, transferir_uv=True)

            def resolver(aceptado: bool, origen: str = "lod0"):
                cand = estado["candidato"]
                estado["candidato"] = None
                if cand is None:
                    return
                if aceptado:
                    if estado["elegido"] is not None:
                        bpy.data.objects.remove(estado["elegido"], do_unlink=True)
                    cand.name = f"{stem}_LOD{idx}"
                    estado["elegido"] = cand
                else:
                    bpy.data.objects.remove(cand, do_unlink=True)

            info_lod = presupuesto.buscar_lod(
                objetivo_inicial=objetivo_inicial,
                tris_anterior=tris_anterior,
                probar=probar_lod0,
                resolver=resolver,
                tol=tol,
                probar_alternativa=probar_base_alta,
            )

            lod_obj = estado["elegido"]
            if not info_lod.get("aceptado") or lod_obj is None:
                if lod_obj is not None:
                    bpy.data.objects.remove(lod_obj, do_unlink=True)
                motivo = info_lod.get("motivo") or "sin_candidato_valido"
                log(f"LOD{idx} descartado ({motivo}): no se genera para no romper la silueta.")
                lod_descartados.append({
                    "lod": idx,
                    "ratio": ratio,
                    "objetivo_inicial": objetivo_inicial,
                    "motivo": motivo,
                    "intentos": info_lod.get("intentos", []),
                })
                continue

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
            lod_preview_path = None
            if render_lods:
                lod_png = out_dir / f"{stem}_LOD{idx}_preview.png"
                render_lod_preview(lod_obj, lod_png, ref_w, ref_h)
                lod_preview_path = str(lod_png)
            log(
                f"LOD{idx} aceptado ({info_lod.get('origen')}): {t:,} tris | "
                f"peor media={info_lod.get('peor_media_pct')}% p99={info_lod.get('peor_p99_pct')}% diag"
            )
            lod_stats.append({
                "lod": idx,
                "ratio": ratio,
                "verts": v,
                "tris": t,
                "origen": info_lod.get("origen"),
                "peor_media_pct": info_lod.get("peor_media_pct"),
                "peor_p99_pct": info_lod.get("peor_p99_pct"),
                "desviacion": info_lod.get("desviacion"),
                "intentos": info_lod.get("intentos", []),
                "fbx": str(lod_fbx),
                "preview_png": lod_preview_path,
            })
            tris_anterior = t
            bpy.data.objects.remove(lod_obj, do_unlink=True)
        else:
            lod_obj = duplicate_object(low_obj, f"{stem}_LOD{idx}")
            mod = lod_obj.modifiers.new(name=f"LOD{idx}", type="DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = max(ratio, min(0.95, MIN_TRIS_LOD / float(max(1, tris_lod0))))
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
            lod_stats.append({"lod": idx, "ratio": ratio, "verts": v, "tris": t, "origen": "lod0", "fbx": str(lod_fbx)})
            tris_anterior = t
            bpy.data.objects.remove(lod_obj, do_unlink=True)

    exports["lods"] = lod_stats
    if lod_descartados:
        exports["lods_descartados"] = lod_descartados

    if generate_collider:
        col_info = export_lightweight_collider(low_obj, out_dir, stem)
        exports["collider_fbx"] = col_info["path"]
        exports["collider_stats"] = {"verts": col_info["verts"], "tris": col_info["tris"]}
    else:
        exports["collider_fbx"] = None
        exports["collider_stats"] = None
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

    low_obj, stage_log, base_alta_obj = build_lowpoly(
        high_obj=high_obj,
        target_faces=int(cfg["target_faces"]),
        retopo_mode=cfg["retopo_mode"],
        planar_angle_deg=float(cfg.get("planar_angle_deg", 0.0)),
        diag=diag,
    )
    bvh_alto = BVHTree.FromObject(high_obj, bpy.context.evaluated_depsgraph_get())
    muestra_alto = _coordenadas(high_obj, 12000)

    # Plan B: si el QEM se ha atascado (malla rota), se rehace la base con voxel remesh.
    objetivo = int(cfg["target_faces"])
    _, _, tris_qem = mesh_poly_tri_counts(low_obj)
    base_info: dict = {"metodo": "qem"}
    if bool(cfg.get("voxel_si_atasca", True)) and tris_qem > objetivo * UMBRAL_ATASCO_QEM:
        log(f"El QEM se ha quedado en {tris_qem:,} tris (objetivo {objetivo:,}): malla rota, se rehace la base con voxel remesh.")
        t_voxel = time.perf_counter()
        fraccion = float(cfg.get("voxel_fraccion_diag", VOXEL_FRACCION_DIAG))
        p99_qem = medir_desviacion_dos_lados(low_obj, diag, bvh_alto, muestra_alto)["alto_a_bajo"]["p99_pct_diag"]

        voxel_obj, base_voxel = rehacer_base_con_voxel(high_obj, objetivo, diag, stage_log, fraccion)
        _, _, tris_voxel = mesh_poly_tri_counts(voxel_obj)
        p99_voxel = medir_desviacion_dos_lados(voxel_obj, diag, bvh_alto, muestra_alto)["alto_a_bajo"]["p99_pct_diag"]
        variante_voxel = "fino"
        fraccion_usada = fraccion
        log(f"Plan B voxel fino: {tris_voxel:,} tris | High->Low p99={p99_voxel}% (atascada={p99_qem}%)")

        # Si el voxel fino perfora laminas finas (p99 > 0.95 %), probar voxel mas grueso con solidify + smooth + shrinkwrap.
        if p99_voxel > 0.95:
            fraccion_gruesa = max(fraccion * 2.5, 0.0025)
            log(f"Voxel fino supera 0.95% en High->Low p99 ({p99_voxel}%): probando voxel grueso protegido ({fraccion_gruesa * diag * 1000:.2f} mm)...")
            voxel_b, base_voxel_b = rehacer_base_con_voxel(
                high_obj,
                objetivo,
                diag,
                stage_log,
                fraccion_gruesa,
                solidify_factor=0.0,
                smooth_iters=2,
                shrinkwrap=True,
            )
            _, _, tris_b = mesh_poly_tri_counts(voxel_b)
            p99_b = medir_desviacion_dos_lados(voxel_b, diag, bvh_alto, muestra_alto)["alto_a_bajo"]["p99_pct_diag"]
            log(f"Plan B voxel grueso protegido: {tris_b:,} tris | High->Low p99={p99_b}%")
            if p99_b < p99_voxel:
                bpy.data.objects.remove(voxel_obj, do_unlink=True)
                bpy.data.objects.remove(base_voxel, do_unlink=True)
                voxel_obj, base_voxel = voxel_b, base_voxel_b
                tris_voxel, p99_voxel = tris_b, p99_b
                variante_voxel = "grueso_suave"
                fraccion_usada = fraccion_gruesa
            else:
                bpy.data.objects.remove(voxel_b, do_unlink=True)
                bpy.data.objects.remove(base_voxel_b, do_unlink=True)

        # Si el mejor voxel sigue rompiendo silueta (> 0.95 %), probar DECIMATE directo sobre la malla atascada.
        elegido_respaldo = False
        if p99_voxel > 0.95 and p99_voxel > p99_qem:
            cand_resp = simplificar_desde_atascada(low_obj, objetivo, stage_log)
            _, _, tris_resp = mesh_poly_tri_counts(cand_resp)
            p99_resp = medir_desviacion_dos_lados(cand_resp, diag, bvh_alto, muestra_alto)["alto_a_bajo"]["p99_pct_diag"]
            log(f"Plan B respaldo DECIMATE directo: {tris_resp:,} tris | High->Low p99={p99_resp}%")
            if tris_resp <= objetivo * UMBRAL_ATASCO_QEM and p99_resp < p99_voxel:
                bpy.data.objects.remove(voxel_obj, do_unlink=True)
                bpy.data.objects.remove(base_voxel, do_unlink=True)
                bpy.data.objects.remove(low_obj, do_unlink=True)
                cand_resp.name = "LowPoly"
                low_obj = cand_resp
                elegido_respaldo = True
                base_info = {
                    "metodo": "qem_respaldo",
                    "tris_qem_atascado": tris_qem,
                    "p99_qem_pct": p99_qem,
                    "p99_voxel_descartado_pct": p99_voxel,
                    "p99_respaldo_pct": p99_resp,
                    "segundos": round(time.perf_counter() - t_voxel, 1),
                }
            else:
                bpy.data.objects.remove(cand_resp, do_unlink=True)

        if not elegido_respaldo:
            if tris_voxel < tris_qem:
                bpy.data.objects.remove(low_obj, do_unlink=True)
                bpy.data.objects.remove(base_alta_obj, do_unlink=True)
                voxel_obj.name = "LowPoly"
                low_obj = voxel_obj
                base_alta_obj = base_voxel
                base_info = {
                    "metodo": "voxel",
                    "variante": variante_voxel,
                    "voxel_mm": round(max(diag * fraccion_usada, 0.0001) * 1000, 2),
                    "tris_qem_atascado": tris_qem,
                    "p99_qem_pct": p99_qem,
                    "p99_voxel_pct": p99_voxel,
                    "segundos": round(time.perf_counter() - t_voxel, 1),
                }
            else:
                bpy.data.objects.remove(voxel_obj, do_unlink=True)
                bpy.data.objects.remove(base_voxel, do_unlink=True)
                base_info = {"metodo": "qem", "voxel_descartado": True, "tris_voxel": tris_voxel}

    presupuesto_info = None
    if str(cfg.get("presupuesto", "fijo")) == "auto":
        low_obj, presupuesto_info = ajustar_presupuesto_automatico(high_obj, low_obj, diag, cfg)
        if presupuesto_info is not None:
            _, _, tris_final = mesh_poly_tri_counts(low_obj)
            stage_log.append({"stage": "presupuesto_auto", "tris": tris_final})

    surface_dev = measure_surface_deviation(high_obj, low_obj, diag)
    # Tambien en la otra direccion (High -> Low): lo que se ha perdido, que la medida de un solo lado no ve.
    dos_lados = medir_desviacion_dos_lados(low_obj, diag, bvh_alto, muestra_alto)
    surface_dev["high_to_low_mean_pct_diag"] = dos_lados["alto_a_bajo"]["mean_pct_diag"]
    surface_dev["high_to_low_p99_pct_diag"] = dos_lados["alto_a_bajo"]["p99_pct_diag"]
    surface_dev["high_to_low_max_pct_diag"] = dos_lados["alto_a_bajo"]["max_pct_diag"]
    log(f"Desviacion silueta: media={surface_dev['mean_pct_diag']}% diag | p99={surface_dev['p99_pct_diag']}% diag | "
        f"High->Low p99={surface_dev['high_to_low_p99_pct_diag']}% diag")

    uv_engine, uv_channels = unwrap_lowpoly_dual_uv(
        low_obj,
        uv_margin=float(cfg.get("uv_margin", 0.0025)),
        create_lightmap_uv2=bool(cfg.get("create_lightmap_uv2", True)),
        tex_size=int(cfg["texture_size"]),
    )

    device_used = configure_cycles(
        bpy.context.scene,
        prefer_gpu=bool(cfg.get("prefer_gpu", True)),
        samples=int(cfg.get("bake_samples", 24)),
    )
    log(f"Motor Cycles: {device_used}")

    tex_size = int(cfg["texture_size"])
    normal_space = cfg.get("normal_space", "opengl")
    # Jaula ajustada a Low->High p99 (~6 mm en edificios): evita huecos en almenas sin atravesar paredes opuestas.
    low_to_high_p99_m = float(surface_dev.get("p99_mm", 0.0)) / 1000.0
    extrusion_base = diag * float(cfg.get("extrusion_ratio", 0.005))
    extrusion = min(diag * 0.012, max(extrusion_base, low_to_high_p99_m * 1.25))
    max_ray_base = diag * float(cfg.get("max_ray_ratio", 0.020))
    max_ray = min(diag * 0.04, max(max_ray_base, extrusion * 3.0))
    log(f"Jaula de horneado: extrusion={extrusion * 1000:.2f} mm | max_ray={max_ray * 1000:.2f} mm")

    _, bake_tex_node = setup_bake_target_material(low_obj)

    img_albedo = make_image("Bake_Albedo", tex_size, "sRGB")
    saved = override_highpoly_universal(high_obj, "base_color")
    bake_pass(high_obj, low_obj, bake_tex_node, img_albedo, "EMIT", extrusion, max_ray)
    restore_highpoly_materials(saved)
    albedo_inpaint = inpaint_unhit_albedo_inplace(img_albedo)
    albedo_path = tex_dir / f"{stem}_albedo.png"
    save_image_png(img_albedo, albedo_path)

    img_orm = make_image("Bake_ORM", tex_size, "Non-Color")
    saved = override_highpoly_universal(high_obj, "orm")
    bake_pass(high_obj, low_obj, bake_tex_node, img_orm, "EMIT", extrusion, max_ray)
    restore_highpoly_materials(saved)

    img_normal = make_image("Bake_Normal", tex_size, "Non-Color")
    bake_pass(high_obj, low_obj, bake_tex_node, img_normal, "NORMAL", extrusion, max_ray, normal_space)
    normal_diag = measure_normal_image_stats(img_normal)
    normal_path = tex_dir / f"{stem}_normal.png"
    save_image_png(img_normal, normal_path)

    ao_path = tex_dir / f"{stem}_ao_geo.png"
    if cfg.get("bake_geo_ao", True):
        img_ao = make_image("Bake_AO", min(tex_size, 1024), "Non-Color")
        bake_pass(high_obj, low_obj, bake_tex_node, img_ao, "AO", extrusion, max_ray)
        save_image_png(img_ao, ao_path)
        # Fusionar AO geometrico en el ORM ANTES de guardar ORM y exportar GLB
        blend_ao_into_orm_image(img_orm, img_ao, geo_weight=float(cfg.get("geo_ao_weight", 0.55)))

    orm_path = tex_dir / f"{stem}_orm.png"
    save_image_png(img_orm, orm_path)

    build_final_pbr_material(low_obj, albedo_path, orm_path, normal_path)
    exports = export_assets(
        low_obj,
        out_dir,
        stem,
        cfg.get("generate_lods", [1.0, 0.45, 0.18]),
        glb_image_format=cfg.get("glb_image_format", "WEBP"),
        diag=diag,
        cfg=cfg,
        bvh_alto=bvh_alto,
        muestra_alto=muestra_alto,
        base_alta_obj=base_alta_obj,
        generate_collider=bool(cfg.get("generate_collider", True)),
        lod0_desviacion=dos_lados,
    )
    if base_alta_obj is not None:
        bpy.data.objects.remove(base_alta_obj, do_unlink=True)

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
        "uv_channels": uv_channels,
        "normalization": norm_info,
        "surface_deviation": surface_dev,
        "normal_map_diag": normal_diag,
        "albedo_inpaint": albedo_inpaint,
        "presupuesto": presupuesto_info or {"modo": "fijo"},
        "base": base_info,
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
