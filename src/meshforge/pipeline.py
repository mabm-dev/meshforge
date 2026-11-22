"""Diagnostico y orquestador principal del pipeline High-Poly -> Game-Ready (Opcion A)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile

from meshforge.presets import AssetPreset, PRESETS
from meshforge.presupuesto import MODOS_PRESUPUESTO
from meshforge.qa import evaluate_asset_quality
from meshforge.remote_runner import RemoteTowerConfig, run_blender_remote
from meshforge.textures import (
    delight_albedo,
    export_grayscale_ao,
    generate_pbr_contact_sheet,
    pack_unity_mask_map,
    resize_normal_map_unit,
    sanitize_normal_map,
)


@dataclass
class MeshStats:
    path: str
    file_size_mb: float
    mesh_count: int
    vertices: int
    faces: int
    is_watertight: bool
    bounds_size: list[float]


def find_blender(explicit_path: str | None = None) -> Path:
    """Localiza el ejecutable de Blender en la maquina actual (para --runner local)."""
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Blender no encontrado en {explicit_path}")

    env_path = os.environ.get("MESHFORGE_BLENDER")
    if env_path and Path(env_path).exists():
        return Path(env_path)

    which = shutil.which("blender")
    if which:
        return Path(which)

    candidates = []
    for root in (Path(r"C:\Program Files\Blender Foundation"), Path(r"C:\Program Files (x86)\Blender Foundation")):
        if root.exists():
            candidates.extend(sorted(root.glob("Blender */blender.exe"), reverse=True))
    if candidates:
        return candidates[0]

    raise FileNotFoundError(
        "No se encontro Blender instalado. Instala Blender 4.2+/5.x o define MESHFORGE_BLENDER."
    )


def inspect_mesh(path: str | Path) -> MeshStats:
    """Inspecciona un archivo GLB/OBJ/FBX y devuelve metricas clave."""
    import trimesh

    file_path = Path(path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"No existe el archivo: {file_path}")

    loaded = trimesh.load(file_path, force="scene")
    geoms = list(loaded.geometry.values()) if isinstance(loaded, trimesh.Scene) else [loaded]

    total_verts = sum(len(g.vertices) for g in geoms)
    total_faces = sum(len(g.faces) for g in geoms)
    watertight = bool(geoms) and all(bool(g.is_watertight) for g in geoms)
    extents = [round(float(x), 4) for x in loaded.extents] if geoms else [0.0, 0.0, 0.0]

    return MeshStats(
        path=str(file_path),
        file_size_mb=round(file_path.stat().st_size / (1024 * 1024), 2),
        mesh_count=len(geoms),
        vertices=int(total_verts),
        faces=int(total_faces),
        is_watertight=watertight,
        bounds_size=extents,
    )


def plan_refinement(input_path: str | Path, preset_name: str = "unity_architecture") -> dict:
    """Genera el plan de refinado y diagnostico para un archivo 3D de entrada."""
    if preset_name not in PRESETS:
        raise ValueError(f"Preset desconocido: {preset_name!r}. Opciones: {list(PRESETS)}")

    preset: AssetPreset = PRESETS[preset_name]
    stats = inspect_mesh(input_path)

    stages: list[int] = []
    current = stats.faces
    while current > preset.target_faces * 3.5:
        current = max(preset.target_faces, int(current * 0.28))
        stages.append(current)
    if not stages or stages[-1] != preset.target_faces:
        stages.append(preset.target_faces)

    return {
        "input": asdict(stats),
        "preset": asdict(preset),
        "decimation_stages": stages,
        "status": "planned",
    }


def write_unity_manifest(out_dir: Path, stem: str, report: dict) -> Path:
    """Escribe `meshforge_manifest.json` para que MeshForgeAutoImporter.cs monte el Prefab en 1 clic."""
    def rel(path_str: str | None) -> str:
        if not path_str:
            return ""
        try:
            return str(Path(path_str).resolve().relative_to(out_dir.resolve())).replace("\\", "/")
        except ValueError:
            return Path(path_str).name

    exports = report.get("exports", {})
    textures = report.get("textures", {})
    manifest = {
        "stem": stem,
        "fbx_lod0": rel(exports.get("fbx_lod0")),
        "fbx_lods": [rel(lod.get("fbx")) for lod in exports.get("lods", []) if lod.get("fbx")],
        "collider_fbx": rel(exports.get("collider_fbx")),
        "albedo": rel(textures.get("albedo")),
        "normal": rel(textures.get("normal")),
        "ao": rel(textures.get("ao")),
        "unity_mask_map": rel(textures.get("unity_mask_map")),
        "orm": rel(textures.get("orm")),
    }
    dest = out_dir / "meshforge_manifest.json"
    dest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest


def refine_asset(
    input_path: str | Path,
    output_dir: str | Path,
    preset_name: str = "unity_architecture",
    runner: str = "ssh",  # "ssh" (torre por defecto) | "local" (en la propia torre o PC del cliente)
    target_faces: int | None = None,
    texture_size: int | None = None,
    downsample_tex_to: int | None = None,
    delight_strength: float = 0.0,
    target_height_m: float | None = None,
    blender_path: str | None = None,
    remote_config: RemoteTowerConfig | None = None,
    prefer_gpu: bool = True,
    presupuesto: str | None = None,
    puerta: str | None = None,
) -> dict:
    """Ejecuta el pipeline completo High-Poly -> Game-Ready + post-proceso PBR + Quality Gate 0-100.

    presupuesto="auto": el objetivo del preset es el maximo y se baja mientras la silueta no cambie (presupuesto.py).
    Si es None, usa el modo por defecto del preset.

    `fulgor_edificio_40k` va por otro camino (edificio_40k.py): admite una imagen de entrada (genera con TRELLIS),
    se ejecuta en la torre (`runner="local"`) y sin `puerta` se para tras las cuatro vistas (fase "elegir_puerta").
    """
    if preset_name not in PRESETS:
        raise ValueError(f"Preset desconocido: {preset_name!r}. Opciones: {list(PRESETS)}")
    if runner not in ("ssh", "local"):
        raise ValueError(f"Runner invalido: {runner!r}. Usa 'ssh' (torre) o 'local'.")

    preset = PRESETS[preset_name]
    if preset.retopo_mode == "meshopt_edificio":
        if runner != "local":
            raise ValueError(f"{preset_name} se ejecuta en la torre: usa --runner local.")
        from meshforge.edificio_40k import generar_edificio_40k

        return generar_edificio_40k(input_path, output_dir, puerta=puerta, blender_path=blender_path)
    effective_presupuesto = presupuesto or preset.presupuesto_defecto
    if effective_presupuesto not in MODOS_PRESUPUESTO:
        raise ValueError(f"Presupuesto invalido: {effective_presupuesto!r}. Opciones: {list(MODOS_PRESUPUESTO)}")

    in_path = Path(input_path).resolve()
    if runner == "local" or not (remote_config and remote_config.remote_input_path):
        if not in_path.exists():
            raise FileNotFoundError(f"No existe el archivo de entrada: {in_path}")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).with_name("blender_worker.py").resolve()
    input_size_mb = round(in_path.stat().st_size / (1024 * 1024), 2) if in_path.exists() else 0.0
    effective_faces = int(target_faces or preset.target_faces)
    effective_tex = int(texture_size or preset.texture_size)

    base_config = {
        "stem": in_path.stem,
        "target_faces": effective_faces,
        "retopo_mode": preset.retopo_mode,
        "planar_angle_deg": preset.planar_angle_deg,
        "texture_size": effective_tex,
        "normal_space": preset.normal_space,
        "generate_lods": list(preset.generate_lods),
        "target_height_m": target_height_m,
        "prefer_gpu": prefer_gpu,
        "bake_geo_ao": True,
        "create_lightmap_uv2": preset.create_lightmap_uv2,
        "generate_collider": preset.generate_collider,
        "presupuesto": effective_presupuesto,
    }

    if runner == "ssh":
        rcfg = remote_config or RemoteTowerConfig()
        if blender_path:
            rcfg.remote_blender = blender_path
        report = run_blender_remote(
            config=base_config,
            input_path=in_path,
            output_dir=out_dir,
            worker_script=worker,
            remote=rcfg,
        )
    else:
        blender = find_blender(blender_path)
        with tempfile.TemporaryDirectory(prefix="meshforge_") as tmp:
            cfg_path = Path(tmp) / "config.json"
            res_path = Path(tmp) / "result.json"
            local_config = dict(base_config)
            local_config["input_path"] = str(in_path)
            local_config["output_dir"] = str(out_dir)
            local_config["result_path"] = str(res_path)
            cfg_path.write_text(json.dumps(local_config, indent=2), encoding="utf-8")

            cmd = [
                str(blender),
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(worker),
                "--",
                "--config",
                str(cfg_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            if proc.returncode != 0 or not res_path.exists():
                tail = (proc.stderr or proc.stdout or "")[-2500:]
                raise RuntimeError(f"Fallo Blender worker (exit={proc.returncode}):\n{tail}")
            report = json.loads(res_path.read_text(encoding="utf-8"))
            report["runner"] = "local"

    textures = report.setdefault("textures", {})

    # 1. Delighting suave opcional sobre Albedo
    if delight_strength > 0.0 and textures.get("albedo") and Path(textures["albedo"]).exists():
        delight_albedo(textures["albedo"], strength=delight_strength)
        report["delight_strength"] = delight_strength

    # 2. Supersampling opcional (ej. hornear a 4K y entregar 2K con normal map renormalizado)
    if downsample_tex_to and downsample_tex_to < effective_tex:
        from PIL import Image

        for key in ("albedo", "orm"):
            p = textures.get(key)
            if p and Path(p).exists():
                Image.open(p).resize((downsample_tex_to, downsample_tex_to), Image.Resampling.LANCZOS).save(p)
        if textures.get("normal") and Path(textures["normal"]).exists():
            resize_normal_map_unit(textures["normal"], downsample_tex_to)
        report["downsampled_texture_size"] = downsample_tex_to

    # 2.5. Extraer oclusion lineal en escala de grises (L) al tamaño y UV del Albedo
    if textures.get("orm") and Path(textures["orm"]).exists():
        albedo_size = None
        if textures.get("albedo") and Path(textures["albedo"]).exists():
            from PIL import Image

            with Image.open(textures["albedo"]) as alb_img:
                albedo_size = alb_img.size
        ao_final_path = out_dir / "textures" / f"{in_path.stem}_ao.png"
        export_grayscale_ao(textures["orm"], ao_final_path, target_size=albedo_size)
        textures["ao"] = str(ao_final_path)

    # 3. Unity Mask Map (ORM ya trae AO geometrico fusionado desde Blender, asi que no duplicamos AO)
    if preset.pack_unity_mask and textures.get("orm") and Path(textures["orm"]).exists():
        mask_path = out_dir / "textures" / f"{in_path.stem}_unity_mask_map.png"
        pack_unity_mask_map(orm_path=textures["orm"], output_path=mask_path, ao_geo_path=None)
        textures["unity_mask_map"] = str(mask_path)

    # 4. Hoja de contacto 2x2 de mapas PBR para inspeccion visual inmediata
    if all(textures.get(k) and Path(textures[k]).exists() for k in ("albedo", "normal", "orm")):
        sheet_path = out_dir / "textures" / f"{in_path.stem}_pbr_sheet.png"
        generate_pbr_contact_sheet(textures["albedo"], textures["normal"], textures["orm"], sheet_path)
        textures["contact_sheet"] = str(sheet_path)

    # 5. Manifiesto para Unity Auto-Importer
    manifest_path = write_unity_manifest(out_dir, in_path.stem, report)
    report.setdefault("exports", {})["unity_manifest"] = str(manifest_path)

    # 6. Metricas de peso + Quality Gate automatico (Score 0-100)
    glb_out = Path(report["exports"]["glb_lod0"])
    out_size_mb = round(glb_out.stat().st_size / (1024 * 1024), 2) if glb_out.exists() else 0.0
    report["preset"] = preset_name
    report["file_size"] = {
        "input_mb": input_size_mb,
        "output_glb_mb": out_size_mb,
        "size_reduction_pct": round(100.0 * (1.0 - out_size_mb / max(0.01, input_size_mb)), 2) if input_size_mb else None,
    }
    report["qa"] = evaluate_asset_quality(
        report,
        target_faces=effective_faces,
        expect_uv2=preset.create_lightmap_uv2,
        expect_collider=preset.generate_collider,
    )

    report_path = out_dir / f"{in_path.stem}_report.json"
    save_report(report, report_path)
    report["report_path"] = str(report_path)
    return report


def save_report(report: dict, output_path: str | Path) -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest
