"""Diagnostico y orquestador base del pipeline High-Poly -> Game-Ready."""

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import trimesh

from meshforge.presets import AssetPreset, PRESETS


@dataclass
class MeshStats:
    path: str
    file_size_mb: float
    mesh_count: int
    vertices: int
    faces: int
    is_watertight: bool
    bounds_size: list[float]


def inspect_mesh(path: str | Path) -> MeshStats:
    """Inspecciona un archivo GLB/OBJ/FBX y devuelve metricas clave."""
    file_path = Path(path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"No existe el archivo: {file_path}")

    loaded = trimesh.load(file_path, force="scene")
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
    else:
        geoms = [loaded]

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
    """Genera el plan de refinado y diagnostico para un GLB de entrada."""
    if preset_name not in PRESETS:
        raise ValueError(f"Preset desconocido: {preset_name!r}. Opciones: {list(PRESETS)}")

    preset: AssetPreset = PRESETS[preset_name]
    stats = inspect_mesh(input_path)

    stages: list[int] = []
    current = stats.faces
    while current > preset.target_faces * 4:
        current = max(preset.target_faces, current // 5)
        stages.append(current)
    if not stages or stages[-1] != preset.target_faces:
        stages.append(preset.target_faces)

    return {
        "input": asdict(stats),
        "preset": asdict(preset),
        "decimation_stages": stages,
        "status": "planned",
    }


def save_report(report: dict, output_path: str | Path) -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest
