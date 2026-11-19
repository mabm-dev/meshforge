"""Presets de optimizacion por tipo de asset y motor de juego."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AssetPreset:
    name: str
    description: str
    target_faces: int
    retopo_mode: str  # "planar_qem" | "quad_remesh" | "staged_qem"
    planar_angle_deg: float
    texture_size: int
    normal_space: str  # "opengl" (Unity/Godot) | "directx" (Unreal)
    pack_unity_mask: bool
    generate_lods: tuple[float, ...]  # ratios respecto a target_faces


PRESETS: dict[str, AssetPreset] = {
    "unity_architecture": AssetPreset(
        name="unity_architecture",
        description="Arquitectura y hard-surface para Unity (muros, torres, puertas). Planar + QEM multi-etapa.",
        target_faces=12_000,
        retopo_mode="planar_qem",
        planar_angle_deg=4.0,
        texture_size=2048,
        normal_space="opengl",
        pack_unity_mask=True,
        generate_lods=(1.0, 0.5, 0.2),
    ),
    "unity_prop": AssetPreset(
        name="unity_prop",
        description="Prop estandar para Unity PC/Consola (barriles, muebles, armas).",
        target_faces=6_000,
        retopo_mode="staged_qem",
        planar_angle_deg=2.0,
        texture_size=2048,
        normal_space="opengl",
        pack_unity_mask=True,
        generate_lods=(1.0, 0.45, 0.15),
    ),
    "unity_hero": AssetPreset(
        name="unity_hero",
        description="Asset principal de primer plano o personaje con retopologia a quads.",
        target_faces=20_000,
        retopo_mode="quad_remesh",
        planar_angle_deg=0.0,
        texture_size=2048,
        normal_space="opengl",
        pack_unity_mask=True,
        generate_lods=(1.0, 0.5, 0.25),
    ),
    "mobile_vr": AssetPreset(
        name="mobile_vr",
        description="Optimizado para Meta Quest / VR / Movil (bajo conteo de triangulos, 1K PBR).",
        target_faces=3_500,
        retopo_mode="planar_qem",
        planar_angle_deg=5.0,
        texture_size=1024,
        normal_space="opengl",
        pack_unity_mask=True,
        generate_lods=(1.0, 0.4),
    ),
    "unreal_prop": AssetPreset(
        name="unreal_prop",
        description="Prop para Unreal Engine (normales DirectX, sin Unity Mask Map).",
        target_faces=15_000,
        retopo_mode="staged_qem",
        planar_angle_deg=2.5,
        texture_size=2048,
        normal_space="directx",
        pack_unity_mask=False,
        generate_lods=(1.0, 0.5, 0.2),
    ),
}
