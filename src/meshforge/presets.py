"""Presets de optimizacion por tipo de asset y motor de juego."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AssetPreset:
    name: str
    description: str
    target_faces: int
    retopo_mode: str  # "staged_qem" | "planar_qem" | "quad_remesh" | "meshopt_edificio" (edificio_40k.py)
    planar_angle_deg: float
    texture_size: int
    normal_space: str  # "opengl" (Unity/Godot) | "directx" (Unreal)
    pack_unity_mask: bool
    generate_lods: tuple[float, ...]  # ratios respecto a target_faces
    presupuesto_defecto: str = "fijo"  # "fijo" | "auto"
    create_lightmap_uv2: bool = True
    generate_collider: bool = True


PRESETS: dict[str, AssetPreset] = {
    # 23 nov 2026: el metodo de edificios que Miguel vio en el juego. No pasa por el QEM ni por los LOD de
    # blender_worker: lo hace edificio_40k.py (TRELLIS 700k -> intermedia 100k con UV propias -> meshoptimizer 40k).
    "fulgor_edificio_40k": AssetPreset(
        name="fulgor_edificio_40k",
        description="Edificio de Fulgor desde un sprite: TRELLIS 700k, intermedia 100k horneada y meshoptimizer a 40k (4K, puerta elegida a -Y).",
        target_faces=40_000,
        retopo_mode="meshopt_edificio",
        planar_angle_deg=0.0,
        texture_size=4096,
        normal_space="opengl",
        pack_unity_mask=False,
        generate_lods=(1.0,),
        presupuesto_defecto="fijo",
        create_lightmap_uv2=False,
        generate_collider=False,
    ),
    "fulgor_edificio": AssetPreset(
        name="fulgor_edificio",
        description="Edificios de Fulgor Medieval (hasta 12k tris auto, 2K PBR + AO gris aparte, solo LOD0/LOD1, sin collider ni UV2).",
        target_faces=12_000,
        retopo_mode="staged_qem",
        planar_angle_deg=0.0,
        texture_size=2048,
        normal_space="opengl",
        pack_unity_mask=True,
        generate_lods=(1.0, 0.5),
        presupuesto_defecto="auto",
        create_lightmap_uv2=False,
        generate_collider=False,
    ),
    "unity_architecture": AssetPreset(
        name="unity_architecture",
        description="Arquitectura Game-Ready para Unity (torres, muros, puertas). QEM multi-etapa + 4K PBR WebP.",
        target_faces=25_000,
        retopo_mode="staged_qem",
        planar_angle_deg=0.0,
        texture_size=4096,
        normal_space="opengl",
        pack_unity_mask=True,
        generate_lods=(1.0, 0.45, 0.18),
    ),
    "unity_architecture_light": AssetPreset(
        name="unity_architecture_light",
        description="Arquitectura ligera para Unity / planos medios (12k tris, 2K PBR).",
        target_faces=12_000,
        retopo_mode="staged_qem",
        planar_angle_deg=0.0,
        texture_size=2048,
        normal_space="opengl",
        pack_unity_mask=True,
        generate_lods=(1.0, 0.5, 0.2),
    ),
    "unity_prop": AssetPreset(
        name="unity_prop",
        description="Prop estandar para Unity PC/Consola (barriles, muebles, armas).",
        target_faces=8_000,
        retopo_mode="staged_qem",
        planar_angle_deg=0.0,
        texture_size=2048,
        normal_space="opengl",
        pack_unity_mask=True,
        generate_lods=(1.0, 0.45, 0.15),
    ),
    "unity_hero": AssetPreset(
        name="unity_hero",
        description="Asset principal de primer plano o personaje con retopologia a quads (QuadriFlow).",
        target_faces=24_000,
        retopo_mode="quad_remesh",
        planar_angle_deg=0.0,
        texture_size=4096,
        normal_space="opengl",
        pack_unity_mask=True,
        generate_lods=(1.0, 0.5, 0.25),
    ),
    "mobile_vr": AssetPreset(
        name="mobile_vr",
        description="Optimizado para Meta Quest / VR / Movil (bajo conteo de triangulos, 1K PBR).",
        target_faces=4_000,
        retopo_mode="staged_qem",
        planar_angle_deg=0.0,
        texture_size=1024,
        normal_space="opengl",
        pack_unity_mask=True,
        generate_lods=(1.0, 0.4),
    ),
    "unreal_prop": AssetPreset(
        name="unreal_prop",
        description="Prop para Unreal Engine (normales DirectX, sin Unity Mask Map).",
        target_faces=20_000,
        retopo_mode="staged_qem",
        planar_angle_deg=0.0,
        texture_size=4096,
        normal_space="directx",
        pack_unity_mask=False,
        generate_lods=(1.0, 0.5, 0.2),
    ),
}
