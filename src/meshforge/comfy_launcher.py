"""Cliente modular para lanzar TRELLIS.2 (Receta F2) en ComfyUI."""

from dataclasses import dataclass


@dataclass
class TrellisF2Config:
    """Receta F2 validada en torre (5070 Ti + 5080, ComfyUI >= 0.42.5)."""

    comfy_url: str = "http://127.0.0.1:8188"
    model: str = "trellis"  # "trellis" | "pixal"
    weights: str = "bf16"  # "bf16" | "int8_convrot"
    target_resolution: int = 1536
    structure_steps: int = 12
    shape_steps: int = 30
    upsample_steps: int = 20
    texture_steps: int = 12
    remesh_resolution: int = 1024
    remesh_mode: str = "udf"
    remesh_qef: bool = True
    remesh_smooth_iters: int = 0
    highpoly_faces: int = 1_500_000
    texture_resolution: int = 4096
    diffusion_device: str = "gpu:1"
    seed: int = 56
