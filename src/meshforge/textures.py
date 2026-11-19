"""Empaquetado de mapas PBR para Unity URP/HDRP y motores en tiempo real."""

from pathlib import Path
import numpy as np
from PIL import Image


def pack_unity_mask_map(
    orm_path: str | Path,
    output_path: str | Path,
    ao_geo_path: str | Path | None = None,
) -> Path:
    """Genera Unity URP/HDRP Mask Map a partir del ORM glTF (R=AO, G=Roughness, B=Metallic).

    Formato Unity Mask Map (RGBA):
        R = Metallic
        G = Ambient Occlusion (mezcla ORM AO * AO geometrico si existe)
        B = Detail Mask (neutro = 0)
        A = Smoothness (1.0 - Roughness)
    """
    orm_img = Image.open(orm_path).convert("RGB")
    orm = np.asarray(orm_img, dtype=np.float32) / 255.0

    ao = orm[:, :, 0]
    roughness = orm[:, :, 1]
    metallic = orm[:, :, 2]

    if ao_geo_path and Path(ao_geo_path).exists():
        geo_img = Image.open(ao_geo_path).convert("L").resize(orm_img.size, Image.Resampling.BILINEAR)
        ao_geo = np.asarray(geo_img, dtype=np.float32) / 255.0
        ao = np.clip(ao * ao_geo, 0.0, 1.0)

    smoothness = np.clip(1.0 - roughness, 0.0, 1.0)
    detail = np.zeros_like(metallic)

    mask_rgba = np.stack([metallic, ao, detail, smoothness], axis=-1)
    mask_u8 = np.clip(np.round(mask_rgba * 255.0), 0, 255).astype(np.uint8)

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask_u8, mode="RGBA").save(dest)
    return dest
