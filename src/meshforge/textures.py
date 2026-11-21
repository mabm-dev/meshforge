"""Procesado y empaquetado de mapas PBR de nivel produccion para Unity / Unreal / Godot."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def delight_albedo(
    albedo_path: str | Path,
    output_path: str | Path | None = None,
    strength: float = 0.25,
    radius_ratio: float = 0.035,
) -> Path:
    """Delighting por separacion de frecuencias (suave, sin lavar el detalle de material).

    Atenua gradientes de iluminacion global / sombras duras horneadas en el Albedo
    conservando la alta frecuencia (ladrillos, vetas, grietas, pintura).
    """
    src = Path(albedo_path)
    dst = Path(output_path) if output_path else src
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0:
        if dst != src:
            Image.open(src).save(dst)
        return dst

    img = Image.open(src).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    valid_mask = arr.sum(axis=-1) > 0.015
    if not np.any(valid_mask):
        img.save(dst)
        return dst

    # Luminancia Rec.709
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    target_lum = float(np.median(lum[valid_mask]))
    target_lum = float(np.clip(target_lum, 0.18, 0.75))

    # Estimacion de iluminacion de baja frecuencia con filtro gaussiano grande
    radius = max(8.0, min(img.size) * radius_ratio)
    lum_u8 = np.clip(np.round(lum * 255.0), 0, 255).astype(np.uint8)
    low_freq = np.asarray(Image.fromarray(lum_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32) / 255.0
    low_freq = np.maximum(low_freq, 0.08)

    # Factor de ecualizacion acotado para nunca reventar zonas oscuras o crear ruido
    gain = np.clip(target_lum / low_freq, 0.72, 1.45)
    blended_gain = 1.0 + strength * (gain - 1.0)

    out = arr * blended_gain[:, :, None]
    # Preservar el fondo negro fuera de islas UV
    out = np.where(valid_mask[:, :, None], np.clip(out, 0.0, 1.0), arr)
    out_u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)

    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u8, mode="RGB").save(dst)
    return dst


def merge_geo_ao_into_orm(
    orm_path: str | Path,
    ao_geo_path: str | Path,
    output_path: str | Path | None = None,
    geo_weight: float = 0.65,
) -> Path:
    """Fusiona el AO geometrico horneado del High-Poly en el canal R del ORM glTF.

    Aporta profundidad de grietas y oclusion real tambien dentro del GLB final.
    """
    src = Path(orm_path)
    dst = Path(output_path) if output_path else src
    geo = Path(ao_geo_path)
    if not geo.exists():
        return src

    orm_img = Image.open(src).convert("RGB")
    orm = np.asarray(orm_img, dtype=np.float32) / 255.0
    geo_img = Image.open(geo).convert("L").resize(orm_img.size, Image.Resampling.BILINEAR)
    ao_geo = np.asarray(geo_img, dtype=np.float32) / 255.0

    # Mezcla suave para no ennegrecer excesivamente zonas cerradas
    geo_weight = float(np.clip(geo_weight, 0.0, 1.0))
    ao_factor = (1.0 - geo_weight) + geo_weight * ao_geo
    orm[:, :, 0] = np.clip(orm[:, :, 0] * ao_factor, 0.0, 1.0)

    out_u8 = np.clip(np.round(orm * 255.0), 0, 255).astype(np.uint8)
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u8, mode="RGB").save(dst)
    return dst


def resize_normal_map_unit(normal_path: str | Path, target_size: int, output_path: str | Path | None = None) -> Path:
    """Redimensiona un Normal Map con Lanczos y renormaliza cada vector a longitud unitaria."""
    src = Path(normal_path)
    dst = Path(output_path) if output_path else src
    img = Image.open(src).convert("RGB")
    if img.size != (target_size, target_size):
        img = img.resize((target_size, target_size), Image.Resampling.LANCZOS)

    arr = (np.asarray(img, dtype=np.float32) / 255.0) * 2.0 - 1.0
    lengths = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(lengths > 1e-5, arr / np.maximum(lengths, 1e-5), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    out_u8 = np.clip(np.round((safe * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u8, mode="RGB").save(dst)
    return dst


def sanitize_normal_map(normal_path: str | Path, output_path: str | Path | None = None) -> dict:
    """Corrige texeles sin impacto (fondo negro/gris) o con Z invertido y renormaliza a longitud unitaria.

    Devuelve estadisticas antes/despues para diagnostico en el informe.
    """
    src = Path(normal_path)
    dst = Path(output_path) if output_path else src
    img = Image.open(src).convert("RGB")
    raw = (np.asarray(img, dtype=np.float32) / 255.0) * 2.0 - 1.0
    raw_len = np.linalg.norm(raw, axis=-1)

    raw_pos_z = float(100.0 * (raw[:, :, 2] > 0.05).mean())
    raw_unit = float(100.0 * ((raw_len >= 0.85) & (raw_len <= 1.15)).mean())

    # Texeles sin impacto: negro puro (0,0,0 -> -1,-1,-1) o gris neutro (0.5,0.5,0.5 -> 0,0,0) o longitud anomala
    unhit = (raw_len < 0.25) | (raw_len > 1.45)
    # Texeles con Z <= 0 (normal invertida por golpear cara trasera): reflejar Z positivo o neutro si casi plano
    flipped = (~unhit) & (raw[:, :, 2] <= 0.05)

    fixed = raw.copy()
    if np.any(unhit):
        fixed[unhit] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if np.any(flipped):
        # Invertir el vector completo para mantener coherencia tangente si viene de cara trasera
        inv = -fixed[flipped]
        inv[:, 2] = np.maximum(inv[:, 2], 0.15)
        fixed[flipped] = inv

    lengths = np.linalg.norm(fixed, axis=-1, keepdims=True)
    fixed = np.where(lengths > 1e-5, fixed / np.maximum(lengths, 1e-5), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    # Garantizar Z minimo positivo tras cuantizacion 8-bit
    fixed[:, :, 2] = np.maximum(fixed[:, :, 2], 0.10)
    fixed = fixed / np.maximum(np.linalg.norm(fixed, axis=-1, keepdims=True), 1e-5)

    out_u8 = np.clip(np.round((fixed * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u8, mode="RGB").save(dst)

    final_arr = (out_u8.astype(np.float32) / 255.0) * 2.0 - 1.0
    final_len = np.linalg.norm(final_arr, axis=-1)
    return {
        "raw_positive_z_pct": round(raw_pos_z, 2),
        "raw_unit_valid_pct": round(raw_unit, 2),
        "unhit_pct": round(float(100.0 * unhit.mean()), 2),
        "flipped_pct": round(float(100.0 * flipped.mean()), 2),
        "final_positive_z_pct": round(float(100.0 * (final_arr[:, :, 2] > 0.05).mean()), 2),
        "final_unit_valid_pct": round(float(100.0 * ((final_len >= 0.85) & (final_len <= 1.15)).mean()), 2),
    }


def export_grayscale_ao(
    orm_path: str | Path,
    output_path: str | Path,
    target_size: tuple[int, int] | None = None,
) -> Path:
    """Extrae la oclusion final (canal R del ORM ya fusionado con AO geometrico) en escala de grises lineal (L).

    Sirve directamente como `_OcclusionMap` en Unity (ej. sombreador `Fulgor/Terreno`), con el mismo mapa
    de texturas y resolucion que el color.
    """
    orm_img = Image.open(orm_path).convert("RGB")
    ao_l = orm_img.getchannel("R")
    if target_size and ao_l.size != target_size:
        ao_l = ao_l.resize(target_size, Image.Resampling.LANCZOS)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ao_l.save(dest)
    return dest


def pack_unity_mask_map(
    orm_path: str | Path,
    output_path: str | Path,
    ao_geo_path: str | Path | None = None,
) -> Path:
    """Genera Unity URP/HDRP Mask Map a partir del ORM glTF (R=AO, G=Roughness, B=Metallic).

    Formato Unity Mask Map (RGBA):
        R = Metallic
        G = Ambient Occlusion (mezcla ORM AO * AO geometrico si existe y no se fusiono ya)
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


def generate_pbr_contact_sheet(
    albedo_path: str | Path,
    normal_path: str | Path,
    orm_path: str | Path,
    output_path: str | Path,
    tile_size: int = 512,
) -> Path:
    """Crea una hoja de inspeccion 2x2: Albedo | Normal | AO | Roughness."""
    albedo = Image.open(albedo_path).convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
    normal = Image.open(normal_path).convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
    orm = Image.open(orm_path).convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
    orm_r, orm_g, _ = orm.split()
    ao_rgb = Image.merge("RGB", (orm_r, orm_r, orm_r))
    rough_rgb = Image.merge("RGB", (orm_g, orm_g, orm_g))

    sheet = Image.new("RGB", (tile_size * 2, tile_size * 2), (18, 20, 24))
    tiles = [
        (albedo, 0, 0, "ALBEDO"),
        (normal, tile_size, 0, "NORMAL (TANGENT)"),
        (ao_rgb, 0, tile_size, "AMBIENT OCCLUSION"),
        (rough_rgb, tile_size, tile_size, "ROUGHNESS"),
    ]
    draw = ImageDraw.Draw(sheet)
    for img_tile, x, y, label in tiles:
        sheet.paste(img_tile, (x, y))
        draw.rectangle([x + 8, y + 8, x + 170, y + 30], fill=(15, 17, 22))
        draw.text((x + 14, y + 13), label, fill=(235, 238, 245))

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest)
    return dest
