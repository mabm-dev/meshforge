"""Quality Gate automatico (Score 0-100) para validar assets Game-Ready de MeshForge."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image


def evaluate_uv_fill(albedo_path: str | Path) -> float:
    """Devuelve el porcentaje (0-100) de pixeles utiles en el atlas UV."""
    img = np.asarray(Image.open(albedo_path).convert("RGB"))
    used = img.sum(axis=-1) > 8
    return round(float(100.0 * used.mean()), 2)


def evaluate_normal_map(normal_path: str | Path) -> dict:
    """Valida integridad de vectores en el Normal Map (espacio tangente)."""
    arr = (np.asarray(Image.open(normal_path).convert("RGB"), dtype=np.float32) / 255.0) * 2.0 - 1.0
    lengths = np.linalg.norm(arr, axis=-1)
    # Z positivo es obligatorio en tangent-space valido; Z <= 0 indica rayos invertidos o fallo
    positive_z_pct = float(100.0 * (arr[:, :, 2] > 0.05).mean())
    unit_valid_pct = float(100.0 * ((lengths >= 0.85) & (lengths <= 1.15)).mean())
    # Varianza espacial: un mapa totalmente plano indica que el bake no proyecto detalle
    detail_std = float(np.std(arr[:, :, :2]))
    return {
        "positive_z_pct": round(positive_z_pct, 2),
        "unit_valid_pct": round(unit_valid_pct, 2),
        "detail_std": round(detail_std, 4),
    }


def evaluate_asset_quality(
    report: dict,
    target_faces: int,
    expect_uv2: bool = True,
    expect_collider: bool = True,
) -> dict:
    """Calcula puntuacion objetiva 0-100, grado (S/A/B/C/F) y alertas tecnicas."""
    score = 100.0
    critical_fail = False
    warnings: list[str] = []
    checks: dict[str, object] = {}

    # 1. Presupuesto de triangulos
    low_tris = int(report.get("lowpoly", {}).get("tris", 0))
    ratio_budget = low_tris / max(1, target_faces)
    checks["tri_budget_ratio"] = round(ratio_budget, 3)
    if ratio_budget > 1.15:
        penalty = min(20.0, (ratio_budget - 1.0) * 35.0)
        score -= penalty
        warnings.append(f"Triangulos ({low_tris:,}) por encima del objetivo ({target_faces:,}).")
    elif low_tris == 0:
        score -= 50.0
        warnings.append("La malla de salida tiene 0 triangulos.")

    # 2. Fidelidad geometrica real (desviacion BVH High-Poly <-> Low-Poly)
    dev = report.get("surface_deviation")
    if isinstance(dev, dict):
        mean_pct = float(dev.get("mean_pct_diag", 0.0))
        p99_pct = float(dev.get("p99_pct_diag", 0.0))
        checks["surface_mean_err_pct"] = mean_pct
        checks["surface_p99_err_pct"] = p99_pct
        if mean_pct > 0.35:
            score -= min(20.0, (mean_pct - 0.35) * 40.0)
            warnings.append(f"Desviacion media de silueta alta ({mean_pct:.2f}% de diagonal).")
        if p99_pct > 1.8:
            score -= min(15.0, (p99_pct - 1.8) * 10.0)
            warnings.append(f"Picos de desviacion (p99={p99_pct:.2f}%): revisar almenas o salientes finos.")
        # Direccion High -> Low (si el worker la midio): salientes o piezas que el Low-Poly ha perdido.
        if "high_to_low_p99_pct_diag" in dev:
            perdido_p99 = float(dev["high_to_low_p99_pct_diag"])
            checks["surface_lost_p99_pct"] = perdido_p99
            if perdido_p99 > 1.0:
                critical_fail = True
                score -= min(45.0, 25.0 + (perdido_p99 - 1.0) * 20.0)
                warnings.append(
                    f"El Low-Poly ha perdido partes del original (High->Low p99={perdido_p99:.2f}% > 1.0% de diagonal)."
                )

    # 2.5. Relleno de pixeles sin impacto en el color (Albedo inpaint): > 2 % delata agujeros o desgarros.
    albedo_inpaint = report.get("albedo_inpaint")
    if isinstance(albedo_inpaint, dict) and "filled_pct" in albedo_inpaint:
        filled_pct = float(albedo_inpaint.get("filled_pct", 0.0))
        checks["albedo_inpaint_filled_pct"] = filled_pct
        if filled_pct > 2.0:
            critical_fail = True
            score -= min(45.0, 25.0 + (filled_pct - 2.0) * 2.5)
            warnings.append(
                f"Relleno de color excesivo ({filled_pct:.2f}% de pixeles sin impacto > 2.0%): posible malla rota o agujereada."
            )

    # 3. Cobertura util del atlas UV
    albedo_p = report.get("textures", {}).get("albedo")
    if albedo_p and Path(albedo_p).exists():
        uv_fill = evaluate_uv_fill(albedo_p)
        checks["uv_fill_pct"] = uv_fill
        if uv_fill < 55.0:
            score -= min(20.0, (55.0 - uv_fill) * 0.6)
            warnings.append(f"Cobertura UV baja ({uv_fill:.1f}%): demasiadas islas pequenas o margenes grandes.")

    # 4. Integridad del Normal Map
    normal_p = report.get("textures", {}).get("normal")
    if normal_p and Path(normal_p).exists():
        nm = evaluate_normal_map(normal_p)
        checks["normal_map"] = nm
        if nm["positive_z_pct"] < 97.0:
            score -= min(20.0, (97.0 - nm["positive_z_pct"]) * 2.0)
            warnings.append(f"Normal Map con vectores invertidos (Z+ solo {nm['positive_z_pct']:.1f}%).")
        if nm["detail_std"] < 0.015:
            score -= 10.0
            warnings.append("Normal Map casi plano: comprobar distancia de raycast / cage_extrusion.")

    # 5. Verificacion de extras Game-Ready (UV2 Lightmap + Collider, solo si el preset los pide)
    if expect_uv2 and report.get("uv_channels") and len(report["uv_channels"]) < 2:
        score -= 5.0
        warnings.append("Falta canal UV2 para Lightmaps.")
    if expect_collider and not report.get("exports", {}).get("collider_fbx"):
        score -= 5.0
        warnings.append("No se genero colisionador ligero (_collider.fbx).")

    if critical_fail:
        score = min(score, 55.0)
    final_score = max(0, min(100, int(round(score))))
    grade = "S" if final_score >= 95 else "A" if final_score >= 85 else "B" if final_score >= 72 else "C" if final_score >= 55 else "F"
    return {
        "score": final_score,
        "grade": grade,
        "passed": (not critical_fail) and final_score >= 80,
        "warnings": warnings,
        "checks": checks,
    }
