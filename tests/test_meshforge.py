"""Tests unitarios rapidos de MeshForge (sin GPU ni Blender)."""

from pathlib import Path
import numpy as np
from PIL import Image

from meshforge.batch import compute_cache_key, render_batch_gallery_html
from meshforge.cli import build_parser
from meshforge.comfy_launcher import TrellisF2Config, build_trellis_workflow
from meshforge.pipeline import write_unity_manifest
from meshforge.presets import PRESETS
from meshforge.qa import evaluate_asset_quality, evaluate_normal_map, evaluate_uv_fill
from meshforge.textures import (
    delight_albedo,
    export_grayscale_ao,
    generate_pbr_contact_sheet,
    merge_geo_ao_into_orm,
    pack_unity_mask_map,
    resize_normal_map_unit,
    sanitize_normal_map,
)


def test_presets_have_valid_budgets():
    assert "unity_architecture" in PRESETS
    assert "mobile_vr" in PRESETS
    for preset in PRESETS.values():
        assert preset.target_faces >= 1000
        assert preset.texture_size in (512, 1024, 2048, 4096)
        assert preset.normal_space in ("opengl", "directx")


def test_cli_defaults_and_safety_flags():
    parser = build_parser()
    args = parser.parse_args(["refine", "dummy.glb"])
    assert args.runner == "ssh"
    assert args.ssh_host == "100.83.223.92"
    assert args.preset == "unity_architecture"
    assert args.force_tower is False
    assert args.keep_remote is False
    assert args.delight == 0.0

    b_args = parser.parse_args(["batch", "carpeta_3d"])
    assert b_args.command == "batch"
    assert b_args.no_cache is False

    s_args = parser.parse_args(["tower-status"])
    assert s_args.command == "tower-status"


def test_pack_unity_mask_map(tmp_path: Path):
    orm_arr = np.zeros((4, 4, 3), dtype=np.uint8)
    orm_arr[:, :, 0] = 204
    orm_arr[:, :, 1] = 64
    orm_arr[:, :, 2] = 128
    orm_path = tmp_path / "orm.png"
    Image.fromarray(orm_arr, mode="RGB").save(orm_path)

    ao_geo_arr = np.full((4, 4), 128, dtype=np.uint8)
    ao_geo_path = tmp_path / "ao_geo.png"
    Image.fromarray(ao_geo_arr, mode="L").save(ao_geo_path)

    out_path = tmp_path / "mask.png"
    pack_unity_mask_map(orm_path, out_path, ao_geo_path)

    mask = np.asarray(Image.open(out_path))
    assert mask.shape == (4, 4, 4)
    assert abs(int(mask[0, 0, 0]) - 128) <= 1
    assert abs(int(mask[0, 0, 1]) - 102) <= 2
    assert int(mask[0, 0, 2]) == 0
    assert abs(int(mask[0, 0, 3]) - 191) <= 1


def test_delight_and_ao_merge_and_normal_resize(tmp_path: Path):
    # Albedo sintetico con gradiente sombra izquierda -> luz derecha + borde negro UV
    albedo = np.zeros((64, 64, 3), dtype=np.uint8)
    for x in range(8, 56):
        val = int(60 + (x - 8) * 3.2)
        albedo[8:56, x, :] = (val, int(val * 0.9), int(val * 0.75))
    alb_path = tmp_path / "albedo.png"
    Image.fromarray(albedo, mode="RGB").save(alb_path)

    out_alb = tmp_path / "albedo_delit.png"
    delight_albedo(alb_path, out_alb, strength=0.6)
    res = np.asarray(Image.open(out_alb))
    # El borde negro fuera de UV debe seguir negro
    assert int(res[0, 0].sum()) == 0
    # La varianza izquierda-derecha de sombra debe haberse reducido
    before_diff = abs(float(albedo[32, 48, 0]) - float(albedo[32, 12, 0]))
    after_diff = abs(float(res[32, 48, 0]) - float(res[32, 12, 0]))
    assert after_diff < before_diff

    # Fusion AO en ORM
    orm = np.full((32, 32, 3), (255, 180, 50), dtype=np.uint8)
    ao_geo = np.full((16, 16), 128, dtype=np.uint8)
    orm_p = tmp_path / "orm.png"
    ao_p = tmp_path / "ao.png"
    Image.fromarray(orm, mode="RGB").save(orm_p)
    Image.fromarray(ao_geo, mode="L").save(ao_p)
    merged_p = merge_geo_ao_into_orm(orm_p, ao_p, tmp_path / "orm_merged.png", geo_weight=0.5)
    merged = np.asarray(Image.open(merged_p))
    assert 180 <= int(merged[0, 0, 0]) <= 200  # 1.0 * (0.5 + 0.5*0.5) = 0.75 -> ~191
    assert int(merged[0, 0, 1]) == 180
    assert int(merged[0, 0, 2]) == 50

    # Normal Map resize con renormalizacion unitaria
    norm = np.zeros((64, 64, 3), dtype=np.uint8)
    norm[:, :, 0] = 160
    norm[:, :, 1] = 140
    norm[:, :, 2] = 245
    norm_p = tmp_path / "normal.png"
    Image.fromarray(norm, mode="RGB").save(norm_p)
    resized_p = resize_normal_map_unit(norm_p, 32, tmp_path / "normal_32.png")
    nm_stats = evaluate_normal_map(resized_p)
    assert nm_stats["positive_z_pct"] == 100.0
    assert nm_stats["unit_valid_pct"] == 100.0

    # Contact Sheet 2x2
    sheet_p = generate_pbr_contact_sheet(alb_path, norm_p, merged_p, tmp_path / "sheet.png", tile_size=64)
    assert Image.open(sheet_p).size == (128, 128)


def test_quality_gate_and_unity_manifest_and_batch_gallery(tmp_path: Path):
    # Crear mapas sinteticos limpios
    alb = np.full((64, 64, 3), (140, 120, 95), dtype=np.uint8)
    alb_p = tmp_path / "textures" / "torre_albedo.png"
    alb_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(alb, mode="RGB").save(alb_p)

    # Normal map con micro-relieve valido (Z+)
    rng = np.random.default_rng(42)
    xy = rng.normal(0.0, 0.12, size=(64, 64, 2)).astype(np.float32)
    z = np.sqrt(np.clip(1.0 - np.sum(xy**2, axis=-1, keepdims=True), 0.1, 1.0))
    vecs = np.concatenate([xy, z], axis=-1)
    norm_u8 = np.clip(np.round((vecs * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    norm_p = tmp_path / "textures" / "torre_normal.png"
    Image.fromarray(norm_u8, mode="RGB").save(norm_p)

    report = {
        "stem": "torre",
        "status": "ok",
        "highpoly": {"tris": 1_500_000},
        "lowpoly": {"tris": 25_000},
        "reduction_pct": 98.33,
        "uv_channels": ["UVMap", "UVMap_Lightmap"],
        "surface_deviation": {"mean_pct_diag": 0.08, "p99_pct_diag": 0.45},
        "textures": {"albedo": str(alb_p), "normal": str(norm_p), "orm": "", "unity_mask_map": ""},
        "exports": {
            "fbx_lod0": str(tmp_path / "torre_unity_LOD0.fbx"),
            "lods": [{"lod": 1, "fbx": str(tmp_path / "torre_unity_LOD1.fbx")}],
            "collider_fbx": str(tmp_path / "torre_collider.fbx"),
        },
        "file_size": {"input_mb": 87.0, "output_glb_mb": 6.5},
    }

    assert evaluate_uv_fill(alb_p) == 100.0
    qa = evaluate_asset_quality(report, target_faces=25_000)
    assert qa["score"] == 100
    assert qa["grade"] == "S"
    assert qa["passed"] is True

    manifest_p = write_unity_manifest(tmp_path, "torre", report)
    assert manifest_p.exists()
    assert "torre_collider.fbx" in manifest_p.read_text(encoding="utf-8")

    report["qa"] = qa
    gallery_p = render_batch_gallery_html([report], tmp_path / "batch_report.html")
    assert gallery_p.exists()
    assert "S · 100/100" in gallery_p.read_text(encoding="utf-8")

    k1 = compute_cache_key(alb_p, "unity_architecture", 25000, 4096, 0.25)
    k2 = compute_cache_key(alb_p, "unity_architecture", 25000, 4096, 0.0)
    assert k1 != k2


def test_build_trellis_workflow_with_qem_edge_weights():
    tpl = Path(__file__).resolve().parents[1] / "workflows" / "trellis2_una_imagen_api.json"
    assert tpl.exists(), "Falta la plantilla workflows/trellis2_una_imagen_api.json"

    cfg = TrellisF2Config(
        model="trellis",
        weights="bf16",
        highpoly_faces=1_500_000,
        decimate_mode="qem",
        line_quadric_weight=2.5,
        feature_edge_quadric_weight=5.0,
        diffusion_device="gpu:1",
    )
    flow = build_trellis_workflow(tpl, "torre.png", "3d/test", cfg)
    assert "322" in flow and "md318" in flow
    assert flow["186"]["inputs"]["placement_mode"] == "qem"
    assert "246" not in flow


def test_blender_worker_sin_cortes_con_paso_en_colecciones_bpy():
    """Blender 5.3: `mesh.vertices[::paso]` da TypeError (bpy_prop_collection no admite pasos). Visto en la torre el 20-nov."""
    import re
    fuente = (Path(__file__).resolve().parents[1] / "src" / "meshforge" / "blender_worker.py").read_text(encoding="utf-8")
    assert not re.search(r"\.(vertices|polygons|edges|loops|faces)\[[^\]]*::", fuente)


def test_preset_fulgor_edificio_cumple_especificacion(tmp_path: Path):
    assert "fulgor_edificio" in PRESETS
    p = PRESETS["fulgor_edificio"]
    assert p.target_faces == 12_000
    assert p.presupuesto_defecto == "auto"
    assert p.texture_size == 2048
    assert p.generate_lods == (1.0, 0.5)
    assert p.create_lightmap_uv2 is False
    assert p.generate_collider is False

    # QA no debe penalizar la ausencia intencionada de UV2 ni de colisionador
    alb_p = tmp_path / "textures" / "torre_albedo.png"
    alb_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((64, 64, 3), (150, 130, 110), dtype=np.uint8), mode="RGB").save(alb_p)
    rng = np.random.default_rng(7)
    xy = rng.normal(0.0, 0.12, size=(64, 64, 2)).astype(np.float32)
    z = np.sqrt(np.clip(1.0 - np.sum(xy**2, axis=-1, keepdims=True), 0.1, 1.0))
    vecs = np.concatenate([xy, z], axis=-1)
    norm_u8 = np.clip(np.round((vecs * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    norm_p = tmp_path / "textures" / "torre_normal.png"
    Image.fromarray(norm_u8, mode="RGB").save(norm_p)

    report = {
        "stem": "torre",
        "highpoly": {"tris": 698_000},
        "lowpoly": {"tris": 11_800},
        "uv_channels": ["UVMap"],
        "surface_deviation": {"mean_pct_diag": 0.09, "p99_pct_diag": 0.40},
        "textures": {"albedo": str(alb_p), "normal": str(norm_p)},
        "exports": {"fbx_lod0": "torre_unity_LOD0.fbx", "lods": [{"lod": 1, "tris": 5_900}], "collider_fbx": None},
    }
    qa = evaluate_asset_quality(report, target_faces=p.target_faces, expect_uv2=p.create_lightmap_uv2, expect_collider=p.generate_collider)
    assert qa["score"] == 100
    assert not any("UV2" in w or "Collider" in w for w in qa["warnings"])


def test_sanitize_normal_map_corrige_fondo_negro_e_invertidos(tmp_path: Path):
    # Simula un mapa con 8% fondo negro (sin impacto) y 5% vectores Z invertidos (cara trasera)
    arr = np.full((100, 100, 3), (128, 128, 255), dtype=np.uint8)
    arr[:8, :, :] = (0, 0, 0)          # sin impacto -> (-1, -1, -1)
    arr[8:13, :, :] = (160, 140, 40)   # Z negativo -> cara trasera
    norm_p = tmp_path / "normal_roto.png"
    Image.fromarray(arr, mode="RGB").save(norm_p)

    before = evaluate_normal_map(norm_p)
    assert before["positive_z_pct"] < 90.0
    assert before["unit_valid_pct"] < 95.0

    diag = sanitize_normal_map(norm_p)
    after = evaluate_normal_map(norm_p)
    assert diag["raw_positive_z_pct"] < 90.0
    assert diag["unhit_pct"] >= 7.5
    assert diag["flipped_pct"] >= 4.5
    assert after["positive_z_pct"] > 99.0
    assert after["unit_valid_pct"] > 99.0


def test_export_grayscale_ao_es_un_canal_y_en_manifiesto(tmp_path: Path):
    orm = np.zeros((32, 32, 3), dtype=np.uint8)
    orm[:, :, 0] = 210  # R = AO
    orm[:, :, 1] = 150  # G = Roughness
    orm[:, :, 2] = 0    # B = Metallic
    orm_p = tmp_path / "textures" / "casa_orm.png"
    orm_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(orm, mode="RGB").save(orm_p)

    ao_p = tmp_path / "textures" / "casa_ao.png"
    export_grayscale_ao(orm_p, ao_p, target_size=(64, 64))
    ao_img = Image.open(ao_p)
    assert ao_img.mode == "L"
    assert ao_img.size == (64, 64)
    assert int(np.asarray(ao_img)[0, 0]) == 210

    report = {
        "textures": {"albedo": str(tmp_path / "textures" / "casa_albedo.png"), "normal": "", "ao": str(ao_p), "orm": str(orm_p)},
        "exports": {"fbx_lod0": str(tmp_path / "casa_unity_LOD0.fbx"), "lods": [], "collider_fbx": None},
    }
    manifest_p = write_unity_manifest(tmp_path, "casa", report)
    manifest_txt = manifest_p.read_text(encoding="utf-8")
    assert '"ao": "textures/casa_ao.png"' in manifest_txt


def test_normalize_transform_no_gira_el_modelo():
    """Fulgor decide hacia donde mira la puerta antes de llamar a MeshForge: normalize_transform nunca debe rotar."""
    import ast
    fuente = (Path(__file__).resolve().parents[1] / "src" / "meshforge" / "blender_worker.py").read_text(encoding="utf-8")
    tree = ast.parse(fuente)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "normalize_transform")
    fn_src = ast.get_source_segment(fuente, fn) or ""

    # Nunca asignar rotacion ni aplicar rotation=True
    assert "rotation=True" not in fn_src
    assert "rotation_euler =" not in fn_src
    assert "rotation_quaternion =" not in fn_src
    assert "rotation_axis_angle =" not in fn_src
    assert "transform_apply(location=True, rotation=False, scale=False)" in fn_src
    assert "transform_apply(location=False, rotation=False, scale=True)" in fn_src


def test_qa_suspende_por_desviacion_alta_o_relleno_color_excesivo(tmp_path: Path):
    alb_p = tmp_path / "textures" / "casa_albedo.png"
    alb_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((64, 64, 3), (150, 130, 110), dtype=np.uint8), mode="RGB").save(alb_p)

    rng = np.random.default_rng(11)
    xy = rng.normal(0.0, 0.12, size=(64, 64, 2)).astype(np.float32)
    z = np.sqrt(np.clip(1.0 - np.sum(xy**2, axis=-1, keepdims=True), 0.1, 1.0))
    vecs = np.concatenate([xy, z], axis=-1)
    norm_u8 = np.clip(np.round((vecs * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    norm_p = tmp_path / "textures" / "casa_normal.png"
    Image.fromarray(norm_u8, mode="RGB").save(norm_p)

    base_report = {
        "stem": "casa",
        "highpoly": {"tris": 700_000},
        "lowpoly": {"tris": 11_968},
        "uv_channels": ["UVMap"],
        "surface_deviation": {"mean_pct_diag": 0.05, "p99_pct_diag": 0.20, "high_to_low_p99_pct_diag": 0.86},
        "albedo_inpaint": {"filled_pixels": 2969, "filled_pct": 0.0708, "iterations": 8},
        "textures": {"albedo": str(alb_p), "normal": str(norm_p)},
        "exports": {"fbx_lod0": "casa_LOD0.fbx", "lods": [{"lod": 1, "tris": 5980}], "collider_fbx": None},
    }

    # Caso sano (como la torre): p99=0.86 % y relleno=0.07 % -> aprueba con 100
    qa_ok = evaluate_asset_quality(base_report, target_faces=12_000, expect_uv2=False, expect_collider=False)
    assert qa_ok["score"] == 100
    assert qa_ok["passed"] is True

    # Caso 1: desviacion High->Low p99 > 1.0 % -> suspende (< 60) con aviso
    rep_p99 = {
        **base_report,
        "surface_deviation": {"mean_pct_diag": 0.05, "p99_pct_diag": 0.20, "high_to_low_p99_pct_diag": 1.60},
    }
    qa_p99 = evaluate_asset_quality(rep_p99, target_faces=12_000, expect_uv2=False, expect_collider=False)
    assert qa_p99["score"] < 60
    assert qa_p99["passed"] is False
    assert any("High->Low p99" in w for w in qa_p99["warnings"])

    # Caso 2: relleno de color > 2.0 % -> suspende (< 60) con aviso
    rep_fill = {
        **base_report,
        "albedo_inpaint": {"filled_pixels": 608000, "filled_pct": 14.5, "iterations": 40},
    }
    qa_fill = evaluate_asset_quality(rep_fill, target_faces=12_000, expect_uv2=False, expect_collider=False)
    assert qa_fill["score"] < 60
    assert qa_fill["passed"] is False
    assert any("Relleno de color excesivo" in w for w in qa_fill["warnings"])
