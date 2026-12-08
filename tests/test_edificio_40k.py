"""Tests del preset fulgor_edificio_40k (sin GPU, ComfyUI ni Blender)."""

from pathlib import Path
import json
import re

import numpy as np
from PIL import Image
import pytest

from meshforge import edificio_40k as e40
from meshforge.cli import build_parser
from meshforge.comfy_launcher import TrellisF2Config, build_trellis_workflow, config_edificio_40k
from meshforge.pipeline import refine_asset
from meshforge.presets import PRESETS

RAIZ = Path(__file__).resolve().parents[1]
TPL = RAIZ / "workflows" / "trellis2_una_imagen_api.json"
WORKER = RAIZ / "src" / "meshforge" / "blender_edificio_40k.py"


def test_preset_fulgor_edificio_40k():
    p = PRESETS["fulgor_edificio_40k"]
    assert p.target_faces == 40_000
    assert p.retopo_mode == "meshopt_edificio"
    assert p.texture_size == 4096
    assert p.presupuesto_defecto == "fijo"
    assert p.generate_lods == (1.0,)
    assert not p.create_lightmap_uv2 and not p.generate_collider
    # el preset viejo sigue igual
    assert PRESETS["fulgor_edificio"].target_faces == 12_000


def test_grafo_edificio_igual_que_el_control_de_la_vivienda():
    """Valores del grafo «control» de lanzar_hi3d.py que dio SM_ViviendaSencilla (23 nov 2026)."""
    flow = build_trellis_workflow(TPL, "ed_vivienda_sencilla.png", "3d/prueba", config_edificio_40k())
    entrada = lambda n: flow[n]["inputs"]
    assert entrada("122")["image"] == "ed_vivienda_sencilla.png"
    assert entrada("316")["value"] is True
    assert entrada("40")["unet_name"] == "trellis_2_int8_convrot.safetensors"
    assert entrada("3")["steps"] == 28 and entrada("3")["seed"] == 56
    assert entrada("18")["steps"] == 20
    assert entrada("23")["steps"] == 20
    assert entrada("12")["steps"] == 24
    assert entrada("94")["target_resolution"] == "1536"
    r = entrada("241")
    assert (r["resolution"], r["sign_mode"], r["sign_mode.qef"], r["smooth_iters"]) == (1024, "udf", True, 0)
    assert "sign_mode.fill" not in r
    assert entrada("186")["target_face_count"] == 700_000 and entrada("186")["placement_mode"] == "midpoint"
    assert entrada("147")["reference_mesh"] == ["92", 0]
    assert entrada("288")["value"] == 4096
    assert entrada("224")["resolution"] == 4096
    assert entrada("233")["resolution"] == 2048
    assert entrada("196")["padding"] == 8
    assert "md318" not in flow  # una sola GPU (perfil H3)
    assert all(d["class_type"] != "SelectModelDevice" for d in flow.values())


def test_config_por_defecto_no_cambia_los_horneados_de_la_plantilla():
    flow = build_trellis_workflow(TPL, "x.png", "3d/x", TrellisF2Config())
    assert flow["196"]["inputs"]["padding"] == 1
    assert flow["224"]["inputs"]["resolution"] == 2048
    assert flow["233"]["inputs"]["resolution"] == 1024


def test_plantilla_sin_remallado_solido_suavizado():
    raw = json.loads(TPL.read_text(encoding="utf-8"))
    r = raw.get("prompt", raw)["241"]["inputs"]
    assert r["sign_mode"] == "udf" and r["smooth_iters"] == 0 and r["resolution"] == 1024


@pytest.mark.parametrize("valor,esperado", [
    ("-Y", "-Y"), ("+x", "+X"), ("menosY", "-Y"), ("masX", "+X"), ("masy", "+Y"), ("-X", "-X"), ("X", "+X"),
])
def test_normalizar_puerta(valor, esperado):
    assert e40.normalizar_puerta(valor) == esperado


@pytest.mark.parametrize("valor", [None, "", "Z", "arriba", "+Z"])
def test_normalizar_puerta_rechaza(valor):
    with pytest.raises(ValueError):
        e40.normalizar_puerta(valor)


def test_nombre_fulgor():
    assert e40.nombre_fulgor("ed_vivienda_sencilla") == "ViviendaSencilla"
    assert e40.nombre_fulgor("torre-del-homenaje") == "TorreDelHomenaje"
    assert e40.nombre_fulgor("Molino") == "Molino"
    assert e40.nombre_fulgor("___") == "Edificio"


def test_config_blender_del_metodo(tmp_path: Path):
    cfg = e40.config_blender("juego", tmp_path, "ViviendaSencilla", e40.MetodoEdificio40k(), glb=tmp_path / "a.glb", puerta="-Y")
    assert cfg["tris"] == 100_000 and cfg["suavizado"] == 2 and cfg["voxel"] == 0.004
    assert cfg["tex"] == 4096 and cfg["tex_normales"] == 4096
    assert cfg["tris_final"] == 40_000 and cfg["se"] == 0.05
    assert cfg["weighted"] is True and cfg["peso_weighted"] == 50
    assert cfg["glb"] == str(tmp_path / "a.glb") and cfg["puerta"] == "-Y"
    json.dumps(cfg)  # el worker lo lee como JSON


def test_worker_reduce_con_meshoptimizer_sin_decimate():
    fuente = WORKER.read_text(encoding="utf-8")
    reducir = fuente[fuente.index('if MODE == "reducir":'):fuente.index("# vistas / juego")]
    assert '"-noq", "-kn", "-kv", "-si"' in reducir and '"-se"' in reducir
    assert "DECIMATE" not in reducir
    assert '"WEIGHTED_NORMAL"' in reducir and "keep_sharp = True" in reducir
    for bloque in (reducir, fuente[fuente.index("# ---------- 5. exportar"):]):
        assert 'axis_forward="-Z", axis_up="Y"' in bloque and 'mesh_smooth_type="FACE"' in bloque
    # sin cortes con paso en colecciones de bpy (Blender 5.3)
    assert not re.search(r"\.(vertices|polygons|edges|loops|faces)\[[^\]]*::", fuente)
    # giro de la puerta igual que en edificio_trellis_a_fbx.py
    assert 'PUERTAS = {"-Y": 0.0, "+Y": 180.0, "+X": -90.0, "-X": 90.0}' in fuente


def test_cli_edificio_y_refine_con_puerta():
    parser = build_parser()
    a = parser.parse_args(["edificio", "ed_vivienda_sencilla.png", "--puerta=-Y"])
    assert a.command == "edificio" and a.puerta == "-Y" and a.continuar is None
    b = parser.parse_args(["edificio", "--continuar", "salida", "--puerta", "masX"])
    assert b.entrada is None and b.continuar == "salida"
    c = parser.parse_args(["refine", "x.png", "--preset", "fulgor_edificio_40k", "--runner", "local", "--puerta=+Y"])
    assert c.preset == "fulgor_edificio_40k" and c.puerta == "+Y"


def test_refine_40k_solo_en_local(tmp_path: Path):
    with pytest.raises(ValueError, match="runner local"):
        refine_asset(tmp_path / "x.png", tmp_path / "out", preset_name="fulgor_edificio_40k", runner="ssh")


def test_refine_40k_delega_en_edificio(monkeypatch, tmp_path: Path):
    llamadas = []
    monkeypatch.setattr(e40, "generar_edificio_40k", lambda *a, **k: llamadas.append((a, k)) or {"fase": "elegir_puerta"})
    r = refine_asset(tmp_path / "x.png", tmp_path / "out", preset_name="fulgor_edificio_40k", runner="local", puerta="masX")
    assert r == {"fase": "elegir_puerta"} and llamadas[0][1]["puerta"] == "masX"


def test_terminar_sin_vistas_falla(tmp_path: Path):
    with pytest.raises(RuntimeError, match="vistas"):
        e40.terminar_edificio(tmp_path, "-Y")


def test_reutiliza_las_vistas_hechas(monkeypatch, tmp_path: Path):
    img = tmp_path / "ed_casa.png"
    Image.new("RGB", (8, 8)).save(img)
    alta = tmp_path / "alta.glb"
    alta.write_bytes(b"glb")
    out = tmp_path / "out"
    out.mkdir()
    (out / e40.ESTADO).write_text(json.dumps({"fuente": str(img.resolve()), "glb_alta": str(alta), "vistas": {"-Y": "a.png"}}),
                                  encoding="utf-8")
    hechos = []
    monkeypatch.setattr(e40, "preparar_vistas", lambda *a, **k: hechos.append("vistas") or {})
    monkeypatch.setattr(e40, "terminar_edificio", lambda out_dir, puerta, **k: hechos.append(("terminar", puerta)) or {})
    e40.generar_edificio_40k(img, out, puerta="menosX")
    assert hechos == [("terminar", "-X")]
    # otra entrada: vuelve a generar y, sin puerta, se para en las vistas
    hechos.clear()
    otra = tmp_path / "ed_otra.png"
    Image.new("RGB", (8, 8)).save(otra)
    e40.generar_edificio_40k(otra, out)
    assert hechos == ["vistas"]


def test_componer_comparativa(tmp_path: Path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.fromarray(np.full((64, 64, 3), 200, np.uint8)).save(a)
    Image.fromarray(np.full((32, 40, 3), 90, np.uint8)).save(b)
    dest = e40.componer_comparativa([("alta", a), ("40k", b)], tmp_path / "c.png", alto=64)
    im = Image.open(dest)
    assert im.size == (64 + 80, 64 + 34)


def test_medir_normal_map_neutro_y_invertido(tmp_path: Path):
    bueno = tmp_path / "normal_ok.png"
    # Fondo tangente neutro (0.5, 0.5, 1.0) -> (128, 128, 255)
    Image.fromarray(np.full((16, 16, 3), [128, 128, 255], np.uint8)).save(bueno)
    m = e40.medir_normal_map(bueno)
    assert m["normal_z_pos_pct"] == 100.0
    assert m["normal_unit_pct"] == 100.0
    assert m["normal_resolucion"] == [16, 16]

    malo = tmp_path / "normal_bad.png"
    Image.fromarray(np.full((8, 8, 3), [128, 128, 0], np.uint8)).save(malo)
    m2 = e40.medir_normal_map(malo)
    assert m2["normal_z_pos_pct"] == 0.0


def test_cli_edificio_ao_y_runner_ssh(tmp_path: Path):
    parser = build_parser()
    a = parser.parse_args(["edificio", "ed_casa.png", "--ao", "--runner", "ssh", "--puerta=-Y"])
    assert a.ao is True and a.runner == "ssh" and a.puerta == "-Y"
    cfg = e40.config_blender("juego", tmp_path, "Casa", e40.MetodoEdificio40k(exportar_ao=True))
    assert cfg["exportar_ao"] is True
