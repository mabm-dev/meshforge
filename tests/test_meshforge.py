"""Tests unitarios rapidos de MeshForge (sin GPU ni Blender)."""

from pathlib import Path
import json
import numpy as np
from PIL import Image

from meshforge.cli import build_parser
from meshforge.comfy_launcher import TrellisF2Config, build_trellis_workflow
from meshforge.presets import PRESETS
from meshforge.textures import pack_unity_mask_map


def test_presets_have_valid_budgets():
    assert "unity_architecture" in PRESETS
    assert "mobile_vr" in PRESETS
    for preset in PRESETS.values():
        assert preset.target_faces >= 1000
        assert preset.texture_size in (512, 1024, 2048, 4096)
        assert preset.normal_space in ("opengl", "directx")


def test_cli_defaults_to_ssh_tower_runner():
    parser = build_parser()
    args = parser.parse_args(["refine", "dummy.glb"])
    assert args.runner == "ssh"
    assert args.ssh_host == "100.83.223.92"
    assert args.preset == "unity_architecture"


def test_pack_unity_mask_map(tmp_path: Path):
    # ORM glTF: R=AO(0.8), G=Roughness(0.25 -> Smoothness=0.75), B=Metallic(0.5)
    orm_arr = np.zeros((4, 4, 3), dtype=np.uint8)
    orm_arr[:, :, 0] = 204  # AO ~ 0.8
    orm_arr[:, :, 1] = 64   # Roughness ~ 0.25
    orm_arr[:, :, 2] = 128  # Metallic ~ 0.5
    orm_path = tmp_path / "orm.png"
    Image.fromarray(orm_arr, mode="RGB").save(orm_path)

    ao_geo_arr = np.full((4, 4), 128, dtype=np.uint8)  # 0.5
    ao_geo_path = tmp_path / "ao_geo.png"
    Image.fromarray(ao_geo_arr, mode="L").save(ao_geo_path)

    out_path = tmp_path / "mask.png"
    pack_unity_mask_map(orm_path, out_path, ao_geo_path)

    mask = np.asarray(Image.open(out_path))
    assert mask.shape == (4, 4, 4)
    assert abs(int(mask[0, 0, 0]) - 128) <= 1  # R = Metallic
    assert abs(int(mask[0, 0, 1]) - 102) <= 2  # G = AO (0.8 * 0.5 = 0.4 -> ~102)
    assert int(mask[0, 0, 2]) == 0             # B = Detail
    assert abs(int(mask[0, 0, 3]) - 191) <= 1  # A = Smoothness (1 - 0.25 = 0.75 -> ~191)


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

    assert "322" in flow
    assert "md318" in flow
    assert flow["md318"]["inputs"]["device"] == "gpu:1"
    assert flow["186"]["inputs"]["placement_mode"] == "qem"
    assert flow["186"]["inputs"]["line_quadric_weight"] == 2.5
    assert flow["186"]["inputs"]["feature_edge_quadric_weight"] == 5.0
    assert flow["40"]["inputs"]["unet_name"] == "trellis_2_bf16.safetensors"
    # Nodos de preview sin conectar a Save3DAdvanced deben haberse podado
    assert "246" not in flow
