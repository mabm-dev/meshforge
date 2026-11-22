"""Cliente modular para lanzar TRELLIS.2 (Receta F2) en el ComfyUI de la torre."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import secrets
import time

import httpx


DEFAULT_COMFY_URL = os.environ.get("MESHFORGE_COMFY_URL", "http://100.83.223.92:8188")


@dataclass
class TrellisF2Config:
    """Receta F2 validada en torre (5070 Ti + 5080, ComfyUI >= 0.42.5)."""

    comfy_url: str = DEFAULT_COMFY_URL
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
    decimate_mode: str = "midpoint"  # "midpoint" | "qem"
    line_quadric_weight: float = 0.0
    feature_edge_quadric_weight: float = 0.0
    texture_resolution: int = 4096
    texture_padding: int = 1  # UnwrapMesh (nodo 196)
    normal_bake_resolution: int = 2048  # BakeNormalMapFromMesh (nodo 224)
    ao_bake_resolution: int = 1024  # BakeAmbientOcclusion (nodo 233)
    diffusion_device: str = "gpu:1"
    seed: int = 56


def config_edificio_40k(comfy_url: str = DEFAULT_COMFY_URL, seed: int = 56) -> TrellisF2Config:
    """Generacion del preset `fulgor_edificio_40k` (metodo de edificios aprobado el 23 nov 2026).

    Es el grafo "control" de `lanzar_hi3d.py` que dio la Vivienda sencilla: textura a 24 pasos y forma a 1536 a 20,
    remallado 1024 `udf` + `qef` sin suavizado (el `solid` con 20 pasadas de la plantilla emborrona), DecimateMesh a
    700.000 `midpoint` (por debajo el decimado de ComfyUI rompe la malla) y color desde los voxeles con `reference_mesh`
    a 4096, relieve a 4096. Una sola GPU (perfil H3): sin `SelectModelDevice`.
    """
    return TrellisF2Config(
        comfy_url=comfy_url,
        model="trellis",
        weights="int8_convrot",
        target_resolution=1536,
        structure_steps=28,
        shape_steps=20,
        upsample_steps=20,
        texture_steps=24,
        remesh_resolution=1024,
        remesh_mode="udf",
        remesh_qef=True,
        remesh_smooth_iters=0,
        highpoly_faces=700_000,
        decimate_mode="midpoint",
        texture_resolution=4096,
        texture_padding=8,
        normal_bake_resolution=4096,
        ao_bake_resolution=2048,
        diffusion_device="none",
        seed=seed,
    )


def prune_workflow(workflow: dict) -> dict:
    """Deja solo los nodos conectados a Save3DAdvanced."""
    alive: set[str] = set()
    queue = [n for n, d in workflow.items() if d.get("class_type") == "Save3DAdvanced"]
    while queue:
        node = queue.pop()
        if node in alive or node not in workflow:
            continue
        alive.add(node)
        for val in workflow[node].get("inputs", {}).values():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                queue.append(val[0])
    return {n: d for n, d in workflow.items() if n in alive}


def build_trellis_workflow(
    template_path: Path,
    uploaded_image_name: str,
    prefix: str,
    cfg: TrellisF2Config,
) -> dict:
    """Construye el grafo API de ComfyUI para TRELLIS.2 / Pixal3D (Receta F2)."""
    raw = json.loads(template_path.read_text(encoding="utf-8"))
    flow = copy.deepcopy(raw.get("prompt", raw))

    flow["122"]["inputs"]["image"] = uploaded_image_name
    flow["316"]["inputs"]["value"] = cfg.model == "trellis"
    flow["40"]["inputs"]["unet_name"] = f"trellis_2_{cfg.weights}.safetensors"
    flow["319"]["inputs"]["unet_name"] = f"pixal3d_{cfg.weights}.safetensors"
    flow["94"]["inputs"]["target_resolution"] = str(cfg.target_resolution)
    flow["3"]["inputs"]["steps"] = cfg.structure_steps
    flow["3"]["inputs"]["seed"] = cfg.seed
    flow["18"]["inputs"]["steps"] = cfg.shape_steps
    flow["23"]["inputs"]["steps"] = cfg.upsample_steps
    flow["12"]["inputs"]["steps"] = cfg.texture_steps
    flow["119"]["inputs"]["resolution"] = "32"
    if cfg.model == "pixal":
        flow["56"]["inputs"]["image"] = ["122", 0]

    flow["288"]["inputs"]["value"] = cfg.texture_resolution
    flow["196"]["inputs"]["padding"] = cfg.texture_padding
    flow["224"]["inputs"]["resolution"] = cfg.normal_bake_resolution
    flow["233"]["inputs"]["resolution"] = cfg.ao_bake_resolution
    # el color se hornea desde los voxeles sobre la malla de forma completa, no sobre la decimada
    flow["147"]["inputs"]["reference_mesh"] = ["92", 0]
    remesh = flow["241"]["inputs"]
    for key in [k for k in remesh if k.startswith("sign_mode.")]:
        del remesh[key]
    remesh.update(
        {
            "resolution": cfg.remesh_resolution,
            "sign_mode": cfg.remesh_mode,
            "project_back": 0.0,
            "smooth_iters": cfg.remesh_smooth_iters,
            "sign_mode.qef": cfg.remesh_qef,
            "sign_mode.drop_inverted_components": False,
            "sign_mode.drop_enclosed_components": False,
        }
    )

    dec = flow["186"]["inputs"]
    dec["target_face_count"] = cfg.highpoly_faces
    dec["placement_mode"] = cfg.decimate_mode
    if cfg.decimate_mode == "qem":
        if cfg.line_quadric_weight > 0:
            dec["line_quadric_weight"] = cfg.line_quadric_weight
        if cfg.feature_edge_quadric_weight > 0:
            dec["feature_edge_quadric_weight"] = cfg.feature_edge_quadric_weight

    flow["322"]["inputs"]["filename_prefix"] = prefix

    if cfg.diffusion_device and cfg.diffusion_device != "none":
        flow["md318"] = {
            "class_type": "SelectModelDevice",
            "inputs": {"model": ["318", 0], "device": cfg.diffusion_device},
        }
        for node_id, node_data in flow.items():
            if node_id == "md318":
                continue
            for inp_key, inp_val in node_data.get("inputs", {}).items():
                if inp_val == ["318", 0]:
                    node_data["inputs"][inp_key] = ["md318", 0]

    return prune_workflow(flow)


def upload_image(comfy_url: str, image_path: Path) -> str:
    with image_path.open("rb") as fh:
        files = {"image": (image_path.name, fh, "application/octet-stream")}
        resp = httpx.post(f"{comfy_url.rstrip('/')}/upload/image", files=files, data={"overwrite": "true"}, timeout=60.0)
        resp.raise_for_status()
        return resp.json()["name"]


def run_trellis_generation(
    image_path: str | Path,
    template_path: str | Path,
    download_dir: str | Path,
    cfg: TrellisF2Config | None = None,
    poll_interval_sec: float = 3.0,
    timeout_sec: float = 900.0,
) -> Path:
    """Sube imagen a ComfyUI, ejecuta TRELLIS.2 Receta F2 y descarga el GLB High-Poly."""
    cfg = cfg or TrellisF2Config()
    img_path = Path(image_path).resolve()
    tpl_path = Path(template_path).resolve()
    out_dir = Path(download_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    uploaded = upload_image(cfg.comfy_url, img_path)
    prefix = f"3d/meshforge_{cfg.model}_{cfg.weights}_{secrets.token_hex(4)}"
    workflow = build_trellis_workflow(tpl_path, uploaded, prefix, cfg)

    resp = httpx.post(f"{cfg.comfy_url.rstrip('/')}/prompt", json={"prompt": workflow}, timeout=30.0)
    resp.raise_for_status()
    data = resp.json()
    if data.get("node_errors"):
        raise RuntimeError(f"ComfyUI rechazo nodos: {list(data['node_errors'])}")
    prompt_id = data["prompt_id"]

    deadline = time.monotonic() + timeout_sec
    glb_info = None
    while time.monotonic() < deadline:
        hist = httpx.get(f"{cfg.comfy_url.rstrip('/')}/history/{prompt_id}", timeout=15.0)
        hist.raise_for_status()
        entry = hist.json().get(prompt_id)
        if entry:
            outputs = entry.get("outputs", {})
            files = [f for out in outputs.values() for f in out.get("3d", []) if f.get("filename", "").lower().endswith(".glb")]
            if files:
                glb_info = files[0]
                break
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"Error en ComfyUI al generar {prompt_id}: {status}")
        time.sleep(poll_interval_sec)

    if not glb_info:
        raise TimeoutError(f"Timeout esperando GLB de ComfyUI ({prompt_id})")

    dest = out_dir / Path(glb_info["filename"]).name
    params = {
        "filename": glb_info["filename"],
        "subfolder": glb_info.get("subfolder", ""),
        "type": glb_info.get("type", "output"),
    }
    with httpx.stream("GET", f"{cfg.comfy_url.rstrip('/')}/view", params=params, timeout=180.0) as stream:
        stream.raise_for_status()
        with dest.open("wb") as out_f:
            for chunk in stream.iter_bytes():
                out_f.write(chunk)

    return dest
