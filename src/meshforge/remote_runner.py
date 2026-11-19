"""Ejecutor remoto de Blender por SSH/SCP en la torre (BigPC) o servidor GPU.

Orquesta desde el portatil sin cargar la GPU local:
1. Sube `blender_worker.py`, `config.json` y el GLB de entrada (o usa una ruta ya existente en la torre).
2. Ejecuta Blender headless en BigPC (RTX 5080 / 5070 Ti) usando PowerShell -EncodedCommand (sin fallos de comillas).
3. Descarga el paquete Game-Ready (`FBX` LOD0/1/2, `GLB`, `textures/`, `result.json`) al directorio de salida local.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
import json
import os
import secrets
import subprocess
import tempfile


DEFAULT_SSH_HOST = os.environ.get("MESHFORGE_SSH_HOST", "100.83.223.92")
DEFAULT_SSH_KEY = os.environ.get("MESHFORGE_SSH_KEY", str(Path.home() / ".ssh" / "portatil_a_torre"))
DEFAULT_REMOTE_BLENDER = os.environ.get(
    "MESHFORGE_REMOTE_BLENDER",
    r"D:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
)
DEFAULT_REMOTE_WORK = os.environ.get("MESHFORGE_REMOTE_WORK", r"D:\IA\meshforge_jobs")


@dataclass
class RemoteTowerConfig:
    ssh_host: str = DEFAULT_SSH_HOST
    ssh_key: str | None = DEFAULT_SSH_KEY
    remote_blender: str = DEFAULT_REMOTE_BLENDER
    remote_work_root: str = DEFAULT_REMOTE_WORK
    remote_input_path: str | None = None  # Si el GLB ya esta en la torre (ej. D:\IA\ComfyUI_045\ComfyUI\output\3d\...)


def _ssh_base_args(remote: RemoteTowerConfig, for_scp: bool = False) -> list[str]:
    cmd = ["scp" if for_scp else "ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes"]
    if remote.ssh_key and Path(remote.ssh_key).exists():
        cmd += ["-i", remote.ssh_key]
    return cmd


def _encode_ps(script: str) -> str:
    return base64.b64encode(script.encode("utf-16le")).decode("ascii")


def _run_ssh_ps(remote: RemoteTowerConfig, script: str, label: str, stream: bool = False) -> subprocess.CompletedProcess:
    encoded = _encode_ps(script)
    cmd = _ssh_base_args(remote) + [remote.ssh_host, f"powershell -NoProfile -EncodedCommand {encoded}"]
    if stream:
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Error en {label} (exit={proc.returncode})")
        return proc

    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        raise RuntimeError(f"Error en {label} (exit={proc.returncode}):\n{tail}")
    return proc


def _run_scp(remote: RemoteTowerConfig, args: list[str], label: str) -> None:
    cmd = _ssh_base_args(remote, for_scp=True) + args
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        raise RuntimeError(f"Error en {label} (exit={proc.returncode}):\n{tail}")


def run_blender_remote(
    config: dict,
    input_path: Path,
    output_dir: Path,
    worker_script: Path,
    remote: RemoteTowerConfig,
) -> dict:
    """Ejecuta `blender_worker.py` en la torre por SSH/SCP y devuelve el JSON de resultado."""
    job_id = f"job_{secrets.token_hex(4)}"
    remote_job_dir = f"{remote.remote_work_root}\\{job_id}"
    remote_out_dir = f"{remote_job_dir}\\out"
    remote_worker = f"{remote_job_dir}\\blender_worker.py"
    remote_cfg = f"{remote_job_dir}\\config.json"
    remote_res = f"{remote_job_dir}\\result.json"

    print(f"[meshforge] Preparando trabajo remoto {job_id} en {remote.ssh_host}...", flush=True)
    _run_ssh_ps(
        remote,
        f"New-Item -ItemType Directory -Force -Path '{remote_out_dir}' | Out-Null",
        "crear directorio remoto",
    )

    if remote.remote_input_path:
        remote_input = remote.remote_input_path
        print(f"[meshforge] Usando archivo ya presente en torre: {remote_input}", flush=True)
    else:
        remote_input = f"{remote_job_dir}\\{input_path.name}"
        print(f"[meshforge] Subiendo {input_path.name} a la torre...", flush=True)
        _run_scp(remote, [str(input_path), f"{remote.ssh_host}:{remote_input}"], "subir GLB a la torre")

    _run_scp(remote, [str(worker_script), f"{remote.ssh_host}:{remote_worker}"], "subir blender_worker.py")

    remote_config = dict(config)
    remote_config["input_path"] = remote_input
    remote_config["output_dir"] = remote_out_dir
    remote_config["result_path"] = remote_res

    with tempfile.TemporaryDirectory(prefix="meshforge_remote_") as tmp:
        local_cfg = Path(tmp) / "config.json"
        local_cfg.write_text(json.dumps(remote_config, indent=2), encoding="utf-8")
        _run_scp(remote, [str(local_cfg), f"{remote.ssh_host}:{remote_cfg}"], "subir config.json")

        print(f"[meshforge] Ejecutando Blender 5.3 en {remote.ssh_host}...", flush=True)
        blender_script = (
            f"& '{remote.remote_blender}' --background --factory-startup --python-exit-code 1 "
            f"--python '{remote_worker}' -- --config '{remote_cfg}'"
        )
        _run_ssh_ps(remote, blender_script, "ejecutar Blender en la torre", stream=True)

        print(f"[meshforge] Descargando paquete Game-Ready a {output_dir}...", flush=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        # En Windows OpenSSH, scp -r con rutas Windows funciona limpio copiando el directorio entero o wildcard
        _run_scp(remote, ["-r", f"{remote.ssh_host}:{remote_out_dir}/.", str(output_dir)], "descargar salidas Game-Ready")
        local_res = Path(tmp) / "result.json"
        _run_scp(remote, [f"{remote.ssh_host}:{remote_res}", str(local_res)], "descargar result.json")

        report = json.loads(local_res.read_text(encoding="utf-8"))

    # Normalizar rutas del reporte a las rutas locales descargadas
    report["runner"] = f"remote_ssh:{remote.ssh_host}"
    report["remote_job_dir"] = remote_job_dir
    stem = config["stem"]
    tex_dir = output_dir / "textures"
    for key in ("albedo", "orm", "normal", "ao_geo"):
        val = report.get("textures", {}).get(key)
        if val:
            report["textures"][key] = str(tex_dir / Path(val).name)
    if report.get("exports", {}).get("glb_lod0"):
        report["exports"]["glb_lod0"] = str(output_dir / f"{stem}_game_ready.glb")
    if report.get("exports", {}).get("fbx_lod0"):
        report["exports"]["fbx_lod0"] = str(output_dir / f"{stem}_unity_LOD0.fbx")
    if report.get("exports", {}).get("preview_png"):
        report["exports"]["preview_png"] = str(output_dir / f"{stem}_preview_compare.png")
    for lod in report.get("exports", {}).get("lods", []):
        lod["fbx"] = str(output_dir / Path(lod["fbx"]).name)

    return report
