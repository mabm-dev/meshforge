"""Ejecutor remoto de Blender por SSH/SCP en la torre (bigpc-torre) o servidor GPU.

Permite orquestar desde el portatil sin cargar la GPU local:
1. Sube `blender_worker.py`, `config.json` y el GLB de entrada (o usa una ruta ya existente en la torre).
2. Ejecuta Blender headless en la torre (RTX 5080 / 5070 Ti).
3. Descarga el paquete Game-Ready (`FBX`, `GLB`, `textures/`, `result.json`) al directorio de salida local.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import os
import secrets
import subprocess
import tempfile


@dataclass
class RemoteTowerConfig:
    ssh_host: str = os.environ.get("MESHFORGE_SSH_HOST", "bigpc-torre")
    remote_blender: str = os.environ.get(
        "MESHFORGE_REMOTE_BLENDER",
        r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
    )
    remote_work_root: str = os.environ.get("MESHFORGE_REMOTE_WORK", r"D:\IA\meshforge_jobs")
    remote_input_path: str | None = None  # Si el GLB ya esta en la torre (ej. ComfyUI\output\3d\...)


def _run(cmd: list[str], label: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        raise RuntimeError(f"Error en {label} (exit={proc.returncode}):\n{tail}")
    return proc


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

    # 1. Crear carpeta temporal del trabajo en la torre
    _run(
        ["ssh", remote.ssh_host, f'powershell -NoProfile -Command "New-Item -ItemType Directory -Force -Path \'{remote_out_dir}\' | Out-Null"'],
        "crear directorio remoto",
    )

    # 2. Subir worker + archivo de entrada (si no esta ya en la torre)
    if remote.remote_input_path:
        remote_input = remote.remote_input_path
    else:
        remote_input = f"{remote_job_dir}\\{input_path.name}"
        _run(["scp", str(input_path), f"{remote.ssh_host}:{remote_input}"], "subir GLB a la torre")

    _run(["scp", str(worker_script), f"{remote.ssh_host}:{remote_worker}"], "subir blender_worker.py")

    remote_config = dict(config)
    remote_config["input_path"] = remote_input
    remote_config["output_dir"] = remote_out_dir
    remote_config["result_path"] = remote_res

    with tempfile.TemporaryDirectory(prefix="meshforge_remote_") as tmp:
        local_cfg = Path(tmp) / "config.json"
        local_cfg.write_text(json.dumps(remote_config, indent=2), encoding="utf-8")
        _run(["scp", str(local_cfg), f"{remote.ssh_host}:{remote_cfg}"], "subir config.json")

        # 3. Ejecutar Blender headless en la torre
        ps_cmd = (
            f"& '{remote.remote_blender}' --background --factory-startup --python-exit-code 1 "
            f"--python '{remote_worker}' -- --config '{remote_cfg}'"
        )
        _run(["ssh", remote.ssh_host, f'powershell -NoProfile -Command "{ps_cmd}"'], "ejecutar Blender en la torre")

        # 4. Descargar resultados (archivos de salida + result.json)
        output_dir.mkdir(parents=True, exist_ok=True)
        _run(["scp", "-r", f"{remote.ssh_host}:{remote_out_dir}\\*", str(output_dir)], "descargar salidas Game-Ready")
        local_res = Path(tmp) / "result.json"
        _run(["scp", f"{remote.ssh_host}:{remote_res}", str(local_res)], "descargar result.json")

        report = json.loads(local_res.read_text(encoding="utf-8"))

    # Reasignar rutas del reporte a las rutas locales descargadas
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
    for lod in report.get("exports", {}).get("lods", []):
        lod["fbx"] = str(output_dir / Path(lod["fbx"]).name)

    return report
