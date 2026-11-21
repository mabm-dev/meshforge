"""Ejecutor remoto de Blender por SSH/SCP en la torre (BigPC) o servidor GPU.

Incluye:
- Verificacion de estado de GPU (`check_tower_gpu_status`) y bloqueo de seguridad (`require_free_gpu`).
- Ejecucion limpia mediante PowerShell -EncodedCommand (sin fallos de comillas).
- Limpieza automatica del directorio temporal remoto al descargar los resultados (`keep_remote=False`).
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
DEFAULT_REMOTE_BLENDER_DEPS = os.environ.get("MESHFORGE_REMOTE_BLENDER_DEPS", r"D:\IA\meshforge\deps_blender")


@dataclass
class RemoteTowerConfig:
    ssh_host: str = DEFAULT_SSH_HOST
    ssh_key: str | None = DEFAULT_SSH_KEY
    remote_blender: str = DEFAULT_REMOTE_BLENDER
    remote_blender_deps: str = DEFAULT_REMOTE_BLENDER_DEPS
    remote_work_root: str = DEFAULT_REMOTE_WORK
    remote_input_path: str | None = None
    require_free_gpu: bool = True
    max_vram_used_mb: int = 2500
    keep_remote: bool = False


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


def check_tower_gpu_status(remote: RemoteTowerConfig) -> dict:
    """Consulta `nvidia-smi` en la torre para comprobar si las GPUs estan libres."""
    script = (
        "nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu "
        "--format=csv,noheader,nounits"
    )
    proc = _run_ssh_ps(remote, script, "consultar GPUs de la torre")
    gpus = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5 and parts[0].isdigit():
            used = int(parts[2])
            total = int(parts[3])
            util = int(parts[4])
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "vram_used_mb": used,
                    "vram_total_mb": total,
                    "gpu_util_pct": util,
                    "free": used <= remote.max_vram_used_mb and util <= 25,
                }
            )
    all_free = bool(gpus) and all(g["free"] for g in gpus)
    return {"host": remote.ssh_host, "all_free": all_free, "max_vram_used_mb": remote.max_vram_used_mb, "gpus": gpus}


def cleanup_remote_job(remote: RemoteTowerConfig, remote_job_dir: str) -> None:
    try:
        _run_ssh_ps(
            remote,
            f"if (Test-Path '{remote_job_dir}') {{ Remove-Item -Recurse -Force '{remote_job_dir}' }}",
            "limpiar directorio temporal remoto",
        )
    except Exception:
        pass


def run_blender_remote(
    config: dict,
    input_path: Path,
    output_dir: Path,
    worker_script: Path,
    remote: RemoteTowerConfig,
) -> dict:
    """Ejecuta `blender_worker.py` en la torre por SSH/SCP y devuelve el JSON de resultado."""
    if remote.require_free_gpu:
        status = check_tower_gpu_status(remote)
        if not status["all_free"]:
            busy = [f"{g['name']} ({g['vram_used_mb']} MB / {g['gpu_util_pct']}%)" for g in status["gpus"] if not g["free"]]
            raise RuntimeError(
                f"Abortado por seguridad: la torre ({remote.ssh_host}) esta ocupada -> {', '.join(busy)}. "
                "Usa --force-tower si quieres ejecutar igualmente."
            )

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

    try:
        if remote.remote_input_path:
            remote_input = remote.remote_input_path
            print(f"[meshforge] Usando archivo ya presente en torre: {remote_input}", flush=True)
        else:
            remote_input = f"{remote_job_dir}\\{input_path.name}"
            print(f"[meshforge] Subiendo {input_path.name} a la torre...", flush=True)
            _run_scp(remote, [str(input_path), f"{remote.ssh_host}:{remote_input}"], "subir archivo 3D a la torre")

        _run_scp(remote, [str(worker_script), f"{remote.ssh_host}:{remote_worker}"], "subir blender_worker.py")
        presupuesto_py = Path(worker_script).with_name("presupuesto.py")
        if presupuesto_py.exists():
            remote_presupuesto = remote_worker.rsplit("\\", 1)[0] + "\\presupuesto.py"
            _run_scp(remote, [str(presupuesto_py), f"{remote.ssh_host}:{remote_presupuesto}"], "subir presupuesto.py")

        remote_config = dict(config)
        remote_config["input_path"] = remote_input
        remote_config["output_dir"] = remote_out_dir
        remote_config["result_path"] = remote_res

        with tempfile.TemporaryDirectory(prefix="meshforge_remote_") as tmp:
            local_cfg = Path(tmp) / "config.json"
            local_cfg.write_text(json.dumps(remote_config, indent=2), encoding="utf-8")
            _run_scp(remote, [str(local_cfg), f"{remote.ssh_host}:{remote_cfg}"], "subir config.json")

            print(f"[meshforge] Ejecutando Blender en {remote.ssh_host}...", flush=True)
            deps_prefix = (
                f"if (Test-Path '{remote.remote_blender_deps}') {{ $env:MESHFORGE_BLENDER_DEPS = '{remote.remote_blender_deps}' }}; "
                if remote.remote_blender_deps
                else ""
            )
            blender_script = (
                f"{deps_prefix}& '{remote.remote_blender}' --background --factory-startup --python-exit-code 1 "
                f"--python '{remote_worker}' -- --config '{remote_cfg}'"
            )
            _run_ssh_ps(remote, blender_script, "ejecutar Blender en la torre", stream=True)

            print(f"[meshforge] Descargando paquete Game-Ready a {output_dir}...", flush=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            _run_scp(remote, ["-r", f"{remote.ssh_host}:{remote_out_dir}/.", str(output_dir)], "descargar salidas Game-Ready")
            local_res = Path(tmp) / "result.json"
            _run_scp(remote, [f"{remote.ssh_host}:{remote_res}", str(local_res)], "descargar result.json")

            report = json.loads(local_res.read_text(encoding="utf-8"))
    finally:
        if not remote.keep_remote:
            cleanup_remote_job(remote, remote_job_dir)

    report["runner"] = f"remote_ssh:{remote.ssh_host}"
    report["remote_job_dir"] = remote_job_dir if remote.keep_remote else None
    stem = config["stem"]
    tex_dir = output_dir / "textures"
    for key in ("albedo", "orm", "normal", "ao_geo", "ao"):
        val = report.get("textures", {}).get(key)
        if val:
            report["textures"][key] = str(tex_dir / Path(val).name)
    if report.get("exports", {}).get("glb_lod0"):
        report["exports"]["glb_lod0"] = str(output_dir / f"{stem}_game_ready.glb")
    if report.get("exports", {}).get("fbx_lod0"):
        report["exports"]["fbx_lod0"] = str(output_dir / f"{stem}_unity_LOD0.fbx")
    if report.get("exports", {}).get("collider_fbx"):
        report["exports"]["collider_fbx"] = str(output_dir / f"{stem}_collider.fbx")
    if report.get("exports", {}).get("preview_png"):
        report["exports"]["preview_png"] = str(output_dir / f"{stem}_preview_compare.png")
    if report.get("exports", {}).get("preview_lod0_png"):
        report["exports"]["preview_lod0_png"] = str(output_dir / Path(report["exports"]["preview_lod0_png"]).name)
    for lod in report.get("exports", {}).get("lods", []):
        lod["fbx"] = str(output_dir / Path(lod["fbx"]).name)
        if lod.get("preview_png"):
            lod["preview_png"] = str(output_dir / Path(lod["preview_png"]).name)

    return report
