"""Preset `fulgor_edificio_40k`: el metodo de edificios de Fulgor Medieval aprobado el 23 nov 2026.

Tres pasos, como en `Docs/investigacion/mallas-ia-edificios/README.md` («Metodo elegido») de Fulgor:
  1. TRELLIS.2 en el ComfyUI de la torre (perfil H3) con la receta de `comfy_launcher.config_edificio_40k`: malla alta
     de 700.000 triangulos con color horneado desde los voxeles a 4096.
  2. Blender (`blender_edificio_40k.py juego`): intermedia de 100.000 por remallado de voxeles y suavizado 2, UV propias
     por agrupacion de caras, color por rayos desde la alta y relieve horneado, girada con la puerta a -Y.
  3. Blender + gltfpack (`blender_edificio_40k.py reducir`): meshoptimizer hasta 40.000 conservando las costuras de UV
     (`-noq -kn -kv -si <ratio> -se 0.05`), Weighted Normal (keep_sharp, peso 50) y FBX con -Z adelante e Y arriba.
     Nada de Decimate de Blender aqui (rompe ventanas y aleros) ni presupuesto por silueta.

La puerta no se adivina: la fase «vistas» deja cuatro renders (-Y, +X, +Y, -X) y un `edificio_estado.json` con
`fase = "elegir_puerta"`; la fase final se lanza con la vista elegida (`terminar_edificio`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from meshforge.comfy_launcher import DEFAULT_COMFY_URL, config_edificio_40k, run_trellis_generation
from meshforge.pipeline import find_blender, write_unity_manifest
from meshforge.remote_runner import DEFAULT_REMOTE_BLENDER

PRESET = "fulgor_edificio_40k"
PUERTAS = ("-Y", "+X", "+Y", "-X")
_ALIAS_PUERTA = {"menosy": "-Y", "masx": "+X", "masy": "+Y", "menosx": "-X"}
EXTENSIONES_IMAGEN = {".png", ".jpg", ".jpeg", ".webp"}
EXTENSIONES_MALLA = {".glb", ".gltf"}
ESTADO = "edificio_estado.json"
DEFAULT_GLTFPACK = os.environ.get("MESHFORGE_GLTFPACK", r"D:\IA\gltfpack\gltfpack.exe")
DEFAULT_TEMPLATE = Path(__file__).resolve().parents[2] / "workflows" / "trellis2_una_imagen_api.json"
WORKER = Path(__file__).with_name("blender_edificio_40k.py")


@dataclass
class MetodoEdificio40k:
    """Parametros de los pasos 2 y 3 (los del 1 estan en `config_edificio_40k`)."""

    tris_intermedia: int = 100_000
    tris_final: int = 40_000
    voxel: float = 0.004  # arista del remallado, en metros con la huella a 1 m
    suavizado: int = 2
    tex: int = 4096
    gltfpack: str = DEFAULT_GLTFPACK
    se: float = 0.05
    weighted: bool = True
    peso_weighted: int = 50
    prefer_gpu: bool = True
    exportar_ao: bool = False


def normalizar_puerta(valor: str | None) -> str:
    """Acepta -Y, +X, +Y, -X (o menosY, masX...: un «-Y» suelto en la linea de ordenes lo toma argparse por opcion)."""
    if valor is None:
        raise ValueError("Falta la vista de la puerta (-Y, +X, +Y o -X).")
    v = str(valor).strip()
    if v.upper() in PUERTAS:
        return v.upper()
    if v.lower() in _ALIAS_PUERTA:
        return _ALIAS_PUERTA[v.lower()]
    if v.upper() in ("X", "Y"):
        return "+" + v.upper()
    raise ValueError(f"Vista de la puerta no valida: {valor!r} (usa -Y, +X, +Y o -X).")


def nombre_fulgor(stem: str) -> str:
    """`ed_vivienda_sencilla` -> `ViviendaSencilla` (el nombre de SM_<Nombre>.fbx y T_<Nombre>_*.png)."""
    s = re.sub(r"^(ed|edificio|sprite|sm|t)_", "", stem.strip(), flags=re.IGNORECASE)
    partes = [p for p in re.split(r"[^0-9A-Za-z]+", s) if p]
    nombre = "".join(p[:1].upper() + p[1:] for p in partes)
    return nombre or "Edificio"


def config_blender(modo: str, carpeta: Path, nombre: str, metodo: MetodoEdificio40k, **extra) -> dict:
    """Config del worker de Blender para un modo (vistas, juego, reducir, render)."""
    cfg = {
        "modo": modo,
        "carpeta": str(carpeta),
        "nombre": nombre,
        "tris": metodo.tris_intermedia,
        "voxel": metodo.voxel,
        "suavizado": metodo.suavizado,
        "tex": metodo.tex,
        "tex_normales": metodo.tex,
        "tris_final": metodo.tris_final,
        "gltfpack": metodo.gltfpack,
        "se": metodo.se,
        "weighted": metodo.weighted,
        "peso_weighted": metodo.peso_weighted,
        "prefer_gpu": metodo.prefer_gpu,
        "exportar_ao": metodo.exportar_ao,
    }
    cfg.update({k: (str(v) if isinstance(v, Path) else v) for k, v in extra.items()})
    return cfg


def _localizar_blender(explicito: str | None) -> Path:
    if not explicito and not os.environ.get("MESHFORGE_BLENDER") and Path(DEFAULT_REMOTE_BLENDER).exists():
        return Path(DEFAULT_REMOTE_BLENDER)
    return find_blender(explicito)


def _ejecutar_blender(blender: Path, cfg: dict, trabajo: Path) -> dict:
    trabajo.mkdir(parents=True, exist_ok=True)
    cfg_path = trabajo / f"blender_{cfg['modo']}.json"
    res_path = trabajo / f"blender_{cfg['modo']}_resultado.json"
    log_path = trabajo / f"blender_{cfg['modo']}.log"
    res_path.unlink(missing_ok=True)
    cfg = dict(cfg, resultado=str(res_path))
    cfg_path.write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    cmd = [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
           "--python", str(WORKER), "--", "--config", str(cfg_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    log_path.write_text((proc.stdout or "") + "\n--- stderr ---\n" + (proc.stderr or ""), encoding="utf-8")
    if proc.returncode != 0 or not res_path.exists():
        cola = ((proc.stderr or "") + (proc.stdout or ""))[-2500:]
        raise RuntimeError(f"Fallo Blender en el modo {cfg['modo']} (exit={proc.returncode}, registro {log_path}):\n{cola}")
    return json.loads(res_path.read_text(encoding="utf-8"))


def perfil_comfy(comfy_url: str) -> list[str] | None:
    """`argv` del ComfyUI en marcha (para dejar constancia del perfil; TRELLIS va en el H3)."""
    try:
        import httpx

        r = httpx.get(f"{comfy_url.rstrip('/')}/system_stats", timeout=10.0)
        r.raise_for_status()
        return list(r.json().get("system", {}).get("argv") or [])
    except Exception:
        return None


def leer_estado(out_dir: str | Path) -> dict | None:
    p = Path(out_dir) / ESTADO
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _guardar_estado(out_dir: Path, estado: dict) -> None:
    tmp = out_dir / (ESTADO + ".tmp")
    tmp.write_text(json.dumps(estado, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_dir / ESTADO)


def preparar_vistas(
    entrada: str | Path,
    out_dir: str | Path,
    nombre: str | None = None,
    blender_path: str | None = None,
    comfy_url: str = DEFAULT_COMFY_URL,
    seed: int = 56,
    metodo: MetodoEdificio40k | None = None,
) -> dict:
    """Fase 1: genera la malla alta (si la entrada es una imagen) y renderiza las cuatro vistas para elegir la puerta."""
    metodo = metodo or MetodoEdificio40k()
    entrada = Path(entrada).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not entrada.exists():
        raise FileNotFoundError(f"No existe la entrada: {entrada}")
    nombre = nombre or nombre_fulgor(entrada.stem)
    ext = entrada.suffix.lower()
    t0 = time.perf_counter()
    generacion: dict = {}
    if ext in EXTENSIONES_IMAGEN:
        cfg = config_edificio_40k(comfy_url=comfy_url, seed=seed)
        generacion = {"comfy_url": comfy_url, "argv": perfil_comfy(comfy_url), "receta": asdict(cfg)}
        glb_alta = run_trellis_generation(entrada, DEFAULT_TEMPLATE, out / "alta", cfg, timeout_sec=1800.0)
        generacion["segundos"] = round(time.perf_counter() - t0, 1)
    elif ext in EXTENSIONES_MALLA:
        glb_alta = entrada  # malla alta ya generada con la receta (p. ej. la de 700.000 del grafo control)
    else:
        raise ValueError(f"Entrada no soportada para {PRESET}: {ext!r} (imagen PNG/JPG/WEBP o GLB de TRELLIS).")

    blender = _localizar_blender(blender_path)
    res = _ejecutar_blender(blender, config_blender("vistas", out / "vistas", nombre, metodo, glb=glb_alta), out / "registros")
    estado = {
        "preset": PRESET,
        "fase": "elegir_puerta",
        "nombre": nombre,
        "fuente": str(entrada),
        "glb_alta": str(glb_alta),
        "tris_alta": res.get("tris_alta"),
        "dimensiones_m": res.get("dimensiones_m"),
        "vistas": res.get("vistas", {}),
        "puertas": list(PUERTAS),
        "generacion": generacion,
        "metodo": asdict(metodo),
        "segundos_vistas": round(time.perf_counter() - t0, 1),
    }
    _guardar_estado(out, estado)
    return estado


def medir_normal_map(ruta: str | Path) -> dict:
    """Metricas informativas crudas del Normal Map tangente (Z+ % y longitud unitaria %), sin bloquear exportacion."""
    p = Path(ruta)
    if not p.is_file():
        return {}
    try:
        import numpy as np
        from PIL import Image

        im = Image.open(p).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        vec = arr * 2.0 - 1.0
        # Ignora el fondo neutro exacto (0.5, 0.5, 1.0) si hubiera zonas sin pintar, pero lo incluye en validez Z+
        normas = np.linalg.norm(vec, axis=2)
        z_pos = float((vec[:, :, 2] > 0.0).mean() * 100.0)
        unit = float(((normas >= 0.85) & (normas <= 1.15)).mean() * 100.0)
        return {
            "normal_z_pos_pct": round(z_pos, 1),
            "normal_unit_pct": round(unit, 1),
            "normal_resolucion": [int(im.width), int(im.height)],
        }
    except Exception:
        return {}


def componer_comparativa(imagenes: list[tuple[str, str | Path]], destino: str | Path, alto: int = 640) -> Path:
    """Pone en fila varias vistas con su rotulo debajo (Pillow)."""
    from PIL import Image, ImageDraw

    cuadros = []
    for rotulo, ruta in imagenes:
        im = Image.open(ruta).convert("RGB")
        if im.height != alto:
            im = im.resize((round(im.width * alto / im.height), alto), Image.Resampling.LANCZOS)
        cuadros.append((rotulo, im))
    banda = 34
    lienzo = Image.new("RGB", (sum(im.width for _, im in cuadros), alto + banda), (32, 34, 38))
    dibujo = ImageDraw.Draw(lienzo)
    x = 0
    for rotulo, im in cuadros:
        lienzo.paste(im, (x, 0))
        dibujo.text((x + 10, alto + 10), rotulo, fill=(235, 235, 235))
        x += im.width
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    lienzo.save(destino)
    return destino


def terminar_edificio(
    out_dir: str | Path,
    puerta: str,
    blender_path: str | None = None,
    metodo: MetodoEdificio40k | None = None,
) -> dict:
    """Fase 2: intermedia de 100.000 con la puerta a -Y, meshoptimizer a 40.000 y salida para Fulgor."""
    out = Path(out_dir).resolve()
    estado = leer_estado(out)
    if not estado or not estado.get("glb_alta"):
        raise RuntimeError(f"No hay {ESTADO} con la malla alta en {out}: lanza antes la fase de vistas.")
    puerta = normalizar_puerta(puerta)
    metodo = metodo or MetodoEdificio40k(**estado.get("metodo", {}))
    if not Path(metodo.gltfpack).exists():
        raise FileNotFoundError(f"No esta gltfpack en {metodo.gltfpack} (MESHFORGE_GLTFPACK).")
    nombre = estado["nombre"]
    blender = _localizar_blender(blender_path)
    registros = out / "registros"
    t0 = time.perf_counter()

    estado.update({"fase": "procesando", "puerta": puerta})
    _guardar_estado(out, estado)

    inter = out / "intermedia"
    r_juego = _ejecutar_blender(
        blender, config_blender("juego", inter, nombre, metodo, glb=estado["glb_alta"], puerta=puerta), registros
    )
    for sufijo in ("BaseColor", "Normal"):
        shutil.copy2(inter / f"T_{nombre}_{sufijo}.png", out / f"T_{nombre}_{sufijo}.png")
    ao_path = None
    ao_inter = inter / f"T_{nombre}_AO.png"
    if metodo.exportar_ao and ao_inter.exists():
        from PIL import Image
        ao_path = out / f"T_{nombre}_AO.png"
        Image.open(ao_inter).convert("L").save(ao_path)
    fbx = out / f"SM_{nombre}.fbx"
    glb = out / f"{nombre}_game_ready.glb"
    r_red = _ejecutar_blender(
        blender,
        config_blender("reducir", out, nombre, metodo, fbx_entrada=inter / f"SM_{nombre}.fbx", fbx_salida=fbx, glb_salida=glb),
        registros,
    )
    r_vis = _ejecutar_blender(
        blender,
        config_blender("render", out / "vistas", nombre, metodo,
                       modelos=[{"fbx": str(fbx), "basecolor": str(out / f"T_{nombre}_BaseColor.png"), "prefijo": "final"}]),
        registros,
    )
    vistas_final = r_vis["vistas"][0]["rutas"]
    preview = componer_comparativa(
        [(f"TRELLIS {estado.get('tris_alta') or 0:,} tris, vista {puerta}".replace(",", "."), estado["vistas"][puerta]),
         (f"Fulgor {r_red['despues']['tris']:,} tris, puerta a -Y".replace(",", "."), vistas_final["-Y"]),
         ("+X", vistas_final["+X"])],
        out / f"{nombre}_preview_compare.png",
    )

    tris_alta = int(estado.get("tris_alta") or r_juego.get("tris_alta") or 0)
    tris_final = int(r_red["despues"]["tris"])
    entrada_mb = round(Path(estado["glb_alta"]).stat().st_size / 2**20, 2) if Path(estado["glb_alta"]).exists() else None
    qa_checks = {
        "puerta": puerta,
        "tris_intermedia": r_juego.get("tris_baja"),
        "color_rayos_sin_impacto": r_juego.get("color_rayos_sin_impacto"),
        **medir_normal_map(out / f"T_{nombre}_Normal.png"),
    }
    report = {
        "stem": nombre,
        "preset": PRESET,
        "puerta": puerta,
        "highpoly": {"tris": tris_alta},
        "intermedia": {"tris": r_juego.get("tris_baja"), "islas_uv": r_juego.get("islas_uv"),
                       "bake_dispositivo": r_juego.get("bake_dispositivo"),
                       "color_rayos_sin_impacto": r_juego.get("color_rayos_sin_impacto")},
        "lowpoly": {"tris": tris_final, "uv": r_red["despues"].get("uv"), "bounds_min": r_red["despues"].get("min_mundo"),
                    "bounds_max": r_red["despues"].get("max_mundo")},
        "reduction_pct": round(100.0 * (1 - tris_final / tris_alta), 2) if tris_alta else None,
        "presupuesto": {"modo": "fijo", "tris_iniciales": metodo.tris_final},
        "base": {"metodo": "meshopt_edificio", "gltfpack": r_red.get("gltfpack")},
        "dimensiones_m": r_juego.get("dimensiones_m"),
        "exports": {"fbx_lod0": str(fbx), "glb_lod0": str(glb), "lods": [], "collider_fbx": None,
                    "intermedia_fbx": str(inter / f"SM_{nombre}.fbx"), "preview_compare": str(preview)},
        "textures": {
            "albedo": str(out / f"T_{nombre}_BaseColor.png"),
            "normal": str(out / f"T_{nombre}_Normal.png"),
            **({"ao": str(ao_path)} if ao_path else {}),
        },
        "vistas": {"alta": estado["vistas"], "final": vistas_final},
        "file_size": {"input_mb": entrada_mb, "output_glb_mb": round(glb.stat().st_size / 2**20, 2) if glb.exists() else None},
        "qa": {"score": None, "grade": None, "checks": qa_checks, "nota": "métricas informativas (sin Quality Gate bloqueante)"},
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "metodo": asdict(metodo),
    }
    write_unity_manifest(out, nombre, report)
    report_path = out / f"{nombre}_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(report_path)
    estado.update({"fase": "terminado", "report": str(report_path)})
    _guardar_estado(out, estado)
    return report


def generar_edificio_40k(
    entrada: str | Path,
    out_dir: str | Path,
    puerta: str | None = None,
    nombre: str | None = None,
    blender_path: str | None = None,
    comfy_url: str = DEFAULT_COMFY_URL,
    seed: int = 56,
    metodo: MetodoEdificio40k | None = None,
) -> dict:
    """Todo el preset. Sin puerta se para tras las vistas; con puerta y una fase de vistas ya hecha sobre la misma
    entrada en `out_dir`, no vuelve a generar: solo termina."""
    if puerta is not None:
        puerta = normalizar_puerta(puerta)
    out = Path(out_dir).resolve()
    estado = leer_estado(out)
    reutilizable = (
        estado is not None
        and estado.get("fuente") == str(Path(entrada).resolve())
        and estado.get("glb_alta")
        and Path(estado["glb_alta"]).exists()
        and estado.get("vistas")
    )
    if not reutilizable:
        estado = preparar_vistas(entrada, out, nombre=nombre, blender_path=blender_path, comfy_url=comfy_url, seed=seed,
                                 metodo=metodo)
    if puerta is None:
        return estado
    return terminar_edificio(out, puerta, blender_path=blender_path, metodo=metodo)


def ejecutar_edificio_remoto_ssh(
    entrada: str | Path,
    out_dir: str | Path,
    puerta: str | None = None,
    nombre: str | None = None,
    comfy_url: str = DEFAULT_COMFY_URL,
    seed: int = 56,
    exportar_ao: bool = False,
    remote_config=None,
) -> dict:
    """9-dic: ejecuta `fulgor_edificio_40k` por SSH en la torre (BigPC) desde el portátil y trae los archivos."""
    import secrets
    from meshforge.remote_runner import RemoteTowerConfig, _run_scp, _run_ssh_ps

    remote = remote_config or RemoteTowerConfig()
    entrada_p = Path(entrada).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    if not entrada_p.exists():
        raise FileNotFoundError(f"No existe la entrada: {entrada_p}")
    if puerta is not None:
        puerta = normalizar_puerta(puerta)

    job_id = f"ed40k_{secrets.token_hex(6)}"
    rem_dir = f"{remote.remote_work_root}\\{job_id}"
    rem_in = f"{rem_dir}\\{entrada_p.name}"
    rem_out = f"{rem_dir}\\out"
    _run_ssh_ps(remote, f"New-Item -ItemType Directory -Force -Path '{rem_out}' | Out-Null", "crear carpeta remota 40k")
    _run_scp(remote, [str(entrada_p), f"{remote.ssh_host}:{rem_in}"], "subir entrada edificio 40k")

    extra = [f"--puerta={puerta}"] if puerta else []
    if nombre:
        extra += ["--nombre", nombre]
    if exportar_ao:
        extra += ["--ao"]
    args_cli = " ".join(
        f'"{a}"' if " " in a else a
        for a in ["edificio", rem_in, "-o", rem_out, "--comfy-url", comfy_url, "--seed", str(seed), *extra]
    )
    ps = (
        "$env:PYTHONUTF8='1'; "
        "$py='D:\\IA\\ComfyUI_045\\python_embeded\\python.exe'; "
        "$boot=\"import sys; sys.path[:0]=[r'D:\\IA\\meshforge\\src', r'D:\\IA\\meshforge\\deps']; "
        "from meshforge.cli import main; raise SystemExit(main(sys.argv[1:]))\"; "
        f"& $py -X utf8 -c $boot {args_cli}"
    )
    proc = _run_ssh_ps(remote, ps, "ejecutar fulgor_edificio_40k remoto")
    _run_scp(remote, ["-r", f"{remote.ssh_host}:{rem_out}/*", str(out_p)], "descargar salida edificio 40k")
    try:
        return json.loads((proc.stdout or "").strip())
    except ValueError:
        return {"estado": "completado_remoto", "out_dir": str(out_p), "stdout": (proc.stdout or "")[-1000:]}
