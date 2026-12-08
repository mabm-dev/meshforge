"""CLI principal de MeshForge (Opcion A: Optimizador Universal 3D High-Poly -> Game-Ready)."""

import argparse
import json
import sys
from pathlib import Path

from meshforge.batch import run_batch
from meshforge.comfy_launcher import DEFAULT_COMFY_URL, TrellisF2Config, run_trellis_generation
from meshforge.pipeline import inspect_mesh, plan_refinement, refine_asset
from meshforge.presets import PRESETS
from meshforge.presupuesto import MODOS_PRESUPUESTO
from meshforge.qa import evaluate_asset_quality
from meshforge.remote_runner import (
    DEFAULT_REMOTE_BLENDER,
    DEFAULT_SSH_HOST,
    DEFAULT_SSH_KEY,
    RemoteTowerConfig,
    check_tower_gpu_status,
)

DEFAULT_TEMPLATE = Path(__file__).resolve().parents[2] / "workflows" / "trellis2_una_imagen_api.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meshforge",
        description="MeshForge: optimizador universal High-Poly (GLB/FBX/OBJ) -> Game-Ready (Unity/Unreal/Godot).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Muestra metricas de un GLB/OBJ/FBX.")
    p_inspect.add_argument("input", help="Ruta al archivo 3D.")

    p_plan = sub.add_parser("plan", help="Calcula el plan de refinado para un preset.")
    p_plan.add_argument("input", help="Ruta al archivo 3D high-poly.")
    p_plan.add_argument("--preset", default="unity_architecture", choices=list(PRESETS.keys()))

    p_qa = sub.add_parser("qa", help="Evalua la nota Quality Gate (0-100) sobre un report.json existente.")
    p_qa.add_argument("report_json", help="Ruta a *_report.json generado por MeshForge.")
    p_qa.add_argument("--target-faces", type=int, default=25_000)

    p_status = sub.add_parser("tower-status", help="Comprueba si las GPUs de la torre estan libres.")
    p_status.add_argument("--ssh-host", default=DEFAULT_SSH_HOST)
    p_status.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)
    p_status.add_argument("--max-vram-mb", type=int, default=2500)

    p_refine = sub.add_parser("refine", help="Convierte cualquier malla High-Poly en un pack Game-Ready completo.")
    p_refine.add_argument("input", help="Ruta local al GLB/FBX/OBJ (o nombre base si usas --remote-input).")
    p_refine.add_argument("-o", "--out", default=None, help="Carpeta de salida (por defecto: output/<nombre>).")
    p_refine.add_argument("--preset", default="unity_architecture", choices=list(PRESETS.keys()))
    p_refine.add_argument("--runner", choices=("ssh", "local"), default="ssh", help="Donde ejecutar Blender (por defecto: ssh en torre).")
    p_refine.add_argument("--ssh-host", default=DEFAULT_SSH_HOST)
    p_refine.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)
    p_refine.add_argument("--remote-input", default=None, help="Ruta ya existente del archivo en la torre.")
    p_refine.add_argument("--faces", type=int, default=None, help="Sobrescribir objetivo de triangulos.")
    p_refine.add_argument("--presupuesto", choices=MODOS_PRESUPUESTO, default=None,
                          help="fijo: el objetivo del preset; auto: bajar mientras la silueta no cambie (por defecto usa el del preset).")
    p_refine.add_argument("--tex-size", type=int, default=None, help="Resolucion de bake PBR (1024, 2048, 4096).")
    p_refine.add_argument("--downsample-tex", type=int, default=None, help="Supersampling: reducir texturas finales (ej. 4096 -> 2048).")
    p_refine.add_argument("--delight", type=float, default=0.0, help="Intensidad de delighting en Albedo (0.0 a 1.0, recomendado 0.25).")
    p_refine.add_argument("--height-m", type=float, default=None, help="Normalizar altura final en metros.")
    p_refine.add_argument("--blender", default=None, help=f"Ruta explicita a blender.exe (remoto: {DEFAULT_REMOTE_BLENDER}).")
    p_refine.add_argument("--keep-remote", action="store_true", help="No borrar la carpeta temporal en la torre al terminar.")
    p_refine.add_argument("--force-tower", action="store_true", help="Ignorar la comprobacion de GPU libre en la torre.")
    p_refine.add_argument("--cpu", action="store_true", help="Forzar Cycles en CPU en vez de GPU.")
    p_refine.add_argument("--puerta", default=None,
                          help="Solo fulgor_edificio_40k: vista con la puerta (--puerta=-Y, +X, +Y, -X). Sin ella se para en las vistas.")

    p_edif = sub.add_parser(
        "edificio",
        help="Preset fulgor_edificio_40k: sprite -> TRELLIS 700k -> intermedia 100k -> meshoptimizer 40k (en la torre).",
    )
    p_edif.add_argument("entrada", nargs="?", default=None, help="Imagen del sprite (PNG/JPG/WEBP) o GLB alto de TRELLIS.")
    p_edif.add_argument("-o", "--out", default=None, help="Carpeta de trabajo y salida (por defecto: output/<nombre>).")
    p_edif.add_argument("--puerta", default=None,
                        help="Vista en la que se ve la puerta: --puerta=-Y, +X, +Y o -X (o menosY, masX...). Sin ella se para tras las vistas.")
    p_edif.add_argument("--continuar", default=None, metavar="CARPETA",
                        help="Termina una carpeta que ya tiene las vistas (edificio_estado.json); exige --puerta.")
    p_edif.add_argument("--nombre", default=None, help="Nombre de Fulgor (SM_<Nombre>.fbx). Por defecto sale del fichero.")
    p_edif.add_argument("--comfy-url", default=DEFAULT_COMFY_URL)
    p_edif.add_argument("--seed", type=int, default=56)
    p_edif.add_argument("--blender", default=None)
    p_edif.add_argument("--gltfpack", default=None, help="Ruta de gltfpack.exe (por defecto MESHFORGE_GLTFPACK o D:/IA/gltfpack/gltfpack.exe).")
    p_edif.add_argument("--cpu", action="store_true", help="Hornear el relieve con Cycles en CPU.")
    p_edif.add_argument("--ao", action="store_true", help="Hornear y exportar también T_<Nombre>_AO.png (_OcclusionMap lineal L).")
    p_edif.add_argument("--runner", choices=("local", "ssh"), default="local", help="Ejecutar en local (BigPC) o remoto por SSH desde portátil.")
    p_edif.add_argument("--ssh-host", default=DEFAULT_SSH_HOST)
    p_edif.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)

    p_batch = sub.add_parser("batch", help="Procesa una carpeta entera de archivos 3D con cache y galeria HTML.")
    p_batch.add_argument("input_dir", help="Carpeta con archivos .glb/.fbx/.obj.")
    p_batch.add_argument("-o", "--out", default="output/batch", help="Carpeta de salida del lote.")
    p_batch.add_argument("--preset", default="unity_architecture", choices=list(PRESETS.keys()))
    p_batch.add_argument("--runner", choices=("ssh", "local"), default="ssh")
    p_batch.add_argument("--ssh-host", default=DEFAULT_SSH_HOST)
    p_batch.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)
    p_batch.add_argument("--faces", type=int, default=None)
    p_batch.add_argument("--tex-size", type=int, default=None)
    p_batch.add_argument("--delight", type=float, default=0.0)
    p_batch.add_argument("--no-cache", action="store_true")
    p_batch.add_argument("--force-tower", action="store_true")

    p_gen = sub.add_parser("generate", help="[Opcional] Lanza TRELLIS.2 en ComfyUI y aplica refine.")
    p_gen.add_argument("image", help="Imagen de entrada (PNG/JPG/WEBP).")
    p_gen.add_argument("-o", "--out", default=None)
    p_gen.add_argument("--preset", default="unity_architecture", choices=list(PRESETS.keys()))
    p_gen.add_argument("--comfy-url", default=DEFAULT_COMFY_URL)
    p_gen.add_argument("--weights", choices=("bf16", "int8_convrot"), default="bf16")
    p_gen.add_argument("--seed", type=int, default=56)
    p_gen.add_argument("--skip-refine", action="store_true")
    p_gen.add_argument("--runner", choices=("ssh", "local"), default="ssh")
    p_gen.add_argument("--ssh-host", default=DEFAULT_SSH_HOST)
    p_gen.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)

    sub.add_parser("presets", help="Lista los presets Game-Ready disponibles.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "presets":
        for name, preset in PRESETS.items():
            print(f"- {name}: {preset.target_faces:,} caras | {preset.retopo_mode} | {preset.texture_size}px | {preset.description}")
        return 0

    if args.command == "inspect":
        print(json.dumps(inspect_mesh(args.input).__dict__, indent=2, ensure_ascii=False))
        return 0

    if args.command == "plan":
        print(json.dumps(plan_refinement(args.input, args.preset), indent=2, ensure_ascii=False))
        return 0

    if args.command == "qa":
        rep = json.loads(Path(args.report_json).read_text(encoding="utf-8"))
        print(json.dumps(evaluate_asset_quality(rep, target_faces=args.target_faces), indent=2, ensure_ascii=False))
        return 0

    if args.command == "tower-status":
        rcfg = RemoteTowerConfig(ssh_host=args.ssh_host, ssh_key=args.ssh_key, max_vram_used_mb=args.max_vram_mb)
        print(json.dumps(check_tower_gpu_status(rcfg), indent=2, ensure_ascii=False))
        return 0

    if args.command == "refine":
        out_dir = Path(args.out) if args.out else Path("output") / Path(args.input).stem
        remote_cfg = RemoteTowerConfig(
            ssh_host=args.ssh_host,
            ssh_key=args.ssh_key,
            remote_input_path=args.remote_input,
            require_free_gpu=not args.force_tower,
            keep_remote=args.keep_remote,
        )
        report = refine_asset(
            input_path=args.input,
            output_dir=out_dir,
            preset_name=args.preset,
            runner=args.runner,
            target_faces=args.faces,
            texture_size=args.tex_size,
            downsample_tex_to=args.downsample_tex,
            delight_strength=args.delight,
            target_height_m=args.height_m,
            blender_path=args.blender,
            remote_config=remote_cfg,
            prefer_gpu=not args.cpu,
            presupuesto=args.presupuesto,
            puerta=args.puerta,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    if args.command == "edificio":
        from meshforge.edificio_40k import (
            MetodoEdificio40k,
            ejecutar_edificio_remoto_ssh,
            generar_edificio_40k,
            terminar_edificio,
        )

        if args.runner == "ssh":
            if not args.entrada:
                parser.error("--runner ssh necesita la imagen o GLB de entrada")
            out_dir = Path(args.out) if args.out else Path("output") / Path(args.entrada).stem
            remote_cfg = RemoteTowerConfig(ssh_host=args.ssh_host, ssh_key=args.ssh_key)
            resultado = ejecutar_edificio_remoto_ssh(
                args.entrada, out_dir, puerta=args.puerta, nombre=args.nombre,
                comfy_url=args.comfy_url, seed=args.seed, exportar_ao=args.ao, remote_config=remote_cfg,
            )
            print(json.dumps(resultado, indent=2, ensure_ascii=False))
            return 0

        metodo = MetodoEdificio40k(prefer_gpu=not args.cpu, exportar_ao=args.ao)
        if args.gltfpack:
            metodo.gltfpack = args.gltfpack
        if args.continuar:
            if not args.puerta:
                parser.error("--continuar necesita --puerta")
            resultado = terminar_edificio(args.continuar, args.puerta, blender_path=args.blender, metodo=metodo)
        else:
            if not args.entrada:
                parser.error("falta la imagen o el GLB de entrada (o --continuar CARPETA)")
            out_dir = Path(args.out) if args.out else Path("output") / Path(args.entrada).stem
            resultado = generar_edificio_40k(
                args.entrada, out_dir, puerta=args.puerta, nombre=args.nombre, blender_path=args.blender,
                comfy_url=args.comfy_url, seed=args.seed, metodo=metodo,
            )
        print(json.dumps(resultado, indent=2, ensure_ascii=False))
        return 0

    if args.command == "batch":
        remote_cfg = RemoteTowerConfig(
            ssh_host=args.ssh_host,
            ssh_key=args.ssh_key,
            require_free_gpu=not args.force_tower,
        )
        summary = run_batch(
            input_dir=args.input_dir,
            output_dir=args.out,
            preset_name=args.preset,
            runner=args.runner,
            target_faces=args.faces,
            texture_size=args.tex_size,
            delight_strength=args.delight,
            remote_config=remote_cfg,
            use_cache=not args.no_cache,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "generate":
        img = Path(args.image).resolve()
        out_dir = Path(args.out) if args.out else Path("output") / img.stem
        cfg = TrellisF2Config(comfy_url=args.comfy_url, weights=args.weights, seed=args.seed)
        glb_path = run_trellis_generation(img, DEFAULT_TEMPLATE, out_dir / "highpoly", cfg)
        if args.skip_refine:
            print(json.dumps({"status": "ok", "highpoly_glb": str(glb_path)}, indent=2))
            return 0
        remote_cfg = RemoteTowerConfig(ssh_host=args.ssh_host, ssh_key=args.ssh_key)
        report = refine_asset(
            input_path=glb_path,
            output_dir=out_dir / "game_ready",
            preset_name=args.preset,
            runner=args.runner,
            remote_config=remote_cfg,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
