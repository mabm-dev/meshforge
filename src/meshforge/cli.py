"""CLI principal de MeshForge."""

import argparse
import json
import sys
from pathlib import Path

from meshforge.comfy_launcher import DEFAULT_COMFY_URL, TrellisF2Config, run_trellis_generation
from meshforge.pipeline import inspect_mesh, plan_refinement, refine_asset
from meshforge.presets import PRESETS
from meshforge.remote_runner import DEFAULT_REMOTE_BLENDER, DEFAULT_SSH_HOST, DEFAULT_SSH_KEY, RemoteTowerConfig


DEFAULT_TEMPLATE = Path(__file__).resolve().parents[2] / "workflows" / "trellis2_una_imagen_api.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meshforge",
        description="MeshForge: lanza TRELLIS.2 y/o convierte sus salidas high-poly en assets Game-Ready.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Muestra metricas de un GLB/OBJ/FBX.")
    p_inspect.add_argument("input", help="Ruta al archivo 3D.")

    p_plan = sub.add_parser("plan", help="Calcula el plan de refinado para un preset.")
    p_plan.add_argument("input", help="Ruta al archivo 3D high-poly.")
    p_plan.add_argument("--preset", default="unity_architecture", choices=list(PRESETS.keys()))

    p_refine = sub.add_parser("refine", help="Ejecuta el pipeline High-Poly -> Game-Ready (por defecto en la torre por SSH).")
    p_refine.add_argument("input", help="Ruta local al GLB/OBJ/FBX (o nombre base si usas --remote-input).")
    p_refine.add_argument("-o", "--out", default=None, help="Carpeta de salida (por defecto: output/<nombre>).")
    p_refine.add_argument("--preset", default="unity_architecture", choices=list(PRESETS.keys()))
    p_refine.add_argument("--runner", choices=("ssh", "local"), default="ssh", help="Donde ejecutar Blender (por defecto: ssh en la torre).")
    p_refine.add_argument("--ssh-host", default=DEFAULT_SSH_HOST, help=f"Host SSH de la torre (por defecto: {DEFAULT_SSH_HOST}).")
    p_refine.add_argument("--ssh-key", default=DEFAULT_SSH_KEY, help="Clave privada SSH hacia la torre.")
    p_refine.add_argument("--remote-input", default=None, help="Ruta ya existente del GLB en la torre (evita subirlo por SCP).")
    p_refine.add_argument("--faces", type=int, default=None, help="Sobrescribir objetivo de triangulos.")
    p_refine.add_argument("--tex-size", type=int, default=None, help="Resolucion de texturas PBR (1024, 2048).")
    p_refine.add_argument("--height-m", type=float, default=None, help="Normalizar altura final en metros.")
    p_refine.add_argument("--blender", default=None, help=f"Ruta explicita a blender.exe (remoto por defecto: {DEFAULT_REMOTE_BLENDER}).")
    p_refine.add_argument("--cpu", action="store_true", help="Forzar Cycles en CPU en vez de GPU.")

    p_gen = sub.add_parser("generate", help="Lanza TRELLIS.2 (Receta F2) en ComfyUI de la torre y aplica refine.")
    p_gen.add_argument("image", help="Imagen de entrada (PNG/JPG/WEBP).")
    p_gen.add_argument("-o", "--out", default=None, help="Carpeta de salida.")
    p_gen.add_argument("--preset", default="unity_architecture", choices=list(PRESETS.keys()))
    p_gen.add_argument("--comfy-url", default=DEFAULT_COMFY_URL, help="URL de ComfyUI en la torre.")
    p_gen.add_argument("--weights", choices=("bf16", "int8_convrot"), default="bf16")
    p_gen.add_argument("--seed", type=int, default=56)
    p_gen.add_argument("--skip-refine", action="store_true", help="Solo generar y descargar el High-Poly de TRELLIS.2.")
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
        stats = inspect_mesh(args.input)
        print(json.dumps(stats.__dict__, indent=2, ensure_ascii=False))
        return 0

    if args.command == "plan":
        plan = plan_refinement(args.input, args.preset)
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    if args.command == "refine":
        out_dir = Path(args.out) if args.out else Path("output") / Path(args.input).stem
        remote_cfg = RemoteTowerConfig(
            ssh_host=args.ssh_host,
            ssh_key=args.ssh_key,
            remote_input_path=args.remote_input,
        )
        report = refine_asset(
            input_path=args.input,
            output_dir=out_dir,
            preset_name=args.preset,
            runner=args.runner,
            target_faces=args.faces,
            texture_size=args.tex_size,
            target_height_m=args.height_m,
            blender_path=args.blender,
            remote_config=remote_cfg,
            prefer_gpu=not args.cpu,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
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
