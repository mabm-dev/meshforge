"""CLI principal de MeshForge."""

import argparse
import json
import sys

from meshforge.pipeline import inspect_mesh, plan_refinement
from meshforge.presets import PRESETS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meshforge",
        description="MeshForge: convierte salidas high-poly de TRELLIS.2 en assets Game-Ready.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Muestra metricas de un GLB/OBJ/FBX.")
    p_inspect.add_argument("input", help="Ruta al archivo 3D.")

    p_plan = sub.add_parser("plan", help="Calcula el plan de refinado para un preset.")
    p_plan.add_argument("input", help="Ruta al archivo 3D high-poly.")
    p_plan.add_argument(
        "--preset",
        default="unity_architecture",
        choices=list(PRESETS.keys()),
        help="Perfil de salida (por defecto: unity_architecture).",
    )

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

    return 1


if __name__ == "__main__":
    sys.exit(main())
