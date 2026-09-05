"""Small command-line companion to the Python API."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from ._policy import (
    DEFAULT_DXF_MAX_ERROR_MODULES,
    DEFAULT_GIF_FPS,
    DEFAULT_GIF_FRAMES,
    DEFAULT_INPUT_SAMPLES,
    DEFAULT_MESH_MAX_ERROR_MODULES,
    DEFAULT_MODULE,
    DEFAULT_PRESSURE_ANGLE_DEG,
    DEFAULT_SAMPLES_PER_RADIAN,
    DEFAULT_TEETH,
)
from .api import (
    generate_bevel_from_centrode,
    generate_bevel_from_transmission,
    generate_from_centrode,
    generate_from_transmission,
)
from .bevel import BevelGearPair
from .errors import ncgearsError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ncgears",
        description="Generate a verified conjugate noncircular gear pair.",
    )
    parser.add_argument(
        "expression",
        help="SymPy expression in phi: a motion law by default, or r(phi) with --centrode",
    )
    parser.add_argument(
        "--centrode",
        action="store_true",
        help="interpret the expression as the drive pitch radius r(phi)",
    )
    parser.add_argument(
        "--bevel",
        action="store_true",
        help="generate watertight spherical-envelope 3D bevel meshes",
    )
    parser.add_argument(
        "--shaft-angle",
        type=float,
        default=90.0,
        metavar="DEGREES",
        help="intersecting shaft angle for --bevel (default: 90)",
    )
    parser.add_argument(
        "--face-width",
        type=float,
        metavar="MM",
        help="radial bevel face width from the common apex; derived when omitted",
    )
    parser.add_argument(
        "--mesh-max-error",
        type=float,
        default=DEFAULT_MESH_MAX_ERROR_MODULES,
        metavar="MODULES",
        help="maximum spherical curve/cap tessellation deviation in module units",
    )
    parser.add_argument("--name", default="gear_pair")
    parser.add_argument("--teeth", type=int, default=DEFAULT_TEETH)
    parser.add_argument("--module", type=float, default=DEFAULT_MODULE)
    parser.add_argument(
        "--pressure-angle", type=float, default=DEFAULT_PRESSURE_ANGLE_DEG
    )
    clearance = parser.add_mutually_exclusive_group()
    clearance.add_argument(
        "--clearance",
        type=float,
        default=0.0,
        help="inward offset of each gear face, normalized by module",
    )
    clearance.add_argument(
        "--max-backlash",
        type=float,
        dest="max_backlash_deg",
        metavar="DEGREES",
        help="size clearance for this maximum driven-gear backlash",
    )
    parser.add_argument(
        "--root-clearance",
        type=float,
        default=0.0,
        help="normal offset of cutter-generated roots, normalized by module",
    )
    parser.add_argument("--open", action="store_true", dest="open_")
    parser.add_argument("--drive-start", type=float, default=0.0)
    parser.add_argument("--drive-end", type=float, default=2.0 * math.pi)
    parser.add_argument("--period", type=float, default=2.0 * math.pi)
    parser.add_argument(
        "--center-distance",
        type=float,
        help="centrode reference distance, in the expression's radius units",
    )
    parser.add_argument(
        "--cycle-delta",
        type=float,
        default=2.0 * math.pi,
        help="target mate advance for a centrode with solved center distance",
    )
    parser.add_argument("--samples", type=int, default=DEFAULT_INPUT_SAMPLES)
    parser.add_argument(
        "--samples-per-radian", type=int, default=DEFAULT_SAMPLES_PER_RADIAN
    )
    parser.add_argument("--output", type=Path, default=Path("out"))
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="open an interactive Matplotlib plot with a motion slider",
    )
    parser.add_argument(
        "--gif",
        nargs="?",
        const=True,
        type=Path,
        metavar="PATH",
        help="render an animated GIF, optionally to PATH",
    )
    parser.add_argument("--gif-frames", type=int, default=DEFAULT_GIF_FRAMES)
    parser.add_argument("--gif-fps", type=int, default=DEFAULT_GIF_FPS)
    parser.add_argument("--svg", type=Path, help="also export an assembled SVG")
    parser.add_argument("--dxf", type=Path, help="also export an assembled DXF")
    parser.add_argument("--stl", type=Path, help="export an assembled bevel STL")
    parser.add_argument("--obj", type=Path, help="export an assembled bevel OBJ")
    parser.add_argument(
        "--dxf-max-error",
        type=float,
        default=DEFAULT_DXF_MAX_ERROR_MODULES,
        metavar="MODULES",
        help="maximum DXF outline deviation in module units",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    common = {
        "name": args.name,
        "teeth": args.teeth,
        "module": args.module,
        "pressure_angle_deg": args.pressure_angle,
        "clearance": args.clearance,
        "root_clearance": args.root_clearance,
        "max_backlash_deg": args.max_backlash_deg,
        "drive_start": args.drive_start,
        "drive_end": args.drive_end,
        "period": args.period,
        "open_": args.open_,
        "samples": args.samples,
        "samples_per_radian": args.samples_per_radian,
        "output_directory": args.output,
        "render": args.render,
        "plot": args.plot,
    }
    try:
        if args.centrode:
            function = (
                generate_bevel_from_centrode
                if args.bevel
                else generate_from_centrode
            )
            bevel = (
                {
                    "shaft_angle_deg": args.shaft_angle,
                    "face_width": args.face_width,
                    "mesh_max_error": args.mesh_max_error,
                }
                if args.bevel
                else {}
            )
            pair = function(
                args.expression,
                reference_center_distance=args.center_distance,
                target_cycle_delta=args.cycle_delta,
                **bevel,
                **common,
            )
        else:
            if args.center_distance is not None:
                raise ValueError("--center-distance requires --centrode")
            function = (
                generate_bevel_from_transmission
                if args.bevel
                else generate_from_transmission
            )
            bevel = (
                {
                    "shaft_angle_deg": args.shaft_angle,
                    "face_width": args.face_width,
                    "mesh_max_error": args.mesh_max_error,
                }
                if args.bevel
                else {}
            )
            pair = function(args.expression, **bevel, **common)
        if args.svg:
            pair.export_svg(args.svg)
        if args.dxf:
            pair.export_dxf(args.dxf, max_error=args.dxf_max_error)
        if args.stl or args.obj:
            if not isinstance(pair, BevelGearPair):
                raise ValueError("--stl and --obj require --bevel")
            if args.stl:
                pair.export_stl(args.stl)
            if args.obj:
                pair.export_obj(args.obj)
        if args.gif:
            pair.render_gif(
                None if args.gif is True else args.gif,
                frames=args.gif_frames,
                fps=args.gif_fps,
            )
    except (ncgearsError, ValueError, RuntimeError, OSError) as error:
        parser.exit(2, f"ncgears: error: {error}\n")

    print(pair.summary())
    print(f"Files: {pair.directory}")
    return 0
