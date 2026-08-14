from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import ncgears
from ncgears.bevel import BevelGearPair, TriangleMesh, loft_bevel_mesh
from ncgears.cli import build_parser
from ncgears.result import GearPair


def _fixture_pair(directory: Path) -> GearPair:
    directory.mkdir(parents=True)
    drive = np.array(
        [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]]
    )
    driven = 0.5 * drive
    np.savetxt(
        directory / "drive.csv",
        drive,
        delimiter=",",
        header="x,y",
        comments="",
    )
    np.savetxt(
        directory / "driven.csv",
        driven,
        delimiter=",",
        header="x,y",
        comments="",
    )
    metadata = {
        "name": "bevel_fixture",
        "topology": "closed",
        "input_mode": "transmission",
        "drive_teeth": 16,
        "driven_teeth": 8,
        "average_angular_ratio": 2.0,
        "center_distance": 12.0,
        "maximum_transmission_error": 1e-5,
        "module": 1.0,
    }
    (directory / "metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    return GearPair.load(directory)


def test_bevel_conversion_creates_watertight_tapered_solids(tmp_path: Path) -> None:
    pair = _fixture_pair(tmp_path / "fixture")

    bevel = pair.to_bevel(
        shaft_angle_deg=90.0,
        face_width=2.0,
        mesh_max_error=0.0,
        export_meshes=False,
    )

    assert isinstance(bevel, BevelGearPair)
    assert bevel.metadata["gear_geometry"] == "noncircular_bevel"
    assert bevel.metadata["dimensionality"] == 3
    assert bevel.metadata["bevel_model"] == "straight_tooth_conical_loft"
    assert bevel.face_width == pytest.approx(2.0)
    assert bevel.cone_distance == pytest.approx(math.hypot(8.0, 4.0))
    assert bevel.small_end_scale == pytest.approx(
        1.0 - bevel.face_width / bevel.cone_distance
    )

    for mesh in (bevel.drive_mesh, bevel.driven_mesh):
        assert mesh.vertices.shape == (8, 3)
        assert mesh.faces.shape == (12, 3)
        assert mesh.signed_volume > 0.0
        assert mesh.volume > 0.0
        assert mesh.surface_area > 0.0
        assert mesh.is_watertight
        assert mesh.boundary_edge_count == 0
        assert mesh.nonmanifold_edge_count == 0

    drive_small = bevel.drive_mesh.vertices[4:, :2]
    assert drive_small == pytest.approx(
        bevel.small_end_scale * bevel.drive_mesh.vertices[:4, :2]
    )


def test_bevel_assembly_places_both_pitch_cones_on_common_generator(
    tmp_path: Path,
) -> None:
    bevel = _fixture_pair(tmp_path / "fixture").to_bevel(
        face_width=2.0,
        mesh_max_error=0.0,
        export_meshes=False,
    )
    drive_radius = float(bevel.metadata["drive_large_end_pitch_radius"])
    driven_radius = float(bevel.metadata["driven_large_end_pitch_radius"])
    drive_angle = math.radians(
        float(bevel.metadata["drive_pitch_cone_angle_deg"])
    )
    driven_angle = math.radians(
        float(bevel.metadata["driven_pitch_cone_angle_deg"])
    )

    drive_large = bevel.drive_assembly_transform @ np.array(
        [drive_radius, 0.0, 0.0, 1.0]
    )
    driven_large = bevel.driven_assembly_transform @ np.array(
        [-driven_radius, 0.0, 0.0, 1.0]
    )
    drive_small = bevel.drive_assembly_transform @ np.array(
        [
            bevel.small_end_scale * drive_radius,
            0.0,
            bevel.face_width * math.cos(drive_angle),
            1.0,
        ]
    )
    driven_small = bevel.driven_assembly_transform @ np.array(
        [
            -bevel.small_end_scale * driven_radius,
            0.0,
            bevel.face_width * math.cos(driven_angle),
            1.0,
        ]
    )

    assert drive_large == pytest.approx(driven_large)
    assert drive_small == pytest.approx(driven_small)
    drive_axis = bevel.drive_assembly_transform[:3, 2]
    driven_axis = bevel.driven_assembly_transform[:3, 2]
    angle = math.degrees(math.acos(float(np.dot(drive_axis, driven_axis))))
    assert angle == pytest.approx(bevel.shaft_angle_deg)


def test_bevel_exports_binary_stl_and_named_obj(tmp_path: Path) -> None:
    bevel = _fixture_pair(tmp_path / "fixture").to_bevel(
        face_width=2.0,
        mesh_max_error=0.0,
    )

    for filename in ("drive.stl", "driven.stl", "pair.obj"):
        assert (bevel.directory / filename).is_file()
    stl = bevel.export_stl(tmp_path / "assembly.stl")
    obj = bevel.export_obj(tmp_path / "assembly.obj")
    triangle_count = (
        bevel.drive_mesh.triangle_count + bevel.driven_mesh.triangle_count
    )
    assert stl.stat().st_size == 84 + 50 * triangle_count
    document = obj.read_text(encoding="utf-8")
    assert "o drive\n" in document
    assert "o driven\n" in document
    assert document.count("\nf ") == triangle_count

    loaded = GearPair.load(bevel.directory)
    assert isinstance(loaded, BevelGearPair)
    assert loaded.drive_mesh.is_watertight
    assert loaded.metadata["drive_mesh_triangle_count"] == 12


def test_concave_outline_lofts_without_filling_the_notch() -> None:
    outline = np.array(
        [
            [0.0, 0.0],
            [3.0, 0.0],
            [3.0, 1.0],
            [1.0, 1.0],
            [1.0, 3.0],
            [0.0, 3.0],
            [0.0, 0.0],
        ]
    )

    mesh = loft_bevel_mesh(
        outline,
        cone_angle_deg=45.0,
        face_width=1.0,
        cone_distance=5.0,
    )

    expected_area = 5.0
    axial_depth = math.sqrt(0.5)
    expected_volume = (
        axial_depth
        * expected_area
        * (1.0 + 0.8 + 0.8**2)
        / 3.0
    )
    assert mesh.is_watertight
    assert mesh.volume == pytest.approx(expected_volume)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"shaft_angle_deg": 0.0}, "shaft_angle_deg"),
        ({"shaft_angle_deg": 180.0}, "shaft_angle_deg"),
        ({"face_width": 0.0}, "face_width"),
        ({"face_width": 100.0}, "cone distance"),
        ({"mesh_max_error": -0.1}, "mesh_max_error"),
    ],
)
def test_invalid_bevel_parameters_are_rejected(
    options: dict[str, float], message: str, tmp_path: Path
) -> None:
    pair = _fixture_pair(tmp_path / "fixture")

    with pytest.raises(ValueError, match=message):
        pair.to_bevel(export_meshes=False, **options)


def test_open_pair_cannot_define_bevel_pitch_cones(tmp_path: Path) -> None:
    pair = _fixture_pair(tmp_path / "fixture")
    pair = GearPair(
        directory=pair.directory,
        drive_outline=pair.drive_outline,
        driven_outline=pair.driven_outline,
        metadata={**pair.metadata, "topology": "open"},
    )

    with pytest.raises(ValueError, match="closed pair"):
        pair.to_bevel(export_meshes=False)


def test_bevel_generation_frontend_converts_planar_result(tmp_path: Path) -> None:
    pair = _fixture_pair(tmp_path / "fixture")

    with patch("ncgears.api.generate_from_transmission", return_value=pair) as generate:
        result = ncgears.generate_bevel(
            "phi - 0.05*sin(2*phi)",
            name="bevel_pair",
            face_width=2.0,
            mesh_max_error=0.0,
            export_meshes=False,
        )

    assert isinstance(result, BevelGearPair)
    generate.assert_called_once()
    assert generate.call_args.args == ("phi - 0.05*sin(2*phi)",)
    assert generate.call_args.kwargs["name"] == "bevel_pair"
    assert generate.call_args.kwargs["teeth"] == 16


def test_cli_exposes_bevel_and_mesh_options() -> None:
    args = build_parser().parse_args(
        [
            "phi",
            "--bevel",
            "--shaft-angle",
            "60",
            "--face-width",
            "4",
            "--mesh-max-error",
            "0.002",
            "--stl",
            "pair.stl",
            "--obj",
            "pair.obj",
        ]
    )

    assert args.bevel is True
    assert args.shaft_angle == 60.0
    assert args.face_width == 4.0
    assert args.mesh_max_error == 0.002
    assert args.stl == Path("pair.stl")
    assert args.obj == Path("pair.obj")


def test_triangle_mesh_rejects_invalid_indices() -> None:
    vertices = np.zeros((4, 3))
    faces = np.array([[0, 1, 4], [0, 2, 1], [0, 3, 2], [1, 2, 3]])

    with pytest.raises(ValueError, match="outside"):
        TriangleMesh(vertices, faces)
