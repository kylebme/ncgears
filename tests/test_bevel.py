from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import ncgears
import ncgears.bevel as bevel_geometry
from ncgears.bevel import BevelGearPair, TriangleMesh, loft_bevel_mesh
from ncgears.cli import build_parser
from ncgears.result import GearPair


def _fixture_pair(directory: Path, *, modulation: float = 0.08) -> GearPair:
    directory.mkdir(parents=True)
    drive = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]])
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
    phi = np.linspace(0.0, 2.0 * math.pi, 1024, endpoint=False)
    psi = phi - 0.5 * modulation * np.sin(2.0 * phi)
    psi1 = 1.0 - modulation * np.cos(2.0 * phi)
    psi2 = 2.0 * modulation * np.sin(2.0 * phi)
    psi3 = 4.0 * modulation * np.cos(2.0 * phi)
    np.savetxt(
        directory / "transmission.csv",
        np.column_stack((phi, psi, psi1, psi2, psi3)),
        delimiter=",",
        header="phi,psi,psi1,psi2,psi3",
        comments="",
    )
    metadata = {
        "name": "bevel_fixture",
        "topology": "closed",
        "input_mode": "transmission",
        "drive_teeth": 8,
        "driven_teeth": 8,
        "average_angular_ratio": 1.0,
        "domain_start": 0.0,
        "domain_end": 2.0 * math.pi,
        "period": 2.0 * math.pi,
        "cycle_delta": 2.0 * math.pi,
        "center_distance": 12.0,
        "maximum_transmission_error": 1e-5,
        "module": 1.0,
        "pressure_angle_deg": 20.0,
        "addendum_factor": 1.0,
        "dedendum_factor": 1.2,
        "clearance_distance": 0.0,
    }
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return GearPair.load(directory)


def test_bevel_conversion_creates_spherical_involute_solids(tmp_path: Path) -> None:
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
    assert bevel.metadata["bevel_model"] == "spherical_involute_crown_rack_envelope"
    assert bevel.metadata["bevel_planar_outline_role"] == (
        "retained_export_only_not_used_for_3d_flanks"
    )
    assert bevel.face_width == pytest.approx(2.0)
    assert bevel.cone_distance > bevel.face_width
    assert bevel.small_end_scale == pytest.approx(
        1.0 - bevel.face_width / bevel.cone_distance
    )

    for mesh in (bevel.drive_mesh, bevel.driven_mesh):
        radii = np.linalg.norm(mesh.vertices, axis=1)
        assert np.max(radii) == pytest.approx(bevel.cone_distance)
        assert np.min(radii) == pytest.approx(bevel.cone_distance - bevel.face_width)
        assert mesh.signed_volume > 0.0
        assert mesh.volume > 0.0
        assert mesh.surface_area > 0.0
        assert mesh.is_watertight
        assert mesh.boundary_edge_count == 0
        assert mesh.nonmanifold_edge_count == 0

    directions = bevel.drive_spherical_outline
    assert directions.shape[1] == 3
    assert np.linalg.norm(directions, axis=1) == pytest.approx(1.0)
    assert (
        np.ptp(np.arctan2(np.linalg.norm(directions[:, :2], axis=1), directions[:, 2]))
        > 0.1
    )


def test_bevel_assembly_pitch_curves_share_the_instantaneous_generator(
    tmp_path: Path,
) -> None:
    bevel = _fixture_pair(tmp_path / "fixture").to_bevel(
        face_width=2.0,
        mesh_max_error=0.0,
        export_meshes=False,
    )
    for angle in np.linspace(0.0, 2.0 * math.pi, 17):
        drive, driven = bevel.assembled_pitch_directions(float(angle))
        assert drive == pytest.approx(driven, abs=2e-12)
    assert bevel.metadata["maximum_spherical_pitch_coincidence_residual"] < 2e-7
    assert bevel.metadata["maximum_spherical_contact_normal_residual"] < 2e-7
    drive_axis = bevel.drive_assembly_transform[:3, 2]
    driven_axis = bevel.driven_assembly_transform[:3, 2]
    angle = math.degrees(math.acos(float(np.dot(drive_axis, driven_axis))))
    assert angle == pytest.approx(bevel.shaft_angle_deg)


def test_spherical_pitch_curves_have_equal_angular_tooth_pitch(
    tmp_path: Path,
) -> None:
    bevel = _fixture_pair(tmp_path / "fixture").to_bevel(
        face_width=2.0,
        mesh_max_error=0.003,
        export_meshes=False,
    )

    drive_pitch = bevel._construction.drive_curve.length / bevel.drive_teeth
    driven_pitch = bevel._construction.driven_curve.length / bevel.driven_teeth
    assert drive_pitch == pytest.approx(driven_pitch, rel=2e-8)
    assert bevel.cone_distance * drive_pitch == pytest.approx(math.pi)
    assert (
        bevel.metadata["drive_pitch_cone_angle_max_deg"]
        > bevel.metadata["drive_pitch_cone_angle_min_deg"]
    )


def test_circular_limit_has_constant_spherical_pitch_cones(tmp_path: Path) -> None:
    bevel = _fixture_pair(tmp_path / "fixture", modulation=0.0).to_bevel(
        face_width=2.0,
        mesh_max_error=0.004,
        export_meshes=False,
    )

    assert bevel.metadata["drive_pitch_cone_angle_min_deg"] == pytest.approx(45.0)
    assert bevel.metadata["drive_pitch_cone_angle_max_deg"] == pytest.approx(45.0)
    assert bevel.metadata["driven_pitch_cone_angle_min_deg"] == pytest.approx(45.0)
    expected_distance = 0.5 * bevel.drive_teeth / math.sin(math.pi / 4.0)
    assert bevel.cone_distance == pytest.approx(expected_distance, rel=2e-10)


def test_working_flank_satisfies_great_circle_envelope_equations(
    tmp_path: Path,
) -> None:
    bevel = _fixture_pair(tmp_path / "fixture").to_bevel(
        face_width=2.0,
        mesh_max_error=0.003,
        export_meshes=False,
    )
    curve = bevel._construction.drive_curve
    pitch = curve.length / bevel.drive_teeth
    pressure_angle = math.radians(20.0)
    arc = 0.37 * pitch

    def cutter_normal(value: float) -> np.ndarray:
        point, tangent, normal = curve.state(value)
        lam = pitch / 4.0 - value
        shifted = math.cos(lam) * point + math.sin(lam) * tangent
        shifted_tangent = -math.sin(lam) * point + math.cos(lam) * tangent
        cutter_tangent = (
            -math.sin(pressure_angle) * shifted_tangent
            + math.cos(pressure_angle) * normal
        )
        return np.cross(shifted, cutter_tangent)

    flank = bevel_geometry.spherical_involute_point(
        curve,
        arc,
        tooth_phase=0.0,
        flank_sign=1,
        angular_pitch=pitch,
        pressure_angle=pressure_angle,
    )
    step = 1e-6 * pitch
    derivative = (cutter_normal(arc + step) - cutter_normal(arc - step)) / (2.0 * step)
    assert float(np.dot(cutter_normal(arc), flank)) == pytest.approx(0.0, abs=2e-11)
    assert float(np.dot(derivative, flank)) == pytest.approx(0.0, abs=2e-8)


def test_bevel_exports_binary_stl_and_named_obj(tmp_path: Path) -> None:
    bevel = _fixture_pair(tmp_path / "fixture").to_bevel(
        face_width=2.0,
        mesh_max_error=0.0,
    )

    for filename in ("drive.stl", "driven.stl", "pair.obj"):
        assert (bevel.directory / filename).is_file()
    stl = bevel.export_stl(tmp_path / "assembly.stl")
    obj = bevel.export_obj(tmp_path / "assembly.obj")
    triangle_count = bevel.drive_mesh.triangle_count + bevel.driven_mesh.triangle_count
    assert stl.stat().st_size == 84 + 50 * triangle_count
    document = obj.read_text(encoding="utf-8")
    assert "o drive\n" in document
    assert "o driven\n" in document
    assert document.count("\nf ") == triangle_count

    loaded = GearPair.load(bevel.directory)
    assert isinstance(loaded, BevelGearPair)
    assert loaded.drive_mesh.is_watertight
    assert (
        loaded.metadata["drive_mesh_triangle_count"] == bevel.drive_mesh.triangle_count
    )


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
    expected_volume = axial_depth * expected_area * (1.0 + 0.8 + 0.8**2) / 3.0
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
