"""Three-dimensional straight-tooth noncircular bevel gear models.

The verified two-dimensional gear boundaries form the large-end sections of
similar conical solids.  Moving toward the common pitch-cone apex scales every
boundary point by the same factor, which gives a ruled, straight-tooth bevel
model while retaining the generated noncircular tooth geometry.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from shapely import constrained_delaunay_triangles
from shapely.geometry import Polygon

from ._policy import DEFAULT_MESH_MAX_ERROR_MODULES
from .result import GearPair, GearSelection

if TYPE_CHECKING:
    from collections.abc import Iterable

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class TriangleMesh:
    """Indexed triangle mesh with lightweight validation and CAD exports."""

    vertices: FloatArray
    faces: IntArray

    def __post_init__(self) -> None:
        vertices = np.array(self.vertices, dtype=float, copy=True)
        faces = np.array(self.faces, dtype=np.int64, copy=True)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("mesh vertices must have shape (N, 3)")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("mesh faces must have shape (M, 3)")
        if len(vertices) < 4 or len(faces) < 4:
            raise ValueError("a solid mesh needs at least four vertices and faces")
        if not np.all(np.isfinite(vertices)):
            raise ValueError("mesh vertices must be finite")
        if np.any(faces < 0) or np.any(faces >= len(vertices)):
            raise ValueError("mesh face index is outside the vertex array")
        if np.any(
            (faces[:, 0] == faces[:, 1])
            | (faces[:, 1] == faces[:, 2])
            | (faces[:, 2] == faces[:, 0])
        ):
            raise ValueError("mesh contains a face with repeated vertices")
        vertices.setflags(write=False)
        faces.setflags(write=False)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)

    @property
    def triangle_count(self) -> int:
        return len(self.faces)

    @property
    def signed_volume(self) -> float:
        triangles = self.vertices[self.faces]
        cross = np.cross(triangles[:, 1], triangles[:, 2])
        return float(np.einsum("ij,ij->i", triangles[:, 0], cross).sum() / 6.0)

    @property
    def volume(self) -> float:
        return abs(self.signed_volume)

    @property
    def surface_area(self) -> float:
        triangles = self.vertices[self.faces]
        cross = np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        )
        return float(0.5 * np.linalg.norm(cross, axis=1).sum())

    @property
    def boundary_edge_count(self) -> int:
        _, counts = self._edge_counts()
        return int(np.count_nonzero(counts == 1))

    @property
    def nonmanifold_edge_count(self) -> int:
        _, counts = self._edge_counts()
        return int(np.count_nonzero(counts > 2))

    @property
    def is_watertight(self) -> bool:
        _, counts = self._edge_counts()
        return bool(len(counts) and np.all(counts == 2))

    def _edge_counts(self) -> tuple[IntArray, IntArray]:
        edges = np.vstack(
            (
                self.faces[:, (0, 1)],
                self.faces[:, (1, 2)],
                self.faces[:, (2, 0)],
            )
        )
        edges.sort(axis=1)
        return np.unique(edges, axis=0, return_counts=True)

    def transformed(self, matrix: FloatArray) -> TriangleMesh:
        """Return a copy transformed by a 4x4 homogeneous matrix."""

        transform = np.asarray(matrix, dtype=float)
        if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
            raise ValueError("mesh transform must be a finite 4x4 matrix")
        homogeneous = np.column_stack((self.vertices, np.ones(len(self.vertices))))
        vertices = (transform @ homogeneous.T).T[:, :3]
        faces = self.faces
        if np.linalg.det(transform[:3, :3]) < 0.0:
            faces = faces[:, (0, 2, 1)]
        return TriangleMesh(vertices, faces)

    @classmethod
    def combine(cls, meshes: Iterable[TriangleMesh]) -> TriangleMesh:
        """Combine meshes without changing their coordinates."""

        vertices: list[FloatArray] = []
        faces: list[IntArray] = []
        offset = 0
        for mesh in meshes:
            vertices.append(mesh.vertices)
            faces.append(mesh.faces + offset)
            offset += len(mesh.vertices)
        if not vertices:
            raise ValueError("at least one mesh is required")
        return cls(np.vstack(vertices), np.vstack(faces))

    def export_stl(self, output: str | Path, *, name: str = "ncgears") -> Path:
        """Write a binary STL. Coordinates are expressed in millimetres."""

        path = Path(output).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        label = name.encode("ascii", errors="replace")[:80]
        header = label.ljust(80, b" ")
        data = bytearray(struct.pack("<80sI", header, len(self.faces)))
        triangles = self.vertices[self.faces]
        for triangle in triangles:
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            length = float(np.linalg.norm(normal))
            if length > 0.0:
                normal /= length
            values = (*normal, *triangle[0], *triangle[1], *triangle[2])
            data.extend(struct.pack("<12fH", *values, 0))
        path.write_bytes(data)
        return path.resolve()


def _closed_polygon(
    outline: FloatArray,
    *,
    maximum_error: float,
) -> tuple[Polygon, FloatArray]:
    points = np.asarray(outline, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4:
        raise ValueError("a bevel section needs a closed (N, 2) outline")
    if not np.all(np.isfinite(points)):
        raise ValueError("bevel section coordinates must be finite")
    if np.allclose(points[0], points[-1]):
        points = points[:-1]
    polygon = Polygon(points)
    if not polygon.is_valid or polygon.is_empty or len(polygon.interiors):
        raise ValueError("bevel sections must be valid, hole-free polygons")
    if maximum_error > 0.0:
        polygon = polygon.simplify(maximum_error, preserve_topology=True)
    if polygon.geom_type != "Polygon" or polygon.is_empty:
        raise ValueError("mesh simplification did not retain one solid section")
    points = np.asarray(polygon.exterior.coords[:-1], dtype=float)
    if not polygon.exterior.is_ccw:
        points = points[::-1].copy()
        polygon = Polygon(points)
    return polygon, points


def _cap_faces(polygon: Polygon, points: FloatArray) -> IntArray:
    triangles = constrained_delaunay_triangles(polygon)
    lookup = {tuple(point): index for index, point in enumerate(points)}
    scale = max(1.0, float(np.max(np.abs(points))))
    tolerance = 128.0 * np.finfo(float).eps * scale
    faces: list[tuple[int, int, int]] = []
    for triangle in triangles.geoms:
        coordinates = np.asarray(triangle.exterior.coords[:3], dtype=float)
        indices: list[int] = []
        for coordinate in coordinates:
            index = lookup.get(tuple(coordinate))
            if index is None:
                distances = np.linalg.norm(points - coordinate, axis=1)
                index = int(np.argmin(distances))
                if distances[index] > tolerance:
                    raise RuntimeError(
                        "constrained triangulation introduced an unmapped vertex"
                    )
            indices.append(index)
        a, b, c = indices
        first = points[b] - points[a]
        second = points[c] - points[a]
        cross = first[0] * second[1] - first[1] * second[0]
        faces.append((a, b, c) if cross > 0.0 else (a, c, b))
    if not faces:
        raise RuntimeError("could not triangulate the bevel end section")
    return np.asarray(faces, dtype=np.int64)


def loft_bevel_mesh(
    outline: FloatArray,
    *,
    cone_angle_deg: float,
    face_width: float,
    cone_distance: float,
    maximum_error: float = 0.0,
) -> TriangleMesh:
    """Loft a closed large-end outline toward its pitch-cone apex.

    ``face_width`` is measured along the pitch-cone generator. The local
    positive z-axis points from the large end toward the apex.
    """

    angle = math.radians(cone_angle_deg)
    if not 0.0 < angle < 0.5 * math.pi:
        raise ValueError("cone_angle_deg must be between 0 and 90 degrees")
    if not math.isfinite(face_width) or face_width <= 0.0:
        raise ValueError("face_width must be finite and positive")
    if not math.isfinite(cone_distance) or face_width >= cone_distance:
        raise ValueError("face_width must be smaller than the cone distance")
    if not math.isfinite(maximum_error) or maximum_error < 0.0:
        raise ValueError("maximum_error must be finite and nonnegative")

    polygon, points = _closed_polygon(outline, maximum_error=maximum_error)
    cap = _cap_faces(polygon, points)
    count = len(points)
    scale = 1.0 - face_width / cone_distance
    axial_depth = face_width * math.cos(angle)
    vertices = np.vstack(
        (
            np.column_stack((points, np.zeros(count))),
            np.column_stack((scale * points, np.full(count, axial_depth))),
        )
    )

    next_indices = (np.arange(count, dtype=np.int64) + 1) % count
    current = np.arange(count, dtype=np.int64)
    side_a = np.column_stack((current, next_indices, next_indices + count))
    side_b = np.column_stack((current, next_indices + count, current + count))
    large_cap = cap[:, (0, 2, 1)]
    small_cap = cap + count
    faces = np.vstack((large_cap, small_cap, side_a, side_b))
    mesh = TriangleMesh(vertices, faces)
    if mesh.signed_volume < 0.0:
        mesh = TriangleMesh(mesh.vertices, mesh.faces[:, (0, 2, 1)])
    if not mesh.is_watertight:
        raise RuntimeError("bevel loft did not produce a watertight manifold mesh")
    return mesh


def _pitch_geometry(
    pair: GearPair,
    *,
    shaft_angle_deg: float,
    face_width: float | None,
    mesh_max_error: float,
) -> dict[str, Any]:
    if pair.metadata.get("topology", "closed") != "closed":
        raise ValueError(
            "bevel generation requires a closed pair with defined complete "
            "drive and driven tooth counts"
        )
    if not math.isfinite(shaft_angle_deg) or not 0.0 < shaft_angle_deg < 180.0:
        raise ValueError("shaft_angle_deg must be between 0 and 180 degrees")
    if not math.isfinite(mesh_max_error) or mesh_max_error < 0.0:
        raise ValueError("mesh_max_error must be finite and nonnegative")

    shaft_angle = math.radians(shaft_angle_deg)
    tooth_ratio = pair.driven_teeth / pair.drive_teeth
    drive_angle = math.atan2(
        math.sin(shaft_angle), tooth_ratio + math.cos(shaft_angle)
    )
    driven_angle = shaft_angle - drive_angle
    if not (
        0.0 < drive_angle < 0.5 * math.pi
        and 0.0 < driven_angle < 0.5 * math.pi
    ):
        raise ValueError(
            "shaft angle and tooth ratio do not define two external pitch cones "
            "smaller than 90 degrees"
        )

    module = float(pair.metadata["module"])
    drive_radius = 0.5 * module * pair.drive_teeth
    driven_radius = 0.5 * module * pair.driven_teeth
    drive_distance = drive_radius / math.sin(drive_angle)
    driven_distance = driven_radius / math.sin(driven_angle)
    cone_distance = 0.5 * (drive_distance + driven_distance)
    if not math.isclose(
        drive_distance,
        driven_distance,
        rel_tol=1e-10,
        abs_tol=1e-10 * max(1.0, cone_distance),
    ):
        raise RuntimeError("the two pitch cones do not meet at a common apex")
    resolved_width = (
        min(10.0 * module, cone_distance / 3.0)
        if face_width is None
        else float(face_width)
    )
    if not math.isfinite(resolved_width) or resolved_width <= 0.0:
        raise ValueError("face_width must be finite and positive")
    if resolved_width >= cone_distance:
        raise ValueError(
            f"face_width must be smaller than cone distance {cone_distance:.6g}"
        )

    small_end_scale = 1.0 - resolved_width / cone_distance
    cosine = math.cos(shaft_angle)
    sine = math.sin(shaft_angle)
    drive_apex_height = cone_distance * math.cos(drive_angle)
    driven_apex_height = cone_distance * math.cos(driven_angle)
    drive_transform = np.eye(4)
    drive_transform[:3, 3] = (0.0, 0.0, -drive_apex_height)
    driven_transform = np.array(
        [
            [cosine, 0.0, -sine, sine * driven_apex_height],
            [0.0, 1.0, 0.0, 0.0],
            [sine, 0.0, cosine, -cosine * driven_apex_height],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    return {
        "gear_geometry": "noncircular_bevel",
        "dimensionality": 3,
        "bevel_model": "straight_tooth_conical_loft",
        "bevel_reference_section": "large_end",
        "shaft_angle_deg": shaft_angle_deg,
        "drive_pitch_cone_angle_deg": math.degrees(drive_angle),
        "driven_pitch_cone_angle_deg": math.degrees(driven_angle),
        "drive_large_end_pitch_radius": drive_radius,
        "driven_large_end_pitch_radius": driven_radius,
        "cone_distance": cone_distance,
        "face_width": resolved_width,
        "face_width_to_cone_distance": resolved_width / cone_distance,
        "small_end_scale": small_end_scale,
        "mesh_max_error_module_fraction": mesh_max_error,
        "mesh_max_error_distance": mesh_max_error * module,
        "mesh_units": "millimetres",
        "drive_assembly_transform": drive_transform.tolist(),
        "driven_assembly_transform": driven_transform.tolist(),
        "bevel_conjugacy_basis": (
            "verified large-end planar conjugate sections with radial similarity "
            "along the common pitch-cone generator"
        ),
        "bevel_geometry_verification": "watertight_oriented_manifold_mesh",
        "bevel_source_verification": "large_end_planar_pair",
        "bevel_manufacturing_note": (
            "Straight-tooth conical loft; validate tooth bearing, strength, and "
            "process-specific allowances before manufacture"
        ),
    }


@dataclass(frozen=True)
class BevelGearPair(GearPair):
    """A noncircular pair with watertight three-dimensional bevel meshes."""

    @property
    def shaft_angle_deg(self) -> float:
        return float(self.metadata["shaft_angle_deg"])

    @property
    def face_width(self) -> float:
        return float(self.metadata["face_width"])

    @property
    def cone_distance(self) -> float:
        return float(self.metadata["cone_distance"])

    @property
    def small_end_scale(self) -> float:
        return float(self.metadata["small_end_scale"])

    @property
    def drive_assembly_transform(self) -> FloatArray:
        return np.asarray(self.metadata["drive_assembly_transform"], dtype=float)

    @property
    def driven_assembly_transform(self) -> FloatArray:
        return np.asarray(self.metadata["driven_assembly_transform"], dtype=float)

    @cached_property
    def drive_mesh(self) -> TriangleMesh:
        return loft_bevel_mesh(
            self.drive_outline,
            cone_angle_deg=float(self.metadata["drive_pitch_cone_angle_deg"]),
            face_width=self.face_width,
            cone_distance=self.cone_distance,
            maximum_error=float(self.metadata["mesh_max_error_distance"]),
        )

    @cached_property
    def driven_mesh(self) -> TriangleMesh:
        return loft_bevel_mesh(
            self.driven_outline,
            cone_angle_deg=float(self.metadata["driven_pitch_cone_angle_deg"]),
            face_width=self.face_width,
            cone_distance=self.cone_distance,
            maximum_error=float(self.metadata["mesh_max_error_distance"]),
        )

    @cached_property
    def assembled_drive_mesh(self) -> TriangleMesh:
        return self.drive_mesh.transformed(self.drive_assembly_transform)

    @cached_property
    def assembled_driven_mesh(self) -> TriangleMesh:
        return self.driven_mesh.transformed(self.driven_assembly_transform)

    def _selected_meshes(
        self,
        gear: GearSelection,
        *,
        assembled: bool,
    ) -> dict[str, TriangleMesh]:
        drive = self.assembled_drive_mesh if assembled else self.drive_mesh
        driven = self.assembled_driven_mesh if assembled else self.driven_mesh
        if gear == "drive":
            return {"drive": drive}
        if gear == "driven":
            return {"driven": driven}
        if gear == "pair":
            return {"drive": drive, "driven": driven}
        raise ValueError("gear must be 'drive', 'driven', or 'pair'")

    def export_stl(
        self,
        output: str | Path,
        *,
        gear: GearSelection = "pair",
        assembled: bool | None = None,
    ) -> Path:
        """Export one local gear or the assembled pair as binary STL."""

        place = gear == "pair" if assembled is None else assembled
        meshes = self._selected_meshes(gear, assembled=place)
        mesh = TriangleMesh.combine(meshes.values())
        return mesh.export_stl(output, name=f"{self.metadata['name']}-{gear}")

    def export_obj(
        self,
        output: str | Path,
        *,
        gear: GearSelection = "pair",
        assembled: bool | None = None,
    ) -> Path:
        """Export indexed meshes with named objects as a Wavefront OBJ."""

        place = gear == "pair" if assembled is None else assembled
        meshes = self._selected_meshes(gear, assembled=place)
        path = Path(output).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# ncgears noncircular bevel gear; coordinates in millimetres"]
        offset = 1
        for label, mesh in meshes.items():
            lines.append(f"o {label}")
            lines.extend(
                f"v {x:.12g} {y:.12g} {z:.12g}" for x, y, z in mesh.vertices
            )
            lines.extend(
                f"f {a + offset} {b + offset} {c + offset}"
                for a, b, c in mesh.faces
            )
            offset += len(mesh.vertices)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path.resolve()

    def summary(self) -> str:
        summary = super().summary()
        return (
            f"{summary}, {self.shaft_angle_deg:.6g}° shaft angle, "
            f"{self.face_width:.6g} mm bevel face width"
        )


def bevel_pair_from_planar(
    pair: GearPair,
    *,
    shaft_angle_deg: float = 90.0,
    face_width: float | None = None,
    mesh_max_error: float = DEFAULT_MESH_MAX_ERROR_MODULES,
    export_meshes: bool = True,
) -> BevelGearPair:
    """Convert a generated planar pair into a straight-tooth bevel pair."""

    bevel = _pitch_geometry(
        pair,
        shaft_angle_deg=shaft_angle_deg,
        face_width=face_width,
        mesh_max_error=mesh_max_error,
    )
    metadata = {**pair.metadata, **bevel}
    result = BevelGearPair(
        directory=pair.directory,
        drive_outline=pair.drive_outline,
        driven_outline=pair.driven_outline,
        metadata=metadata,
        generator_log=pair.generator_log,
    )
    drive_mesh = result.drive_mesh
    driven_mesh = result.driven_mesh
    metadata.update(
        {
            "drive_mesh_vertex_count": len(drive_mesh.vertices),
            "driven_mesh_vertex_count": len(driven_mesh.vertices),
            "drive_mesh_triangle_count": drive_mesh.triangle_count,
            "driven_mesh_triangle_count": driven_mesh.triangle_count,
            "drive_mesh_volume": drive_mesh.volume,
            "driven_mesh_volume": driven_mesh.volume,
            "drive_mesh_watertight": drive_mesh.is_watertight,
            "driven_mesh_watertight": driven_mesh.is_watertight,
            "drive_mesh_outward_oriented": drive_mesh.signed_volume > 0.0,
            "driven_mesh_outward_oriented": driven_mesh.signed_volume > 0.0,
            "drive_mesh_boundary_edge_count": drive_mesh.boundary_edge_count,
            "driven_mesh_boundary_edge_count": driven_mesh.boundary_edge_count,
            "drive_mesh_nonmanifold_edge_count": drive_mesh.nonmanifold_edge_count,
            "driven_mesh_nonmanifold_edge_count": (
                driven_mesh.nonmanifold_edge_count
            ),
        }
    )
    result = BevelGearPair(
        directory=pair.directory,
        drive_outline=pair.drive_outline,
        driven_outline=pair.driven_outline,
        metadata=metadata,
        generator_log=pair.generator_log,
    )
    result.directory.mkdir(parents=True, exist_ok=True)
    (result.directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    if export_meshes:
        result.export_stl(result.directory / "drive.stl", gear="drive")
        result.export_stl(result.directory / "driven.stl", gear="driven")
        result.export_obj(result.directory / "pair.obj")
    return result
