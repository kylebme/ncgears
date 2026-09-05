"""Analytical spherical-involute noncircular bevel gear models.

The motion law first defines conjugate pitch curves on the unit sphere about a
common apex.  Tooth flanks are envelopes of a rolling great-circle crown-rack
cutter.  The envelope parameter has a closed form, so numerical work is limited
to interpolation, curve intersections, and controlled mesh tessellation.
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
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator
from scipy.optimize import brentq, minimize_scalar
from shapely import constrained_delaunay_triangles
from shapely.geometry import Polygon
from shapely.validation import explain_validity

from ._policy import (
    DEFAULT_ADDENDUM_FACTOR,
    DEFAULT_DEDENDUM_FACTOR,
    DEFAULT_MESH_MAX_ERROR_MODULES,
    FLOAT_COMPARISON_ULPS,
)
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
    """Loft a planar outline toward an apex (legacy low-level helper).

    Public bevel generation does not use this planar approximation; it remains
    available for callers that imported the original mesh utility.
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


def _rotation_z(angle: float) -> FloatArray:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def _rotation_y(angle: float) -> FloatArray:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


@dataclass(frozen=True)
class _PeriodicMotion:
    """Periodic motion and its first two analytical/sample derivatives."""

    start: float
    period: float
    cycle_delta: float
    psi_spline: Any
    ratio_spline: Any

    def _wrapped(self, phi: float) -> tuple[float, int]:
        cycles = math.floor((phi - self.start) / self.period)
        wrapped = phi - cycles * self.period
        endpoint = self.start + self.period
        tolerance = (
            FLOAT_COMPARISON_ULPS * np.finfo(float).eps * max(1.0, abs(self.period))
        )
        if wrapped >= endpoint - tolerance:
            wrapped = self.start
            cycles += 1
        return wrapped, cycles

    def state(self, phi: float) -> tuple[float, float, float]:
        wrapped, cycles = self._wrapped(phi)
        psi = float(self.psi_spline(wrapped)) + cycles * self.cycle_delta
        ratio = float(self.ratio_spline(wrapped))
        ratio_derivative = float(self.ratio_spline(wrapped, 1))
        return psi, ratio, ratio_derivative


def _append_periodic_endpoint(
    values: FloatArray,
    *,
    start: float,
    period: float,
    endpoint_values: tuple[float, ...],
) -> FloatArray:
    endpoint = start + period
    tolerance = FLOAT_COMPARISON_ULPS * np.finfo(float).eps * max(1.0, abs(period))
    if values[-1, 0] < endpoint - tolerance:
        return np.vstack((values, np.array((endpoint, *endpoint_values))))
    result = values.copy()
    result[-1, 0] = endpoint
    result[-1, 1:] = endpoint_values
    return result


def _load_bevel_motion(pair: GearPair) -> _PeriodicMotion:
    metadata = pair.metadata
    start = float(metadata.get("domain_start", 0.0))
    period = float(metadata.get("period", 2.0 * math.pi))
    cycle_delta = float(
        metadata.get("cycle_delta", period * float(metadata["average_angular_ratio"]))
    )
    transmission_path = pair.directory / "transmission.csv"
    centrode_path = pair.directory / "centrode.csv"
    if transmission_path.exists():
        values = np.loadtxt(transmission_path, delimiter=",", skiprows=1, ndmin=2)
        if values.shape[1] < 4:
            raise ValueError("transmission.csv must contain phi, psi, psi1, psi2")
        values = _append_periodic_endpoint(
            values[:, :4],
            start=start,
            period=period,
            endpoint_values=(
                float(values[0, 1] + cycle_delta),
                float(values[0, 2]),
                float(values[0, 3]),
            ),
        )
        psi_spline = CubicHermiteSpline(values[:, 0], values[:, 1], values[:, 2])
        ratio_spline = CubicHermiteSpline(values[:, 0], values[:, 2], values[:, 3])
        return _PeriodicMotion(start, period, cycle_delta, psi_spline, ratio_spline)

    if centrode_path.exists():
        values = np.loadtxt(centrode_path, delimiter=",", skiprows=1, ndmin=2)
        if values.shape[1] < 3:
            raise ValueError("centrode.csv must contain phi, radius, radius1")
        distance = float(metadata["centrode_reference_center_distance"])
        gap = distance - values[:, 1]
        ratio = values[:, 1] / gap
        ratio_derivative = distance * values[:, 2] / gap**2
        table = np.column_stack((values[:, 0], ratio, ratio_derivative))
        table = _append_periodic_endpoint(
            table,
            start=start,
            period=period,
            endpoint_values=(float(ratio[0]), float(ratio_derivative[0])),
        )
        ratio_spline = CubicHermiteSpline(table[:, 0], table[:, 1], table[:, 2])
        integral = ratio_spline.antiderivative()
        offset = -float(integral(start))

        class _Integral:
            def __call__(self, x: float) -> float:
                return float(integral(x)) + offset

        return _PeriodicMotion(start, period, cycle_delta, _Integral(), ratio_spline)

    raise ValueError(
        "spherical bevel generation requires transmission.csv or centrode.csv "
        f"in the generated result directory: {pair.directory}"
    )


@dataclass(frozen=True)
class _SphericalPitchCurve:
    """A closed spherical pitch curve parameterized by rolling arc length."""

    length: float
    spline: CubicSpline

    def state(self, arc: float) -> tuple[FloatArray, FloatArray, FloatArray]:
        wrapped = arc % self.length
        point = np.asarray(self.spline(wrapped), dtype=float)
        point /= np.linalg.norm(point)
        derivative = np.asarray(self.spline(wrapped, 1), dtype=float)
        derivative -= point * float(np.dot(point, derivative))
        derivative /= np.linalg.norm(derivative)
        normal = np.cross(point, derivative)
        normal /= np.linalg.norm(normal)
        return point, derivative, normal

    def sample(self, count: int) -> FloatArray:
        arcs = np.linspace(0.0, self.length, count, endpoint=False)
        return np.vstack([self.state(float(arc))[0] for arc in arcs])


def _relative_axis_state(
    motion: _PeriodicMotion,
    phi: float,
    shaft_angle: float,
) -> tuple[float, float, FloatArray, FloatArray]:
    psi, ratio, ratio_derivative = motion.state(phi)
    axis_1 = np.array((0.0, 0.0, 1.0))
    axis_2 = np.array((math.sin(shaft_angle), 0.0, math.cos(shaft_angle)))
    relative = axis_1 + ratio * axis_2
    magnitude = float(np.linalg.norm(relative))
    generator = relative / magnitude
    generator_derivative = (
        ratio_derivative
        * (axis_2 - generator * float(np.dot(generator, axis_2)))
        / magnitude
    )
    return psi, ratio, generator, generator_derivative


def _pitch_state_at_phi(
    motion: _PeriodicMotion,
    phi: float,
    shaft_angle: float,
    gear: str,
) -> tuple[FloatArray, FloatArray]:
    psi, ratio, generator, generator_derivative = _relative_axis_state(
        motion, phi, shaft_angle
    )
    z_axis = np.array((0.0, 0.0, 1.0))
    if gear == "drive":
        rotation = _rotation_z(-phi)
        point = rotation @ generator
        derivative = rotation @ (generator_derivative - np.cross(z_axis, generator))
        return point, derivative
    if gear == "driven":
        assembly = _rotation_y(shaft_angle)
        local_generator = assembly.T @ generator
        local_derivative = assembly.T @ generator_derivative
        rotation = _rotation_z(psi)
        point = rotation @ local_generator
        derivative = rotation @ (
            local_derivative + ratio * np.cross(z_axis, local_generator)
        )
        return point, derivative
    raise ValueError("gear must be 'drive' or 'driven'")


def _build_pitch_curve(
    motion: _PeriodicMotion,
    *,
    shaft_angle: float,
    gear: str,
    drive_teeth: int,
    driven_teeth: int,
) -> _SphericalPitchCurve:
    revolutions = 1.0 if gear == "drive" else driven_teeth / drive_teeth
    phi_start = motion.start
    phi_end = phi_start + motion.period * revolutions
    teeth = drive_teeth if gear == "drive" else driven_teeth
    count = max(2048, 192 * teeth)
    phis = np.linspace(phi_start, phi_end, count + 1)
    points: list[FloatArray] = []
    speeds: list[float] = []
    for phi in phis:
        point, derivative = _pitch_state_at_phi(motion, float(phi), shaft_angle, gear)
        points.append(point)
        speeds.append(float(np.linalg.norm(derivative)))
    coordinates = np.vstack(points)
    arc = cumulative_simpson(np.asarray(speeds), x=phis, initial=0.0)
    length = float(arc[-1])
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("motion law produced a degenerate spherical pitch curve")
    closure_error = float(np.linalg.norm(coordinates[-1] - coordinates[0]))
    if closure_error > 2e-6:
        raise ValueError(
            f"motion law does not close the {gear} spherical pitch curve "
            f"(unit-sphere gap {closure_error:.6g}); its modulation period is "
            "incompatible with the tooth-count ratio"
        )

    # The useful tooth-outward normal is p x t.  Reverse the closed driven
    # curve when needed, while retaining the same zero/contact generator.
    midpoint = len(coordinates) // 3
    tangent = np.asarray(
        _pitch_state_at_phi(motion, float(phis[midpoint]), shaft_angle, gear)[1]
    )
    tangent /= np.linalg.norm(tangent)
    outward = np.cross(coordinates[midpoint], tangent)
    if outward[2] > 0.0:
        coordinates = coordinates[::-1].copy()
        arc = length - arc[::-1]
    coordinates[-1] = coordinates[0]
    spline = CubicSpline(arc, coordinates, axis=0, bc_type="periodic")
    curve = _SphericalPitchCurve(length, spline)
    samples = curve.sample(max(128, 8 * teeth))
    normals = np.vstack(
        [curve.state(index * length / len(samples))[2] for index in range(len(samples))]
    )
    if float(np.max(normals[:, 2])) >= -1e-8:
        raise ValueError(
            f"{gear} spherical pitch curve folds or reaches a polar singularity"
        )
    return curve


@dataclass(frozen=True)
class _RadialSphericalBoundary:
    """Star-shaped spherical parallel curve represented in gnomonic polar form."""

    angle_start: float
    angle_period: float
    polar_spline: PchipInterpolator

    def polar(self, azimuth: float) -> float:
        cycles = math.floor((azimuth - self.angle_start) / self.angle_period)
        wrapped = azimuth - cycles * self.angle_period
        return float(self.polar_spline(wrapped))


def _parallel_direction(
    curve: _SphericalPitchCurve,
    arc: float,
    offset: float,
) -> FloatArray:
    point, _, normal = curve.state(arc)
    return math.cos(offset) * point + math.sin(offset) * normal


def _radial_boundary(
    curve: _SphericalPitchCurve,
    offset: float,
    *,
    sample_count: int,
) -> _RadialSphericalBoundary:
    arcs = np.linspace(0.0, curve.length, sample_count + 1)
    directions = np.vstack(
        [_parallel_direction(curve, float(arc), offset) for arc in arcs]
    )
    if np.any(directions[:, 2] <= 0.0):
        raise ValueError("tooth height crosses the spherical equator")
    azimuth = np.unwrap(np.arctan2(directions[:, 1], directions[:, 0]))
    polar = np.arctan2(np.linalg.norm(directions[:, :2], axis=1), directions[:, 2])
    if np.all(np.diff(azimuth) < 0.0):
        azimuth = azimuth[::-1].copy()
        polar = polar[::-1].copy()
    elif not np.all(np.diff(azimuth) > 0.0):
        raise ValueError(
            "spherical tooth parallel curve is not star-shaped about its gear axis"
        )
    return _RadialSphericalBoundary(
        float(azimuth[0]),
        float(azimuth[-1] - azimuth[0]),
        PchipInterpolator(azimuth, polar),
    )


def _raw_spherical_involute_point(
    curve: _SphericalPitchCurve,
    arc: float,
    *,
    tooth_phase: float,
    flank_sign: int,
    angular_pitch: float,
    pressure_angle: float,
) -> FloatArray:
    point, tangent, normal = curve.state(arc)
    lam = flank_sign * angular_pitch / 4.0 - (arc - tooth_phase)
    shifted = math.cos(lam) * point + math.sin(lam) * tangent
    shifted_tangent = -math.sin(lam) * point + math.cos(lam) * tangent
    cutter_tangent = (
        -flank_sign * math.sin(pressure_angle) * shifted_tangent
        + math.cos(pressure_angle) * normal
    )
    envelope = math.atan2(
        flank_sign * math.sin(pressure_angle) * math.sin(lam), math.cos(lam)
    )
    result = math.cos(envelope) * shifted + math.sin(envelope) * cutter_tangent
    return result / np.linalg.norm(result)


def spherical_involute_point(
    curve: _SphericalPitchCurve,
    arc: float,
    *,
    tooth_phase: float,
    flank_sign: int,
    angular_pitch: float,
    pressure_angle: float,
    clearance_angle: float = 0.0,
) -> FloatArray:
    """Evaluate the crown-rack envelope on a general spherical pitch curve.

    ``flank_sign`` is -1 or +1.  The closed-form envelope parameter is
    ``atan2(sign*sin(alpha)*sin(lambda), cos(lambda))`` with
    ``lambda = sign*pitch/4 - (arc - tooth_phase)``.  A nonzero clearance is a
    spherical normal offset toward the tooth material; it is intentionally the
    only numerically differentiated part of the working profile.
    """

    if flank_sign not in (-1, 1):
        raise ValueError("flank_sign must be -1 or +1")
    result = _raw_spherical_involute_point(
        curve,
        arc,
        tooth_phase=tooth_phase,
        flank_sign=flank_sign,
        angular_pitch=angular_pitch,
        pressure_angle=pressure_angle,
    )
    if clearance_angle <= 0.0:
        return result
    step = max(1e-8, 1e-5 * angular_pitch)
    before = _raw_spherical_involute_point(
        curve,
        arc - step,
        tooth_phase=tooth_phase,
        flank_sign=flank_sign,
        angular_pitch=angular_pitch,
        pressure_angle=pressure_angle,
    )
    after = _raw_spherical_involute_point(
        curve,
        arc + step,
        tooth_phase=tooth_phase,
        flank_sign=flank_sign,
        angular_pitch=angular_pitch,
        pressure_angle=pressure_angle,
    )
    curve_tangent = after - before
    curve_tangent -= result * float(np.dot(result, curve_tangent))
    curve_tangent /= np.linalg.norm(curve_tangent)
    inward = np.cross(result, curve_tangent)
    _, pitch_tangent, _ = curve.state(arc)
    target = -flank_sign * pitch_tangent
    if float(np.dot(inward, target)) < 0.0:
        inward = -inward
    shifted = math.cos(clearance_angle) * result + math.sin(clearance_angle) * inward
    return shifted / np.linalg.norm(shifted)


def _radial_residual(
    direction: FloatArray,
    boundary: _RadialSphericalBoundary,
) -> float:
    azimuth = math.atan2(float(direction[1]), float(direction[0]))
    polar = math.atan2(float(np.linalg.norm(direction[:2])), float(direction[2]))
    return polar - boundary.polar(azimuth)


def _flank_boundary_arc(
    curve: _SphericalPitchCurve,
    *,
    phase: float,
    flank_sign: int,
    angular_pitch: float,
    pressure_angle: float,
    boundary: _RadialSphericalBoundary,
    outward: bool,
    clearance_angle: float,
) -> float:
    pitch_arc = phase + flank_sign * angular_pitch / 4.0
    direction = -flank_sign if outward else flank_sign

    def residual(arc: float) -> float:
        point = spherical_involute_point(
            curve,
            arc,
            tooth_phase=phase,
            flank_sign=flank_sign,
            angular_pitch=angular_pitch,
            pressure_angle=pressure_angle,
            clearance_angle=clearance_angle,
        )
        return _radial_residual(point, boundary)

    previous_arc = pitch_arc
    previous = residual(previous_arc)
    search_pitches = 1.6 if outward else 1.25
    for step in range(1, 129):
        arc = pitch_arc + direction * search_pitches * angular_pitch * step / 128.0
        value = residual(arc)
        if value == 0.0 or previous * value < 0.0:
            return float(
                brentq(
                    residual,
                    min(previous_arc, arc),
                    max(previous_arc, arc),
                    xtol=2e-13,
                    rtol=2e-14,
                )
            )
        previous_arc = arc
        previous = value
    if not outward:
        lower = min(pitch_arc, pitch_arc + direction * search_pitches * angular_pitch)
        upper = max(pitch_arc, pitch_arc + direction * search_pitches * angular_pitch)
        result = minimize_scalar(
            lambda arc: abs(residual(float(arc))),
            bounds=(lower, upper),
            method="bounded",
            options={"xatol": 2e-13},
        )
        if result.success:
            return float(result.x)
    limit = "addendum" if outward else "root"
    raise ValueError(f"spherical involute flank did not intersect the {limit} curve")


def _boundary_direction(
    boundary: _RadialSphericalBoundary, azimuth: float
) -> FloatArray:
    polar = boundary.polar(azimuth)
    return np.array(
        (
            math.sin(polar) * math.cos(azimuth),
            math.sin(polar) * math.sin(azimuth),
            math.cos(polar),
        )
    )


def _same_azimuth_connector(
    start: FloatArray,
    end: FloatArray,
    *,
    angular_pitch: float,
    angular_error: float,
) -> FloatArray:
    azimuth = math.atan2(float(start[1]), float(start[0]))
    start_polar = math.atan2(float(np.linalg.norm(start[:2])), float(start[2]))
    end_polar = math.atan2(float(np.linalg.norm(end[:2])), float(end[2]))
    return _sample_parameter_curve(
        lambda polar: np.array(
            (
                math.sin(polar) * math.cos(azimuth),
                math.sin(polar) * math.sin(azimuth),
                math.cos(polar),
            )
        ),
        start_polar,
        end_polar,
        angular_pitch=angular_pitch,
        angular_error=angular_error,
    )


def _curve_sample_count(span: float, angular_pitch: float, angular_error: float) -> int:
    nominal = angular_pitch / 14.0
    if angular_error > 0.0:
        nominal = min(nominal, math.sqrt(8.0 * angular_error))
    return max(3, min(257, math.ceil(abs(span) / max(nominal, 1e-6)) + 1))


def _sample_parameter_curve(
    function: Any,
    start: float,
    end: float,
    *,
    angular_pitch: float,
    angular_error: float,
) -> FloatArray:
    count = _curve_sample_count(end - start, angular_pitch, angular_error)
    return np.vstack(
        [function(float(value)) for value in np.linspace(start, end, count)]
    )


def _spherical_outline(
    curve: _SphericalPitchCurve,
    *,
    teeth: int,
    pressure_angle: float,
    addendum_angle: float,
    dedendum_angle: float,
    phase_offset: float,
    angular_error: float,
    clearance_angle: float,
) -> FloatArray:
    angular_pitch = curve.length / teeth
    boundary_samples = max(2048, 192 * teeth)
    addendum = _radial_boundary(curve, addendum_angle, sample_count=boundary_samples)
    root = _radial_boundary(curve, -dedendum_angle, sample_count=boundary_samples)
    pieces: list[FloatArray] = []
    for index in range(teeth):
        phase = phase_offset + index * angular_pitch
        left_root = _flank_boundary_arc(
            curve,
            phase=phase,
            flank_sign=-1,
            angular_pitch=angular_pitch,
            pressure_angle=pressure_angle,
            boundary=root,
            outward=False,
            clearance_angle=clearance_angle,
        )
        left_tip = _flank_boundary_arc(
            curve,
            phase=phase,
            flank_sign=-1,
            angular_pitch=angular_pitch,
            pressure_angle=pressure_angle,
            boundary=addendum,
            outward=True,
            clearance_angle=clearance_angle,
        )
        right_tip = _flank_boundary_arc(
            curve,
            phase=phase,
            flank_sign=1,
            angular_pitch=angular_pitch,
            pressure_angle=pressure_angle,
            boundary=addendum,
            outward=True,
            clearance_angle=clearance_angle,
        )
        right_root = _flank_boundary_arc(
            curve,
            phase=phase,
            flank_sign=1,
            angular_pitch=angular_pitch,
            pressure_angle=pressure_angle,
            boundary=root,
            outward=False,
            clearance_angle=clearance_angle,
        )
        next_phase = phase_offset + (index + 1) * angular_pitch
        next_left_root = _flank_boundary_arc(
            curve,
            phase=next_phase,
            flank_sign=-1,
            angular_pitch=angular_pitch,
            pressure_angle=pressure_angle,
            boundary=root,
            outward=False,
            clearance_angle=clearance_angle,
        )
        flank = lambda arc, sign, tooth_phase=phase: spherical_involute_point(
            curve,
            arc,
            tooth_phase=tooth_phase,
            flank_sign=sign,
            angular_pitch=angular_pitch,
            pressure_angle=pressure_angle,
            clearance_angle=clearance_angle,
        )
        left_base = flank(left_root, -1)
        right_base = flank(right_root, 1)
        next_left_base = flank(next_left_root, -1, next_phase)
        left_tip_point = flank(left_tip, -1)
        right_tip_point = flank(right_tip, 1)
        left_azimuth = math.atan2(float(left_base[1]), float(left_base[0]))
        right_azimuth = math.atan2(float(right_base[1]), float(right_base[0]))
        next_left_azimuth = math.atan2(
            float(next_left_base[1]), float(next_left_base[0])
        )
        left_tip_azimuth = math.atan2(
            float(left_tip_point[1]), float(left_tip_point[0])
        )
        right_tip_azimuth = math.atan2(
            float(right_tip_point[1]), float(right_tip_point[0])
        )
        left_anchor = _boundary_direction(root, left_azimuth)
        right_anchor = _boundary_direction(root, right_azimuth)
        connector = _same_azimuth_connector(
            left_anchor,
            left_base,
            angular_pitch=angular_pitch,
            angular_error=angular_error,
        )
        pieces.append(connector if index == 0 else connector[1:])
        pieces.append(
            _sample_parameter_curve(
                lambda arc, flank=flank: flank(arc, -1),
                left_root,
                left_tip,
                angular_pitch=angular_pitch,
                angular_error=angular_error,
            )[1:]
        )
        pieces.append(
            _sample_parameter_curve(
                lambda azimuth: _boundary_direction(addendum, azimuth),
                left_tip_azimuth,
                (
                    right_tip_azimuth
                    if right_tip_azimuth < left_tip_azimuth
                    else right_tip_azimuth - addendum.angle_period
                ),
                angular_pitch=angular_pitch,
                angular_error=angular_error,
            )[1:]
        )
        pieces.append(
            _sample_parameter_curve(
                lambda arc, flank=flank: flank(arc, 1),
                right_tip,
                right_root,
                angular_pitch=angular_pitch,
                angular_error=angular_error,
            )[1:]
        )
        pieces.append(
            _same_azimuth_connector(
                right_base,
                right_anchor,
                angular_pitch=angular_pitch,
                angular_error=angular_error,
            )[1:]
        )
        while next_left_azimuth >= right_azimuth:
            next_left_azimuth -= root.angle_period
        pieces.append(
            _sample_parameter_curve(
                lambda azimuth: _boundary_direction(root, azimuth),
                right_azimuth,
                next_left_azimuth,
                angular_pitch=angular_pitch,
                angular_error=angular_error,
            )[1:]
        )
    outline = np.vstack(pieces)
    if np.linalg.norm(outline[0] - outline[-1]) < 1e-9:
        outline = outline[:-1]
    if np.any(outline[:, 2] <= 0.0):
        raise ValueError("spherical tooth outline crosses the equator")
    projected = outline[:, :2] / outline[:, 2, None]
    next_projected = np.roll(projected, -1, axis=0)
    area = 0.5 * float(
        np.sum(
            projected[:, 0] * next_projected[:, 1]
            - next_projected[:, 0] * projected[:, 1]
        )
    )
    if area < 0.0:
        outline = outline[::-1].copy()
        projected = projected[::-1].copy()
    polygon = Polygon(projected)
    if not polygon.is_valid or polygon.is_empty or len(polygon.interiors):
        raise ValueError(
            "spherical involute outline self-intersects "
            f"({explain_validity(polygon)}); reduce tooth height or motion-law "
            "eccentricity"
        )
    return outline


def spherical_bevel_mesh(
    outline: FloatArray,
    *,
    cone_distance: float,
    face_width: float,
    angular_error: float = 0.0,
) -> TriangleMesh:
    """Create a closed radial solid from a unit-sphere tooth outline."""

    directions = np.asarray(outline, dtype=float)
    if directions.ndim != 2 or directions.shape[1] != 3 or len(directions) < 4:
        raise ValueError("spherical outline must have shape (N, 3)")
    if not np.all(np.isfinite(directions)):
        raise ValueError("spherical outline coordinates must be finite")
    if face_width <= 0.0 or face_width >= cone_distance:
        raise ValueError("face_width must be positive and smaller than cone distance")
    directions = directions / np.linalg.norm(directions, axis=1)[:, None]
    projected = directions[:, :2] / directions[:, 2, None]
    shifted = np.roll(projected, -1, axis=0)
    signed_area = 0.5 * float(
        np.sum(projected[:, 0] * shifted[:, 1] - shifted[:, 0] * projected[:, 1])
    )
    if signed_area < 0.0:
        directions = directions[::-1].copy()
    count = len(directions)
    polar = np.arctan2(np.linalg.norm(directions[:, :2], axis=1), directions[:, 2])
    azimuth = np.arctan2(directions[:, 1], directions[:, 0])
    maximum_polar = float(np.max(polar))
    cap_step = math.sqrt(8.0 * angular_error) if angular_error > 0.0 else 0.08
    rings = max(2, min(24, math.ceil(maximum_polar / max(cap_step, 0.03))))

    direction_rings: list[FloatArray] = []
    for ring in range(1, rings + 1):
        fraction = ring / rings
        theta = fraction * polar
        direction_rings.append(
            np.column_stack(
                (
                    np.sin(theta) * np.cos(azimuth),
                    np.sin(theta) * np.sin(azimuth),
                    np.cos(theta),
                )
            )
        )
    outer_radius = cone_distance
    inner_radius = cone_distance - face_width
    outer_center = np.array(((0.0, 0.0, outer_radius),))
    outer_rings = outer_radius * np.vstack(direction_rings)
    inner_center_index = 1 + rings * count
    inner_center = np.array(((0.0, 0.0, inner_radius),))
    inner_rings = inner_radius * np.vstack(direction_rings)
    vertices = np.vstack((outer_center, outer_rings, inner_center, inner_rings))

    faces: list[tuple[int, int, int]] = []
    next_index = (np.arange(count) + 1) % count
    for index, nxt in enumerate(next_index):
        faces.append((0, 1 + index, 1 + int(nxt)))
    for ring in range(1, rings):
        lower = 1 + (ring - 1) * count
        upper = 1 + ring * count
        for index, nxt in enumerate(next_index):
            faces.append((lower + index, upper + index, upper + int(nxt)))
            faces.append((lower + index, upper + int(nxt), lower + int(nxt)))

    inner_base = inner_center_index + 1
    for index, nxt in enumerate(next_index):
        faces.append((inner_center_index, inner_base + int(nxt), inner_base + index))
    for ring in range(1, rings):
        lower = inner_base + (ring - 1) * count
        upper = inner_base + ring * count
        for index, nxt in enumerate(next_index):
            faces.append((lower + index, upper + int(nxt), upper + index))
            faces.append((lower + index, lower + int(nxt), upper + int(nxt)))

    outer_boundary = 1 + (rings - 1) * count
    inner_boundary = inner_base + (rings - 1) * count
    for index, nxt in enumerate(next_index):
        faces.append(
            (
                inner_boundary + index,
                inner_boundary + int(nxt),
                outer_boundary + int(nxt),
            )
        )
        faces.append(
            (inner_boundary + index, outer_boundary + int(nxt), outer_boundary + index)
        )
    mesh = TriangleMesh(vertices, np.asarray(faces, dtype=np.int64))
    if mesh.signed_volume < 0.0:
        mesh = TriangleMesh(mesh.vertices, mesh.faces[:, (0, 2, 1)])
    if not mesh.is_watertight:
        raise RuntimeError("spherical bevel mesh is not a watertight manifold")
    return mesh


@dataclass(frozen=True)
class _BevelConstruction:
    drive_curve: _SphericalPitchCurve
    driven_curve: _SphericalPitchCurve
    drive_outline: FloatArray
    driven_outline: FloatArray
    cone_distance: float
    face_width: float
    angular_error: float


def _contact_residuals(
    pair: GearPair,
    construction: _BevelConstruction,
    *,
    shaft_angle: float,
) -> tuple[float, float]:
    """Verify pitch coincidence and opposing normals at pitch-line contacts."""

    motion = _load_bevel_motion(pair)
    phis = np.linspace(motion.start, motion.start + motion.period, 4097)
    speeds = np.asarray(
        [
            np.linalg.norm(
                _pitch_state_at_phi(
                    motion, float(phi), shaft_angle, "drive"
                )[1]
            )
            for phi in phis
        ]
    )
    rolling_arc = cumulative_simpson(speeds, x=phis, initial=0.0)
    phi_from_arc = PchipInterpolator(rolling_arc, phis)
    pitch = construction.drive_curve.length / pair.drive_teeth
    pressure_angle = math.radians(float(pair.metadata["pressure_angle_deg"]))
    maximum_pitch_residual = 0.0
    maximum_normal_residual = 0.0
    for tooth in range(pair.drive_teeth):
        drive_arc = (tooth + 0.25) * pitch
        phi = float(phi_from_arc(drive_arc))
        psi, _, _, _ = _relative_axis_state(motion, phi, shaft_angle)
        driven_arc = -drive_arc
        drive_point, drive_tangent, drive_outward = construction.drive_curve.state(
            drive_arc
        )
        driven_point, driven_tangent, driven_outward = (
            construction.driven_curve.state(driven_arc)
        )
        drive_flank_tangent = (
            -math.sin(pressure_angle) * drive_tangent
            + math.cos(pressure_angle) * drive_outward
        )
        driven_flank_tangent = (
            -math.sin(pressure_angle) * driven_tangent
            + math.cos(pressure_angle) * driven_outward
        )
        drive_rotation = _rotation_z(phi)
        driven_rotation = _rotation_y(shaft_angle) @ _rotation_z(-psi)
        drive_world = drive_rotation @ drive_point
        driven_world = driven_rotation @ driven_point
        drive_normal = drive_rotation @ np.cross(
            drive_point, drive_flank_tangent
        )
        driven_normal = driven_rotation @ np.cross(
            driven_point, driven_flank_tangent
        )
        maximum_pitch_residual = max(
            maximum_pitch_residual,
            float(np.linalg.norm(drive_world - driven_world)),
        )
        maximum_normal_residual = max(
            maximum_normal_residual,
            float(np.linalg.norm(drive_normal + driven_normal)),
        )
    return maximum_pitch_residual, maximum_normal_residual


def _construct_bevel(
    pair: GearPair,
    *,
    shaft_angle_deg: float,
    face_width: float | None,
    mesh_max_error: float,
) -> _BevelConstruction:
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
    motion = _load_bevel_motion(pair)
    drive_curve = _build_pitch_curve(
        motion,
        shaft_angle=shaft_angle,
        gear="drive",
        drive_teeth=pair.drive_teeth,
        driven_teeth=pair.driven_teeth,
    )
    driven_curve = _build_pitch_curve(
        motion,
        shaft_angle=shaft_angle,
        gear="driven",
        drive_teeth=pair.drive_teeth,
        driven_teeth=pair.driven_teeth,
    )
    drive_pitch = drive_curve.length / pair.drive_teeth
    driven_pitch = driven_curve.length / pair.driven_teeth
    if not math.isclose(drive_pitch, driven_pitch, rel_tol=2e-7, abs_tol=2e-9):
        raise RuntimeError("conjugate spherical pitch curves have unequal tooth pitch")
    module = float(pair.metadata["module"])
    cone_distance = math.pi * module / drive_pitch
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
    pressure_angle = math.radians(float(pair.metadata["pressure_angle_deg"]))
    addendum_factor = float(
        pair.metadata.get("addendum_factor", DEFAULT_ADDENDUM_FACTOR)
    )
    dedendum_factor = float(
        pair.metadata.get("dedendum_factor", DEFAULT_DEDENDUM_FACTOR)
    )
    root_clearance = float(pair.metadata.get("root_clearance_module_fraction", 0.0))
    clearance_distance = float(pair.metadata.get("clearance_distance", 0.0))
    addendum_angle = addendum_factor * module / cone_distance
    dedendum_angle = (dedendum_factor + root_clearance) * module / cone_distance
    clearance_angle = clearance_distance / cone_distance
    angular_error = mesh_max_error * module / cone_distance
    drive_outline = _spherical_outline(
        drive_curve,
        teeth=pair.drive_teeth,
        pressure_angle=pressure_angle,
        addendum_angle=addendum_angle,
        dedendum_angle=dedendum_angle,
        phase_offset=0.0,
        angular_error=angular_error,
        clearance_angle=clearance_angle,
    )
    driven_outline = _spherical_outline(
        driven_curve,
        teeth=pair.driven_teeth,
        pressure_angle=pressure_angle,
        addendum_angle=addendum_angle,
        dedendum_angle=dedendum_angle,
        phase_offset=0.5 * driven_pitch,
        angular_error=angular_error,
        clearance_angle=clearance_angle,
    )
    return _BevelConstruction(
        drive_curve,
        driven_curve,
        drive_outline,
        driven_outline,
        cone_distance,
        resolved_width,
        angular_error,
    )


@dataclass(frozen=True)
class BevelGearPair(GearPair):
    """A conjugate noncircular pair with spherical-involute bevel meshes."""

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

    def assembled_pitch_directions(
        self, drive_angle: float
    ) -> tuple[FloatArray, FloatArray]:
        """Return the coincident drive/driven pitch directions at one motion phase."""

        motion = _load_bevel_motion(self)
        shaft_angle = math.radians(self.shaft_angle_deg)
        psi, _, _, _ = _relative_axis_state(motion, drive_angle, shaft_angle)
        drive_local, _ = _pitch_state_at_phi(motion, drive_angle, shaft_angle, "drive")
        driven_local, _ = _pitch_state_at_phi(
            motion, drive_angle, shaft_angle, "driven"
        )
        drive_world = _rotation_z(drive_angle) @ drive_local
        driven_world = _rotation_y(shaft_angle) @ _rotation_z(-psi) @ driven_local
        return drive_world, driven_world

    @cached_property
    def _construction(self) -> _BevelConstruction:
        return _construct_bevel(
            self,
            shaft_angle_deg=self.shaft_angle_deg,
            face_width=self.face_width,
            mesh_max_error=float(self.metadata["mesh_max_error_module_fraction"]),
        )

    @cached_property
    def drive_spherical_outline(self) -> FloatArray:
        """Unit directions of the generated drive-gear outer boundary."""

        return self._construction.drive_outline

    @cached_property
    def driven_spherical_outline(self) -> FloatArray:
        """Unit directions of the generated driven-gear outer boundary."""

        return self._construction.driven_outline

    @cached_property
    def drive_mesh(self) -> TriangleMesh:
        return spherical_bevel_mesh(
            self.drive_spherical_outline,
            cone_distance=self.cone_distance,
            face_width=self.face_width,
            angular_error=self._construction.angular_error,
        )

    @cached_property
    def driven_mesh(self) -> TriangleMesh:
        return spherical_bevel_mesh(
            self.driven_spherical_outline,
            cone_distance=self.cone_distance,
            face_width=self.face_width,
            angular_error=self._construction.angular_error,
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
            lines.extend(f"v {x:.12g} {y:.12g} {z:.12g}" for x, y, z in mesh.vertices)
            lines.extend(
                f"f {a + offset} {b + offset} {c + offset}" for a, b, c in mesh.faces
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
    """Generate a spherical-involute bevel pair from a planar result's motion."""

    construction = _construct_bevel(
        pair,
        shaft_angle_deg=shaft_angle_deg,
        face_width=face_width,
        mesh_max_error=mesh_max_error,
    )
    shaft_angle = math.radians(shaft_angle_deg)
    pitch_residual, normal_residual = _contact_residuals(
        pair, construction, shaft_angle=shaft_angle
    )
    driven_rotation = np.eye(4)
    driven_rotation[:3, :3] = _rotation_y(shaft_angle)
    drive_samples = construction.drive_curve.sample(max(256, 16 * pair.drive_teeth))
    driven_samples = construction.driven_curve.sample(max(256, 16 * pair.driven_teeth))

    def pitch_angles(samples: FloatArray) -> FloatArray:
        return np.arctan2(np.linalg.norm(samples[:, :2], axis=1), samples[:, 2])

    drive_angles = pitch_angles(drive_samples)
    driven_angles = pitch_angles(driven_samples)
    module = float(pair.metadata["module"])
    bevel: dict[str, Any] = {
        "gear_geometry": "noncircular_bevel",
        "dimensionality": 3,
        "bevel_model": "spherical_involute_crown_rack_envelope",
        "bevel_profile_family": "generalized_spherical_involute",
        "bevel_reference_section": "outer_spherical_surface",
        "shaft_angle_deg": shaft_angle_deg,
        "drive_pitch_cone_angle_deg": math.degrees(float(np.mean(drive_angles))),
        "driven_pitch_cone_angle_deg": math.degrees(float(np.mean(driven_angles))),
        "drive_pitch_cone_angle_min_deg": math.degrees(float(np.min(drive_angles))),
        "drive_pitch_cone_angle_max_deg": math.degrees(float(np.max(drive_angles))),
        "driven_pitch_cone_angle_min_deg": math.degrees(float(np.min(driven_angles))),
        "driven_pitch_cone_angle_max_deg": math.degrees(float(np.max(driven_angles))),
        "drive_spherical_pitch_curve_length_rad": construction.drive_curve.length,
        "driven_spherical_pitch_curve_length_rad": (construction.driven_curve.length),
        "spherical_angular_tooth_pitch_rad": (
            construction.drive_curve.length / pair.drive_teeth
        ),
        "cone_distance": construction.cone_distance,
        "face_width": construction.face_width,
        "face_width_to_cone_distance": (
            construction.face_width / construction.cone_distance
        ),
        "small_end_scale": (1.0 - construction.face_width / construction.cone_distance),
        "mesh_max_error_module_fraction": mesh_max_error,
        "mesh_max_error_distance": mesh_max_error * module,
        "mesh_units": "millimetres",
        "drive_assembly_transform": np.eye(4).tolist(),
        "driven_assembly_transform": driven_rotation.tolist(),
        "bevel_conjugacy_basis": (
            "common-apex spherical pitch curves from the instantaneous relative "
            "rotation axis; tooth flanks are closed-form envelopes of a rolling "
            "great-circle crown-rack cutter"
        ),
        "bevel_envelope_equation": (
            "u=atan2(flank_sign*sin(alpha)*sin(lambda),cos(lambda))"
        ),
        "bevel_geometry_verification": "watertight_outward_oriented_manifold_mesh",
        "bevel_source_verification": "periodic_motion_law_with_derivatives",
        "maximum_spherical_pitch_coincidence_residual": pitch_residual,
        "maximum_spherical_contact_normal_residual": normal_residual,
        "spherical_contact_verification_count": pair.drive_teeth,
        "bevel_planar_outline_role": "retained_export_only_not_used_for_3d_flanks",
        "bevel_flank_clearance_method": "spherical_normal_offset_toward_material",
        "bevel_root_closure": (
            "base-limited_spherical_involute_with_radial_transition_and_"
            "spherical_dedendum_parallel"
        ),
        "bevel_manufacturing_note": (
            "Analytical spherical working flanks with tessellated spherical end "
            "surfaces; validate root stress, bearing, and process allowances "
            "before manufacture"
        ),
    }
    metadata = {**pair.metadata, **bevel}
    result = BevelGearPair(
        directory=pair.directory,
        drive_outline=pair.drive_outline,
        driven_outline=pair.driven_outline,
        metadata=metadata,
        generator_log=pair.generator_log,
    )
    object.__setattr__(result, "_construction", construction)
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
            "driven_mesh_nonmanifold_edge_count": (driven_mesh.nonmanifold_edge_count),
        }
    )
    result = BevelGearPair(
        directory=pair.directory,
        drive_outline=pair.drive_outline,
        driven_outline=pair.driven_outline,
        metadata=metadata,
        generator_log=pair.generator_log,
    )
    object.__setattr__(result, "_construction", construction)
    result.directory.mkdir(parents=True, exist_ok=True)
    (result.directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    if export_meshes:
        result.export_stl(result.directory / "drive.stl", gear="drive")
        result.export_stl(result.directory / "driven.stl", gear="driven")
        result.export_obj(result.directory / "pair.obj")
    return result
