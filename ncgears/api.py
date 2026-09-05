"""High-level Python interface for noncircular gear generation."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp
from scipy.integrate import simpson

from ._policy import (
    DEFAULT_ADDENDUM_FACTOR,
    DEFAULT_DEDENDUM_FACTOR,
    DEFAULT_FILLET_FACTOR,
    DEFAULT_INPUT_SAMPLES,
    DEFAULT_MESH_MAX_ERROR_MODULES,
    DEFAULT_MODULE,
    DEFAULT_PADDING_PITCHES,
    DEFAULT_PRESSURE_ANGLE_DEG,
    DEFAULT_SAMPLES_PER_RADIAN,
    DEFAULT_TEETH,
    EXPRESSION_ENDPOINT_TOLERANCE,
    MAX_PRESSURE_ANGLE_DEG,
    MIN_INPUT_SAMPLES,
    MIN_MOTION_RATIO,
    MIN_PADDING_PITCHES,
    MIN_SAMPLES_PER_RADIAN,
    MIN_TEETH,
    TOOTH_COUNT_ABS_TOLERANCE,
)
from .engine import generate_geometry, load_engine_config
from .errors import GenerationError
from .result import GearPair

if TYPE_CHECKING:
    from .bevel import BevelGearPair

PHI = sp.Symbol("phi", real=True)
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_PARSE_LOCALS = {
    "phi": PHI,
    "pi": sp.pi,
    "E": sp.E,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "atan2": sp.atan2,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "erf": sp.erf,
    "Abs": sp.Abs,
}


def _parse_expression(expression: str | sp.Expr) -> sp.Expr:
    if not isinstance(expression, (str, sp.Expr)):
        raise TypeError("expression must be a string or a SymPy expression")
    try:
        parsed = sp.sympify(expression, locals=_PARSE_LOCALS)
    except (sp.SympifyError, TypeError, SyntaxError) as error:
        raise ValueError(f"Invalid expression: {error}") from error
    extra_symbols = parsed.free_symbols - {PHI}
    if extra_symbols:
        names = ", ".join(sorted(str(symbol) for symbol in extra_symbols))
        raise ValueError(f"Expression may only contain phi; found: {names}")
    return parsed


def _evaluate(
    expression: sp.Expr,
    phis: np.ndarray,
    derivative_orders: Sequence[int],
) -> tuple[np.ndarray, ...]:
    arrays: list[np.ndarray] = []
    for order in derivative_orders:
        derivative = sp.diff(expression, PHI, order)
        try:
            function = sp.lambdify(PHI, derivative, modules=["numpy", "scipy"])
            values = np.asarray(function(phis), dtype=float)
        except Exception as error:
            raise ValueError(
                f"Could not numerically evaluate {sp.sstr(derivative)}: {error}"
            ) from error
        if values.shape == ():
            values = np.full_like(phis, float(values))
        if values.shape != phis.shape or not np.all(np.isfinite(values)):
            raise ValueError(
                "The expression and all required derivatives must stay finite "
                "over the design interval."
            )
        arrays.append(values)
    return tuple(arrays)


def _open_sample_grid(
    active_start: float,
    active_end: float,
    samples: int,
    padding_start: float,
    padding_end: float,
) -> tuple[np.ndarray, int, int]:
    """Build a uniform padded grid with both active endpoints as knots."""

    active_intervals = samples - 1
    step = (active_end - active_start) / active_intervals
    start_padding_intervals = max(1, math.ceil(padding_start / step))
    end_padding_intervals = max(1, math.ceil(padding_end / step))
    active_phis = np.linspace(active_start, active_end, active_intervals + 1)
    left = active_start - step * np.arange(start_padding_intervals, 0, -1)
    right = active_end + step * np.arange(1, end_padding_intervals + 1)
    phis = np.concatenate((left, active_phis, right))
    return (
        phis,
        start_padding_intervals,
        start_padding_intervals + active_intervals,
    )


def _open_padding_spans(
    expression: sp.Expr,
    active_start: float,
    active_end: float,
    teeth: int,
    padding_pitches: float,
    samples: int,
    *,
    centrode: bool,
) -> tuple[float, float]:
    """Convert pitch-length padding to endpoint angular spans."""

    probe_count = min(samples, 4097)
    probe_phi = np.linspace(active_start, active_end, probe_count)
    value, first, second = _evaluate(expression, probe_phi, (0, 1, 2))
    if centrode:
        if np.any(value <= 0.0):
            raise ValueError(
                "The centrode radius must stay strictly positive over the "
                "requested interval"
            )
        density = np.hypot(value, first)
        endpoint_density = (float(value[0]), float(value[-1]))
    else:
        if np.any(first <= MIN_MOTION_RATIO):
            raise ValueError(
                "The transmission derivative must stay strictly positive over "
                "the requested interval"
            )
        density = np.hypot(second, first * (1.0 + first)) / (1.0 + first) ** 2
        endpoint_density = (
            float(first[0] / (1.0 + first[0])),
            float(first[-1] / (1.0 + first[-1])),
        )
    active_pitch_length = float(simpson(density, x=probe_phi))
    requested_pitch_length = padding_pitches * active_pitch_length / float(teeth)
    # The endpoint transition can briefly lower the steady circular-arc
    # density. This allowance keeps at least the requested usable pitch span.
    allowance = 1.25
    return (
        allowance * requested_pitch_length / endpoint_density[0],
        allowance * requested_pitch_length / endpoint_density[1],
    )


def _quintic_transition(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    distance: np.ndarray,
    span: float,
    maximum_derivative: int,
) -> tuple[np.ndarray, ...]:
    """Evaluate a quintic Hermite transition and its distance derivatives."""

    value0, first0, second0 = start
    value1, first1, second1 = end
    a0 = value0
    a1 = span * first0
    a2 = 0.5 * span * span * second0
    value_error = value1 - (a0 + a1 + a2)
    slope_error = span * first1 - (a1 + 2.0 * a2)
    curvature_error = span * span * second1 - 2.0 * a2
    coefficients = (
        a0,
        a1,
        a2,
        10.0 * value_error - 4.0 * slope_error + 0.5 * curvature_error,
        -15.0 * value_error + 7.0 * slope_error - curvature_error,
        6.0 * value_error - 3.0 * slope_error + 0.5 * curvature_error,
    )
    parameter = np.asarray(distance, dtype=float) / span
    results: list[np.ndarray] = []
    for derivative in range(maximum_derivative + 1):
        derived = np.polynomial.polynomial.polyder(coefficients, m=derivative)
        results.append(
            np.asarray(
                np.polynomial.polynomial.polyval(parameter, derived)
                / span**derivative,
                dtype=float,
            )
        )
    return tuple(results)


def _open_extension_transition_intervals(
    *,
    value: float,
    first: float,
    second: float,
    step: float,
    available: int,
    maximum_span: float,
    flatten: bool,
) -> int:
    """Choose a short endpoint transition that avoids a large radial excursion."""

    limits = [available, max(1, math.floor(maximum_span / step))]
    if flatten:
        radial_budget = 0.25 * value
        if abs(first) > np.finfo(float).tiny:
            limits.append(max(1, math.floor(radial_budget / (abs(first) * step))))
        if abs(second) > np.finfo(float).tiny:
            limits.append(
                max(1, math.floor(math.sqrt(radial_budget / abs(second)) / step))
            )
    elif abs(second) > np.finfo(float).tiny:
        limits.append(max(1, math.floor(0.5 * first / (abs(second) * step))))
    return max(1, min(limits))


def _evaluate_open_with_padding(
    expression: sp.Expr,
    phis: np.ndarray,
    active_start_index: int,
    active_end_index: int,
    *,
    maximum_transition_span: float,
    centrode: bool,
) -> tuple[np.ndarray, ...]:
    """Evaluate only the requested interval and synthesize smooth padding.

    Transmission padding settles to the endpoint angular ratio, preserving
    approximately constant pitch radii. Direct-centrode padding settles to a
    circular arc at nearly the endpoint radius. Both transitions match value,
    tangent, and second derivative at the requested boundary.
    """

    derivative_orders = (0, 1, 2) if centrode else (0, 1, 2, 3)
    active = _evaluate(
        expression,
        phis[active_start_index : active_end_index + 1],
        derivative_orders,
    )
    arrays = [np.empty_like(phis) for _ in derivative_orders]
    for target, values in zip(arrays, active, strict=True):
        target[active_start_index : active_end_index + 1] = values

    step = float(phis[1] - phis[0])
    for boundary_index, direction, padding_intervals in (
        (active_start_index, -1, active_start_index),
        (active_end_index, 1, len(phis) - 1 - active_end_index),
    ):
        value = float(arrays[0][boundary_index])
        first = float(arrays[1][boundary_index])
        second = float(arrays[2][boundary_index])
        transition_intervals = _open_extension_transition_intervals(
            value=value,
            first=first,
            second=second,
            step=step,
            available=padding_intervals,
            maximum_span=maximum_transition_span,
            flatten=centrode,
        )
        transition_span = transition_intervals * step
        outward_first = direction * first
        if centrode:
            end_value = value
            end_outward_first = 0.0
        else:
            end_value = value + outward_first * transition_span
            end_outward_first = outward_first
        transition = _quintic_transition(
            (value, outward_first, second),
            (end_value, end_outward_first, 0.0),
            step * np.arange(1, transition_intervals + 1),
            transition_span,
            len(derivative_orders) - 1,
        )

        if direction < 0:
            indices = boundary_index - np.arange(1, padding_intervals + 1)
        else:
            indices = boundary_index + np.arange(1, padding_intervals + 1)
        transition_indices = indices[:transition_intervals]
        for order, (target, values) in enumerate(
            zip(arrays, transition, strict=True)
        ):
            target[transition_indices] = values * (
                direction if order % 2 else 1.0
            )

        outer_indices = indices[transition_intervals:]
        if len(outer_indices):
            outer_distance = step * np.arange(
                1, padding_intervals - transition_intervals + 1
            )
            arrays[0][outer_indices] = end_value + end_outward_first * outer_distance
            arrays[1][outer_indices] = direction * end_outward_first
            for target in arrays[2:]:
                target[outer_indices] = 0.0

    return tuple(arrays)


def _validate_common(
    *,
    name: str,
    teeth: int,
    module: float,
    pressure_angle_deg: float,
    addendum_factor: float,
    dedendum_factor: float,
    fillet_factor: float,
    clearance: float,
    root_clearance: float,
    max_backlash_deg: float | None,
    drive_start: float,
    drive_end: float,
    period: float,
    samples: int,
    padding_pitches: float,
    samples_per_radian: int,
) -> None:
    if not _SAFE_NAME.fullmatch(name):
        raise ValueError(
            "name must start with a letter or digit and contain only letters, "
            "digits, dots, underscores, and hyphens"
        )
    if teeth < MIN_TEETH:
        raise ValueError(f"teeth must be at least {MIN_TEETH}")
    if module <= 0.0:
        raise ValueError("module must be positive")
    if not 0.0 < pressure_angle_deg < MAX_PRESSURE_ANGLE_DEG:
        raise ValueError(
            f"pressure_angle_deg must be between 0 and {MAX_PRESSURE_ANGLE_DEG:g}"
        )
    if addendum_factor <= 0.0 or dedendum_factor <= 0.0 or fillet_factor < 0.0:
        raise ValueError(
            "tooth height factors must be positive and fillet_factor "
            "must be nonnegative"
        )
    if dedendum_factor <= fillet_factor:
        raise ValueError("dedendum_factor must exceed fillet_factor")
    if not math.isfinite(clearance) or clearance < 0.0:
        raise ValueError("clearance must be finite and nonnegative")
    if not math.isfinite(root_clearance) or root_clearance < 0.0:
        raise ValueError("root_clearance must be finite and nonnegative")
    if max_backlash_deg is not None and (
        not math.isfinite(max_backlash_deg) or max_backlash_deg < 0.0
    ):
        raise ValueError("max_backlash_deg must be finite and nonnegative")
    if clearance != 0.0 and max_backlash_deg is not None:
        raise ValueError("clearance and max_backlash_deg are mutually exclusive")
    if not drive_start < drive_end:
        raise ValueError("drive_start must be less than drive_end")
    if period <= 0.0:
        raise ValueError("period must be positive")
    if samples < MIN_INPUT_SAMPLES:
        raise ValueError(f"samples must be at least {MIN_INPUT_SAMPLES}")
    if padding_pitches < MIN_PADDING_PITCHES:
        raise ValueError(f"padding_pitches must be at least {MIN_PADDING_PITCHES:g}")
    if samples_per_radian < MIN_SAMPLES_PER_RADIAN:
        raise ValueError(
            f"samples_per_radian must be at least {MIN_SAMPLES_PER_RADIAN}"
        )


def _write_samples(
    path: Path,
    header: str,
    phis: np.ndarray,
    arrays: Sequence[np.ndarray],
) -> None:
    np.savetxt(
        path,
        np.column_stack((phis, *arrays)),
        delimiter=",",
        header=header,
        comments="",
        fmt="%.17g",
    )


def _run_generator(
    *,
    input_flag: str,
    input_path: Path,
    name: str,
    description: str,
    teeth: int,
    module: float,
    pressure_angle_deg: float,
    addendum_factor: float,
    dedendum_factor: float,
    fillet_factor: float,
    clearance: float,
    root_clearance: float,
    max_backlash_deg: float | None,
    domain_start: float,
    domain_end: float,
    active_start: float,
    active_end: float,
    period: float,
    cycle_delta: float,
    open_: bool,
    samples_per_radian: int,
    output_root: Path,
    generator: str | Path | None,
    extra_arguments: Sequence[str] = (),
    render: bool,
    plot: bool,
) -> GearPair:
    if generator is not None:
        raise ValueError(
            "generator overrides are not supported by the Python-only engine"
        )
    try:
        config = load_engine_config(
            input_flag=input_flag,
            input_path=input_path,
            name=name,
            description=description,
            teeth=teeth,
            module=module,
            pressure_angle_deg=pressure_angle_deg,
            addendum_factor=addendum_factor,
            dedendum_factor=dedendum_factor,
            fillet_factor=fillet_factor,
            clearance=clearance,
            root_clearance=root_clearance,
            max_backlash_deg=max_backlash_deg,
            domain_start=domain_start,
            domain_end=domain_end,
            active_start=active_start,
            active_end=active_end,
            period=period,
            cycle_delta=cycle_delta,
            open_=open_,
            extra_arguments=extra_arguments,
        )
        result = generate_geometry(config, samples_per_radian)
        result_directory = output_root / name
        result_directory.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            result_directory / "drive.csv",
            result.drive_outline,
            delimiter=",",
            header="x,y",
            comments="",
            fmt="%.17g",
        )
        np.savetxt(
            result_directory / "driven.csv",
            result.driven_outline,
            delimiter=",",
            header="x,y",
            comments="",
            fmt="%.17g",
        )
        (result_directory / "metadata.json").write_text(
            json.dumps(result.metadata, indent=2) + "\n",
            encoding="utf-8",
        )
    except (ValueError, RuntimeError, OSError) as error:
        raise GenerationError(
            f"ncgears could not generate {name!r}: {error}"
        ) from error

    pair = GearPair.load(
        output_root / name,
        generator_log=result.log,
    )
    if render:
        pair.render()
    if plot:
        pair.plot()
    return pair


def generate_from_transmission(
    expression: str | sp.Expr,
    *,
    name: str = "gear_pair",
    description: str | None = None,
    teeth: int = DEFAULT_TEETH,
    module: float = DEFAULT_MODULE,
    pressure_angle_deg: float = DEFAULT_PRESSURE_ANGLE_DEG,
    addendum_factor: float = DEFAULT_ADDENDUM_FACTOR,
    dedendum_factor: float = DEFAULT_DEDENDUM_FACTOR,
    fillet_factor: float = DEFAULT_FILLET_FACTOR,
    clearance: float = 0.0,
    root_clearance: float = 0.0,
    max_backlash_deg: float | None = None,
    drive_start: float = 0.0,
    drive_end: float = 2.0 * math.pi,
    period: float = 2.0 * math.pi,
    open_: bool = False,
    samples: int = DEFAULT_INPUT_SAMPLES,
    padding_pitches: float = DEFAULT_PADDING_PITCHES,
    samples_per_radian: int = DEFAULT_SAMPLES_PER_RADIAN,
    output_directory: str | Path = "out",
    generator: str | Path | None = None,
    render: bool = False,
    plot: bool = False,
) -> GearPair:
    """Generate a conjugate pair from the motion law ``psi(phi)``.

    ``phi`` is the drive angle in radians and the expression's value is the
    driven angle. For example, ``"phi - 0.08*sin(2*phi)"`` produces a smooth
    variable-speed 1:1 pair. The returned :class:`GearPair` contains NumPy
    outlines, verification metadata, preview rendering, and SVG/DXF exports.

    ``clearance`` is the inward face offset applied to each gear, normalized by
    ``module``. ``root_clearance`` is an additional normal offset applied only
    to cutter-generated undercut roots. Alternatively, ``max_backlash_deg``
    derives the global face offset from the requested maximum total angular
    free play of the driven gear. ``clearance`` and ``max_backlash_deg`` are
    mutually exclusive.
    """

    _validate_common(
        name=name,
        teeth=teeth,
        module=module,
        pressure_angle_deg=pressure_angle_deg,
        addendum_factor=addendum_factor,
        dedendum_factor=dedendum_factor,
        fillet_factor=fillet_factor,
        clearance=clearance,
        root_clearance=root_clearance,
        max_backlash_deg=max_backlash_deg,
        drive_start=drive_start,
        drive_end=drive_end,
        period=period,
        samples=samples,
        padding_pitches=padding_pitches,
        samples_per_radian=samples_per_radian,
    )
    parsed = _parse_expression(expression)
    parsed = sp.simplify(parsed - parsed.subs(PHI, drive_start))
    active_start = drive_start
    active_end = drive_end

    if open_:
        padding_start, padding_end = _open_padding_spans(
            parsed,
            active_start,
            active_end,
            teeth,
            padding_pitches,
            samples,
            centrode=False,
        )
        phis, active_start_index, active_end_index = _open_sample_grid(
            active_start,
            active_end,
            samples,
            padding_start,
            padding_end,
        )
        domain_start = float(phis[0])
        domain_end = float(phis[-1])
        cycle_delta = float(
            sp.N(parsed.subs(PHI, active_end) - parsed.subs(PHI, active_start))
        )
        if cycle_delta <= 0.0:
            raise ValueError("The transmission must advance over the active interval")
    else:
        domain_start = active_start
        domain_end = active_start + period
        active_end = domain_end
        for order in range(1, 4):
            derivative = sp.diff(parsed, PHI, order)
            start_value = float(sp.N(derivative.subs(PHI, domain_start)))
            end_value = float(sp.N(derivative.subs(PHI, domain_end)))
            if not math.isclose(
                start_value,
                end_value,
                rel_tol=EXPRESSION_ENDPOINT_TOLERANCE,
                abs_tol=EXPRESSION_ENDPOINT_TOLERANCE,
            ):
                raise ValueError(
                    f"Closed mode requires transmission derivative order {order} "
                    "to be periodic"
                )
        cycle_delta = float(
            sp.N(parsed.subs(PHI, domain_end) - parsed.subs(PHI, domain_start))
        )
        if cycle_delta <= 0.0:
            raise ValueError("Closed mode requires a positive cycle advance")
        exact_driven_teeth = teeth * period / cycle_delta
        driven_teeth = round(exact_driven_teeth)
        if driven_teeth <= 0 or not math.isclose(
            exact_driven_teeth,
            driven_teeth,
            rel_tol=TOOTH_COUNT_ABS_TOLERANCE,
            abs_tol=TOOTH_COUNT_ABS_TOLERANCE,
        ):
            raise ValueError(
                "Closed mode requires teeth * period / cycle advance to be an "
                "integer; adjust the drive tooth count or motion law"
            )
        sample_multiple = teeth // math.gcd(teeth, driven_teeth)
        sample_count = (
            (samples + sample_multiple - 1) // sample_multiple
        ) * sample_multiple
        phis = np.linspace(domain_start, domain_end, sample_count, endpoint=False)

    arrays = (
        _evaluate_open_with_padding(
            parsed,
            phis,
            active_start_index,
            active_end_index,
            maximum_transition_span=(active_end - active_start) / teeth,
            centrode=False,
        )
        if open_
        else _evaluate(parsed, phis, (0, 1, 2, 3))
    )
    if np.any(arrays[1] <= MIN_MOTION_RATIO):
        raise ValueError(
            "The transmission derivative must stay strictly positive over the "
            "requested interval"
        )

    output_root = Path(output_directory).expanduser().resolve()
    sample_directory = output_root / name
    sample_directory.mkdir(parents=True, exist_ok=True)
    transmission_path = sample_directory / "transmission.csv"
    _write_samples(
        transmission_path,
        "phi,psi,psi1,psi2,psi3",
        phis,
        arrays,
    )
    return _run_generator(
        input_flag="--transmission-csv",
        input_path=transmission_path,
        name=name,
        description=description or f"psi(phi) = {sp.sstr(parsed)}",
        teeth=teeth,
        module=module,
        pressure_angle_deg=pressure_angle_deg,
        addendum_factor=addendum_factor,
        dedendum_factor=dedendum_factor,
        fillet_factor=fillet_factor,
        clearance=clearance,
        root_clearance=root_clearance,
        max_backlash_deg=max_backlash_deg,
        domain_start=domain_start,
        domain_end=domain_end,
        active_start=active_start,
        active_end=active_end,
        period=period,
        cycle_delta=cycle_delta,
        open_=open_,
        samples_per_radian=samples_per_radian,
        output_root=output_root,
        generator=generator,
        render=render,
        plot=plot,
    )


def generate_from_centrode(
    expression: str | sp.Expr,
    *,
    name: str = "centrode_pair",
    description: str | None = None,
    teeth: int = DEFAULT_TEETH,
    module: float = DEFAULT_MODULE,
    pressure_angle_deg: float = DEFAULT_PRESSURE_ANGLE_DEG,
    addendum_factor: float = DEFAULT_ADDENDUM_FACTOR,
    dedendum_factor: float = DEFAULT_DEDENDUM_FACTOR,
    fillet_factor: float = DEFAULT_FILLET_FACTOR,
    clearance: float = 0.0,
    root_clearance: float = 0.0,
    max_backlash_deg: float | None = None,
    drive_start: float = 0.0,
    drive_end: float = 2.0 * math.pi,
    period: float = 2.0 * math.pi,
    open_: bool = False,
    samples: int = DEFAULT_INPUT_SAMPLES,
    padding_pitches: float = DEFAULT_PADDING_PITCHES,
    reference_center_distance: float | None = None,
    target_cycle_delta: float = 2.0 * math.pi,
    samples_per_radian: int = DEFAULT_SAMPLES_PER_RADIAN,
    output_directory: str | Path = "out",
    generator: str | Path | None = None,
    render: bool = False,
    plot: bool = False,
) -> GearPair:
    """Generate a conjugate pair from the drive pitch radius ``r(phi)``.

    The radius expression may use arbitrary units. It is scaled so the drive
    pitch length equals ``teeth * pi * module``. When no reference center
    distance is supplied, ncgears solves one for ``target_cycle_delta``.
    ``clearance``, ``root_clearance``, and ``max_backlash_deg`` have the same
    meanings as in :func:`generate_from_transmission`.
    """

    _validate_common(
        name=name,
        teeth=teeth,
        module=module,
        pressure_angle_deg=pressure_angle_deg,
        addendum_factor=addendum_factor,
        dedendum_factor=dedendum_factor,
        fillet_factor=fillet_factor,
        clearance=clearance,
        root_clearance=root_clearance,
        max_backlash_deg=max_backlash_deg,
        drive_start=drive_start,
        drive_end=drive_end,
        period=period,
        samples=samples,
        padding_pitches=padding_pitches,
        samples_per_radian=samples_per_radian,
    )
    if reference_center_distance is not None and reference_center_distance <= 0.0:
        raise ValueError("reference_center_distance must be positive")
    if target_cycle_delta <= 0.0:
        raise ValueError("target_cycle_delta must be positive")

    parsed = _parse_expression(expression)
    active_start = drive_start
    active_end = drive_end
    if open_:
        padding_start, padding_end = _open_padding_spans(
            parsed,
            active_start,
            active_end,
            teeth,
            padding_pitches,
            samples,
            centrode=True,
        )
        phis, active_start_index, active_end_index = _open_sample_grid(
            active_start,
            active_end,
            samples,
            padding_start,
            padding_end,
        )
        domain_start = float(phis[0])
        domain_end = float(phis[-1])
    else:
        domain_start = active_start
        domain_end = active_start + period
        active_end = domain_end
        for order in range(3):
            derivative = sp.diff(parsed, PHI, order)
            start_value = float(sp.N(derivative.subs(PHI, domain_start)))
            end_value = float(sp.N(derivative.subs(PHI, domain_end)))
            if not math.isclose(
                start_value,
                end_value,
                rel_tol=EXPRESSION_ENDPOINT_TOLERANCE,
                abs_tol=EXPRESSION_ENDPOINT_TOLERANCE,
            ):
                raise ValueError(
                    f"Closed mode requires centrode derivative order {order} "
                    "to be periodic"
                )
        phis = np.linspace(domain_start, domain_end, samples, endpoint=False)

    arrays = (
        _evaluate_open_with_padding(
            parsed,
            phis,
            active_start_index,
            active_end_index,
            maximum_transition_span=(active_end - active_start) / (4.0 * teeth),
            centrode=True,
        )
        if open_
        else _evaluate(parsed, phis, (0, 1, 2))
    )
    if np.any(arrays[0] <= 0.0):
        raise ValueError(
            "The centrode radius must stay strictly positive over the requested "
            "interval"
        )

    output_root = Path(output_directory).expanduser().resolve()
    sample_directory = output_root / name
    sample_directory.mkdir(parents=True, exist_ok=True)
    centrode_path = sample_directory / "centrode.csv"
    _write_samples(
        centrode_path,
        "phi,radius,radius1,radius2",
        phis,
        arrays,
    )
    extra_arguments: list[str] = []
    if reference_center_distance is not None:
        extra_arguments.extend(
            ["--centrode-center-distance", repr(reference_center_distance)]
        )
    return _run_generator(
        input_flag="--centrode-csv",
        input_path=centrode_path,
        name=name,
        description=description or f"drive centrode r(phi) = {sp.sstr(parsed)}",
        teeth=teeth,
        module=module,
        pressure_angle_deg=pressure_angle_deg,
        addendum_factor=addendum_factor,
        dedendum_factor=dedendum_factor,
        fillet_factor=fillet_factor,
        clearance=clearance,
        root_clearance=root_clearance,
        max_backlash_deg=max_backlash_deg,
        domain_start=domain_start,
        domain_end=domain_end,
        active_start=active_start,
        active_end=active_end,
        period=period,
        cycle_delta=target_cycle_delta,
        open_=open_,
        samples_per_radian=samples_per_radian,
        output_root=output_root,
        generator=generator,
        extra_arguments=extra_arguments,
        render=render,
        plot=plot,
    )


# The most common use starts with a motion law, so it receives the shortest
# name. The explicit function remains available for discoverability.
generate = generate_from_transmission


def generate_bevel_from_transmission(
    expression: str | sp.Expr,
    *,
    name: str = "bevel_pair",
    description: str | None = None,
    teeth: int = DEFAULT_TEETH,
    module: float = DEFAULT_MODULE,
    shaft_angle_deg: float = 90.0,
    face_width: float | None = None,
    pressure_angle_deg: float = DEFAULT_PRESSURE_ANGLE_DEG,
    addendum_factor: float = DEFAULT_ADDENDUM_FACTOR,
    dedendum_factor: float = DEFAULT_DEDENDUM_FACTOR,
    fillet_factor: float = DEFAULT_FILLET_FACTOR,
    clearance: float = 0.0,
    root_clearance: float = 0.0,
    max_backlash_deg: float | None = None,
    drive_start: float = 0.0,
    drive_end: float = 2.0 * math.pi,
    period: float = 2.0 * math.pi,
    open_: bool = False,
    samples: int = DEFAULT_INPUT_SAMPLES,
    padding_pitches: float = DEFAULT_PADDING_PITCHES,
    samples_per_radian: int = DEFAULT_SAMPLES_PER_RADIAN,
    mesh_max_error: float = DEFAULT_MESH_MAX_ERROR_MODULES,
    output_directory: str | Path = "out",
    generator: str | Path | None = None,
    export_meshes: bool = True,
    render: bool = False,
    plot: bool = False,
) -> BevelGearPair:
    """Generate a 3D spherical-envelope bevel pair from ``psi(phi)``.

    The motion law defines two common-apex spherical pitch curves. Working
    flanks are analytical envelopes of rolling great-circle crown-rack flanks;
    the source planar outlines remain separate 2D artifacts. ``module`` is the
    outer spherical module and ``face_width`` is radial from the common apex.
    """

    pair = generate_from_transmission(
        expression,
        name=name,
        description=description,
        teeth=teeth,
        module=module,
        pressure_angle_deg=pressure_angle_deg,
        addendum_factor=addendum_factor,
        dedendum_factor=dedendum_factor,
        fillet_factor=fillet_factor,
        clearance=clearance,
        root_clearance=root_clearance,
        max_backlash_deg=max_backlash_deg,
        drive_start=drive_start,
        drive_end=drive_end,
        period=period,
        open_=open_,
        samples=samples,
        padding_pitches=padding_pitches,
        samples_per_radian=samples_per_radian,
        output_directory=output_directory,
        generator=generator,
        render=render,
        plot=plot,
    )
    return pair.to_bevel(
        shaft_angle_deg=shaft_angle_deg,
        face_width=face_width,
        mesh_max_error=mesh_max_error,
        export_meshes=export_meshes,
    )


def generate_bevel_from_centrode(
    expression: str | sp.Expr,
    *,
    name: str = "bevel_centrode_pair",
    description: str | None = None,
    teeth: int = DEFAULT_TEETH,
    module: float = DEFAULT_MODULE,
    shaft_angle_deg: float = 90.0,
    face_width: float | None = None,
    pressure_angle_deg: float = DEFAULT_PRESSURE_ANGLE_DEG,
    addendum_factor: float = DEFAULT_ADDENDUM_FACTOR,
    dedendum_factor: float = DEFAULT_DEDENDUM_FACTOR,
    fillet_factor: float = DEFAULT_FILLET_FACTOR,
    clearance: float = 0.0,
    root_clearance: float = 0.0,
    max_backlash_deg: float | None = None,
    drive_start: float = 0.0,
    drive_end: float = 2.0 * math.pi,
    period: float = 2.0 * math.pi,
    open_: bool = False,
    samples: int = DEFAULT_INPUT_SAMPLES,
    padding_pitches: float = DEFAULT_PADDING_PITCHES,
    reference_center_distance: float | None = None,
    target_cycle_delta: float = 2.0 * math.pi,
    samples_per_radian: int = DEFAULT_SAMPLES_PER_RADIAN,
    mesh_max_error: float = DEFAULT_MESH_MAX_ERROR_MODULES,
    output_directory: str | Path = "out",
    generator: str | Path | None = None,
    export_meshes: bool = True,
    render: bool = False,
    plot: bool = False,
) -> BevelGearPair:
    """Generate a 3D spherical-envelope bevel pair from drive radius ``r(phi)``."""

    pair = generate_from_centrode(
        expression,
        name=name,
        description=description,
        teeth=teeth,
        module=module,
        pressure_angle_deg=pressure_angle_deg,
        addendum_factor=addendum_factor,
        dedendum_factor=dedendum_factor,
        fillet_factor=fillet_factor,
        clearance=clearance,
        root_clearance=root_clearance,
        max_backlash_deg=max_backlash_deg,
        drive_start=drive_start,
        drive_end=drive_end,
        period=period,
        open_=open_,
        samples=samples,
        padding_pitches=padding_pitches,
        reference_center_distance=reference_center_distance,
        target_cycle_delta=target_cycle_delta,
        samples_per_radian=samples_per_radian,
        output_directory=output_directory,
        generator=generator,
        render=render,
        plot=plot,
    )
    return pair.to_bevel(
        shaft_angle_deg=shaft_angle_deg,
        face_width=face_width,
        mesh_max_error=mesh_max_error,
        export_meshes=export_meshes,
    )


generate_bevel = generate_bevel_from_transmission
