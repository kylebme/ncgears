"""Generate and export a straight-tooth noncircular bevel gear pair."""

import ncgears

pair = ncgears.generate_bevel(
    "phi - 0.08*sin(2*phi)",
    teeth=24,
    module=1.5,
    shaft_angle_deg=90.0,
    face_width=6.0,
    name="two_lobe_bevel",
)

print(pair.summary())
print(f"Drive mesh: {pair.drive_mesh.triangle_count} triangles")
print(f"Driven mesh: {pair.driven_mesh.triangle_count} triangles")
print(f"Files: {pair.directory}")
