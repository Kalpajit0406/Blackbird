# Agent vehicle workflow — build a detailed plane from a blueprint

For AI agents: this is the supported path from a measured station
table (or plain numbers) to a validated, measured 3D airplane model
with GLB/STL outputs, a mass/metrics report, a three-view drawing,
and an optional STEP export. Everything below is measured by the
builder, never guessed; anything the builder cannot compute is named
missing.

## Two entry points

- **CLI:** `blackbird vehicle <kind> <out_dir> [--params <json>]
  [--drawing <svg>] [--step] [--materials-dir <dir>]`
- **MCP:** tools `vehicle.build`, `vehicle.report`, `cad.validate`
  (stdio JSON-RPC server in `crates/blackbird-mcp`).
  - `vehicle.build` args: `kind` (`drone` | `airplane` |
    `blueprint-airplane`), `params` (object), `out_dir`
    (project-relative), `drawing` (bool), `step` (bool).
  - `vehicle.report` args: `kind`, `params`. Builds in memory, writes
    no files.
  - `cad.validate` args: `path` (project-relative mesh file),
    `units` (`m` | `mm` | `cm` | `in` | `ft`; default `m`).

Both write, per build: `model.glb` (named parts + material labels),
one STL per part, and `mass_report.json`. The writer reloads every
STL and re-validates it before succeeding.

## Kind 1 — `airplane` (numbers)

Lofted cambered sections (64 ring points, 41 span stations), ogive
nose fuselage (61×48), separate canopy, dihedral wing + winglets,
ailerons/elevator/rudder with hinge gaps, tricycle gear. Strict JSON
(`deny_unknown_fields` — a typo is refused by name). All fields have
defaults equal to the original hard-coded values, so old JSON files
keep working and omitted fields use the legacy geometry.

| Field | Default | Meaning |
|---|---|---|
| `fuselage_length_m` | 7.0 | nose to tail apex |
| `fuselage_radius_m` | 0.85 | max fuselage radius |
| `wing_span_m` | 10.0 | full span |
| `wing_root_chord_m` / `wing_tip_chord_m` | 1.6 / 1.1 | wing chords |
| `tail_span_m`, `tail_chord_m`, `fin_height_m` | 3.2, 0.9, 1.4 | tail group |
| `wing_dihedral_deg`, `wing_incidence_deg` | 3, 2 | wing angles |
| `winglets`, `hinge_gap_m`, `tail_arm_m` | true, 0.01, 1.0 | details |
| `wing_x_fraction` | 0.35 | root leading-edge x as fraction of fuselage length (was hard-coded 0.35) |
| `wing_sweep_deg` | atan(0.06) in degrees (≈3.4336) | leading-edge sweep (was hard-coded tan = 0.06) |
| `wing_airfoil`, `tail_airfoil` | `"4412"` | NACA 4-digit codes (was forced 4412) |
| `nose_fraction`, `tail_taper_fraction` | 0.18, 0.55 | fuselage profile fractions (were hard-coded) |
| `canopy_x_fraction`, `canopy_length_fraction` | 0.16, 0.22 | canopy place/size fractions (were hard-coded) |
| `engine` | null | `{propeller_radius_m, blades, pitch_deg, chord_m, spinner_radius_m, standoff_m}`; builds a twisted-blade propeller + hub/spinner part at the nose |

## Kind 2 — `blueprint-airplane` (station table)

The blueprint path. Axes: X nose→tail, Y span, Z up, metres.

```json
{
  "fuselage_stations": [{"x_m":0.0,"radius_m":0.0}, {"x_m":2.2,"radius_m":0.60}, {"x_m":8.28,"radius_m":0.0}],
  "wing_stations": [{"span_m":0.0,"chord_m":1.63,"sweep_x_m":2.10,"twist_deg":0.0,"airfoil_id":"2412"},
                    {"span_m":5.5,"chord_m":0.92,"sweep_x_m":2.56,"twist_deg":-2.0,"airfoil_id":"2412"}],
  "tail_stations": [ ... ], "fin_stations": [ ... ],
  "aileron": {"start_fraction":0.55,"end_fraction":1.0,"chord_fraction":0.28},
  "elevator": {"start_fraction":0.0,"end_fraction":1.0,"chord_fraction":0.28},
  "rudder":  {"start_fraction":0.0,"end_fraction":1.0,"chord_fraction":0.28},
  "wing_airfoil": "2412", "tail_airfoil": "0012", "control_airfoil": "2412",
  "canopy": {"x_m":1.3,"length_m":1.6,"width_m":0.75,"height_m":0.35},
  "engine": {"propeller_radius_m":0.95,"blades":2,"pitch_deg":14.0,"chord_m":0.12,"spinner_radius_m":0.15,"standoff_m":0.08}
}
```

Rules, all refused by name before any geometry is built:

- Fuselage: at least 3 stations; `x_m` finite, ≥ 0, strictly
  increasing; `radius_m` finite and ≥ 0; a zero radius only at the
  nose/tail apex (it closes the loft), never mid-fuselage.
- Surfaces: at least 2 stations; `span_m` strictly increasing from
  the root; `chord_m` positive. `span_m` is the **half-span** for
  wing/tail (mirrored to the other side) and the height for the fin.
- `airfoil_id` per station is a NACA 4-digit code (`"2412"`,
  `"0012"`). **Limitation, named:** one lofted panel has one section,
  so mixed codes in one surface are refused by name — give every
  station the same code, or omit `airfoil_id` to inherit the surface
  code (`wing_airfoil` default `"4412"`, `tail_airfoil` default
  `"4412"`). UIUC `.dat` sections are **not** accepted on the
  blueprint path: there is no cross-crate airfoil-file loader in
  `blackbird-cad`, and inventing coordinates would fake the section.
  Use the analytic NACA 4-digit code for the nearest section.
- Control ranges: `0 ≤ start_fraction < end_fraction ≤ 1`,
  `chord_fraction` in 0.05..=0.9. Fractions are of the tip span and
  of the local chord.
- One analytic section per surface is applied along the loft;
  chord/twist/sweep follow the table piecewise-linearly between
  stations (the loft is densified so the built shape follows the
  table, not just its endpoints).

## Report metrics (`VehicleReport`)

Measured from the built meshes:

- Per part: volume, centre of mass, bounding box, triangle count,
  `valid_for_solver` (watertight/manifold/positive-volume checks),
  `not_modelled` list.
- Mass per part and total **only** when a density is supplied for
  that material (CLI `--materials-dir`; the MCP path has no materials
  database, so masses are named missing there — never guessed).
- `overall_length_m` / `overall_span_m` / `overall_height_m`: union
  bounding box of all parts.
- `wing_area_m2`: upward-facing wing triangles projected to the X-Y
  plane (planform). `mean_chord_m = area / span`,
  `aspect_ratio = span² / area`.
- `metrics_missing`: every metric that could not be computed, with
  the reason, by name.
- `expected_bbox_m` / `bbox_difference_m`: analytic envelope from the
  input numbers vs the measured box (airplane and blueprint kinds).

## Drawing

`--drawing <svg>` (CLI) or `"drawing": true` in `vehicle.build`:
front / top / side orthographic views of the **actual meshes**, with
the overall dimensions, a span dimension line in the top view, and a
1 m scale bar. Drawing coordinates are metres.

## STEP export

`--step` / `"step": true`: writes each part STL to a FreeCAD Python
script (`build_step_export_script`) and runs external `freecadcmd`
(never linked — licence boundary). The result is reloaded through
`import_step_external` and its volume compared with the STL total
(1% gate). If `freecadcmd` is absent the result carries
`step_error` naming it; no STEP file is faked.

## What is still not modelled

Listed per part in `not_modelled`: engine internals/propeller shaft
and mounts (the propeller blades and spinner are modelled when
`engine` is given), cockpit interior and systems, glazing
transparency/frame, hinge brackets and actuators, landing-gear
struts/wheels detail beyond the simple gear legs. True B-rep
(curved-surface) solids exist only via the external FreeCAD step
above; the in-Rust model is a validated mesh.
