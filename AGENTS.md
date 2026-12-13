# AGENTS.md — Project Blackbird: Guide for Future Agents

> Read this file first. Then read `Plan.md`, `README.md`, and the docs in
> `docs/` that match your task. If this file and the code differ, the code
> is correct. Update this file when you change a command, a crate boundary,
> a limit, or a status label.

## 1. What this project is

Project Blackbird is an open-source (`MIT OR Apache-2.0`), headless-first
aerodynamics and fluid-dynamics simulator in Rust. It is built for two users:
human engineers and AI agents. JSON on stdout, files, and stdio is the main
interface. The GUI is optional.

- Root: `Cargo.toml` is one workspace. Resolver is `2`. Edition is `2021`.
  Version is `0.1.0` for every crate.
- Toolchain: Rust `1.98.1` stable, pinned in `rust-toolchain.toml`, with
  `clippy` and `rustfmt` components.
- Target host for measured results: Dell G15 5530, Windows MSVC
  (`x86_64-pc-windows-msvc`), NVIDIA RTX 3050 Laptop 6 GB.
  See `docs/HARDWARE_BASELINE.md`.
- Style rules: `.editorconfig` — LF endings, final newline, 4 spaces in
  `.rs` and `.ps1`, 2 spaces in docs/config. `.ps1` files use CRLF.

## 2. Current state — read this before you trust the plan

Check the current branch first (`git branch --show-current`). Branch
names in older notes may be stale; the code on this branch is the truth.
`Plan.md` describes Phases 0-3 as a roadmap; several items it lists as
future work already exist as code. Do not re-implement something because
`Plan.md` calls it future work. Check the crate first.

Honest status labels are a project rule. Every feature is one of:
`design-only` / `draft` / `built` / `compiled` / `run-proven`.
Nothing counts as done until its exit criteria in
`docs/VALIDATION_GATES.md` are measured on the Dell host and the
`blackbird verify` harness passes. Never mark a case "validated" yourself;
only `blackbird verify` (or the equivalent test) can pass a gate.

What exists today, by solver tier (see Section 6 for detail and limits):

| Tier | Code location | State |
|---|---|---|
| 0 — 2D panel + IBL, NeuralFoil-style cross-check | `blackbird-solvers::panel_2d`, `::neuralfoil` | Built; attached flow only |
| 1 — Horseshoe VLM, BEMT propwash, Dryden gust, unsteady/dynamic stall | `::vlm`, `::propulsion`, `::gust`, `::unsteady` | Built (Steps 4–6, 9) |
| 2 — D3Q19 LBM: CPU Poiseuille solver + GPU MLUPS benchmark | `blackbird-solvers::lbm`, `blackbird-gpu::lbm` | Built as benchmark/proof; not a full external-flow solver |
| 3 — Cell-centred RANS: SIMPLE FVM, laminar/steady, SA and k-omega SST available | `blackbird-solvers::rans` | Built on a structured demo mesh; Re=1000 step + Re=50 channel gates; not a Gmsh/CGNS solver yet |
| Cross-cutting — scene dispatch + preflight | `blackbird-solvers::scene_run`, `blackbird-core::preflight` | Built: one run path for every CPU solver; blockers stop a bad scene before any solve |

## 3. How to build, test, and run

### Windows — always use the wrapper

The Dell host has global MinGW `CC`/`CXX` variables. Plain `cargo` can
then produce `LNK1143`. Always build through the wrapper, which loads
the MSVC environment and clears `CC`, `CXX`,
`CC_x86_64-pc-windows-msvc`, `CXX_x86_64-pc-windows-msvc`, `TARGET_CC`,
`TARGET_CXX`, `HOST_CC`, `HOST_CXX`:

```powershell
.\scripts\cargo-msvc.ps1 test --workspace --locked
.\scripts\cargo-msvc.ps1 clippy --workspace --all-targets -- -D warnings
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- verify
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- polar --airfoil 0012 --alpha-start 0 --alpha-end 8 --alpha-step 2
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- run scripts/examples/polar_sweep.rn
.\scripts\cargo-msvc.ps1 run --release -p blackbird-ui --bin blackbird-ui   # optional GUI
```

### Linux

```bash
./scripts/build-linux.sh headless   # workspace minus blackbird-ui, release
./scripts/build-linux.sh ui         # GUI only
./scripts/build-linux.sh all        # everything
./scripts/build-linux.sh verify     # test + clippy + blackbird verify
```

### CI

`.github/workflows/ci.yml` runs on Ubuntu and Windows for branches
`main`, `linux-ui`, `rune-scripting` only (note: not `phase1-realism`):
build without UI → `cargo test --workspace --locked` →
clippy with `-D warnings` → `blackbird verify` →
`script check` + `run` on `scripts/examples/polar_sweep.rn`.
Keep the workspace clippy-clean; warnings are errors in CI.

### Smallest useful checks

Change code, then run the narrowest check that covers it: the crate's
tests, then `verify` for solver changes, then clippy for the workspace.
Do not run the full suite for a docs-only change.

## 4. Non-negotiable rules

1. **Licence**: `MIT OR Apache-2.0` in every crate (`license.workspace = true`).
2. **Oracle boundary**: GPL/LGPL tools — SU2, OpenFOAM, OpenLB, waLBerla,
   XFOIL, AVL, Gmsh, FreeCAD — are external validators or separate CLI
   processes only. Never link, vendor, or copy them. Their numbers may be
   stored as reference data (see `cases/*/xfoil_ref.json`).
3. **FluidX3D prohibition**: its licence is custom non-commercial. Never
   copy its code. Reimplement methods only from open papers, e.g.
   Lehmann (2022), *Computation* 10(6):92, for Esoteric-Pull / FP16 storage.
4. **Do-not-take crates** (do not add as dependencies): `pravash`,
   `oxiphysics`, `lbm-rs`, `bevy-sph`, `fvx`, `deep_causality_cfd`,
   `nsbu-solver`, `occt-sys`, `opencascade-rs`, `fornjot`, `voxelize-rs`,
   `hdf5`, `ocl`, `vulkano`, `rust-gpu`, `gpgpu`, `rust-cuda`/`cust`.
5. **Naming**: crates are `blackbird-*`. Binaries are `blackbird` (CLI),
   `blackbird-mcp` (MCP server), `blackbird-d` (headless job daemon,
   Section 15) and `blackbird-ui` (GUI).
6. **Local-first**: no GitHub repo creation, no push, no crates.io
   publish without explicit user approval.
7. **Fail loudly**: unknown units, non-watertight meshes, an unknown
   future `schema_version`, or a VRAM budget over the hard limit must
   error immediately with a structured diagnostic. Never guess silently.
8. **No silent floors**: `x.max(1e-6)` in front of a division is the same
   fault as guessing. If an input has no physical value, the function
   returns `Result` and names the field. This applies to solver physics
   (BEMT inflow, hover/hover-switch, live wind heights and reference
   speeds, the FSI mass matrix, `sigma = M/W`, the motor parameters), not
   just to I/O. A floor is allowed only where it is a *named constant with
   a stated reason* for a quantity that is genuinely bounded below
   (`SIGMA_SCALE_MIN_MEAN_M_S`, `FRICTION_REGULARIZATION_M_S`), and it
   must be documented beside the constant. A measurement a backend cannot
   take is `None`, not a made-up number.

## 5. Workspace layout and dependencies

Real dependency direction (from the `Cargo.toml` files — trust this over
older diagrams when they differ):

```text
blackbird-core     ← everything (no internal deps)
blackbird-cad      → core types only via serde/sha2 (standalone)
blackbird-solvers  → core
blackbird-gpu      → core
blackbird-data     → core
blackbird-daemon   → core, solvers, gpu       (library + `blackbird-d` binary)
blackbird-structures → core, cad
blackbird-circuit    → standalone (MNA/SPICE-style circuit solver; serde only)
blackbird-emag       → core
blackbird-opt        → core
blackbird-cluster    → core, gpu
blackbird-live       → core, gpu, solvers, structures
blackbird-script     → core, daemon, data, solvers
blackbird-mcp        → core, cad, daemon, script, solvers
blackbird-cli        → core, cad, solvers, gpu, data, script, structures, live
blackbird-ui         → core, cad, cluster, emag, gpu, live, opt, solvers, structures (GUI; excluded from headless/CI builds)
```

Design rule: **library-first, thin adapters**. All simulation logic lives
in `core`, `cad`, `solvers`, and `gpu`. CLI, daemon, MCP, and UI call the
same library API. Scripts sit above the solvers and below the adapters;
a script orchestrates solves, it never runs inside a solver hot path.
The UI holds no simulation logic of its own.

Shared versions are pinned once in the root `[workspace.dependencies]`
(anyhow, clap 4 derive, faer, glam, naga 31, nalgebra, ndarray, rune
`=0.14.2`, serde/serde_json, sha2, stl_io, thiserror, toml, tracing, wgpu 31).
`naga` is a dev-only dependency of `blackbird-ui` (it parses and validates
`shaders.wgsl` in a test) and is pinned to the same version `wgpu` 31 links,
so the shader a test checks is the shader the renderer compiles.
Add a crate there first; per-crate pins exist only for `ureq`, `bytemuck`,
`rayon`, and the egui stack.

Display-vertex and uniform conventions in `blackbird-ui` (change these
only with the matching gate):

- `MeshVertex::surface` (`[f32; 2]`, `@location(3)`) is the **surface
  class**, not a UV: `x = 0` is a modelled body, `x = 1` is the ground
  quad / terrain. The shader uses it to pick between two procedural
  texture densities. `y` is reserved.
- `Uniforms.tex` = `[model coarse freq, model fine freq, model extent,
  ground coarse freq]` (cycles per metre) and `output.y` = ground fine
  freq. Frequencies are derived by `texel_frequencies` /
  `env_texel_frequencies` from the body and ground spans, never typed as
  a cycles-per-metre literal: a fixed frequency (the old `6.0` / `42.0`)
  made the material a different substance on every model, and one number
  cannot serve a 6 m wing and a 240 m terrain in the same scene.
- `Uniforms.cloud` = `[cover, advection m/s, wavelength m, time s]`, and the
  shader's `cloud_shadow_at` applies it **per fragment** on both the BRDF
  path and the data-field path. It is the same unit-mean travelling pattern
  as `Lighting::cloud_shadow`, which carries the tests. Do not fold a cloud
  sample into `pbr_mode.y`: that slot is the raw `sun_intensity`, and a
  single pattern sample taken at the model centre dims every pixel equally
  (it is an exposure control, not a shadow).
- `Uniforms.inv_view_proj` exists for `vs_sky`/`fs_sky`, which draw
  `sky_env` as the background by unprojecting the far plane. It must be the
  inverse of the same `view_proj` the geometry uses, the sky pipeline is
  bound before the grid and the geometry, and it writes no depth.
- `DisplaySnapshot::ground_extent_m` is the ground's measured span; the
  model box (`bbox_min`/`bbox_max`) excludes the ground, which is
  appended after the box is taken.
- `WingDisplay` carries the planform, not just a span: `root_chord_m`,
  `tip_chord_m`, `sweep_deg`, `dihedral_deg`. The section is scaled per
  station (`c(z) = root + (tip - root)*|z|/(b/2)`) and placed by
  `(u*c + z*tan(sweep), v*c + z*tan(dihedral), z)`, with the normal taken
  from the true span direction so a tapered wing shades as a surface and
  not a prism. A unit chord drew a 1.5 m root as 1 m. `main::display_wing`
  reads the numbers from `ComponentParams::Wing`; `WingDisplay::new` stays
  the rectangular/unit-chord constructor for section-only callers.
  A planform that cannot scale a section falls back *and* reports through
  `DisplaySnapshot::planform_note` (`planform_warning()`), never silently.
  The angles are **solved**, not just drawn: `WingConfig` carries
  `sweep_deg` / `dihedral_deg` (zero is unswept, not written, so old scenes
  keep their hash), `scene_run` puts them on the station lattice, and
  `stations_from_planform` is the one bridge from a planform to lattice
  geometry. `main::display_wing` reads the same numbers — assembly first,
  then the solver block, then a labelled 2 m aid — so the view cannot show
  a planform the solve ignored. `propwash` wraps the flat sheet and refuses
  a planform it cannot consume.
- `WingDisplay::height_m` is the case's flight height above the terrain's
  mean plane (`at_height`, `height_is_usable`), placed as
  `y*c + z*dihedral + height_m`. `main::display_wing` reads it from
  `CaseScene::flight_height_agl_m()` — the one precedence authority — so a
  scene that states 30 m is drawn at 30 m. A non-finite height is refused
  through `planform_note` and drawn at the datum, never sheared by NaN.
  The datum grid and the flat shadow catcher sit on `ground_plane_y`
  (0.0 when a height is stated; a small drop when the section is on the
  datum) and the grid spans the model instead of a fixed 1.5 m square.
- **The ribbon pipeline does not write depth, so ribbons are submitted
  after the opaque geometry.** `depth_ro` is `LessEqual` with writes off;
  a ribbon drawn first passes against the cleared buffer, writes nothing,
  and the next opaque surface paints over it. Drawn before the mesh, the
  datum grid and the triad's two horizontal arms disappeared under the
  ground receiver, leaving `cases/swept_wing_render` a blank slab with one
  green spike. Grid, wireframe, streamlines and slice all draw after the
  mesh for this reason.
- `build_ground_grid_and_axes` puts the triad at `AXES_CORNER_FRAC` (0.42)
  of the grid's half-width along `+X` / `-Z`, with arms of `AXES_ARM_FRAC`
  (0.18), not at the origin: the origin is the root leading edge of every
  wing in the repo, so the body hid the horizontal arms. The grid sits
  `GRID_LIFT_FRAC` (1e-3 of the scene diagonal) above the receiver's own
  plane, whose authority is `ground_receiver_bounds`. Gates:
  `the_axes_triad_stands_clear_of_the_model_and_on_the_ground`,
  `the_grid_is_drawn_in_front_of_the_shadow_receiver`.
- **The flat receiver is a lattice, not a quad, and its rim dissolves
  into the horizon.** `GROUND_RECEIVER_CELLS = 12` (13x13 =
  `GROUND_RECEIVER_VERTICES` = 169 vertices), Chebyshev `rho`,
  `ground_coverage_at(rho)` cubic ease from `GROUND_RECEIVER_OPAQUE_FRAC`
  (0.55) to zero at the rim, winding `[i0, i2, i1, i1, i2, i3]` (+y
  facing). `MeshVertex::surface.y` carries the coverage; `fs_mesh`'s
  `dissolve_ground` mixes toward `present(sky_env(-to_eye), px)` by
  `1 - coverage`, **gated on `surface.x > 0.5`** (body vertices carry
  `surface.y = 0`, so an ungated dissolve replaced every model with sky).
  The ray is `-to_eye`: `view_dir` points surface-to-eye, so passing it
  sampled the zenith and every floor converged on pale blue overhead. A
  terrain sets `surface.y = 1.0` — real ground to its rim, no dissolve.
  The visible fade is **depth-based** (`GROUND_HAZE_NEAR_FRAC` 0.35 /
  `GROUND_HAZE_FAR_FRAC` 0.98 of the receiver's furthest point, carried in
  `Uniforms.output.z/w`): grazing incidence compresses world distance
  ~60:1 at 1 deg, so a world-space band always reads as a line. The per-
  vertex coverage is only the guarantee that no edge is ever drawn.
  Gate: `the_shadow_catcher_dissolves_at_its_rim`. Every test that wants
  "the model without the ground" must exclude it by `surface.x > 0.5` or
  by `GROUND_RECEIVER_VERTICES`, never by a literal 4: a position-based
  lookup answered itself with ground vertices once the receiver grew to
  twice the model's footprint.
- `DisplaySnapshot::ground_bounds` is the receiver's *measured* box; the
  viewport unions that into the light frustum, not a quad re-derived from
  `bbox`. A 35 m wing over 90 m of terrain put the real ground outside the
  light frustum, so the hills sampled the shadow map outside [0,1].
- `DisplaySnapshot::framing_bounds()` is what the camera frames: the model
  plus `GROUND_WINDOW_APRON` (0.5) of its horizontal half-diagonal all
  round, with ground taken into the box only while it lies inside that
  window. The window is a fraction of the **model**, never of the clearance:
  the old `0.5 * gap` version made a 6 m wing at 20 m over 240 m of terrain a
  12 %-high speck on the top edge of the picture, because
  `OrbitCamera::frame_bounds` fits a sphere and 9 m of extra radius buries a
  3 m half-span. The terrain is a real mesh and fills the background of any
  downward view on its own, so "framing the body puts the ground out of
  shot" is no longer true (it was true of the shadow-catcher quad). A wing a
  metre off the ground still brings the terrain, and its shadow, into the
  box. Gate: `the_frame_is_sized_by_the_model_not_by_the_flight_height`.
- `OrbitCamera::frame_bounds` derives the eye distance from the framed
  sphere (`radius / tan(fov/2) * 1.35`) and grows `far` to `distance +
  8 * radius` (200 m floor). It used to clamp the eye to 80 m with a fixed
  200 m far plane, which could not frame a wing at 40 m over a 120 m
  terrain: the sphere needs 130 m, so it overfilled the 45 deg FOV and the
  wing was clipped. `dolly` clamps to `0.9 * far`, never to a constant.
  `CAMERA_MIN_DISTANCE_M` (0.25 m) is a degenerate-direction floor, not a
  length.
- `DisplaySnapshot::drop_schematic_flow(why)` empties the streamline and
  mid-span slice buffers and records `flow_note` when there is no solved
  `cl`; the two view toggles are disabled with that reason. The aid is a
  bound-vortex model of strength `cl/2`, so a zero `cl` is uniform air
  through a lifting wing.
- **A body with no scalar field is geometry, not data.**
  `NEUTRAL_BODY_COLOUR` is what a section with no saved Cp is drawn in.
  `scalar_colour(0.0)` put the ramp's *midpoint* on it, so an unsolved wing
  came out teal while the bar said "Cp (no saved data)": a hue that is a
  data value with no data behind it.
- **An assembly is drawn as an airframe, not a wing.**
  `build_display_snapshot_with_parts` takes `DisplayPart`s (positions,
  triangles, tint, `PartPlacement`), built by `main::display_parts` from
  `blackbird_cad::build_fuselage` / `build_nacelle` — the CAD builders'
  own validated triangles, so no unvalidated geometry reaches the view.
  Parts append to `mesh_vertices`/`mesh_indices` only and **never** to
  `pick_positions`/`pick_cp`/`pick_tris` (a fuselage has no Cp to report).
  The assembly contract states a position for an **engine** only, mapped
  `[x, z, y]` from its aircraft frame (x fwd, y span, z up) into the view
  frame (x streamwise, y up, z spanwise); a **nacelle declaration with no
  position is not drawn** (two would coincide) and is named in the note.
  `DisplaySnapshot::push_view_note` is the one note channel — the panel
  and the log both read `planform_note`, so a missing body says why in the
  same place a bad planform does.

### Crate map

| Crate | Contents |
|---|---|
| `blackbird-core` | `scene` (versioned JSON, SHA-256 hashing, receipts, journal types), `atmosphere` (ISA + delta ISA), `airfoil` (NACA 4-digit, UIUC .dat, Kulfan CST), `governor` (VRAM budgets for all hardware tiers), `preflight` (scene checker: blockers with named fixes, warnings, plain-words summary), `reference_data` (validation-numbers library: `cases/reference/manifest.json` index + `validate_reference_library`), `suspension` (quarter car + half car + oleo gear; `Result` steppers, one-sided tyre, oleo bump stop, `SuspensionError`), `ground` (`Terrain::from_grid`, `Terrain::analytic -> Result`, `GroundMaterial::validate`, contact laws `bekker_pressure` / `sinkage_for_load` / `janosi_traction` / `evaluate_contact` all `Result<_, TerrainError>`, `MIN_PATCH_WIDTH_M`), `wind` (Dryden/von Kármán frozen-sample field; `WindConfig::validate`, `WindField::new -> Result<_, WindError>`, `sample -> Result`, `dt = 0` is "this instant") |
| `blackbird-cad` | Mesh intake (STL, PLY, OBJ, 3MF; same checks for all four); mandatory validation; writes `<name>.validation.json` beside the mesh (`load_and_validate_mesh` in `src/lib.rs`); Phase P7 `sketch` (2D constraint solver: Levenberg–Marquardt with adaptive damping and `free_dofs = n_vars - rank(J)`), `feature_tree` (parametric SolidWorks-style features), `mates` (assembly mates, interference, sheet-metal bend allowance, 2D orthographic SVG); `vehicles` (quadrotor drone + airplane + rotor blades, analytic bbox check) |
| `blackbird-solvers` | `panel_2d`, `neuralfoil`, `verify`, `vlm` (+ viscous/compressible S5), `avl` (AVL `.avl` import + mapping), `propulsion`, `gust`, `unsteady`, `lbm` (CPU), `rans`, `unstructured_rans` (S1-S3/S6/S7 Gmsh `.msh` v2 FVM RANS + VTK), `cht` (conjugate heat transfer), `acoustics` (FWH compact dipole + 1D Helmholtz duct modes), `scene_run` (one run path), `aircraft` (assembly → solver configs) |
| `blackbird-gpu` | `wgpu` adapter ranking, `SHADER_F16` probe with FP32 fallback, OS memory queries, `validate_lattice_budget`, CPU relaxation kernel, D3Q19 GPU benchmark (`lbm.rs` + 2D dispatch WGSL), `external_lbm` (S4 GPU external-flow LBM with Smagorinsky LES & momentum-exchange force integration) |
| `blackbird-cluster` | Phase P5 distributed scaling: `partition` (RCB + LBM slab decomposition), `comm` (`RankCommunicator`, `ThreadRankTeam`, `probe_multi_gpu_inventory`), `export` (`export_su2_case`) |
| `blackbird-emag` | Phase P6.4 Maxwell-FEM: 2D Tri3 magnetostatics (`solve_magnetostatics_2d`, Dirichlet elimination, rejects a mesh with no constrained node), Lorentz `J x B` force, eddy-current skin depth & loss (`eddy_current_skin_depth_and_loss`, `Result` — bad inputs are refused, not clamped) |
| `blackbird-circuit` | SPICE-style modified nodal analysis: DC operating point with Newton iteration, backward-Euler and trapezoidal transient (capacitor/inductor companion states), AC sweep linearised at the DC point, and level-1 devices (diode, Ebers–Moll BJT, Shichman–Hodges MOSFET, clamped op-amp, digital logic gates with delay). Independent sources carry a `SourceWave` (DC, sine, square) on both voltage and current sources. Transient entry points refuse a non-positive `dt` and a run over `MAX_TRANSIENT_STEPS`; `DigitalCircuit::validate`/`truth_table` refuse an undriven net, a double-driven net, a negative delay and a delay-free feedback loop (`truth_table` returns `Result<Vec<TruthRow>, CircuitError>`) |
| `blackbird-opt` | Phase P6.5 parametric exploration: `latin_hypercube_sample`, `RbfSurrogate`, `nsga2_minimize` multi-objective Pareto optimizer |
| `blackbird-data` | Open-Meteo and METAR import, frozen to `data/weather_<hash12>.json` with SHA-256 provenance; ERA5 credential check (fails clearly, no silent fallback) |
| `blackbird-daemon` | `PersistentJobQueue`: jobs persisted to a JSON state file, 1 GPU job at a time, cancel flags, progress/residuals, `DaemonConfig` (bind `127.0.0.1:7840`, script budgets); `open` recovers orphaned `queued`/`running` jobs as `Failed` with a reason; the GPU-bench branch reports zero headline coefficients (never MLUPS as `cl`). Binary `blackbird-d` (`src/main.rs`): stdio JSON-RPC by default (`health`, `jobs.submit`, `jobs.get`, `jobs.results`, `jobs.cancel`) or the blocking REST server with `--listen [addr]`. `JobStatus::as_str()` is the one wire spelling, and `/jobs/{id}/results` returns the same `{status, results, error}` shape with 200 or 202 |
| `blackbird-script` | Sandboxed Rune 0.14.2 layer: `host.rs` (state, budgets, path scoping), `module.rs` (the script API), `check_script` / `format_script` / `run_script` |
| `blackbird-mcp` | Hand-written stdio JSON-RPC MCP server (`src/lib.rs` dispatcher + `src/main.rs` loop); tools in Section 7 |
| `blackbird-cli` | The `blackbird` binary; all subcommands in Section 7 |
| `blackbird-ui` | `eframe`/`egui-wgpu` viewport: `camera.rs` (orbit/pan/dolly, pick rays), `mesh_field.rs` (display snapshots, RK2 streamlines, picking), `viewport.rs` (wgpu render callback), `workbench.rs` (Phase P8 unified CAD/Multiphysics/DOE/Cluster Studio), `shaders.wgsl`; binary `blackbird-ui` |

## 6. Solvers — what is real, and its limits

Entrypoints are re-exported from `blackbird-solvers/src/lib.rs`.

- **2D panel (`panel_2d::solve_airfoil_2d`)** — clean-room Drela (1989)
  linear-vorticity panel method coupled to an integral boundary layer
  (Thwaites laminar + `e^N` transition at `Ncrit = 9` + turbulent closure
  + Squire–Young wake drag). Mach correction and Kirchhoff post-stall
  handling were added in Step 4. **Stall is out of scope**: results carry
  an `attached_flow` flag; never present post-stall numbers as physics.
- **NeuralFoil cross-check (`neuralfoil::NeuralFoilSurrogate`)** — runs on
  every polar point and flags disagreement (`dCl > 0.12` or relative
  `dCd > 35%` by default). Caution: despite the name and module docs, this
  is a calibrated thin-airfoil/drag-bucket surrogate in pure Rust, not the
  real NeuralFoil MLP weights. Label it as a second opinion only.
- **Canonical verification (`verify::run_canonical_verification`)** —
  Poiseuille (analytic parabola), flat-plate Blasius (`Cf` within 3%),
  lid-driven cavity Re=100 vs Ghia (1982). Pure CPU reference solvers.
- **One run path (`scene_run::run_scene`)** — every CPU solver runs
  through here. It runs `blackbird_core::preflight` first; a blocker
  stops the run with `SceneRunError::Preflight { code, message }`.
  Headline rules: panel/VLM/propwash/unsteady take lift from their
  solver; RANS is drag only (headline cl and cm stay 0,
  `attached_flow=false`); CPU LBM Poiseuille and the GPU bench report
  **all** headline coefficients as 0 with `attached_flow=false`, because
  a periodic channel and a benchmark have no body. The peak lattice
  speed is a real measurement and lives in the results as
  `lbm_poiseuille_cpu.u_max`; the bench reports MLUPS. Never bind a
  headline coefficient to a throughput or a speed.
- **VLM (`vlm::solve_vlm_wing`)** — 3D horseshoe vortex lattice with
  mirror-image ground effect; induced drag must match lifting-line theory.
  `VlmWingConfig::validate` names every field it refuses
  (`VlmError::BadConfig`), and each formulation has its own **Mach limit**:
  `VLM_PG_MACH_LIMIT = 0.7` inviscid, `VLM_KORN_MACH_LIMIT = 0.88` for
  `solve_vlm_viscous_wing` (`VlmError::MachOutOfRange`). It used to be
  `mach.clamp(0.0, 0.7)` / `clamp(0.0, 0.88)`, so one scene Mach gave two
  different answers. The viscous path solves the lattice **incompressibly** and
  applies the Karman-Tsien factor once; it used to apply Prandtl-Glauert inside
  `solve_vlm_wing` *and* KT on top (lift corrected twice). A
  `ground_height_m` of zero is refused (the mirror plane is singular); the
  `0.05 * MAC` height floor and the `0.85` lift knock inside it are named
  modelling substitutes.
  **AVL import (`avl::parse_avl`, F8)** — keyword-driven `.avl` geometry
  subset per the AVL 3.40 User Primer §5.2.1/§5.3 (SURFACE, SECTION,
  NACA/AFILE/AIRFOIL, ANGLE, YDUPLICATE, TRANSLATE, SCALE, CONTROL,
  BODY); control surfaces and bodies are parsed, recorded, and warned
  about, never solved; sweep/dihedral are recorded and warned about, the
  wing is solved unswept/flat; `avl_to_vlm_config` maps the first surface
  to a `VlmWingConfig`. Gate: `cases/avl_rect_wing/` rectangular AR 6 wing
  vs lifting-line theory (CL below Helmbold within 10%, CDi within 5%) +
  parse/re-emit round-trip — no citable wing-only AVL numbers exist, so
  the AVL-numbers comparison is deferred to cycle 5. AVL itself is never
  ported, linked, or run (GPL oracle boundary).
  **Sweep and dihedral (`vlm::VlmStation`, `solve_vlm_wing_with_stations`)** —
  a station list places each leading edge at `x_le` (sweep) and `z_le`
  (dihedral) with its own chord and incidence, so a swept or raised wing is
  a different induced-flow problem and produces a different lift slope.
  `stations_from_planform(span, root, tip, sweep, dihedral)` builds the three
  stations a linear planform needs; `scene_run`, `aircraft_wing_stations` and
  `avl_to_vlm_stations` all use it. A wing with both angles zero takes the
  flat path unchanged. Bands are named and mirrored in preflight:
  `VLM_SWEEP_BAND_DEG = (-45, 45)` (past it the span projection is no longer
  the Kutta-Joukowski force on the vortex line) and
  `VLM_DIHEDRAL_BAND_DEG = (-20, 20)` (lift is kept vertical; the sideways
  component and semispan coupling are not modelled). Preflight blockers:
  `wing_sweep_deg_outside_band`, `wing_dihedral_deg_outside_band`,
  `bad_wing_sweep_deg` / `bad_wing_dihedral_deg` (not finite), and
  `propwash_wing_planform` (propwash has no station list — it refuses rather
  than solving unswept). Results carry a `planform` block naming what was
  integrated. **The leading edge is `x = |y| * tan(sweep)`** — a shear of the
  whole span, so both tips go aft. The signed form `y * tan(sweep)` was in
  `stations_from_planform`, the display's `place` closure and the lattice
  test's own reference list; it swept the left tip *forward*, so the lattice
  solved a diamond of half the stated sweep per semispan and the view drew a
  chevron (`cases/swept_wing_render`). A single-tip assertion passes for a
  chevron, so the gates check both tips and that they are level.
  Measured: 6 m wing, 1.0/0.6 chords, 4 deg — flat CL 0.32904 / CDi 0.0044332
  (bit-identical to before the fix); 30 deg sweep + 5 deg dihedral CL 0.30556 /
  CDi 0.0039279 (−7.1 % / −11.4 %). The loss grows with aspect ratio
  toward the `1 − cos(Lambda) = 13.4 %` strip limit: 8.63 % at AR 6,
  10.97 % at AR 12, 12.60 % at AR 40
  (`a_swept_wing_converges_on_the_strip_theory_lift_loss`).
  **Measured, not validated**: no stored reference for the configuration.
  **Spanwise gust (`vlm::VlmGust`, additive)** — `solve_vlm_wing_with_gust`
  puts a per-station incidence on the right-hand side
  (`alpha + increment_rad(y)`) instead of one `-sin(alpha)` for the whole
  wing, so a shear layer can roll it. `VlmGust::validate` refuses a
  non-finite amplitude/phase, a non-positive wavelength, and an amplitude
  past `VLM_GUST_MAX_AMPLITUDE_DEG = 30.0` (a published validity band:
  beyond static stall the attached-flow lattice has no answer to give).
  The amplitude is an incidence in degrees, not a velocity — a caller
  holding a vertical gust `w` at airspeed `V` passes `atan(w / V)`.
  `VlmResult.roll_moment_coeff` is `2*sum(Gamma*y*dy)/(S*b*beta)` and is
  `None` with no gust. CLI: `vlm --gust-amp --gust-wavelength
  [--gust-phase]`; a missing wavelength is an error, never a default.
  Measured: 6 m rectangular wing at 5 deg, no gust CL 0.37690 /
  CDi 0.007355 / roll null; 2 deg over a 24 m wavelength at phase -90
  gives CL 0.37687 / CDi 0.007587 / **roll +0.01218** and tip CL
  0.158 vs 0.242. No published reference exists for the configuration, so
  the roll coefficient is measured, not validated.
- **Propulsion (`propulsion`)** — BEMT actuator disk (`solve_bemt_actuator_disk`),
  the hover/climb form (`solve_hover_bemt`) and propwash superposition on the
  VLM wing (`solve_propwash_vlm`). All return `Result<_, PropulsionError>`:
  `PropellerConfig::validate` refuses a bad hub/tip radius, zero blades or rpm,
  a non-positive chord, a pitch outside (0, 90) deg, and a negative or
  non-finite inflow. The freestream is used as given — there is no 1 m/s floor.
  Two induction closures share one blade-element integration: the classical
  axial `a/(1-a)` form above `MIN_FREESTREAM_M_S` (1 m/s), and below it the
  annulus momentum balance solved in closed form,
  `z^2(1-k) - z*V_inf - k*(Omega r (1-a'))^2 = 0` with `z = v_i + V_inf` and
  `k = sigma*cn/(4F)`. The hover branch reports `momentum_thrust_ratio` (the
  integrated momentum thrust over the blade-element thrust, measured 1.0000)
  and `figure_of_merit` (`T*v_i/P`, measured 0.89 on the default rotor); the
  axial branch reports `None` for both because its high-induction switch is
  empirical. `regime` names which closure ran. A station past `k = 1` (the
  momentum limit) is refused by name, and so is a fixed point that does not
  converge, instead of returning the last iterate.
- **Attached-flow band (`ATTACHED_FLOW_BAND_DEG = 12.5`, `core::scene`)** —
  the lattice still solves past the band and still returns its numbers (they
  are the correct solution of the linear problem), but the headline no longer
  calls that attached flow. The constant lives in `core` because the VLM
  decides `attached_flow` from it and preflight warns a scene against it
  before any solve; `vlm::VLM_ATTACHED_FLOW_BAND_DEG` is a re-export, not a
  copy. VLM results carry an `incidence` block (`alpha_deg`,
  `peak_total_deg`, `attached_flow_band_deg`, `past_band`, `note`), and
  preflight's `incidence_past_attached_flow_band` computes alpha + decayed
  terrain upwash + `3 * sigma_w / U` before the solve. Measured defect that
  motivated it: a 6 m / 40 m hill field at 5 m height put a station at
  50.75 deg, the lattice returned `cl 3.5976`, and the headline said
  `attached_flow: true` with no warning anywhere.
- **Gust & unsteady (`gust`, `unsteady`)** — Dryden turbulence filter
  (seeded, deterministic) and unsteady pitch with a Leishman–Beddoes
  dynamic-stall model. CLI: `blackbird unsteady --k 0.10`.
  `DrydenGustFilter::new` returns `Result<_, GustError>` (a non-positive `dt`
  collapses or destabilises the filter; an airspeed below
  `MIN_DRYDEN_AIRSPEED_M_S` is refused rather than floored) and reports
  `altitude_clamped` outside the MIL-F-8785C `Lw = h` band.
  `solve_unsteady_pitch_gust` returns `Result<_, UnsteadyError>` and uses the
  chord it is given (no 0.05 m floor).
- **LBM CPU (`lbm::solve_lbm_poiseuille_cpu`)** — D3Q19 solver used for
  the Poiseuille verification profile. Returns
  `Result<_, LbmError>`: the stepper tracks `min_rho` / `max_speed` and
  `check_physical` refuses a run whose density fell below
  `MIN_LATTICE_RHO` (1e-2) or whose speed passed `MAX_LATTICE_SPEED` (0.3).
  A collapsed cell is left at rest, never divided by a floor: the old
  `rho.max(1e-6)` amplified a `1e-20` cell into a `1e14` velocity. The
  same constants guard the D2Q9 (`run_d2q9_channel`) and D3Q19 MRT
  (`run_mrt_channel`) channel runners, which also return `Result`.
- **LBM GPU (`blackbird-gpu::run_lbm_gpu_bench` → `lbm-bench`)** — WGSL
  D3Q19 benchmark that reports measured MLUPS and enforces the governor.
  The general case runner (`run_lbm_case*`) supports host flags, Guo
  volume force, LES and inlet/outlet boundaries, and
  `external_lbm`/`voxelize_mesh_gpu` voxelize a validated mesh with
  Bouzidi curved bounce-back and momentum-exchange force integration
  (accumulated, then time-averaged over the second half of the run). Both
  voxelizers (`voxelize_mesh_to_grid`, `voxelize_mesh_gpu`) run the same
  `validate_voxel_inputs` gate and return `Result`; a reversed domain, a
  one-cell axis, an empty triangle list, an out-of-range index or a
  non-finite vertex is refused with `GpuError::BadInput` naming the field.
  The
  result carries a settling check (`cd_window_drift` between the two
  halves of the averaging window), because an unsettled window can look
  closer to a reference than the converged one. A collapsed cell is left
  at rest and the run is refused (`GpuError::Diverged`), sharing
  `blackbird_core::lattice` bounds with the CPU solver.
  Measured cylinder grid study at `Re = 25,000`, `u_inlet = 0.05`
  (2026-12-11, after the density guard fix): `Cd = 1.3433` at 10.0
  cells/D, `1.2167` at 16.0, `1.2229` at 20.0 (4000 steps) and `1.0954`
  at 20.0 cells/D with 8000 steps — the finest time-refined grid is
  `-8.7%` against published `1.2` with a `7.3%` window drift, so the
  **S4 drag gate is NOT met** and the window is still not settled. The
  study now also prints the lattice's viscosity budget: `tau_0 - 1/2` is
  `1.2e-4` at 20 cells/D, and resolving the shear layer (`tau_0 - 1/2 >=
  0.05`) at this `Re` and inlet speed would need about `8,333` cells
  across the diameter. The run is therefore LES-dominated, which is where
  the `10.4%` change between 4000 and 8000 steps comes from — this is a
  resolution limit of the setup, not a tuning target, and it is reported
  as such. Reproduce with `cargo test -p blackbird-gpu --release --test
  cylinder_drag_grid_study -- --ignored --nocapture`.
- **RANS (`rans::solve_rans_3d`)** — cell-centred finite-volume **SIMPLE**
  loop: Rhie–Chow momentum interpolation, Jacobi-preconditioned
  conjugate-gradient pressure solve, standard SIMPLE ordering. Viscosity
  is `nu = u_ref * mesh.height / Reynolds`; the shipped gates run the
  laminar/steady path at `Re = 1000` (backward-facing step, `40x20x2`) and
  `Re = 50` (periodic channel). Spalart–Allmaras and Menter k-ω SST remain
  available, with the SA eddy-viscosity clamp at
  `1e3 * nu + u_ref * mesh.height`. The mesh is built in code
  (`build_3d_separated_mesh`, `build_periodic_channel_mesh`); there is no
  Gmsh/CGNS import yet. Do not quote its drag numbers against DPW data —
  `cd_total = 3.14` at `Re = 1000` is a qualitative separation result on a
  coarse grid, and reattachment is measured from the wall-shear sign
  change. The k-omega SST closure coefficients are named
  (`SST_BETA_1/2`, `SST_SIGMA_K_1/2`, `SST_SIGMA_W_1/2`) and the omega
  production coefficient is `sst_gamma()` evaluated from them (0.5532, not
  the truncated literal `0.55` that used to be inline). `k`, `omega` and
  `nu_t` are bounded by named guards with a declared kind; `k` deliberately
  has **no** floor because `k = 0` is the correct laminar answer, and
  `RansResult::turbulence_bounds` reports per-bound counts so a run whose
  coefficients rest on a clamp is visible. (F11 mesh contract — scene `mesh` spec +
  `blackbird mesh generate/info/validate`, pinned Gmsh 4.12.1, recorded
  argv/version — is the first step toward S1 mesh import; see Section 8.)
- **Unstructured Gmsh RANS (`unstructured_rans::solve_unstructured_rans`,
  S1)** — cell-centred FVM SIMPLE on an imported ASCII `.msh` v2 mesh
  (`from_gmsh_msh2`; v4 and binary refused). Named groups map to
  inlet/outlet/wall/symmetry/farfield; an unmapped or ungrouped boundary
  face is an error, never a silent wall. Rhie–Chow flux, Green–Gauss
  gradients, upwind convection, `faer` LU pressure correction, SA or SST
  transport. The outlet is a fixed-pressure boundary (`p' = 0` on the
  face, Dirichlet coefficient in the correction matrix) and the corrected
  face flux is carried between iterations, so inlet and outlet flux agree
  to the linear solve and the continuity residual converges. Measured
  16x8 channel at `Re = 1000`, 80 iterations: continuity `1.4e-8`,
  `cd = 0.1896` (all viscous). S2 (body force/moment vs reference data)
  and S3 (h-refined body drag) are **not met**.
  **Boundary-condition values** are config, not guesses:
  `inlet_pressure_pa` (static pressure on `pressure_inlet` faces),
  `target_mass_flow` (volume flow on `mass_flow_outlet` faces), and
  `moment_ref_m`. A `pressure_inlet` or `mass_flow_outlet` face with no
  driving value is refused by name.
  **Wall law** — `WallLaw` (`Diffuse` / `Log` / `Scalable`) is the one
  authority for both the implicit momentum diagonal and
  `wall_traction`, compiled from `use_wall_function` /
  `scalable_wall_function` (a contradictory pair is `BadConfigField`).
  `wall_shear_coefficient` measures `u_tau` and `y+` on **every** wall
  face whatever law runs (the histogram describes the mesh), and applies
  the law only above its floor: `WALL_FUNCTION_MIN_Y_PLUS = 30` for
  `Log`, `WALL_SCALABLE_MIN_Y_PLUS = 5` for `Scalable`.
  `Scalable` holds the log law's `y+` argument at
  `WALL_Y_PLUS_LIMIT = 11.06` (Grotjans & Menter 1998), so the buffer
  layer (`5 <= y+ < 30`), which the classic form skips entirely, is
  covered. Results carry `wall_law` and
  `max_wall_friction_velocity_m_s`; the verdict still reports where the
  first cells are, which is a mesh property. Measured on a 24x20 airfoil
  grid (`Re = 1e5`, all 24 wall faces in the buffer layer): classic =
  0 of 24 faces treated, scalable = 18 of 24, `Cd` `0.05790` ->
  `0.05881`. Default `Log`, so old scenes keep their numbers.
  **A scene runs an imported mesh (S1's letter).** `RansParams.mesh_path`
  solves the named `.msh` file instead of a code-built mesh; BC kinds come
  from the file's physical-group names, and `ref_chord_m` /
  `ref_area_m2` are required (`RansImportNeedsReference`, naming the
  field) because the reference length is never derived from a bounding
  box. The results carry `rans_mesh {path, cells, faces}`. The gate's
  fixture is written by the solver's own generator; an externally meshed
  file is the CLI path (`mesh generate` + `cfd rans-unstructured --msh`),
  so what is untested is provenance, not the mapping. See
  `docs/VALIDATION_GATES.md`.
- **`stubs.rs` is gone** (removed in `161ae73`). It held three design-only
  traits that returned only a tier name and had no caller. Real code lives in
  the modules above; do not re-add the traits without a caller that needs them.

## 7. Interfaces

### CLI (`crates/blackbird-cli/src/main.rs`, binary `blackbird`)

All output is pretty JSON on stdout; `tracing` logs go to stderr.
Subcommands: `run <scene.json | script.rn> [--scene S] [--seed N]`,
`polar --airfoil <4-digit code | UIUC .dat path> [--re 1e6] [--mach 0]
[--ncrit 9] [--alpha-start -4] [--alpha-end 10] [--alpha-step 2]`,
`scene validate <file>`, `cad validate <stl|ply|obj|3mf> --units <flag>` (required;
units are never guessed), `aircraft build <assembly.json|scene.json> <out_dir> [--materials-dir <dir>]`,
`aircraft list <assembly.json|scene.json>`, `aircraft test <scene.json>`, `mesh generate --scene <scene.json> --out <dir>` (scene `mesh` spec → `case.geo` + `case.msh` via external Gmsh, prints the `MeshReceipt`), `mesh info <file.msh>`, `mesh validate <file.msh>`, `selection list <scene.json>`, `selection add <scene.json> --name <N> (--target-group <G> | --target-component <C>) [--material <M>]`, `selection remove <scene.json> --name <N>`, `script check|fmt <file.rn>`,
`gpu-info [--check-dims Nx,Ny,Nz] [--bytes-per-cell 55]`,
`tier` (detect the hardware tier, print the one-line banner to stderr and JSON to stdout),
`weather --lat .. --lon .. [--out-dir data]`, `vlm [--avl <file>] [--span ..] [--chord ..] [--alpha ..] [--mach ..] [--ground-height ..]` (`--avl` imports an AVL `.avl` geometry file and solves its first lifting surface; conflicts with `--span`/`--chord`), `propwash`,
`lbm-bench [--dim 128] [--steps 40]`, `unsteady`, `live cylinder [--frames 3]`, and `verify`.

`verify` is the gate harness. It runs three groups and prints one JSON
report: the canonical suite (Poiseuille, Blasius, Ghia cavity); the
NACA 0012/2412 XFoil gates (`Cl` within 3%, `Cd` within 10%, full sweep
< 5 s); and 9 scene cases through `run_scene` (panel, VLM, propwash,
unsteady, RANS, CPU LBM, plus contracts: `missing_airfoil`,
`bad_reynolds`, repeat-hash). The report has `phase_0_all_green`
(canonical + XFoil gates only, old meaning kept) and `all_green`
(phase 0 + scene cases + GPU bench smoke check). GPU rule: no adapter
gives `checked=false, skipped=true` and does not block `all_green`;
an adapter with a failed bench does block it. Exit is non-zero when
`all_green` is false, and the error names the failing group.
`run` on a scene prints `{receipt, results}`. `scene validate` runs
`blackbird_core::preflight`, prints `valid` and the report, and exits
non-zero on the first blocker, naming its code (for example
`missing_airfoil`, `bad_reynolds`).

### GUI binary (`blackbird-ui`)

The GUI holds no simulation logic; these flags only choose what it shows and
let a headless check reach it. Everything it draws comes from the same
`mesh_field` / `viewport` code the window uses, so a flag that changes nothing
visible is a defect in the flag.

| Flag | Effect |
|---|---|
| `--scene <file>` | Load a scene file into the viewport: the drawn wing, terrain, planform and light are the scene's own numbers. **No solve.** Without it the window keeps the bundled first flight. |
| `--run <file>` | Load a saved `run` JSON: the receipt, the Cp colours and the pick readout. The case behind it is found by the receipt's `scene_hash`. |
| `--screenshot-out <png>` | Render, write the framebuffer to `png`, close. The shot is taken at frame 4. |
| `--open-materials` | Open the Materials window at startup. |
| `--select-material <name>` | Select a material in that window (`"Al 7075-T6"`, `"Ti-6Al-4V"`, ...). |
| `--mode-probe <file>` | Run the live-mode harness (below) and write `ui_<step>.png` beside `<file>`. |
| `--camera-elevation <deg>` | Start the orbit camera at this elevation. The default is 24 deg with a 22.5 deg half-FOV, so **every default view is below the horizon** and no screenshot could reach the sky at all. `0`..`3` deg puts the horizon and the cloud deck in frame. A non-number exits 2 by name. |
| `--camera-azimuth <deg>` | Start the orbit camera at this azimuth. `frame_bounds` sets the target and the distance only, so a stated angle survives the scene and run loads. |

`--screenshot-out` and `--mode-probe` are **mutually exclusive** and the binary
exits 2 if both are given: the screenshot closes the window at frame 4 and the
probe does not start until frame 20, so it would write nothing and still exit 0.

`--mode-probe` is the only check that the live view *moves*. It queues real
pointer/text events at the real widget rects (`ProbePlugin`), records the
snapshot version at each step and writes one line per step
(`live`, `after-live`, `after-open`, `after-refuse`, `timeout`) plus a
`probe.done` marker. Measured on the debug build, `Poiseuille` live mode:
version **1** at frame 20, **38** at frame 60, **39** at frame 61 with
`handle=live` — the view is stepping, not a still. `--open-materials` exists
because a window that cannot be opened cannot be screenshotted; before it the
Materials layout could only be checked by hand.

### MCP server (`blackbird-mcp`, stdio JSON-RPC)

Tools: `run.submit`, `run.status`, `run.results`, `run.cancel` (backed by
`PersistentJobQueue`, state at `.blackbird/jobs.json` under the project
root) and `script.check`, `script.run` (task-based, returns `task_id`
immediately) and `aircraft.build`, `aircraft.list` (build report carries
no mass; materials resolution is CLI-only) and `selection.list`
(same JSON as `blackbird selection list`; read-only, no materials
resolution, no mutation tool) and `vlm.avl` (parse a
project-relative `.avl` file and solve its first lifting surface; same
JSON as `blackbird vlm --avl`). Script and scene paths are project-scoped:
`resolve_project_script_path` rejects absolute paths and `..` escapes.
This is a hand-written dispatcher, not the `rmcp` crate, and there is no
HTTP transport yet.

**Argument contract**: a tool argument that is *present* but of the wrong
type or value is an error naming the key, never a silent fall back to the
default. `num_arg` reads a finite number, `count_arg` reads a non-negative
integer (`2.5` and `-3` are refused, not truncated); both name the key and
the type found in the message. This exists because
`args.get(k).and_then(|v| v.as_f64()).unwrap_or(d)` solved
`{"alpha_deg": "4"}` at the default angle and returned a plausible
coefficient. Test: `physics_args_with_the_wrong_type_are_refused`.

### Scripting (`blackbird-script`, Rune `=0.14.2`)

Entry point is `pub fn main()`. Exposed modules: `scene` (`load`, `get`,
`set`, `validate`), `run` (`submit`, `status`, `results`, `cancel`),
`sweep::polar`, `data::weather`, `log::info/warn`, `math`
(`min/max/clamp/lerp/ln`). Blocked at admission check: `std::fs`,
`std::process`, `std::net`, env vars, FFI, raw GPU/WGSL. Defaults in
`ScriptConfig`: 10,000,000 instructions, 16 MiB memory, 5,000 ms wall
clock, seed 0. Rune's own sandbox is unfinished, so safety comes from
the admission check + budgets + path scoping together (see
`docs/SCRIPTING.md`). Examples: `scripts/examples/polar_sweep.rn`,
`refine_and_rerun.rn`, `custom_wind.rn`. Always run `script check`
before `run` on a new script. Integration tests live in
`crates/blackbird-script/tests/scripting_suite.rs`.

## 8. Data contracts

- **Scene** (`case.blackbird.json`, `blackbird-core::scene::CaseScene`):
  `schema_version` is `"0.1.0"` (`CURRENT_SCHEMA_VERSION`). Version
  `"0.0.1"` migrates up explicitly; any other or future version is
  rejected. Fields: `case_name`, `seed` (default 0), `airfoil`
  (optional; `{"kind":"naca4","code":"0012"}` or
  `{"kind":"uiuc_dat","path":...}`), `operating_point`
  (`angle_of_attack_deg`, `reynolds_number`, `mach`, `n_crit` default 9),
  `atmosphere`, `solver` (optional; default `panel_2d` and not written
  to JSON, so old scene hashes do not change; see Section 15),
  `aircraft` (optional; a named parametric assembly — see the F10
  paragraph under CAD below — not written when absent, so old scene
  hashes do not change).
  Worked examples: `cases/naca0012_re1e6/`, `cases/naca2412_re1e6/`
  (each holds `case.blackbird.json` + `xfoil_ref.json`),
  `cases/wing_vlm_re1e6/scene.json`, `cases/naca0012_rans_re3e6/scene.json`.
  Bundled first scene: `crates/blackbird-core/templates/first_flight_naca0012.json`.
- **Mesh contract (F11)**: a scene may carry an optional `mesh` field
  (`MeshSpec` in `blackbird-core::scene`, not written when absent, so
  old scenes parse unchanged and keep their hash): `size_field`
  (`{"kind": "uniform", "h_max": f64, "h_min": f64 (optional)}` — the
  only kind in this slice) plus `physical_groups`
  (`[{"name": String, "dimension": u8}]`). `blackbird-structures::mesh`
  owns the run side: `generate_box_geo` writes the unit-box `.geo`
  (`Box(1) = {0,0,0,1,1,1}`, one `Physical Volume("<name>") = {1};`
  line per dimension-3 group, `Mesh.CharacteristicLengthMax = <h_max>`),
  `generate_mesh` runs external Gmsh (`gmsh <geo> -3 -format msh2 -o
  <out.msh>`, never linked) via the existing `run_gmsh_external`,
  parses the output back with `parse_gmsh_msh2`, and fails loudly if
  a declared physical group is missing from the `.msh`. The
  `MeshReceipt` records the exact `gmsh` argv, the runtime
  `gmsh --version` output, the pinned version
  (`GMSH_PINNED_VERSION = "4.12.1"`, the version verified on the Linux
  VM), the `.geo`/`.msh` paths, format `msh2`, node/element counts,
  and the physical groups found; a runtime version different from the
  pinned one is a warning in the receipt (and on stderr), never a
  failure. Box case measured on this VM: 341 nodes, 1140 elements,
  physical group `solid` (see `docs/VALIDATION_GATES.md`).
- **Ground contract (terrain)**: a scene may carry an optional `terrain`
  field (`TerrainSpec` in `blackbird-core::scene`, not written when
  absent, so old scenes parse unchanged and keep their hash):
  `extent_m`, `nx`, `ny`, `hill_amplitude_m` (0 is a valid level
  ground), `hill_wavelength_m` (default 40 m), `seed`.
  `TerrainSpec::to_terrain()` delegates to
  `blackbird_core::ground::Terrain::analytic`, so there is one authority
  for what a terrain may be and no second validator. Preflight blocker
  `bad_terrain` refuses a spec the physics model cannot build, naming the
  field, so `scene validate` and `run` agree. The viewer builds its ground
  surface from these heights (`mesh_field::terrain_surface`, normals from
  the height gradient) instead of a single flat shadow-catcher quad; a
  case with no `terrain` keeps the quad. Example:
  `cases/wing_over_hills/scene.json`. Gate evidence in
  `docs/VALIDATION_GATES.md`.
  **Orographic upwash decays with height, and the decay is the Poisson
  solution over the real ground.** `vlm`/`propwash` fly the terrain's
  slope as a per-station incidence, and the increment is
  `Terrain::orographic_incidence_rad(x, y, z)` - the boundary slope
  convolved with the half-space Poisson kernel
  `z / (2 pi (u^2 + v^2 + z^2)^(3/2))`, whose 2-D transform is
  `exp(-|k| z)` per Fourier component - not `atan(dh/dx)`. The bare slope
  is the `z = 0` contact limit and using it flew the wing at ground level:
  an 8 m / 90 m hill field asked for 36.4 deg of incidence and a 6 m / 40 m
  one for 45.75 deg at `alpha = 5`, and the lattice returned `cl 3.5976`
  while the headline said `attached_flow: true`.
  Two thinner models were measured wrong on that same field and are gone:
  one `exp(-2*pi*z/L)` factor on the *composed* slope treats the `1.7k` and
  `2.9k` ripples as the fundamental (57 % / 204 % / 554 % of the field's
  peak too much upwash at 10 / 30 / 60 m), and a `x`-only kernel decays by
  `exp(-|k_x| z)` instead of `exp(-|k| z)`, propagating a ridge that also
  tilts across the flow too high (15 % of the peak at 30 m). The shipped
  model matches the exact closed-form Fourier decay of the same field to
  **1.03 / 0.76 / 0.93 % of its peak** at 10 / 30 / 60 m.
  `orographic_slope_decay` / `orographic_incidence_rad` survive as the
  **single-ridge limit** and are what the results report as
  `terrain.single_ridge_decay`; the solved per-station values are the
  general ones. Preflight and the view quote
  `Terrain::peak_orographic_incidence_rad` (a probe lattice over the whole
  ground, count reported), the same method the solver evaluates per
  station. Gates: `the_general_decay_reproduces_the_closed_form_for_one_mode`,
  `the_general_decay_matches_the_exact_fourier_solution_and_the_scalar_one_does_not`,
  `the_general_decay_is_clean_at_its_limits`.
  A grid too coarse for its own relief is a scene limit, not a kernel one:
  the shipped 48x48 over 240 m samples the 53 m ripple at ten cells a
  wavelength and is ~11 % of the peak off its own analytic slope. State a
  finer `terrain.nx`/`ny` for short relief, and a larger `extent_m` than a
  few flight heights so the kernel's footprint fits inside it.

  The height is a stated number: `CaseScene::flight_height_agl_m()` reads the scene's
  `flight_height_m`, else the inline wing's `ground_height_m` (the height
  the lattice already places its mirror at), else `wind.flight_height_m`.
  A hill case that states none of them is refused by the preflight blocker
  `terrain_without_flight_height` and by
  `SceneRunError::TerrainNeedsFlightHeight`; `bad_flight_height` refuses a
  negative one. Flat ground (`hill_amplitude_m == 0`) is the no-terrain
  solve bit for bit.
- **Wind contract**: a scene may carry an optional `wind` field
  (`WindSpec` in `blackbird-core::scene`, not written when absent, so an
  old scene parses unchanged and is solved in still air): `mean_speed_m_s`,
  `direction_deg` (meteorological, it blows *from*), `reference_height_m`
  (10), `shear` (`power` | `log`), `power_exponent` (0.14), `roughness_m`,
  `turbulence_intensity`, `length_scale_m` (the Dryden `Lw`, 100),
  `spectrum` (`dryden` | `von_karman`), `flight_height_m`, `advection_m_s`
  (unset = Taylor's hypothesis at the model airspeed), `seed`.
  `WindSpec::validate` names every refusal and `to_wind_config(airspeed)`
  delegates to `WindConfig::validate`, so one authority decides what a wind
  may be. Preflight: `bad_wind` blocker; `wind_not_consumed` warning for
  the solvers without a span-station list (it fires for propwash and does
  not fire for vlm). Consumer: `scene_run::wind_effects` walks the span at
  `dy / advection`, turns each station's vertical gust `w` into
  `atan(w / V)` with `V = Re * nu / c` from the scene's own atmosphere, and
  stacks it on the terrain term. The results carry a `wind` block with
  `peak_gust_w_m_s`, `peak_incidence_deg`, the mean shear at the flight
  height, `relative_speed_m_s` and `sideslip_deg`, and a `not_modelled`
  string naming sideslip - the lattice has no sideways degree of freedom,
  so a crosswind's angle is reported, not solved, and the mean wind leaves
  the dimensionless coefficients unchanged. Example:
  `cases/wing_gust_wind_re1e6/scene.json`.
- **Named selections (F12)**: a scene may carry `named_selections`
  (`[{name, target}]`, target `{"kind": "physical_group", "group"}` or
  `{"kind": "aircraft_component", "component"}`) and
  `material_assignments` (`[{selection, material}]`) — `SelectionTarget`
  / `NamedSelection` / `MaterialAssignment` in
  `blackbird-core::named_selection`, name-based references only, never
  resolved to mesh indices here. Both fields are absent-or-empty in old
  scenes, so old scenes parse unchanged and keep their hash. Preflight
  blockers (codes, each message naming the fix):
  `selection_empty_name`, `duplicate_selection_name`,
  `selection_unknown_group` (group not in `mesh.physical_groups`,
  including no-`mesh` scenes), `selection_unknown_component`
  (component not in `aircraft`, including no-`aircraft` scenes),
  `assignment_unknown_selection`, `assignment_conflict` (two
  assignments select the same aircraft component with different
  materials; the same material twice is not a conflict). Whether the
  assigned material exists is NOT a preflight check — it fails loudly
  where the material is consumed. Binding: `aircraft build` applies
  assignments whose selection targets an aircraft component (the
  assignment's material wins over the component's own; the report
  records per-component `material_source` `"component"` or
  `"selection:<name>"` alongside `mass_kg` /
  `material_density_kg_m3`); `mesh generate` echoes assignments whose
  selection targets a physical group in the `MeshReceipt` as
  `material_assignments` `[(selection, material)]` (a record, not a
  solve; Gmsh does not consume materials). BC contract for S1: a
  boundary condition will name a selection by its `name` string, and
  preflight guarantees that name exists and selects the geometry the
  BC needs — no scene-level BC type exists in this slice, do not invent
  one. CLI: `selection list` (pretty JSON with a `resolved` flag and a
  reason per selection; read-only, exit 0 on dangling references),
  `selection add` / `selection remove` (write the scene back in place;
  `add` never writes a scene that fails preflight). MCP:
  `selection.list` (same JSON, project-scoped scene path; no mutation
  tool). UI: Named Selections panel (menu Selections, read-only list
  of the loaded scene's selections with resolved status and material;
  editing is via the CLI). Gate evidence in
  `docs/VALIDATION_GATES.md`.
- **Preflight** (`blackbird_core::preflight`): blockers stop a run before
  any solve. Codes: `missing_airfoil` (panel scene, no airfoil),
  `bad_reynolds` (not positive or not finite), `bad_mach` (outside
  [0, 1)), `mach_above_panel_limit` (panel scene above
  `PANEL_MACH_LIMIT = 0.85`, the same bound the solver enforces as
  `Panel2dError::MachOutOfRange`; the message points at `vlm` as the
  higher-Mach alternative), `mach_above_vlm_limit` (`vlm`/`propwash`
  scene above `VLM_MACH_LIMIT = 0.70`, mirroring
  `vlm::VLM_PG_MACH_LIMIT`; the message names the viscous path as the
  higher-Mach alternative), `bad_ncrit` (not positive), `bad_alpha` (not
  finite). One warning: `alpha_outside_verified_band` (alpha outside
  -5..10 deg). Every message names the fix. `run_scene` fails with the
  first blocker as `SceneRunError::Preflight`. A panel `Panel2dConfig` is
  also validated in the solver: `NoViscousIterations(0)`, `BadRelaxation`
  outside (0, 1], `MachOutOfRange` above 0.85. A side with fewer than
  three panel points is `BoundaryLayerTooCoarse { side, points }`, never a
  fabricated boundary layer.
- **Structures preflight** (`blackbird_structures::preflight`): the
  rigid-body check is a real rank test on the constrained DOFs
  (`rank == 6`), not a count of entries, so a collinear bar needs 5 and
  duplicate BCs on one DOF are caught. Blocker codes:
  `bc_node_out_of_range`, `bc_dof_out_of_range`, `bc_value_not_finite`,
  `bad_symmetry_axis`, `conflicting_bc`, `unsupported_element`.
- **Suspension** (`blackbird_core::suspension`): `quarter_car_step`,
  `OleoGear::step` and the `at_rest*` constructors return
  `Result<_, SuspensionError>`; `half_car_step` returns
  `Result<HalfCarTyres, SuspensionError>` and `HalfCarTyres` carries the
  front/rear tyre vertical loads it integrated, so a caller never re-derives
  the tyre law. Validate parameters, state and `dt_s` before integrating.
  The tyre is one-sided, the oleo has a bump stop
  (`stroke_m` + `bump_stop_stiffness_n_m`), and the internal substep comes
  from the stiffest of four rates: `sqrt(k_tyre/m_unsprung)`,
  `sqrt(k_susp/m_unsprung)`, `sqrt(k_susp/m_sprung)` and the damping rate
  `c/min(m_sprung, m_unsprung)`. A step that would need more than
  `MAX_SUBSTEPS` is refused with `SubstepsExceeded`, never clamped. Never
  call these with `.unwrap_or(())`: a bad input must stop the scenario.
- **Hashing & receipts**: `canonical_hash()` is SHA-256 over the
  serialized scene; `RunReceipt` (`run_id`, `scene_hash`, `solver`,
  `solver_version`, `seed`, `host_gpu`, `status`, `results_hash`,
  `headline_coefficients`) is emitted per run. `solver` defaults to
  `panel_2d` for old receipts. `JournalEntry` records mutations for
  `journal.jsonl`. Determinism is a feature: same scene + seed
  gives the same hash. The first-flight scene is tested for this
  (`first_flight_naca0012_template_runs_deterministically`).
- **Atmosphere**: ISA (`T0 288.15 K`, `p0 101325 Pa`, `rho0 1.225`,
  lapse `0.0065 K/m` to 11,000 m, isothermal to 20,000 m) plus
  `temperature_offset_k` (ΔISA). `geometric_altitude_m`,
  `pressure_altitude_m`, and `density_altitude_m` are always distinct
  fields — never merge them.
- **Airfoils**: `Airfoil::naca4(code, n_points)` (CLI uses 65) and
  `Airfoil::from_uiuc_dat` (Selig and Lednicer formats), points in Selig
  order. `CstAirfoil` is the Kulfan CST form (`N1 0.5`, `N2 1.0`).
- **CAD**: mesh intake reads STL, PLY, OBJ, and 3MF (chosen by file
  extension). Every format gets the same checks: finite coordinates,
  degenerate triangles, watertight/manifold edges, positive volume
  (inward normals are flipped with a warning), and centre of mass.
  The 3MF reader merges all meshes as stored and does not apply
  object transforms; the report says so. Triangle indices outside the
  vertex range fail validation; they never panic. Every validation
  writes `*.validation.json` next to the file and refuses invalid
  meshes for the solver. Those reports are gitignored
  (`*.validation.json` in `.gitignore`).
- **Parametric bodies (C4)**: `build_wing`, `build_fuselage`, and
  `build_nacelle` in `blackbird-cad` build closed bodies from numbers
  (span, chord, radius, length, station counts) in metres. Each one
  runs the same validation as a loaded file. `write_stl` refuses an
  invalid mesh. CLI: `cad build <wing|fuselage|nacelle> <out.stl>
  [--params <json>]` writes the STL and `<name>.validation.json`.
  Impossible numbers fail with `CadError::InvalidBody`; nothing is
  guessed. `span_stations` is both the mesh loft count **and** the VLM
  `n_span` for an assembly (`solvers/aircraft.rs`), so it is a solver
  number: raising it refines the solve. The vehicle bodies in
  `cad/vehicles.rs` (drone, airplane) are display/mass geometry only and
  carry their own tessellation constants (`MAIN_WING_SPAN_STATIONS`,
  `FUSELAGE_AXIAL_STATIONS`, `AIRFOIL_SECTION_POINTS`, ...); the shipped
  airplane is 10k triangles on a wing and 6k on the fuselage, where it
  used to be 824 and 624.
- **Aircraft assembly (F10)**: `AircraftAssembly` in `blackbird-core`
  (`aircraft.rs`) is a named assembly of parametric components
  (wing / fuselage / nacelle / engine), each with an optional
  materials-DB name; core validation is structural only (non-empty
  unique names, params variant matches kind, engine carries the
  matching numbers block). `build_aircraft` in `blackbird-cad`
  (`assembly.rs`) builds each component with the C4 builders into
  `<name>.stl` + `<name>.validation.json` plus `aircraft.build.json`;
  an engine is its nacelle housing, and a propeller engine
  additionally gets a thin actuator-disk mesh (flat cylinder, 0.02 m
  thick, labelled `"actuator-disk"`) as the display representation —
  never a real blade mesh. A jet engine is housing only; its thrust
  is recorded data, there is no jet propwash solver. The scene
  carries the assembly as an optional `aircraft` field (old scenes
  parse unchanged and keep their hash); when present, `run_scene`
  takes the VLM wing (and propeller engine, for propwash) from the
  assembly, with the freestream derived as `V = Re * nu / MAC`.
  CLI: `aircraft build <assembly.json|scene.json> <out_dir>`
  (adds per-component solid-volume mass from the materials DB — density x
  built-mesh volume, not a hollow-structure mass; the build report carries
  `mass_basis: "solid-volume"` and a `mass_note` saying so),
  `aircraft list`, `aircraft test`. MCP: `aircraft.build` /
  `aircraft.list` (project-scoped paths; the build report carries no
  mass — materials resolution is CLI-only). Reference aircraft:
  `cases/aircraft_trainer/` (trainer: 10 m wing, 6 m fuselage, two
  nacelles, two propeller engines).
- **Mesh repair (opt-in, C3)**: `cad validate --repair` applies small
  fixes in memory only (`blackbird_cad::load_and_repair_mesh` with
  `RepairOptions`): merge exactly-equal duplicate points, drop
  degenerate triangles, flip faces whose winding disagrees with
  neighbours, and fan-fill boundary loops up to 8 edges
  (`--repair-all` raises the hole limit to 32). Each fix adds one line
  to `report.repairs`; nothing is silent. Validation always runs last
  on the repaired mesh; a hole that is too large stays open and fails
  validation, with the boundary edge count reported. Plain
  `cad validate` never repairs (the inward-normal flip is the only
  change, and it is also reported).
- **Weather**: import freezes data into `data/weather_<hash12>.json`
  (two frozen samples are committed). Rule: **never call a live API
  during a solve** — load the frozen file.
- **Ground and wind are `Result` APIs** (`core::ground`, `core::wind`).
  A `GroundMaterial`, `WindConfig` and `Terrain` are all public structs
  with no constructor, so a caller can hand-build any of them:
  `GroundMaterial::validate` checks every field the contact laws divide by
  or scale with, and `bekker_pressure` / `sinkage_for_load` /
  `janosi_traction` / `evaluate_contact` return
  `Result<_, TerrainError>` with `BadGroundMaterial { field, value,
  reason }` (a zero patch is not floored to `MIN_PATCH_WIDTH_M = 1e-3`,
  and a load the soil cannot carry within 1 m of sinkage is refused, not
  returned at the bracket top). `Terrain::analytic` returns `Result` and
  refuses a grid below 2x2 or a non-positive amplitude/wavelength rather
  than silently correcting it. `WindConfig::validate` +
  `WindField::new -> Result<_, WindError>` refuse a zero roughness,
  reference height, exponent, advection or length scale;
  `WindField::sample -> Result` and `set_wind_field` on the live steppers
  return `Result`.

## 9. Hardware limits (the governor)

`blackbird-core::governor::VramBudget` is the single authority:

- RTX 3050 6 GB: 5,233 MB usable, **5,000 MB hard ceiling**. Any lattice
  over the ceiling is refused *before* allocation, with the shortfall
  and a suggested fitting grid (e.g. 512³ at 55 B/cell is refused;
  ~400–450³ fits). Test: `blackbird gpu-info --check-dims 512,512,512`.
- Default storage-binding cap is 128 MiB per chunk; plans report chunking.
- iGPU tier: pool `min(25% RAM, 4 GB)`, single-run cap `min(12.5% RAM,
  pool)` (2,048 MB on a 16 GB machine). CPU/software tiers are bounded
  similarly. `blackbird-gpu` ranks adapters discrete > integrated >
  virtual > CPU > other, probes `SHADER_F16` at runtime, and can force
  the lavapipe fallback adapter.
- Planning figure: `144 GB/s` (RTX 3050 6 GB Laptop GPU: 2,560 CUDA cores, 96-bit GDDR6, `0.14 TFLOPS` FP64); CPU `i5-13450HX` (10 physical cores / 16 threads, DDR5-4800 `76.8 GB/s`). Always measure Blackbird's own MLUPS on the Dell with `blackbird lbm-bench` and re-base live budgets on the measured number.
- The daemon runs **one GPU job at a time** (`max_concurrent_gpu_jobs: 1`).

## 10. Known doc/code gaps — do not propagate them

These statements in `Plan.md`/`docs/` describe intent, not current code.
Fix the doc when you implement the item; do not assume it exists:

- `apalis` + SQLite queue, `axum` REST, `rmcp` crate, Streamable HTTP —
  **not implemented**. Actual: in-house `PersistentJobQueue` over a JSON
  file, and a hand-written stdio JSON-RPC MCP dispatcher.
- `blackbird-d` daemon binary — **built now**. `blackbird-daemon` declares
  `[[bin]] name = "blackbird-d"` at `src/main.rs`, which is the path
  `deploy/systemd/blackbird-d.service` runs, so that unit is no longer
  stale. It speaks stdio JSON-RPC by default and the REST server with
  `--listen`. (`apalis`/`axum`/`rmcp`/HTTP-MCP below are still absent.)
- Terrain connectors in `blackbird-data` — only weather (Open-Meteo,
  METAR) exists; ERA5 is a credential check that fails clearly.
- **Wind is in the scene contract now** (see Section 8): `CaseScene.wind`
  feeds `scene_run::wind_effects` for the VLM. What is still *not* modelled:
  sideslip (the lattice has one trace along the span, so a crosswind angle
  is reported and not solved), the mean wind's force contribution (it
  scales the forces and leaves the coefficients unchanged, and `cl`/`cd`
  are reported against the airspeed), a gust on any solver other than the
  VLM, and vertical variation of the mean wind across the span. The cloud
  drift the viewport draws came from `lighting.cloud_advection_m_s` — a
  display parameter, unrelated to the scene's wind — so the view showed
  weather the solve was not using. `main::lighting_from_scene` now takes the
  drift from the scene's own `wind` (its `advection_m_s` when stated,
  otherwise `mean_speed_at` the flight height, through
  `WindSpec::to_wind_config`), and an explicit `lighting.cloud_advection_m_s`
  still overrides it; the log names which number won (gate
  `the_clouds_drift_at_the_wind_the_solve_used`). Two things still are not
  the wind's: the **heading** (the shader's pattern travels on a fixed
  diagonal, so the note says the shadow does not follow the bearing) and the
  **wavelength** (`length_scale_m` is the Dryden integral scale of the
  turbulence, not a cloud spacing, and is deliberately not reused). Do not
  describe a scene as showing its wind direction or its gust structure.
- **The scene's cloud cover is drawn in the sky it shades.**
  `cloud_density(xz, spacing_m)` is the one field: `cloud_shadow_at` takes
  the ground's transmittance from it at the scene's own
  `cloud_wavelength_m`, and `sky_env` intersects the same field on a plane
  at `CLOUD_DECK_HEIGHT_M` (1200 m, a stated cumulus base) to draw the
  deck. The deck's cell spacing is `cloud_deck_spacing_m()` — the scene's
  spacing floored to `CLOUD_DECK_CELL_MIN_FRAC` (0.18) of the deck height,
  because a 40 m cell at 1.2 km is a few pixels wide and aliases to flat
  grey (measured on `cases/sun_cloud_render`, where the field drew no cloud
  at all until the floor was applied). **The floor applies to the deck
  only**: the ground keeps the stated spacing, so a scene's own number never
  silently stops mattering. The deck occludes the sun's aureole
  (`glow = 1.0 - 0.92 * alpha`) and fades out below ~6 deg elevation, where
  a flat deck is sub-pixel. Gate
  `the_scene_cloud_cover_is_drawn_in_the_sky_it_shades`. A deck is visible
  only when the camera is near the horizon, which no default view is: see
  `--camera-elevation`.
- Phase exit criteria in `docs/VALIDATION_GATES.md` for Phases 1-3
  (wing CL vs AVL, cylinder drag, Ladson/DPW drag counts, 30M-cell
  timing) are targets, not measured gates. `verify` today measures
  Phase 0 physics, the XFoil airfoil gates, and 9 scene cases; it does
  not yet measure those Phase 1-3 targets.

## 11. Validation gates (summary)

Full table: `docs/VALIDATION_GATES.md`. Phase 0 gates:

- Poiseuille: L2 relative error < 1e-4 vs analytic profile.
- Blasius flat plate: `Cf` within 3%.
- Lid-driven cavity Re=100: RMS error < 0.02 vs Ghia (1982).
- NACA 0012 / 2412 at Re=1e6, Ncrit=9, attached flow −5°..10°:
  `Cl` within 3% of XFoil reference, `Cd` within 10% in the bucket,
  polar in < 5 s on CPU. In `verify`, near-zero `Cl` points use an
  absolute error <= 0.03 instead of the relative test.
- Scene dispatch (one case per CPU solver through `run_scene`): panel
  `Cl` band (NACA 0012 at 4 deg), VLM induced drag vs lifting line
  (5%), propwash BEMT slipstream vs actuator disk (5%), unsteady peak
  `Cl` vs published 1.95 (12%), RANS backward-facing step at `Re=1000`
  (residual < 1e-2, separated cells > 0, reattachment in 2..=16 step
  heights, `cd_total` in 1.5..=6.0, headline `cl=cm=0`,
  `attached_flow=false`), RANS periodic channel at `Re=50` vs the
  analytic parabolic profile (< 2%, laminar so `nu_t/nu = 0`), CPU LBM
  Poiseuille profile (3%). Plus contracts: a panel scene without an
  airfoil fails at preflight with `missing_airfoil`; a panel scene with
  Reynolds number 0.0 fails at preflight with `bad_reynolds`; a repeat
  run hashes the same. The bundled first-flight scene is also run
  twice in a unit test and must hash the same.
  `verify` reports `phase_0_all_green` (canonical + XFoil gates,
  unchanged shape for old consumers) and `all_green` (phase 0 plus
  scene cases plus the GPU bench smoke check). The GPU bench is
  adapter-level only (`blackbird-solvers` cannot depend on
  `blackbird-gpu`); `verify` runs a tiny 32^3 bench as a smoke check
  ("ran and reported MLUPS" only, never a validated flow solve, and a
  failure is reported, not hidden). When no GPU adapter exists, the bench
  is reported as skipped (`checked=false`, `skipped=true`, with the
  reason) and does not block `all_green`; a bench failure with an adapter
  present still fails the gate.
- Pre-flight (`blackbird-core::preflight`): blockers are missing airfoil
  for panel, non-positive or non-finite Reynolds number, Mach outside
  [0, 1), non-positive Ncrit, and non-finite angle of attack; the only
  warning is alpha outside the -5..10 degree verified band. `scene
  validate` prints the report; `run_scene` admits only blocker-free
  scenes (first blocker, as `SceneRunError::Preflight`).
- VRAM governor refusal demonstrated on an oversize lattice.
- `cargo test --workspace --locked` and clippy `-D warnings` clean.
- Tier detection (`blackbird tier`, `tier_verification` in `verify` -> `tier_all_green`): the one-line banner names the detected tier, adapter, governor budget and FP16 support, is deterministic across two calls, and the demo whitelist admits every solver except `gpu_lbm_bench` (benchmark-only).

## 12. Code conventions

- Errors: `thiserror` enums per crate (`SceneError`, `CadError`,
  `GovernorError`, `DaemonError`, `DataError`, `GpuError`, `ScriptError`,
  `VlmError`, `Panel2dError`); `anyhow` with `Context` only in the CLI.
- Serialize everything that crosses a boundary (`serde` derives +
  `#[serde(default)]` for additive fields). JSON field naming is
  snake_case; keep it.
- Tests: inline `#[cfg(test)]` modules per file plus the scripting
  integration suite. Every solver module carries a benchmark-style test
  against theory or reference data (lift slope, lifting-line drag,
  Ghia profile, actuator-disk momentum). Add the same kind of test with
  any new solver.
- No GUI or display dependency outside `blackbird-ui`; headless builds
  must keep working (`--exclude blackbird-ui`).
- Logs: `tracing` to stderr, results JSON to stdout. Never print results
  to stderr or logs to stdout — agents parse stdout.
- Keep changes inside the crate that owns the concept (Section 5). Do
  not move simulation logic into CLI/MCP/UI adapters.

## 13. File map

```text
Cargo.toml, rust-toolchain.toml   workspace + pinned toolchain
Plan.md                           master plan / roadmap (see Section 10 gaps)
README.md                         crate table + build commands
AGENTS.md                         this file
docs/ARCHITECTURE.md              design principles, DAG, scene contract
docs/VALIDATION_GATES.md          pass criteria per phase
docs/HARDWARE_BASELINE.md         Dell G15 / RTX 3050 measured baseline
docs/SCRIPTING.md                 Rune layer: API, budgets, sandbox limits
docs/screenshots/                 UI screenshots (Step 1; may be empty)
crates/                           the 12 crates in Section 5
cases/                            naca0012_re1e6, naca2412_re1e6 (scene + xfoil_ref),
                                  wing_vlm_re1e6, naca0012_rans_re3e6 (scene.json),
                                  avl_rect_wing (rect_wing.avl + avl_ref.json),
                                  aircraft_trainer (assembly + scene),
                                  reference/ (manifest.json indexing the validation numbers)
crates/blackbird-core/templates/  first_flight_naca0012.json (bundled first scene)
data/                             frozen weather JSON (hash-named)
scripts/cargo-msvc.ps1            mandatory Windows cargo wrapper
scripts/build-linux.sh            headless|ui|all|verify
scripts/examples/*.rn             Rune driver examples
deploy/systemd/blackbird-d.service  unit for the built `blackbird-d` binary (Section 10)
.github/workflows/ci.yml          CI gate list (Section 3)
```

## 14. First steps for a new task

1. Read this file, then the `docs/` page for your area.
2. Search the owning crate before writing code — the feature may exist
   under a different name (Section 6).
3. Build with the Windows wrapper (or `build-linux.sh` on Linux).
4. Add or extend the module's inline test against theory/reference data.
5. Run the narrow test, then `blackbird verify` for solver changes, then
   clippy. Report measured numbers; attach the honest status label.
6. If behaviour, commands, limits, or status changed, update this file
   and the matching doc in the same change.

## 15. One scene, one run path (built)

- `CaseScene.solver` selects the solver. Default `panel_2d`; old scene
  files parse unchanged and keep their hash (the field is not written
  when default). Variants: `panel_2d`, `vlm`, `propwash`, `unsteady`,
  `rans`, `lbm_poiseuille_cpu`, `gpu_lbm_bench`.
- `airfoil` is now optional. Panel scenes fail at preflight
  (`missing_airfoil`) when it is missing. VLM, RANS, and LBM scenes need no airfoil.
- `RunReceipt.solver` names the solver. Old receipts default to
  `panel_2d`.
- `blackbird_solvers::run_scene(scene, project_root)` is the one CPU
  dispatch. CLI `run`, the daemon queue, and the script host all call
  it. It runs the pre-flight checker first (blockers fail the run with
  the first blocker's code and message), then loads the airfoil, runs
  the solver, and builds the receipt and results JSON. Results JSON keeps `panel_2d`/`neuralfoil` keys for
  panel and adds `solver` plus the native result key.
- Headline rules: VLM uses CL, induced CD, leading-edge CM. RANS has
  drag only, so headline CL/CM stay zero and `attached_flow` is false;
  the drag split lives in results JSON. Residual is real for RANS and
  `0.0` (not tracked) elsewhere; there is no fixed fake residual.
- `gpu_lbm_bench` stays at the adapter level (CLI, daemon) because
  `blackbird-solvers` cannot depend on `blackbird-gpu`. It is a
  benchmark, not a validated body-flow solver.
- `sweep::polar` in scripts stays panel-only by design.
- Example scenes: `cases/wing_vlm_re1e6/scene.json`,
  `cases/naca0012_rans_re3e6/scene.json`. Status: built and tested by
  unit tests; not yet labelled run-proven beyond the local gates.
- `blackbird verify` checks this path: one scene case per CPU solver
  plus three contracts (`missing_airfoil`, `bad_reynolds`, repeat
  hash) in `run_scene_verification` (`verify.rs`). `phase_0_all_green`
  keeps its old meaning; exit is non-zero when `all_green` is false
  and the message names the failing group. The GPU bench line is a
  smoke check only, and is skipped (not failed) when no adapter exists.
## 16. Roadmap toward professional tools (not built yet)

Goal: work like Ansys simulations and SolidWorks CAD, step by step.
Each step needs its own measured gate before it counts as done.
Licence rule for all steps: GPL/LGPL tools (SU2, OpenFOAM, Gmsh,
FreeCAD, XFOIL, AVL) run only as separate programs or validators.
Never link or copy them into this repo. The do-not-take crate list
(Section 4) stays in force unless the user lifts it in writing.
That list bans a Rust CAD kernel (`occt-sys`, `fornjot`), so CAD
steps below use outside programs, not a linked kernel.

### CAD side (toward SolidWorks level), in order

| # | Step | Gate |
|---|---|---|
| C1 | STEP import by an outside converter program (FreeCAD or Gmsh run as a separate process). Output goes through the same STL validation and `*.validation.json` report. | Built: `import_step_external` & `validate_step_header` in `crates/blackbird-cad/src/step_brep.rs`, CLI `cad import-step`; unit tests verify STEP header & CATIA rejection. |
| C6 | B-rep editing via external `freecadcmd` scripts (fillet, chamfer, shell, boolean union/cut). | Built: `edit_brep_external` & `build_brep_edit_script` in `crates/blackbird-cad/src/step_brep.rs`, CLI `cad edit`; unit tests verify parameter validation & script generation. |
| C2 | More mesh readers in-process: PLY, OBJ, 3MF. Same checks as STL. | Built: `load_and_validate_mesh` (dispatch by extension) in `blackbird-cad`; unit-cube gate per format (PLY ascii + binary, OBJ quad/negative indices, 3MF stored + deflate) in `crates/blackbird-cad/src/lib.rs` tests. |
| C3 | Mesh repair: close small holes, remove duplicate points, fix orientation. Each repair writes a report line. No silent fix. | Built: opt-in `load_and_repair_mesh` + `RepairOptions` in `blackbird-cad`, CLI `--repair` / `--repair-all`; gate tests in `crates/blackbird-cad/src/lib.rs` (holed + duplicate-point + flipped-face cube repairs and reports each change; over-limit hole stays open). |
| C4 | Parametric bodies in code: wing, fuselage tube, nacelle built from numbers (span, chord, radius), exported as a validated mesh. | Built: `build_wing` / `build_fuselage` / `build_nacelle` + `write_stl` in `blackbird-cad`, CLI `cad build`; gate tests in `crates/blackbird-cad/src/lib.rs` (generated wing, fuselage and nacelle validate watertight with the same checks; exported STL revalidates; bad numbers are rejected). |
| C5 | UI: case tree (scene, mesh, solver, results), units on every field, contour and streamline views tied to a saved receipt. No solver logic in the UI. | Built: `blackbird-ui` reads a saved `run` file (`--run <file.json>` or Open Run) through `run_file`, finds the case behind the run by the receipt `scene_hash`, and shows that case in the scene panel plus its saved Cp colours in the 3D view when the run saved surface data. With no matching case file (or no airfoil in it) the 3D view keeps the last geometry and says `3D geometry is not part of this run.` The UI holds no solver logic; `blackbird-solvers` is used by the shipped UI code for the demo suite (Job 11) and `blackbird-structures` by the materials panel (F4). Gate: unit tests in `crates/blackbird-ui/src/run_file.rs` and `mesh_field.rs` (matched template lines, unknown-hash lines, saved Cp in colours and pick with no span scaling, empty Cp). |

### Simulation side (toward Ansys level), in order

| # | Step | Gate |
|---|---|---|
| S1 | RANS mesh file import (CGNS or VTK from an outside mesher such as Gmsh), with boundary conditions named in the scene (inlet, outlet, wall). This is the largest single step. | Letter met (2026-12-14): Gmsh `.msh` v2 import from a scene (`RansParams.mesh_path`, BCs by physical-group name, `ref_chord_m`/`ref_area_m2` required). Gate fixture is solver-generated; an external Gmsh `.msh` is CLI-only and not in `verify`, and CGNS/VTK are not read. |
| S2 | Real force and moment report for RANS from the mesh surface (lift, drag, moment), replacing the drag-only headline. | Ladson NACA 0012 drag within 5 counts; reference data stored first. |
| S3 | Grid study gate: same case on 3 mesh sizes; `verify` reports the change between sizes. | The gate prints all 3 sizes and their differences. |
| S4 | GPU LBM on a real body: voxelise a validated mesh, curved-wall rule, force integration. Code is built (voxelizer, Bouzidi walls, Smagorinsky LES, time-averaged momentum-exchange forces, `cd_window_drift` settling check, shared lattice bounds with `GpuError::Diverged`). | Cylinder drag within 5% at Re 25,000. **Measured, NOT met**: finest time-refined grid `Cd = 1.0954` at 20.0 cells/D (`-8.7%` vs `1.2`, window drift `7.3%`); coarser grids `1.3433` / `1.2167` / `1.2229`, grid spread `10.55%`. Cause measured: `tau_0 - 1/2 = 1.2e-4`, so the LES term carries the shear, and a resolved `tau` would need ~8,333 cells/D. |
| S5 | Compressible and higher-Mach panel/VLM corrections, then a viscous-coupled VLM drag model. | Each step gated against stored reference data. |
| S6 | Result files in standard form (VTK/CGNS) plus a residual history file, so other tools can open the results. | A result file opens in an outside viewer. |
| S7 | Receipt note: which gates passed or were skipped, and the mesh size used. | Every receipt carries the note. |

Steps C1–C6 in this section are built (CAD intake, repair, parametric
bodies, external STEP import/B-rep editing); S1–S7 remain open. Do not mark any row done without
its gate passing on the Dell host through `blackbird verify` or the
matching test.

## 17. Live Real-Time Tier (`blackbird-live`, Phases L0–L5)

`crates/blackbird-live` provides the `LiveStepper` trait (`step()`, `apply_parameter_update()`), bounded `sync_channel` solver-to-UI transport, `LiveHandle`, and 10 verification gates (`live_all_green` in `blackbird verify`):
- **L0**: `PoiseuilleLiveStepper` + `LiveHandle` (`Run/Pause/Step/Speed`) + deterministic mid-run BC log.
- **L1**: `CylinderLiveStepper` (`blackbird-gpu::cylinder_lbm` WGSL + CPU Rayon fallback, `384x256x1` Re=100 vortex shedding, Strouhal, Q-criterion, LIC, particles, streaklines). The advected particles and streaklines are surfaced in the main viewport (`build_live_snapshot`, `Flow2dSlice` arm, under the streamlines toggle) and headlessly via `blackbird live cylinder`.
- **L2**: `UvlmWingStepper` (precomputed `faer` bound-AIC LU, trailing-edge wake ring shedding & convection, live AoA & gust BCs).
- **L3**: `NewmarkCantileverStepper` (constant-`dt` single `faer` LU factorization, live tip load BC) + `hertz_two_spheres_step`.
- **L4**: `blackbird-ui` live mode selector (`Poiseuille`, `Cylinder GPU LBM`, `UVLM Wing`, `Newmark Cantilever`), value-BC sliders, restart-labelled mode/geometry switch, offscreen 4x MSAA + `Depth24Plus` Z-buffer, lit normal shading, `Viridis`/`Turbo`/`Blue-White-Red` colormaps, section clip plane, ground grid & axes triad, and permanent fidelity + real-time ratio banner.
- **L5**: `ParisCrackStepper` (slow-rate `da/dN` re-solve), `MinerFatigueStepper` (cycle-resolved Palmgren-Miner damage), and `PodRomPreview` (`faer` SVD + convex-hull guard flagging out-of-hull queries as `"ROM — unverified"`).
