//! Display mesh builder (<= 200k tris), diverging Cp colormap, CPU RK2 streamlines,
//! mid-span velocity slice, and CPU ray-cast picking (AABB + Moller-Trumbore).
//!
//! The colours and picked Cp values come from saved run data only:
//! a list of `(x, cp)` pairs in Selig order (upper TE -> LE -> lower
//! TE). This module holds no solver logic. Streamlines and the
//! mid-span slice are display aids fed by the saved angle of attack
//! and lift coefficient; they are not saved data.

use blackbird_core::Airfoil;
use blackbird_live::{LiveFieldSnapshot, LiveFrame};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

pub const MAX_DISPLAY_TRIS: usize = 200_000;
/// Wireframe triangle budget for the display snapshot. Each edge is a
/// camera-facing ribbon of six vertices, so this costs `MAX_WIRE_TRIS * 18`
/// vertices; above it the wireframe is truncated and `wireframe_note` says so.
pub const MAX_WIRE_TRIS: usize = 12_000;
pub const MAX_STREAMLINES: usize = 200;
pub const MAX_STREAMLINE_PTS: usize = 200;

/// Default exaggeration applied to nodal *displacement* (never to the absolute
/// position) in the structural display.
///
/// The default is 1.0, i.e. the true deflection: a factor baked into the
/// renderer makes every picture look more flexible than the model is. The view
/// exposes it as a slider and the colour-bar label always states the factor in
/// force, so an exaggerated picture can never be mistaken for a true one.
pub const DEFAULT_DISPLACEMENT_EXAGGERATION: f32 = 1.0;

/// Drawn beam skin radius as a fraction of the mean element length.
const DISPLAY_SKIN_FRACTION: f32 = 0.35;
/// Cap on the drawn skin radius as a fraction of the whole member length, so a
/// two-element mesh does not render as a barrel.
const DISPLAY_SKIN_MAX_OF_LENGTH: f32 = 0.06;

/// Radius of the drawn beam skin for a member of `total_len` split into
/// elements of `mean_elem_len`. Kept small enough that the drawn tube never
/// grows past a few percent of the member length.
fn display_skin_radius(mean_elem_len: f32, total_len: f32) -> f32 {
    let by_element = DISPLAY_SKIN_FRACTION * mean_elem_len;
    let by_member = DISPLAY_SKIN_MAX_OF_LENGTH * total_len;
    by_element.min(by_member).max(MIN_BBOX_EXTENT)
}

/// Smallest allowed bounding-box side, so a degenerate (flat) part still has a
/// usable AABB for picking and camera framing.
const MIN_BBOX_EXTENT: f32 = 1e-3;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
    pub uv: [f32; 2],
    /// Packed PBR params.
    ///
    /// `x` metallic, `y` roughness, `z` dirt amount, and `w` the **unlit
    /// data flag**: `1.0` means the stored colour is a measured field (Cp,
    /// von Mises, temperature) and must be shown without procedural wear,
    /// dirt, specular or a tone curve, so the colour bar stays truthful.
    /// `0.0` is modelled geometry, which gets the full material shader.
    pub pbr: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RibbonVertex {
    pub pos: [f32; 3],
    pub tangent: [f32; 3],
    pub side: f32,
    pub color: [f32; 4],
}

/// What the scalar under the cursor means, so the readout never shows a
/// pressure-coefficient relation for a stress or temperature field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickQuantity {
    /// A pressure coefficient: `Cp = 1 - (V / V_inf)^2`.
    PressureCoefficient,
    /// Any other scalar (speed, stress, temperature): shown as a raw value.
    Scalar,
}

#[derive(Clone, Debug)]
pub struct PickHit {
    pub point: Vec3,
    /// Scalar at the hit, in the units of the current colour bar.
    pub value: f32,
    /// `|V| / V_inf` when the scalar is a pressure coefficient and the
    /// Bernoulli relation applies, otherwise `None`.
    pub speed_ratio: Option<f32>,
    pub quantity: PickQuantity,
}

#[derive(Clone, Debug)]
pub struct DisplaySnapshot {
    pub version: u64,
    pub mesh_vertices: Vec<MeshVertex>,
    pub mesh_indices: Vec<u32>,
    pub wire_vertices: Vec<RibbonVertex>,
    pub grid_vertices: Vec<RibbonVertex>,
    pub stream_vertices: Vec<RibbonVertex>,
    pub slice_vertices: Vec<MeshVertex>,
    pub slice_indices: Vec<u32>,
    pub bbox_min: Vec3,
    pub bbox_max: Vec3,
    pub pick_positions: Vec<[f32; 3]>,
    pub pick_cp: Vec<f32>,
    pub pick_tris: Vec<[u32; 3]>,
    /// Meaning of `pick_cp`, used for the hover/tooltip readout.
    pub pick_quantity: PickQuantity,
    /// `(drawn, total)` triangles when the wireframe vertex budget cut the mesh
    /// short. `None` means every triangle was drawn; a view that silently drops
    /// edges makes a coarse mesh look clean.
    pub wire_truncated: Option<(usize, usize)>,
    /// `(drawn, total)` triangles when the *surface* budget
    /// ([`MAX_DISPLAY_TRIS`]) cut the mesh short. `None` means the surface is
    /// the whole mesh.
    ///
    /// This is separate from [`Self::wire_truncated`] because the wireframe
    /// budget is far smaller, so the wireframe note always fired first and
    /// reported the *already truncated* surface count as if it were the mesh's
    /// total: a 300,000-triangle mesh read "of 200,000". The surface can be cut
    /// on its own if the wireframe is switched off, and then nothing said so.
    pub surface_truncated: Option<(usize, usize)>,
}

impl DisplaySnapshot {
    /// The sentence the view shows when the wireframe is incomplete.
    pub fn wireframe_note(&self) -> Option<String> {
        self.wire_truncated.map(|(drawn, total)| {
            format!(
                "Wireframe shows {drawn} of {total} triangles (vertex budget; raise it in Options)"
            )
        })
    }

    /// The sentence the view shows when the *surface itself* is incomplete.
    pub fn surface_note(&self) -> Option<String> {
        self.surface_truncated.map(|(drawn, total)| {
            let missing = total.saturating_sub(drawn);
            format!(
                "Surface shows {drawn} of {total} triangles ({missing} omitted by the display \
                 budget, {:.1}% of the mesh); the solve used the whole mesh",
                100.0 * missing as f64 / total.max(1) as f64
            )
        })
    }

    /// Every truncation sentence, in the order the view should show them.
    pub fn truncation_notes(&self) -> Vec<String> {
        [self.surface_note(), self.wireframe_note()]
            .into_iter()
            .flatten()
            .collect()
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ColorMap {
    Viridis,
    Turbo,
    BlueWhiteRed,
}

impl ColorMap {
    pub fn name(self) -> &'static str {
        match self {
            ColorMap::Viridis => "Viridis",
            ColorMap::Turbo => "Turbo",
            ColorMap::BlueWhiteRed => "Blue-White-Red",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ScalarRange {
    pub label: String,
    pub min_val: f32,
    pub max_val: f32,
}

fn lerp_stops(t: f32, stops: &[[f32; 3]]) -> [f32; 4] {
    let tc = t.clamp(0.0, 1.0);
    let n = stops.len() - 1;
    let scaled = tc * (n as f32);
    let idx = (scaled.floor() as usize).min(n - 1);
    let f = scaled - (idx as f32);
    let a = stops[idx];
    let b = stops[idx + 1];
    [
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
        1.0,
    ]
}

pub fn map_scalar(t_01: f32, cmap: ColorMap) -> [f32; 4] {
    match cmap {
        ColorMap::Viridis => lerp_stops(
            t_01,
            &[
                [0.267, 0.005, 0.329],
                [0.230, 0.322, 0.545],
                [0.128, 0.567, 0.551],
                [0.369, 0.789, 0.383],
                [0.993, 0.906, 0.144],
            ],
        ),
        ColorMap::Turbo => lerp_stops(
            t_01,
            &[
                [0.190, 0.072, 0.232],
                [0.175, 0.545, 0.875],
                [0.392, 0.910, 0.353],
                [0.969, 0.722, 0.129],
                [0.478, 0.016, 0.012],
            ],
        ),
        ColorMap::BlueWhiteRed => lerp_stops(
            t_01,
            &[
                [0.12, 0.28, 0.92],
                [1.00, 1.00, 1.00],
                [1.00, 0.25, 0.18],
            ],
        ),
    }
}

/// Builds a subtle ground grid (`y = -0.35`) and an RGB XYZ axes triad at the origin.
pub fn build_ground_grid_and_axes(extent: f32, y_plane: f32) -> Vec<RibbonVertex> {
    let mut verts = Vec::new();
    let step = (extent / 5.0).max(0.1);
    let col = [0.32, 0.35, 0.40, 0.45];
    for i in -5..=5 {
        let p = (i as f32) * step;
        push_segment(&mut verts, Vec3::new(-extent, y_plane, p), Vec3::new(extent, y_plane, p), col);
        push_segment(&mut verts, Vec3::new(p, y_plane, -extent), Vec3::new(p, y_plane, extent), col);
    }
    let ax = (extent * 0.28).max(0.2);
    push_segment(&mut verts, Vec3::ZERO, Vec3::new(ax, 0.0, 0.0), [0.95, 0.25, 0.25, 1.0]);
    push_segment(&mut verts, Vec3::ZERO, Vec3::new(0.0, ax, 0.0), [0.25, 0.95, 0.30, 1.0]);
    push_segment(&mut verts, Vec3::ZERO, Vec3::new(0.0, 0.0, ax), [0.28, 0.55, 0.98, 1.0]);
    verts
}

/// Axis-aligned bounds of a vertex list, padded so every side has a usable
/// extent. An empty list returns the unit box.
fn bbox_of(vertices: &[MeshVertex]) -> (Vec3, Vec3) {
    if vertices.is_empty() {
        return (Vec3::ZERO, Vec3::ONE);
    }
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for v in vertices {
        let p = Vec3::from_array(v.pos);
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    pad_bbox(bmin, bmax)
}

fn bbox_from_points(points: &[[f64; 3]]) -> (Vec3, Vec3) {
    if points.is_empty() {
        return (Vec3::ZERO, Vec3::ONE);
    }
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for p in points {
        let v = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
        bmin = bmin.min(v);
        bmax = bmax.max(v);
    }
    pad_bbox(bmin, bmax)
}

fn pad_bbox(bmin: Vec3, bmax: Vec3) -> (Vec3, Vec3) {
    let mut lo = bmin;
    let mut hi = bmax;
    for k in 0..3 {
        if hi[k] - lo[k] < MIN_BBOX_EXTENT {
            let c = 0.5 * (hi[k] + lo[k]);
            lo[k] = c - 0.5 * MIN_BBOX_EXTENT;
            hi[k] = c + 0.5 * MIN_BBOX_EXTENT;
        }
    }
    (lo, hi)
}

fn push_segment(out: &mut Vec<RibbonVertex>, p0: Vec3, p1: Vec3, color: [f32; 4]) {
    let tang = (p1 - p0).normalize_or_zero();
    if tang.length_squared() < 1e-10 {
        return;
    }
    let idx_pairs = [
        (p0, -1.0f32),
        (p0, 1.0f32),
        (p1, 1.0f32),
        (p0, -1.0f32),
        (p1, 1.0f32),
        (p1, -1.0f32),
    ];
    for (pos, side) in idx_pairs {
        out.push(RibbonVertex {
            pos: pos.to_array(),
            tangent: tang.to_array(),
            side,
            color,
        });
    }
}

/// Map a field value onto a colormap through the run's own `[min, max]`.
///
/// The old path was a private `cp_to_rgb` over a fixed `[-1.5, 1.0]` window,
/// which ignored the colormap the user picked and silently saturated any
/// suction peak below -1.5 into the same blue. A contour is only readable if a
/// surface colour is exactly the colour the bar maps that value to, so the
/// window is the data range and the ramp is the selected `ColorMap`.
fn scalar_colour(value: f32, min: f32, max: f32, cmap: ColorMap) -> [f32; 4] {
    let span = max - min;
    let t = if span.abs() < 1.0e-12 {
        0.5
    } else {
        ((value - min) / span).clamp(0.0, 1.0)
    };
    map_scalar(t, cmap)
}

/// The viewer's choices for the 2D-to-3D wing sheet: how far the section is
/// extruded, how many span panels, and which colour ramp it is drawn with.
///
/// Grouped because a display function with eight positional arguments invites a
/// silent swap of span and panel count.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WingDisplay {
    /// Total span of the extruded section, in metres.
    pub span_m: f32,
    /// Spanwise panels across that span (clamped to 4..=32 by the builder).
    pub span_panels: usize,
    /// Colour ramp for the surface contour and the wake.
    pub colormap: ColorMap,
}

impl WingDisplay {
    /// A display sheet with the given size and ramp.
    pub fn new(span_m: f32, span_panels: usize, colormap: ColorMap) -> Self {
        Self {
            span_m,
            span_panels,
            colormap,
        }
    }
}

/// Horizontal margin of the shadow-receiving ground ring around the model,
/// as a multiple of the model's own half-extent.
pub const GROUND_RECEIVER_MARGIN: f32 = 1.0;

/// Bounds of the ground quad that catches the cast shadow.
///
/// The shadow pass fitted the light frustum to the model's own bounding box, so
/// a shadow had no surface to land on and the `shadow` term in the shader was
/// visible only as self-shadowing. This quad sits just under the model and
/// extends `GROUND_RECEIVER_MARGIN` times the half-extent outward; the viewport
/// unions the same rectangle into the shadow frustum so the mapping covers it.
pub fn ground_receiver_bounds(bbox_min: Vec3, bbox_max: Vec3) -> (Vec3, Vec3) {
    let half_x = (bbox_max.x - bbox_min.x).abs() * 0.5;
    let half_z = (bbox_max.z - bbox_min.z).abs() * 0.5;
    let half = half_x.max(half_z).max(1.0e-3);
    let height = (bbox_max.y - bbox_min.y).abs();
    // Just under the lowest point, but never far enough to read as a step.
    let y = bbox_min.y - (height * 0.002).max(1.0e-5);
    let cx = (bbox_min.x + bbox_max.x) * 0.5;
    let cz = (bbox_min.z + bbox_max.z) * 0.5;
    let m = half * (1.0 + GROUND_RECEIVER_MARGIN);
    (
        Vec3::new(cx - m, y, cz - m),
        Vec3::new(cx + m, y, cz + m),
    )
}

/// Appends the ground receiver quad to an existing mesh buffer.
///
/// The quad uses `pbr.w = 0.0`, so it takes the lit PBR path (which samples the
/// shadow map) instead of the unlit contour path a data surface uses. It is
/// added after the bounds are taken, so it never grows the model's own box or
/// the camera framing.
fn push_ground_receiver(
    mesh_vertices: &mut Vec<MeshVertex>,
    mesh_indices: &mut Vec<u32>,
    bbox_min: Vec3,
    bbox_max: Vec3,
) {
    let (lo, hi) = ground_receiver_bounds(bbox_min, bbox_max);
    let base = mesh_vertices.len() as u32;
    for (x, z) in [(lo.x, lo.z), (hi.x, lo.z), (hi.x, hi.z), (lo.x, hi.z)] {
        mesh_vertices.push(MeshVertex {
            pos: [x, lo.y, z],
            normal: [0.0, 1.0, 0.0],
            // Neutral slate, dark enough to read a shadow against it.
            color: [0.17, 0.18, 0.20, 1.0],
            uv: [x, z],
            pbr: [0.0, 0.85, 0.35, 0.0],
        });
    }
    mesh_indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
}

/// Tick values for a colour bar, spanning `[min, max]` inclusive.
///
/// `count` ticks are spaced evenly. When the range straddles zero, `0.0` is
/// inserted as well, so a diverging ramp's neutral value is labelled rather
/// than left to be guessed from the two ends.
pub fn colour_bar_ticks(min: f32, max: f32, count: usize) -> Vec<f32> {
    let n = count.max(2);
    if !min.is_finite() || !max.is_finite() {
        return vec![0.0];
    }
    let mut ticks: Vec<f32> = (0..n)
        .map(|i| {
            let u = i as f32 / (n - 1) as f32;
            min + (max - min) * u
        })
        .collect();
    if min < 0.0 && max > 0.0 {
        ticks.push(0.0);
    }
    ticks.sort_by(|a, b| a.total_cmp(b));
    ticks.dedup_by(|a, b| (*a - *b).abs() <= (max - min).abs() * 1.0e-6 + 1.0e-9);
    ticks
}

/// Builds an extruded 3D finite-wing display mesh + streamlines + mid-span slice.
///
/// `cp` holds saved `(x, cp)` pairs in Selig order, matching the
/// airfoil points the run was solved on. The same saved Cp value is
/// shown at every span station (2D data extruded across the span).
/// `alpha_deg` and `cl` feed the display streamlines and slice
/// Most span panels the 2D-to-3D display wing will tessellate to.
///
/// A section solve gives a field that is constant across the span, so the
/// panel count changes only how smooth the extrusion looks. At 256 panels a
/// 10 m wing has a 39 mm segment, which no monitor resolves.
pub const MAX_DISPLAY_SPAN_PANELS: usize = 256;

/// Spanwise segment length the display wing aims for, in metres.
///
/// Resolution is chosen from the wing's own size rather than from the solver's
/// panel count: a 10 m trainer and a 300 mm model both come out with segments
/// this long, so neither is faceted and neither wastes vertices.
pub const DISPLAY_SPAN_SEGMENT_M: f32 = 0.08;

/// only; pass 0 when the run saved neither.
pub fn build_display_snapshot(
    version: u64,
    airfoil: &Airfoil,
    cp: &[(f64, f64)],
    alpha_deg: f64,
    cl: f64,
    wing: WingDisplay,
) -> (DisplaySnapshot, ScalarRange) {
    let WingDisplay {
        span_m,
        span_panels,
        colormap,
    } = wing;
    let pts = &airfoil.points;
    let n_sec = pts.len().min(200);
    // The span count is a display resolution, not a solver count. It used to
    // cap at 32, which on a 10 m wing is a 31 cm segment: enough to read the
    // extrusion, not enough to hide the facets under a specular highlight.
    // The mesh is a few thousand vertices either way (the field is constant
    // across the span), so the cap is set by where the segments stop being
    // visible, not by cost.
    let n_span = span_panels.clamp(4, MAX_DISPLAY_SPAN_PANELS);
    let half_b = 0.5 * span_m.max(0.2);

    let mut mesh_vertices = Vec::with_capacity(n_sec * (n_span + 1));
    let mut pick_positions = Vec::with_capacity(n_sec * (n_span + 1));
    let mut pick_cp = Vec::with_capacity(n_sec * (n_span + 1));

    // The colour window is the run's own pressure range. A degenerate field (a
    // single value, or no saved data at all) gets a half-unit window around it
    // so the surface renders at the ramp's neutral colour instead of being
    // painted as if it were one end of a gradient.
    let (field_min, field_max) = cp
        .iter()
        .map(|p| p.1)
        .filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    let (cp_min, cp_max) = if !field_min.is_finite() || !field_max.is_finite() {
        (-0.5_f32, 0.5_f32)
    } else if (field_max - field_min).abs() < 1.0e-9 {
        let v = field_min as f32;
        (v - 0.5, v + 0.5)
    } else {
        (field_min as f32, field_max as f32)
    };
    let shade = |v: f32| scalar_colour(v, cp_min, cp_max, colormap);
    let range_label = if cp.iter().any(|p| p.1.is_finite()) {
        "Cp"
    } else {
        "Cp (no saved data)"
    };

    // A saved Cp field is a data surface and is drawn unlit so the hue is
    // exactly the colour the bar maps to. A section with no saved data is
    // *geometry*, and geometry takes the lit material path -- the same rule the
    // triangle-mesh builder follows. This path used to set the unlit flag
    // unconditionally, so a wing with no run data was shaded flat and read as a
    // decal rather than a body.
    let has_cp = cp.iter().any(|p| p.1.is_finite());
    let material_w = if has_cp { 1.0_f32 } else { 0.0 };
    let material = [0.0_f32, 0.6, 0.0, material_w];

    let cp_at = cp_values_at_points(pts, n_sec, cp);
    for j in 0..=n_span {
        let z = -half_b + (j as f32 / n_span as f32) * (2.0 * half_b);
        for i in 0..n_sec {
            let x = pts[i][0] as f32;
            let y = pts[i][1] as f32;
            let cp = cp_at[i];
            let prev = pts[i.saturating_sub(1)];
            let next = pts[(i + 1).min(n_sec - 1)];
            let dx = (next[0] - prev[0]) as f32;
            let dy = (next[1] - prev[1]) as f32;
            let n = Vec3::new(dy, -dx, 0.0).normalize_or(Vec3::Y);
            mesh_vertices.push(MeshVertex {
                pos: [x, y, z],
                normal: n.to_array(),
                color: shade(cp),
                uv: [x, y],
                pbr: material,
            });
            pick_positions.push([x, y, z]);
            pick_cp.push(cp);
        }
    }

    // The section is a closed loop in Selig order: the first and last points are
    // both the trailing edge. The old loop ran `0..(n_sec - 1)`, which stopped one
    // panel short and left an open slit along the trailing edge on every span
    // station. The strip is a ring now, and the duplicate trailing-edge point (when
    // the airfoil carries one) is what closes it.
    let loop_closed = {
        let (a, b) = (pts[0], pts[n_sec - 1]);
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt() < 1.0e-9
    };
    let n_ring = if loop_closed { n_sec - 1 } else { n_sec };
    // Wrap over the ring, not over the point list. A Selig section carries the
    // trailing edge twice (`[1.0, -1.7e-17]` and `[1.0, +1.7e-17]`), and those two
    // points are not bit-identical, so wrapping to `n_sec - 1` closed the strip onto
    // a vertex no other panel used and left a 36-edge slit down both trailing edges.
    let next_i = |i: usize| -> usize {
        if loop_closed {
            (i + 1) % n_ring
        } else {
            (i + 1) % n_sec
        }
    };

    let mut mesh_indices = Vec::new();
    let mut pick_tris = Vec::new();
    let mut surface_full = false;
    for j in 0..n_span {
        if surface_full {
            break;
        }
        for i in 0..n_ring {
            if pick_tris.len() + 2 > MAX_DISPLAY_TRIS {
                surface_full = true;
                break;
            }
            let i2 = next_i(i);
            let a = (j * n_sec + i) as u32;
            let b = (j * n_sec + i2) as u32;
            let c = ((j + 1) * n_sec + i2) as u32;
            let d = ((j + 1) * n_sec + i) as u32;
            mesh_indices.extend_from_slice(&[a, b, c, a, c, d]);
            pick_tris.push([a, b, c]);
            pick_tris.push([a, c, d]);
        }
    }

    // Tip caps. Without them the extruded section is an open shell: looking down
    // the span showed the back face of the far surface and the wing read as a bent
    // sheet, not a body. Each cap is its own fan of vertices because a cap is a
    // flat face -- sharing the strip's contour normals would smooth-shade it into
    // the surface and hide the edge.
    let mut capped_tips = 0usize;
    if pick_tris.len() + 4 * n_sec <= MAX_DISPLAY_TRIS {
        // Signed area of the section in x-y decides which way the loop runs, so
        // the fan winding can be chosen to face outward instead of guessing.
        let mut area2 = 0.0_f32;
        for i in 0..n_ring {
            let i2 = next_i(i);
            area2 += pts[i][0] as f32 * pts[i2][1] as f32 - pts[i2][0] as f32 * pts[i][1] as f32;
        }
        let loop_is_ccw = area2 > 0.0;
        for (j, outward) in [(0usize, -1.0_f32), (n_span, 1.0_f32)] {
            let z = -half_b + (j as f32 / n_span as f32) * (2.0 * half_b);
            let first = mesh_vertices.len() as u32;
            let (mut sx, mut sy, mut scp) = (0.0_f32, 0.0_f32, 0.0_f32);
            for i in 0..n_sec {
                let x = pts[i][0] as f32;
                let y = pts[i][1] as f32;
                let c = cp_at[i];
                sx += x;
                sy += y;
                scp += c;
                mesh_vertices.push(MeshVertex {
                    pos: [x, y, z],
                    normal: [0.0, 0.0, outward],
                    color: shade(c),
                    uv: [x, y],
                    pbr: material,
                });
                pick_positions.push([x, y, z]);
                pick_cp.push(c);
            }
            let n = n_sec as f32;
            let centroid = mesh_vertices.len() as u32;
            mesh_vertices.push(MeshVertex {
                pos: [sx / n, sy / n, z],
                normal: [0.0, 0.0, outward],
                color: shade(scp / n),
                uv: [sx / n, sy / n],
                pbr: material,
            });
            pick_positions.push([sx / n, sy / n, z]);
            pick_cp.push(scp / n);
            // Outward at +z needs the loop one way, outward at -z the other.
            let keep_order = (outward > 0.0) == loop_is_ccw;
            for i in 0..n_ring {
                let i2 = next_i(i);
                let (p, q) = (first + i as u32, first + i2 as u32);
                let tri = [centroid, p, q];
                let tri = if keep_order { tri } else { [centroid, q, p] };
                mesh_indices.extend_from_slice(&tri);
                pick_tris.push(tri);
            }
            capped_tips += 1;
        }
    }

    // Wireframe edges as camera-facing quad ribbons (never LineList)
    let mut wire_vertices = Vec::new();
    let wire_drawn = pick_tris.len().min(MAX_WIRE_TRIS);
    for tri in pick_tris.iter().take(MAX_WIRE_TRIS) {
        for &(u, v) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let p0 = Vec3::from_array(pick_positions[u as usize]);
            let p1 = Vec3::from_array(pick_positions[v as usize]);
            push_ribbon_segment(&mut wire_vertices, p0, p1, [0.15, 0.18, 0.22, 0.85]);
        }
    }

    // CPU RK2 streamlines seeded from an upstream rake at mid-span (z = 0).
    // Display aid only: fed by the saved alpha and cl, not saved data.
    let alpha = (alpha_deg as f32).to_radians();
    let cl = cl as f32;
    let vel_at = |p: Vec3| -> Vec3 {
        let u_inf = Vec3::new(alpha.cos(), alpha.sin(), 0.0);
        // Bound vortex + doublet approximation around quarter-chord (0.25, 0, 0)
        let r = Vec3::new(p.x - 0.25, p.y, 0.0);
        let r2 = r.length_squared().max(0.035);
        let gamma = 0.5 * cl;
        let v_vortex = Vec3::new(r.y, -r.x, 0.0) * (gamma / (2.0 * std::f32::consts::PI * r2));
        u_inf + v_vortex
    };

    let mut stream_vertices = Vec::new();
    let n_lines = 18.min(MAX_STREAMLINES);
    let n_steps = 80.min(MAX_STREAMLINE_PTS);
    let dt = 0.035_f32;
    for l in 0..n_lines {
        let y0 = -0.45 + 0.90 * (l as f32 / (n_lines - 1) as f32);
        let mut p = Vec3::new(-0.85, y0, 0.0);
        for _ in 0..n_steps {
            let k1 = vel_at(p);
            let k2 = vel_at(p + k1 * (0.5 * dt));
            let p_next = p + k2 * dt;
            let spd = k2.length();
            // With `vel_at` normalised by the freestream, `1 - (V/Vinf)^2`
            // is the incompressible pressure coefficient of the same flow, so
            // the wake is coloured on the same scale as the surface.
            let col = shade(1.0 - spd * spd);
            push_ribbon_segment(&mut stream_vertices, p, p_next, col);
            p = p_next;
        }
    }

    // Mid-span velocity slice colored quad grid
    let nx = 28usize;
    let ny = 16usize;
    let mut slice_vertices = Vec::with_capacity((nx + 1) * (ny + 1));
    for iy in 0..=ny {
        let y = -0.55 + 1.10 * (iy as f32 / ny as f32);
        for ix in 0..=nx {
            let x = -0.75 + 2.50 * (ix as f32 / nx as f32);
            let spd = vel_at(Vec3::new(x, y, 0.0)).length();
            let mut col = shade(1.0 - spd * spd);
            col[3] = 0.35;
            slice_vertices.push(MeshVertex {
                pos: [x, y, -0.002],
                normal: [0.0, 0.0, 1.0],
                color: col,
                uv: [x, y],
                pbr: [0.0, 0.6, 0.0, 1.0],
            });
        }
    }
    let mut slice_indices = Vec::with_capacity(nx * ny * 6);
    for iy in 0..ny {
        for ix in 0..nx {
            let a = (iy * (nx + 1) + ix) as u32;
            let b = a + 1;
            let c = a + (nx as u32 + 1) + 1;
            let d = a + (nx as u32 + 1);
            slice_indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    let grid_vertices = build_ground_grid_and_axes(1.5, -0.35);
    let (bbox_min, bbox_max) = bbox_of(&mesh_vertices);
    // Report the shortfall instead of drawing a wireframe that looks complete
    // while part of the mesh has no edges.
    let wire_truncated =
        (wire_drawn < pick_tris.len()).then_some((wire_drawn, pick_tris.len()));

    // If the triangle budget (or a truncated surface) kept a tip cap off, the body
    // is still an open shell and the view must say so rather than show a hole that
    // reads as geometry.
    let expected_tris = n_span * n_ring * 2 + 2 * n_ring;
    let surface_truncated = (capped_tips < 2 || pick_tris.len() < expected_tris)
        .then_some((pick_tris.len(), expected_tris.max(pick_tris.len())));

    // A cast shadow needs a surface to land on. The quad is appended after the
    // bounds above, so it neither grows the model box nor enters picking.
    push_ground_receiver(&mut mesh_vertices, &mut mesh_indices, bbox_min, bbox_max);

    (
        DisplaySnapshot {
            version,
            mesh_vertices,
            mesh_indices,
            wire_vertices,
            grid_vertices,
            stream_vertices,
            slice_vertices,
            slice_indices,
            bbox_min,
            bbox_max,
            pick_positions,
            pick_cp,
            pick_tris,
            pick_quantity: PickQuantity::PressureCoefficient,
            wire_truncated,
            // The panel path draws one airfoil section; it only reports a shortfall
            // if the triangle budget kept a cap off, which would leave a hole.
            surface_truncated,
        },
        ScalarRange {
            label: range_label.to_string(),
            min_val: cp_min,
            max_val: cp_max,
        },
    )
}


/// Maps saved `(x, cp)` pairs to airfoil point indices.
///
/// Same count: same index. Different count: nearest saved `x` on
/// the same surface branch (upper surface up to and including the
/// leading-edge point, lower surface after it). Missing or
/// non-finite entries give Cp 0.
fn cp_values_at_points(pts: &[[f64; 2]], n_sec: usize, cp: &[(f64, f64)]) -> Vec<f32> {
    if cp.len() == n_sec {
        return (0..n_sec)
            .map(|i| {
                let v = cp[i].1;
                if v.is_finite() { v as f32 } else { 0.0 }
            })
            .collect();
    }
    if cp.is_empty() {
        return vec![0.0; n_sec];
    }
    let le = (0..n_sec)
        .min_by(|&a, &b| pts[a][0].total_cmp(&pts[b][0]))
        .unwrap_or(0);
    let xs: Vec<f64> = cp.iter().map(|c| c.0).collect();
    let saved_le = (0..xs.len())
        .min_by(|&a, &b| xs[a].total_cmp(&xs[b]))
        .unwrap_or(0);
    let branch = |idx: usize| -> usize {
        // Index range in the saved list for this branch, in list order.
        let range = if idx <= le {
            0..saved_le + 1
        } else {
            saved_le..xs.len()
        };
        range
            .min_by(|&a, &b| (xs[a] - pts[idx][0]).abs().total_cmp(&(xs[b] - pts[idx][0]).abs()))
            .unwrap_or(usize::MAX)
    };
    (0..n_sec)
        .map(|i| {
            let j = branch(i);
            if j == usize::MAX || !cp[j].1.is_finite() {
                0.0
            } else {
                cp[j].1 as f32
            }
        })
        .collect()
}

fn push_ribbon_segment(out: &mut Vec<RibbonVertex>, p0: Vec3, p1: Vec3, color: [f32; 4]) {
    let tan = (p1 - p0).normalize_or(Vec3::X).to_array();
    let v0l = RibbonVertex { pos: p0.to_array(), tangent: tan, side: -1.0, color };
    let v0r = RibbonVertex { pos: p0.to_array(), tangent: tan, side: 1.0, color };
    let v1r = RibbonVertex { pos: p1.to_array(), tangent: tan, side: 1.0, color };
    let v1l = RibbonVertex { pos: p1.to_array(), tangent: tan, side: -1.0, color };
    out.extend_from_slice(&[v0l, v0r, v1r, v0l, v1r, v1l]);
}

/// CPU ray-cast pick: AABB broadphase + Moller-Trumbore triangle intersection.
pub fn pick_mesh(snap: &DisplaySnapshot, ray_origin: Vec3, ray_dir: Vec3) -> Option<PickHit> {
    if !ray_intersects_aabb(ray_origin, ray_dir, snap.bbox_min - Vec3::splat(0.1), snap.bbox_max + Vec3::splat(0.1)) {
        return None;
    }
    let mut best_t = f32::INFINITY;
    let mut best_hit: Option<PickHit> = None;
    for &[i0, i1, i2] in &snap.pick_tris {
        let a = Vec3::from_array(snap.pick_positions[i0 as usize]);
        let b = Vec3::from_array(snap.pick_positions[i1 as usize]);
        let c = Vec3::from_array(snap.pick_positions[i2 as usize]);
        if let Some((t, u, v)) = moller_trumbore(ray_origin, ray_dir, a, b, c) {
            if t < best_t {
                best_t = t;
                let w = 1.0 - u - v;
                let value = w * snap.pick_cp[i0 as usize]
                    + u * snap.pick_cp[i1 as usize]
                    + v * snap.pick_cp[i2 as usize];
                let speed_ratio = match snap.pick_quantity {
                    PickQuantity::PressureCoefficient => Some((1.0 - value).max(0.0).sqrt()),
                    PickQuantity::Scalar => None,
                };
                best_hit = Some(PickHit {
                    point: ray_origin + ray_dir * t,
                    value,
                    speed_ratio,
                    quantity: snap.pick_quantity,
                });
            }
        }
    }
    best_hit
}

fn ray_intersects_aabb(ro: Vec3, rd: Vec3, bmin: Vec3, bmax: Vec3) -> bool {
    let mut tmin = f32::NEG_INFINITY;
    let mut tmax = f32::INFINITY;
    for k in 0..3 {
        let inv = if rd[k].abs() > 1e-8 { 1.0 / rd[k] } else { 1e8 };
        let t0 = (bmin[k] - ro[k]) * inv;
        let t1 = (bmax[k] - ro[k]) * inv;
        tmin = tmin.max(t0.min(t1));
        tmax = tmax.min(t0.max(t1));
    }
    tmax >= tmin.max(0.0)
}

fn moller_trumbore(ro: Vec3, rd: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<(f32, f32, f32)> {
    let e1 = b - a;
    let e2 = c - a;
    let h = rd.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = ro - a;
    let u = inv_det * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = inv_det * rd.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = inv_det * e2.dot(q);
    (t > 1e-4).then_some((t, u, v))
}

/// Converts any `LiveFieldSnapshot` from a running solver into a 3D `DisplaySnapshot`
/// with a numeric `ScalarRange` for the color bar and hover readout.
pub fn build_live_snapshot(
    version: u64,
    frame: &LiveFrame,
    cmap: ColorMap,
    displacement_exaggeration: f32,
) -> (DisplaySnapshot, ScalarRange) {
    // A viewer-supplied factor must be a real number; anything else would draw
    // a geometry that is not the model, so it falls back to true scale.
    let exaggeration = if displacement_exaggeration.is_finite() && displacement_exaggeration >= 0.0 {
        displacement_exaggeration
    } else {
        DEFAULT_DISPLACEMENT_EXAGGERATION
    };
    match &frame.field {
        LiveFieldSnapshot::PoiseuilleProfile(profile) => {
            // A 1-point profile has no quads; draw it, do not index past it.
            let ny = profile.len();
            let u_max = profile.iter().copied().fold(1e-9_f64, f64::max) as f32;
            let mut mesh_vertices = Vec::with_capacity(ny * 2);
            let mut pick_positions = Vec::with_capacity(ny * 2);
            let mut pick_cp = Vec::with_capacity(ny * 2);
            let denom = (ny.max(2) - 1) as f32;
            for (iy, &u_val) in profile.iter().enumerate() {
                let y = iy as f32 / denom;
                let u_f = u_val as f32;
                let t = (u_f / u_max).clamp(0.0, 1.0);
                let col = map_scalar(t, cmap);
                let h = 0.35 * t;
                for z in [-0.2_f32, 0.2_f32] {
                    let pos = [h, y - 0.5, z];
                    mesh_vertices.push(MeshVertex {
                        pos,
                        normal: [1.0, 0.0, 0.0],
                        color: col,
                        uv: [pos[0], pos[1]],
                        pbr: [0.0, 0.6, 0.0, 1.0],
                    });
                    pick_positions.push(pos);
                    pick_cp.push(u_f);
                }
            }
            let mut mesh_indices = Vec::new();
            let mut pick_tris = Vec::new();
            for iy in 0..ny.saturating_sub(1) {
                let a = (iy * 2) as u32;
                let b = a + 1;
                let c = a + 3;
                let d = a + 2;
                mesh_indices.extend_from_slice(&[a, b, c, a, c, d]);
                pick_tris.push([a, b, c]);
                pick_tris.push([a, c, d]);
            }
            let (bbox_min, bbox_max) = bbox_of(&mesh_vertices);
            let snap = DisplaySnapshot {
                version,
                mesh_vertices,
                mesh_indices,
                wire_vertices: Vec::new(),
                grid_vertices: build_ground_grid_and_axes(1.0, -0.6),
                stream_vertices: Vec::new(),
                slice_vertices: Vec::new(),
                slice_indices: Vec::new(),
                bbox_min,
                bbox_max,
                pick_positions,
                pick_cp,
                pick_tris,
                pick_quantity: PickQuantity::Scalar,
                wire_truncated: None,
            surface_truncated: None,
            };
            (
                snap,
                ScalarRange {
                    label: "u (m/s)".to_string(),
                    min_val: 0.0,
                    max_val: u_max,
                },
            )
        }
        LiveFieldSnapshot::ScalarTrace {
            label,
            primary,
            secondary,
        } => {
            // No spatial field: crack length and Miner damage are scalars, not a
            // flow profile. Draw nothing and report the scalars so the readout
            // says what they are instead of colouring them as a velocity.
            let snap = DisplaySnapshot {
                version,
                mesh_vertices: Vec::new(),
                mesh_indices: Vec::new(),
                wire_vertices: Vec::new(),
                grid_vertices: build_ground_grid_and_axes(1.0, -0.6),
                stream_vertices: Vec::new(),
                slice_vertices: Vec::new(),
                slice_indices: Vec::new(),
                bbox_min: Vec3::new(-1.0, -1.0, -1.0),
                bbox_max: Vec3::new(1.0, 1.0, 1.0),
                pick_positions: Vec::new(),
                pick_cp: Vec::new(),
                pick_tris: Vec::new(),
                pick_quantity: PickQuantity::Scalar,
                wire_truncated: None,
            surface_truncated: None,
            };
            (
                snap,
                ScalarRange {
                    label: format!("{label}: {primary:.6e} / {secondary:.6e}"),
                    min_val: primary.min(*secondary) as f32,
                    max_val: primary.max(*secondary) as f32,
                },
            )
        }
        LiveFieldSnapshot::Flow2dSlice {
            nx,
            ny,
            ux,
            uy,
            q_crit: _,
            particles,
            streaklines,
        } => {
            let nx = (*nx).max(2);
            let ny = (*ny).max(2);
            let aspect = nx as f32 / ny as f32;
            let mut speeds = Vec::with_capacity(nx * ny);
            let mut s_max = 1e-6_f32;
            for idx in 0..(nx * ny) {
                let vx = *ux.get(idx).unwrap_or(&0.0) as f32;
                let vy = *uy.get(idx).unwrap_or(&0.0) as f32;
                let s = (vx * vx + vy * vy).sqrt();
                s_max = s_max.max(s);
                speeds.push(s);
            }
            let mut mesh_vertices = Vec::with_capacity(nx * ny);
            let mut pick_positions = Vec::with_capacity(nx * ny);
            let mut pick_cp = Vec::with_capacity(nx * ny);
            let mut stream_vertices = Vec::new();
            let stride_x = (nx / 24).max(1);
            let stride_y = (ny / 16).max(1);
            for iy in 0..ny {
                let y = iy as f32 / (ny - 1) as f32 - 0.5;
                for ix in 0..nx {
                    let x = (ix as f32 / (nx - 1) as f32) * aspect;
                    let idx = iy * nx + ix;
                    let spd = speeds[idx];
                    let col = map_scalar(spd / s_max, cmap);
                    let pos = [x, y, 0.0];
                    mesh_vertices.push(MeshVertex {
                        pos,
                        normal: [0.0, 0.0, 1.0],
                        color: col,
                        uv: [pos[0], pos[1]],
                        pbr: [0.0, 0.6, 0.0, 1.0],
                    });
                    pick_positions.push(pos);
                    pick_cp.push(spd);

                    if ix % stride_x == 0 && iy % stride_y == 0 && spd > 1e-6 {
                        let vx = *ux.get(idx).unwrap_or(&0.0) as f32;
                        let vy = *uy.get(idx).unwrap_or(&0.0) as f32;
                        let scale = 0.05 / s_max;
                        let p0 = Vec3::new(x, y, 0.008);
                        let p1 = Vec3::new(x + vx * scale, y + vy * scale, 0.008);
                        push_segment(&mut stream_vertices, p0, p1, [1.0, 1.0, 1.0, 0.85]);
                    }
                }
            }
            let to_display = |pt: [f64; 2]| -> Vec3 {
                let px = pt[0].clamp(0.0, (nx - 1) as f64);
                let py = pt[1].clamp(0.0, (ny - 1) as f64);
                let x = (px as f32 / (nx - 1) as f32) * aspect;
                let y = py as f32 / (ny - 1) as f32 - 0.5;
                Vec3::new(x, y, 0.008)
            };
            for &p in particles {
                let c = to_display(p);
                push_ribbon_segment(
                    &mut stream_vertices,
                    Vec3::new(c.x - 0.008, c.y, 0.008),
                    Vec3::new(c.x + 0.008, c.y, 0.008),
                    [1.0, 1.0, 1.0, 0.9],
                );
                push_ribbon_segment(
                    &mut stream_vertices,
                    Vec3::new(c.x, c.y - 0.008, 0.008),
                    Vec3::new(c.x, c.y + 0.008, 0.008),
                    [1.0, 1.0, 1.0, 0.9],
                );
            }
            for line in streaklines {
                if line.len() < 2 {
                    continue;
                }
                let n_pts = line.len().min(200);
                for w in line[..n_pts].windows(2) {
                    let p0 = to_display(w[0]);
                    let p1 = to_display(w[1]);
                    push_segment(&mut stream_vertices, p0, p1, [0.35, 0.85, 1.0, 0.7]);
                }
            }
            let mut mesh_indices = Vec::with_capacity((nx - 1) * (ny - 1) * 6);
            let mut pick_tris = Vec::with_capacity((nx - 1) * (ny - 1) * 2);
            for iy in 0..(ny - 1) {
                for ix in 0..(nx - 1) {
                    let a = (iy * nx + ix) as u32;
                    let b = a + 1;
                    let c = a + nx as u32 + 1;
                    let d = a + nx as u32;
                    mesh_indices.extend_from_slice(&[a, b, c, a, c, d]);
                    pick_tris.push([a, b, c]);
                    pick_tris.push([a, c, d]);
                }
            }
            let snap = DisplaySnapshot {
                version,
                mesh_vertices,
                mesh_indices,
                wire_vertices: Vec::new(),
                grid_vertices: build_ground_grid_and_axes(aspect.max(1.5), -0.6),
                stream_vertices,
                slice_vertices: Vec::new(),
                slice_indices: Vec::new(),
                bbox_min: Vec3::new(0.0, -0.5, -0.05),
                bbox_max: Vec3::new(aspect, 0.5, 0.05),
                pick_positions,
                pick_cp,
                pick_tris,
                pick_quantity: PickQuantity::Scalar,
                wire_truncated: None,
            surface_truncated: None,
            };
            (
                snap,
                ScalarRange {
                    label: "|V| (lbm)".to_string(),
                    min_val: 0.0,
                    max_val: s_max,
                },
            )
        }
        LiveFieldSnapshot::WingCp {
            vertices,
            triangles,
            cp,
            wake_rings,
        } => {
            let mut cp_min = -1.5_f32;
            let mut cp_max = 1.0_f32;
            for &c in cp {
                let cf = c as f32;
                cp_min = cp_min.min(cf);
                cp_max = cp_max.max(cf);
            }
            let span_cp = (cp_max - cp_min).max(1e-4);
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);
            let mut mesh_vertices = Vec::with_capacity(vertices.len());
            let mut pick_positions = Vec::with_capacity(vertices.len());
            let mut pick_cp = Vec::with_capacity(vertices.len());
            for (i, v) in vertices.iter().enumerate() {
                let p = Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32);
                bmin = bmin.min(p);
                bmax = bmax.max(p);
                let c = *cp.get(i).unwrap_or(&0.0) as f32;
                let t = ((c - cp_min) / span_cp).clamp(0.0, 1.0);
                mesh_vertices.push(MeshVertex {
                    pos: p.to_array(),
                    normal: [0.0, 1.0, 0.0],
                    color: map_scalar(t, cmap),
                    uv: [p.x, p.y],
                    pbr: [0.0, 0.6, 0.0, 1.0],
                });
                pick_positions.push(p.to_array());
                pick_cp.push(c);
            }
            let mut mesh_indices = Vec::with_capacity(triangles.len() * 3);
            let mut pick_tris = Vec::with_capacity(triangles.len());
            for tri in triangles {
                let i0 = tri[0] as u32;
                let i1 = tri[1] as u32;
                let i2 = tri[2] as u32;
                mesh_indices.extend_from_slice(&[i0, i1, i2]);
                pick_tris.push([i0, i1, i2]);
            }
            let mut stream_vertices = Vec::new();
            for ring in wake_rings {
                for k in 0..4 {
                    let a = ring[k];
                    let b = ring[(k + 1) % 4];
                    let p0 = Vec3::new(a[0] as f32, a[1] as f32, a[2] as f32);
                    let p1 = Vec3::new(b[0] as f32, b[1] as f32, b[2] as f32);
                    push_segment(&mut stream_vertices, p0, p1, [0.35, 0.85, 1.0, 0.7]);
                }
            }
            if !bmin.is_finite() {
                bmin = Vec3::splat(-1.0);
                bmax = Vec3::splat(1.0);
            }
            let snap = DisplaySnapshot {
                version,
                mesh_vertices,
                mesh_indices,
                wire_vertices: Vec::new(),
                grid_vertices: build_ground_grid_and_axes(2.5, -0.5),
                stream_vertices,
                slice_vertices: Vec::new(),
                slice_indices: Vec::new(),
                bbox_min: bmin,
                bbox_max: bmax,
                pick_positions,
                pick_cp,
                pick_tris,
                pick_quantity: PickQuantity::PressureCoefficient,
                wire_truncated: None,
            surface_truncated: None,
            };
            (
                snap,
                ScalarRange {
                    label: "Cp".to_string(),
                    min_val: cp_min,
                    max_val: cp_max,
                },
            )
        }
        LiveFieldSnapshot::StructDisplaced {
            nodes,
            displaced_nodes,
            element_von_mises_pa,
            max_disp_m: _,
            max_vm_pa,
        } => {
            // Undeformed element length in real metres sets the drawn skin
            // radius, so a 1 m beam and a 20 mm beam both read correctly.
            let n_pts = nodes.len().min(displaced_nodes.len());
            let n_elem = n_pts.saturating_sub(1);
            let to_vec3 = |p: [f64; 3]| Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
            let (mean_len_m, total_len_m) = if n_elem > 0 {
                let mut total = 0.0_f32;
                for e in 0..n_elem {
                    total += (to_vec3(nodes[e + 1]) - to_vec3(nodes[e])).length();
                }
                let span = (to_vec3(nodes[n_elem]) - to_vec3(nodes[0])).length();
                (total / n_elem as f32, span)
            } else {
                (0.0, 0.0)
            };
            let half_w = display_skin_radius(mean_len_m, total_len_m);

            // Show a displaced node as node + exaggeration * (u_node - node).
            // The undeformed position stays at its true scale, so the beam
            // keeps its real length and the exaggeration is only visible in
            // the deflection.
            let shown = |i: usize| -> Vec3 {
                let base = to_vec3(nodes[i]);
                let d = to_vec3(displaced_nodes[i]) - base;
                base + d * exaggeration
            };
            let vm_max_mpa = ((*max_vm_pa as f32) / 1.0e6).max(1e-3);
            let mut mesh_vertices = Vec::new();
            let mut mesh_indices = Vec::new();
            let mut pick_positions = Vec::new();
            let mut pick_cp = Vec::new();
            let mut pick_tris = Vec::new();

            for e in 0..n_elem {
                let p0 = shown(e);
                let p1 = shown(e + 1);
                let vm_mpa = (*element_von_mises_pa.get(e).unwrap_or(&0.0) as f32) / 1.0e6;
                let col = map_scalar((vm_mpa / vm_max_mpa).clamp(0.0, 1.0), cmap);
                // The beam skin is a square tube. Each face gets its own four
                // vertices carrying that face's true normal, so the box reads
                // with crisp edges instead of being shaded through four 45
                // degree diagonal corner normals (which smeared a square
                // section into a lumpy tube). The normal is taken from the
                // displaced corners, so bending bends the shading with it.
                let corners = [
                    Vec3::new(0.0, -half_w, -half_w),
                    Vec3::new(0.0, half_w, -half_w),
                    Vec3::new(0.0, half_w, half_w),
                    Vec3::new(0.0, -half_w, half_w),
                ];
                let ring = |k: usize| -> Vec3 {
                    let station = if k < 4 { p0 } else { p1 };
                    station + corners[k % 4]
                };
                let faces = [
                    [0usize, 1, 5, 4],
                    [1, 2, 6, 5],
                    [2, 3, 7, 6],
                    [3, 0, 4, 7],
                ];
                for f in faces {
                    let v0 = ring(f[0]);
                    let v1 = ring(f[1]);
                    let v2 = ring(f[2]);
                    let v3 = ring(f[3]);
                    let face_normal = (v1 - v0).cross(v3 - v0).normalize_or(Vec3::Y).to_array();
                    let base = mesh_vertices.len() as u32;
                    for vp in [v0, v1, v2, v3] {
                        mesh_vertices.push(MeshVertex {
                            pos: vp.to_array(),
                            normal: face_normal,
                            color: col,
                            uv: [vp.x, vp.y],
                            pbr: [0.0, 0.6, 0.0, 1.0],
                        });
                        pick_positions.push(vp.to_array());
                        pick_cp.push(vm_mpa);
                    }
                    mesh_indices.extend_from_slice(&[
                        base,
                        base + 1,
                        base + 2,
                        base,
                        base + 2,
                        base + 3,
                    ]);
                    pick_tris.push([base, base + 1, base + 2]);
                    pick_tris.push([base, base + 2, base + 3]);
                }
            }
            let (bbox_min, bbox_max) = bbox_of(&mesh_vertices);
            let snap = DisplaySnapshot {
                version,
                mesh_vertices,
                mesh_indices,
                wire_vertices: Vec::new(),
                grid_vertices: build_ground_grid_and_axes((bbox_max - bbox_min).length().max(1.0) * 0.75, bbox_min.y - 0.05),
                stream_vertices: Vec::new(),
                slice_vertices: Vec::new(),
                slice_indices: Vec::new(),
                bbox_min,
                bbox_max,
                pick_positions,
                pick_cp,
                pick_tris,
                pick_quantity: PickQuantity::Scalar,
                wire_truncated: None,
            surface_truncated: None,
            };
            (
                snap,
                ScalarRange {
                    label: format!("von Mises (MPa), displacement x{exaggeration:.1}"),
                    min_val: 0.0,
                    max_val: vm_max_mpa,
                },
            )
        }
    }
}

/// Builds a 3D `DisplaySnapshot` from an arbitrary triangle mesh (CAD FeatureTree,
/// Assembly Mates, EMAG field, or Cluster slab domains) with wireframe edges,
/// ground grid, and CPU ray-cast picking support.
///
/// `scalars`, when given, must hold one value per position; a shorter or
/// longer array is ignored (with a note in the colour-bar label) rather than
/// mixed with the geometric fallback, so a value and a coordinate can never be
/// drawn on the same colour bar. Without scalars the height `y` is coloured and
/// the label says so.
pub fn build_triangle_mesh_snapshot(
    version: u64,
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
    scalars: Option<&[f64]>,
    label: &str,
    colormap: ColorMap,
) -> (DisplaySnapshot, ScalarRange) {
    let scalar_len_ok = scalars.map(|s| s.len() == positions.len()).unwrap_or(false);
    let used_scalars = if scalar_len_ok { scalars } else { None };
    let mut label = label.to_string();
    if scalars.is_some() && !scalar_len_ok && !positions.is_empty() {
        label.push_str(&format!(
            " (scalars ignored: {} values for {} points, colouring height instead)",
            scalars.map(|s| s.len()).unwrap_or(0),
            positions.len()
        ));
    }
    // Every triangle-mesh case here draws a generic scalar (stress,
    // temperature, field magnitude), never a pressure coefficient.
    let pick_quantity = PickQuantity::Scalar;
    if used_scalars.is_none() {
        label = format!("{label} (height y)");
    }

    // The single value source for both the colour and the pick readout.
    let value_at = |i: usize| -> f64 {
        match used_scalars {
            Some(arr) => arr[i],
            None => positions[i][1],
        }
    };

    let (min_s, max_s) = if positions.is_empty() {
        (0.0, 1.0)
    } else {
        let lo = (0..positions.len()).map(value_at).fold(f64::INFINITY, f64::min);
        let hi = (0..positions.len())
            .map(value_at)
            .fold(f64::NEG_INFINITY, f64::max);
        if (hi - lo).abs() < 1e-12 {
            (lo, lo + 1.0)
        } else {
            (lo, hi)
        }
    };

    let mut pick_positions = Vec::with_capacity(positions.len());
    let mut pick_cp = Vec::with_capacity(positions.len());
    for (i, p) in positions.iter().enumerate() {
        let v = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
        pick_positions.push(v.to_array());
        pick_cp.push(value_at(i) as f32);
    }
    let (bmin, bmax) = bbox_from_points(positions);

    // A real scalar field is a data surface and must be shown unlit. Geometry
    // with no field (a CAD body coloured by height) keeps the material shader
    // so it reads as a machined part rather than a flat decal.
    let material = if used_scalars.is_some() {
        [0.0_f32, 0.6, 0.0, 1.0]
    } else {
        [0.25_f32, 0.45, 0.0, 0.0]
    };
    let max_tris = triangles.len().min(MAX_DISPLAY_TRIS);
    let mut mesh_vertices = Vec::with_capacity(max_tris * 3);
    let mut mesh_indices = Vec::with_capacity(max_tris * 3);
    let mut wire_vertices = Vec::with_capacity(max_tris * 18);
    let mut pick_tris = Vec::with_capacity(max_tris);

    // Every edge is a six-vertex ribbon, so an un-capped wireframe on a
    // 200,000-triangle mesh would upload 3.6M vertices. The cap is applied here
    // and the shortfall is reported through `wire_truncated`.
    let wire_cap = max_tris.min(MAX_WIRE_TRIS);
    let mut wire_drawn = 0usize;
    for (ti, t) in triangles.iter().take(max_tris).enumerate() {
        let [i0, i1, i2] = *t;
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let p0 = Vec3::new(positions[i0][0] as f32, positions[i0][1] as f32, positions[i0][2] as f32);
        let p1 = Vec3::new(positions[i1][0] as f32, positions[i1][1] as f32, positions[i1][2] as f32);
        let p2 = Vec3::new(positions[i2][0] as f32, positions[i2][1] as f32, positions[i2][2] as f32);
        let n = (p1 - p0).cross(p2 - p0).normalize_or(Vec3::Y).to_array();
        let base = mesh_vertices.len() as u32;
        for &idx in &[i0, i1, i2] {
            let norm_t = ((value_at(idx) - min_s) / (max_s - min_s)) as f32;
            let p = Vec3::new(
                positions[idx][0] as f32,
                positions[idx][1] as f32,
                positions[idx][2] as f32,
            );
            mesh_vertices.push(MeshVertex {
                pos: p.to_array(),
                normal: n,
                color: map_scalar(norm_t, colormap),
                uv: [p.x + p.y, p.z],
                pbr: material,
            });
        }
        mesh_indices.extend_from_slice(&[base, base + 1, base + 2]);
        pick_tris.push([i0 as u32, i1 as u32, i2 as u32]);
        if ti < wire_cap {
            let wc = [0.15, 0.18, 0.22, 0.85];
            push_ribbon_segment(&mut wire_vertices, p0, p1, wc);
            push_ribbon_segment(&mut wire_vertices, p1, p2, wc);
            push_ribbon_segment(&mut wire_vertices, p2, p0, wc);
            wire_drawn += 1;
        }
    }

    let extent = (bmax - bmin).length().max(1.0);
    let wire_truncated = (wire_drawn < pick_tris.len()).then_some((wire_drawn, pick_tris.len()));
    // The mesh's own triangle count, before either display budget: the
    // wireframe note must not report a truncated surface as the total.
    let surface_truncated =
        (max_tris < triangles.len()).then_some((max_tris, triangles.len()));
    push_ground_receiver(&mut mesh_vertices, &mut mesh_indices, bmin, bmax);
    let snap = DisplaySnapshot {
        version,
        mesh_vertices,
        mesh_indices,
        wire_vertices,
        grid_vertices: build_ground_grid_and_axes(extent * 0.75, bmin.y - 0.05),
        stream_vertices: Vec::new(),
        slice_vertices: Vec::new(),
        slice_indices: Vec::new(),
        bbox_min: bmin,
        bbox_max: bmax,
        pick_positions,
        pick_cp,
        pick_tris,
        pick_quantity,
        wire_truncated,
        surface_truncated,
    };
    (
        snap,
        ScalarRange {
            label: label.to_string(),
            min_val: min_s as f32,
            max_val: max_s as f32,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn saved_cp(n: usize) -> Vec<(f64, f64)> {
        // Hand-made saved Cp in Selig order: steep suction at one
        // upper point, calm values elsewhere.
        let mut v: Vec<(f64, f64)> = (0..n).map(|i| (i as f64 / n as f64, -0.2)).collect();
        v[8] = (v[8].0, -1.2);
        v
    }

    #[test]
    fn saved_cp_shows_in_colours_and_pick_with_no_span_scaling() {
        let foil = Airfoil::naca4("0012", 20).unwrap();
        let cp = saved_cp(foil.points.len());
        assert_eq!(cp.len(), foil.points.len());
        let (snap, range) = build_display_snapshot(
            1,
            &foil,
            &cp,
            4.0,
            0.44,
            WingDisplay::new(2.0, 8, ColorMap::BlueWhiteRed),
        );
        assert!(snap.pick_tris.len() <= MAX_DISPLAY_TRIS);
        assert!(!snap.stream_vertices.is_empty());

        // Every span station holds the same saved value (no tip factor).
        let n_sec = foil.points.len();
        let le = (0..n_sec).min_by(|&a, &b| foil.points[a][0].total_cmp(&foil.points[b][0])).unwrap();
        let want = cp[8].1 as f32;
        for station in 0..=8usize {
            let idx = station * n_sec + 8;
            assert_eq!(snap.pick_cp[idx], want, "station {station} scaled the saved Cp");
            assert_eq!(
                snap.mesh_vertices[idx].color,
                scalar_colour(want, range.min_val, range.max_val, ColorMap::BlueWhiteRed)
            );
        }

        // A ray down onto that station picks the saved Cp.
        let hit = pick_mesh(&snap, Vec3::new(foil.points[8][0] as f32, 2.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let hit = hit.expect("ray must hit the wing");
        assert!((hit.value - want).abs() < 0.35, "picked {} want {}", hit.value, want);
        assert_eq!(hit.quantity, PickQuantity::PressureCoefficient);
        let ratio = hit.speed_ratio.expect("a Cp pick must give a speed ratio");
        assert!((ratio - (1.0 - hit.value).max(0.0).sqrt()).abs() < 1e-6, "{ratio}");
        let _ = le;
    }

    #[test]
    fn the_pick_box_covers_the_whole_display_mesh() {
        let foil = Airfoil::naca4("0012", 40).unwrap();
        let (snap, _) = build_display_snapshot(
            1,
            &foil,
            &[],
            0.0,
            0.0,
            WingDisplay::new(6.0, 8, ColorMap::Viridis),
        );
        for v in &snap.mesh_vertices {
            // The shadow-receiving ground is the one deliberate exception: it
            // must extend past the model to catch a sideways shadow, and it is
            // never picked (see `the_ground_receiver_...`).
            if v.pbr[3] == 0.0 && (v.normal[1] - 1.0).abs() < 1.0e-6 {
                continue;
            }
            let p = Vec3::from_array(v.pos);
            assert!(
                p.cmpge(snap.bbox_min).all() && p.cmple(snap.bbox_max).all(),
                "vertex {p:?} outside bbox {:?}..{:?}",
                snap.bbox_min,
                snap.bbox_max
            );
        }
        // A ray aimed at the tip station must not be culled by the AABB.
        let tip_z = 0.5 * 6.0 * 0.95;
        assert!(
            pick_mesh(&snap, Vec3::new(0.5, 2.0, tip_z), Vec3::new(0.0, -1.0, 0.0)).is_some(),
            "tip pick was rejected by the bounding box"
        );
    }

    #[test]
    fn a_single_point_profile_draws_without_indexing_past_the_array() {
        let frame = LiveFrame {
            step_index: 1,
            sim_time_s: 0.001,
            wall_time_ms: 0.1,
            fidelity_label: "test".to_string(),
            bc_log: Vec::new(),
            field: LiveFieldSnapshot::PoiseuilleProfile(vec![0.7]),
        };
        let (snap, range) = build_live_snapshot(1, &frame, ColorMap::Viridis, 1.0);
        assert_eq!(snap.mesh_vertices.len(), 2);
        assert!(snap.mesh_indices.is_empty());
        assert!(snap.pick_tris.is_empty());
        assert_eq!(range.max_val, 0.7);
    }

    #[test]
    fn structural_display_exaggerates_deflection_not_position() {
        let frame = LiveFrame {
            step_index: 1,
            sim_time_s: 0.001,
            wall_time_ms: 0.1,
            fidelity_label: "test".to_string(),
            bc_log: Vec::new(),
            field: LiveFieldSnapshot::StructDisplaced {
                nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                displaced_nodes: vec![[0.0, 0.0, 0.0], [1.0, -0.0016, 0.0]],
                element_von_mises_pa: vec![24.0e6],
                max_disp_m: 0.0016,
                max_vm_pa: 24.0e6,
            },
        };
        let (snap, range) = build_live_snapshot(1, &frame, ColorMap::Viridis, 1.0);
        assert_eq!(snap.pick_quantity, PickQuantity::Scalar);
        assert!(range.label.contains("x1.0"), "{}", range.label);
        let xs: Vec<f32> = snap.pick_positions.iter().map(|p| p[0]).collect();
        let x_max = xs.iter().cloned().fold(f32::MIN, f32::max);
        // The beam keeps its real 1 m length: only the deflection is scaled.
        assert!((x_max - 1.0).abs() < 0.1, "beam length drawn as {x_max}");
        let ys: Vec<f32> = snap.pick_positions.iter().map(|p| p[1]).collect();
        let y_min = ys.iter().cloned().fold(f32::MAX, f32::min);
        let expected = -0.0016_f32;
        let half_w = display_skin_radius(1.0, 1.0);
        assert!(
            (y_min - expected).abs() <= half_w + 1e-4,
            "deflection drawn at {y_min}, expected {expected} +/- the {} m skin radius",
            half_w
        );
    }

    #[test]
    fn skin_radius_stays_small_next_to_the_member() {
        // A two-element 1 m beam must not render as a barrel.
        assert!(display_skin_radius(0.5, 1.0) <= 0.06 + 1e-6);
        // A finely meshed member keeps a visible but thin skin.
        let fine = display_skin_radius(0.05, 1.0);
        assert!(fine > 0.0 && fine < 0.06, "{fine}");
        // A degenerate member still gets a non-zero radius.
        assert!(display_skin_radius(0.0, 0.0) >= MIN_BBOX_EXTENT);
    }

    #[test]
    fn a_short_scalar_array_is_refused_rather_than_mixed_with_coordinates() {
        let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 5.0, 0.0]];
        let triangles = vec![[0_usize, 1, 2]];
        let (_, range) = build_triangle_mesh_snapshot(
            1,
            &positions,
            &triangles,
            Some(&[7.0, 8.0]),
            "stress",
            ColorMap::Viridis,
        );
        assert!(range.label.contains("scalars ignored"), "{}", range.label);
        // Falls back to the geometric height only: no 7/8 values leak in.
        assert_eq!(range.min_val, 0.0);
        assert_eq!(range.max_val, 5.0);

        let (_, ok) = build_triangle_mesh_snapshot(
            1,
            &positions,
            &triangles,
            Some(&[7.0, 8.0, 9.0]),
            "stress",
            ColorMap::Viridis,
        );
        assert_eq!(ok.min_val, 7.0);
        assert_eq!(ok.max_val, 9.0);
        assert_eq!(ok.label, "stress");

        let (_, height) =
            build_triangle_mesh_snapshot(1, &positions, &triangles, None, "height", ColorMap::Viridis);
        assert!(height.label.contains("height y"), "{}", height.label);
    }

    #[test]
    fn mismatched_cp_count_maps_by_branch() {
        let foil = Airfoil::naca4("0012", 65).unwrap();
        // Coarse saved list: strong suction at x=0.05 only.
        let cp = vec![(1.0, 0.0), (0.05, -1.4), (0.0, -0.9), (0.05, 0.3), (1.0, 0.0)];
        let (snap, _) = build_display_snapshot(
            1,
            &foil,
            &cp,
            4.0,
            0.4,
            WingDisplay::new(2.0, 4, ColorMap::Turbo),
        );
        let n_sec = foil.points.len();
        let min_cp = snap.pick_cp[..n_sec].iter().copied().fold(f32::INFINITY, f32::min);
        assert_eq!(min_cp, -1.4);
        // Lower surface near x=0.05 must not take the upper suction value.
        let le = (0..n_sec).min_by(|&a, &b| foil.points[a][0].total_cmp(&foil.points[b][0])).unwrap();
        let lower_near = (le + 1..n_sec)
            .min_by(|&a, &b| (foil.points[a][0] - 0.05).abs().total_cmp(&(foil.points[b][0] - 0.05).abs()))
            .unwrap();
        assert_eq!(snap.pick_cp[lower_near], 0.3);
    }

    #[test]
    fn empty_cp_gives_zero_mesh() {
        let foil = Airfoil::naca4("0012", 20).unwrap();
        let (snap, _) = build_display_snapshot(
            1,
            &foil,
            &[],
            0.0,
            0.0,
            WingDisplay::new(2.0, 8, ColorMap::Viridis),
        );
        assert!(!snap.pick_tris.is_empty());
        assert!(snap.pick_cp.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn live_snapshot_and_colormaps_work() {
        let c0 = map_scalar(0.0, ColorMap::Viridis);
        let c1 = map_scalar(1.0, ColorMap::Turbo);
        assert!(c0[3] == 1.0 && c1[3] == 1.0);

        let frame = LiveFrame {
            step_index: 5,
            sim_time_s: 0.05,
            wall_time_ms: 0.5,
            fidelity_label: "test".to_string(),
            bc_log: Vec::new(),
            field: LiveFieldSnapshot::StructDisplaced {
                nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                displaced_nodes: vec![[0.0, 0.0, 0.0], [1.0, -0.0016, 0.0]],
                element_von_mises_pa: vec![24.0e6],
                max_disp_m: 0.0016,
                max_vm_pa: 24.0e6,
            },
        };
        let (snap, range) = build_live_snapshot(42, &frame, ColorMap::Viridis, 1.0);
        assert!(!snap.mesh_vertices.is_empty());
        assert!(!snap.grid_vertices.is_empty());
        assert!((range.max_val - 24.0).abs() < 1e-3);
    }

    fn flow_slice_frame(particles: Vec<[f64; 2]>, streaklines: Vec<Vec<[f64; 2]>>) -> LiveFrame {
        LiveFrame {
            step_index: 1,
            sim_time_s: 0.01,
            wall_time_ms: 0.5,
            fidelity_label: "test".to_string(),
            bc_log: Vec::new(),
            field: LiveFieldSnapshot::Flow2dSlice {
                nx: 12,
                ny: 8,
                ux: vec![0.05; 12 * 8],
                uy: vec![0.01; 12 * 8],
                q_crit: vec![0.0; 12 * 8],
                particles,
                streaklines,
            },
        }
    }

    #[test]
    fn live_flow_slice_renders_particles_and_streaklines() {
        let frame = flow_slice_frame(
            vec![[3.0, 4.0], [6.0, 2.0]],
            vec![vec![[2.0, 4.0], [3.0, 4.0], [4.0, 4.0]]],
        );
        let (snap, _) = build_live_snapshot(1, &frame, ColorMap::Viridis, 1.0);
        assert!(!snap.stream_vertices.is_empty());
        let bare = flow_slice_frame(Vec::new(), Vec::new());
        let (bare_snap, _) = build_live_snapshot(1, &bare, ColorMap::Viridis, 1.0);
        assert!(
            snap.stream_vertices.len() > bare_snap.stream_vertices.len(),
            "tracers must add segments: {} vs bare {}",
            snap.stream_vertices.len(),
            bare_snap.stream_vertices.len()
        );
    }

    #[test]
    fn live_flow_slice_particles_move_between_frames() {
        let a = flow_slice_frame(vec![[3.0, 4.0]], Vec::new());
        let b = flow_slice_frame(vec![[5.0, 4.0]], Vec::new());
        let (snap_a, _) = build_live_snapshot(1, &a, ColorMap::Viridis, 1.0);
        let (snap_b, _) = build_live_snapshot(1, &b, ColorMap::Viridis, 1.0);
        let pos_a: Vec<[f32; 3]> = snap_a.stream_vertices.iter().map(|v| v.pos).collect();
        let pos_b: Vec<[f32; 3]> = snap_b.stream_vertices.iter().map(|v| v.pos).collect();
        assert_ne!(pos_a, pos_b, "moved particles must move the rendered markers");
    }

    #[test]
    fn the_ground_receiver_sits_under_the_model_and_extends_past_it() {
        let lo = Vec3::new(-0.5, 0.0, -0.05);
        let hi = Vec3::new(0.5, 0.12, 0.05);
        let (glo, ghi) = ground_receiver_bounds(lo, hi);
        // Below the lowest point, so a shadow cannot z-fight the model.
        assert!(glo.y < lo.y, "ground at {} vs model bottom {}", glo.y, lo.y);
        assert!((glo.y - ghi.y).abs() < 1.0e-6, "the quad must be level");
        // Wider than the model footprint by GROUND_RECEIVER_MARGIN, so a shadow
        // cast sideways still has a surface under it.
        assert!(glo.x < lo.x - 0.4, "{glo:?}");
        assert!(ghi.x > hi.x + 0.4, "{ghi:?}");
        assert!(glo.z < lo.z, "{glo:?}");
        assert!(ghi.z > hi.z, "{ghi:?}");
        // Centred on the model, not on the world origin.
        assert!(((glo.x + ghi.x) * 0.5).abs() < 1.0e-6, "{glo:?} {ghi:?}");
        assert!(((glo.z + ghi.z) * 0.5).abs() < 1.0e-6, "{glo:?} {ghi:?}");

        // A model far from the origin keeps its own centre.
        let (flo, fhi) = ground_receiver_bounds(Vec3::new(9.0, 1.0, 4.0), Vec3::new(11.0, 2.0, 6.0));
        assert!(((flo.x + fhi.x) * 0.5 - 10.0).abs() < 1.0e-5, "{flo:?}");
        assert!(((flo.z + fhi.z) * 0.5 - 5.0).abs() < 1.0e-5, "{flo:?}");
    }

    #[test]
    fn the_ground_receiver_is_lit_geometry_and_does_not_grow_the_model_box() {
        let foil = Airfoil::naca4("0012", 20).unwrap();
        let cp = saved_cp(foil.points.len());
        let (snap, _) = build_display_snapshot(
            1,
            &foil,
            &cp,
            4.0,
            0.4,
            WingDisplay::new(2.0, 8, ColorMap::Viridis),
        );

        // Four receiver corners, drawn with the lit PBR path (pbr.w = 0) so the
        // shader's shadow lookup runs on them.
        let receiver: Vec<&MeshVertex> =
            snap.mesh_vertices.iter().filter(|v| v.pbr[3] == 0.0).collect();
        assert_eq!(receiver.len(), 4, "ground receiver must be exactly one quad");
        for v in &receiver {
            assert!((v.normal[1] - 1.0).abs() < 1.0e-6, "receiver must face up");
        }
        // It is not part of the model's own bounds, so the camera framing and the
        // data range are unchanged by it.
        assert!(
            snap.bbox_min.y > receiver[0].pos[1],
            "bounds grew down to the ground: bbox {:?} vs ground {}",
            snap.bbox_min,
            receiver[0].pos[1]
        );

        // Picking never reports a value on the ground.
        assert_eq!(snap.pick_positions.len(), snap.pick_cp.len());
        for p in &snap.pick_positions {
            assert!(p[1] > receiver[0].pos[1], "ground entered the pick set: {p:?}");
        }
    }

    #[test]
    fn a_wireframe_over_budget_says_how_much_it_dropped() {
        // A strip of triangles wide enough to blow the ribbon budget. Every edge
        // is a six-vertex ribbon, so the CAD path used to upload 18 vertices per
        // triangle with no cap at all.
        let cols = 200usize;
        let rows = 80usize;
        let mut positions = Vec::new();
        let mut triangles = Vec::new();
        for r in 0..=rows {
            for c in 0..=cols {
                if c == cols / 2 && r == 0 {
                    // Ring a hole so the strip stays a believable mesh.
                    positions.push([c as f64 * 0.01, 0.0, r as f64 * 0.01]);
                } else {
                    positions.push([c as f64 * 0.01, 0.0, r as f64 * 0.01]);
                }
            }
        }
        for r in 0..rows {
            for c in 0..cols {
                let a = r * (cols + 1) + c;
                let b = a + 1;
                let d = a + cols + 1;
                let e = d + 1;
                triangles.push([a, b, e]);
                triangles.push([a, e, d]);
            }
        }
        assert!(triangles.len() > MAX_WIRE_TRIS, "mesh too small");

        let (snap, _) =
            build_triangle_mesh_snapshot(1, &positions, &triangles, None, "strip", ColorMap::Viridis);
        let (drawn, total) = snap
            .wire_truncated
            .expect("an over-budget wireframe must report the shortfall");
        assert_eq!(drawn, MAX_WIRE_TRIS);
        assert_eq!(total, snap.pick_tris.len());
        // The buffers agree with the report: one ribbon triangle is 18 verts.
        assert_eq!(snap.wire_vertices.len(), drawn * 18);
        let note = snap.wireframe_note().unwrap();
        assert!(note.contains(&drawn.to_string()), "{note}");
        assert!(note.contains(&total.to_string()), "{note}");

        // A small mesh draws every edge and says nothing.
        let small_positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ];
        let small_tris = vec![[0usize, 1, 2], [0, 2, 3]];
        let (small, _) = build_triangle_mesh_snapshot(
            1,
            &small_positions,
            &small_tris,
            None,
            "quad",
            ColorMap::Viridis,
        );
        assert!(small.wire_truncated.is_none(), "{:?}", small.wire_truncated);
        assert!(small.wireframe_note().is_none());
        assert_eq!(small.wire_vertices.len() / 18, small.pick_tris.len());
    }

    #[test]
    fn the_cp_window_is_the_runs_own_range_not_a_fixed_one() {
        let foil = Airfoil::naca4("0012", 20).unwrap();
        // A field that lives entirely above the old fixed window: the old code
        // clamped all of it to one end of the ramp.
        let cp: Vec<(f64, f64)> = foil
            .points
            .iter()
            .enumerate()
            .map(|(i, p)| (p[0], 2.0 + 0.1 * i as f64))
            .collect();
        let (snap, range) = build_display_snapshot(
            1,
            &foil,
            &cp,
            0.0,
            0.0,
            WingDisplay::new(2.0, 4, ColorMap::Turbo),
        );
        // `naca4` returns one point per surface station plus a shared leading
        // edge, so the field maximum comes from the list length, not from 20.
        let want_max = 2.0 + 0.1 * (cp.len() - 1) as f64;
        assert!((range.min_val - 2.0).abs() < 1.0e-5, "min {}", range.min_val);
        assert!(
            (range.max_val as f64 - want_max).abs() < 1.0e-5,
            "max {} want {want_max}",
            range.max_val
        );
        assert_eq!(range.label, "Cp");
        // The extremes must land on the ends of the selected ramp.
        let lo = scalar_colour(range.min_val, range.min_val, range.max_val, ColorMap::Turbo);
        let hi = scalar_colour(range.max_val, range.min_val, range.max_val, ColorMap::Turbo);
        let first = snap.mesh_vertices[0].color;
        assert_eq!(first, lo);
        assert_ne!(lo, hi);
    }

    #[test]
    fn the_selected_colormap_changes_the_surface_colour() {
        let foil = Airfoil::naca4("0012", 20).unwrap();
        let cp = saved_cp(foil.points.len());
        let (viridis, r1) = build_display_snapshot(
            1,
            &foil,
            &cp,
            4.0,
            0.4,
            WingDisplay::new(2.0, 4, ColorMap::Viridis),
        );
        let (turbo, r2) = build_display_snapshot(
            1,
            &foil,
            &cp,
            4.0,
            0.4,
            WingDisplay::new(2.0, 4, ColorMap::Turbo),
        );
        assert_eq!(r1.min_val, r2.min_val);
        assert_eq!(r1.max_val, r2.max_val);
        assert_ne!(
            viridis.mesh_vertices[8].color, turbo.mesh_vertices[8].color,
            "the colour must follow the chosen colormap"
        );
    }

    #[test]
    fn a_missing_field_says_so_instead_of_inventing_a_scale() {
        let foil = Airfoil::naca4("0012", 20).unwrap();
        let (_, range) = build_display_snapshot(
            1,
            &foil,
            &[],
            0.0,
            0.0,
            WingDisplay::new(2.0, 4, ColorMap::BlueWhiteRed),
        );
        assert!(range.label.contains("no saved data"), "{}", range.label);
        assert!(range.min_val < range.max_val);
    }

    #[test]
    fn colour_bar_ticks_span_the_range_and_label_zero_when_it_is_inside() {
        let t = colour_bar_ticks(-1.2, 0.3, 5);
        assert!((t[0] + 1.2).abs() < 1.0e-6, "{t:?}");
        assert!((t.last().unwrap() - 0.3).abs() < 1.0e-6, "{t:?}");
        assert!(t.iter().any(|v| v.abs() < 1.0e-6), "zero must be labelled: {t:?}");
        let all_pos = colour_bar_ticks(0.0, 1.0, 5);
        assert_eq!(all_pos.len(), 5);
        assert!((all_pos[0] - 0.0).abs() < 1.0e-6);
        assert!((all_pos[4] - 1.0).abs() < 1.0e-6);
    }

    /// A truncated surface must say so with the mesh's real triangle count.
    ///
    /// The wireframe budget (`MAX_WIRE_TRIS`) is far smaller than the surface
    /// budget (`MAX_DISPLAY_TRIS`), so the wireframe note always fired first and
    /// reported the *already truncated* surface count as the total: a
    /// 300,000-triangle mesh read "of 200,000". With the wireframe switched off,
    /// a cut surface said nothing at all.
    /// Weld by position, then count unshared edges. The display mesh stores its
    /// tip caps with separate vertices so a flat face is not smooth-shaded into the
    /// surface, so the check has to be geometric, not by index.
    fn open_edges(snap: &DisplaySnapshot, skip_vertices_at_or_above: Option<u32>) -> usize {
        use std::collections::HashMap;
        let mut weld: HashMap<[u32; 3], u32> = HashMap::new();
        let mut ids = Vec::with_capacity(snap.mesh_vertices.len());
        for v in &snap.mesh_vertices {
            let key = [
                v.pos[0].to_bits(),
                v.pos[1].to_bits(),
                v.pos[2].to_bits(),
            ];
            let next = weld.len() as u32;
            ids.push(*weld.entry(key).or_insert(next));
        }
        let mut edges: HashMap<(u32, u32), usize> = HashMap::new();
        for tri in snap.mesh_indices.as_chunks::<3>().0 {
            if let Some(cut) = skip_vertices_at_or_above {
                if tri.iter().any(|&i| i >= cut) {
                    continue;
                }
            }
            for k in 0..3 {
                let (a, b) = (ids[tri[k] as usize], ids[tri[(k + 1) % 3] as usize]);
                if a == b {
                    continue;
                }
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        edges.values().filter(|&&count| count == 1).count()
    }

    /// The extruded section used to be an open shell: the spanwise strip stopped
    /// one panel short of the trailing edge and neither tip was capped, so looking
    /// down the span showed the back face of the far surface. A model that is not a
    /// closed body cannot be lit, shadowed or picked as one.
    #[test]
    fn the_display_wing_is_a_closed_body_not_an_open_shell() {
        let foil = Airfoil::naca4("0012", 65).unwrap();
        let (snap, _range) = build_display_snapshot(
            0,
            &foil,
            &[],
            4.0,
            0.5,
            WingDisplay::new(2.0, 16, ColorMap::Viridis),
        );
        // The ground receiver is appended last as four vertices; it is a quad, not
        // part of the wing, so it is excluded from the closed-body test.
        let ground_base = snap.mesh_vertices.len() as u32 - 4;
        assert_eq!(
            open_edges(&snap, Some(ground_base)),
            0,
            "the wing hull has open edges: it is a shell, not a body"
        );
        // Both tips must carry a cap: two centroid vertices with a +/-z normal.
        let caps: Vec<f32> = snap
            .mesh_vertices
            .iter()
            .filter(|v| v.normal == [0.0, 0.0, 1.0] || v.normal == [0.0, 0.0, -1.0])
            .map(|v| v.normal[2])
            .collect();
        assert!(caps.contains(&1.0), "the +z tip has no cap");
        assert!(caps.contains(&-1.0), "the -z tip has no cap");
        assert!(snap.surface_truncated.is_none(), "a 16-panel wing must fit the budget");
    }

    /// A cap wound the wrong way is invisible from outside and shades black inside
    /// the shadow pass, so the fan's winding is checked against the geometric
    /// normal of each triangle rather than trusted.
    #[test]
    fn the_tip_caps_face_outward() {
        let foil = Airfoil::naca4("2412", 41).unwrap();
        let (snap, _range) = build_display_snapshot(
            0,
            &foil,
            &[],
            2.0,
            0.3,
            WingDisplay::new(1.0, 8, ColorMap::Viridis),
        );
        // The ground receiver is appended last and reaches further in z than
        // either wing tip, so the tip z values come from the wing vertices only.
        let wing_top = snap.mesh_vertices.len() - 4;
        let z_tip = snap.mesh_vertices[..wing_top]
            .iter()
            .map(|v| v.pos[2])
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), z| {
                (lo.min(z), hi.max(z))
            });
        let (mut neg_z, mut pos_z) = (0usize, 0usize);
        for tri in snap.mesh_indices.as_chunks::<3>().0 {
            let p = |i: u32| Vec3::from_array(snap.mesh_vertices[i as usize].pos);
            let (a, b, c) = (p(tri[0]), p(tri[1]), p(tri[2]));
            let n = (b - a).cross(c - a);
            if n.length() < 1.0e-12 {
                continue;
            }
            // Only the cap triangles are flat in z, i.e. every vertex at one tip.
            let zs = [a.z, b.z, c.z];
            if zs.iter().all(|z| z == &z_tip.0) {
                assert!(n.z < 0.0, "a -z tip cap triangle faces inward");
                neg_z += 1;
            } else if zs.iter().all(|z| z == &z_tip.1) {
                assert!(n.z > 0.0, "a +z tip cap triangle faces inward");
                pos_z += 1;
            }
        }
        assert!(neg_z > 0 && pos_z > 0, "no cap triangles were found");
    }

    /// A section with no saved Cp is geometry, so it takes the lit material path;
    /// a section with saved Cp is a data surface and stays unlit so the contour
    /// keeps exactly the colour the bar maps to.
    #[test]
    fn a_wing_with_no_field_is_lit_and_a_contour_is_not() {
        let foil = Airfoil::naca4("0012", 21).unwrap();
        let (plain, _) = build_display_snapshot(
            0,
            &foil,
            &[],
            2.0,
            0.2,
            WingDisplay::new(1.0, 8, ColorMap::Viridis),
        );
        for v in &plain.mesh_vertices {
            assert_eq!(v.pbr[3], 0.0, "a wing with no field must be lit");
        }
        let cp = saved_cp(foil.points.len());
        let (contour, _) = build_display_snapshot(
            0,
            &foil,
            &cp,
            2.0,
            0.2,
            WingDisplay::new(1.0, 8, ColorMap::Viridis),
        );
        // The trailing four vertices are the ground receiver, which is always lit.
        let wing_top = contour.mesh_vertices.len() - 4;
        for v in &contour.mesh_vertices[..wing_top] {
            assert_eq!(v.pbr[3], 1.0, "a Cp contour must not be lit or weathered");
        }
    }

    #[test]
    fn a_truncated_surface_reports_the_mesh_total_not_the_truncated_total() {
        let mut tri = Vec::new();
        let mut pos = Vec::new();
        let n = MAX_DISPLAY_TRIS + 5_000;
        for i in 0..n {
            let base = pos.len() as u32;
            let x = (i % 100) as f64 * 0.01;
            let y = (i / 100) as f64 * 0.01;
            pos.push([x, y, 0.0]);
            pos.push([x + 0.005, y, 0.0]);
            pos.push([x, y + 0.005, 0.0]);
            tri.push([base as usize, base as usize + 1, base as usize + 2]);
        }
        let (snap, _range) =
            build_triangle_mesh_snapshot(0, &pos, &tri, None, "test", ColorMap::Viridis);
        let (drawn, total) = snap
            .surface_truncated
            .expect("a cut surface must report itself");
        assert_eq!(drawn, MAX_DISPLAY_TRIS, "the drawn count is the budget");
        assert_eq!(total, n, "the total must be the mesh's triangle count, not the cut one");
        let note = snap.surface_note().expect("a cut surface must produce a sentence");
        assert!(note.contains(&n.to_string()), "the note must name the real total: {note}");
        // And the wireframe note still reports its own budget separately.
        assert!(snap.wire_truncated.is_some());
        assert_eq!(snap.truncation_notes().len(), 2);

        // A mesh inside both budgets reports nothing.
        let small_pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let small_tri = vec![[0usize, 1, 2]];
        let (small, _) =
            build_triangle_mesh_snapshot(0, &small_pos, &small_tri, None, "small", ColorMap::Viridis);
        assert!(small.surface_truncated.is_none());
        assert!(small.truncation_notes().is_empty());
    }
}
