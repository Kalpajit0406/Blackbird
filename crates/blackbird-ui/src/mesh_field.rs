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
pub const MAX_STREAMLINES: usize = 200;
pub const MAX_STREAMLINE_PTS: usize = 200;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RibbonVertex {
    pub pos: [f32; 3],
    pub tangent: [f32; 3],
    pub side: f32,
    pub color: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct PickHit {
    pub point: Vec3,
    pub cp: f32,
    pub speed: f32,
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

/// Blue-white-red diverging colormap for pressure coefficient Cp in `[-1.5, 1.0]`.
pub fn cp_to_rgb(cp: f32) -> [f32; 4] {
    let t = ((cp + 1.5) / 2.5).clamp(0.0, 1.0);
    if t < 0.5 {
        let k = t * 2.0;
        [0.12 + 0.88 * k, 0.28 + 0.72 * k, 0.92 + 0.08 * k, 1.0]
    } else {
        let k = (t - 0.5) * 2.0;
        [1.0, 1.0 - 0.75 * k, 1.0 - 0.82 * k, 1.0]
    }
}

/// Builds an extruded 3D finite-wing display mesh + streamlines + mid-span slice.
///
/// `cp` holds saved `(x, cp)` pairs in Selig order, matching the
/// airfoil points the run was solved on. The same saved Cp value is
/// shown at every span station (2D data extruded across the span).
/// `alpha_deg` and `cl` feed the display streamlines and slice
/// only; pass 0 when the run saved neither.
pub fn build_display_snapshot(
    version: u64,
    airfoil: &Airfoil,
    cp: &[(f64, f64)],
    alpha_deg: f64,
    cl: f64,
    span_m: f32,
    span_panels: usize,
) -> DisplaySnapshot {
    let pts = &airfoil.points;
    let n_sec = pts.len().min(200);
    let n_span = span_panels.clamp(4, 32);
    let half_b = 0.5 * span_m.max(0.2);

    let mut mesh_vertices = Vec::with_capacity(n_sec * (n_span + 1));
    let mut pick_positions = Vec::with_capacity(n_sec * (n_span + 1));
    let mut pick_cp = Vec::with_capacity(n_sec * (n_span + 1));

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
                color: cp_to_rgb(cp),
            });
            pick_positions.push([x, y, z]);
            pick_cp.push(cp);
        }
    }

    let mut mesh_indices = Vec::new();
    let mut pick_tris = Vec::new();
    for j in 0..n_span {
        for i in 0..(n_sec - 1) {
            if pick_tris.len() >= MAX_DISPLAY_TRIS {
                break;
            }
            let a = (j * n_sec + i) as u32;
            let b = (j * n_sec + i + 1) as u32;
            let c = ((j + 1) * n_sec + i + 1) as u32;
            let d = ((j + 1) * n_sec + i) as u32;
            mesh_indices.extend_from_slice(&[a, b, c, a, c, d]);
            pick_tris.push([a, b, c]);
            pick_tris.push([a, c, d]);
        }
    }

    // Wireframe edges as camera-facing quad ribbons (never LineList)
    let mut wire_vertices = Vec::new();
    for tri in pick_tris.iter().take(12_000) {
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
            let col = cp_to_rgb(1.0 - spd * spd);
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
            let mut col = cp_to_rgb(1.0 - spd * spd);
            col[3] = 0.35;
            slice_vertices.push(MeshVertex {
                pos: [x, y, -0.002],
                normal: [0.0, 0.0, 1.0],
                color: col,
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

    DisplaySnapshot {
        version,
        mesh_vertices,
        mesh_indices,
        wire_vertices,
        grid_vertices,
        stream_vertices,
        slice_vertices,
        slice_indices,
        bbox_min: Vec3::new(0.0, -0.15, -half_b),
        bbox_max: Vec3::new(1.0, 0.15, half_b),
        pick_positions,
        pick_cp,
        pick_tris,
    }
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
                let cp = w * snap.pick_cp[i0 as usize]
                    + u * snap.pick_cp[i1 as usize]
                    + v * snap.pick_cp[i2 as usize];
                let speed = (1.0 - cp).max(0.0).sqrt();
                best_hit = Some(PickHit {
                    point: ray_origin + ray_dir * t,
                    cp,
                    speed,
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
) -> (DisplaySnapshot, ScalarRange) {
    match &frame.field {
        LiveFieldSnapshot::PoiseuilleProfile(profile) => {
            let ny = profile.len().max(2);
            let u_max = profile.iter().copied().fold(1e-9_f64, f64::max) as f32;
            let mut mesh_vertices = Vec::with_capacity(ny * 2);
            let mut pick_positions = Vec::with_capacity(ny * 2);
            let mut pick_cp = Vec::with_capacity(ny * 2);
            for (iy, &u_val) in profile.iter().enumerate() {
                let y = iy as f32 / (ny - 1) as f32;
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
                    });
                    pick_positions.push(pos);
                    pick_cp.push(u_f);
                }
            }
            let mut mesh_indices = Vec::new();
            let mut pick_tris = Vec::new();
            for iy in 0..(ny - 1) {
                let a = (iy * 2) as u32;
                let b = a + 1;
                let c = a + 3;
                let d = a + 2;
                mesh_indices.extend_from_slice(&[a, b, c, a, c, d]);
                pick_tris.push([a, b, c]);
                pick_tris.push([a, c, d]);
            }
            let snap = DisplaySnapshot {
                version,
                mesh_vertices,
                mesh_indices,
                wire_vertices: Vec::new(),
                grid_vertices: build_ground_grid_and_axes(1.0, -0.6),
                stream_vertices: Vec::new(),
                slice_vertices: Vec::new(),
                slice_indices: Vec::new(),
                bbox_min: Vec3::new(-0.1, -0.55, -0.3),
                bbox_max: Vec3::new(0.45, 0.55, 0.3),
                pick_positions,
                pick_cp,
                pick_tris,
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
            nodes: _,
            displaced_nodes,
            element_von_mises_pa,
            max_disp_m: _,
            max_vm_pa,
        } => {
            let vm_max_mpa = ((*max_vm_pa as f32) / 1.0e6).max(1e-3);
            let half_w = 0.035_f32;
            let mut mesh_vertices = Vec::new();
            let mut mesh_indices = Vec::new();
            let mut pick_positions = Vec::new();
            let mut pick_cp = Vec::new();
            let mut pick_tris = Vec::new();
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);

            for e in 0..displaced_nodes.len().saturating_sub(1) {
                let p0 = Vec3::new(
                    displaced_nodes[e][0] as f32,
                    displaced_nodes[e][1] as f32 * 25.0,
                    displaced_nodes[e][2] as f32,
                );
                let p1 = Vec3::new(
                    displaced_nodes[e + 1][0] as f32,
                    displaced_nodes[e + 1][1] as f32 * 25.0,
                    displaced_nodes[e + 1][2] as f32,
                );
                let vm_mpa = (*element_von_mises_pa.get(e).unwrap_or(&0.0) as f32) / 1.0e6;
                let col = map_scalar((vm_mpa / vm_max_mpa).clamp(0.0, 1.0), cmap);
                let base = mesh_vertices.len() as u32;
                let offsets = [
                    Vec3::new(0.0, -half_w, -half_w),
                    Vec3::new(0.0, half_w, -half_w),
                    Vec3::new(0.0, half_w, half_w),
                    Vec3::new(0.0, -half_w, half_w),
                ];
                for p in [p0, p1] {
                    for off in offsets {
                        let vp = p + off;
                        bmin = bmin.min(vp);
                        bmax = bmax.max(vp);
                        mesh_vertices.push(MeshVertex {
                            pos: vp.to_array(),
                            normal: off.normalize().to_array(),
                            color: col,
                        });
                        pick_positions.push(vp.to_array());
                        pick_cp.push(vm_mpa);
                    }
                }
                let faces = [
                    [0, 1, 5, 4],
                    [1, 2, 6, 5],
                    [2, 3, 7, 6],
                    [3, 0, 4, 7],
                ];
                for f in faces {
                    let a = base + f[0];
                    let b = base + f[1];
                    let c = base + f[2];
                    let d = base + f[3];
                    mesh_indices.extend_from_slice(&[a, b, c, a, c, d]);
                    pick_tris.push([a, b, c]);
                    pick_tris.push([a, c, d]);
                }
            }
            if !bmin.is_finite() {
                bmin = Vec3::ZERO;
                bmax = Vec3::ONE;
            }
            let snap = DisplaySnapshot {
                version,
                mesh_vertices,
                mesh_indices,
                wire_vertices: Vec::new(),
                grid_vertices: build_ground_grid_and_axes(1.5, -0.3),
                stream_vertices: Vec::new(),
                slice_vertices: Vec::new(),
                slice_indices: Vec::new(),
                bbox_min: bmin,
                bbox_max: bmax,
                pick_positions,
                pick_cp,
                pick_tris,
            };
            (
                snap,
                ScalarRange {
                    label: "Stress (MPa, 25x disp)".to_string(),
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
pub fn build_triangle_mesh_snapshot(
    version: u64,
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
    scalars: Option<&[f64]>,
    label: &str,
    colormap: ColorMap,
) -> (DisplaySnapshot, ScalarRange) {
    let mut bmin = Vec3::splat(f32::MAX);
    let mut bmax = Vec3::splat(f32::MIN);
    let mut pick_positions = Vec::with_capacity(positions.len());
    let mut pick_cp = Vec::with_capacity(positions.len());

    let (min_s, max_s) = if let Some(sc) = scalars {
        let lo = sc.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if (hi - lo).abs() < 1e-12 { (lo, lo + 1.0) } else { (lo, hi) }
    } else {
        let lo = positions.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        let hi = positions.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
        if (hi - lo).abs() < 1e-12 { (lo, lo + 1.0) } else { (lo, hi) }
    };

    for (i, p) in positions.iter().enumerate() {
        let v = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
        bmin = bmin.min(v);
        bmax = bmax.max(v);
        pick_positions.push(v.to_array());
        let s = scalars.and_then(|arr| arr.get(i).copied()).unwrap_or(p[1]);
        pick_cp.push(s as f32);
    }
    if positions.is_empty() {
        bmin = Vec3::ZERO;
        bmax = Vec3::ONE;
    }

    let max_tris = triangles.len().min(MAX_DISPLAY_TRIS);
    let mut mesh_vertices = Vec::with_capacity(max_tris * 3);
    let mut mesh_indices = Vec::with_capacity(max_tris * 3);
    let mut wire_vertices = Vec::with_capacity(max_tris * 18);
    let mut pick_tris = Vec::with_capacity(max_tris);

    for t in triangles.iter().take(max_tris) {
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
            let s = scalars.and_then(|arr| arr.get(idx).copied()).unwrap_or(positions[idx][1]);
            let norm_t = ((s - min_s) / (max_s - min_s)) as f32;
            let p = Vec3::new(positions[idx][0] as f32, positions[idx][1] as f32, positions[idx][2] as f32);
            mesh_vertices.push(MeshVertex {
                pos: p.to_array(),
                normal: n,
                color: map_scalar(norm_t, colormap),
            });
        }
        mesh_indices.extend_from_slice(&[base, base + 1, base + 2]);
        pick_tris.push([i0 as u32, i1 as u32, i2 as u32]);
        let wc = [0.15, 0.18, 0.22, 0.85];
        push_ribbon_segment(&mut wire_vertices, p0, p1, wc);
        push_ribbon_segment(&mut wire_vertices, p1, p2, wc);
        push_ribbon_segment(&mut wire_vertices, p2, p0, wc);
    }

    let extent = (bmax - bmin).length().max(1.0);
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
        let snap = build_display_snapshot(1, &foil, &cp, 4.0, 0.44, 2.0, 8);
        assert!(snap.pick_tris.len() <= MAX_DISPLAY_TRIS);
        assert!(!snap.stream_vertices.is_empty());

        // Every span station holds the same saved value (no tip factor).
        let n_sec = foil.points.len();
        let le = (0..n_sec).min_by(|&a, &b| foil.points[a][0].total_cmp(&foil.points[b][0])).unwrap();
        let want = cp[8].1 as f32;
        for station in 0..=8usize {
            let idx = station * n_sec + 8;
            assert_eq!(snap.pick_cp[idx], want, "station {station} scaled the saved Cp");
            assert_eq!(snap.mesh_vertices[idx].color, cp_to_rgb(want));
        }

        // A ray down onto that station picks the saved Cp.
        let hit = pick_mesh(&snap, Vec3::new(foil.points[8][0] as f32, 2.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let hit = hit.expect("ray must hit the wing");
        assert!((hit.cp - want).abs() < 0.35, "picked {} want {}", hit.cp, want);
        let _ = le;
    }

    #[test]
    fn mismatched_cp_count_maps_by_branch() {
        let foil = Airfoil::naca4("0012", 65).unwrap();
        // Coarse saved list: strong suction at x=0.05 only.
        let cp = vec![(1.0, 0.0), (0.05, -1.4), (0.0, -0.9), (0.05, 0.3), (1.0, 0.0)];
        let snap = build_display_snapshot(1, &foil, &cp, 4.0, 0.4, 2.0, 4);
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
        let snap = build_display_snapshot(1, &foil, &[], 0.0, 0.0, 2.0, 8);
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
        let (snap, range) = build_live_snapshot(42, &frame, ColorMap::Viridis);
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
        let (snap, _) = build_live_snapshot(1, &frame, ColorMap::Viridis);
        assert!(!snap.stream_vertices.is_empty());
        let bare = flow_slice_frame(Vec::new(), Vec::new());
        let (bare_snap, _) = build_live_snapshot(1, &bare, ColorMap::Viridis);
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
        let (snap_a, _) = build_live_snapshot(1, &a, ColorMap::Viridis);
        let (snap_b, _) = build_live_snapshot(1, &b, ColorMap::Viridis);
        let pos_a: Vec<[f32; 3]> = snap_a.stream_vertices.iter().map(|v| v.pos).collect();
        let pos_b: Vec<[f32; 3]> = snap_b.stream_vertices.iter().map(|v| v.pos).collect();
        assert_ne!(pos_a, pos_b, "moved particles must move the rendered markers");
    }
}
