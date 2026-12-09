//! Display mesh builder (<= 200k tris), diverging Cp colormap, CPU RK2 streamlines,
//! mid-span velocity slice, and CPU ray-cast picking (AABB + Moller-Trumbore).
//!
//! The colours and picked Cp values come from saved run data only:
//! a list of `(x, cp)` pairs in Selig order (upper TE -> LE -> lower
//! TE). This module holds no solver logic. Streamlines and the
//! mid-span slice are display aids fed by the saved angle of attack
//! and lift coefficient; they are not saved data.

use blackbird_core::Airfoil;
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
    pub stream_vertices: Vec<RibbonVertex>,
    pub slice_vertices: Vec<MeshVertex>,
    pub slice_indices: Vec<u32>,
    pub bbox_min: Vec3,
    pub bbox_max: Vec3,
    pub pick_positions: Vec<[f32; 3]>,
    pub pick_cp: Vec<f32>,
    pub pick_tris: Vec<[u32; 3]>,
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

    DisplaySnapshot {
        version,
        mesh_vertices,
        mesh_indices,
        wire_vertices,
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
}
