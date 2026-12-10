//! Phase P7.3: Assembly Mates, Interference Check, Sheet-Metal Unfold,
//! and 2D Orthographic Engineering Drawing Projection (SVG).

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartInstance {
    pub name: String,
    pub min_local: [f64; 3],
    pub max_local: [f64; 3],
    pub translation: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AssemblyMate {
    CoincidentX { fixed_part: usize, moving_part: usize, offset_m: f64 },
    ConcentricYZ { fixed_part: usize, moving_part: usize },
    DistanceZ { fixed_part: usize, moving_part: usize, dist_m: f64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterferencePair {
    pub part_a: String,
    pub part_b: String,
    pub overlap_volume_m3: f64,
}

/// Applies rigid assembly mates and detects AABB interference between parts.
pub fn solve_mates_and_check_interference(
    parts: &mut [PartInstance],
    mates: &[AssemblyMate],
) -> Vec<InterferencePair> {
    for m in mates {
        match *m {
            AssemblyMate::CoincidentX { fixed_part, moving_part, offset_m } => {
                if fixed_part < parts.len() && moving_part < parts.len() {
                    let target_x = parts[fixed_part].translation[0] + parts[fixed_part].max_local[0] + offset_m;
                    parts[moving_part].translation[0] = target_x - parts[moving_part].min_local[0];
                }
            }
            AssemblyMate::ConcentricYZ { fixed_part, moving_part } => {
                if fixed_part < parts.len() && moving_part < parts.len() {
                    let cy = parts[fixed_part].translation[1]
                        + 0.5 * (parts[fixed_part].min_local[1] + parts[fixed_part].max_local[1]);
                    let cz = parts[fixed_part].translation[2]
                        + 0.5 * (parts[fixed_part].min_local[2] + parts[fixed_part].max_local[2]);
                    let my = 0.5 * (parts[moving_part].min_local[1] + parts[moving_part].max_local[1]);
                    let mz = 0.5 * (parts[moving_part].min_local[2] + parts[moving_part].max_local[2]);
                    parts[moving_part].translation[1] = cy - my;
                    parts[moving_part].translation[2] = cz - mz;
                }
            }
            AssemblyMate::DistanceZ { fixed_part, moving_part, dist_m } => {
                if fixed_part < parts.len() && moving_part < parts.len() {
                    parts[moving_part].translation[2] = parts[fixed_part].translation[2] + dist_m;
                }
            }
        }
    }

    let mut overlaps = Vec::new();
    for i in 0..parts.len() {
        for j in (i + 1)..parts.len() {
            let mut ov = 1.0_f64;
            for ax in 0..3 {
                let a0 = parts[i].min_local[ax] + parts[i].translation[ax];
                let a1 = parts[i].max_local[ax] + parts[i].translation[ax];
                let b0 = parts[j].min_local[ax] + parts[j].translation[ax];
                let b1 = parts[j].max_local[ax] + parts[j].translation[ax];
                let inter = (a1.min(b1) - a0.max(b0)).max(0.0);
                ov *= inter;
            }
            if ov > 1e-12 {
                overlaps.push(InterferencePair {
                    part_a: parts[i].name.clone(),
                    part_b: parts[j].name.clone(),
                    overlap_volume_m3: ov,
                });
            }
        }
    }
    overlaps
}

/// Computes sheet-metal flat-pattern developed length using standard K-factor bend allowance:
/// `L_flat = leg1 + leg2 + (pi * angle_deg / 180) * (inner_radius + k_factor * thickness)`.
pub fn sheet_metal_flat_length(
    leg1_m: f64,
    leg2_m: f64,
    inner_radius_m: f64,
    thickness_m: f64,
    bend_angle_deg: f64,
    k_factor: f64,
) -> f64 {
    let ba = (std::f64::consts::PI * bend_angle_deg / 180.0)
        * (inner_radius_m + k_factor.clamp(0.0, 1.0) * thickness_m);
    leg1_m + leg2_m + ba
}

/// Projects 3D mesh edges into a 2D Front (X-Y) & Top (X-Z) orthographic engineering drawing SVG.
pub fn project_orthographic_svg(positions: &[[f64; 3]], triangles: &[[usize; 3]], title: &str) -> String {
    let mut svg = String::new();
    let _ = writeln!(svg, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"800\" height=\"400\" viewBox=\"-2 -2 8 4\">");
    let _ = writeln!(svg, "<!-- Blackbird 2D Drawing: {title} -->");
    for t in triangles {
        for k in 0..3 {
            let a = positions[t[k]];
            let b = positions[t[(k + 1) % 3]];
            // Front view (X, -Y)
            let _ = writeln!(
                svg,
                "<line x1=\"{:.4}\" y1=\"{:.4}\" x2=\"{:.4}\" y2=\"{:.4}\" stroke=\"#1e293b\" stroke-width=\"0.01\"/>",
                a[0], -a[1], b[0], -b[1]
            );
            // Top view shifted +3.5 in X (X+3.5, -Z)
            let _ = writeln!(
                svg,
                "<line x1=\"{:.4}\" y1=\"{:.4}\" x2=\"{:.4}\" y2=\"{:.4}\" stroke=\"#0f172a\" stroke-width=\"0.01\"/>",
                a[0] + 3.5, -a[2], b[0] + 3.5, -b[2]
            );
        }
    }
    let _ = writeln!(svg, "</svg>");
    svg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mates_interference_sheet_metal_and_drawing_work() {
        let mut parts = vec![
            PartInstance { name: "spar".into(), min_local: [0.0, 0.0, 0.0], max_local: [1.0, 0.2, 0.2], translation: [0.0, 0.0, 0.0] },
            PartInstance { name: "rib".into(), min_local: [0.0, 0.0, 0.0], max_local: [0.4, 0.1, 0.1], translation: [5.0, 5.0, 5.0] },
        ];
        // Coincident with 0.01 m gap -> zero interference
        let ov_gap = solve_mates_and_check_interference(
            &mut parts,
            &[
                AssemblyMate::CoincidentX { fixed_part: 0, moving_part: 1, offset_m: 0.01 },
                AssemblyMate::ConcentricYZ { fixed_part: 0, moving_part: 1 },
            ],
        );
        assert!(ov_gap.is_empty());

        // Coincident with -0.05 m interference -> detected
        let ov_hit = solve_mates_and_check_interference(
            &mut parts,
            &[AssemblyMate::CoincidentX { fixed_part: 0, moving_part: 1, offset_m: -0.05 }],
        );
        assert_eq!(ov_hit.len(), 1);
        assert!((ov_hit[0].overlap_volume_m3 - 0.0005).abs() < 1e-6);

        let flat = sheet_metal_flat_length(0.05, 0.05, 0.004, 0.002, 90.0, 0.4);
        assert!((flat - (0.1 + 0.5 * std::f64::consts::PI * 0.0048)).abs() < 1e-9);

        let svg = project_orthographic_svg(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &[[0, 1, 2]], "rib");
        assert!(svg.contains("<svg") && svg.contains("<line"));
    }
}
