//! Phase P7.3: Assembly Mates, Interference Check, Sheet-Metal Unfold,
//! and 2D Orthographic Engineering Drawing Projection (SVG).

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartInstance {
    pub name: String,
    pub min_local: [f64; 3],
    pub max_local: [f64; 3],
    pub translation: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AssemblyMate {
    CoincidentX { fixed_part: usize, moving_part: usize, offset_m: f64 },
    ConcentricYZ { fixed_part: usize, moving_part: usize },
    DistanceZ { fixed_part: usize, moving_part: usize, dist_m: f64 },
}

impl AssemblyMate {
    /// The serialized `kind` spelling, for error text that names the mate
    /// the way the caller wrote it.
    pub fn kind_name(&self) -> &'static str {
        match self {
            AssemblyMate::CoincidentX { .. } => "coincident_x",
            AssemblyMate::ConcentricYZ { .. } => "concentric_yz",
            AssemblyMate::DistanceZ { .. } => "distance_z",
        }
    }

    fn part_indices(&self) -> (usize, usize) {
        match *self {
            AssemblyMate::CoincidentX { fixed_part, moving_part, .. }
            | AssemblyMate::ConcentricYZ { fixed_part, moving_part }
            | AssemblyMate::DistanceZ { fixed_part, moving_part, .. } => {
                (fixed_part, moving_part)
            }
        }
    }
}

/// A mate that cannot be applied, named precisely enough to fix it.
///
/// The old solver silently skipped a mate whose part index was out of
/// range (`if fixed_part < parts.len() && ...`), so a mate naming part 9
/// in a 2-part assembly did nothing and reported no interference — a
/// clean-looking result for an assembly that was never mated.
#[derive(Debug, Clone, PartialEq)]
pub enum MateError {
    PartOutOfRange {
        /// Position of the offending mate in the caller's list (0-based).
        mate_index: usize,
        mate_kind: &'static str,
        /// `"fixed_part"` or `"moving_part"`.
        field: &'static str,
        part_index: usize,
        part_count: usize,
    },
    NonFinite {
        mate_index: usize,
        mate_kind: &'static str,
        /// `"offset_m"` or `"dist_m"`.
        field: &'static str,
        value: f64,
    },
}

impl std::fmt::Display for MateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MateError::PartOutOfRange {
                mate_index,
                mate_kind,
                field,
                part_index,
                part_count,
            } => {
                if *part_count == 0 {
                    write!(
                        f,
                        "mate #{mate_index} ({mate_kind}) names {field} {part_index}, but the \
                         assembly has no parts; add the parts before mating them. \
                         No mates were applied"
                    )
                } else {
                    write!(
                        f,
                        "mate #{mate_index} ({mate_kind}) names {field} {part_index}, but the \
                         assembly has {part_count} part(s) (valid indices 0..={}); fix the \
                         index or add the missing part. No mates were applied",
                        part_count - 1
                    )
                }
            }
            MateError::NonFinite {
                mate_index,
                mate_kind,
                field,
                value,
            } => write!(
                f,
                "mate #{mate_index} ({mate_kind}) has {field} = {value}, which is not finite; \
                 give a real distance in metres. No mates were applied"
            ),
        }
    }
}

impl std::error::Error for MateError {}

/// One axis-aligned bounding-box (AABB) interference hit between two parts.
///
/// This is a bounding-box test, not a triangle-level material overlap: two
/// parts whose boxes overlap but whose surfaces do not can be reported here.
/// `overlap_volume_m3` is the volume of the intersection of the two boxes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterferencePair {
    pub part_a: String,
    pub part_b: String,
    pub overlap_volume_m3: f64,
}

/// Applies rigid assembly mates and detects AABB interference between parts.
///
/// `PartInstance` carries only a local bounding box, so interference is a
/// box-vs-box overlap test. It is a fast pre-screen, not a proof that the
/// machined surfaces actually clash.
///
/// Every mate is validated before any part moves: a mate naming a part
/// that does not exist, or carrying a non-finite distance, returns
/// [`MateError`] naming the mate, the field, the index and the part
/// count, and leaves `parts` untouched — never a half-mated assembly
/// reported as interference-free.
pub fn solve_mates_and_check_interference(
    parts: &mut [PartInstance],
    mates: &[AssemblyMate],
) -> Result<Vec<InterferencePair>, MateError> {
    for (mate_index, m) in mates.iter().enumerate() {
        let (fixed_part, moving_part) = m.part_indices();
        for (field, part_index) in [("fixed_part", fixed_part), ("moving_part", moving_part)] {
            if part_index >= parts.len() {
                return Err(MateError::PartOutOfRange {
                    mate_index,
                    mate_kind: m.kind_name(),
                    field,
                    part_index,
                    part_count: parts.len(),
                });
            }
        }
        let distance = match *m {
            AssemblyMate::CoincidentX { offset_m, .. } => Some(("offset_m", offset_m)),
            AssemblyMate::DistanceZ { dist_m, .. } => Some(("dist_m", dist_m)),
            AssemblyMate::ConcentricYZ { .. } => None,
        };
        if let Some((field, value)) = distance {
            if !value.is_finite() {
                return Err(MateError::NonFinite {
                    mate_index,
                    mate_kind: m.kind_name(),
                    field,
                    value,
                });
            }
        }
    }

    for m in mates {
        match *m {
            AssemblyMate::CoincidentX { fixed_part, moving_part, offset_m } => {
                let target_x = parts[fixed_part].translation[0] + parts[fixed_part].max_local[0] + offset_m;
                parts[moving_part].translation[0] = target_x - parts[moving_part].min_local[0];
            }
            AssemblyMate::ConcentricYZ { fixed_part, moving_part } => {
                let cy = parts[fixed_part].translation[1]
                    + 0.5 * (parts[fixed_part].min_local[1] + parts[fixed_part].max_local[1]);
                let cz = parts[fixed_part].translation[2]
                    + 0.5 * (parts[fixed_part].min_local[2] + parts[fixed_part].max_local[2]);
                let my = 0.5 * (parts[moving_part].min_local[1] + parts[moving_part].max_local[1]);
                let mz = 0.5 * (parts[moving_part].min_local[2] + parts[moving_part].max_local[2]);
                parts[moving_part].translation[1] = cy - my;
                parts[moving_part].translation[2] = cz - mz;
            }
            AssemblyMate::DistanceZ { fixed_part, moving_part, dist_m } => {
                parts[moving_part].translation[2] = parts[fixed_part].translation[2] + dist_m;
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
    Ok(overlaps)
}

/// Computes sheet-metal flat-pattern developed length using standard K-factor bend allowance:
/// `L_flat = leg1 + leg2 + (pi * angle_deg / 180) * (inner_radius + k_factor * thickness)`.
///
/// Every input is checked instead of adjusted. The old version silently
/// clamped the K-factor into `0.0..1.0`, so a K of `2.5` was scored as `1.0`
/// and returned a normal-looking flat length, and the callers clamped the bend
/// angle into `1..179` deg, so `--bend-angle 400` produced the number for a
/// 179 deg bend. A negative radius, a zero thickness or a negative leg had no
/// check at all: each one quietly changed the developed length.
pub fn sheet_metal_flat_length(
    leg1_m: f64,
    leg2_m: f64,
    inner_radius_m: f64,
    thickness_m: f64,
    bend_angle_deg: f64,
    k_factor: f64,
) -> Result<f64, crate::CadError> {
    // `range` is the human form of the allowed band; the numeric test keeps
    // the comparison honest without printing an `f64::MIN_POSITIVE` literal.
    let check = |name: &str,
                 v: f64,
                 range: &str,
                 ok: &dyn Fn(f64) -> bool,
                 why: &str|
     -> Result<(), crate::CadError> {
        if !v.is_finite() || !ok(v) {
            return Err(crate::CadError::InvalidBody(format!(
                "{name} must be finite and {range} ({why}); got {v}"
            )));
        }
        Ok(())
    };
    check(
        "leg1_m",
        leg1_m,
        ">= 0 m",
        &|v| v >= 0.0,
        "a leg cannot be negative",
    )?;
    check(
        "leg2_m",
        leg2_m,
        ">= 0 m",
        &|v| v >= 0.0,
        "a leg cannot be negative",
    )?;
    check(
        "inner_radius_m",
        inner_radius_m,
        ">= 0 m",
        &|v| v >= 0.0,
        "a bend radius cannot be negative",
    )?;
    check(
        "thickness_m",
        thickness_m,
        "> 0 m",
        &|v| v > 0.0,
        "sheet with no thickness has no neutral axis",
    )?;
    // A single bend is 0 < angle <= 180 deg. Past 180 the two legs overlap and
    // the K-factor formula no longer describes the developed length, so a hem
    // needs its own model rather than a larger number here.
    check(
        "bend_angle_deg",
        bend_angle_deg,
        "in (0, 180] deg",
        &|v| v > 0.0 && v <= 180.0,
        "one bend spans up to 180 deg; a hem past that is a different forming operation",
    )?;
    check(
        "k_factor",
        k_factor,
        "in [0, 1]",
        &|v| (0.0..=1.0).contains(&v),
        "the neutral axis lies between the inside (0) and the mid-surface (0.5), never outside the sheet",
    )?;
    let ba = (std::f64::consts::PI * bend_angle_deg / 180.0)
        * (inner_radius_m + k_factor * thickness_m);
    Ok(leg1_m + leg2_m + ba)
}

/// Horizontal gap (metres) between the front view and the top view on the drawing sheet.
pub const DRAWING_TOP_VIEW_SHIFT_M: f64 = 3.5;

/// Projects 3D mesh edges into a 2D Front (X-Y) & Top (X-Z) orthographic engineering drawing SVG.
///
/// The `viewBox` is computed from the projected geometry, so a part that is
/// larger or smaller than a millimetre-scale demo is drawn at the right size
/// instead of being clipped by a fixed sheet.
pub fn project_orthographic_svg(positions: &[[f64; 3]], triangles: &[[usize; 3]], title: &str) -> String {
    // Bounds of both views in drawing coordinates (sheet X right, sheet Y down).
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in positions {
        for (x, y) in [(p[0], -p[1]), (p[0] + DRAWING_TOP_VIEW_SHIFT_M, -p[2])] {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }
    // An empty mesh still yields a valid, if empty, sheet.
    if !(min_x.is_finite() && max_x.is_finite() && min_y.is_finite() && max_y.is_finite()) {
        min_x = -1.0;
        max_x = 1.0;
        min_y = -1.0;
        max_y = 1.0;
    }
    let extent_x = max_x - min_x;
    let extent_y = max_y - min_y;
    let raw_span = extent_x.max(extent_y);
    // A single projected point (or a part with no extent in either direction)
    // has no sheet to fit. The old `.max(1e-6)` produced a 1e-6 m viewBox: a
    // technically valid SVG that looks like a drawing of the part. Use a fixed
    // 1 m sheet instead and say so in the file.
    let no_extent = raw_span <= 0.0 || !raw_span.is_finite();
    if no_extent {
        min_x = -1.0;
        max_x = 1.0;
        min_y = -1.0;
        max_y = 1.0;
    }
    let span = if no_extent { 2.0 } else { raw_span };
    let pad = 0.02 * span;
    let (vb_x, vb_y) = (min_x - pad, min_y - pad);
    let (vb_w, vb_h) = ((max_x - min_x) + 2.0 * pad, (max_y - min_y) + 2.0 * pad);
    // Line weight is a fraction of the sheet, so it stays visible at every scale.
    let stroke_w = 0.004 * span;

    let mut svg = String::new();
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"800\" height=\"400\" viewBox=\"{vb_x:.4} {vb_y:.4} {vb_w:.4} {vb_h:.4}\">"
    );
    let _ = writeln!(svg, "<!-- Blackbird 2D Drawing: {title} -->");
    if no_extent {
        let _ = writeln!(
            svg,
            "<!-- the projected geometry has no extent in x or z; this sheet is a fixed \
             1 m square, not a drawing of the part -->"
        );
    }
    for t in triangles {
        for k in 0..3 {
            let a = positions[t[k]];
            let b = positions[t[(k + 1) % 3]];
            // Front view (X, -Y)
            let _ = writeln!(
                svg,
                "<line x1=\"{:.4}\" y1=\"{:.4}\" x2=\"{:.4}\" y2=\"{:.4}\" stroke=\"#1e293b\" stroke-width=\"{stroke_w:.4}\"/>",
                a[0], -a[1], b[0], -b[1]
            );
            // Top view shifted right by DRAWING_TOP_VIEW_SHIFT_M (X+shift, -Z)
            let _ = writeln!(
                svg,
                "<line x1=\"{:.4}\" y1=\"{:.4}\" x2=\"{:.4}\" y2=\"{:.4}\" stroke=\"#0f172a\" stroke-width=\"{stroke_w:.4}\"/>",
                a[0] + DRAWING_TOP_VIEW_SHIFT_M, -a[2], b[0] + DRAWING_TOP_VIEW_SHIFT_M, -b[2]
            );
        }
    }
    let _ = writeln!(svg, "</svg>");
    svg
}


/// Three-view orthographic drawing (front, top, side) of a whole
/// vehicle: every part's triangles projected, with overall dimensions
/// and a 1 m scale bar. Drawn coordinates are metres, so the top-view
/// span read from the SVG equals the report span (within the 4-decimal
/// rounding). `overall` is [length, span, height] in metres.
pub type DrawingPart = (String, Vec<[f64; 3]>, Vec<[usize; 3]>);

pub fn vehicle_orthographic_svg(
    parts: &[DrawingPart],
    length_m: f64,
    span_m: f64,
    height_m: f64,
) -> String {
    // Flatten into one position/triangle set with per-part offsets.
    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    for (_n, verts, tris) in parts {
        let base = positions.len();
        positions.extend_from_slice(verts);
        for tr in tris { triangles.push([base + tr[0], base + tr[1], base + tr[2]]); }
    }
    if positions.is_empty() || triangles.is_empty() {
        return "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"800\" height=\"400\" viewBox=\"-1 -1 2 2\"><!-- no geometry: empty vehicle drawing --></svg>\n".to_string();
    }
    // Bounds
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for v in &positions { for k in 0..3 { lo[k] = lo[k].min(v[k]); hi[k] = hi[k].max(v[k]); } }
    let size = [hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2]];
    let _ = size;
    // Layout: front (Y-Z) left, top (X-Y) middle-right, side (X-Z) below top? Keep one row tall:
    // front at x in [lo1,hi1], top shifted by span+pad, side shifted by span+length+2pad and down.
    let pad = 0.05 * size[1].max(size[0]).max(size[2]).max(1.0);
    let top_shift = size[1] + 2.0 * pad;
    let side_dy = size[2] + 2.0 * pad;
    let mut min_x = f64::INFINITY; let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY; let mut max_y = f64::NEG_INFINITY;
    let proj = |p: &[f64;3]| -> [(f64,f64);3] {
        [(-p[1], -p[2]), (p[0] + top_shift, -p[1]), (p[0] + top_shift, -p[2] + side_dy)]
    };
    for p in &positions {
        for (x,y) in proj(p) { min_x=min_x.min(x); max_x=max_x.max(x); min_y=min_y.min(y); max_y=max_y.max(y); }
    }
    let span_sheet = (max_x-min_x).max(max_y-min_y);
    let vb_pad = 0.02 * span_sheet;
    let (vb_x, vb_y, vb_w, vb_h) = (min_x-vb_pad, min_y-vb_pad, (max_x-min_x)+2.0*vb_pad, (max_y-min_y)+2.0*vb_pad);
    let stroke_w = 0.004 * span_sheet;
    let mut svg = String::new();
    use std::fmt::Write as _;
    let _ = writeln!(svg, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1000\" height=\"600\" viewBox=\"{vb_x:.4} {vb_y:.4} {vb_w:.4} {vb_h:.4}\">");
    let _ = writeln!(svg, "<!-- Blackbird vehicle drawing: front / top / side views, units metres. overall_length_m={length_m:.4} overall_span_m={span_m:.4} overall_height_m={height_m:.4} -->");
    // view frame labels (also machine-readable for tests)
    let _ = writeln!(svg, "<text id=\"view-front\" x=\"{:.4}\" y=\"{:.4}\">FRONT span {span_m:.4} m height {height_m:.4} m</text>", min_x, min_y);
    let _ = writeln!(svg, "<text id=\"view-top-span-m\" x=\"{:.4}\" y=\"{:.4}\">{span_m:.4}</text>", lo[0]+top_shift, min_y);
    let _ = writeln!(svg, "<text id=\"view-top\" x=\"{:.4}\" y=\"{:.4}\">TOP length {length_m:.4} m span {span_m:.4} m</text>", lo[0]+top_shift, min_y);
    let _ = writeln!(svg, "<text id=\"view-side\" x=\"{:.4}\" y=\"{:.4}\">SIDE length {length_m:.4} m height {height_m:.4} m</text>", lo[0]+top_shift, min_y+side_dy);
    for tr in &triangles {
        let pts = [positions[tr[0]], positions[tr[1]], positions[tr[2]]];
        let pr: Vec<(f64,f64)> = pts.iter().flat_map(&proj).collect();
        // front 0,1,2 ; top 3,4,5 ; side 6,7,8 in pr? flat_map gives per point 3 views interleaved.
        // Recompute per view explicitly:
        let views: [Vec<[f64;2]>; 3] = [
            pts.iter().map(|p| [-p[1], -p[2]]).collect(),
            pts.iter().map(|p| [p[0]+top_shift, -p[1]]).collect(),
            pts.iter().map(|p| [p[0]+top_shift, -p[2]+side_dy]).collect(),
        ];
        let colors = ["#1e293b", "#0f172a", "#334155"];
        for (vi, view) in views.iter().enumerate() {
            for k in 0..3 {
                let a = view[k]; let b = view[(k+1)%3];
                let _ = writeln!(svg, "<line x1=\"{:.4}\" y1=\"{:.4}\" x2=\"{:.4}\" y2=\"{:.4}\" stroke=\"{}\" stroke-width=\"{stroke_w:.4}\"/>", a[0], a[1], b[0], b[1], colors[vi]);
            }
        }
        let _ = pr;
    }
    // Scale bar: 1 m in top view, below the side view.
    let sb_y = max_y + vb_pad + 0.02*span_sheet;
    let sb_x = lo[0] + top_shift;
    let _ = writeln!(svg, "<line id=\"scale-bar-1m\" x1=\"{sb_x:.4}\" y1=\"{sb_y:.4}\" x2=\"{:.4}\" y2=\"{sb_y:.4}\" stroke=\"#dc2626\" stroke-width=\"{:.4}\"/>", sb_x+1.0, stroke_w*1.5);
    let _ = writeln!(svg, "<text id=\"scale-bar-label\" x=\"{sb_x:.4}\" y=\"{:.4}\">1 m</text>", sb_y - 0.01*span_sheet);
    // Dimension line for top-view span (along sheet Y at left of top view)
    let dim_x = lo[0] + top_shift - pad;
    let _ = writeln!(svg, "<line id=\"dim-top-span\" x1=\"{dim_x:.4}\" y1=\"{:.4}\" x2=\"{dim_x:.4}\" y2=\"{:.4}\" stroke=\"#2563eb\" stroke-width=\"{stroke_w:.4}\"/>", -hi[1], -lo[1]);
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
        )
        .expect("both parts exist");
        assert!(ov_gap.is_empty());

        // Coincident with -0.05 m interference -> detected
        let ov_hit = solve_mates_and_check_interference(
            &mut parts,
            &[AssemblyMate::CoincidentX { fixed_part: 0, moving_part: 1, offset_m: -0.05 }],
        )
        .expect("both parts exist");
        assert_eq!(ov_hit.len(), 1);
        assert!((ov_hit[0].overlap_volume_m3 - 0.0005).abs() < 1e-6);

        let flat = sheet_metal_flat_length(0.05, 0.05, 0.004, 0.002, 90.0, 0.4)
            .expect("a legal single bend");
        assert!((flat - (0.1 + 0.5 * std::f64::consts::PI * 0.0048)).abs() < 1e-9);

        let svg = project_orthographic_svg(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &[[0, 1, 2]], "rib");
        assert!(svg.contains("<svg") && svg.contains("<line"));
        assert!(svg.contains("#0f172a"), "top view must be drawn");
    }

    #[test]
    fn sheet_metal_every_input_is_checked_instead_of_clamped() {
        // The K-factor used to be clamped into 0..1, so a K of 2.5 silently
        // became 1.0 and the flat length looked normal.
        let err = sheet_metal_flat_length(0.1, 0.1, 0.004, 0.002, 90.0, 2.5)
            .expect_err("a K-factor outside the sheet is not a bend");
        assert!(err.to_string().contains("k_factor"), "{err}");

        // A hem past 180 deg is a different forming operation, not a bigger
        // number, and the callers used to clamp 400 deg to 179 deg.
        let err = sheet_metal_flat_length(0.1, 0.1, 0.004, 0.002, 400.0, 0.4)
            .expect_err("400 deg is not one bend");
        assert!(err.to_string().contains("bend_angle_deg"), "{err}");

        // Zero thickness has no neutral axis; a zero-length bend is not a bend.
        let err = sheet_metal_flat_length(0.1, 0.1, 0.004, 0.0, 90.0, 0.4)
            .expect_err("zero thickness");
        assert!(err.to_string().contains("thickness_m"), "{err}");
        let err = sheet_metal_flat_length(0.1, 0.1, 0.004, 0.002, 0.0, 0.4)
            .expect_err("zero angle");
        assert!(err.to_string().contains("bend_angle_deg"), "{err}");
        let err = sheet_metal_flat_length(-0.1, 0.1, 0.004, 0.002, 90.0, 0.4)
            .expect_err("negative leg");
        assert!(err.to_string().contains("leg1_m"), "{err}");
        let err = sheet_metal_flat_length(0.1, 0.1, -0.004, 0.002, 90.0, 0.4)
            .expect_err("negative radius");
        assert!(err.to_string().contains("inner_radius_m"), "{err}");

        // The formula itself is unchanged where the inputs are legal: the bend
        // allowance of a 90 deg bend at r=4 mm, t=2 mm, K=0.4 is 7.854 mm.
        let flat = sheet_metal_flat_length(0.1, 0.1, 0.004, 0.002, 90.0, 0.4)
            .expect("legal bend");
        assert!((flat - 0.207_539_822_4).abs() < 1e-9, "{flat}");
        // A straight run (no angle) is not asked for, but 180 deg is: a full
        // fold doubles the allowance, so the length must grow with the angle.
        let half = sheet_metal_flat_length(0.1, 0.1, 0.004, 0.002, 90.0, 0.4).expect("90");
        let full = sheet_metal_flat_length(0.1, 0.1, 0.004, 0.002, 180.0, 0.4).expect("180");
        assert!(full > half && (full - 0.2 - 2.0 * (half - 0.2)).abs() < 1e-9);
    }

    #[test]
    fn drawing_viewbox_covers_the_geometry_it_draws() {
        // A 40 m long part must not be clipped by a fixed sheet.
        let big = [[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        let svg = project_orthographic_svg(&big, &[[0, 1, 2]], "big");
        let viewbox = svg
            .split("viewBox=\"")
            .nth(1)
            .and_then(|s| s.split('"').next())
            .expect("viewBox attribute");
        let nums: Vec<f64> = viewbox
            .split_whitespace()
            .map(|t| t.parse::<f64>().expect("viewBox number"))
            .collect();
        assert_eq!(nums.len(), 4);
        let (x0, y0, w, h) = (nums[0], nums[1], nums[2], nums[3]);
        // The front view spans x 0..40 and the top view starts at x=3.5, so the
        // union spans 0..40; the box must cover it with room to spare.
        assert!(x0 <= 0.0, "x0 {x0} must start at or before 0");
        assert!(x0 + w >= 40.0, "box right edge {} must reach 40", x0 + w);
        assert!(y0 <= -2.0, "y0 {y0} must cover the tallest point");
        assert!(y0 + h >= 0.0, "box bottom {} must reach 0", y0 + h);
        assert!(w > 39.0 && h > 1.9, "box {w}x{h} must scale to the part");
    }

    #[test]
    fn empty_drawing_still_emits_a_valid_sheet() {
        let svg = project_orthographic_svg(&[], &[], "empty");
        assert!(svg.starts_with("<svg"));
        assert!(!svg.contains("inf"), "degenerate bounds must not leak into the sheet");
        assert!(!svg.contains("NaN"));
    }

    #[test]
    fn distance_z_mate_sets_the_named_gap() {
        // DistanceZ was the one mate variant with no test: CoincidentX
        // and ConcentricYZ are exercised by the interference test, this
        // one never ran. The moving part's Z must end up exactly
        // `dist_m` above the fixed part's Z (its own local Z is 0, so
        // the translation is the gap itself).
        let mut parts = vec![
            PartInstance { name: "plate".into(), min_local: [0.0, 0.0, 0.0], max_local: [1.0, 1.0, 0.05], translation: [0.0, 0.0, 0.3] },
            PartInstance { name: "spacer".into(), min_local: [0.0, 0.0, 0.0], max_local: [0.2, 0.2, 0.1], translation: [0.0, 0.0, 9.0] },
        ];
        let overlaps = solve_mates_and_check_interference(
            &mut parts,
            &[AssemblyMate::DistanceZ { fixed_part: 0, moving_part: 1, dist_m: 0.15 }],
        )
        .expect("both parts exist");
        assert!((parts[1].translation[2] - 0.45).abs() < 1e-12, "z = {}", parts[1].translation[2]);
        assert!(overlaps.is_empty(), "a 0.15 m gap must not interfere: {overlaps:?}");
        // And a negative gap stacks the parts into each other, which the
        // interference half must then report instead of hiding.
        let overlaps = solve_mates_and_check_interference(
            &mut parts,
            &[AssemblyMate::DistanceZ { fixed_part: 0, moving_part: 1, dist_m: -0.02 }],
        )
        .expect("both parts exist");
        assert_eq!(overlaps.len(), 1, "{overlaps:?}");
        assert_eq!(overlaps[0].part_b, "spacer");
    }

    fn two_parts() -> Vec<PartInstance> {
        vec![
            PartInstance { name: "spar".into(), min_local: [0.0; 3], max_local: [1.0, 0.2, 0.2], translation: [0.0; 3] },
            PartInstance { name: "rib".into(), min_local: [0.0; 3], max_local: [0.4, 0.1, 0.1], translation: [5.0, 5.0, 5.0] },
        ]
    }

    #[test]
    fn a_mate_naming_a_missing_part_fails_loudly_and_moves_nothing() {
        // The defect: `if fixed_part < parts.len() && ...` silently
        // skipped this mate and reported no interference, so an
        // assembly that was never mated looked clean. Both fields,
        // every variant, must error naming mate, field, index, count.
        for mate in [
            AssemblyMate::CoincidentX { fixed_part: 9, moving_part: 1, offset_m: 0.01 },
            AssemblyMate::CoincidentX { fixed_part: 0, moving_part: 9, offset_m: 0.01 },
            AssemblyMate::ConcentricYZ { fixed_part: 9, moving_part: 1 },
            AssemblyMate::ConcentricYZ { fixed_part: 0, moving_part: 9 },
            AssemblyMate::DistanceZ { fixed_part: 9, moving_part: 1, dist_m: 0.1 },
            AssemblyMate::DistanceZ { fixed_part: 0, moving_part: 9, dist_m: 0.1 },
        ] {
            let mut parts = two_parts();
            let before: Vec<[f64; 3]> = parts.iter().map(|p| p.translation).collect();
            let err = solve_mates_and_check_interference(&mut parts, std::slice::from_ref(&mate))
                .expect_err("part 9 does not exist in a 2-part assembly");
            let text = err.to_string();
            assert!(text.contains("mate #0"), "{text}");
            assert!(text.contains(mate.kind_name()), "{text}");
            assert!(text.contains('9'), "{text}");
            assert!(text.contains("2 part(s)"), "{text}");
            assert!(text.contains("0..=1"), "{text}");
            let field = if text.contains("fixed_part") { "fixed_part" } else { "moving_part" };
            assert!(
                matches!(err, MateError::PartOutOfRange { part_index: 9, part_count: 2, field: f, .. } if f == field),
                "{err:?}"
            );
            let after: Vec<[f64; 3]> = parts.iter().map(|p| p.translation).collect();
            assert_eq!(after, before, "a refused mate must not move any part");
        }
    }

    #[test]
    fn mate_index_boundary_is_len_minus_one_ok_len_refused() {
        // Index len-1 is the last real part and mates normally; index
        // len is the first missing one and is refused.
        let mut parts = two_parts();
        let overlaps = solve_mates_and_check_interference(
            &mut parts,
            &[AssemblyMate::DistanceZ { fixed_part: 0, moving_part: 1, dist_m: 0.15 }],
        )
        .expect("index 1 = len-1 exists");
        assert!(overlaps.is_empty());
        assert!((parts[1].translation[2] - 0.15).abs() < 1e-12);

        let mut parts = two_parts();
        let err = solve_mates_and_check_interference(
            &mut parts,
            &[AssemblyMate::DistanceZ { fixed_part: 0, moving_part: 2, dist_m: 0.15 }],
        )
        .expect_err("index 2 = len does not exist");
        assert!(err.to_string().contains("moving_part 2"), "{err}");

        // An empty assembly names the real problem, not a 0..=-1 range.
        let mut none: Vec<PartInstance> = Vec::new();
        let err = solve_mates_and_check_interference(
            &mut none,
            &[AssemblyMate::ConcentricYZ { fixed_part: 0, moving_part: 0 }],
        )
        .expect_err("no parts to mate");
        assert!(err.to_string().contains("no parts"), "{err}");
    }

    #[test]
    fn one_bad_mate_refuses_the_whole_list_before_any_part_moves() {
        // Validation runs over the whole list first: a good mate ahead
        // of a bad one must not leave a half-mated assembly behind.
        let mut parts = two_parts();
        let err = solve_mates_and_check_interference(
            &mut parts,
            &[
                AssemblyMate::DistanceZ { fixed_part: 0, moving_part: 1, dist_m: 0.15 },
                AssemblyMate::CoincidentX { fixed_part: 0, moving_part: 7, offset_m: 0.0 },
            ],
        )
        .expect_err("the second mate names a missing part");
        assert!(err.to_string().contains("mate #1"), "{err}");
        assert_eq!(parts[1].translation, [5.0, 5.0, 5.0], "the first mate must not have applied");
    }

    #[test]
    fn a_non_finite_mate_distance_is_refused_by_name() {
        // A NaN offset used to poison the moving part's translation,
        // after which every interference comparison was false and the
        // assembly reported clean.
        for mate in [
            AssemblyMate::CoincidentX { fixed_part: 0, moving_part: 1, offset_m: f64::NAN },
            AssemblyMate::DistanceZ { fixed_part: 0, moving_part: 1, dist_m: f64::INFINITY },
        ] {
            let mut parts = two_parts();
            let err = solve_mates_and_check_interference(&mut parts, &[mate])
                .expect_err("a non-finite distance is not a mate");
            assert!(matches!(err, MateError::NonFinite { .. }), "{err:?}");
            assert!(err.to_string().contains("not finite"), "{err}");
            assert_eq!(parts[1].translation, [5.0, 5.0, 5.0]);
        }
    }
}
