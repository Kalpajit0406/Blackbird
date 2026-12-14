//! Continuous collision detection (step R8): swept time-of-impact
//! queries by conservative advancement, so a fast body cannot
//! tunnel through a thin obstacle inside one substep.
//!
//! Implemented clean-room from the published literature:
//! conservative advancement as described by Mirtich (1996) and in
//! van den Bergen's collision-detection texts — repeatedly advance
//! by the current separation divided by the sweep speed, which can
//! never overshoot contact because a signed-distance function is
//! 1-Lipschitz (the separation can shrink by at most the distance
//! travelled). The separation oracle is the R2 narrowphase signed
//! distance for shape pairs, and the exact closest-triangle
//! distance for sphere-vs-mesh. No engine source was consulted.
//!
//! Conventions and honest limits:
//!
//! - `sweep_shape` is the translational sweep (orientation held,
//!   target held). `sweep_shape_motion` (cycle 7) sweeps the full
//!   rigid motion of both shapes — relative translation plus both
//!   rotations — by the same conservative advancement, with the
//!   step bound generalised: the separation can shrink by at most
//!   the relative centre travel plus each shape's angular travel
//!   times its bounding radius, so advancing the measured
//!   separation over that bound still cannot overshoot contact.
//!   The evolution uses it for dynamic-vs-dynamic and
//!   dynamic-vs-non-dynamic pairs, and re-sweeps the remainder of
//!   the substep after each hit (bounded hits per substep, labelled
//!   when the bound truncates).
//! - Sphere-vs-terrain/mesh sweeps stay translational (a sphere's
//!   rotation does not change its shape). Box/capsule sweeps
//!   against terrain/meshes (cycle 9, `sweep_shape_mesh` /
//!   `sweep_shape_terrain`) sweep the full rigid motion by the
//!   same conservative advancement over an exact feature-pair
//!   separation oracle against the candidate triangles (box:
//!   corner/triangle-vertex/edge-edge pairs plus segment
//!   intersection tests; capsule: core segment against triangle
//!   features, minus radius), capped at the bounding radius as a
//!   lower bound when the nearest triangle is farther than that.
//!   Convex-hull sweeps and raycast queries remain design-only.
//!   A collider triangle in separating/sliding contact is
//!   excluded from the oracle (cycle 10), so motion out of an
//!   existing contact sweeps toward the obstacle ahead; a body
//!   pair already touching at fraction 0 is left to the manifold
//!   solve. The oracle's branch-and-bound prune and signed-path
//!   shortcut are exact (identical hit, measured ~5-9x cheaper
//!   on dense grids).
//! - `fraction` is the fraction of the stated displacement at
//!   first contact, in `[0, 1]`. A body already touching or
//!   penetrating at fraction 0 reports a hit at 0; the evolution
//!   skips those (the manifold solve owns resting contact) and
//!   only acts on hits with fraction > 0.
//! - Convergence: head-on approaches converge in one or two
//!   iterations (the first step lands on the surface). Grazing
//!   approaches converge linearly and can exhaust the iteration
//!   cap; the query then reports the fraction reached so far with
//!   `converged == false`, and the evolution stops the body there
//!   — short of the obstacle, never past it. Stopping short is
//!   the conservative failure mode; tunnelling is not possible by
//!   construction, because every advancement step is bounded by
//!   the measured separation.
//! - Non-finite displacement is refused by name; a zero
//!   displacement reports a hit only if already in contact.

use glam::{DQuat, DVec3};

use crate::error::RigidError;
use crate::geometry::Aabb;
use crate::geometry::RigidShape;
use crate::mesh::{closest_point_triangle, triangle_normal, TriangleMesh};
use crate::narrowphase::{narrowphase_query, PlacedShape};
use crate::terrain::Heightfield;

/// Conservative-advancement iteration cap. Head-on hits converge
/// in 1–2; the cap binds only on near-tangent grazes, where the
/// reported fraction is the conservative stopping point.
pub const CCD_MAX_ITERATIONS: usize = 64;

/// Separation [m] at or below which the sweep counts as contact.
/// Far below any gated geometry (the thin-wall gate's wall is
/// 0.02 m thick), far above f64 noise at scene scales.
pub const CCD_CONTACT_TOLERANCE_M: f64 = 1e-9;

/// Separation band [m] within which a collider triangle counts as
/// an existing contact for the separating-contact exclusion
/// (cycle 10): twice the collider velocity slop. The wider band
/// covers micro-separations to neighbouring triangles of the
/// same surface being slid on (measured: a box sliding on
/// 2 mm-sampled flat terrain read ~5 mm edge-edge separations
/// to successive grid diagonals, conservative advancement
/// grazed through 64 iterations per substep, and the
/// non-converged hit stopped the box far from any obstacle).
/// A triangle whose face is genuinely being approached is never
/// excluded at any separation in the band.
pub const CCD_SEPARATING_CONTACT_BAND_M: f64 = 0.01;

/// Largest approach speed [m/s] at the witness point for a
/// contact-band triangle to count as separating/sliding rather
/// than approaching (cycle 10). The velocity phase leaves a
/// resting/sliding body with normal velocity ~0 (coupling
/// residual bound 2.5e-4 m/s), but friction torque leaves a
/// sliding box with pitch jitter whose witness corner approaches
/// at mm/s (measured: at a 1 mm/s threshold the flat terrain
/// under a sliding box intermittently re-entered the sweep,
/// fraction-0'd the remainder, and the box tunnelled a terrain
/// step). 1 cm/s of residual approach grows penetration by
/// under 0.17 mm per 1/60 s substep, inside the clamp's
/// authority, while a corner genuinely digging in approaches
/// orders of magnitude faster and keeps the triangle in the
/// sweep (fraction-0, left to the contact solve).
pub const CCD_SEPARATING_CONTACT_MAX_APPROACH_M_S: f64 = 0.01;

/// One swept time-of-impact answer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepHit {
    /// Fraction of the displacement at first contact, `[0, 1]`.
    pub fraction: f64,
    /// Unit normal pointing from the target toward the moving
    /// shape (the push-out / response direction).
    pub normal: DVec3,
    /// Witness point on the target surface [m], world space.
    pub point_m: DVec3,
    /// Conservative-advancement iterations run.
    pub iterations: usize,
    /// False only when the iteration cap stopped the advance short
    /// of contact (grazing approach); the fraction is then a
    /// conservative stopping point, not the exact time of impact.
    pub converged: bool,
}

/// Conservative advancement over a separation oracle: given the
/// moving shape's centre position, returns `(signed_distance,
/// normal_from_target, witness_on_target)`. `safety` scales each
/// advancement step (1.0 for an exact distance oracle; below 1
/// for the approximate terrain distance, whose gradient can
/// slightly exceed 1 on a curved patch).
fn conservative_advancement(
    start_m: DVec3,
    displacement_m: DVec3,
    safety: f64,
    mut oracle: impl FnMut(DVec3) -> (f64, DVec3, DVec3),
) -> Option<SweepHit> {
    conservative_advancement_fraction(displacement_m.length(), safety, |fraction| {
        oracle(start_m + displacement_m * fraction)
    })
}

/// Conservative advancement over a fraction oracle: given the
/// fraction of the motion, returns `(signed_distance,
/// normal_from_target, witness_on_target)`. `max_travel_m` bounds
/// how far the separation can shrink over the whole motion (the
/// Lipschitz bound: relative centre travel plus angular travel
/// times bounding radius for rotating shapes), so advancing
/// `distance / max_travel_m` of the motion cannot pass the surface.
fn conservative_advancement_fraction(
    max_travel_m: f64,
    safety: f64,
    mut oracle: impl FnMut(f64) -> (f64, DVec3, DVec3),
) -> Option<SweepHit> {
    let speed = max_travel_m;
    let (mut distance, mut normal, mut witness) = oracle(0.0);
    if distance <= CCD_CONTACT_TOLERANCE_M {
        return Some(SweepHit {
            fraction: 0.0,
            normal,
            point_m: witness,
            iterations: 0,
            converged: true,
        });
    }
    if speed <= 0.0 {
        return None;
    }
    let mut fraction = 0.0;
    for iteration in 1..=CCD_MAX_ITERATIONS {
        // The separation can shrink by at most the distance
        // travelled, so advancing `distance / speed` of the sweep
        // cannot pass the surface.
        let step = safety * distance / speed;
        if fraction + step >= 1.0 {
            // Even travelling the whole remaining displacement
            // cannot close the separation: no hit this substep.
            // (With safety < 1 this is approximate in the safe
            // direction only if the oracle is a lower bound; the
            // terrain oracle's error is bounded by the bilinear
            // interpolation error, and the clamp pass still catches
            // end-of-step penetration.)
            return None;
        }
        fraction += step;
        let (new_distance, new_normal, new_witness) = oracle(fraction);
        distance = new_distance;
        normal = new_normal;
        witness = new_witness;
        if distance <= CCD_CONTACT_TOLERANCE_M {
            return Some(SweepHit {
                fraction,
                normal,
                point_m: witness,
                iterations: iteration,
                converged: true,
            });
        }
    }
    // Grazing approach exhausted the cap. Report the conservative
    // stopping point: the cap is only reached while the separation
    // keeps shrinking toward contact (a separating motion completes
    // the advance above and reports no hit), so stopping here is
    // the conservative failure mode, never tunnelling.
    Some(SweepHit {
        fraction,
        normal,
        point_m: witness,
        iterations: CCD_MAX_ITERATIONS,
        converged: false,
    })
}

fn validate_displacement(displacement_m: DVec3) -> Result<(), RigidError> {
    if !displacement_m.is_finite() {
        return Err(RigidError::BadSweep {
            detail: format!("displacement {displacement_m} is not finite"),
        });
    }
    Ok(())
}

/// Sweeps a placed shape along `displacement_m` (orientation held)
/// against a target placed shape. `None` means the whole
/// displacement completes without contact. Invalid shapes or a
/// non-finite displacement are refused by name.
pub fn sweep_shape(
    moving: &PlacedShape,
    displacement_m: DVec3,
    target: &PlacedShape,
) -> Result<Option<SweepHit>, RigidError> {
    validate_displacement(displacement_m)?;
    moving.validate()?;
    target.validate()?;
    // The oracle cannot fail after validation except for an
    // unbounded plane-plane pair, which the caller must hear
    // about; probe once up front so the closure stays infallible.
    narrowphase_query(target, moving)?;
    Ok(conservative_advancement(
        moving.position_m,
        displacement_m,
        1.0,
        |position| {
            let placed = PlacedShape {
                position_m: position,
                ..*moving
            };
            let result = narrowphase_query(target, &placed)
                .expect("validated pair; plane-plane refused up front");
            (result.signed_distance_m, result.normal, result.witness_a_m)
        },
    ))
}

/// Bounding radius of a shape about its body origin [m]: the
/// farthest surface point, used for the angular travel bound.
/// `None` for the infinite plane.
pub fn bounding_radius_m(shape: &RigidShape) -> Option<f64> {
    shape
        .bounding_box()
        .map(|bbox| (bbox.max - bbox.min).length() * 0.5)
}

/// Rotates `rotation` by angular velocity `omega` for `dt_s`
/// (exact axis-angle step, the evolution's rotation integration).
pub(crate) fn rotate_by(rotation: DQuat, omega: DVec3, dt_s: f64) -> DQuat {
    let angle = omega.length() * dt_s;
    if angle <= 0.0 {
        return rotation.normalize();
    }
    let delta = DQuat::from_axis_angle(omega.normalize(), angle);
    (delta * rotation).normalize()
}

/// One shape's rigid motion over a sweep interval: pose plus the
/// stated linear/angular velocities it moves on.
#[derive(Debug, Clone, Copy)]
pub struct ShapeMotion {
    pub placed: PlacedShape,
    pub velocity_m_s: DVec3,
    pub angular_velocity_rad_s: DVec3,
}

/// Sweeps the full rigid motion of two shapes over `dt_s` (cycle
/// 7): both centres translate on their stated velocities and both
/// orientations rotate on their stated angular velocities. The
/// conservative-advancement bound is the relative centre travel
/// plus each shape's angular travel times its bounding radius —
/// no surface point of either shape can close the separation
/// faster than that, so the sweep cannot overshoot contact. For a
/// plane, the angular term uses the distance from the plane's
/// origin to the other shape's centre plus its bounding radius
/// (the surface region that can meet the other shape).
///
/// `normal` points from the target toward the moving shape, as in
/// [`sweep_shape`]. Dynamic-vs-dynamic, kinematic-target, and
/// fast-spinning-corner tunnelling are all covered by this query;
/// the evolution acts on the earliest hit and re-sweeps the
/// remainder.
pub fn sweep_shape_motion(
    moving: &ShapeMotion,
    target: &ShapeMotion,
    dt_s: f64,
) -> Result<Option<SweepHit>, RigidError> {
    for (field, value) in [
        ("moving velocity", moving.velocity_m_s),
        ("moving angular velocity", moving.angular_velocity_rad_s),
        ("target velocity", target.velocity_m_s),
        ("target angular velocity", target.angular_velocity_rad_s),
    ] {
        if !value.is_finite() {
            return Err(RigidError::BadSweep {
                detail: format!("{field} {value} is not finite"),
            });
        }
    }
    if !dt_s.is_finite() || dt_s < 0.0 {
        return Err(RigidError::BadSweep {
            detail: format!("dt {dt_s} is not finite and >= 0"),
        });
    }
    moving.placed.validate()?;
    target.placed.validate()?;
    narrowphase_query(&target.placed, &moving.placed)?;
    let angular_travel = |motion: &ShapeMotion, other: &ShapeMotion| -> f64 {
        let radius = match bounding_radius_m(&motion.placed.shape) {
            Some(radius) => radius,
            None => {
                (other.placed.position_m - motion.placed.position_m).length()
                    + bounding_radius_m(&other.placed.shape).unwrap_or(0.0)
            }
        };
        motion.angular_velocity_rad_s.length() * dt_s * radius
    };
    let max_travel_m = (moving.velocity_m_s - target.velocity_m_s).length() * dt_s
        + angular_travel(moving, target)
        + angular_travel(target, moving);
    Ok(conservative_advancement_fraction(
        max_travel_m,
        1.0,
        |fraction| {
            let t = dt_s * fraction;
            let placed_moving = PlacedShape {
                position_m: moving.placed.position_m + moving.velocity_m_s * t,
                rotation: rotate_by(moving.placed.rotation, moving.angular_velocity_rad_s, t),
                ..moving.placed
            };
            let placed_target = PlacedShape {
                position_m: target.placed.position_m + target.velocity_m_s * t,
                rotation: rotate_by(target.placed.rotation, target.angular_velocity_rad_s, t),
                ..target.placed
            };
            let result = narrowphase_query(&placed_target, &placed_moving)
                .expect("validated pair; plane-plane refused up front");
            (result.signed_distance_m, result.normal, result.witness_a_m)
        },
    ))
}

/// Sweeps a sphere along `displacement_m` against a static mesh.
/// Cycle 10: through the same candidate-triangle separation
/// oracle as box/capsule (capped at the radius as a lower bound),
/// so a sphere sliding/separating out of an existing contact is
/// swept toward the obstacle ahead instead of reading fraction 0
/// against the surface being left and tunnelling (measured:
/// sphere sliding at 20 m/s on a mesh floor tunnelled a thin
/// wall with CCD on). The oracle's signed feature point keeps
/// the inside-a-closed-mesh detection the closest-point query
/// had.
pub fn sweep_sphere_mesh(
    centre_m: DVec3,
    radius_m: f64,
    displacement_m: DVec3,
    mesh: &TriangleMesh,
) -> Result<Option<SweepHit>, RigidError> {
    validate_displacement(displacement_m)?;
    if !centre_m.is_finite() || !radius_m.is_finite() || radius_m <= 0.0 {
        return Err(RigidError::BadSweep {
            detail: format!("sphere centre {centre_m} radius {radius_m} is not usable"),
        });
    }
    let shape = RigidShape::Sphere {
        radius_m,
        shell: false,
    };
    let fallback_normal = if displacement_m.length_squared() > 0.0 {
        -displacement_m.normalize()
    } else {
        DVec3::Y
    };
    Ok(conservative_advancement(
        centre_m,
        displacement_m,
        1.0,
        |position| {
            let bounds = expanded_bounds(&shape, position, DQuat::IDENTITY, radius_m);
            let triangles = mesh.triangles_in_aabb(&bounds);
            separation_over_triangles(
                &shape,
                position,
                DQuat::IDENTITY,
                &triangles,
                radius_m,
                fallback_normal,
                (displacement_m, DVec3::ZERO),
            )
        },
    ))
}

/// Sweeps a sphere along `displacement_m` against heightfield
/// terrain. Cycle 10: through the candidate-triangle separation
/// oracle (triangulated cells within one radius, capped at the
/// radius) with the 0.9 safety factor, so sliding/separating out
/// of contact sweeps toward the obstacle ahead as on a mesh. If
/// the candidate window is over budget the oracle falls back to
/// the approximate bilinear signed distance (labelled; the
/// separating-contact exclusion does not apply there). A sphere
/// whose centre leaves the terrain footprint mid-sweep sees no
/// terrain (the footprint edge is a cliff); the end-of-step
/// clamp still catches penetration inside the footprint.
pub fn sweep_sphere_terrain(
    centre_m: DVec3,
    radius_m: f64,
    displacement_m: DVec3,
    terrain: &Heightfield,
) -> Result<Option<SweepHit>, RigidError> {
    validate_displacement(displacement_m)?;
    if !centre_m.is_finite() || !radius_m.is_finite() || radius_m <= 0.0 {
        return Err(RigidError::BadSweep {
            detail: format!("sphere centre {centre_m} radius {radius_m} is not usable"),
        });
    }
    let shape = RigidShape::Sphere {
        radius_m,
        shell: false,
    };
    let fallback_normal = if displacement_m.length_squared() > 0.0 {
        -displacement_m.normalize()
    } else {
        DVec3::Y
    };
    Ok(conservative_advancement(
        centre_m,
        displacement_m,
        0.9,
        |position| {
            let bounds = expanded_bounds(&shape, position, DQuat::IDENTITY, radius_m);
            match terrain.triangles_in_xz_window(
                [bounds.min.x, bounds.min.z],
                [bounds.max.x, bounds.max.z],
                CCD_TERRAIN_WINDOW_MAX_CELLS,
            ) {
                Some(triangles) => separation_over_triangles(
                    &shape,
                    position,
                    DQuat::IDENTITY,
                    &triangles,
                    radius_m,
                    fallback_normal,
                    (displacement_m, DVec3::ZERO),
                ),
                None => match terrain.approx_signed_distance(position) {
                    Some((distance, normal)) => {
                        (distance - radius_m, normal, position - normal * distance)
                    }
                    // Outside the footprint: no terrain to hit. A
                    // large separation makes the advance complete
                    // without a hit.
                    None => (f64::INFINITY, DVec3::Y, position),
                },
            }
        },
    ))
}

// ---------------------------------------------------------------------
// Box/capsule (and sphere) sweeps against terrain/mesh (cycle 9)
// ---------------------------------------------------------------------

/// Most terrain cells materialised for one sweep oracle evaluation.
/// Past it (a large body over very fine terrain) the oracle falls
/// back to the conservative centre-distance bound stated in
/// `sweep_shape_terrain`, which can stop the body short of the
/// surface but never past it.
pub const CCD_TERRAIN_WINDOW_MAX_CELLS: usize = 16_384;

/// Closest points between segments `p1-q1` and `p2-q2` (Ericson,
/// *Real-Time Collision Detection*, §5.1.9): returns the two
/// closest points. Degenerate segments degrade to point queries.
fn closest_segment_segment(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> (DVec3, DVec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    let (mut s, mut t);
    if a <= 0.0 && e <= 0.0 {
        return (p1, p2);
    } else if a <= 0.0 {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= 0.0 {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            s = if denom > 0.0 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
        }
    }
    (p1 + d1 * s, p2 + d2 * t)
}

/// Does segment `p-q` intersect triangle `a-b-c` (Möller–Trumbore,
/// segment parameter in `[0, 1]`)? Used so a box edge slicing
/// through a triangle face reads as contact even when every
/// feature-pair distance is positive.
fn segment_intersects_triangle(p: DVec3, q: DVec3, a: DVec3, b: DVec3, c: DVec3) -> bool {
    let direction = q - p;
    let edge1 = b - a;
    let edge2 = c - a;
    let h = direction.cross(edge2);
    let det = edge1.dot(h);
    if det.abs() <= 1e-15 {
        return false;
    }
    let inv_det = 1.0 / det;
    let s = p - a;
    let u = inv_det * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let h2 = s.cross(edge1);
    let v = inv_det * direction.dot(h2);
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    let t = inv_det * edge2.dot(h2);
    (0.0..=1.0).contains(&t)
}

/// Barycentric coordinates of `point` in triangle `a-b-c` (the
/// point is assumed near the triangle plane; used only to tell a
/// face-interior closest point from an edge/vertex one).
fn barycentric(point: DVec3, a: DVec3, b: DVec3, c: DVec3) -> (f64, f64, f64) {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = point - a;
    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() <= 0.0 {
        return (1.0, 0.0, 0.0);
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    (1.0 - v - w, v, w)
}

/// One separation candidate: signed distance, normal pointing
/// from the collider toward the moving shape, witness on the
/// collider.
type Separation = (f64, DVec3, DVec3);

fn keep_closest(best: &mut Option<Separation>, candidate: Separation) {
    if candidate.0.is_finite() && best.is_none_or(|prev| candidate.0 < prev.0) {
        *best = Some(candidate);
    }
}

/// Unsigned separation of a point from a triangle. Signing a
/// single triangle by its plane is wrong for a closed mesh: a
/// point outside the solid is behind the far faces' planes, and
/// the most negative such candidate wins over the true closest
/// face (measured cycle 9: a fast box read separation -0.22 m
/// with an into-the-wall normal before reaching a thin wall, the
/// hit response no-opped, and it tunnelled). The sign is taken
/// once, against the closest candidate triangle, in
/// `point_signed_separation` — the `mesh.closest` convention.
fn point_triangle_separation(point: DVec3, tri: [DVec3; 3]) -> Separation {
    let [a, b, c] = tri;
    let closest = closest_point_triangle(point, a, b, c);
    let delta = point - closest;
    let distance = delta.length();
    if distance <= 0.0 {
        let face_normal = triangle_normal(a, b, c).unwrap_or(DVec3::Y);
        return (0.0, face_normal, closest);
    }
    (distance, delta / distance, closest)
}

/// Signed separation of a point from the candidate triangle set:
/// the closest triangle's unsigned distance, signed negative
/// only when the point is behind that triangle's face plane
/// with its projection inside it (inside a closed mesh, or
/// below the terrain surface; a point beside an open
/// triangle's plane extension is beside the surface, not
/// inside it — the cycle-8 distant-mesh lesson). Normal points
/// from the surface toward the point, or the winding normal
/// when the point is inside.
fn point_signed_separation(point: DVec3, triangles: &[[DVec3; 3]]) -> Option<Separation> {
    let mut best: Option<(Separation, [DVec3; 3])> = None;
    for &tri in triangles {
        // Exact branch-and-bound (cycle 10, dense-mesh cost): a
        // triangle whose AABB is at least the current best
        // distance from the point cannot strictly beat it (ties
        // keep the earlier triangle), so skipping it returns the
        // identical answer.
        if let Some((prev, _)) = &best {
            let min = tri[0].min(tri[1]).min(tri[2]);
            let max = tri[0].max(tri[1]).max(tri[2]);
            let clamped = point.clamp(min, max);
            if (point - clamped).length_squared() >= prev.0 * prev.0 {
                continue;
            }
        }
        let candidate = point_triangle_separation(point, tri);
        if best.is_none_or(|(prev, _)| candidate.0 < prev.0) {
            best = Some((candidate, tri));
        }
    }
    let ((distance, normal, witness), tri) = best?;
    if distance <= 0.0 {
        return Some((0.0, normal, witness));
    }
    let [a, b, c] = tri;
    let face_normal = triangle_normal(a, b, c).unwrap_or(DVec3::Y);
    let (u, v, w) = barycentric(witness, a, b, c);
    let interior = u > 1e-9 && v > 1e-9 && w > 1e-9;
    if interior && face_normal.dot(point - witness) < 0.0 {
        Some((-distance, face_normal, witness))
    } else {
        Some((distance, normal, witness))
    }
}

/// Feature points whose signed separation detects the shape
/// already inside the collider (box corners, capsule cap
/// centres, sphere centre), with the radius to subtract.
fn signed_feature_points(
    shape: &RigidShape,
    position_m: DVec3,
    rotation: DQuat,
) -> Vec<(DVec3, f64)> {
    match *shape {
        RigidShape::Sphere { radius_m, .. } => vec![(position_m, radius_m)],
        RigidShape::Capsule {
            radius_m,
            half_height_m,
        } => {
            let axis = rotation * DVec3::Y;
            vec![
                (position_m + axis * half_height_m, radius_m),
                (position_m - axis * half_height_m, radius_m),
            ]
        }
        RigidShape::Box { half_extents_m, .. } => {
            let h = DVec3::from_array(half_extents_m);
            (0..8)
                .map(|i| {
                    let local = DVec3::new(
                        if i & 1 == 0 { -h.x } else { h.x },
                        if i & 2 == 0 { -h.y } else { h.y },
                        if i & 4 == 0 { -h.z } else { h.z },
                    );
                    (position_m + rotation * local, 0.0)
                })
                .collect()
        }
        RigidShape::Plane { .. } => Vec::new(),
    }
}

/// Exact separation of a placed bounded shape from one triangle,
/// by feature pairs. Box: corners vs triangle, triangle vertices
/// vs box signed distance, edge-edge pairs, and segment
/// intersection tests (box edge through the face, triangle edge
/// through the box) so an intersecting pair never reads as
/// separated. Capsule: core segment vs triangle features minus
/// the radius. Sphere: centre vs triangle minus the radius.
/// Plane: `None` (unbounded; dynamic planes are refused upstream).
fn shape_triangle_separation(
    shape: &RigidShape,
    position_m: DVec3,
    rotation: DQuat,
    tri: [DVec3; 3],
) -> Option<Separation> {
    let [a, b, c] = tri;
    let face_normal = triangle_normal(a, b, c).unwrap_or(DVec3::Y);
    let mut best: Option<Separation> = None;
    match *shape {
        RigidShape::Sphere { radius_m, .. } => {
            let (distance, normal, witness) = point_triangle_separation(position_m, tri);
            keep_closest(&mut best, (distance - radius_m, normal, witness));
        }
        RigidShape::Capsule {
            radius_m,
            half_height_m,
        } => {
            let axis = rotation * DVec3::Y;
            let p = position_m + axis * half_height_m;
            let q = position_m - axis * half_height_m;
            for endpoint in [p, q] {
                let (distance, normal, witness) = point_triangle_separation(endpoint, tri);
                keep_closest(&mut best, (distance - radius_m, normal, witness));
            }
            for vertex in tri {
                let (on_segment, _) = closest_segment_segment(p, q, vertex, vertex);
                let delta = on_segment - vertex;
                let distance = delta.length();
                let normal = if distance > 0.0 {
                    delta / distance
                } else {
                    face_normal
                };
                keep_closest(&mut best, (distance - radius_m, normal, vertex));
            }
            for (e0, e1) in [(a, b), (b, c), (c, a)] {
                let (on_capsule, on_edge) = closest_segment_segment(p, q, e0, e1);
                let delta = on_capsule - on_edge;
                let distance = delta.length();
                let normal = if distance > 0.0 {
                    delta / distance
                } else {
                    face_normal
                };
                keep_closest(&mut best, (distance - radius_m, normal, on_edge));
            }
            if segment_intersects_triangle(p, q, a, b, c) {
                keep_closest(&mut best, (-radius_m, face_normal, a));
            }
        }
        RigidShape::Box { half_extents_m, .. } => {
            let h = DVec3::from_array(half_extents_m);
            let mut corners = [DVec3::ZERO; 8];
            for (i, corner) in corners.iter_mut().enumerate() {
                let local = DVec3::new(
                    if i & 1 == 0 { -h.x } else { h.x },
                    if i & 2 == 0 { -h.y } else { h.y },
                    if i & 4 == 0 { -h.z } else { h.z },
                );
                *corner = position_m + rotation * local;
            }
            for corner in corners {
                keep_closest(&mut best, point_triangle_separation(corner, tri));
            }
            for vertex in tri {
                let local = rotation.inverse() * (vertex - position_m);
                let (phi, phi_normal_local) = shape.phi_with_normal(local);
                // phi normal points from the box toward the vertex;
                // the separation normal points from the collider
                // (vertex) toward the moving box: the opposite.
                let normal = -(rotation * phi_normal_local);
                keep_closest(&mut best, (phi, normal, vertex));
            }
            // Box edges: corner pairs differing in one bit.
            let mut edges = [(0usize, 0usize); 12];
            let mut edge_count = 0;
            for i in 0..8 {
                for bit in [1usize, 2, 4] {
                    if i & bit == 0 {
                        edges[edge_count] = (i, i | bit);
                        edge_count += 1;
                    }
                }
            }
            for &(i, j) in &edges {
                if segment_intersects_triangle(corners[i], corners[j], a, b, c) {
                    keep_closest(&mut best, (0.0, face_normal, a));
                }
                for (e0, e1) in [(a, b), (b, c), (c, a)] {
                    let (on_box, on_edge) = closest_segment_segment(corners[i], corners[j], e0, e1);
                    let delta = on_box - on_edge;
                    let distance = delta.length();
                    let normal = if distance > 0.0 {
                        delta / distance
                    } else {
                        face_normal
                    };
                    keep_closest(&mut best, (distance, normal, on_edge));
                }
            }
            // Triangle edge through the box (slab test in box space).
            for (e0, e1) in [(a, b), (b, c), (c, a)] {
                let p = rotation.inverse() * (e0 - position_m);
                let q = rotation.inverse() * (e1 - position_m);
                let direction = q - p;
                let mut t_lo = 0.0_f64;
                let mut t_hi = 1.0_f64;
                let mut intersects = true;
                for axis in 0..3 {
                    if direction[axis].abs() <= 0.0 {
                        if p[axis] < -h[axis] || p[axis] > h[axis] {
                            intersects = false;
                            break;
                        }
                    } else {
                        let mut t1 = (-h[axis] - p[axis]) / direction[axis];
                        let mut t2 = (h[axis] - p[axis]) / direction[axis];
                        if t1 > t2 {
                            std::mem::swap(&mut t1, &mut t2);
                        }
                        t_lo = t_lo.max(t1);
                        t_hi = t_hi.min(t2);
                        if t_lo > t_hi {
                            intersects = false;
                            break;
                        }
                    }
                }
                if intersects {
                    keep_closest(&mut best, (0.0, face_normal, e0));
                }
            }
        }
        RigidShape::Plane { .. } => return None,
    }
    best
}

/// Separation oracle over candidate triangles at one pose, capped
/// at `cap_m` (the bounding radius): a triangle outside the
/// candidate set is farther than the cap from the body AABB, so
/// `min(exact, cap)` is a lower bound on the true separation and
/// conservative advancement over it cannot overshoot. With no
/// candidates the cap itself is the bound, with the fallback
/// normal (against the motion) until a triangle is near.
///
/// Separating-contact exclusion (cycle 10): a triangle already
/// within `CCD_SEPARATING_CONTACT_BAND_M` whose witness point is
/// not approaching (normal velocity at the shape witness point
/// above `-CCD_SEPARATING_CONTACT_MAX_APPROACH_M_S`) is excluded
/// from the oracle. Without this, a body sliding/rolling/
/// separating out of an existing contact read separation 0 at
/// fraction 0, the evolution discarded the hit as resting
/// contact, and the whole substep integrated unswept — measured:
/// a box sliding at 20 m/s on a mesh floor tunnelled a thin wall
/// with CCD on, bit-identical to CCD off. Excluding the contact
/// being left lets the sweep see the obstacle ahead. The cost,
/// labelled: a different part of the shape rotating into that
/// same triangle later in the substep is not swept (the witness
/// was separating; the far end was not the witness) and is
/// caught by the clamp, penetration bounded by the substep's
/// angular travel at the bounding radius — the same bound the
/// pre-cycle-10 fraction-0 behaviour had for every contact.
/// `motion` is `(centre velocity, angular velocity)`; the sphere
/// translational sweeps pass the displacement as the velocity
/// (sign exact, approach threshold scaled by dt).
fn separation_over_triangles(
    shape: &RigidShape,
    position_m: DVec3,
    rotation: DQuat,
    triangles: &[[DVec3; 3]],
    cap_m: f64,
    fallback_normal: DVec3,
    motion: (DVec3, DVec3),
) -> Separation {
    let (velocity_m_s, angular_velocity_rad_s) = motion;
    let separating_contact = |candidate: &Separation, face_normal: DVec3| {
        let (distance, normal, witness) = *candidate;
        if distance > CCD_SEPARATING_CONTACT_BAND_M {
            return false;
        }
        let shape_point = witness + normal * distance;
        let point_velocity = velocity_m_s + angular_velocity_rad_s.cross(shape_point - position_m);
        // Approach is judged against the triangle's face normal
        // as well as the candidate normal: an edge-edge closest
        // pair on a flat surface the body is sliding on has a
        // horizontal candidate normal opposing the slide, which
        // read as a head-on approach and stopped the body at
        // spawn (measured on flat terrain). The face normal is
        // the surface being left; a genuine edge strike ahead
        // approaches that face too.
        point_velocity.dot(normal) >= -CCD_SEPARATING_CONTACT_MAX_APPROACH_M_S
            || point_velocity.dot(face_normal) >= -CCD_SEPARATING_CONTACT_MAX_APPROACH_M_S
    };
    let mut best: Option<Separation> = None;
    // Exact branch-and-bound (cycle 10, dense-mesh cost): the
    // separation from a triangle is at least the distance
    // between the shape AABB and the triangle AABB, so a
    // triangle whose AABB lower bound is positive and at least
    // the current best cannot strictly beat it and is skipped
    // with the identical result (witness included: ties never
    // replace). A zero lower bound (overlapping AABBs) can hide
    // a negative separation and is always evaluated.
    let shape_bounds = shape.bounding_box_transformed(position_m, rotation);
    for &tri in triangles {
        if let (Some(bounds), Some(prev)) = (&shape_bounds, &best) {
            let min = tri[0].min(tri[1]).min(tri[2]);
            let max = tri[0].max(tri[1]).max(tri[2]);
            let gap = (bounds.min - max).max(min - bounds.max).max(DVec3::ZERO);
            let lower_bound = gap.length();
            if lower_bound > 0.0 && lower_bound >= prev.0 {
                continue;
            }
        }
        if let Some(candidate) = shape_triangle_separation(shape, position_m, rotation, tri) {
            let face_normal = triangle_normal(tri[0], tri[1], tri[2]).unwrap_or(candidate.1);
            if !separating_contact(&candidate, face_normal) {
                keep_closest(&mut best, candidate);
            }
        }
    }
    // Inside-the-collider detection: feature points signed
    // against their closest candidate triangle. Without this a
    // shape wholly inside a closed mesh (no edge crossing any
    // face) would read its unsigned distance to the nearest
    // face as separation. This path still sees every candidate
    // triangle: signing against the closest triangle only is
    // what keeps a point outside a closed mesh from reading as
    // inside its far faces, and excluding the contact face being
    // left made the back face the closest signer (measured: a
    // box separating from a wall read separation -0.02 against
    // the wall's back face and fraction-0'd). The separating
    // check on the signed candidate itself drops the floor
    // being slid on.
    //
    // Cost shortcut, exact (cycle 10): when the feature-pair
    // best is positive, a signed feature point can only beat it
    // by being inside the collider (a positive signed distance
    // is a feature-pair distance the best already minimises
    // over), and a convex shape with a feature inside and its
    // centre outside crosses the surface, which the
    // intersection tests already read as separation <= 0. So
    // with a positive best, one centre signed check decides:
    // centre outside, the full signed pass cannot change the
    // answer; centre inside, run it. The full pass also runs
    // whenever the best is already contact/penetration, where
    // the signed depth/witness are part of the answer.
    let centre_radius = match *shape {
        RigidShape::Sphere { radius_m, .. } | RigidShape::Capsule { radius_m, .. } => radius_m,
        _ => 0.0,
    };
    let centre_inside = point_signed_separation(position_m, triangles)
        .is_some_and(|(distance, _, _)| distance - centre_radius < 0.0);
    if centre_inside || best.is_some_and(|prev| prev.0 <= 0.0) {
        for (point, radius) in signed_feature_points(shape, position_m, rotation) {
            if let Some((distance, normal, witness)) = point_signed_separation(point, triangles) {
                let candidate = (distance - radius, normal, witness);
                if !separating_contact(&candidate, normal) {
                    keep_closest(&mut best, candidate);
                }
            }
        }
    }
    match best {
        Some((distance, normal, witness)) if distance <= cap_m => (distance, normal, witness),
        _ => (cap_m, fallback_normal, position_m - fallback_normal * cap_m),
    }
}

fn validate_motion(motion: &ShapeMotion, dt_s: f64) -> Result<f64, RigidError> {
    for (field, value) in [
        ("velocity", motion.velocity_m_s),
        ("angular velocity", motion.angular_velocity_rad_s),
    ] {
        if !value.is_finite() {
            return Err(RigidError::BadSweep {
                detail: format!("{field} {value} is not finite"),
            });
        }
    }
    if !dt_s.is_finite() || dt_s < 0.0 {
        return Err(RigidError::BadSweep {
            detail: format!("dt {dt_s} is not finite and >= 0"),
        });
    }
    motion.placed.validate()?;
    bounding_radius_m(&motion.placed.shape).ok_or_else(|| RigidError::BadSweep {
        detail: "a plane has no bounded sweep against a static collider".to_string(),
    })
}

fn expanded_bounds(shape: &RigidShape, position_m: DVec3, rotation: DQuat, expand_m: f64) -> Aabb {
    let bounds = shape
        .bounding_box_transformed(position_m, rotation)
        .expect("bounded shape validated");
    Aabb {
        min: bounds.min - DVec3::splat(expand_m),
        max: bounds.max + DVec3::splat(expand_m),
    }
}

/// Sweeps a bounded shape's full rigid motion (translation +
/// rotation, cycle 9) against a static triangle mesh. Exact
/// feature-pair separation over the BVH candidate triangles
/// within one bounding radius of the body; conservative
/// advancement bound is centre travel plus angular travel at the
/// bounding radius, as in `sweep_shape_motion`. A dense mesh
/// inside the candidate window costs one feature-pair evaluation
/// per candidate triangle per advancement iteration — CCD is
/// opt-in and that cost is the stated price of exactness.
pub fn sweep_shape_mesh(
    motion: &ShapeMotion,
    dt_s: f64,
    mesh: &TriangleMesh,
) -> Result<Option<SweepHit>, RigidError> {
    let radius = validate_motion(motion, dt_s)?;
    let max_travel_m = motion.velocity_m_s.length() * dt_s
        + motion.angular_velocity_rad_s.length() * dt_s * radius;
    let fallback_normal = if motion.velocity_m_s.length_squared() > 0.0 {
        -motion.velocity_m_s.normalize()
    } else {
        DVec3::Y
    };
    let shape = motion.placed.shape;
    Ok(conservative_advancement_fraction(
        max_travel_m,
        1.0,
        |fraction| {
            let t = dt_s * fraction;
            let position = motion.placed.position_m + motion.velocity_m_s * t;
            let rotation = rotate_by(motion.placed.rotation, motion.angular_velocity_rad_s, t);
            let bounds = expanded_bounds(&shape, position, rotation, radius);
            let triangles = mesh.triangles_in_aabb(&bounds);
            separation_over_triangles(
                &shape,
                position,
                rotation,
                &triangles,
                radius,
                fallback_normal,
                (motion.velocity_m_s, motion.angular_velocity_rad_s),
            )
        },
    ))
}

/// Sweeps a bounded shape's full rigid motion against heightfield
/// terrain (cycle 9): exact feature-pair separation over the
/// triangulated cells within one bounding radius of the body
/// (the contact surface; the bilinear sampling surface differs by
/// the stated interpolation error), safety-factored 0.9 like the
/// sphere terrain sweep. Outside the footprint there is no
/// terrain (cliff edge). If the candidate window covers more
/// than `CCD_TERRAIN_WINDOW_MAX_CELLS` cells, the oracle falls
/// back to the conservative bound `centre distance - bounding
/// radius` from the bilinear surface, which can stop the body
/// short of contact but never past it — labelled, bounded, and
/// only reachable with very fine terrain under a large body.
pub fn sweep_shape_terrain(
    motion: &ShapeMotion,
    dt_s: f64,
    terrain: &Heightfield,
) -> Result<Option<SweepHit>, RigidError> {
    let radius = validate_motion(motion, dt_s)?;
    let max_travel_m = motion.velocity_m_s.length() * dt_s
        + motion.angular_velocity_rad_s.length() * dt_s * radius;
    let fallback_normal = if motion.velocity_m_s.length_squared() > 0.0 {
        -motion.velocity_m_s.normalize()
    } else {
        DVec3::Y
    };
    let shape = motion.placed.shape;
    Ok(conservative_advancement_fraction(
        max_travel_m,
        0.9,
        |fraction| {
            let t = dt_s * fraction;
            let position = motion.placed.position_m + motion.velocity_m_s * t;
            let rotation = rotate_by(motion.placed.rotation, motion.angular_velocity_rad_s, t);
            let bounds = expanded_bounds(&shape, position, rotation, radius);
            match terrain.triangles_in_xz_window(
                [bounds.min.x, bounds.min.z],
                [bounds.max.x, bounds.max.z],
                CCD_TERRAIN_WINDOW_MAX_CELLS,
            ) {
                Some(triangles) => separation_over_triangles(
                    &shape,
                    position,
                    rotation,
                    &triangles,
                    radius,
                    fallback_normal,
                    (motion.velocity_m_s, motion.angular_velocity_rad_s),
                ),
                None => match terrain.approx_signed_distance(position) {
                    Some((distance, normal)) => {
                        (distance - radius, normal, position - normal * distance)
                    }
                    None => {
                        // Centre outside the footprint. If the
                        // body bounds still overlap it, the window
                        // was over budget (a miss would have
                        // returned an empty candidate set only
                        // when disjoint): report the cap bound so
                        // advancement stops short, never past.
                        // Fully disjoint: cliff edge, no terrain.
                        let max_x = terrain.origin_xz_m[0]
                            + (terrain.cols - 1) as f64 * terrain.spacing_xz_m[0];
                        let max_z = terrain.origin_xz_m[1]
                            + (terrain.rows - 1) as f64 * terrain.spacing_xz_m[1];
                        let overlaps = bounds.min.x <= max_x
                            && bounds.max.x >= terrain.origin_xz_m[0]
                            && bounds.min.z <= max_z
                            && bounds.max.z >= terrain.origin_xz_m[1];
                        if overlaps {
                            (radius, fallback_normal, position - fallback_normal * radius)
                        } else {
                            (f64::INFINITY, DVec3::Y, position)
                        }
                    }
                },
            }
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::RigidShape;
    use glam::DQuat;

    fn placed(shape: RigidShape, position: DVec3) -> PlacedShape {
        PlacedShape::new(shape, position, DQuat::IDENTITY).expect("placed shape")
    }

    /// R8 gate (band stated before measuring): a sphere of radius
    /// 0.1 m at 100 m/s with dt = 1/60 s (displacement 1.667 m)
    /// against a wall 0.02 m thick — the analytic time of impact
    /// is at fraction (1.0 - 0.11) / 1.667 = 0.534 of the step,
    /// and the sweep must report it within +-0.01, converged, with
    /// the normal pointing back at the sphere.
    #[test]
    fn fast_sphere_thin_wall_time_of_impact() {
        let sphere = placed(
            RigidShape::Sphere {
                radius_m: 0.1,
                shell: false,
            },
            DVec3::new(-1.0, 0.0, 0.0),
        );
        let wall = placed(
            RigidShape::Box {
                half_extents_m: [0.01, 2.0, 2.0],
                margin_m: 0.0,
            },
            DVec3::ZERO,
        );
        let displacement = DVec3::new(100.0 / 60.0, 0.0, 0.0);
        let hit = sweep_shape(&sphere, displacement, &wall)
            .expect("sweep")
            .expect("must hit the wall");
        let analytic = 0.89 / (100.0 / 60.0);
        assert!(
            (hit.fraction - analytic).abs() <= 0.01,
            "fraction {} vs analytic {analytic}",
            hit.fraction
        );
        assert!(hit.converged);
        assert!(
            (hit.normal + DVec3::X).length() < 1e-9,
            "normal {}",
            hit.normal
        );
        // Contact centre is at x = -0.11, on the incident side.
        let contact_x = -1.0 + displacement.x * hit.fraction;
        assert!((contact_x + 0.11).abs() <= 0.01, "contact x {contact_x}");
    }

    #[test]
    fn sweep_miss_and_separating_and_already_touching() {
        let sphere = placed(
            RigidShape::Sphere {
                radius_m: 0.1,
                shell: false,
            },
            DVec3::new(-1.0, 3.0, 0.0),
        );
        let wall = placed(
            RigidShape::Box {
                half_extents_m: [0.01, 2.0, 2.0],
                margin_m: 0.0,
            },
            DVec3::ZERO,
        );
        // Passes over the wall: no hit.
        assert!(sweep_shape(&sphere, DVec3::new(2.0, 0.0, 0.0), &wall)
            .expect("sweep")
            .is_none());
        // Moving away: no hit.
        let near = placed(
            RigidShape::Sphere {
                radius_m: 0.1,
                shell: false,
            },
            DVec3::new(-0.5, 0.0, 0.0),
        );
        assert!(sweep_shape(&near, DVec3::new(-2.0, 0.0, 0.0), &wall)
            .expect("sweep")
            .is_none());
        // Already touching: hit at fraction 0.
        let touching = placed(
            RigidShape::Sphere {
                radius_m: 0.1,
                shell: false,
            },
            DVec3::new(-0.11, 0.0, 0.0),
        );
        let hit = sweep_shape(&touching, DVec3::new(1.0, 0.0, 0.0), &wall)
            .expect("sweep")
            .expect("touching hit");
        assert_eq!(hit.fraction, 0.0);
        // Zero displacement, separated: no hit. Non-finite: refused.
        assert!(sweep_shape(&near, DVec3::ZERO, &wall)
            .expect("sweep")
            .is_none());
        assert!(matches!(
            sweep_shape(&near, DVec3::new(f64::NAN, 0.0, 0.0), &wall),
            Err(RigidError::BadSweep { .. })
        ));
    }

    #[test]
    fn sweep_against_plane_and_mesh_and_terrain() {
        // Sphere falling fast onto a ground plane.
        let sphere = placed(
            RigidShape::Sphere {
                radius_m: 0.5,
                shell: false,
            },
            DVec3::new(0.0, 2.0, 0.0),
        );
        let ground = placed(
            RigidShape::Plane {
                normal: [0.0, 1.0, 0.0],
                offset_m: 0.0,
            },
            DVec3::ZERO,
        );
        let hit = sweep_shape(&sphere, DVec3::new(0.0, -3.0, 0.0), &ground)
            .expect("sweep")
            .expect("plane hit");
        // Gap 1.5 of 3.0 displacement: fraction 0.5.
        assert!((hit.fraction - 0.5).abs() <= 0.01, "{}", hit.fraction);
        assert!((hit.normal - DVec3::Y).length() < 1e-9);

        // Sphere vs mesh ground quad.
        let mesh = TriangleMesh::new(
            "ground",
            vec![
                [-5.0, 0.0, -5.0],
                [5.0, 0.0, -5.0],
                [5.0, 0.0, 5.0],
                [-5.0, 0.0, 5.0],
            ],
            vec![[0, 2, 1], [0, 3, 2]],
        )
        .expect("mesh");
        let hit = sweep_sphere_mesh(
            DVec3::new(0.0, 2.0, 0.0),
            0.5,
            DVec3::new(0.0, -3.0, 0.0),
            &mesh,
        )
        .expect("sweep")
        .expect("mesh hit");
        assert!((hit.fraction - 0.5).abs() <= 0.01, "{}", hit.fraction);

        // Sphere vs flat terrain.
        let terrain =
            Heightfield::new([-5.0, -5.0], [1.0, 1.0], 11, 11, vec![0.0; 121]).expect("terrain");
        let hit = sweep_sphere_terrain(
            DVec3::new(0.0, 2.0, 0.0),
            0.5,
            DVec3::new(0.0, -3.0, 0.0),
            &terrain,
        )
        .expect("sweep")
        .expect("terrain hit");
        assert!((hit.fraction - 0.5).abs() <= 0.01, "{}", hit.fraction);
    }
    /// Cycle 10 gate 3 (exactness): the dense-mesh oracle
    /// branch-and-bound prune and signed-path shortcut return
    /// the identical hit the unpruned oracle returned on a
    /// triangulated ground grid (n=64, 8192 triangles; values
    /// recorded from the pre-prune baseline probe). Candidate
    /// window holds ~390 triangles; the prune is exact, so
    /// fraction/normal/witness/iterations are bit-identical,
    /// only the cost changes (measured in the worker report).
    #[test]
    fn dense_mesh_sweep_prune_is_exact() {
        let n = 64usize;
        let mut vertices = Vec::new();
        for row in 0..=n {
            for col in 0..=n {
                let x = -2.0 + 4.0 * col as f64 / n as f64;
                let z = -2.0 + 4.0 * row as f64 / n as f64;
                let h = if (row + col) % 2 == 0 { 0.0 } else { 0.001 };
                vertices.push([x, h, z]);
            }
        }
        let mut triangles = Vec::new();
        for row in 0..n {
            for col in 0..n {
                let a = (row * (n + 1) + col) as u32;
                let b = a + 1;
                let c = a + (n + 1) as u32;
                let d = c + 1;
                triangles.push([a, c, b]);
                triangles.push([b, c, d]);
            }
        }
        let mesh = TriangleMesh::new("dense", vertices, triangles).expect("dense mesh");
        let motion = ShapeMotion {
            placed: placed(
                RigidShape::Box {
                    half_extents_m: [0.1; 3],
                    margin_m: 0.0,
                },
                DVec3::new(0.0, 0.3, 0.0),
            ),
            velocity_m_s: DVec3::new(10.0, -20.0, 0.0),
            angular_velocity_rad_s: DVec3::new(0.0, 0.0, 5.0),
        };
        let hit = sweep_shape_mesh(&motion, 1.0 / 60.0, &mesh)
            .expect("sweep")
            .expect("must hit");
        assert_eq!(hit.fraction, 0.5827897095458484);
        assert_eq!(hit.normal, DVec3::Y);
        assert_eq!(
            hit.point_m,
            DVec3::new(0.002104198955848652, 0.001, -0.06460419895584865)
        );
        assert_eq!(hit.iterations, 10);
        assert!(hit.converged);
    }
}
