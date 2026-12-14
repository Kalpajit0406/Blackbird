//! Narrowphase collision queries (step R2): GJK distance/intersection
//! plus EPA penetration on the R1 core+margin contract, with an analytic
//! path for pairs involving the infinite plane.
//!
//! Implemented clean-room from the published literature: the
//! Gilbert–Johnson–Keerthi distance algorithm (Gilbert, Johnson &
//! Keerthi, 1988) in the support-mapping form described by van den
//! Bergen and by Catto, and the Expanding Polytope Algorithm for
//! penetration depth (van den Bergen). No engine source was consulted.
//!
//! ## Conventions
//!
//! - A query takes two [`PlacedShape`]s, A and B, in world space and
//!   answers one [`NarrowphaseResult`]. The `normal` points **from A
//!   toward B**: it is the direction B must move to separate from A
//!   (and A must move the opposite way). Swapping A and B flips the
//!   normal and swaps the witnesses; the signed distance is unchanged.
//! - `signed_distance_m` is the physical gap: positive when the shapes
//!   are separated by that many metres, zero when touching, negative
//!   when penetrating (magnitude = penetration depth, the smallest
//!   translation of B along `normal` that separates the pair).
//! - `witness_a_m` / `witness_b_m` are the closest surface points on A
//!   and B. When separated, `witness_b - witness_a` is
//!   `normal * signed_distance_m`; when penetrating the witnesses cross
//!   over by the depth along the same line.
//! - `core_signed_distance_m` is the same quantity for the cores alone
//!   (R1 core+margin semantics): the physical signed distance is
//!   `core_signed_distance_m - margin_a - margin_b`. GJK/EPA run on the
//!   cores via `support_core`, which is the numerically robust part of
//!   the contract — a sphere core is a point and a capsule core is a
//!   segment, so most pairs never need EPA at all: their penetration
//!   comes out of the margin subtraction. EPA runs only when the cores
//!   themselves overlap, which in practice means a box core is involved.
//! - The plane is never a GJK shape (its support is unbounded). A pair
//!   with one plane takes the analytic `phi_with_normal` path: the
//!   other shape's deepest core point against the plane's signed
//!   distance. A plane–plane pair is answered only for opposite
//!   normals (a slab gap/overlap); any other plane–plane pair overlaps
//!   in an unbounded region that no translation separates, so it is
//!   refused by name ([`RigidError::PlanePlaneUnbounded`]) rather than
//!   answered with an invented depth.
//! - Deterministic: fixed initial direction, fixed candidate order in
//!   EPA seeding, no randomness, no hash iteration. Same inputs give
//!   bit-identical outputs. Iteration caps are 32 (GJK) and 128 (EPA),
//!   and the EPA polytope is capped at [`EPA_MAX_FACES`] faces;
//!   hitting a cap returns the best answer found with
//!   `converged == false`, never NaN. EPA faces are wound outward
//!   from a known interior point (the seed tetrahedron's centroid),
//!   not from the origin: at a near-touching interface the origin
//!   lies within nanometres of the Minkowski-difference boundary,
//!   faces through it wound either way under the origin test, the
//!   visible-face set fragmented, and the polytope face count grew
//!   exponentially (323,142 faces by expansion 28 at the height-16
//!   alternating-yaw tower's step 505, refresh cycle 10) — a hang
//!   inside a nominally capped loop, because the per-expansion work
//!   is quadratic in the face count. The interior point stays
//!   strictly inside every expansion, so the winding test is
//!   well-conditioned exactly where the origin test is not.
//! - Warm-start simplex reuse across steps and raycast/sweep queries
//!   are **not** built in R2 (deferred, see `DESIGN.md`): the query is
//!   stateless, which keeps it trivially deterministic; R5's manifold
//!   work is where a warm start would pay for itself.

use glam::{DQuat, DVec3};

use crate::error::RigidError;
use crate::geometry::RigidShape;

/// GJK iteration cap (take-plan R2 row).
pub const GJK_MAX_ITERATIONS: usize = 32;
/// EPA expansion cap (take-plan R2 row).
pub const EPA_MAX_ITERATIONS: usize = 128;
/// EPA polytope face cap. A closed triangulated convex polytope
/// with `V` vertices has `2V - 4` faces, and EPA adds at most one
/// vertex per expansion to the 4-vertex seed, so a well-formed
/// polytope never passes `2 * (4 + EPA_MAX_ITERATIONS) - 4 = 260`
/// faces. The cap is roughly twice that bound, allowing degenerate
/// coplanar triangulation slack; past it the polytope is
/// numerically fragmented (see the module docs) and EPA stops,
/// returning the separating-axis bound with `converged == false`
/// instead of growing without bound.
pub const EPA_MAX_FACES: usize = 512;

/// A shape placed in world space: body-space shape plus the body's
/// world position/rotation (the R0 actor-space transform).
#[derive(Debug, Clone, Copy)]
pub struct PlacedShape {
    pub shape: RigidShape,
    pub position_m: DVec3,
    pub rotation: DQuat,
}

impl PlacedShape {
    /// Builds a placed shape, refusing a degenerate shape, a non-finite
    /// position, or a zero/non-finite rotation by name. A rotation
    /// whose norm is merely off unit (accumulated float error) is
    /// normalised, not refused.
    pub fn new(shape: RigidShape, position_m: DVec3, rotation: DQuat) -> Result<Self, RigidError> {
        let placed = Self {
            shape,
            position_m,
            rotation,
        };
        placed.validate()?;
        Ok(Self {
            rotation: rotation.normalize(),
            ..placed
        })
    }

    /// Re-validates a hand-built placed shape. [`narrowphase_query`]
    /// calls this on both inputs, so struct-literal construction cannot
    /// smuggle a degenerate shape into a query.
    pub fn validate(&self) -> Result<(), RigidError> {
        self.shape.validate("<placed shape>")?;
        if !self.position_m.is_finite() {
            return Err(RigidError::BadTransform {
                detail: format!("position_m {} is not finite", self.position_m),
            });
        }
        let q = self.rotation;
        if !q.is_finite() || q.length_squared() <= 0.0 {
            return Err(RigidError::BadTransform {
                detail: format!("rotation {q} is zero or not finite"),
            });
        }
        Ok(())
    }

    /// World-space support point of the core in `direction`.
    /// `None` only for the plane (unbounded) or a non-finite direction.
    pub fn support_core_world(&self, direction: DVec3) -> Option<DVec3> {
        let local_dir = self.rotation.inverse() * direction;
        let local = self.shape.support_core(local_dir)?;
        Some(self.position_m + self.rotation * local)
    }

    /// World-space plane `(unit_normal, offset)` with the solid
    /// half-space `normal · x <= offset`, or `None` if not a plane.
    pub fn plane_world(&self) -> Option<(DVec3, f64)> {
        match self.shape {
            RigidShape::Plane { normal, offset_m } => {
                let n_local = DVec3::from_array(normal);
                let len = n_local.length();
                let n_world = self.rotation * (n_local / len);
                Some((n_world, n_world.dot(self.position_m) + offset_m / len))
            }
            _ => None,
        }
    }
}

/// The answer to one narrowphase query. See the module docs for the
/// sign and normal conventions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NarrowphaseResult {
    /// Physical signed distance [m]: `> 0` separated gap, `0` touching,
    /// `< 0` penetration depth (negated).
    pub signed_distance_m: f64,
    /// Signed distance of the cores alone [m], before the margins are
    /// subtracted: `signed_distance_m == core_signed_distance_m -
    /// margin_a - margin_b`.
    pub core_signed_distance_m: f64,
    /// Unit normal pointing from A toward B (B's separation direction).
    pub normal: DVec3,
    /// Closest surface point on A, world space [m].
    pub witness_a_m: DVec3,
    /// Closest surface point on B, world space [m].
    pub witness_b_m: DVec3,
    /// GJK iterations actually run (0 on the analytic plane path).
    pub gjk_iterations: usize,
    /// EPA expansions actually run (0 unless the cores overlapped).
    pub epa_iterations: usize,
    /// False only if an iteration cap was hit before the tolerance was
    /// met; the answer is then the best bound found, still finite.
    pub converged: bool,
}

impl NarrowphaseResult {
    /// Penetration depth [m]: positive when penetrating, else 0.
    pub fn penetration_m(&self) -> f64 {
        (-self.signed_distance_m).max(0.0)
    }

    /// Separation gap [m]: positive when separated, else 0.
    pub fn separation_m(&self) -> f64 {
        self.signed_distance_m.max(0.0)
    }

    /// Whether the shapes touch or overlap (signed distance `<= 0`).
    pub fn is_contact(&self) -> bool {
        self.signed_distance_m <= 0.0
    }
}

/// Runs one narrowphase query between placed shapes A and B.
///
/// Bounded pairs (sphere/box/capsule) go through GJK on the cores, with
/// EPA when the cores overlap. A pair involving a plane takes the
/// analytic path. Invalid inputs are refused by name; the only other
/// refusal is an unbounded plane–plane overlap.
pub fn narrowphase_query(
    a: &PlacedShape,
    b: &PlacedShape,
) -> Result<NarrowphaseResult, RigidError> {
    a.validate()?;
    b.validate()?;
    match (a.plane_world(), b.plane_world()) {
        (Some(pa), Some(pb)) => plane_plane_query(pa, pb),
        (Some(plane), None) => Ok(shape_plane_query(b, plane, true)),
        (None, Some(plane)) => Ok(shape_plane_query(a, plane, false)),
        (None, None) => Ok(gjk_epa_query(a, b)),
    }
}

/// Analytic shape–plane query. `plane_is_a` orients the result: the
/// normal always points from A toward B.
fn shape_plane_query(
    shape: &PlacedShape,
    plane: (DVec3, f64),
    plane_is_a: bool,
) -> NarrowphaseResult {
    let (n, offset) = plane;
    // Deepest core point of the shape into the plane, and its signed
    // distance to the plane surface. The physical surface is the core
    // swept by the margin, so the physical signed distance subtracts
    // the margin (the plane's own margin is 0).
    let core_point = shape
        .support_core_world(-n)
        .expect("bounded shape support is always defined");
    let core_signed = n.dot(core_point) - offset;
    let margin = shape.shape.margin_m();
    let signed = core_signed - margin;
    let shape_witness = core_point - n * margin;
    let plane_witness = shape_witness - n * signed;
    if plane_is_a {
        NarrowphaseResult {
            signed_distance_m: signed,
            core_signed_distance_m: core_signed,
            normal: n,
            witness_a_m: plane_witness,
            witness_b_m: shape_witness,
            gjk_iterations: 0,
            epa_iterations: 0,
            converged: true,
        }
    } else {
        NarrowphaseResult {
            signed_distance_m: signed,
            core_signed_distance_m: core_signed,
            normal: -n,
            witness_a_m: shape_witness,
            witness_b_m: plane_witness,
            gjk_iterations: 0,
            epa_iterations: 0,
            converged: true,
        }
    }
}

/// Plane–plane: only opposite normals have a finite answer (the slab
/// between the two surfaces). Everything else overlaps unboundedly.
fn plane_plane_query(
    (na, offset_a): (DVec3, f64),
    (nb, offset_b): (DVec3, f64),
) -> Result<NarrowphaseResult, RigidError> {
    if na.dot(nb) > -1.0 + 1e-9 {
        return Err(RigidError::PlanePlaneUnbounded);
    }
    // In A's normal frame: A is `na·x <= offset_a`, B (normal ≈ -na)
    // is `na·x >= -offset_b`. The gap is B's surface minus A's.
    let signed = -offset_b - offset_a;
    Ok(NarrowphaseResult {
        signed_distance_m: signed,
        core_signed_distance_m: signed,
        normal: na,
        witness_a_m: na * offset_a,
        witness_b_m: na * (-offset_b),
        gjk_iterations: 0,
        epa_iterations: 0,
        converged: true,
    })
}

/// One support point of the Minkowski difference `D = B_core ⊖ A_core`,
/// carrying the witness pair it came from: `diff == witness_b -
/// witness_a` for core surface points.
#[derive(Debug, Clone, Copy)]
struct SupportPoint {
    diff: DVec3,
    witness_a: DVec3,
    witness_b: DVec3,
}

fn support_difference(a: &PlacedShape, b: &PlacedShape, direction: DVec3) -> SupportPoint {
    let witness_b = b
        .support_core_world(direction)
        .expect("bounded shape support is always defined");
    let witness_a = a
        .support_core_world(-direction)
        .expect("bounded shape support is always defined");
    SupportPoint {
        diff: witness_b - witness_a,
        witness_a,
        witness_b,
    }
}

/// Closest point to the origin on the convex hull of `points`, with
/// barycentric weights and the indices of the supporting subset.
///
/// Every subset (at most 2^5 - 1 for a GJK simplex) is solved in its
/// affine hull via the Gram system and kept only if the weights are
/// non-negative — Johnson's subalgorithm by enumeration, which is
/// small, exact, and deterministic at this size. Ties prefer the
/// larger subset so EPA seeding keeps the most information.
fn closest_on_simplex(points: &[SupportPoint]) -> (DVec3, Vec<f64>, Vec<usize>) {
    let n = points.len();
    let mut best: Option<(f64, Vec<f64>, Vec<usize>, DVec3)> = None;
    for mask in 1..(1usize << n) {
        let idx: Vec<usize> = (0..n).filter(|i| mask & (1 << i) != 0).collect();
        let Some(weights) = affine_closest_weights(points, &idx) else {
            continue;
        };
        if weights.iter().any(|w| *w < -1e-10) {
            continue;
        }
        let weights: Vec<f64> = weights.iter().map(|w| w.max(0.0)).collect();
        let sum: f64 = weights.iter().sum();
        if sum <= 0.0 {
            continue;
        }
        let weights: Vec<f64> = weights.iter().map(|w| w / sum).collect();
        let v: DVec3 = idx
            .iter()
            .zip(&weights)
            .map(|(i, w)| points[*i].diff * *w)
            .sum();
        let dist_sq = v.length_squared();
        let better = match &best {
            None => true,
            Some((best_sq, _, best_idx, _)) => {
                dist_sq < *best_sq - 1e-24
                    || ((dist_sq - *best_sq).abs() <= 1e-24 && idx.len() > best_idx.len())
            }
        };
        if better {
            best = Some((dist_sq, weights, idx, v));
        }
    }
    let (_, weights, idx, v) = best.expect("a single point subset always solves");
    (v, weights, idx)
}

/// Barycentric weights of the point in the affine hull of `idx` closest
/// to the origin, or `None` if the subset is affinely degenerate
/// (singular Gram system — a smaller subset covers that case).
fn affine_closest_weights(points: &[SupportPoint], idx: &[usize]) -> Option<Vec<f64>> {
    let k = idx.len();
    if k == 1 {
        return Some(vec![1.0]);
    }
    // Solve [G 1; 1ᵀ 0] [w; λ] = [0; 1], G_ij = p_i · p_j.
    let m = k + 1;
    let mut mat = vec![vec![0.0; m + 1]; m];
    for (i, &pi) in idx.iter().enumerate() {
        for (j, &pj) in idx.iter().enumerate() {
            mat[i][j] = points[pi].diff.dot(points[pj].diff);
        }
        mat[i][k] = 1.0;
        mat[k][i] = 1.0;
    }
    mat[k][k] = 0.0;
    mat[k][m] = 1.0;
    let sol = solve_linear(&mut mat, m)?;
    Some(sol[..k].to_vec())
}

/// Gaussian elimination with partial pivoting on an `m × (m+1)`
/// augmented matrix. `None` if a pivot is numerically zero relative to
/// the matrix scale.
fn solve_linear(mat: &mut [Vec<f64>], m: usize) -> Option<Vec<f64>> {
    let scale = mat
        .iter()
        .flat_map(|row| row[..m].iter())
        .fold(0.0_f64, |acc, v| acc.max(v.abs()))
        .max(1.0);
    for col in 0..m {
        let pivot = (col..m).max_by(|&r1, &r2| {
            mat[r1][col]
                .abs()
                .partial_cmp(&mat[r2][col].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if mat[pivot][col].abs() <= 1e-14 * scale {
            return None;
        }
        mat.swap(col, pivot);
        let inv = 1.0 / mat[col][col];
        let pivot_row = mat[col].clone();
        for (row_index, row) in mat.iter_mut().enumerate().take(m) {
            if row_index != col && row[col] != 0.0 {
                let factor = row[col] * inv;
                for (c, cell) in row.iter_mut().enumerate().skip(col) {
                    *cell -= pivot_row[c] * factor;
                }
            }
        }
    }
    Some((0..m).map(|i| mat[i][m] / mat[i][i]).collect())
}

/// GJK distance on the cores, EPA if the cores overlap, margins
/// subtracted at the end. Both shapes are bounded here.
fn gjk_epa_query(a: &PlacedShape, b: &PlacedShape) -> NarrowphaseResult {
    let margin_a = a.shape.margin_m();
    let margin_b = b.shape.margin_m();
    let centre_delta = b.position_m - a.position_m;
    let scale = (centre_delta.length() + margin_a + margin_b).max(1.0);
    let tol = 1e-11 * scale;

    let initial_direction = if centre_delta.length_squared() > 0.0 {
        centre_delta
    } else {
        DVec3::X
    };
    let mut simplex = vec![support_difference(a, b, initial_direction)];
    let mut gjk_iterations = 0;
    let mut converged = false;
    let mut v = DVec3::ZERO;
    let mut weights = vec![1.0];

    for iteration in 1..=GJK_MAX_ITERATIONS {
        gjk_iterations = iteration;
        let (closest, w, subset) = closest_on_simplex(&simplex);
        v = closest;
        weights = w;
        // Keep only the supporting subset for the next round.
        simplex = subset.iter().map(|&i| simplex[i]).collect();
        let dist = v.length();
        if dist <= tol {
            // Origin in (or on) the core difference: cores touch or
            // overlap. EPA decides the depth; touching and
            // lower-dimensional cores fall back inside EPA seeding.
            converged = true;
            break;
        }
        let candidate = support_difference(a, b, -v);
        // Duality gap: the true core distance lies in
        // [v̂·candidate, |v|]. A closed gap is the exact distance.
        let gap = dist - (v / dist).dot(candidate.diff);
        let duplicate = simplex
            .iter()
            .any(|p| (p.diff - candidate.diff).length() <= tol);
        if gap <= 1e-10 * scale || duplicate {
            converged = true;
            break;
        }
        simplex.push(candidate);
        if iteration == GJK_MAX_ITERATIONS {
            // Cap hit: answer with the current closest point (an upper
            // bound on the distance), flagged not converged.
            let (closest, w, subset) = closest_on_simplex(&simplex);
            v = closest;
            weights = w;
            simplex = subset.iter().map(|&i| simplex[i]).collect();
        }
    }

    let core_dist = v.length();
    if core_dist > tol {
        // Separated cores (the physical shapes may still penetrate
        // through their margins — the subtraction below decides).
        let normal = v / core_dist;
        let (core_a, core_b) = simplex_witnesses(&simplex, &weights);
        return NarrowphaseResult {
            signed_distance_m: core_dist - margin_a - margin_b,
            core_signed_distance_m: core_dist,
            normal,
            witness_a_m: core_a + normal * margin_a,
            witness_b_m: core_b - normal * margin_b,
            gjk_iterations,
            epa_iterations: 0,
            converged,
        };
    }

    // Cores touch or overlap: EPA for the core penetration depth.
    // Cross-check against the separating-axis bound first: for
    // any axis, translating B along it by `-separation(axis)`
    // separates the cores, so the true depth never exceeds
    // `-best_separation` over the candidate axes. At an exact
    // face touch the origin lies on the Minkowski-difference
    // boundary, EPA's seed tetrahedron contains it only
    // marginally, and EPA intermittently reports a depth of
    // order the body size for touching boxes (measured 1.069 m
    // at a resting 1000:1 stack interface, refresh cycle 6) —
    // which the position solve then pushes out as a teleport.
    // When the bound says the cores are at most touching, the
    // bound is the answer and EPA does not run. The 1e-8
    // relative threshold also covers the near-touching case
    // where EPA returns a diagonal face normal at nanometre
    // depth: contact-point generation amplifies a diagonal
    // normal into a fake ~body-size point depth (measured
    // 0.80 m at 7 nm signed depth, refresh cycle 6), while the
    // bound axis is the true face normal.
    let (bound_axis, bound_separation) = touching_axis(a, b, centre_delta);
    if bound_separation >= -1e-8 * scale {
        let (core_a, core_b) = simplex_witnesses(&simplex, &weights);
        let depth_core = (-bound_separation).max(0.0);
        return NarrowphaseResult {
            signed_distance_m: -depth_core - margin_a - margin_b,
            core_signed_distance_m: -depth_core,
            normal: bound_axis,
            witness_a_m: core_a + bound_axis * margin_a,
            witness_b_m: core_b - bound_axis * margin_b,
            gjk_iterations,
            epa_iterations: 0,
            converged,
        };
    }
    let (core_a, core_b) = simplex_witnesses(&simplex, &weights);
    let epa = epa_penetration(a, b, &simplex, scale);
    let (depth_core, normal, core_a, core_b, epa_iterations, epa_converged) = match epa {
        EpaOutcome::Solved(depth, normal, core_a, core_b, iterations, converged) => {
            if depth <= 1e-8 * scale {
                // Exactly touching cores: the origin lies on the
                // difference boundary and EPA's closest face is an
                // arbitrary face through the origin — for two
                // face-touching boxes it returned a diagonal normal,
                // which starved the R5 stack support impulse. The
                // contact normal at zero depth is the separating
                // axis with the largest (least negative) separation.
                let normal = touching_normal(a, b, centre_delta);
                (depth, normal, core_a, core_b, iterations, converged)
            } else if depth > -bound_separation + 1e-9 * scale {
                // EPA depth past the separating-axis bound is
                // geometrically impossible (see above); the bound
                // and its axis are the honest answer.
                (
                    (-bound_separation).max(0.0),
                    bound_axis,
                    core_a,
                    core_b,
                    iterations,
                    converged,
                )
            } else {
                (depth, normal, core_a, core_b, iterations, converged)
            }
        }
        EpaOutcome::WorkCapExceeded(iterations) => {
            // The polytope fragmented past EPA_MAX_FACES (module
            // docs): the separating-axis bound is a valid
            // separating translation along its axis, so it is the
            // honest bounded answer, flagged not converged.
            (
                (-bound_separation).max(0.0),
                bound_axis,
                core_a,
                core_b,
                iterations,
                false,
            )
        }
        EpaOutcome::NoTetrahedron => {
            // No tetrahedron exists in the difference: the cores are
            // lower-dimensional (point/segment cores touching or
            // crossing) or exactly touching, so the core depth is 0
            // and the physical depth is the margin sum. The normal
            // is the touching separating axis (centre direction for
            // non-box shapes, +Y when concentric).
            let normal = touching_normal(a, b, centre_delta);
            (0.0, normal, core_a, core_b, 0, true)
        }
    };
    NarrowphaseResult {
        signed_distance_m: -depth_core - margin_a - margin_b,
        core_signed_distance_m: -depth_core,
        normal,
        witness_a_m: core_a + normal * margin_a,
        witness_b_m: core_b - normal * margin_b,
        gjk_iterations,
        epa_iterations,
        converged: converged && epa_converged,
    }
}

/// Contact normal for exactly-touching cores (zero core depth):
/// the candidate separating axis with the largest separation
/// `centre_delta·axis - extent_a(axis) - extent_b(axis)` (closest
/// to zero from below at a touch). Candidates are the face axes of
/// any box involved (both signs) plus the centre direction; for
/// sphere/capsule pairs that reduces to the centre direction, and
/// concentric shapes fall back to +Y. Deterministic: candidates
/// are evaluated in a fixed order and ties keep the earliest.
fn touching_normal(a: &PlacedShape, b: &PlacedShape, centre_delta: DVec3) -> DVec3 {
    touching_axis(a, b, centre_delta).0
}

/// The candidate axis with the largest core separation and that
/// separation [m]: positive when the cores are separated along
/// it, zero at a touch, negative by the overlap along it. The
/// true core depth never exceeds `-separation` (translating B
/// along the axis by that much separates the cores), which is
/// the bound `gjk_epa_query` cross-checks EPA against.
fn touching_axis(a: &PlacedShape, b: &PlacedShape, centre_delta: DVec3) -> (DVec3, f64) {
    fn extent(placed: &PlacedShape, axis: DVec3) -> f64 {
        match placed.support_core_world(axis) {
            Some(point) => (point - placed.position_m).dot(axis),
            None => 0.0,
        }
    }
    let mut candidates: Vec<DVec3> = Vec::new();
    for placed in [a, b] {
        if matches!(placed.shape, RigidShape::Box { .. }) {
            for local_axis in [DVec3::X, DVec3::Y, DVec3::Z] {
                let axis = placed.rotation * local_axis;
                candidates.push(axis);
                candidates.push(-axis);
            }
        }
    }
    if centre_delta.length_squared() > 0.0 {
        candidates.push(centre_delta.normalize());
    }
    let mut best: Option<(DVec3, f64)> = None;
    for axis in candidates {
        let separation = centre_delta.dot(axis) - extent(a, axis) - extent(b, axis);
        if best.is_none_or(|(_, best_separation)| separation > best_separation) {
            best = Some((axis, separation));
        }
    }
    match best {
        Some((axis, separation)) => (axis.normalize(), separation),
        None => (DVec3::Y, -extent(a, DVec3::Y) - extent(b, DVec3::Y)),
    }
}

fn simplex_witnesses(simplex: &[SupportPoint], weights: &[f64]) -> (DVec3, DVec3) {
    let mut a = DVec3::ZERO;
    let mut b = DVec3::ZERO;
    for (point, w) in simplex.iter().zip(weights) {
        a += point.witness_a * *w;
        b += point.witness_b * *w;
    }
    (a, b)
}

/// Outcome of one EPA run. `Solved` carries `(depth_core,
/// separation_normal, core_witness_a, core_witness_b, expansions,
/// converged)`. `NoTetrahedron`: the Minkowski difference has no
/// tetrahedron containing the origin (touching or
/// lower-dimensional cores — depth 0, handled by the caller).
/// `WorkCapExceeded(expansions)`: the polytope passed
/// [`EPA_MAX_FACES`] faces; the caller answers with the
/// separating-axis bound instead.
enum EpaOutcome {
    Solved(f64, DVec3, DVec3, DVec3, usize, bool),
    NoTetrahedron,
    WorkCapExceeded(usize),
}

/// EPA: smallest translation separating the cores. See
/// [`EpaOutcome`] for the three ways it can end.
fn epa_penetration(
    a: &PlacedShape,
    b: &PlacedShape,
    seed: &[SupportPoint],
    scale: f64,
) -> EpaOutcome {
    // Candidate vertices: the GJK simplex plus support points in the
    // 26 axis/diagonal directions, deduplicated. The initial polytope
    // is the largest-volume tetrahedron of candidates that contains
    // the origin — deterministic, and robust for the box-core cases
    // EPA actually runs on, where support points are corners.
    let mut candidates: Vec<SupportPoint> = seed.to_vec();
    for dir in candidate_directions() {
        let point = support_difference(a, b, dir);
        if candidates
            .iter()
            .all(|p| (p.diff - point.diff).length() > 1e-12 * scale)
        {
            candidates.push(point);
        }
    }
    let Some(tetra) = largest_origin_tetrahedron(&candidates, scale) else {
        return EpaOutcome::NoTetrahedron;
    };
    let mut vertices: Vec<SupportPoint> = tetra.iter().map(|&i| candidates[i]).collect();
    // Known interior point: the seed tetrahedron's centroid. It is
    // strictly inside the seed (non-degenerate volume) and stays
    // inside every expansion (each expansion only adds a point
    // outside visible faces), so winding faces outward from it —
    // outward ⟺ normal · (face_point - interior) >= 0 — is
    // well-conditioned even when the origin lies on the difference
    // boundary, where winding from the origin flips arbitrarily
    // and the face count explodes (module docs).
    let interior = vertices.iter().map(|v| v.diff).sum::<DVec3>() * 0.25;
    let mut faces: Vec<[usize; 3]> = vec![[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]];
    for face in &mut faces {
        orient_face(&vertices, face, interior);
    }

    let tol = 1e-11 * scale;
    let mut expansions = 0;
    let mut converged = false;
    let mut closest_face = faces[0];
    let mut closest_normal = DVec3::X;
    let mut closest_dist = f64::INFINITY;
    for iteration in 1..=EPA_MAX_ITERATIONS {
        if faces.len() > EPA_MAX_FACES {
            return EpaOutcome::WorkCapExceeded(expansions);
        }
        // Closest face to the origin; ties keep the earliest face.
        closest_dist = f64::INFINITY;
        for face in &faces {
            let Some((normal, dist)) = face_normal_dist(&vertices, face) else {
                continue;
            };
            if dist < closest_dist {
                closest_dist = dist;
                closest_normal = normal;
                closest_face = *face;
            }
        }
        if !closest_dist.is_finite() {
            return EpaOutcome::NoTetrahedron;
        }
        let candidate = support_difference(a, b, closest_normal);
        let support_dist = closest_normal.dot(candidate.diff);
        if support_dist - closest_dist <= 1e-10 * scale {
            converged = true;
            break;
        }
        if vertices
            .iter()
            .any(|v| (v.diff - candidate.diff).length() <= 1e-12 * scale)
        {
            // The support point is already a polytope vertex, so
            // expanding adds no geometry; the polytope is
            // numerically inconsistent with the support function.
            // Accept the current closest face, flagged honestly.
            break;
        }
        expansions = iteration;
        // Remove faces visible from the new point; stitch the horizon.
        let visible: Vec<bool> = faces
            .iter()
            .map(|face| match face_normal_dist(&vertices, face) {
                Some((normal, dist)) => normal.dot(candidate.diff) > dist + tol,
                None => false,
            })
            .collect();
        if !visible.iter().any(|v| *v) {
            // Numerically stuck: accept the current closest face.
            converged = true;
            break;
        }
        // Horizon edges: directed edges of visible faces whose
        // reverse has not been seen, cancelling in pairs. The
        // cancellation is the same sequential rule as a linear
        // search of the horizon list (same surviving edge
        // multiset; duplicate-edge survivors may sit at the
        // earlier pending position), but indexed by a BTreeMap
        // of pending positions
        // so the per-expansion cost is O(E log E), not O(E^2) in
        // the face count — the quadratic term is what turned a
        // fragmented polytope into a minutes-long hang.
        let mut horizon: Vec<Option<(usize, usize)>> = Vec::new();
        let mut pending: std::collections::BTreeMap<(usize, usize), Vec<usize>> =
            std::collections::BTreeMap::new();
        for (face, is_visible) in faces.iter().zip(&visible) {
            if !is_visible {
                continue;
            }
            for edge in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
                if let Some(positions) = pending.get_mut(&(edge.1, edge.0)) {
                    if let Some(pos) = positions.pop() {
                        horizon[pos] = None;
                        continue;
                    }
                }
                pending.entry(edge).or_default().push(horizon.len());
                horizon.push(Some(edge));
            }
        }
        let horizon: Vec<(usize, usize)> = horizon.into_iter().flatten().collect();
        let mut kept: Vec<[usize; 3]> = faces
            .iter()
            .zip(&visible)
            .filter(|(_, v)| !**v)
            .map(|(face, _)| *face)
            .collect();
        let new_index = vertices.len();
        vertices.push(candidate);
        for edge in horizon {
            let mut face = [edge.0, edge.1, new_index];
            orient_face(&vertices, &mut face, interior);
            kept.push(face);
        }
        faces = kept;
        if iteration == EPA_MAX_ITERATIONS {
            // Recompute the closest face of the final polytope below.
            closest_dist = f64::INFINITY;
            for face in &faces {
                let Some((normal, dist)) = face_normal_dist(&vertices, face) else {
                    continue;
                };
                if dist < closest_dist {
                    closest_dist = dist;
                    closest_normal = normal;
                    closest_face = *face;
                }
            }
        }
    }
    if !closest_dist.is_finite() {
        return EpaOutcome::NoTetrahedron;
    }
    // Witnesses: barycentric combination of the closest face's support
    // pairs at the projection of the origin onto the face plane.
    let projection = closest_normal * closest_dist;
    let weights = triangle_barycentric(
        vertices[closest_face[0]].diff,
        vertices[closest_face[1]].diff,
        vertices[closest_face[2]].diff,
        projection,
    );
    let mut core_a = DVec3::ZERO;
    let mut core_b = DVec3::ZERO;
    for (vertex, w) in closest_face.iter().zip(weights) {
        core_a += vertices[*vertex].witness_a * w;
        core_b += vertices[*vertex].witness_b * w;
    }
    // The closest face point is `witness_b - witness_a` on the
    // boundary of the difference; B separates by moving opposite to
    // it (see module docs), so the separation normal is its negation.
    // A zero depth (touching cores) keeps the face normal's negation
    // as the separation direction, which is still well defined.
    EpaOutcome::Solved(
        closest_dist.max(0.0),
        -closest_normal,
        core_a,
        core_b,
        expansions,
        converged,
    )
}

/// The 26 deterministic EPA seed directions: axes, edge diagonals, and
/// corner diagonals.
fn candidate_directions() -> Vec<DVec3> {
    let mut dirs = Vec::new();
    for x in [-1.0, 0.0, 1.0] {
        for y in [-1.0, 0.0, 1.0] {
            for z in [-1.0, 0.0, 1.0] {
                if x != 0.0 || y != 0.0 || z != 0.0 {
                    dirs.push(DVec3::new(x, y, z));
                }
            }
        }
    }
    dirs
}

/// Largest-volume tetrahedron of candidate points containing the
/// origin (barycentric weights all non-negative), by exhaustive
/// combination in candidate order. `None` if no such tetrahedron has
/// non-degenerate volume.
fn largest_origin_tetrahedron(candidates: &[SupportPoint], scale: f64) -> Option<[usize; 4]> {
    let n = candidates.len();
    let mut best: Option<(f64, [usize; 4])> = None;
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                for l in (k + 1)..n {
                    let idx = [i, j, k, l];
                    let p: Vec<DVec3> = idx.iter().map(|&t| candidates[t].diff).collect();
                    let volume = ((p[1] - p[0]).cross(p[2] - p[0])).dot(p[3] - p[0]).abs() / 6.0;
                    if volume <= 1e-14 * scale.powi(3) {
                        continue;
                    }
                    if best.is_some_and(|(best_volume, _)| volume <= best_volume) {
                        continue;
                    }
                    // Barycentric weights of the origin: solve
                    // [p_i; 1] w = [0; 1].
                    let mut mat = vec![vec![0.0; 5]; 4];
                    for (col, point) in p.iter().enumerate() {
                        mat[0][col] = point.x;
                        mat[1][col] = point.y;
                        mat[2][col] = point.z;
                        mat[3][col] = 1.0;
                    }
                    mat[3][4] = 1.0;
                    let Some(weights) = solve_linear(&mut mat, 4) else {
                        continue;
                    };
                    if weights.iter().all(|w| *w >= -1e-9) {
                        best = Some((volume, idx));
                    }
                }
            }
        }
    }
    best.map(|(_, idx)| idx)
}

/// Winds `face` so its normal points away from `interior`, a
/// point strictly inside the polytope (the seed tetrahedron's
/// centroid — see `epa_penetration`). Winding from the origin
/// instead is ill-conditioned when the origin lies on the
/// Minkowski-difference boundary: a face through the origin has
/// `normal · face_point ≈ 0` and winds either way, fragmenting
/// the visible set and exploding the face count.
fn orient_face(vertices: &[SupportPoint], face: &mut [usize; 3], interior: DVec3) {
    let a = vertices[face[0]].diff;
    let normal = (vertices[face[1]].diff - a).cross(vertices[face[2]].diff - a);
    if normal.dot(a - interior) < 0.0 {
        face.swap(1, 2);
    }
}

/// Outward unit normal and origin distance of a face, or `None` for a
/// degenerate (zero-area) face.
fn face_normal_dist(vertices: &[SupportPoint], face: &[usize; 3]) -> Option<(DVec3, f64)> {
    let a = vertices[face[0]].diff;
    let normal = (vertices[face[1]].diff - a).cross(vertices[face[2]].diff - a);
    let len = normal.length();
    if len <= 0.0 || !len.is_finite() {
        return None;
    }
    let normal = normal / len;
    Some((normal, normal.dot(a)))
}

/// Barycentric weights of `point` in triangle `a, b, c`, clamped to
/// the triangle and renormalised (the projection of the origin onto a
/// closest EPA face lies inside it up to float error).
fn triangle_barycentric(a: DVec3, b: DVec3, c: DVec3, point: DVec3) -> [f64; 3] {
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
        return [1.0, 0.0, 0.0];
    }
    let w1 = ((d11 * d20 - d01 * d21) / denom).clamp(0.0, 1.0);
    let w2 = ((d00 * d21 - d01 * d20) / denom).clamp(0.0, 1.0);
    let w0 = (1.0 - w1 - w2).clamp(0.0, 1.0);
    let sum = w0 + w1 + w2;
    if sum <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    [w0 / sum, w1 / sum, w2 / sum]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn placed(shape: RigidShape, pos: [f64; 3]) -> PlacedShape {
        PlacedShape::new(shape, DVec3::from_array(pos), DQuat::IDENTITY).unwrap()
    }

    fn placed_rot(shape: RigidShape, pos: [f64; 3], rot: DQuat) -> PlacedShape {
        PlacedShape::new(shape, DVec3::from_array(pos), rot).unwrap()
    }

    fn sphere(r: f64) -> RigidShape {
        RigidShape::Sphere {
            radius_m: r,
            shell: false,
        }
    }

    fn sharp_box(h: [f64; 3]) -> RigidShape {
        RigidShape::Box {
            half_extents_m: h,
            margin_m: 0.0,
        }
    }

    fn capsule(r: f64, half_height: f64) -> RigidShape {
        RigidShape::Capsule {
            radius_m: r,
            half_height_m: half_height,
        }
    }

    fn ground() -> RigidShape {
        RigidShape::Plane {
            normal: [0.0, 1.0, 0.0],
            offset_m: 0.0,
        }
    }

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual}"
        );
    }

    fn assert_vec_close(actual: DVec3, expected: DVec3, tol: f64) {
        assert!(
            (actual - expected).length() <= tol,
            "expected {expected}, got {actual}"
        );
    }

    /// Invariants every result must satisfy, whatever the pair:
    /// finite, unit normal, witness gap along the normal equals the
    /// signed distance, core/margin bookkeeping consistent.
    fn assert_invariants(a: &PlacedShape, b: &PlacedShape, r: &NarrowphaseResult) {
        assert!(r.signed_distance_m.is_finite());
        assert!(r.normal.is_finite() && r.witness_a_m.is_finite() && r.witness_b_m.is_finite());
        assert_close(r.normal.length(), 1.0, 1e-9);
        let gap = (r.witness_b_m - r.witness_a_m).dot(r.normal);
        assert_close(gap, r.signed_distance_m, 1e-7);
        assert_close(
            r.signed_distance_m,
            r.core_signed_distance_m - a.shape.margin_m() - b.shape.margin_m(),
            1e-9,
        );
        assert!(r.gjk_iterations <= GJK_MAX_ITERATIONS);
        assert!(r.epa_iterations <= EPA_MAX_ITERATIONS);
    }

    #[test]
    fn sphere_sphere_separated_touching_penetrating() {
        let a = placed(sphere(0.5), [0.0, 0.0, 0.0]);
        // Separated: centres 2 apart, radii sum 1 -> gap 1.
        let b = placed(sphere(0.5), [2.0, 0.0, 0.0]);
        let r = narrowphase_query(&a, &b).unwrap();
        assert_invariants(&a, &b, &r);
        assert_close(r.signed_distance_m, 1.0, 1e-10);
        assert_close(r.core_signed_distance_m, 2.0, 1e-10);
        assert_vec_close(r.normal, DVec3::X, 1e-10);
        assert_vec_close(r.witness_a_m, DVec3::new(0.5, 0.0, 0.0), 1e-10);
        assert_vec_close(r.witness_b_m, DVec3::new(1.5, 0.0, 0.0), 1e-10);
        assert!(!r.is_contact());
        // Touching.
        let b = placed(sphere(0.5), [0.0, 1.0, 0.0]);
        let r = narrowphase_query(&a, &b).unwrap();
        assert_invariants(&a, &b, &r);
        assert_close(r.signed_distance_m, 0.0, 1e-10);
        assert_vec_close(r.normal, DVec3::Y, 1e-10);
        // Penetrating through the margins: centres 0.6 apart on the
        // (0.36, 0.48) diagonal, radii 0.5 + 0.5 -> depth 0.4.
        let b = placed(sphere(0.5), [0.36, 0.48, 0.0]);
        let r = narrowphase_query(&a, &b).unwrap();
        assert_invariants(&a, &b, &r);
        assert_close(r.signed_distance_m, -0.4, 1e-10);
        assert_close(r.penetration_m(), 0.4, 1e-10);
        assert_vec_close(r.normal, DVec3::new(0.6, 0.8, 0.0), 1e-10);
        // Concentric: cores coincide, depth is the radii sum, normal
        // is the documented +Y fallback, never NaN.
        let b = placed(sphere(0.25), [0.0, 0.0, 0.0]);
        let r = narrowphase_query(&a, &b).unwrap();
        assert_invariants(&a, &b, &r);
        assert_close(r.signed_distance_m, -0.75, 1e-10);
        assert_vec_close(r.normal, DVec3::Y, 1e-12);
    }

    #[test]
    fn sphere_box_separated_contact_and_deep() {
        let bx = placed(sharp_box([0.5, 0.5, 0.5]), [0.0, 0.0, 0.0]);
        // Sphere centre 1.5 along +X, radius 0.5: gap to face = 0.5.
        let s = placed(sphere(0.5), [1.5, 0.0, 0.0]);
        let r = narrowphase_query(&bx, &s).unwrap();
        assert_invariants(&bx, &s, &r);
        assert_close(r.signed_distance_m, 0.5, 1e-9);
        assert_vec_close(r.normal, DVec3::X, 1e-9);
        assert_vec_close(r.witness_a_m, DVec3::new(0.5, 0.0, 0.0), 1e-9);
        // Diagonal separation: centre (1.5, 1.5, 0), closest box point
        // is the edge (0.5, 0.5, 0), centre distance sqrt(2), gap
        // sqrt(2) - 0.5.
        let s = placed(sphere(0.5), [1.5, 1.5, 0.0]);
        let r = narrowphase_query(&bx, &s).unwrap();
        assert_invariants(&bx, &s, &r);
        assert_close(r.signed_distance_m, 2.0_f64.sqrt() - 0.5, 1e-9);
        assert_vec_close(r.normal, DVec3::new(1.0, 1.0, 0.0).normalize(), 1e-9);
        // Contact: centre at x = 1.0 exactly touches the face.
        let s = placed(sphere(0.5), [1.0, 0.0, 0.0]);
        let r = narrowphase_query(&bx, &s).unwrap();
        assert_invariants(&bx, &s, &r);
        assert_close(r.signed_distance_m, 0.0, 1e-9);
        // Shallow penetration through the margin only (core point
        // still outside the box): centre x = 0.8 -> depth 0.2.
        let s = placed(sphere(0.5), [0.8, 0.0, 0.0]);
        let r = narrowphase_query(&bx, &s).unwrap();
        assert_invariants(&bx, &s, &r);
        assert_close(r.signed_distance_m, -0.2, 1e-9);
        assert_close(r.core_signed_distance_m, 0.3, 1e-9);
        // Deep contact: centre inside the box at x = 0.25. Nearest
        // exit is the +X face: core depth 0.25, plus radius 0.5 ->
        // physical depth 0.75 along +X (EPA path).
        let s = placed(sphere(0.5), [0.25, 0.0, 0.0]);
        let r = narrowphase_query(&bx, &s).unwrap();
        assert_invariants(&bx, &s, &r);
        assert_close(r.signed_distance_m, -0.75, 1e-9);
        assert_close(r.core_signed_distance_m, -0.25, 1e-9);
        assert_vec_close(r.normal, DVec3::X, 1e-9);
        // Swapped order flips the normal, same depth.
        let r2 = narrowphase_query(&s, &bx).unwrap();
        assert_invariants(&s, &bx, &r2);
        assert_close(r2.signed_distance_m, -0.75, 1e-9);
        assert_vec_close(r2.normal, -DVec3::X, 1e-9);
    }

    #[test]
    fn box_box_axis_aligned_and_rotated() {
        let a = placed(sharp_box([0.5, 0.5, 0.5]), [0.0, 0.0, 0.0]);
        // Separated by 1 along X.
        let b = placed(sharp_box([0.5, 0.5, 0.5]), [2.0, 0.0, 0.0]);
        let r = narrowphase_query(&a, &b).unwrap();
        assert_invariants(&a, &b, &r);
        assert_close(r.signed_distance_m, 1.0, 1e-9);
        assert_vec_close(r.normal, DVec3::X, 1e-9);
        // Face contact.
        let b = placed(sharp_box([0.5, 0.5, 0.5]), [1.0, 0.0, 0.0]);
        let r = narrowphase_query(&a, &b).unwrap();
        assert_invariants(&a, &b, &r);
        assert_close(r.signed_distance_m, 0.0, 1e-9);
        assert_vec_close(r.normal, DVec3::X, 1e-9);
        // Face contact stacked along Y, centred and offset: the
        // normal is the face axis, not an arbitrary EPA face
        // through the origin (the R5 stack-collapse bug: EPA
        // returned a diagonal normal at exactly zero depth).
        for offset in [[0.0, 1.0, 0.0], [0.3, 1.0, -0.2]] {
            let b = placed(sharp_box([0.5, 0.5, 0.5]), offset);
            let r = narrowphase_query(&a, &b).unwrap();
            assert_invariants(&a, &b, &r);
            assert_close(r.signed_distance_m, 0.0, 1e-9);
            assert_vec_close(r.normal, DVec3::Y, 1e-9);
        }
        // Overlap 0.2 along X (EPA).
        let b = placed(sharp_box([0.5, 0.5, 0.5]), [0.8, 0.0, 0.0]);
        let r = narrowphase_query(&a, &b).unwrap();
        assert_invariants(&a, &b, &r);
        assert_close(r.signed_distance_m, -0.2, 1e-9);
        assert_vec_close(r.normal, DVec3::X, 1e-9);
        // Overlap smallest along Y: centres (0.1, 0.9, 0) -> X overlap
        // 0.9, Y overlap 0.1, depth 0.1 along +Y.
        let b = placed(sharp_box([0.5, 0.5, 0.5]), [0.1, 0.9, 0.0]);
        let r = narrowphase_query(&a, &b).unwrap();
        assert_invariants(&a, &b, &r);
        assert_close(r.signed_distance_m, -0.1, 1e-9);
        assert_vec_close(r.normal, DVec3::Y, 1e-9);
        // Concentric identical boxes: depth is the full width 1.0
        // (smallest exit), normal some axis, deterministic.
        let b = placed(sharp_box([0.5, 0.5, 0.5]), [0.0, 0.0, 0.0]);
        let r = narrowphase_query(&a, &b).unwrap();
        assert_invariants(&a, &b, &r);
        assert_close(r.signed_distance_m, -1.0, 1e-9);
        let r_again = narrowphase_query(&a, &b).unwrap();
        assert_eq!(r, r_again, "deterministic: same input, same output");
        // Rotated 45° about Z, vertex toward A: B's half diagonal in X
        // is 0.5*sqrt(2). Centres 1.4 apart -> gap 1.4 - 0.5 -
        // 0.5*sqrt(2).
        let rot = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_4);
        let b = placed_rot(sharp_box([0.5, 0.5, 0.5]), [1.4, 0.0, 0.0], rot);
        let r = narrowphase_query(&a, &b).unwrap();
        assert_invariants(&a, &b, &r);
        assert_close(r.signed_distance_m, 1.4 - 0.5 - 0.5 * 2.0_f64.sqrt(), 1e-9);
        assert_vec_close(r.normal, DVec3::X, 1e-9);
        // Rotated overlap: centres 1.1 apart, vertex inside A's face
        // by 0.5 + 0.5*sqrt(2) - 1.1 along X (the smallest exit is
        // back along X by that amount; sliding sideways off the face
        // is farther).
        let b = placed_rot(sharp_box([0.5, 0.5, 0.5]), [1.1, 0.0, 0.0], rot);
        let r = narrowphase_query(&a, &b).unwrap();
        assert_invariants(&a, &b, &r);
        assert_close(
            r.signed_distance_m,
            -(0.5 + 0.5 * 2.0_f64.sqrt() - 1.1),
            1e-9,
        );
        assert_vec_close(r.normal, DVec3::X, 1e-6);
    }

    #[test]
    fn capsule_pairs_and_capsule_ground() {
        // Capsule axis along Y, radius 0.25, half-height 0.5: total
        // half extent 0.75. Resting on the ground plane: centre at
        // y = 0.75 touches.
        let plane = placed(ground(), [0.0, 0.0, 0.0]);
        let cap = placed(capsule(0.25, 0.5), [0.0, 0.75, 0.0]);
        let r = narrowphase_query(&plane, &cap).unwrap();
        assert_invariants(&plane, &cap, &r);
        assert_close(r.signed_distance_m, 0.0, 1e-12);
        assert_vec_close(r.normal, DVec3::Y, 1e-12);
        assert_vec_close(r.witness_b_m, DVec3::ZERO, 1e-12);
        // Sunk 0.1 into the ground.
        let cap = placed(capsule(0.25, 0.5), [0.0, 0.65, 0.0]);
        let r = narrowphase_query(&plane, &cap).unwrap();
        assert_close(r.signed_distance_m, -0.1, 1e-12);
        // Capsule lying on its side (rotated 90° about Z, axis along
        // X): resting height is the radius.
        let rot = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
        let cap = placed_rot(capsule(0.25, 0.5), [0.0, 0.25, 0.0], rot);
        let r = narrowphase_query(&plane, &cap).unwrap();
        assert_invariants(&plane, &cap, &r);
        assert_close(r.signed_distance_m, 0.0, 1e-12);
        // Capsule–capsule, parallel axes 1.0 apart in X, radii 0.25:
        // core (segment) distance 1.0, gap 0.5.
        let c1 = placed(capsule(0.25, 0.5), [0.0, 0.0, 0.0]);
        let c2 = placed(capsule(0.25, 0.5), [1.0, 0.0, 0.0]);
        let r = narrowphase_query(&c1, &c2).unwrap();
        assert_invariants(&c1, &c2, &r);
        assert_close(r.signed_distance_m, 0.5, 1e-9);
        assert_close(r.core_signed_distance_m, 1.0, 1e-9);
        assert_vec_close(r.normal, DVec3::X, 1e-9);
        // Axes 0.3 apart: penetration 0.5 - 0.3 = 0.2.
        let c2 = placed(capsule(0.25, 0.5), [0.3, 0.0, 0.0]);
        let r = narrowphase_query(&c1, &c2).unwrap();
        assert_invariants(&c1, &c2, &r);
        assert_close(r.signed_distance_m, -0.2, 1e-9);
        // Crossing axes (second capsule along X, offset in Z by 0.3):
        // segment distance 0.3, same penetration, normal +Z.
        let c2 = placed_rot(capsule(0.25, 0.5), [0.0, 0.0, 0.3], rot);
        let r = narrowphase_query(&c1, &c2).unwrap();
        assert_invariants(&c1, &c2, &r);
        assert_close(r.signed_distance_m, -0.2, 1e-9);
        assert_vec_close(r.normal, DVec3::Z, 1e-9);
        // End-to-end along Y: segment ends at ±0.5, centres 2 apart,
        // core distance 1.0, gap 0.5.
        let c2 = placed(capsule(0.25, 0.5), [0.0, 2.0, 0.0]);
        let r = narrowphase_query(&c1, &c2).unwrap();
        assert_invariants(&c1, &c2, &r);
        assert_close(r.signed_distance_m, 0.5, 1e-9);
        assert_vec_close(r.normal, DVec3::Y, 1e-9);
    }

    #[test]
    fn sphere_plane_matches_analytic_phi() {
        let plane = placed(ground(), [0.0, 0.0, 0.0]);
        for (y, expected) in [(2.0, 1.5), (0.5, 0.0), (0.3, -0.2), (-1.0, -1.5)] {
            let s = placed(sphere(0.5), [3.0, y, -2.0]);
            let r = narrowphase_query(&plane, &s).unwrap();
            assert_invariants(&plane, &s, &r);
            assert_close(r.signed_distance_m, expected, 1e-12);
            // Analytic phi of the sphere centre minus the radius is
            // the same number (plane phi is the centre height here).
            let (phi, _) = ground().phi_with_normal(DVec3::new(3.0, y, -2.0));
            assert_close(r.signed_distance_m, phi - 0.5, 1e-12);
            assert_vec_close(r.normal, DVec3::Y, 1e-12);
            assert_vec_close(r.witness_a_m, DVec3::new(3.0, 0.0, -2.0), 1e-12);
            // Swapped: normal flips, witnesses swap.
            let r2 = narrowphase_query(&s, &plane).unwrap();
            assert_close(r2.signed_distance_m, expected, 1e-12);
            assert_vec_close(r2.normal, -DVec3::Y, 1e-12);
            assert_vec_close(r2.witness_a_m, r.witness_b_m, 1e-12);
        }
        // Tilted plane with non-unit normal and an offset, placed at
        // a position: surface is where (2y)/2 ... normal (0,2,0),
        // offset 2 -> y = 1 in body space; placed at y = 10 -> the
        // world surface is y = 11. Sphere centre y = 11.25, r = 0.5:
        // penetration 0.25.
        let plane = placed(
            RigidShape::Plane {
                normal: [0.0, 2.0, 0.0],
                offset_m: 2.0,
            },
            [0.0, 10.0, 0.0],
        );
        let s = placed(sphere(0.5), [0.0, 11.25, 0.0]);
        let r = narrowphase_query(&plane, &s).unwrap();
        assert_invariants(&plane, &s, &r);
        assert_close(r.signed_distance_m, -0.25, 1e-12);
        assert_vec_close(r.witness_a_m, DVec3::new(0.0, 11.0, 0.0), 1e-12);
        // Box on plane, rotated 45° about Z: lowest point is a vertex
        // at centre_y - 0.5*sqrt(2); centre y = 0.5 -> depth
        // 0.5*sqrt(2) - 0.5.
        let plane = placed(ground(), [0.0, 0.0, 0.0]);
        let rot = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_4);
        let bx = placed_rot(sharp_box([0.5, 0.5, 0.5]), [0.0, 0.5, 0.0], rot);
        let r = narrowphase_query(&plane, &bx).unwrap();
        assert_invariants(&plane, &bx, &r);
        assert_close(r.signed_distance_m, -(0.5 * 2.0_f64.sqrt() - 0.5), 1e-12);
        // The lowest feature is an edge: witness y is the vertex
        // height, z is one of the tied ±0.5 ends.
        assert_close(r.witness_b_m.y, 0.5 - 0.5 * 2.0_f64.sqrt(), 1e-9);
        assert_close(r.witness_b_m.z.abs(), 0.5, 1e-9);
    }

    #[test]
    fn margin_behaviour_core_vs_physical() {
        // Box with margin 0.25 (rounded corners): faces still at the
        // half extents, so a sphere facing the +X face sees the same
        // gap as against the sharp box, but the core distance is
        // larger by the margin.
        let rounded = RigidShape::Box {
            half_extents_m: [0.5, 0.5, 0.5],
            margin_m: 0.25,
        };
        let bx = placed(rounded, [0.0, 0.0, 0.0]);
        let s = placed(sphere(0.5), [1.5, 0.0, 0.0]);
        let r = narrowphase_query(&bx, &s).unwrap();
        assert_invariants(&bx, &s, &r);
        assert_close(r.signed_distance_m, 0.5, 1e-9);
        // Core box face at x = 0.25, sphere core point at 1.5: core
        // distance 1.25; margins 0.25 + 0.5 = 0.75; 1.25 - 0.75 = 0.5.
        assert_close(r.core_signed_distance_m, 1.25, 1e-9);
        // Toward the rounded corner diagonally: core corner
        // (0.25, 0.25, 0.25), sphere centre (1,1,1) radius 0.5. Core
        // distance |(.75,.75,.75)|, physical = that - 0.75.
        let s = placed(sphere(0.5), [1.0, 1.0, 1.0]);
        let r = narrowphase_query(&bx, &s).unwrap();
        assert_invariants(&bx, &s, &r);
        let core = 0.75 * 3.0_f64.sqrt();
        assert_close(r.core_signed_distance_m, core, 1e-9);
        assert_close(r.signed_distance_m, core - 0.75, 1e-9);
        // Two margin boxes overlapping: half extents 0.5, margin
        // 0.25 each, centres 0.8 apart. Physical overlap 0.2; cores
        // (half 0.25) are separated by 0.3, so no EPA: core signed
        // +0.3, margins sum 0.5, physical -0.2.
        let b2 = placed(rounded, [0.8, 0.0, 0.0]);
        let r = narrowphase_query(&bx, &b2).unwrap();
        assert_invariants(&bx, &b2, &r);
        assert_close(r.signed_distance_m, -0.2, 1e-9);
        assert_close(r.core_signed_distance_m, 0.3, 1e-9);
        assert_eq!(r.epa_iterations, 0);
    }

    #[test]
    fn plane_plane_slab_and_unbounded_refusal() {
        // Floor y <= 0 (A) and ceiling y >= 2 (B: normal -Y, offset
        // -2): gap 2.
        let floor = placed(ground(), [0.0, 0.0, 0.0]);
        let ceiling = placed(
            RigidShape::Plane {
                normal: [0.0, -1.0, 0.0],
                offset_m: -2.0,
            },
            [0.0, 0.0, 0.0],
        );
        let r = narrowphase_query(&floor, &ceiling).unwrap();
        assert_close(r.signed_distance_m, 2.0, 1e-12);
        assert_vec_close(r.normal, DVec3::Y, 1e-12);
        // Overlapping slab: ceiling at y >= -0.5, overlap depth 0.5.
        let ceiling = placed(
            RigidShape::Plane {
                normal: [0.0, -1.0, 0.0],
                offset_m: 0.5,
            },
            [0.0, 0.0, 0.0],
        );
        let r = narrowphase_query(&floor, &ceiling).unwrap();
        assert_close(r.signed_distance_m, -0.5, 1e-12);
        // Same-direction planes overlap unboundedly: refused by name.
        let other_floor = placed(ground(), [0.0, 1.0, 0.0]);
        let err = narrowphase_query(&floor, &other_floor).unwrap_err();
        assert!(matches!(err, RigidError::PlanePlaneUnbounded));
        // Perpendicular planes likewise.
        let wall = placed(
            RigidShape::Plane {
                normal: [1.0, 0.0, 0.0],
                offset_m: 0.0,
            },
            [0.0, 0.0, 0.0],
        );
        assert!(matches!(
            narrowphase_query(&floor, &wall),
            Err(RigidError::PlanePlaneUnbounded)
        ));
    }

    #[test]
    fn invalid_inputs_are_refused_by_name() {
        let good = placed(sphere(0.5), [0.0, 0.0, 0.0]);
        // Degenerate shape smuggled through struct literal.
        let bad_shape = PlacedShape {
            shape: sphere(0.0),
            position_m: DVec3::ZERO,
            rotation: DQuat::IDENTITY,
        };
        assert!(matches!(
            narrowphase_query(&bad_shape, &good),
            Err(RigidError::BadShape { .. })
        ));
        let bad_pos = PlacedShape {
            shape: sphere(0.5),
            position_m: DVec3::new(f64::NAN, 0.0, 0.0),
            rotation: DQuat::IDENTITY,
        };
        let err = narrowphase_query(&good, &bad_pos).unwrap_err();
        assert!(matches!(err, RigidError::BadTransform { .. }));
        assert!(err.to_string().contains("position_m"));
        let bad_rot = PlacedShape {
            shape: sphere(0.5),
            position_m: DVec3::ZERO,
            rotation: DQuat::from_xyzw(0.0, 0.0, 0.0, 0.0),
        };
        assert!(matches!(
            narrowphase_query(&bad_rot, &good),
            Err(RigidError::BadTransform { .. })
        ));
        assert!(PlacedShape::new(sphere(-1.0), DVec3::ZERO, DQuat::IDENTITY).is_err());
    }

    #[test]
    fn distance_matches_brute_force_sampling() {
        // Independent check: sample both surfaces densely (support
        // points in many directions lie on the surface) and confirm
        // no sampled pair is closer than the GJK distance, and the
        // sampled minimum approaches it from above.
        let a = placed_rot(
            sharp_box([0.4, 0.6, 0.3]),
            [0.0, 0.0, 0.0],
            DQuat::from_rotation_y(0.7),
        );
        let b = placed_rot(
            capsule(0.3, 0.45),
            [1.6, 0.4, -0.3],
            DQuat::from_rotation_x(1.1),
        );
        let r = narrowphase_query(&a, &b).unwrap();
        assert_invariants(&a, &b, &r);
        assert!(r.signed_distance_m > 0.0, "pair is separated");
        let mut sampled_min = f64::INFINITY;
        let dirs = candidate_directions();
        let surface_points = |placed: &PlacedShape| -> Vec<DVec3> {
            let mut pts = Vec::new();
            for d1 in &dirs {
                for d2 in &dirs {
                    let dir = (*d1 + *d2 * 0.37).normalize();
                    let local = placed.rotation.inverse() * dir;
                    if let Some(p) = placed.shape.support(local) {
                        pts.push(placed.position_m + placed.rotation * p);
                    }
                }
            }
            pts
        };
        let pa = surface_points(&a);
        let pb = surface_points(&b);
        for x in &pa {
            for y in &pb {
                sampled_min = sampled_min.min((*x - *y).length());
            }
        }
        assert!(
            sampled_min >= r.signed_distance_m - 1e-9,
            "sampled {sampled_min} beats GJK {}",
            r.signed_distance_m
        );
        assert!(
            sampled_min <= r.signed_distance_m + 0.05,
            "sampled {sampled_min} far above GJK {}",
            r.signed_distance_m
        );
    }

    /// Refresh cycle 10 regression: the exact body-8/body-9 pose
    /// from step 504 of the 16-box equal-mass alternating-yaw
    /// tower (cycle-9 base trajectory), whose step-505 query hung
    /// over 280 s. The interface penetration is ~1.4e-8 m, so the
    /// origin lies on the Minkowski-difference boundary; winding
    /// EPA faces from the origin fragmented the polytope
    /// (323,142 faces by expansion 28). Winding from the seed
    /// centroid answers in 4 expansions. The count assertion is
    /// the deterministic bound (no wall-clock in the suite); on
    /// the old code this test does not finish.
    #[test]
    fn near_touching_yawed_boxes_epa_stays_bounded() {
        let a = placed_rot(
            sharp_box([0.5, 0.5, 0.5]),
            [
                -9.681308573752686e-8,
                7.5000000005818634,
                -3.3360685180075747e-7,
            ],
            DQuat::from_xyzw(
                -4.6674832807763e-9,
                -0.04361939935492586,
                1.223970182717674e-8,
                0.9990482210583809,
            ),
        );
        let b = placed_rot(
            sharp_box([0.5, 0.5, 0.5]),
            [
                -1.7526046185220194e-7,
                8.499999997835923,
                -3.4159345869902535e-7,
            ],
            DQuat::from_xyzw(
                4.703141967360985e-9,
                0.04361937591946707,
                1.3498846798245838e-8,
                0.999048222081595,
            ),
        );
        let r = narrowphase_query(&a, &b).unwrap();
        assert_invariants(&a, &b, &r);
        assert_close(r.signed_distance_m, -1.3583426867159282e-8, 1e-9);
        assert!(r.normal.y > 0.999999, "normal {:?}", r.normal);
        assert!(
            r.epa_iterations <= 16,
            "EPA expansions {} (measured 4 after the fix)",
            r.epa_iterations
        );
        assert!(r.converged);
        // Sweep of near-touching yawed interfaces: penetration
        // and tilt across the nanometre..micrometre band where
        // the origin sits on the difference boundary. Every
        // query must answer with a sane depth/normal and a
        // bounded expansion count.
        let yaw = 5.0_f64.to_radians();
        for pen in [1e-9, 3e-9, 1e-8, 3e-8, 1e-7, 1e-6, 1e-5] {
            for tilt in [0.0, 1e-8, 1e-7, 1e-6, 1e-5] {
                let ra =
                    DQuat::from_axis_angle(DVec3::X, tilt) * DQuat::from_axis_angle(DVec3::Y, -yaw);
                let rb =
                    DQuat::from_axis_angle(DVec3::Z, -tilt) * DQuat::from_axis_angle(DVec3::Y, yaw);
                let a = placed_rot(sharp_box([0.5, 0.5, 0.5]), [0.0, 7.5, 0.0], ra);
                let b = placed_rot(sharp_box([0.5, 0.5, 0.5]), [1e-7, 8.5 - pen, -7e-8], rb);
                let r = narrowphase_query(&a, &b).unwrap();
                assert_invariants(&a, &b, &r);
                assert!(
                    r.signed_distance_m <= 0.0 && r.signed_distance_m >= -(pen + 2.0 * tilt + 1e-9),
                    "pen {pen:e} tilt {tilt:e} sd {:e}",
                    r.signed_distance_m
                );
                assert!(
                    r.normal.y > 0.999,
                    "pen {pen:e} tilt {tilt:e} normal {:?}",
                    r.normal
                );
                assert!(
                    r.epa_iterations <= 32,
                    "pen {pen:e} tilt {tilt:e} EPA expansions {}",
                    r.epa_iterations
                );
            }
        }
    }
}
