//! Persistent contact manifolds (step R5).
//!
//! R3 rebuilt its contact list from scratch every substep: no point
//! identity across steps, no warm starting, and a friction budget
//! derived from the positional push-out λ. The measured cost of
//! that design was the sliding-box stopping distance landing 15%
//! long (effective μ ≈ 0.85·μ_d): the friction torque pitches the
//! box, the single un-accumulated velocity pass answers the pitch
//! with a net upward velocity instead of a counter-torque, the next
//! substep penetrates less, the positional λ_n shrinks to ~0.79 of
//! `m·g·dt²`, and the friction cone `μ_d·λ_n/dt` shrinks with it.
//! (Probe evidence is recorded in the cycle-4 report,
//! `refresh-c4/rigid-r4-r5.md`.)
//!
//! R5 replaces that with the standard persistent-manifold design
//! from the published literature (Catto, *Iterative Dynamics with
//! Temporal Coherence*, GDC 2005; Müller et al., XPBD, 2016):
//!
//! - **Incremental + one-shot points.** Each substep generates fresh
//!   contact points for a candidate pair (one-shot, the R3 support
//!   sampling) and matches them against the pair's cached manifold
//!   points by anchor proximity in body space (incremental update:
//!   a matched point keeps its identity and its accumulated
//!   impulses, with anchors/normal refreshed from the new query).
//!   Unmatched fresh points start with zero accumulated impulse;
//!   unmatched cached points are dropped. A pair that stops
//!   touching loses its manifold entirely.
//! - **Warm starting.** A matched point's accumulated normal and
//!   friction impulses from the previous
//!   substep are re-applied before the iterations and the
//!   accumulated-impulse clamps then only correct the difference.
//!   For a persistent contact this makes one Gauss–Seidel pass per
//!   substep behave like a converged solve across substeps, which
//!   is what balances the friction pitch moment against the normal
//!   impulse distribution instead of leaking it into velocity.
//!   Impulses scale by `dt / dt_prev` when the substep size
//!   changes, since a support impulse is proportional to `dt`.
//! - **Accumulated clamping.** Normal accumulated impulse is
//!   clamped `>= 0` (unilateral), friction accumulated impulse is
//!   clamped to the Coulomb cone `μ·λ_n` with μ = μ_s while the
//!   point is sticking and μ_d while it is sliding (see
//!   `evolution`). The friction budget is the accumulated *velocity*
//!   normal impulse — the impulse that actually cancelled gravity
//!   this substep — not a positional λ divided by `dt`.
//! - **Split impulse.** Penetration correction is a positional
//!   (XPBD) solve with gap feedback, accumulated and clamped
//!   within the substep, applied to positions only: push-out
//!   never enters the real velocity, the restitution target, or
//!   the friction budget. (A pseudo-velocity form without gap
//!   feedback was measured to overshoot through the rotational
//!   coupling between face-corner points, separate stacked
//!   bodies, and amplify through warm starting; the positional
//!   form recomputes the gap after every correction and cannot
//!   overshoot past closure.)
//!
//! Determinism: manifolds are stored in pair order, matching is a
//! deterministic nearest-anchor scan in point order, and no hash
//! maps are used. Same scene and settings give bit-identical
//! states, warm start included (tested).

use glam::DVec3;

/// Anchor matching tolerance [m]: a fresh point matches a cached
/// point when both body-space anchors are within this distance.
/// Large enough that a sliding/rolling anchor (which moves
/// `v·dt` per substep) keeps its identity, small compared with
/// the spacing of distinct feature points on the shapes this
/// solver targets (a resting box's corners are a box-width apart).
pub const MANIFOLD_MATCH_TOLERANCE_M: f64 = 0.05;

/// One persistent contact point between bodies `a` and `b` (scene
/// indices, `a < b`). The normal points from A toward B (R2
/// convention) and is refreshed from the narrowphase query each
/// substep the point survives.
#[derive(Debug, Clone)]
pub struct ManifoldPoint {
    pub a: usize,
    pub b: usize,
    pub normal: DVec3,
    /// Anchor points in each body's local space.
    pub local_a: DVec3,
    pub local_b: DVec3,
    /// Signed depth at detection this substep [m]: positive is
    /// penetration, 0 is exactly touching, negative is a slop
    /// point's gap (near-touching feature kept by manifold slop).
    /// Touching and slop points take part in the velocity solve
    /// (unilateral accumulated clamp); only penetrating points
    /// take part in the positional correction, so slop points
    /// cannot make a body hover.
    pub penetration_m: f64,
    /// Relative normal velocity at the point before the solve
    /// (negative = approaching); drives restitution.
    pub pre_normal_velocity_m_s: f64,
    /// Accumulated normal velocity impulse [kg·m/s] this substep,
    /// warm-started from the previous substep and clamped `>= 0`.
    pub normal_impulse: f64,
    /// Accumulated friction impulse [kg·m/s] applied to body B
    /// (and negated on A), warm-started, clamped to the Coulomb
    /// cone `μ·normal_impulse`.
    pub tangent_impulse: DVec3,
    /// Accumulated positional normal impulse [kg·m] this substep:
    /// the split-impulse penetration correction, applied to
    /// positions only and never fed into velocity. Accumulated
    /// within the substep (clamped `>= 0`), not warm-started.
    pub positional_normal_impulse: f64,
    /// Accumulated positional tangent impulse [kg·m] applied to
    /// body B: the static-friction stick correction that cancels
    /// tangential predict drift inside the μ_s cone.
    pub positional_tangent_impulse: DVec3,
}

impl ManifoldPoint {
    /// A fresh point with zero accumulated impulses.
    pub fn new(
        a: usize,
        b: usize,
        normal: DVec3,
        local_a: DVec3,
        local_b: DVec3,
        penetration_m: f64,
        pre_normal_velocity_m_s: f64,
    ) -> Self {
        Self {
            a,
            b,
            normal,
            local_a,
            local_b,
            penetration_m,
            pre_normal_velocity_m_s,
            normal_impulse: 0.0,
            tangent_impulse: DVec3::ZERO,
            positional_normal_impulse: 0.0,
            positional_tangent_impulse: DVec3::ZERO,
        }
    }

    /// Carries the accumulated impulses of a matched cached point
    /// into this fresh point, scaled for a substep-size change.
    fn inherit_warm_start(&mut self, cached: &ManifoldPoint, impulse_scale: f64) {
        self.normal_impulse = cached.normal_impulse * impulse_scale;
        self.tangent_impulse = cached.tangent_impulse * impulse_scale;
        // Positional (split-impulse) impulses are deliberately
        // NOT warm-started: they correct this substep's
        // penetration, and carrying a non-converged Gauss-Seidel
        // positional accumulation across substeps amplifies it
        // (measured: resting-box velocity growth by step 23).
        // They accumulate within the substep only, from zero.
        self.positional_normal_impulse = 0.0;
        self.positional_tangent_impulse = DVec3::ZERO;
    }
}

/// All persistent points for one body pair.
#[derive(Debug, Clone)]
pub struct ContactManifold {
    pub a: usize,
    pub b: usize,
    pub points: Vec<ManifoldPoint>,
}

/// The solver's manifold cache: one manifold per touching pair, in
/// pair order, plus the scene fingerprint it belongs to. The
/// fingerprint (body ids, names, states, shape kinds) guards the
/// cache against a solver being reused on a different scene:
/// indices alone would silently warm-start the wrong bodies.
#[derive(Debug, Clone, Default)]
pub struct ManifoldCache {
    manifolds: Vec<ContactManifold>,
    fingerprint: Vec<u64>,
    prev_dt_s: Option<f64>,
}

impl ManifoldCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Drops every manifold (a fresh `run`, or a scene change).
    pub fn clear(&mut self) {
        self.manifolds.clear();
        self.fingerprint.clear();
        self.prev_dt_s = None;
    }

    /// Number of cached manifolds (touching pairs last substep).
    pub fn manifold_count(&self) -> usize {
        self.manifolds.len()
    }

    /// Total cached points across all manifolds.
    pub fn point_count(&self) -> usize {
        self.manifolds.iter().map(|m| m.points.len()).sum()
    }

    /// Merges one substep's fresh points into the cache and returns
    /// the merged manifolds to solve. `fresh` is grouped by pair in
    /// pair order (the detection order); pairs absent from `fresh`
    /// lose their manifold. Matched points inherit warm-start
    /// impulses scaled by `dt_s / prev_dt_s`.
    ///
    /// `fingerprint` identifies the scene's bodies; a mismatch
    /// clears the cache first (the solver was pointed at a
    /// different scene).
    pub fn merge(
        &mut self,
        fingerprint: Vec<u64>,
        dt_s: f64,
        fresh: Vec<ContactManifold>,
    ) -> Vec<ContactManifold> {
        if fingerprint != self.fingerprint {
            self.manifolds.clear();
            self.prev_dt_s = None;
            self.fingerprint = fingerprint;
        }
        let impulse_scale = match self.prev_dt_s {
            Some(prev_dt) if prev_dt > 0.0 => dt_s / prev_dt,
            _ => 1.0,
        };
        let mut merged = Vec::with_capacity(fresh.len());
        for mut manifold in fresh {
            if let Some(cached) = self
                .manifolds
                .iter()
                .find(|m| m.a == manifold.a && m.b == manifold.b)
            {
                match_points(&mut manifold.points, &cached.points, impulse_scale);
            }
            merged.push(manifold);
        }
        self.prev_dt_s = Some(dt_s);
        // The merged set becomes the cache for the next substep;
        // the solver mutates its copy's accumulated impulses during
        // the solve and hands it back through `store`.
        merged
    }

    /// Stores the solved manifolds as the cache for the next
    /// substep (their accumulated impulses are the warm start).
    pub fn store(&mut self, manifolds: Vec<ContactManifold>) {
        self.manifolds = manifolds;
    }

    // --- R9 snapshot access (crate-internal; see `snapshot`) ---
    pub(crate) fn snapshot_parts(&self) -> (&[ContactManifold], &[u64], Option<f64>) {
        (&self.manifolds, &self.fingerprint, self.prev_dt_s)
    }

    pub(crate) fn from_snapshot_parts(
        manifolds: Vec<ContactManifold>,
        fingerprint: Vec<u64>,
        prev_dt_s: Option<f64>,
    ) -> Self {
        Self {
            manifolds,
            fingerprint,
            prev_dt_s,
        }
    }
}

/// Matches fresh points to cached points by anchor proximity:
/// greedy nearest match in fresh-point order, each cached point
/// used at most once, both anchors within
/// [`MANIFOLD_MATCH_TOLERANCE_M`] and normals not opposed. A
/// matched fresh point inherits the cached accumulated impulses.
fn match_points(fresh: &mut [ManifoldPoint], cached: &[ManifoldPoint], impulse_scale: f64) {
    let mut used = vec![false; cached.len()];
    for point in fresh.iter_mut() {
        let mut best: Option<(usize, f64)> = None;
        for (index, candidate) in cached.iter().enumerate() {
            if used[index] || point.normal.dot(candidate.normal) <= 0.0 {
                continue;
            }
            let distance_a = (point.local_a - candidate.local_a).length();
            let distance_b = (point.local_b - candidate.local_b).length();
            if distance_a > MANIFOLD_MATCH_TOLERANCE_M || distance_b > MANIFOLD_MATCH_TOLERANCE_M {
                continue;
            }
            let distance = distance_a + distance_b;
            if best.is_none_or(|(_, best_distance)| distance < best_distance) {
                best = Some((index, distance));
            }
        }
        if let Some((index, _)) = best {
            used[index] = true;
            point.inherit_warm_start(&cached[index], impulse_scale);
        }
    }
}

/// Scene fingerprint for the manifold cache: FNV-1a over each
/// body's id, name, state, and shape kind, in scene order. Not a
/// security hash — it only has to notice "different scene".
pub fn scene_fingerprint(bodies: &[crate::body::RigidBody]) -> Vec<u64> {
    bodies
        .iter()
        .map(|body| {
            let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
            let mut mix = |bytes: &[u8]| {
                for &byte in bytes {
                    hash ^= u64::from(byte);
                    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                }
            };
            mix(&body.id.to_le_bytes());
            mix(body.name.as_bytes());
            mix(&[body.state as u8]);
            mix(body.shape.kind_name().as_bytes());
            hash
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::{BodyState, RigidBody};
    use crate::geometry::RigidShape;

    fn point(local_b: DVec3, normal_impulse: f64) -> ManifoldPoint {
        let mut point = ManifoldPoint::new(0, 1, DVec3::Y, local_b, local_b, 0.001, 0.0);
        point.normal_impulse = normal_impulse;
        point.tangent_impulse = DVec3::new(-0.5, 0.0, 0.0);
        point
    }

    fn manifold(points: Vec<ManifoldPoint>) -> ContactManifold {
        ContactManifold { a: 0, b: 1, points }
    }

    #[test]
    fn matched_point_inherits_warm_start_scaled_by_dt() {
        let mut cache = ManifoldCache::new();
        let fingerprint = vec![7, 9];
        // First substep: no cache, impulses stay zero; the solve
        // then accumulates (simulated by storing solved points).
        let merged = cache.merge(
            fingerprint.clone(),
            1.0 / 60.0,
            vec![manifold(vec![point(DVec3::new(0.5, -0.5, 0.5), 0.0)])],
        );
        assert_eq!(merged[0].points[0].normal_impulse, 0.0);
        let mut solved = merged;
        solved[0].points[0].normal_impulse = 0.12;
        solved[0].points[0].tangent_impulse = DVec3::new(-0.03, 0.0, 0.0);
        cache.store(solved);

        // Second substep at half dt: the anchor slid 1 cm (inside
        // tolerance) and the warm start scales by dt ratio.
        let merged = cache.merge(
            fingerprint,
            1.0 / 120.0,
            vec![manifold(vec![point(DVec3::new(0.51, -0.5, 0.5), 0.0)])],
        );
        assert!((merged[0].points[0].normal_impulse - 0.06).abs() < 1e-12);
        assert!((merged[0].points[0].tangent_impulse.x + 0.015).abs() < 1e-12);
    }

    #[test]
    fn unmatched_points_start_cold_and_stale_manifolds_drop() {
        let mut cache = ManifoldCache::new();
        let fingerprint = vec![1, 2];
        let merged = cache.merge(
            fingerprint.clone(),
            1.0 / 60.0,
            vec![manifold(vec![point(DVec3::ZERO, 5.0)])],
        );
        cache.store(merged);
        assert_eq!(cache.manifold_count(), 1);

        // Anchor moved beyond tolerance: no inheritance.
        let merged = cache.merge(
            fingerprint.clone(),
            1.0 / 60.0,
            vec![manifold(vec![point(DVec3::new(1.0, 0.0, 0.0), 0.0)])],
        );
        assert_eq!(merged[0].points[0].normal_impulse, 0.0);
        cache.store(merged);

        // Pair stops touching: manifold dropped.
        let merged = cache.merge(fingerprint, 1.0 / 60.0, Vec::new());
        assert!(merged.is_empty());
        cache.store(merged);
        assert_eq!(cache.manifold_count(), 0);
        assert_eq!(cache.point_count(), 0);
    }

    #[test]
    fn scene_change_clears_cache() {
        let mut cache = ManifoldCache::new();
        let merged = cache.merge(
            vec![1, 2],
            1.0 / 60.0,
            vec![manifold(vec![point(DVec3::ZERO, 5.0)])],
        );
        cache.store(merged);
        // Different fingerprint: warm start must not leak across
        // scenes even though indices and anchors coincide.
        let merged = cache.merge(
            vec![3, 4],
            1.0 / 60.0,
            vec![manifold(vec![point(DVec3::ZERO, 0.0)])],
        );
        assert_eq!(merged[0].points[0].normal_impulse, 0.0);
    }

    #[test]
    fn fingerprint_distinguishes_scenes() {
        let make = |name: &str| {
            RigidBody::new(
                0,
                name,
                BodyState::Dynamic,
                1.0,
                DVec3::ZERO,
                DVec3::ZERO,
                RigidShape::Sphere {
                    radius_m: 0.5,
                    shell: false,
                },
            )
            .unwrap()
        };
        assert_eq!(
            scene_fingerprint(&[make("ball")]),
            scene_fingerprint(&[make("ball")])
        );
        assert_ne!(
            scene_fingerprint(&[make("ball")]),
            scene_fingerprint(&[make("crate")])
        );
    }
}
