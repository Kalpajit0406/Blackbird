//! Broadphase (step R4): candidate pair generation over inflated
//! world AABBs, with a static BVH as the production path and
//! brute force kept as the gated reference.
//!
//! The take-plan §6 R4 row asks for, in order: brute-force broadphase
//! (inflated AABBs) as the reference, a static BVH second, a dynamic
//! AABB tree third, and deterministic pair ordering (lower id first,
//! dynamic first). This module builds the first two; the dynamic
//! tree is deferred (labelled in `DESIGN.md`) because the static
//! BVH is rebuilt from the current body transforms every substep,
//! which already removes the all-pairs cost at the body counts this
//! solver targets, and a refit/insert tree only pays off once bodies
//! persist across steps with small motion — that is an R7-era
//! optimisation, not a correctness item.
//!
//! Candidate rule (identical for both paths, which is what makes the
//! pair-set equality gate meaningful): a pair `(a, b)` with `a < b`
//! (scene index order, which is id order) is a candidate when at
//! least one body is dynamic — pairs of two non-dynamic bodies can
//! never produce a contact impulse, the "dynamic first" half of the
//! ordering rule — and their inflated world AABBs overlap. A plane
//! has no finite AABB (R1), so a plane pairs with every body the
//! dynamic rule admits; the analytic narrowphase decides contact.
//! Inflation only widens the candidate set: an AABB contains its
//! shape, so two touching shapes always have overlapping AABBs even
//! at zero inflation, and no contact the R3 all-pairs detection
//! found can be missed. Inflation exists so near-touching pairs are
//! candidates before they penetrate (the persistent manifold, R5,
//! keys off candidate pairs).
//!
//! Determinism: the BVH build sorts by centroid with the body index
//! as tie-break, splits at the median, and caps depth at
//! [`BVH_MAX_DEPTH`]; query results are collected, sorted into
//! `(a, b)` order, and deduplicated. Same bodies in, same pairs out,
//! bit for bit — and the same list brute force returns, so swapping
//! the broadphase mode does not change the solve.

use glam::DVec3;

use crate::body::{BodyState, RigidBody};
use crate::geometry::Aabb;

/// Which candidate-pair generator the solver uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BroadphaseMode {
    /// All-pairs inflated-AABB overlap. The gated reference: simple
    /// enough to trust by inspection, kept selectable so any BVH
    /// suspicion can be checked by flipping one setting.
    BruteForce,
    /// Static BVH rebuilt per detect step (the default).
    #[default]
    Bvh,
}

/// Deepest BVH level (take-plan R4: 12 levels). At 100 bodies a
/// median-split tree is ~7 levels deep, so the cap only binds on
/// pathological centroid distributions, where a fat leaf is still
/// correct, just slower.
pub const BVH_MAX_DEPTH: usize = 12;

/// Bodies per BVH leaf at most. Small leaves keep query overlap
/// tests few; the tree is rebuilt per step, so build cost matters
/// as much as query cost.
const BVH_LEAF_SIZE: usize = 4;

/// Inflated world AABB of one body, or `None` for a plane (no
/// finite box; pairs with everything the dynamic rule admits).
pub fn inflated_world_aabb(body: &RigidBody, inflation_m: f64) -> Option<Aabb> {
    body.shape
        .bounding_box_transformed(body.position_m, body.rotation)
        .map(|aabb| aabb.expanded(inflation_m))
}

/// Whether two AABBs overlap (touching counts: a zero-gap contact
/// must be a candidate).
fn aabbs_overlap(a: &Aabb, b: &Aabb) -> bool {
    a.min.cmple(b.max).all() && b.min.cmple(a.max).all()
}

/// The candidate predicate shared by both paths: at least one
/// dynamic body, and inflated AABBs overlapping (a plane's missing
/// AABB overlaps everything).
fn is_candidate(bodies: &[RigidBody], aabbs: &[Option<Aabb>], a: usize, b: usize) -> bool {
    if bodies[a].state != BodyState::Dynamic && bodies[b].state != BodyState::Dynamic {
        return false;
    }
    match (&aabbs[a], &aabbs[b]) {
        (Some(box_a), Some(box_b)) => aabbs_overlap(box_a, box_b),
        _ => true,
    }
}

/// Candidate pairs by brute force: every `a < b` pair through the
/// shared predicate, in `(a, b)` order. The R4 reference.
pub fn brute_force_pairs(bodies: &[RigidBody], inflation_m: f64) -> Vec<(usize, usize)> {
    let aabbs: Vec<Option<Aabb>> = bodies
        .iter()
        .map(|body| inflated_world_aabb(body, inflation_m))
        .collect();
    let mut pairs = Vec::new();
    for a in 0..bodies.len() {
        for b in (a + 1)..bodies.len() {
            if is_candidate(bodies, &aabbs, a, b) {
                pairs.push((a, b));
            }
        }
    }
    pairs
}

/// One BVH node: an AABB plus either a leaf range into the entry
/// order or two child node indices.
#[derive(Debug, Clone)]
struct BvhNode {
    aabb: Aabb,
    kind: BvhNodeKind,
}

#[derive(Debug, Clone)]
enum BvhNodeKind {
    Leaf { start: usize, count: usize },
    Inner { left: usize, right: usize },
}

/// A static BVH over inflated body AABBs, built top-down by median
/// centroid split. "Static" means the tree is a snapshot: it is
/// rebuilt from current transforms on every detect step rather than
/// refitted, so it can never be stale. Bodies without a finite AABB
/// (planes) are not in the tree; they pair through the shared
/// predicate outside it.
#[derive(Debug, Clone)]
pub struct StaticBvh {
    nodes: Vec<BvhNode>,
    /// Body indices in leaf order.
    order: Vec<usize>,
    /// Inflated AABB per entry in `order` (parallel array).
    entry_aabbs: Vec<Aabb>,
}

impl StaticBvh {
    /// Builds the tree over `(body_index, inflated_aabb)` entries.
    /// Deterministic: centroid sort keys are `(centroid[axis],
    /// body_index)` with a total float ordering, splits are at the
    /// median, and the split axis is the largest centroid extent
    /// (lowest axis on a tie).
    pub fn build(entries: &[(usize, Aabb)]) -> Self {
        let centroids: Vec<DVec3> = entries.iter().map(|(_, aabb)| aabb.center()).collect();
        let mut order: Vec<usize> = (0..entries.len()).collect();
        let mut nodes = Vec::new();
        if !entries.is_empty() {
            build_node(
                entries,
                &centroids,
                &mut order,
                0,
                entries.len(),
                0,
                &mut nodes,
            );
        }
        Self {
            nodes,
            order: order.iter().map(|&i| entries[i].0).collect(),
            entry_aabbs: order.iter().map(|&i| entries[i].1).collect(),
        }
    }

    /// Number of tree nodes (0 for an empty tree). Reported for
    /// diagnostics; the pair set is the gate, not the shape.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Deepest level reached (root is 0), capped at
    /// [`BVH_MAX_DEPTH`] by construction.
    pub fn depth(&self) -> usize {
        fn depth(nodes: &[BvhNode], index: usize) -> usize {
            match nodes[index].kind {
                BvhNodeKind::Leaf { .. } => 0,
                BvhNodeKind::Inner { left, right } => {
                    1 + depth(nodes, left).max(depth(nodes, right))
                }
            }
        }
        if self.nodes.is_empty() {
            0
        } else {
            depth(&self.nodes, 0)
        }
    }

    /// Appends the body indices whose inflated AABB overlaps
    /// `query` to `out`, in tree order (callers sort). Overlap is
    /// tested per entry at the leaves, so the result is exact, not
    /// node-approximate.
    pub fn query_overlaps(&self, query: &Aabb, out: &mut Vec<usize>) {
        if self.nodes.is_empty() {
            return;
        }
        // Fixed stack: depth is capped at BVH_MAX_DEPTH, so the
        // frontier never exceeds depth + 1 entries.
        let mut stack = [0_usize; BVH_MAX_DEPTH + 2];
        let mut stack_len = 1_usize;
        while stack_len > 0 {
            stack_len -= 1;
            let index = stack[stack_len];
            let node = &self.nodes[index];
            if !aabbs_overlap(&node.aabb, query) {
                continue;
            }
            match node.kind {
                BvhNodeKind::Leaf { start, count } => {
                    for entry in start..(start + count) {
                        if aabbs_overlap(&self.entry_aabbs[entry], query) {
                            out.push(self.order[entry]);
                        }
                    }
                }
                BvhNodeKind::Inner { left, right } => {
                    stack[stack_len] = left;
                    stack[stack_len + 1] = right;
                    stack_len += 2;
                }
            }
        }
    }
}

/// Recursive median-split build. `order[start..end]` holds entry
/// indices (into `entries`); the node covering them is appended to
/// `nodes` and its index returned. Children are built after the
/// parent slot is reserved so node indices stay stable.
fn build_node(
    entries: &[(usize, Aabb)],
    centroids: &[DVec3],
    order: &mut [usize],
    start: usize,
    end: usize,
    depth: usize,
    nodes: &mut Vec<BvhNode>,
) -> usize {
    let mut aabb = entries[order[start]].1;
    let mut centroid_min = centroids[order[start]];
    let mut centroid_max = centroid_min;
    for &entry in &order[(start + 1)..end] {
        aabb = aabb.union(&entries[entry].1);
        centroid_min = centroid_min.min(centroids[entry]);
        centroid_max = centroid_max.max(centroids[entry]);
    }
    let count = end - start;
    let extent: DVec3 = centroid_max - centroid_min;
    if count <= BVH_LEAF_SIZE || depth >= BVH_MAX_DEPTH || extent.max_element() <= 0.0 {
        nodes.push(BvhNode {
            aabb,
            kind: BvhNodeKind::Leaf { start, count },
        });
        return nodes.len() - 1;
    }
    // Largest centroid extent axis; lowest axis wins a tie.
    let axis = if extent.x >= extent.y && extent.x >= extent.z {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    };
    // Median partition (not a full sort): the left half holds the
    // lower centroids. `select_nth_unstable_by` is deterministic
    // for a given input order and comparator, and the comparator
    // is a total order (centroid, then body index), so the tree
    // shape is reproducible.
    let mid = start + count / 2;
    order[start..end].select_nth_unstable_by(mid - start, |&i, &j| {
        centroids[i][axis]
            .total_cmp(&centroids[j][axis])
            .then(entries[i].0.cmp(&entries[j].0))
    });
    let node_index = nodes.len();
    nodes.push(BvhNode {
        aabb,
        kind: BvhNodeKind::Leaf { start, count },
    });
    let left = build_node(entries, centroids, order, start, mid, depth + 1, nodes);
    let right = build_node(entries, centroids, order, mid, end, depth + 1, nodes);
    nodes[node_index].kind = BvhNodeKind::Inner { left, right };
    node_index
}

/// Candidate pairs through the BVH: each dynamic body queries the
/// tree with its inflated AABB (a dynamic plane, which the solver
/// refuses by name before detection, would pair with everything —
/// handled by the same outside-the-tree path as static planes), and
/// plane pairs are added through the shared predicate. The result
/// is sorted into `(a, b)` order and deduplicated, so it is the
/// identical list [`brute_force_pairs`] returns.
pub fn bvh_pairs(bodies: &[RigidBody], inflation_m: f64) -> Vec<(usize, usize)> {
    let aabbs: Vec<Option<Aabb>> = bodies
        .iter()
        .map(|body| inflated_world_aabb(body, inflation_m))
        .collect();
    let entries: Vec<(usize, Aabb)> = aabbs
        .iter()
        .enumerate()
        .filter_map(|(index, aabb)| aabb.map(|aabb| (index, aabb)))
        .collect();
    let bvh = StaticBvh::build(&entries);

    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut hits: Vec<usize> = Vec::new();
    for (a, body) in bodies.iter().enumerate() {
        if body.state != BodyState::Dynamic {
            continue;
        }
        match &aabbs[a] {
            Some(query) => {
                hits.clear();
                bvh.query_overlaps(query, &mut hits);
                for &b in &hits {
                    if b != a {
                        pairs.push((a.min(b), a.max(b)));
                    }
                }
            }
            None => {
                // Dynamic plane: no AABB, pairs with every other
                // body. The evolution refuses this body by name
                // before detection; the broadphase still answers
                // consistently with brute force if asked directly.
                for b in 0..bodies.len() {
                    if b != a {
                        pairs.push((a.min(b), a.max(b)));
                    }
                }
            }
        }
    }
    // Pairs where neither side queried: a non-dynamic plane against
    // a dynamic body is already covered by the dynamic body's query
    // only if the plane were in the tree — it is not. Add every
    // plane pair through the shared predicate.
    for a in 0..bodies.len() {
        if aabbs[a].is_some() {
            continue;
        }
        for b in 0..bodies.len() {
            if b != a && is_candidate(bodies, &aabbs, a.min(b), a.max(b)) {
                pairs.push((a.min(b), a.max(b)));
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

/// Candidate pairs by the selected mode. Both modes return the
/// identical sorted list; the mode only changes the cost.
pub fn broadphase_pairs(
    bodies: &[RigidBody],
    mode: BroadphaseMode,
    inflation_m: f64,
) -> Vec<(usize, usize)> {
    match mode {
        BroadphaseMode::BruteForce => brute_force_pairs(bodies, inflation_m),
        BroadphaseMode::Bvh => bvh_pairs(bodies, inflation_m),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::RigidShape;
    use glam::DQuat;
    use std::time::Instant;

    /// Deterministic xorshift64* PRNG for randomized scenes: same
    /// seed, same scene, on every platform (no `rand` dependency,
    /// no hash maps).
    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn unit(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
        }
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.unit()
        }
    }

    fn random_body(rng: &mut Rng, id: u64, spread_m: f64) -> RigidBody {
        let state = match rng.next_u64() % 4 {
            0 => BodyState::Static,
            1 => BodyState::Kinematic,
            2 => BodyState::Sleeping,
            _ => BodyState::Dynamic,
        };
        let shape = match rng.next_u64() % 5 {
            0 => RigidShape::Sphere {
                radius_m: rng.range(0.1, 0.8),
                shell: false,
            },
            1 => RigidShape::Box {
                half_extents_m: [
                    rng.range(0.1, 0.7),
                    rng.range(0.1, 0.7),
                    rng.range(0.1, 0.7),
                ],
                margin_m: 0.0,
            },
            2 => RigidShape::Capsule {
                radius_m: rng.range(0.1, 0.4),
                half_height_m: rng.range(0.0, 0.6),
            },
            3 => RigidShape::Plane {
                normal: [0.0, 1.0, 0.0],
                offset_m: rng.range(-1.0, 1.0),
            },
            _ => RigidShape::Box {
                half_extents_m: [0.5, 0.5, 0.5],
                margin_m: 0.05,
            },
        };
        // A dynamic plane is refused by the solver, but the
        // broadphase must still answer for it consistently.
        let mass = if state == BodyState::Dynamic {
            1.0
        } else {
            0.0
        };
        let mut body = RigidBody::new(
            id,
            &format!("body{id}"),
            state,
            mass,
            DVec3::new(
                rng.range(-spread_m, spread_m),
                rng.range(-spread_m, spread_m),
                rng.range(-spread_m, spread_m),
            ),
            DVec3::ZERO,
            shape,
        )
        .unwrap();
        let axis = DVec3::new(
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        );
        if axis.length_squared() > 1e-6 {
            body.rotation = DQuat::from_axis_angle(axis.normalize(), rng.range(0.0, 3.0));
        }
        body
    }

    #[test]
    fn bvh_pair_set_identical_to_brute_force_randomized() {
        // Take-plan R4 gate: pair counts (here, the exact ordered
        // pair list) identical to brute force on random scenes.
        // 100 bodies, many randomized configurations, several
        // inflations including zero.
        let mut total_pairs = 0_usize;
        for config in 0..60_u64 {
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ config.wrapping_mul(0x100_0000_01B3));
            // Alternate sparse and dense spreads so both the empty
            // and the crowded pair regimes are exercised.
            let spread = if config % 2 == 0 { 6.0 } else { 1.5 };
            let bodies: Vec<RigidBody> = (0..100)
                .map(|id| random_body(&mut rng, id, spread))
                .collect();
            for inflation in [0.0, 0.01, 0.1] {
                let brute = brute_force_pairs(&bodies, inflation);
                let bvh = bvh_pairs(&bodies, inflation);
                assert_eq!(
                    brute, bvh,
                    "config {config} inflation {inflation}: pair lists differ"
                );
                total_pairs += brute.len();
            }
        }
        // The gate is vacuous if no pairs were ever generated.
        assert!(total_pairs > 1000, "only {total_pairs} pairs exercised");
    }

    #[test]
    fn bvh_pairs_identical_over_1000_moving_steps() {
        // Take-plan R4 gate, second half: 100 bodies over 1,000
        // steps. Bodies drift on fixed velocities with wall bounces
        // in a 12 m cube (kinematic motion; the broadphase does not
        // care who moved them), and the pair list must match brute
        // force at every step.
        let mut rng = Rng(0x1234_5678_9ABC_DEF0);
        let mut bodies: Vec<RigidBody> = (0..100)
            .map(|id| {
                let mut body = random_body(&mut rng, id, 5.0);
                if matches!(body.shape, RigidShape::Plane { .. }) {
                    body.shape = RigidShape::Sphere {
                        radius_m: 0.4,
                        shell: false,
                    };
                }
                body.velocity_m_s = DVec3::new(
                    rng.range(-1.5, 1.5),
                    rng.range(-1.5, 1.5),
                    rng.range(-1.5, 1.5),
                );
                body
            })
            .collect();
        // One static ground plane so plane pairing is exercised
        // throughout, not just in the randomized configs.
        bodies[0].shape = RigidShape::Plane {
            normal: [0.0, 1.0, 0.0],
            offset_m: -6.0,
        };
        bodies[0].state = BodyState::Static;

        let dt = 1.0 / 60.0;
        let mut total_pairs = 0_usize;
        for step in 0..1000 {
            for body in &mut bodies[1..] {
                body.position_m += body.velocity_m_s * dt;
                for axis in 0..3 {
                    if body.position_m[axis].abs() > 6.0 {
                        body.velocity_m_s[axis] = -body.velocity_m_s[axis];
                        body.position_m[axis] = body.position_m[axis].clamp(-6.0, 6.0);
                    }
                }
            }
            let brute = brute_force_pairs(&bodies, 0.01);
            let bvh = bvh_pairs(&bodies, 0.01);
            assert_eq!(brute, bvh, "step {step}: pair lists differ");
            total_pairs += brute.len();
        }
        assert!(total_pairs > 1000, "only {total_pairs} pairs exercised");
    }

    #[test]
    fn bvh_deterministic_same_scene_same_pairs() {
        // Same scene + seed -> same pairs, and the tree shape is
        // reproducible too.
        let build = || {
            let mut rng = Rng(42);
            (0..100)
                .map(|id| random_body(&mut rng, id, 3.0))
                .collect::<Vec<_>>()
        };
        let first = build();
        let second = build();
        assert_eq!(bvh_pairs(&first, 0.01), bvh_pairs(&second, 0.01));
        let entries: Vec<(usize, Aabb)> = first
            .iter()
            .enumerate()
            .filter_map(|(i, b)| inflated_world_aabb(b, 0.01).map(|a| (i, a)))
            .collect();
        let tree_a = StaticBvh::build(&entries);
        let tree_b = StaticBvh::build(&entries);
        assert_eq!(tree_a.node_count(), tree_b.node_count());
        assert_eq!(tree_a.depth(), tree_b.depth());
        assert!(tree_a.depth() <= BVH_MAX_DEPTH);
    }

    #[test]
    fn candidate_rule_dynamic_first_and_plane_pairs() {
        // Two static overlapping boxes: no candidate (neither
        // dynamic). Make one dynamic: candidate. A static plane
        // pairs with a dynamic body anywhere, not with a static one.
        let make = |id: u64, state: BodyState, x: f64, shape: RigidShape| {
            RigidBody::new(
                id,
                &format!("b{id}"),
                state,
                if state == BodyState::Dynamic {
                    1.0
                } else {
                    0.0
                },
                DVec3::new(x, 0.0, 0.0),
                DVec3::ZERO,
                shape,
            )
            .unwrap()
        };
        let box_shape = RigidShape::Box {
            half_extents_m: [0.5; 3],
            margin_m: 0.0,
        };
        let plane = RigidShape::Plane {
            normal: [0.0, 1.0, 0.0],
            offset_m: -100.0,
        };
        let bodies = vec![
            make(0, BodyState::Static, 0.0, box_shape),
            make(1, BodyState::Static, 0.5, box_shape),
            make(2, BodyState::Dynamic, 0.25, box_shape),
            make(3, BodyState::Static, 0.0, plane),
            make(4, BodyState::Dynamic, 50.0, box_shape),
        ];
        let expected = vec![(0, 2), (1, 2), (2, 3), (3, 4)];
        assert_eq!(brute_force_pairs(&bodies, 0.01), expected);
        assert_eq!(bvh_pairs(&bodies, 0.01), expected);
    }

    #[test]
    fn bvh_query_time_vs_brute_force_reported() {
        // Timing is reported, not gated (VM numbers, shared CPU):
        // the assertion is only that both paths answer identically
        // on the timed scene. Run with --nocapture to see the
        // measured times.
        let mut rng = Rng(0xDEAD_BEEF);
        let bodies: Vec<RigidBody> = (0..100)
            .map(|id| {
                let mut body = random_body(&mut rng, id, 6.0);
                if matches!(body.shape, RigidShape::Plane { .. }) {
                    body.shape = RigidShape::Sphere {
                        radius_m: 0.4,
                        shell: false,
                    };
                }
                body.state = BodyState::Dynamic;
                body
            })
            .collect();
        time_broadphase(&bodies, 200);
        // 1,000 bodies in a proportionally larger volume (same
        // density): where the BVH is expected to cross over.
        let mut rng = Rng(0xFEED_FACE);
        let bodies: Vec<RigidBody> = (0..1000)
            .map(|id| {
                let mut body = random_body(&mut rng, id, 13.0);
                if matches!(body.shape, RigidShape::Plane { .. }) {
                    body.shape = RigidShape::Sphere {
                        radius_m: 0.4,
                        shell: false,
                    };
                }
                body.state = BodyState::Dynamic;
                body
            })
            .collect();
        time_broadphase(&bodies, 20);
    }

    fn time_broadphase(bodies: &[RigidBody], reps: usize) {
        let start = Instant::now();
        let mut brute_pairs = Vec::new();
        for _ in 0..reps {
            brute_pairs = brute_force_pairs(bodies, 0.01);
        }
        let brute_time = start.elapsed();
        let start = Instant::now();
        let mut bvh_pair_list = Vec::new();
        for _ in 0..reps {
            bvh_pair_list = bvh_pairs(bodies, 0.01);
        }
        let bvh_time = start.elapsed();
        assert_eq!(brute_pairs, bvh_pair_list);
        eprintln!(
            "broadphase timing ({} dynamic bodies, {reps} reps, {} pairs): \
             brute force {:?} ({:?}/call), BVH {:?} ({:?}/call)",
            bodies.len(),
            brute_pairs.len(),
            brute_time,
            brute_time / reps as u32,
            bvh_time,
            bvh_time / reps as u32
        );
    }
}
