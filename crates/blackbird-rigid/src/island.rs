//! Constraint islands and full-island sleep (step R7).
//!
//! Design (take-plan §3.3, adapted): bodies are nodes, constraints
//! are edges — contact manifolds and unbroken joints between two
//! dynamic/sleeping bodies. An island is a connected component.
//! Static and kinematic bodies are island boundaries, not members:
//! two crates resting on the same ground plane are two islands
//! (the ground does not couple them), while two crates stacked on
//! each other are one.
//!
//! What is built: island detection (deterministic union-find,
//! islands sorted by smallest body index, members in index order)
//! and **full-island sleep**, opt-in via
//! `RigidSolverSettings::sleep_enabled` (default off, so every
//! pre-R7 gated scene is bit-identical). An awake island sleeps
//! when every member has stayed under the stated speed thresholds
//! for the stated number of consecutive substeps *and* the island
//! is supported — a contact or joint to a static/kinematic/sleeping
//! body, or zero gravity — so a slow island at a ballistic apex
//! never sleeps mid-air. A driven hinge keeps its island awake
//! (the drive is an actuator; sleeping would freeze it short of
//! its target). Sleeping bodies keep the existing semantics:
//! never integrated, infinite mass in contacts and joints,
//! velocities zeroed at the transition.
//!
//! Wake: a sleeping island wakes when an awake dynamic body
//! in contact with it closes on the contact point past the
//! jitter floor (`evolution::SLEEP_WAKE_CONTACT_SPEED_M_S` --
//! a slow push wakes it; exact rest, sub-floor closing,
//! separating and purely tangential motion do not), when an
//! awake dynamic body jointed to it moves
//! past the jointed-motion jitter floor
//! (`evolution::SLEEP_WAKE_JOINTED_SPEED_M_S` -- a slow drag
//! through a taut rope wakes it; exact rest, sub-floor drift,
//! and a slack rope do not), when a kinematic body with stated
//! motion touches it, or when it loses support under gravity
//! (e.g. its support joint broke).
//! The whole island wakes together — that is the full-island
//! rule. **Partial sleep** (sleeping only the motionless bodies
//! inside an awake island) and **greedy constraint colouring /
//! island-group parallel solve** are `design-only`: the solve
//! stays serial and deterministic, and no parallel claim is made.
//! Island groups for parallel packing would build on
//! [`constraint_islands`] unchanged.

use crate::body::{BodyState, RigidBody};
use crate::joint::RigidJoint;
use crate::manifold::ContactManifold;

/// Whether a body can be an island member (dynamic or sleeping).
fn is_member(body: &RigidBody) -> bool {
    matches!(body.state, BodyState::Dynamic | BodyState::Sleeping)
}

/// Connected components of the constraint graph over
/// dynamic/sleeping bodies. Edges are contact manifolds and
/// unbroken joints whose endpoints are both members. Returns
/// islands sorted by smallest member index, members ascending —
/// deterministic for a given scene and contact set.
pub fn constraint_islands(
    bodies: &[RigidBody],
    joints: &[RigidJoint],
    manifolds: &[ContactManifold],
) -> Vec<Vec<usize>> {
    let n = bodies.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let union = |parent: &mut Vec<usize>, a: usize, b: usize| {
        let (ra, rb) = (find(parent, a), find(parent, b));
        if ra != rb {
            // Attach the larger root under the smaller so roots
            // are the island's smallest index.
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            parent[hi] = lo;
        }
    };
    for manifold in manifolds {
        if is_member(&bodies[manifold.a]) && is_member(&bodies[manifold.b]) {
            union(&mut parent, manifold.a, manifold.b);
        }
    }
    for joint in joints {
        if !joint.broken && is_member(&bodies[joint.a]) && is_member(&bodies[joint.b]) {
            union(&mut parent, joint.a, joint.b);
        }
    }
    let mut islands: Vec<Vec<usize>> = Vec::new();
    for (index, body) in bodies.iter().enumerate() {
        if !is_member(body) {
            continue;
        }
        let root = find(&mut parent, index);
        match islands.iter_mut().find(|island| island[0] == root) {
            Some(island) => island.push(index),
            None => islands.push(vec![index]),
        }
    }
    // Members were pushed in index order; islands are created in
    // order of their smallest member because roots are minima.
    islands
}

/// Whether an island is supported: any member in contact with, or
/// jointed to, a static/kinematic/sleeping body outside the
/// island. (Zero gravity is handled by the caller: unsupported
/// islands may sleep there, since nothing accelerates them.)
pub fn island_is_supported(
    island: &[usize],
    bodies: &[RigidBody],
    joints: &[RigidJoint],
    manifolds: &[ContactManifold],
) -> bool {
    let in_island = |index: usize| island.contains(&index);
    let supports = |index: usize| {
        matches!(
            bodies[index].state,
            BodyState::Static | BodyState::Kinematic | BodyState::Sleeping
        ) && !in_island(index)
    };
    for manifold in manifolds {
        if (in_island(manifold.a) && supports(manifold.b))
            || (in_island(manifold.b) && supports(manifold.a))
        {
            return true;
        }
    }
    for joint in joints {
        if joint.broken {
            continue;
        }
        if (in_island(joint.a) && supports(joint.b)) || (in_island(joint.b) && supports(joint.a)) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::RigidShape;
    use glam::DVec3;

    fn body(id: u64, name: &str, state: BodyState, x: f64) -> RigidBody {
        RigidBody::new(
            id,
            name,
            state,
            if state == BodyState::Dynamic {
                1.0
            } else {
                0.0
            },
            DVec3::new(x, 0.5, 0.0),
            DVec3::ZERO,
            RigidShape::Box {
                half_extents_m: [0.5; 3],
                margin_m: 0.0,
            },
        )
        .unwrap()
    }

    #[test]
    fn islands_split_at_static_boundaries_and_merge_on_constraints() {
        // Ground (static) + two crates resting on it but not on
        // each other + a third crate jointed to the first: islands
        // are {crate_a, crate_c} and {crate_b}; the ground is a
        // boundary, not a member.
        let bodies = vec![
            body(0, "ground", BodyState::Static, 0.0),
            body(1, "crate_a", BodyState::Dynamic, 0.0),
            body(2, "crate_b", BodyState::Dynamic, 3.0),
            body(3, "crate_c", BodyState::Dynamic, 0.0),
        ];
        let manifold = |a: usize, b: usize| ContactManifold {
            a,
            b,
            points: Vec::new(),
        };
        let manifolds = vec![manifold(0, 1), manifold(0, 2)];
        let joint = RigidJoint::new(
            crate::joint::JointParams {
                name: "link",
                kind: crate::joint::JointKind::Ball,
                a: 1,
                b: 3,
                anchor_a_m: DVec3::ZERO,
                anchor_b_m: DVec3::ZERO,
                axis_a: None,
                axis_b: None,
            },
            &bodies,
        )
        .unwrap();
        let islands = constraint_islands(&bodies, &[joint], &manifolds);
        assert_eq!(islands, vec![vec![1, 3], vec![2]]);
        // Support: both islands touch the static ground (crate_c
        // through crate_a's contact? No — support is per island:
        // {1,3} has manifold (0,1); {2} has (0,2)).
        assert!(island_is_supported(&islands[0], &bodies, &[], &manifolds));
        assert!(island_is_supported(&islands[1], &bodies, &[], &manifolds));
        // A lone dynamic body with no constraints is its own
        // unsupported island.
        let lone = vec![body(0, "lone", BodyState::Dynamic, 0.0)];
        let islands = constraint_islands(&lone, &[], &[]);
        assert_eq!(islands, vec![vec![0]]);
        assert!(!island_is_supported(&islands[0], &lone, &[], &[]));
    }
}
