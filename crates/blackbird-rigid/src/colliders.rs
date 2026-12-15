//! Evolution integration for R8 + cycle 7: the CCD sweep pass and
//! the static collider (terrain / triangle mesh) contact pass,
//! hooked into the `evolution` substep around the manifold contact
//! solve (R3+R5), which is untouched.
//!
//! Substep order with these passes active:
//!
//! ```text
//! ... velocity solve (manifolds), joint friction
//!   -> static collider velocity pass: contact points within the
//!      stated slop get normal + Coulomb friction impulses (with
//!      torque) before positions integrate, so a resting body on
//!      an incline does not creep by one substep of gravity slide
//!   -> CCD pass (only when enabled): earliest swept hit over all
//!      candidate pairs (dynamic-vs-dynamic and dynamic-vs-
//!      non-dynamic, full rigid motion incl. rotation) and
//!      sphere-vs-collider sweeps; advance every moving body to
//!      the hit, respond with a contact-point impulse, then
//!      re-sweep the remainder of the substep (bounded hits,
//!      labelled truncation)
//!   -> integrate positions (zero fraction when CCD ran: it
//!      already integrated the substep)
//!   -> static collider clamp: the same contact-point velocity
//!      solve (normal restitution + friction + torque) on
//!      penetrating points, then positional point correction
//!   -> split-impulse position solve (manifolds + joints)
//!   -> static collider clamp again
//! ```
//!
//! Honest limits, stated beside the results that use them:
//!
//! - Static collider contact is a persistent manifold of contact
//!   points (cycle 9): each point carries a stable identity —
//!   body, collider source (terrain or mesh index), and feature
//!   (box corner index 0..8, sphere/capsule probe index 0..3) —
//!   and its accumulated normal/friction impulse warm-starts the
//!   next substep on the same feature. An entry whose feature
//!   leaves the velocity slop is retained, impulse halved per
//!   missed substep, for `MAX_COLLIDER_MANIFOLD_MISSED_STEPS`
//!   substeps, then dropped; a normal that disagrees with the
//!   stored one (dot <= 0.99) re-solves cold on the same identity.
//!   The cache is bound to a scene key (body shapes + collider
//!   identity): stepping a different scene clears it, `run()`
//!   clears it, and a snapshot restore rebinds it to the
//!   fingerprinted scene. Points are solved with accumulated
//!   normal impulses and a Coulomb friction cone
//!   (`static_friction` / `dynamic_friction` settings, the manifold
//!   slip threshold), impulses applied at the contact points so
//!   torque/rolling/tipping respond. Positional correction is
//!   per-point (translation + rotation, velocity untouched), and
//!   a terrain/mesh vertex poking into a box face or within a
//!   capsule radius of its core segment is detected by a bounded
//!   candidate scan (cycle 10; past the scan cap on a dense
//!   collider it can be missed, and an edge-edge crossing with
//!   no vertex inside and corners clear is still missed —
//!   measured). Rolling resistance is not modelled beyond
//!   Coulomb friction at the contact point.
//! - Collider/manifold coupling (cycle 9, scoped/budgeted/
//!   reported cycle 10): the manifold velocity
//!   solve cannot see terrain support, so a stack on terrain
//!   alone kept a common downward velocity the collider pass
//!   removed only from the bottom body (measured: upper crates
//!   saturated at 3*g*dt and toppled within ~4 s). The velocity
//!   phase therefore alternates manifold and collider solves
//!   (bounded rounds, residual-stopped; see `evolution`) until
//!   the approaching velocity at manifold points is negligible.
//!   Scenes without colliders, or without manifold contacts, run
//!   exactly one round as before. Rounds past the first re-solve
//!   only the coupled groups and their bodies, contacts are
//!   generated once per velocity phase, a point-round work
//!   budget caps the rounds, and stopping at the bound with
//!   residual above tolerance is labelled in the run report
//!   (measured: 8-crate terrain stack residual 7.9e-3 m/s after
//!   24 rounds; 16-crate rests ~22 mm sunk).
//! - CCD is **opt-in** (`ccd_enabled`, default off, the R7 sleep
//!   precedent): every pre-R8 scene is bit-identical with it off.
//!   With it on, body pairs sweep their full rigid motion
//!   (relative translation + both rotations, conservative
//!   advancement; see `ccd`), sphere-vs-terrain/mesh sweeps are
//!   translational, and the remainder after each hit is re-swept
//!   up to `MAX_CCD_HITS_PER_SUBSTEP` hits; past that bound the
//!   rest of the substep integrates unswept and the truncation is
//!   counted in the report. Box/capsule sweeps against
//!   terrain/meshes sweep the full rigid motion (cycle 9, exact
//!   feature-pair separation; see `ccd`); convex-hull sweeps and
//!   raycast queries are design-only. Motion out of an existing
//!   collider contact is swept toward the obstacle ahead
//!   (cycle 10 separating-contact exclusion; before, sliding/
//!   separating bodies tunnelled walls with CCD on). A body
//!   pair already touching at fraction 0 is left to the manifold
//!   solve, and a shape part rotating into a surface being left
//!   is caught by the clamp, penetration bounded by the
//!   substep's angular travel at the bounding radius.
//! - With no terrain/meshes in the scene and CCD off, both passes
//!   are no-ops and the substep is exactly the R7 substep.

use glam::DVec3;

use crate::body::{BodyState, RigidBody};
use crate::broadphase::broadphase_pairs;
use crate::ccd::{
    bounding_radius_m, rotate_by, sweep_shape_mesh, sweep_shape_motion, sweep_shape_terrain,
    sweep_sphere_mesh, sweep_sphere_terrain, ShapeMotion, SweepHit,
};
use crate::error::RigidError;
use crate::evolution::{RigidSolverSettings, STATIC_FRICTION_SLIP_THRESHOLD_M_S};
use crate::geometry::{Aabb, RigidShape};
use crate::narrowphase::PlacedShape;
use crate::scene::RigidScene;

/// Most CCD hits acted on in one substep (cycle 7 remainder
/// re-sweep bound). Each hit re-sweeps the remainder, so a body
/// bouncing around a corner is caught hit by hit; past this bound
/// the rest of the substep integrates unswept and the truncation
/// is reported (`ccd_truncated_substeps`), never silent. Eight is
/// far above the gated corner case (2 hits) and bounds the
/// pathological grazing-contact loop.
pub const MAX_CCD_HITS_PER_SUBSTEP: usize = 8;

/// Most manifold/collider coupling rounds in one substep
/// (cycle 9): the velocity phase alternates the manifold solve
/// (which cannot see terrain/mesh support) with the collider
/// solve (which sees only the supported body) until the
/// approaching velocity at manifold points falls to
/// `COLLIDER_COUPLING_RESIDUAL_TOLERANCE_M_S`. Each round
/// contracts the residual by roughly the supported mass
/// fraction (2/3 for an equal three-crate stack), so 24 rounds
/// bound the worst residual near 1e-4 of its first-round value
/// while capping the cost on a large pile resting on terrain.
/// Scenes without colliders or without manifold contacts run
/// exactly one round, as before cycle 9.
pub const MAX_COLLIDER_COUPLING_ROUNDS: usize = 24;

/// Work budget for coupling rounds past the first, in
/// coupled-manifold-point rounds per substep (cycle 10): rounds
/// stop when `(rounds_run + 1) * coupled_points` would exceed
/// this, even if the residual is still above tolerance, and the
/// stop is labelled in the run report
/// (`collider_coupling_degraded_substeps` + warning) — never a
/// silent quality loss. Measured need (release, shared VM):
/// a 3-crate terrain stack (8 coupled points) and an 8-crate
/// stack (28 points) both run the full 24 rounds with the
/// residual still above tolerance at height (the 16-crate stack
/// rests sunk 22 mm), and each round re-runs the coupled group
/// solve, whose dense active-set cost grows superlinearly in
/// points — a 16-crate terrain stack measured ~86x the
/// plane-stack step cost. 4096 point-rounds keeps stacks up to
/// ~170 coupled points at the full 24 rounds and bounds a
/// 512-point pile to 8 rounds, where the residual contraction
/// per round is the labelled degradation.
pub const MAX_COLLIDER_COUPLING_WORK_POINT_ROUNDS: usize = 4096;

/// Approaching-velocity residual [m/s] at manifold points below
/// which coupling rounds stop: at dt = 1/60 this is under
/// 5 micrometres of sink per substep, far inside the positional
/// correction's authority, and 2000x below the 0.49 m/s residual
/// the uncoupled solve saturated at on a terrain-only stack.
pub const COLLIDER_COUPLING_RESIDUAL_TOLERANCE_M_S: f64 = 2.5e-4;

/// Separation [m] within which a static-collider contact point
/// counts for the pre-integration velocity pass (speculative
/// contact, the manifold detection margin's analogue for
/// colliders). A resting body sits at penetration ~0 after the
/// clamp, so the slop only has to cover push-out residue; a fast
/// body inside the slop bounces at most this far early.
pub const COLLIDER_VELOCITY_SLOP_M: f64 = 0.005;

/// Tangential tolerance [m] for a box-corner mesh contact: the
/// corner's offset from the closest point, measured in the
/// triangle's plane, must be within this for the corner to count
/// as over the surface. Without it, a corner below the *plane
/// extension* of a distant open mesh (a deck quad metres away)
/// reads as metres of penetration — the mesh signed distance
/// signs by plane side, so depth becomes the full Euclidean
/// distance to the far triangle — and the contact solve launches
/// the body (measured cycle 8: a resting stack beside a deck
/// quad exploded at step ~30). 1 cm is the corner-sampling edge
/// tolerance: a corner that far past an edge is beside the
/// surface, not on it.
pub const MESH_CONTACT_TANGENTIAL_TOLERANCE_M: f64 =
    blackbird_core::scene::RIGID_MESH_SURFACE_TANGENTIAL_TOLERANCE_M;

/// Velocity-solve iterations over one body's collider contact
/// points (normal accumulation, then friction). Four matches the
/// manifold velocity iteration default; the points of one body
/// against a static collider converge in a few Gauss–Seidel passes.
const COLLIDER_VELOCITY_ITERATIONS: usize = 4;

/// Most candidate mesh triangles scanned for vertex-in-face
/// contacts per body per mesh (cycle 10). Corner/probe sampling
/// misses a collider vertex inside a box face (measured: a box
/// fell through a 0.3 m mesh spike with zero contacts ever
/// generated; a capsule fell past a spike apex between probes),
/// so contact generation also queries collider vertices against
/// the box volume / capsule core segment. The scan is BVH-pruned
/// to the body AABB and capped here so a dense mesh under a large
/// body cannot make contact generation unbounded; past the cap
/// the vertex miss class returns for the unscanned region,
/// labelled in the module docs.
pub const MAX_COLLIDER_VERTEX_SCAN_TRIANGLES: usize = 8192;

/// Most terrain grid nodes scanned for vertex-in-face contacts
/// per body (cycle 10; the terrain analogue of
/// `MAX_COLLIDER_VERTEX_SCAN_TRIANGLES`, same value as the CCD
/// terrain candidate window). Past the cap the window is scanned
/// on a stride, so a peak between strided nodes can be missed.
pub const MAX_COLLIDER_VERTEX_SCAN_NODES: usize = 16_384;

/// A vertex contact is kept only when it is deeper than the best
/// corner/probe contact from the same collider by more than this
/// [m] (cycle 10). On flat ground a grid node/mesh vertex resting
/// exactly in the box face plane would otherwise add a fifth
/// support point and change every resting trajectory for no
/// physical gain; a spike poking into the face is centimetres
/// deeper than the corners and passes easily. 0.1 mm is far above
/// the clamp's push-out residue and far below any spike that
/// matters.
const VERTEX_CONTACT_DEEPER_MARGIN_M: f64 = 1e-4;

/// Persistent-manifold feature index of the first box face-vertex
/// contact (cycle 10): box corners keep 0..8, face-vertex
/// contacts take 8..14 (axis-major, negative face first), capsule
/// probes keep 0..3 and capsule vertex contacts take 3..6
/// (deepest per segment third). The
/// identity space per body per collider source is therefore
/// 0..14, which the snapshot budget mirrors.
pub const COLLIDER_VERTEX_FEATURE_BASE: u32 = 8;

/// Features per body per collider source in the persistent
/// collider manifold identity space (cycle 10: box corners 0..8
/// plus face-vertex 8..14; capsule probes/vertex 0..6 and sphere
/// probe 0 are subsets).
pub const MAX_COLLIDER_FEATURES_PER_SOURCE: usize = 14;

/// Over-the-surface check for a point against its closest mesh
/// point (see `MESH_CONTACT_TANGENTIAL_TOLERANCE_M`): the
/// tangential offset from the closest point, in the closest
/// triangle's plane, within tolerance. A point below a distant
/// mesh's plane extension is beside the surface, not metres
/// inside it; a point inside a closed mesh projects onto its
/// closest face (tangential ~0).
fn mesh_over_surface(
    mesh: &crate::mesh::TriangleMesh,
    point: DVec3,
    closest: &crate::mesh::MeshClosest,
) -> bool {
    mesh.triangle_face_normal(closest.triangle)
        .map(|face_normal| {
            let delta = point - closest.point_m;
            let tangential = delta - face_normal * face_normal.dot(delta);
            tangential.length() <= MESH_CONTACT_TANGENTIAL_TOLERANCE_M
        })
        .unwrap_or(false)
}

fn inv_mass(body: &RigidBody) -> f64 {
    if body.state == BodyState::Dynamic {
        body.inv_mass
    } else {
        0.0
    }
}

fn inv_inertia_world(body: &RigidBody, vector: DVec3) -> DVec3 {
    if body.state != BodyState::Dynamic {
        return DVec3::ZERO;
    }
    let local = body.rotation.inverse() * vector;
    let scaled = DVec3::new(
        local.x / body.inertia_diag_kg_m2[0],
        local.y / body.inertia_diag_kg_m2[1],
        local.z / body.inertia_diag_kg_m2[2],
    );
    body.rotation * scaled
}

/// Generalised inverse mass along `direction` at offset `r`.
fn generalized_inv_mass(body: &RigidBody, r: DVec3, direction: DVec3) -> f64 {
    inv_mass(body) + direction.dot(inv_inertia_world(body, r.cross(direction)).cross(r))
}

/// Applies a velocity-level impulse at offset `r` (dynamic only).
fn apply_impulse(body: &mut RigidBody, impulse: DVec3, r: DVec3) {
    if body.state != BodyState::Dynamic {
        return;
    }
    body.velocity_m_s += impulse * body.inv_mass;
    body.angular_velocity_rad_s += inv_inertia_world(body, r.cross(impulse));
}

/// Restitution target for an approach speed: reflect scaled by the
/// restitution coefficient past the threshold, cancel below it
/// (the manifold solve's rule).
fn restitution_target_vn(vn: f64, settings: &RigidSolverSettings) -> f64 {
    if -vn > settings.restitution_threshold_m_s {
        -settings.restitution * vn
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------
// CCD pass (cycle 7: dynamic/angular sweeps + remainder re-sweep)
// ---------------------------------------------------------------------

/// One earliest CCD event in the remaining substep time.
struct CcdEvent {
    fraction: f64,
    hit: SweepHit,
    /// Moving dynamic body index.
    moving: usize,
    /// Target body index, or `None` for a terrain/mesh hit.
    target: Option<usize>,
}

fn shape_motion(body: &RigidBody) -> ShapeMotion {
    ShapeMotion {
        placed: PlacedShape {
            shape: body.shape,
            position_m: body.position_m,
            rotation: body.rotation,
        },
        velocity_m_s: body.velocity_m_s,
        angular_velocity_rad_s: body.angular_velocity_rad_s,
    }
}

/// Travel bound [m] of one body over `dt`: centre travel plus
/// angular travel at the bounding radius (plane: centre travel
/// only; the pair inflation is a superset filter, and a rotating
/// plane pairs with everything through the broadphase rule).
fn travel_bound_m(body: &RigidBody, dt: f64) -> f64 {
    let linear = body.velocity_m_s.length() * dt;
    let angular = bounding_radius_m(&body.shape)
        .map(|radius| body.angular_velocity_rad_s.length() * dt * radius)
        .unwrap_or(0.0);
    linear + angular
}

/// Earliest swept hit in the next `remaining_s`, over broadphase
/// candidate pairs (inflated by the largest travel bound, so any
/// pair that can meet is a candidate) and shape-vs-collider
/// sweeps (sphere translational; box/capsule full motion, cycle 9). Hits at fraction 0 (already touching) are left to the
/// manifold/contact solve.
fn earliest_ccd_event(
    scene: &RigidScene,
    settings: &RigidSolverSettings,
    remaining_s: f64,
) -> Result<Option<CcdEvent>, RigidError> {
    let inflation = scene
        .bodies
        .iter()
        .filter(|b| matches!(b.state, BodyState::Dynamic | BodyState::Kinematic))
        .map(|b| travel_bound_m(b, remaining_s))
        .fold(0.0_f64, f64::max);
    let mut earliest: Option<CcdEvent> = None;
    let mut consider = |event: CcdEvent| {
        if event.fraction > 0.0
            && earliest
                .as_ref()
                .is_none_or(|prev| event.fraction < prev.fraction)
        {
            earliest = Some(event);
        }
    };
    for (a, b) in broadphase_pairs(&scene.bodies, settings.broadphase, inflation) {
        // Moving = the dynamic body; both dynamic: a moves against
        // b (relative motion makes the choice symmetric).
        let (moving, target) = if scene.bodies[a].state == BodyState::Dynamic {
            (a, b)
        } else if scene.bodies[b].state == BodyState::Dynamic {
            (b, a)
        } else {
            continue;
        };
        let hit = sweep_shape_motion(
            &shape_motion(&scene.bodies[moving]),
            &shape_motion(&scene.bodies[target]),
            remaining_s,
        )?;
        if let Some(hit) = hit {
            consider(CcdEvent {
                fraction: hit.fraction,
                hit,
                moving,
                target: Some(target),
            });
        }
    }
    for (index, body) in scene.bodies.iter().enumerate() {
        if body.state != BodyState::Dynamic {
            continue;
        }
        // Box/capsule vs terrain/mesh: full rigid-motion sweep
        // (cycle 9). Sphere keeps the translational sweep below,
        // bit-identical to the pre-cycle-9 path.
        if matches!(
            body.shape,
            RigidShape::Box { .. } | RigidShape::Capsule { .. }
        ) {
            let motion = shape_motion(body);
            if let Some(terrain) = &scene.terrain {
                if let Some(hit) = sweep_shape_terrain(&motion, remaining_s, terrain)? {
                    consider(CcdEvent {
                        fraction: hit.fraction,
                        hit,
                        moving: index,
                        target: None,
                    });
                }
            }
            for mesh in &scene.static_meshes {
                if let Some(hit) = sweep_shape_mesh(&motion, remaining_s, mesh)? {
                    consider(CcdEvent {
                        fraction: hit.fraction,
                        hit,
                        moving: index,
                        target: None,
                    });
                }
            }
            continue;
        }
        if let RigidShape::Sphere { radius_m, .. } = body.shape {
            let displacement = body.velocity_m_s * remaining_s;
            if displacement == DVec3::ZERO {
                continue;
            }
            if let Some(terrain) = &scene.terrain {
                if let Some(hit) =
                    sweep_sphere_terrain(body.position_m, radius_m, displacement, terrain)?
                {
                    consider(CcdEvent {
                        fraction: hit.fraction,
                        hit,
                        moving: index,
                        target: None,
                    });
                }
            }
            for mesh in &scene.static_meshes {
                if let Some(hit) = sweep_sphere_mesh(body.position_m, radius_m, displacement, mesh)?
                {
                    consider(CcdEvent {
                        fraction: hit.fraction,
                        hit,
                        moving: index,
                        target: None,
                    });
                }
            }
        }
    }
    Ok(earliest)
}

/// Advances every dynamic/kinematic body on its stated velocity
/// for `dt_s` (position and rotation). Static/sleeping bodies do
/// not move.
fn advance_bodies(scene: &mut RigidScene, dt_s: f64) {
    if dt_s <= 0.0 {
        return;
    }
    for body in &mut scene.bodies {
        if matches!(body.state, BodyState::Dynamic | BodyState::Kinematic) {
            body.position_m += body.velocity_m_s * dt_s;
            body.rotation = rotate_by(body.rotation, body.angular_velocity_rad_s, dt_s);
        }
    }
}

/// Contact-point impulse response for one CCD hit: cancel (or
/// reflect past the restitution threshold) the relative normal
/// velocity at the witness point, mass-weighted between the two
/// bodies (a non-dynamic target or collider is infinite mass).
/// Torque responds through the witness offset.
///
/// Collider hits (cycle 9) respond through the coupled
/// contact-point solve over every contact point at the hit pose
/// instead of the single sweep witness: a face-on box meets a
/// wall with four corners at once, and a single-corner impulse
/// cancels only the corner's normal velocity — measured centre
/// vx 100 -> 75 m/s plus spin, then tunnelling in the remainder.
/// The coupled solve distributes the impulse over the face and
/// cancels the approach without spurious torque. The
/// single-witness response remains the fallback when contact
/// generation finds no point at the hit pose (vertex-in-face).
fn respond_ccd_hit(scene: &mut RigidScene, event: &CcdEvent, settings: &RigidSolverSettings) {
    if event.target.is_none()
        && matches!(
            scene.bodies[event.moving].shape,
            RigidShape::Box { .. } | RigidShape::Capsule { .. }
        )
    {
        // Sphere hits keep the single-witness response bit for
        // bit: one probe point has no distribution problem, and
        // the coupled solve's friction measurably changed a
        // resting sphere's roll/sleep outcome (cycle 9).
        let contacts =
            body_collider_contacts(scene, event.moving, COLLIDER_VELOCITY_SLOP_M);
        if !contacts.is_empty() {
            solve_collider_contact_velocity(
                &mut scene.bodies[event.moving],
                &contacts,
                settings,
                &[],
                false,
            );
            // Guarantee the hit itself is answered: contact
            // generation at the hit pose can miss the struck
            // feature (corner sampling against a terrain step:
            // the corner has not crossed the step sample yet, so
            // only flat-ground points generate and the approach
            // survives the coupled solve — measured tunnelling
            // onto the plateau). If the centre still approaches
            // along the hit normal past the restitution target,
            // cancel that residual at the centre of mass (the
            // sweep witness can be a far triangle vertex on a
            // tie, and an impulse there is a torque bomb —
            // measured; the coupled solve already distributed
            // what generation could see).
            // Only a converged hit earns the guarantee: a
            // grazing non-converged hit is a conservative
            // stopping point, not a struck surface, and cancelling
            // the centre approach there stops a sliding body far
            // from any obstacle (measured on dense flat terrain).
            if !event.hit.converged {
                return;
            }
            let body = &mut scene.bodies[event.moving];
            let vn = body.velocity_m_s.dot(event.hit.normal);
            let target_vn = restitution_target_vn(vn, settings);
            if vn < target_vn - 1e-9 {
                let impulse = (target_vn - vn) / inv_mass(body);
                if impulse.is_finite() {
                    apply_impulse(body, event.hit.normal * impulse, DVec3::ZERO);
                }
            }
            return;
        }
    }
    let normal = event.hit.normal;
    let point = event.hit.point_m;
    let moving = event.moving;
    let r_moving = point - scene.bodies[moving].position_m;
    let v_moving = scene.bodies[moving].velocity_at(r_moving);
    let (v_target, w_target, r_target) = match event.target {
        Some(target) => {
            let r = point - scene.bodies[target].position_m;
            (
                scene.bodies[target].velocity_at(r),
                generalized_inv_mass(&scene.bodies[target], r, normal),
                r,
            )
        }
        None => (DVec3::ZERO, 0.0, DVec3::ZERO),
    };
    let vn = (v_moving - v_target).dot(normal);
    if vn >= 0.0 {
        return;
    }
    let w = generalized_inv_mass(&scene.bodies[moving], r_moving, normal) + w_target;
    if w <= 0.0 || !w.is_finite() {
        return;
    }
    let impulse = (restitution_target_vn(vn, settings) - vn) / w;
    if !impulse.is_finite() {
        return;
    }
    apply_impulse(&mut scene.bodies[moving], normal * impulse, r_moving);
    if let Some(target) = event.target {
        apply_impulse(&mut scene.bodies[target], -normal * impulse, r_target);
    }
}

/// CCD pass: integrate the substep in swept segments. Returns
/// `(fractions, hits, truncated)` — fractions are all zero (this
/// pass integrated the whole substep, rotation included, so
/// `integrate_positions` must not move bodies again), hits is the
/// number of swept hits acted on, truncated is 1 when the hit
/// bound stopped the re-sweep and the remainder integrated
/// unswept.
pub fn ccd_advance(
    scene: &mut RigidScene,
    settings: &RigidSolverSettings,
    dt: f64,
) -> Result<(Vec<f64>, usize, usize), RigidError> {
    let mut remaining = dt;
    let mut hits = 0usize;
    let mut truncated = 0usize;
    while remaining > 0.0 {
        let Some(event) = earliest_ccd_event(scene, settings, remaining)? else {
            advance_bodies(scene, remaining);
            break;
        };
        if hits >= MAX_CCD_HITS_PER_SUBSTEP {
            // Bound reached: the rest integrates unswept, counted
            // and warned about in the report, never silent.
            advance_bodies(scene, remaining);
            truncated = 1;
            break;
        }
        advance_bodies(scene, remaining * event.fraction);
        remaining *= 1.0 - event.fraction;
        hits += 1;
        respond_ccd_hit(scene, &event, settings);
    }
    Ok((vec![0.0; scene.bodies.len()], hits, truncated))
}

// ---------------------------------------------------------------------
// Static collider contact points (cycle 7: friction/torque/manifold)
// ---------------------------------------------------------------------

/// One contact point against terrain or a mesh: witness point on
/// the collider surface, push-out normal, penetration depth
/// (negative = separated within the velocity slop).
/// Which static collider a contact point belongs to, so the
/// spawn deep-overlap warning can name it (refresh cycle 8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColliderSource {
    Terrain,
    Mesh(usize),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ColliderContact {
    /// Witness point on the collider surface.
    point_m: DVec3,
    /// Corresponding point on the body (probe-sphere surface /
    /// box corner): the impulse application point.
    body_point_m: DVec3,
    normal: DVec3,
    penetration_m: f64,
    /// Persistent-manifold identity (cycle 9): which collider,
    /// and which body feature (box corner 0..8, probe 0..3).
    source: ColliderSource,
    feature: u32,
}

/// Vertex-in-face contact points for one body against one
/// collider's candidate vertices (cycle 10): the feature pair
/// corner/probe sampling cannot see. Box: a vertex inside the box
/// (or within `slop_m` of a face, projection inside the face)
/// gives a contact at the vertex, normal opposing the closest
/// face's outward direction (the shortest exit, the clamp's
/// convention), penetration the depth to that face; deepest
/// vertex per face wins, feature `8 + face`. Capsule: a vertex
/// within radius+slop of the core segment (not just the three
/// probe spheres) gives one deepest contact, feature 3. Sphere
/// needs none (its probe query is exact). Edge-edge crossings
/// with no vertex inside and corners clear remain missed —
/// measured and labelled in the module docs.
fn vertex_contacts(
    body: &RigidBody,
    vertices: &[DVec3],
    source: ColliderSource,
    slop_m: f64,
) -> Vec<ColliderContact> {
    match body.shape {
        RigidShape::Box { half_extents_m, .. } => {
            let h = DVec3::from_array(half_extents_m);
            let mut deepest: [Option<ColliderContact>; 6] = [None; 6];
            for &vertex in vertices {
                let local = body.rotation.inverse() * (vertex - body.position_m);
                let depth = h - local.abs();
                let axis = if depth.x <= depth.y && depth.x <= depth.z {
                    0
                } else if depth.y <= depth.z {
                    1
                } else {
                    2
                };
                let penetration_m = depth[axis];
                if penetration_m <= -slop_m {
                    continue;
                }
                let sign = if local[axis] < 0.0 { -1.0 } else { 1.0 };
                let face = axis * 2 + usize::from(sign > 0.0);
                let mut outward_local = DVec3::ZERO;
                outward_local[axis] = sign;
                let mut body_local = local;
                body_local[axis] = sign * h[axis];
                let contact = ColliderContact {
                    point_m: vertex,
                    body_point_m: body.position_m + body.rotation * body_local,
                    normal: -(body.rotation * outward_local),
                    penetration_m,
                    source,
                    feature: COLLIDER_VERTEX_FEATURE_BASE + face as u32,
                };
                if deepest[face].is_none_or(|prev| penetration_m > prev.penetration_m) {
                    deepest[face] = Some(contact);
                }
            }
            deepest.into_iter().flatten().collect()
        }
        RigidShape::Capsule {
            radius_m,
            half_height_m,
        } => {
            let axis = body.rotation * DVec3::Y;
            let p = body.position_m + axis * half_height_m;
            let q = body.position_m - axis * half_height_m;
            let segment = q - p;
            let length_squared = segment.length_squared();
            let mut deepest: [Option<ColliderContact>; 3] = [None; 3];
            for &vertex in vertices {
                let t = if length_squared > 0.0 {
                    ((vertex - p).dot(segment) / length_squared).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let on_segment = p + segment * t;
                let delta = on_segment - vertex;
                let distance = delta.length();
                let penetration_m = radius_m - distance;
                if penetration_m <= -slop_m {
                    continue;
                }
                let normal = if distance > 0.0 {
                    delta / distance
                } else {
                    // Vertex on the core segment: any unit
                    // perpendicular is a shortest exit; pick the
                    // deterministic one furthest from the axis.
                    let helper = if axis.x.abs() <= axis.y.abs() && axis.x.abs() <= axis.z.abs() {
                        DVec3::X
                    } else if axis.y.abs() <= axis.z.abs() {
                        DVec3::Y
                    } else {
                        DVec3::Z
                    };
                    axis.cross(helper).normalize()
                };
                let third = ((t * 3.0) as usize).min(2);
                let contact = ColliderContact {
                    point_m: vertex,
                    body_point_m: on_segment - normal * radius_m,
                    normal,
                    penetration_m,
                    source,
                    feature: 3 + third as u32,
                };
                if deepest[third].is_none_or(|prev| penetration_m > prev.penetration_m) {
                    deepest[third] = Some(contact);
                }
            }
            deepest.into_iter().flatten().collect()
        }
        _ => Vec::new(),
    }
}

/// Body AABB expanded by `expand_m` (vertex-query candidate
/// window). `None` for a plane (no vertex query).
fn expanded_body_bounds(body: &RigidBody, expand_m: f64) -> Option<Aabb> {
    body.shape
        .bounding_box_transformed(body.position_m, body.rotation)
        .map(|bounds| Aabb {
            min: bounds.min - DVec3::splat(expand_m),
            max: bounds.max + DVec3::splat(expand_m),
        })
}

/// Contact points for one dynamic body against the terrain and
/// each mesh, keeping points with penetration above `-slop_m`.
/// Sphere/capsule: exact probe-sphere queries (capsule = cap +
/// centre probes). Box: corner queries (terrain bilinear surface,
/// mesh closest point). Cycle 10 adds vertex-in-face contacts
/// (collider vertices/nodes against the box volume or capsule
/// core segment, deepest per face/source, kept only when deeper
/// than the sampled contacts by
/// `VERTEX_CONTACT_DEEPER_MARGIN_M`); edge-edge crossings with no
/// vertex inside remain missed, stated in the module docs.
fn body_collider_contacts(scene: &RigidScene, index: usize, slop_m: f64) -> Vec<ColliderContact> {
    let body = &scene.bodies[index];
    let mut contacts = Vec::new();
    // Probe features: sphere centre = 0; capsule cap+, cap-,
    // centre = 0, 1, 2 (persistent-manifold identity, cycle 9).
    let probes: Vec<(DVec3, f64, u32)> = match body.shape {
        RigidShape::Sphere { radius_m, .. } => vec![(body.position_m, radius_m, 0)],
        RigidShape::Capsule {
            radius_m,
            half_height_m,
        } => {
            let axis = body.rotation * DVec3::Y;
            vec![
                (body.position_m + axis * half_height_m, radius_m, 0),
                (body.position_m - axis * half_height_m, radius_m, 1),
                (body.position_m, radius_m, 2),
            ]
        }
        _ => Vec::new(),
    };
    if let Some(terrain) = &scene.terrain {
        for &(centre, radius, feature) in &probes {
            if let Some(contact) = terrain.sphere_contact(centre, radius) {
                contacts.push(ColliderContact {
                    point_m: contact.point_m,
                    body_point_m: centre - contact.normal * radius,
                    normal: contact.normal,
                    penetration_m: contact.penetration_m,
                    source: ColliderSource::Terrain,
                    feature,
                });
            } else if let Some((distance, normal)) = terrain.approx_signed_distance(centre) {
                let penetration = radius - distance;
                if penetration > -slop_m {
                    contacts.push(ColliderContact {
                        point_m: centre - normal * distance,
                        body_point_m: centre - normal * radius,
                        normal,
                        penetration_m: penetration,
                        source: ColliderSource::Terrain,
                        feature,
                    });
                }
            }
        }
        if let RigidShape::Box { half_extents_m, .. } = body.shape {
            for (feature, corner) in box_corners(body.position_m, body.rotation, half_extents_m)
                .into_iter()
                .enumerate()
            {
                if let Some((height, normal)) = terrain.sample(corner.x, corner.z) {
                    // Signed distance to the bilinear surface along
                    // its normal (exact for a planar patch).
                    let signed = (corner.y - height) * normal.y;
                    if signed < slop_m {
                        contacts.push(ColliderContact {
                            point_m: corner - normal * signed,
                            body_point_m: corner,
                            normal,
                            penetration_m: -signed,
                            source: ColliderSource::Terrain,
                            feature: feature as u32,
                        });
                    }
                }
            }
        }
    }
    for (mesh_index, mesh) in scene.static_meshes.iter().enumerate() {
        for &(centre, radius, feature) in &probes {
            let closest = mesh.closest(centre);
            let penetration = radius - closest.signed_distance_m;
            // A probe centre below the plane extension of a far
            // open mesh signs its full Euclidean distance as
            // penetration (see MESH_CONTACT_TANGENTIAL_TOLERANCE_M);
            // a real contact has |signed distance| within the
            // probe radius plus slop.
            if penetration > -slop_m && closest.signed_distance_m > -(radius + slop_m) {
                contacts.push(ColliderContact {
                    point_m: closest.point_m,
                    body_point_m: centre - closest.normal * radius,
                    normal: closest.normal,
                    penetration_m: penetration,
                    source: ColliderSource::Mesh(mesh_index),
                    feature,
                });
            }
        }
        if let RigidShape::Box { half_extents_m, .. } = body.shape {
            for (feature, corner) in box_corners(body.position_m, body.rotation, half_extents_m)
                .into_iter()
                .enumerate()
            {
                let closest = mesh.closest(corner);
                // Over-the-surface check (see
                // MESH_CONTACT_TANGENTIAL_TOLERANCE_M): a corner
                // below a distant mesh's plane extension is beside
                // the surface, not metres inside it.
                let over_surface = mesh_over_surface(mesh, corner, &closest);
                if closest.signed_distance_m < slop_m && over_surface {
                    contacts.push(ColliderContact {
                        point_m: closest.point_m,
                        body_point_m: corner,
                        normal: closest.normal,
                        penetration_m: -closest.signed_distance_m,
                        source: ColliderSource::Mesh(mesh_index),
                        feature: feature as u32,
                    });
                }
            }
        }
    }
    // Vertex-in-face contacts (cycle 10), per collider source,
    // kept only when deeper than that source's sampled
    // corner/probe contacts by the stated margin (flat-ground
    // nodes in the face plane do not add a support point; a spike
    // inside the face does).
    if matches!(
        body.shape,
        RigidShape::Box { .. } | RigidShape::Capsule { .. }
    ) {
        if let Some(bounds) = expanded_body_bounds(body, slop_m) {
            let append_vertex = |contacts: &mut Vec<ColliderContact>,
                                 vertices: Vec<DVec3>,
                                 source: ColliderSource| {
                let best_sampled = contacts
                    .iter()
                    .filter(|contact| contact.source == source)
                    .map(|contact| contact.penetration_m)
                    .fold(f64::NEG_INFINITY, f64::max);
                for contact in vertex_contacts(body, &vertices, source, slop_m) {
                    if contact.penetration_m > best_sampled + VERTEX_CONTACT_DEEPER_MARGIN_M {
                        contacts.push(contact);
                    }
                }
            };
            if let Some(terrain) = &scene.terrain {
                let nodes = terrain.nodes_in_xz_window(
                    [bounds.min.x, bounds.min.z],
                    [bounds.max.x, bounds.max.z],
                    MAX_COLLIDER_VERTEX_SCAN_NODES,
                );
                append_vertex(&mut contacts, nodes, ColliderSource::Terrain);
            }
            for (mesh_index, mesh) in scene.static_meshes.iter().enumerate() {
                let vertices = mesh.vertices_in_aabb(&bounds, MAX_COLLIDER_VERTEX_SCAN_TRIANGLES);
                append_vertex(&mut contacts, vertices, ColliderSource::Mesh(mesh_index));
            }
        }
    }
    // Dedupe coincident points (capsule probes can coincide; a box
    // corner can meet terrain and a mesh at the same point). Keep
    // the deepest of a coincident set, deterministic order; the
    // kept point's identity is the deepest one's.
    let mut deduped: Vec<ColliderContact> = Vec::with_capacity(contacts.len());
    for contact in contacts {
        match deduped
            .iter_mut()
            .find(|prev| (prev.point_m - contact.point_m).length_squared() < 1e-18)
        {
            Some(prev) => {
                if contact.penetration_m > prev.penetration_m {
                    *prev = contact;
                }
            }
            None => deduped.push(contact),
        }
    }
    deduped
}

/// One dynamic body spawned deeply overlapping one static
/// collider (refresh cycle 8): the deepest spawn penetration
/// past the named threshold. See
/// `blackbird_core::scene::RIGID_COLLIDER_SPAWN_DEEP_OVERLAP_FRACTION`
/// for the threshold justification (half the smallest
/// dimension = the centre-inside line; resting/shallow contact
/// does not warn).
#[derive(Debug, Clone, PartialEq)]
pub struct ColliderSpawnOverlap {
    pub body_name: String,
    /// `terrain` for the heightfield, else the mesh name.
    pub collider_name: String,
    /// `heightfield` or `mesh`.
    pub collider_kind: &'static str,
    /// Deepest contact-point penetration at spawn [m], measured
    /// with the same probe/corner sampling the clamp uses (so a
    /// collider vertex inside a box face with no corner
    /// penetrating is missed, the stated corner-sampling limit).
    pub penetration_m: f64,
    /// Threshold the penetration exceeded [m].
    pub threshold_m: f64,
    pub smallest_dimension_m: f64,
}

impl ColliderSpawnOverlap {
    /// The named warning, worded identically in preflight
    /// (`rigid_collider_spawn_deep_overlap`) and the run report.
    pub fn warning(&self) -> String {
        format!(
 "rigid_collider_spawn_deep_overlap: dynamic body '{}' spawns deeply overlapping static collider '{}' ({}): deepest penetration {:.3} m exceeds {:.3} m (half its smallest dimension {:.3} m; past that the probe centre/corner/vertex is inside the collider, not a resting contact). The collider clamp will eject it along the shortest exit and inject energy the initial conditions do not contain, so its early motion is an artefact, not dynamics. Move '{}' outside '{}' or move/shrink the collider; a shallow or resting spawn contact (penetration at most the threshold) does not warn",
            self.body_name,
            self.collider_name,
            self.collider_kind,
            self.penetration_m,
            self.threshold_m,
            self.smallest_dimension_m,
            self.body_name,
            self.collider_name,
        )
    }
}

/// Smallest full dimension of a bounded shape [m]; `None` for a
/// plane (unbounded, and a dynamic plane is refused anyway).
fn smallest_dimension_m(shape: RigidShape) -> Option<f64> {
    match shape {
        RigidShape::Sphere { radius_m, .. } => Some(2.0 * radius_m),
        RigidShape::Box { half_extents_m, .. } => {
            Some(2.0 * half_extents_m.iter().copied().fold(f64::INFINITY, f64::min))
        }
        RigidShape::Capsule { radius_m, .. } => Some(2.0 * radius_m),
        RigidShape::Plane { .. } => None,
    }
}

/// Dynamic bodies spawned deeply overlapping the terrain or a
/// static mesh, in body order then collider order (terrain
/// first, then meshes in scene order). Measured at the scene's
/// current (spawn) state with the clamp's probe/corner sampling
/// and geometric closest-point depth;
/// static/kinematic/sleeping bodies are not clamped and do not
/// warn. Empty when every spawn contact is shallow/resting.
pub fn collider_spawn_overlaps(scene: &RigidScene) -> Vec<ColliderSpawnOverlap> {
    let mut overlaps = Vec::new();
    if scene.terrain.is_none() && scene.static_meshes.is_empty() {
        return overlaps;
    }
    for body in &scene.bodies {
        if body.state != BodyState::Dynamic {
            continue;
        }
        let Some(smallest) = smallest_dimension_m(body.shape) else {
            continue;
        };
        if !smallest.is_finite() || smallest <= 0.0 {
            continue;
        }
        let threshold =
            blackbird_core::scene::RIGID_COLLIDER_SPAWN_DEEP_OVERLAP_FRACTION * smallest;
        // Deepest penetration per collider source. Mesh depth
        // is the geometric closest-point depth below. Terrain
        // probe depth is likewise measured
        // geometrically instead: the clamp's sphere_contact
        // keeps the maximum-penetration triangle, which
        // overstates depth below a triangulated surface (0.91 m
        // for a 0.2 m sphere sunk 0.1 m into flat 1 m-cell
        // terrain, true depth 0.3 m) and would disagree with
        // preflight. Same probes/corners either way.
        let mut deepest: Vec<(ColliderSource, f64)> = Vec::new();
        let record = |deepest: &mut Vec<(ColliderSource, f64)>,
                          source: ColliderSource,
                          penetration_m: f64| {
            if penetration_m <= threshold {
                return;
            }
            match deepest.iter_mut().find(|(src, _)| *src == source) {
                Some((_, depth)) => *depth = depth.max(penetration_m),
                None => deepest.push((source, penetration_m)),
            }
        };
        // Mesh depth is measured geometrically here, not from
        // the clamp contacts: the clamp deliberately drops a
        // probe centre deeper than radius+slop below a mesh
        // surface (the distant open-mesh plane-extension guard),
        // which is exactly the centre-inside-a-closed-mesh spawn
        // this warning exists to name (cycle-8 integration:
        // sphere at a closed cube's centre read no overlap).
        // The over-surface tangential guard keeps a body beside
        // a distant open deck from false-warning, matching
        // preflight's mirror measurement.
        {
            let probes: Vec<(DVec3, f64)> = match body.shape {
                RigidShape::Sphere { radius_m, .. } => vec![(body.position_m, radius_m)],
                RigidShape::Capsule {
                    radius_m,
                    half_height_m,
                } => {
                    let axis = body.rotation * DVec3::Y;
                    vec![
                        (body.position_m + axis * half_height_m, radius_m),
                        (body.position_m - axis * half_height_m, radius_m),
                        (body.position_m, radius_m),
                    ]
                }
                _ => Vec::new(),
            };
            for (mesh_index, mesh) in scene.static_meshes.iter().enumerate() {
                for &(centre, radius) in &probes {
                    let closest = mesh.closest(centre);
                    if mesh_over_surface(mesh, centre, &closest) {
                        record(
                            &mut deepest,
                            ColliderSource::Mesh(mesh_index),
                            radius - closest.signed_distance_m,
                        );
                    }
                }
                if let RigidShape::Box { half_extents_m, .. } = body.shape {
                    for corner in box_corners(body.position_m, body.rotation, half_extents_m) {
                        let closest = mesh.closest(corner);
                        if mesh_over_surface(mesh, corner, &closest) {
                            record(
                                &mut deepest,
                                ColliderSource::Mesh(mesh_index),
                                -closest.signed_distance_m,
                            );
                        }
                    }
                }
                // Vertex-in-face depth (cycle 10): a spike vertex
                // deep inside a box face / capsule side at spawn,
                // invisible to corner/probe sampling, measured
                // with the same bounded vertex scan as contact
                // generation. Preflight mirrors it.
                if let Some(bounds) = expanded_body_bounds(body, 0.0) {
                    let vertices =
                        mesh.vertices_in_aabb(&bounds, MAX_COLLIDER_VERTEX_SCAN_TRIANGLES);
                    for contact in
                        vertex_contacts(body, &vertices, ColliderSource::Mesh(mesh_index), 0.0)
                    {
                        record(
                            &mut deepest,
                            ColliderSource::Mesh(mesh_index),
                            contact.penetration_m,
                        );
                    }
                }
            }
        }
        if let Some(terrain) = &scene.terrain {
            let probes: Vec<(DVec3, f64)> = match body.shape {
                RigidShape::Sphere { radius_m, .. } => vec![(body.position_m, radius_m)],
                RigidShape::Capsule {
                    radius_m,
                    half_height_m,
                } => {
                    let axis = body.rotation * DVec3::Y;
                    vec![
                        (body.position_m + axis * half_height_m, radius_m),
                        (body.position_m - axis * half_height_m, radius_m),
                        (body.position_m, radius_m),
                    ]
                }
                _ => Vec::new(),
            };
            for (centre, radius) in probes {
                if let Some(signed) = terrain.closest_signed_distance_disc(centre, radius) {
                    record(&mut deepest, ColliderSource::Terrain, radius - signed);
                }
            }
            if let RigidShape::Box { half_extents_m, .. } = body.shape {
                for corner in box_corners(body.position_m, body.rotation, half_extents_m) {
                    if let Some((height, normal)) = terrain.sample(corner.x, corner.z) {
                        record(
                            &mut deepest,
                            ColliderSource::Terrain,
                            -(corner.y - height) * normal.y,
                        );
                    }
                }
            }
            // Vertex-in-face depth (cycle 10), terrain nodes
            // against the box volume / capsule segment, same
            // bounded scan as contact generation; preflight
            // mirrors it.
            if let Some(bounds) = expanded_body_bounds(body, 0.0) {
                let nodes = terrain.nodes_in_xz_window(
                    [bounds.min.x, bounds.min.z],
                    [bounds.max.x, bounds.max.z],
                    MAX_COLLIDER_VERTEX_SCAN_NODES,
                );
                for contact in vertex_contacts(body, &nodes, ColliderSource::Terrain, 0.0) {
                    record(&mut deepest, ColliderSource::Terrain, contact.penetration_m);
                }
            }
        }
        // Deterministic collider order: terrain, then mesh index.
        deepest.sort_by_key(|(src, _)| match src {
            ColliderSource::Terrain => (0, 0),
            ColliderSource::Mesh(i) => (1, *i),
        });
        for (source, penetration_m) in deepest {
            let (collider_name, collider_kind) = match source {
                ColliderSource::Terrain => ("terrain".to_string(), "heightfield"),
                ColliderSource::Mesh(i) => (scene.static_meshes[i].name.clone(), "mesh"),
            };
            overlaps.push(ColliderSpawnOverlap {
                body_name: body.name.clone(),
                collider_name,
                collider_kind,
                penetration_m,
                threshold_m: threshold,
                smallest_dimension_m: smallest,
            });
        }
    }
    overlaps
}

fn box_corners(position_m: DVec3, rotation: glam::DQuat, half_extents_m: [f64; 3]) -> Vec<DVec3> {
    let h = DVec3::from_array(half_extents_m);
    let mut corners = Vec::with_capacity(8);
    for i in 0..8 {
        let local = DVec3::new(
            if i & 1 == 0 { -h.x } else { h.x },
            if i & 2 == 0 { -h.y } else { h.y },
            if i & 4 == 0 { -h.z } else { h.z },
        );
        corners.push(position_m + rotation * local);
    }
    corners
}

/// Diagonal regularisation for the coupled collider contact
/// solve [1/kg], the manifold block solve's value: face-corner
/// impulse distribution is statically indeterminate, and the
/// regularisation picks the near-symmetric minimum-norm
/// distribution instead of the checkerboard mode sequential
/// point solves inject (measured: yaw slip wasting the friction
/// cone, resting jitter, incline creep).
const COLLIDER_CONTACT_REGULARISATION: f64 = 0.02;

/// Most contact points solved as one coupled system per body;
/// deeper points win. A box face is 4, a capsule 3, terrain+mesh
/// overlap at most doubles that; the cap bounds the dense solve.
const MAX_COLLIDER_CONTACT_POINTS: usize = 12;

/// Dense linear solve by Gaussian elimination with partial
/// pivoting. `None` on a singular pivot (the caller then applies
/// nothing rather than a NaN impulse).
fn solve_dense(matrix: &[Vec<f64>], rhs: &[f64]) -> Option<Vec<f64>> {
    let n = rhs.len();
    let mut a: Vec<Vec<f64>> = matrix.to_vec();
    let mut b: Vec<f64> = rhs.to_vec();
    for col in 0..n {
        let pivot = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() <= 1e-14 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in (col + 1)..n {
            let factor = a[row][col] / a[col][col];
            if factor == 0.0 {
                continue;
            }
            let (head, tail) = a.split_at_mut(row);
            for (dst, src) in tail[0][col..].iter_mut().zip(&head[col][col..]) {
                *dst -= factor * src;
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for (coeff, value) in a[row][(row + 1)..].iter().zip(&x[(row + 1)..]) {
            sum -= coeff * value;
        }
        x[row] = sum / a[row][row];
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

/// Contact-point velocity solve for one dynamic body, coupled in
/// the manifold solve's two phases: normal impulses as one
/// regularised dense system (restitution target, `λ_n >= 0`), then
/// friction impulses coupled among themselves with the Coulomb
/// cone `|f| <= μ·λ_n` read from the normal solution
/// (`static_friction` while sticking, `dynamic_friction` while
/// sliding, the manifold slip threshold). Impulses apply at the
/// contact points, so torque/rolling/tipping respond. Returns the
/// number of points that took a normal impulse.
fn solve_collider_contact_velocity(
    body: &mut RigidBody,
    contacts: &[ColliderContact],
    settings: &RigidSolverSettings,
    seed: &[(f64, DVec3)],
    seed_applied: bool,
) -> (usize, Vec<(f64, DVec3)>) {
    if contacts.is_empty() || body.state != BodyState::Dynamic {
        return (0, vec![(0.0, DVec3::ZERO); contacts.len()]);
    }
    // Deepest points first, capped; deterministic tie order. The
    // permutation is tracked both ways: `seed` arrives aligned
    // with `contacts`, and the returned totals leave aligned with
    // `contacts` — before cycle 9 both were indexed by the sorted
    // order, so whenever penetration order differed from
    // generation order the warm-start impulse of one corner was
    // applied to (and stored against) another.
    let mut order: Vec<usize> = (0..contacts.len()).collect();
    order.sort_by(|&a, &b| contacts[b].penetration_m.total_cmp(&contacts[a].penetration_m));
    order.truncate(MAX_COLLIDER_CONTACT_POINTS);
    let points: Vec<ColliderContact> = order.iter().map(|&i| contacts[i]).collect();
    let n = points.len();
    let offsets: Vec<DVec3> = points
        .iter()
        .map(|c| c.body_point_m - body.position_m)
        .collect();
    // Per-point basis (normal, tangent1, tangent2).
    let basis: Vec<[DVec3; 3]> = points
        .iter()
        .map(|c| {
            let normal = c.normal;
            let helper = if normal.x.abs() <= normal.y.abs() && normal.x.abs() <= normal.z.abs() {
                DVec3::X
            } else if normal.y.abs() <= normal.z.abs() {
                DVec3::Y
            } else {
                DVec3::Z
            };
            let t1 = normal.cross(helper).normalize();
            let t2 = normal.cross(t1);
            [normal, t1, t2]
        })
        .collect();
    // Outer passes alternate the manifold solve's two phases with
    // accumulated impulses: normal impulses (coupled, regularised,
    // unilateral), then friction impulses (coupled, cone cap read
    // from the accumulated normal impulse). Alternation matters:
    // friction at the contact points torques the body, and the
    // next normal pass redistributes λ_n to counter that torque —
    // a box sticking on an incline needs exactly that asymmetric
    // normal distribution, and a single normal-then-friction pass
    // leaves it rocking downhill (measured). Solving both phases
    // as one system instead lets friction unknowns inflate λ_n
    // through the pitch coupling (measured: sliding stop 4x too
    // short), so the phases stay separate and iterate.
    //
    // Mass matrix blocks: M[(i,comp_i)][(j,comp_j)] is the
    // point-i velocity change along comp_i from a unit impulse
    // along comp_j at point j.
    let mass_block = |i: usize, comp_i: usize, j: usize, comp_j: usize| -> f64 {
        let impulse = basis[j][comp_j];
        let delta_omega = inv_inertia_world(body, offsets[j].cross(impulse));
        let delta_v = impulse * inv_mass(body) + delta_omega.cross(offsets[i]);
        basis[i][comp_i].dot(delta_v)
    };
    let normal_matrix: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    mass_block(i, 0, j, 0)
                        + if i == j {
                            COLLIDER_CONTACT_REGULARISATION
                        } else {
                            0.0
                        }
                })
                .collect()
        })
        .collect();
    let tangent_matrix: Vec<Vec<f64>> = (0..2 * n)
        .map(|row| {
            (0..2 * n)
                .map(|col| {
                    mass_block(row / 2, row % 2 + 1, col / 2, col % 2 + 1)
                        + if row == col {
                            COLLIDER_CONTACT_REGULARISATION
                        } else {
                            0.0
                        }
                })
                .collect()
        })
        .collect();
    // Friction coefficient per point from the initial slip (the
    // manifold rule: static while sticking, dynamic while sliding).
    let mut mu = vec![0.0; n];
    for i in 0..n {
        let v_point = body.velocity_at(offsets[i]);
        let vn = v_point.dot(basis[i][0]);
        let slip = (v_point - basis[i][0] * vn).length();
        mu[i] = if slip <= STATIC_FRICTION_SLIP_THRESHOLD_M_S {
            settings.static_friction
        } else {
            settings.dynamic_friction
        };
    }
    // Warm start: seed accumulated impulses from the previous
    // substep (matched by the caller) and apply them before the
    // residual passes, the manifold cache's analogue. Without it
    // the regularisation residual re-accumulates every substep
    // and a box on a stick incline creeps (measured 0.075 m over
    // 600 substeps cold, against a 0.01 m band).
    let mut lambda_n = vec![0.0; n];
    let mut friction = vec![[0.0; 2]; n];
    for i in 0..n {
        if let Some(&(seed_lambda, seed_friction)) = seed.get(order[i]) {
            lambda_n[i] = seed_lambda.max(0.0);
            friction[i] = [
                seed_friction.dot(basis[i][1]),
                seed_friction.dot(basis[i][2]),
            ];
            // Coupling rounds (cycle 9) re-solve the residual with
            // the accumulated impulse already applied to the body;
            // applying the seed again would double-count it.
            if !seed_applied {
                let impulse = basis[i][0] * lambda_n[i]
                    + basis[i][1] * friction[i][0]
                    + basis[i][2] * friction[i][1];
                if impulse != DVec3::ZERO {
                    apply_impulse(body, impulse, offsets[i]);
                }
            }
        }
    }
    for _pass in 0..COLLIDER_VELOCITY_ITERATIONS {
        // Phase 1: total normal impulses for the current residual.
        // A point is in the solve when it approaches or already
        // carries impulse (its distribution may need to shift).
        let mut rhs_normal = vec![0.0; n];
        let mut normal_active = vec![false; n];
        for i in 0..n {
            let vn = body.velocity_at(offsets[i]).dot(basis[i][0]);
            let target_vn = restitution_target_vn(vn, settings);
            rhs_normal[i] = target_vn - vn
                + (0..n)
                    .map(|j| normal_matrix[i][j] * lambda_n[j])
                    .sum::<f64>();
            normal_active[i] = vn < target_vn - 1e-12 || lambda_n[i] > 0.0;
        }
        let mut new_lambda_n = vec![0.0; n];
        let mut active_set = normal_active.clone();
        for _round in 0..(n + 2) {
            let free: Vec<usize> = (0..n).filter(|&i| active_set[i]).collect();
            if free.is_empty() {
                break;
            }
            let sub_matrix: Vec<Vec<f64>> = free
                .iter()
                .map(|&i| free.iter().map(|&j| normal_matrix[i][j]).collect())
                .collect();
            let sub_rhs: Vec<f64> = free.iter().map(|&i| rhs_normal[i]).collect();
            let Some(sub_solution) = solve_dense(&sub_matrix, &sub_rhs) else {
                return (0, vec![(0.0, DVec3::ZERO); contacts.len()]);
            };
            new_lambda_n = vec![0.0; n];
            for (slot, &i) in free.iter().enumerate() {
                new_lambda_n[i] = sub_solution[slot];
            }
            let mut changed = false;
            for i in 0..n {
                if active_set[i] && new_lambda_n[i] < 0.0 {
                    active_set[i] = false;
                    new_lambda_n[i] = 0.0;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for i in 0..n {
            let delta = new_lambda_n[i] - lambda_n[i];
            if delta != 0.0 {
                apply_impulse(body, basis[i][0] * delta, offsets[i]);
            }
        }
        lambda_n = new_lambda_n;
        // Phase 2: total friction impulses for the current slip,
        // cone-clamped against the accumulated normal impulse.
        let mut rhs_tangent = vec![0.0; 2 * n];
        for i in 0..n {
            let v_point = body.velocity_at(offsets[i]);
            for comp in 0..2 {
                rhs_tangent[2 * i + comp] = -v_point.dot(basis[i][comp + 1])
                    + (0..2 * n)
                        .map(|col| tangent_matrix[2 * i + comp][col] * friction[col / 2][col % 2])
                        .sum::<f64>();
            }
        }
        let mut friction_fixed: Vec<Option<[f64; 2]>> = vec![None; n];
        for i in 0..n {
            if lambda_n[i] <= 0.0 || mu[i] <= 0.0 {
                friction_fixed[i] = Some([0.0; 2]);
            }
        }
        let mut new_friction = friction.clone();
        for _round in 0..(n + 2) {
            let free: Vec<usize> = (0..n).filter(|&i| friction_fixed[i].is_none()).collect();
            if free.is_empty() {
                for i in 0..n {
                    new_friction[i] = friction_fixed[i].unwrap_or([0.0; 2]);
                }
                break;
            }
            let dim = 2 * free.len();
            let mut sub_matrix = vec![vec![0.0; dim]; dim];
            let mut sub_rhs = vec![0.0; dim];
            for (row_slot, &i) in free.iter().enumerate() {
                for comp_i in 0..2 {
                    let row = 2 * row_slot + comp_i;
                    sub_rhs[row] = rhs_tangent[2 * i + comp_i]
                        - (0..n)
                            .filter_map(|j| {
                                friction_fixed[j].map(|fixed| {
                                    tangent_matrix[2 * i + comp_i][2 * j] * fixed[0]
                                        + tangent_matrix[2 * i + comp_i][2 * j + 1] * fixed[1]
                                })
                            })
                            .sum::<f64>();
                    for (col_slot, &j) in free.iter().enumerate() {
                        for comp_j in 0..2 {
                            sub_matrix[row][2 * col_slot + comp_j] =
                                tangent_matrix[2 * i + comp_i][2 * j + comp_j];
                        }
                    }
                }
            }
            let Some(sub_solution) = solve_dense(&sub_matrix, &sub_rhs) else {
                break;
            };
            for i in 0..n {
                new_friction[i] = friction_fixed[i].unwrap_or([0.0; 2]);
            }
            for (slot, &i) in free.iter().enumerate() {
                new_friction[i] = [sub_solution[2 * slot], sub_solution[2 * slot + 1]];
            }
            let mut changed = false;
            for &i in &free {
                let magnitude = (new_friction[i][0].powi(2) + new_friction[i][1].powi(2)).sqrt();
                let cap = mu[i] * lambda_n[i];
                if magnitude > cap && magnitude > 0.0 {
                    let scale = cap / magnitude;
                    friction_fixed[i] =
                        Some([new_friction[i][0] * scale, new_friction[i][1] * scale]);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for i in 0..n {
            let delta = basis[i][1] * (new_friction[i][0] - friction[i][0])
                + basis[i][2] * (new_friction[i][1] - friction[i][1]);
            if delta != DVec3::ZERO {
                apply_impulse(body, delta, offsets[i]);
            }
        }
        friction = new_friction;
    }
    let mut totals = vec![(0.0, DVec3::ZERO); contacts.len()];
    for i in 0..n {
        totals[order[i]] = (
            lambda_n[i],
            basis[i][1] * friction[i][0] + basis[i][2] * friction[i][1],
        );
    }
    (
        lambda_n.iter().filter(|&&lambda| lambda > 0.0).count(),
        totals,
    )
}

/// Positional correction for penetrating collider points:
/// XPBD-style point corrections (β fraction per iteration, torque
/// included, velocity untouched — split impulse, like the
/// manifold position solve). Replaces the deepest-point
/// translation clamp, whose whole-body push ratcheted a resting
/// box up to the velocity slop boundary.
fn correct_collider_penetration(body: &mut RigidBody, contacts: &[ColliderContact]) {
    const BETA: f64 = 0.2;
    let penetrating: Vec<&ColliderContact> = contacts
        .iter()
        .filter(|contact| contact.penetration_m > 0.0)
        .collect();
    if penetrating.is_empty() || body.state != BodyState::Dynamic {
        return;
    }
    // Body-local anchors of the contact points, captured once;
    // penetration is re-measured against the stored surface point
    // as the body moves under the correction.
    let locals: Vec<DVec3> = penetrating
        .iter()
        .map(|contact| body.rotation.inverse() * (contact.body_point_m - body.position_m))
        .collect();
    for _ in 0..COLLIDER_VELOCITY_ITERATIONS {
        for (slot, contact) in penetrating.iter().enumerate() {
            let anchor_world = body.position_m + body.rotation * locals[slot];
            let penetration = (contact.point_m - anchor_world).dot(contact.normal);
            if penetration <= 0.0 {
                continue;
            }
            let r = anchor_world - body.position_m;
            let w = generalized_inv_mass(body, r, contact.normal);
            if w <= 0.0 || !w.is_finite() {
                continue;
            }
            let positional_impulse = contact.normal * (BETA * penetration / w);
            body.position_m += positional_impulse * inv_mass(body);
            let delta_theta = inv_inertia_world(body, r.cross(positional_impulse));
            let angle = delta_theta.length();
            if angle > 0.0 {
                body.rotation = (glam::DQuat::from_axis_angle(delta_theta / angle, angle)
                    * body.rotation)
                    .normalize();
            }
        }
    }
}

/// Most substeps a persistent collider-manifold entry survives
/// without its feature reappearing within the velocity slop
/// (cycle 9). The impulse halves per missed substep, so a body
/// that briefly leaves and returns (a bounce) keeps a decayed
/// warm start, while a stale entry cannot inject a full-strength
/// impulse after a long absence: after 8 misses it is dropped,
/// having decayed to 1/256 of its solved value.
pub const MAX_COLLIDER_MANIFOLD_MISSED_STEPS: u32 = 8;

/// Normal agreement required to warm-start a persistent
/// collider-manifold entry: past this the feature is meeting a
/// differently-oriented surface and re-solves cold (identity is
/// kept, impulse is not).
pub const COLLIDER_MANIFOLD_NORMAL_DOT_MIN: f64 = 0.99;

/// Persistent collider manifold (cycle 9): warm-start impulse
/// cache held by the solver across substeps (cleared by `run`,
/// like the manifold cache). Entries key on the stable contact
/// identity — body id, collider source, feature index — not on
/// anchor proximity. The cache is bound to a scene key (body
/// shapes + collider identity, see `collider_cache_scene_key`):
/// stepping a different scene with the same solver clears it
/// instead of warm-starting from another scene's impulses. A
/// fresh or snapshot-restored cache is unbound and adopts the
/// first scene it steps (restore is already bound by the scene
/// fingerprint).
#[derive(Debug, Clone, Default)]
pub struct ColliderImpulseCache {
    entries: Vec<ColliderImpulseEntry>,
    scene_key: Option<Vec<u64>>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ColliderImpulseEntry {
    pub(crate) body_id: u64,
    pub(crate) source: ColliderSource,
    pub(crate) feature: u32,
    pub(crate) local_anchor_m: DVec3,
    pub(crate) normal: DVec3,
    pub(crate) lambda_n: f64,
    pub(crate) friction_world: DVec3,
    /// Consecutive substeps this feature has not reappeared.
    pub(crate) missed_steps: u32,
}

impl ColliderImpulseCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.scene_key = None;
    }

    /// Number of persistent entries currently held (diagnostics
    /// and tests; includes decayed missed entries).
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    // --- R9 snapshot access (crate-internal; see `snapshot`) ---
    pub(crate) fn snapshot_entries(&self) -> &[ColliderImpulseEntry] {
        &self.entries
    }

    pub(crate) fn from_snapshot_entries(entries: Vec<ColliderImpulseEntry>) -> Self {
        Self {
            entries,
            scene_key: None,
        }
    }
}

/// Scene identity for the persistent collider manifold: body
/// ids + shape dimensions, terrain grid identity, mesh names +
/// sizes. Poses/velocities are state, not identity, and are
/// excluded — the same scene stepped on keeps its warm starts.
fn collider_cache_scene_key(scene: &RigidScene) -> Vec<u64> {
    let mut key = Vec::new();
    for body in &scene.bodies {
        key.push(body.id);
        match body.shape {
            RigidShape::Sphere { radius_m, shell } => {
                key.push(0);
                key.push(radius_m.to_bits());
                key.push(shell as u64);
            }
            RigidShape::Box {
                half_extents_m,
                margin_m,
            } => {
                key.push(1);
                for extent in half_extents_m {
                    key.push(extent.to_bits());
                }
                key.push(margin_m.to_bits());
            }
            RigidShape::Capsule {
                radius_m,
                half_height_m,
            } => {
                key.push(2);
                key.push(radius_m.to_bits());
                key.push(half_height_m.to_bits());
            }
            RigidShape::Plane { normal, offset_m } => {
                key.push(3);
                for component in normal {
                    key.push(component.to_bits());
                }
                key.push(offset_m.to_bits());
            }
        }
    }
    match &scene.terrain {
        None => key.push(0),
        Some(terrain) => {
            key.push(1);
            key.push(terrain.rows as u64);
            key.push(terrain.cols as u64);
            for value in terrain.origin_xz_m.iter().chain(&terrain.spacing_xz_m) {
                key.push(value.to_bits());
            }
            // Heights are identity; a changed heightfield is a
            // different collider. FNV-1a over the bit patterns.
            let mut hash = 0xcbf29ce484222325_u64;
            for height in &terrain.heights_m {
                hash ^= height.to_bits();
                hash = hash.wrapping_mul(0x100000001b3);
            }
            key.push(hash);
        }
    }
    key.push(scene.static_meshes.len() as u64);
    for mesh in &scene.static_meshes {
        let mut hash = 0xcbf29ce484222325_u64;
        for byte in mesh.name.bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        key.push(hash);
        key.push(mesh.vertex_count() as u64);
        key.push(mesh.triangle_count() as u64);
    }
    key
}

/// Collider contact points for every body at the current pose,
/// aligned with `scene.bodies` (empty for non-dynamic bodies and
/// when the scene has no colliders). Generated once per velocity
/// phase (cycle 10): poses do not change during the phase, so
/// coupling rounds re-solve the identical points instead of
/// regenerating them per round (dense-mesh vertex scans made
/// regeneration the dominant round cost for a resting body).
pub(crate) fn collider_contacts_for_scene(scene: &RigidScene) -> Vec<Vec<ColliderContact>> {
    if scene.terrain.is_none() && scene.static_meshes.is_empty() {
        return vec![Vec::new(); scene.bodies.len()];
    }
    (0..scene.bodies.len())
        .map(|index| {
            if scene.bodies[index].state == BodyState::Dynamic {
                body_collider_contacts(scene, index, COLLIDER_VELOCITY_SLOP_M)
            } else {
                Vec::new()
            }
        })
        .collect()
}

/// Which bodies currently have a static-collider contact point
/// within the velocity slop (cycle 9 coupling-round scoping:
/// only manifold groups touching such a body can be missing
/// collider support in the manifold solve, so only they
/// alternate; repeating the friction solves for unrelated
/// islands measurably injected rolling jitter into a resting
/// sphere in the cycle-8 combination scene and kept it awake).
pub(crate) fn collider_contact_bodies(contacts: &[Vec<ColliderContact>]) -> Vec<bool> {
    contacts.iter().map(|body| !body.is_empty()).collect()
}

/// Pre-integration static-collider velocity pass: contact points
/// within `COLLIDER_VELOCITY_SLOP_M` take normal + friction
/// impulses before positions integrate (the manifold velocity
/// solve's analogue for terrain/meshes), so resting contact does
/// not creep and sliding friction decelerates before the slide
/// displacement is taken. No-op with no colliders.
///
/// `coupling_round` (cycle 9): false on the substep's first
/// collider pass — warm-start seeds are applied to the bodies
/// and missed entries age. True on manifold/collider coupling
/// rounds within the same substep — the accumulated impulses
/// are already applied, so the pass re-solves only the residual
/// and does not age entries.
///
/// `contacts` are the velocity phase's cached contact points
/// (cycle 10, poses are fixed during the phase). `body_mask`
/// scopes coupling rounds to bodies in coupled manifold groups:
/// masked-out bodies keep their round-0 solve and their cache
/// entries are retained untouched, instead of every body in the
/// scene re-solving up to 24 times because one stack somewhere
/// touches terrain.
pub(crate) fn apply_static_collider_velocity(
    scene: &mut RigidScene,
    settings: &RigidSolverSettings,
    cache: &mut ColliderImpulseCache,
    coupling_round: bool,
    contacts: &[Vec<ColliderContact>],
    body_mask: Option<&[bool]>,
) -> usize {
    if scene.terrain.is_none() && scene.static_meshes.is_empty() {
        cache.clear();
        return 0;
    }
    if !coupling_round {
        let key = collider_cache_scene_key(scene);
        match &cache.scene_key {
            None => cache.scene_key = Some(key),
            Some(bound) if *bound != key => {
                cache.entries.clear();
                cache.scene_key = Some(key);
            }
            Some(_) => {}
        }
    }
    let mut acted = 0usize;
    let mut next_entries: Vec<ColliderImpulseEntry> = Vec::new();
    let mut matched = vec![false; cache.entries.len()];
    for index in 0..scene.bodies.len() {
        if scene.bodies[index].state != BodyState::Dynamic {
            continue;
        }
        if body_mask.is_some_and(|mask| !mask[index]) {
            continue;
        }
        let contacts = &contacts[index];
        if contacts.is_empty() {
            continue;
        }
        let body = &scene.bodies[index];
        let mut seed: Vec<(f64, DVec3)> = Vec::with_capacity(contacts.len());
        for contact in contacts {
            let found = cache.entries.iter().position(|entry| {
                entry.body_id == body.id
                    && entry.source == contact.source
                    && entry.feature == contact.feature
            });
            match found {
                Some(slot) => {
                    matched[slot] = true;
                    let entry = &cache.entries[slot];
                    if entry.normal.dot(contact.normal) > COLLIDER_MANIFOLD_NORMAL_DOT_MIN {
                        seed.push((entry.lambda_n, entry.friction_world));
                    } else {
                        // Same feature, new surface orientation:
                        // identity kept, impulse re-solved cold.
                        seed.push((0.0, DVec3::ZERO));
                    }
                }
                None => seed.push((0.0, DVec3::ZERO)),
            }
        }
        let (body_acted, totals) = solve_collider_contact_velocity(
            &mut scene.bodies[index],
            contacts,
            settings,
            &seed,
            coupling_round,
        );
        acted += body_acted;
        let body = &scene.bodies[index];
        for (contact, &(lambda_n, friction_world)) in contacts.iter().zip(&totals) {
            if lambda_n > 0.0 {
                next_entries.push(ColliderImpulseEntry {
                    body_id: body.id,
                    source: contact.source,
                    feature: contact.feature,
                    local_anchor_m: body.rotation.inverse()
                        * (contact.body_point_m - body.position_m),
                    normal: contact.normal,
                    lambda_n,
                    friction_world,
                    missed_steps: 0,
                });
            }
        }
    }
    // Persistent entries whose feature did not reappear: retain
    // decayed for a bounded number of substeps (first pass of a
    // substep only; coupling rounds neither age nor drop).
    for (slot, entry) in cache.entries.iter().enumerate() {
        if matched[slot] {
            continue;
        }
        if coupling_round {
            next_entries.push(*entry);
        } else if entry.missed_steps < MAX_COLLIDER_MANIFOLD_MISSED_STEPS {
            let mut retained = *entry;
            retained.missed_steps += 1;
            retained.lambda_n *= 0.5;
            retained.friction_world *= 0.5;
            next_entries.push(retained);
        }
    }
    cache.entries = next_entries;
    acted
}

/// Static collider clamp pass: penetrating contact points take
/// the velocity solve (impact restitution + friction + torque)
/// and the positional point correction. Returns the number of
/// penetrating points acted on. No-op with no colliders.
pub fn apply_static_collider_clamp(
    scene: &mut RigidScene,
    settings: &RigidSolverSettings,
) -> usize {
    if scene.terrain.is_none() && scene.static_meshes.is_empty() {
        return 0;
    }
    let mut acted = 0usize;
    for index in 0..scene.bodies.len() {
        if scene.bodies[index].state != BodyState::Dynamic {
            continue;
        }
        let contacts = body_collider_contacts(scene, index, 0.0);
        let penetrating = contacts
            .iter()
            .filter(|contact| contact.penetration_m > 0.0)
            .count();
        if penetrating == 0 {
            continue;
        }
        acted += penetrating;
        solve_collider_contact_velocity(&mut scene.bodies[index], &contacts, settings, &[], false);
        correct_collider_penetration(&mut scene.bodies[index], &contacts);
    }
    acted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::RigidBody;
    use crate::evolution::RigidSolver;
    use crate::mesh::TriangleMesh;
    use crate::scene::{IterationSettings, RigidScene};
    use crate::terrain::Heightfield;
    use glam::DQuat;

    fn body(
        id: u64,
        name: &str,
        state: BodyState,
        mass: f64,
        position: DVec3,
        velocity: DVec3,
        shape: RigidShape,
    ) -> RigidBody {
        RigidBody::new(id, name, state, mass, position, velocity, shape).expect("body")
    }

    fn make_scene(bodies: Vec<RigidBody>, gravity: DVec3, dt: f64, steps: u32) -> RigidScene {
        RigidScene {
            bodies,
            joints: Vec::new(),
            terrain: None,
            static_meshes: Vec::new(),
            ccd_enabled: false,
            gravity_m_s2: gravity,
            dt_s: dt,
            steps,
            iteration_settings: IterationSettings::default(),
        }
    }

    fn thin_wall_scene(ccd: bool) -> RigidScene {
        let mut scene = make_scene(
            vec![
                body(
                    0,
                    "wall",
                    BodyState::Static,
                    0.0,
                    DVec3::ZERO,
                    DVec3::ZERO,
                    RigidShape::Box {
                        half_extents_m: [0.01, 2.0, 2.0],
                        margin_m: 0.0,
                    },
                ),
                body(
                    1,
                    "shot",
                    BodyState::Dynamic,
                    1.0,
                    DVec3::new(-1.0, 0.0, 0.0),
                    DVec3::new(100.0, 0.0, 0.0),
                    RigidShape::Sphere {
                        radius_m: 0.1,
                        shell: false,
                    },
                ),
            ],
            DVec3::ZERO,
            1.0 / 60.0,
            10,
        );
        scene.ccd_enabled = ccd;
        scene
    }

    /// R8 gate (band stated before measuring): sphere r = 0.1 m at
    /// 100 m/s, dt = 1/60 s (1.667 m per substep), wall 0.02 m
    /// thick. With CCD on, after 10 substeps the centre must be on
    /// the incident side at the contact plane x = -0.11 within
    /// +-0.01 m, with |vx| <= 0.01 m/s (inelastic default) and at
    /// least one CCD hit reported. The CCD-off control must tunnel
    /// (x > 0.5 m), proving the gate can fail.
    #[test]
    fn fast_sphere_does_not_tunnel_through_thin_wall_with_ccd() {
        let mut scene = thin_wall_scene(true);
        let report = RigidSolver::default().run(&mut scene).expect("ccd run");
        let shot = &scene.bodies[1];
        assert!(
            (-0.12..=-0.10).contains(&shot.position_m.x),
            "centre x {} not at the contact plane -0.11 +- 0.01",
            shot.position_m.x
        );
        assert!(
            shot.velocity_m_s.x.abs() <= 0.01,
            "vx {} not cancelled",
            shot.velocity_m_s.x
        );
        assert!(report.ccd_hits >= 1, "ccd hits {}", report.ccd_hits);

        let mut control = thin_wall_scene(false);
        let report = RigidSolver::default()
            .run(&mut control)
            .expect("control run");
        assert!(
            control.bodies[1].position_m.x > 0.5,
            "control must tunnel, x {}",
            control.bodies[1].position_m.x
        );
        assert_eq!(report.ccd_hits, 0);
    }

    /// R8 gate (band stated before measuring): a sphere dropped on
    /// flat terrain rests with centre at y = r +- 0.01 m and
    /// |vy| <= 0.01 m/s after 120 substeps at dt = 1/60.
    #[test]
    fn sphere_rests_on_flat_terrain() {
        let mut scene = make_scene(
            vec![body(
                0,
                "ball",
                BodyState::Dynamic,
                1.0,
                DVec3::new(0.0, 1.0, 0.0),
                DVec3::ZERO,
                RigidShape::Sphere {
                    radius_m: 0.5,
                    shell: false,
                },
            )],
            DVec3::new(0.0, -9.81, 0.0),
            1.0 / 60.0,
            120,
        );
        scene.terrain = Some(
            Heightfield::new([-5.0, -5.0], [1.0, 1.0], 11, 11, vec![0.0; 121]).expect("terrain"),
        );
        let report = RigidSolver::default().run(&mut scene).expect("terrain run");
        let ball = &scene.bodies[0];
        assert!(
            (ball.position_m.y - 0.5).abs() <= 0.01,
            "resting y {} vs r = 0.5",
            ball.position_m.y
        );
        assert!(
            ball.velocity_m_s.y.abs() <= 0.01,
            "vy {}",
            ball.velocity_m_s.y
        );
        assert!(report.static_collider_contacts > 0);
    }

    /// A sphere on a slope rolls downhill under contact friction
    /// (cycle 7; before that the clamp slid it frictionlessly) and
    /// stays on the surface: after 1 s it has moved > 0.1 m
    /// downhill and its centre is within 0.02 m of the exact
    /// resting distance r from the slope plane.
    #[test]
    fn sphere_slides_downhill_on_terrain_slope() {
        // h = 0.5x over x in [-5, 5]: slope normal (-0.5, 1, 0)/n.
        let mut heights = Vec::new();
        for _row in 0..11 {
            for col in 0..11 {
                heights.push(0.5 * (col as f64 - 5.0));
            }
        }
        let mut scene = make_scene(
            vec![body(
                0,
                "ball",
                BodyState::Dynamic,
                1.0,
                DVec3::new(2.0, 1.0 + 0.5, 0.0),
                DVec3::ZERO,
                RigidShape::Sphere {
                    radius_m: 0.5,
                    shell: false,
                },
            )],
            DVec3::new(0.0, -9.81, 0.0),
            1.0 / 60.0,
            60,
        );
        scene.terrain =
            Some(Heightfield::new([-5.0, -5.0], [1.0, 1.0], 11, 11, heights).expect("terrain"));
        RigidSolver::default().run(&mut scene).expect("slope run");
        let ball = &scene.bodies[0];
        assert!(
            ball.position_m.x < 1.9,
            "must slide downhill (-x), x {}",
            ball.position_m.x
        );
        // Signed distance to the plane y = 0.5x.
        let distance = (ball.position_m.y - 0.5 * ball.position_m.x) / 1.25_f64.sqrt();
        assert!(
            (distance - 0.5).abs() <= 0.02,
            "centre distance to slope {distance} vs r = 0.5"
        );
    }

    /// R8 gate (band stated before measuring): a sphere dropped on
    /// a mesh ground quad rests at y = r +- 0.01 m, |vy| <= 0.01.
    /// A box dropped on flat terrain rests at y = half extent
    /// +- 0.01 m.
    #[test]
    fn sphere_rests_on_mesh_and_box_on_terrain() {
        let mut scene = make_scene(
            vec![body(
                0,
                "ball",
                BodyState::Dynamic,
                1.0,
                DVec3::new(1.0, 1.0, -1.0),
                DVec3::ZERO,
                RigidShape::Sphere {
                    radius_m: 0.5,
                    shell: false,
                },
            )],
            DVec3::new(0.0, -9.81, 0.0),
            1.0 / 60.0,
            120,
        );
        scene.static_meshes = vec![TriangleMesh::new(
            "ground",
            vec![
                [-5.0, 0.0, -5.0],
                [5.0, 0.0, -5.0],
                [5.0, 0.0, 5.0],
                [-5.0, 0.0, 5.0],
            ],
            vec![[0, 2, 1], [0, 3, 2]],
        )
        .expect("mesh")];
        RigidSolver::default().run(&mut scene).expect("mesh run");
        let ball = &scene.bodies[0];
        assert!(
            (ball.position_m.y - 0.5).abs() <= 0.01,
            "y {}",
            ball.position_m.y
        );
        assert!(ball.velocity_m_s.y.abs() <= 0.01);

        let mut scene = make_scene(
            vec![body(
                0,
                "crate",
                BodyState::Dynamic,
                2.0,
                DVec3::new(0.0, 1.0, 0.0),
                DVec3::ZERO,
                RigidShape::Box {
                    half_extents_m: [0.5, 0.5, 0.5],
                    margin_m: 0.0,
                },
            )],
            DVec3::new(0.0, -9.81, 0.0),
            1.0 / 60.0,
            120,
        );
        scene.terrain = Some(
            Heightfield::new([-5.0, -5.0], [1.0, 1.0], 11, 11, vec![0.0; 121]).expect("terrain"),
        );
        RigidSolver::default()
            .run(&mut scene)
            .expect("box terrain run");
        let crate_body = &scene.bodies[0];
        assert!(
            (crate_body.position_m.y - 0.5).abs() <= 0.01,
            "box resting y {} vs half extent 0.5",
            crate_body.position_m.y
        );
        let _ = DQuat::IDENTITY;
    }

    // ---- Cycle 7 gates. Bands stated in the worker report before
    // measuring; each test doc repeats its band. ----

    /// Dynamic-vs-dynamic CCD gate (band pre-stated; absolute-x
    /// form corrected to relative separation before measuring the
    /// fix — wall and shot move together at the common velocity
    /// after impact, so the incident-side statement is
    /// shot.x - wall.x <= -0.09 m): sphere r = 0.1 m at 100 m/s,
    /// dt = 1/60, dynamic thin wall 0.02 m thick, mass 100 kg:
    /// CCD on, after 10 steps the sphere stays on the incident
    /// side and the wall gains vx > 0 (momentum transferred);
    /// CCD-off control tunnels x > 0.5 m.
    #[test]
    fn dynamic_wall_does_not_tunnel_with_ccd() {
        let make = |ccd: bool| {
            let mut scene = make_scene(
                vec![
                    body(
                        0,
                        "wall",
                        BodyState::Dynamic,
                        100.0,
                        DVec3::ZERO,
                        DVec3::ZERO,
                        RigidShape::Box {
                            half_extents_m: [0.01, 2.0, 2.0],
                            margin_m: 0.0,
                        },
                    ),
                    body(
                        1,
                        "shot",
                        BodyState::Dynamic,
                        1.0,
                        DVec3::new(-1.0, 0.0, 0.0),
                        DVec3::new(100.0, 0.0, 0.0),
                        RigidShape::Sphere {
                            radius_m: 0.1,
                            shell: false,
                        },
                    ),
                ],
                DVec3::ZERO,
                1.0 / 60.0,
                10,
            );
            scene.ccd_enabled = ccd;
            scene
        };
        let mut scene = make(true);
        let report = RigidSolver::default().run(&mut scene).expect("ccd run");
        let separation = scene.bodies[1].position_m.x - scene.bodies[0].position_m.x;
        assert!(
            separation <= -0.09,
            "shot tunnelled or overshot: separation {separation}"
        );
        assert!(
            scene.bodies[0].velocity_m_s.x > 0.0,
            "wall took no momentum: vx {}",
            scene.bodies[0].velocity_m_s.x
        );
        assert!(report.ccd_hits >= 1);
        assert_eq!(report.ccd_truncated_substeps, 0);

        let mut control = make(false);
        RigidSolver::default().run(&mut control).expect("control");
        assert!(
            control.bodies[1].position_m.x > 0.5,
            "control must tunnel, x {}",
            control.bodies[1].position_m.x
        );
    }

    /// Angular CCD gate (band pre-stated): box half extents
    /// [1.0, 0.05, 0.05] m spinning about z at 30 rad/s, dt = 1/60
    /// (0.5 rad/substep, tip speed 30 m/s), static wall segment
    /// 0.02 m thick across the tip path at angle 0, starting angle
    /// -0.25 rad: CCD on, after 1 substep angle <= 0.15 rad (tip
    /// stopped at the wall, no tunnelling); CCD-off control reaches
    /// 0.25 ± 0.01 rad (tip past the wall plane).
    #[test]
    fn spinning_box_tip_does_not_tunnel_with_ccd() {
        let make = |ccd: bool| {
            let mut spinner = body(
                1,
                "spinner",
                BodyState::Dynamic,
                1.0,
                DVec3::ZERO,
                DVec3::ZERO,
                RigidShape::Box {
                    half_extents_m: [1.0, 0.05, 0.05],
                    margin_m: 0.0,
                },
            );
            spinner.rotation = DQuat::from_axis_angle(DVec3::Z, -0.25);
            spinner.angular_velocity_rad_s = DVec3::new(0.0, 0.0, 30.0);
            let mut scene = make_scene(
                vec![
                    body(
                        0,
                        "wall",
                        BodyState::Static,
                        0.0,
                        DVec3::new(0.9, 0.0, 0.0),
                        DVec3::ZERO,
                        RigidShape::Box {
                            half_extents_m: [0.2, 0.01, 0.5],
                            margin_m: 0.0,
                        },
                    ),
                    spinner,
                ],
                DVec3::ZERO,
                1.0 / 60.0,
                1,
            );
            scene.ccd_enabled = ccd;
            scene
        };
        let angle_of = |scene: &RigidScene| {
            let q = scene.bodies[1].rotation;
            2.0 * q.z.atan2(q.w)
        };
        let mut scene = make(true);
        let report = RigidSolver::default().run(&mut scene).expect("ccd run");
        let angle = angle_of(&scene);
        assert!(
            angle <= 0.15,
            "tip tunnelled through the wall segment: angle {angle}"
        );
        assert!(angle > -0.25, "box never rotated: angle {angle}");
        assert!(report.ccd_hits >= 1);

        let mut control = make(false);
        RigidSolver::default().run(&mut control).expect("control");
        let control_angle = angle_of(&control);
        assert!(
            (control_angle - 0.25).abs() <= 0.01,
            "control must sweep past the wall, angle {control_angle}"
        );
    }

    /// Remainder re-sweep gate (band pre-stated; start corrected
    /// from (-0.5, 0.5) to (-0.2, 0.5) before measuring the fix —
    /// the original start hits both walls at the same fraction,
    /// one hit, proving nothing about the remainder): sphere
    /// r = 0.1 m at (60, -60) m/s, dt = 1/60, vertical wall
    /// x >= 0.5 and floor y <= -0.5 (thin boxes): CCD on, after
    /// 10 steps the centre is within 0.02 m of the corner rest
    /// point (0.4, -0.4) with |v| <= 0.01 and >= 2 CCD hits — the
    /// tangential remainder after the first hit is re-swept into
    /// the second wall in the same substep.
    #[test]
    fn ccd_remainder_resweep_stops_in_corner() {
        let mut scene = make_scene(
            vec![
                body(
                    0,
                    "wall",
                    BodyState::Static,
                    0.0,
                    DVec3::new(0.51, 0.0, 0.0),
                    DVec3::ZERO,
                    RigidShape::Box {
                        half_extents_m: [0.01, 2.0, 2.0],
                        margin_m: 0.0,
                    },
                ),
                body(
                    1,
                    "floor",
                    BodyState::Static,
                    0.0,
                    DVec3::new(0.0, -0.51, 0.0),
                    DVec3::ZERO,
                    RigidShape::Box {
                        half_extents_m: [2.0, 0.01, 2.0],
                        margin_m: 0.0,
                    },
                ),
                body(
                    2,
                    "shot",
                    BodyState::Dynamic,
                    1.0,
                    DVec3::new(-0.2, 0.5, 0.0),
                    DVec3::new(60.0, -60.0, 0.0),
                    RigidShape::Sphere {
                        radius_m: 0.1,
                        shell: false,
                    },
                ),
            ],
            DVec3::ZERO,
            1.0 / 60.0,
            10,
        );
        scene.ccd_enabled = true;
        let report = RigidSolver::default().run(&mut scene).expect("ccd run");
        let shot = &scene.bodies[2];
        assert!(
            (shot.position_m.x - 0.4).abs() <= 0.02 && (shot.position_m.y + 0.4).abs() <= 0.02,
            "shot not in the corner: {:?}",
            shot.position_m
        );
        assert!(
            shot.velocity_m_s.length() <= 0.01,
            "shot still moving: {:?}",
            shot.velocity_m_s
        );
        assert!(report.ccd_hits >= 2, "ccd hits {}", report.ccd_hits);
    }

    fn flat_terrain() -> Heightfield {
        Heightfield::new([-5.0, -5.0], [1.0, 1.0], 11, 11, vec![0.0; 121]).expect("terrain")
    }

    fn slope_terrain(slope: f64) -> Heightfield {
        let mut heights = Vec::new();
        for _row in 0..11 {
            for col in 0..11 {
                heights.push(slope * (col as f64 - 5.0));
            }
        }
        Heightfield::new([-5.0, -5.0], [1.0, 1.0], 11, 11, heights).expect("terrain")
    }

    /// Collider friction gates (bands pre-stated): box sliding on
    /// flat terrain and on a flat mesh quad at v0 = 2 m/s,
    /// μ_d = 0.4: stop distance within ±10% of v²/(2μ_d g) =
    /// 0.5097 m, final |v| < 0.01 m/s.
    #[test]
    fn box_sliding_on_terrain_and_mesh_stops_by_friction() {
        let make_box = |velocity: DVec3| {
            body(
                0,
                "crate",
                BodyState::Dynamic,
                2.0,
                DVec3::new(-2.0, 0.5, 0.0),
                velocity,
                RigidShape::Box {
                    half_extents_m: [0.5, 0.5, 0.5],
                    margin_m: 0.0,
                },
            )
        };
        let analytic = 4.0 / (2.0 * 0.4 * 9.81);
        let mut scene = make_scene(
            vec![make_box(DVec3::new(2.0, 0.0, 0.0))],
            DVec3::new(0.0, -9.81, 0.0),
            1.0 / 60.0,
            120,
        );
        scene.terrain = Some(flat_terrain());
        RigidSolver::default()
            .run(&mut scene)
            .expect("terrain slide");
        let travelled = scene.bodies[0].position_m.x + 2.0;
        assert!(
            (travelled - analytic).abs() <= 0.10 * analytic,
            "terrain stop distance {travelled} vs analytic {analytic} (±10%)"
        );
        assert!(scene.bodies[0].velocity_m_s.length() < 0.01);
        assert!((scene.bodies[0].position_m.y - 0.5).abs() <= 0.01);

        let mut scene = make_scene(
            vec![make_box(DVec3::new(2.0, 0.0, 0.0))],
            DVec3::new(0.0, -9.81, 0.0),
            1.0 / 60.0,
            120,
        );
        scene.static_meshes = vec![TriangleMesh::new(
            "ground",
            vec![
                [-5.0, 0.0, -5.0],
                [5.0, 0.0, -5.0],
                [5.0, 0.0, 5.0],
                [-5.0, 0.0, 5.0],
            ],
            vec![[0, 2, 1], [0, 3, 2]],
        )
        .expect("mesh")];
        RigidSolver::default().run(&mut scene).expect("mesh slide");
        let travelled = scene.bodies[0].position_m.x + 2.0;
        assert!(
            (travelled - analytic).abs() <= 0.10 * analytic,
            "mesh stop distance {travelled} vs analytic {analytic} (±10%)"
        );
        assert!(scene.bodies[0].velocity_m_s.length() < 0.01);
    }

    /// Incline gates (bands pre-stated): box aligned to a
    /// tanθ = 0.3 slope (< μ_s = 0.5) creeps < 0.01 m in 600 steps
    /// dt = 1/60; on tanθ = 0.6 (> μ_s) it slides with tangential
    /// acceleration within ±15% of g(sinθ − μ_d cosθ) = 1.682 m/s²
    /// (v_t after 1 s from rest within ±15% of 1.682 m/s).
    #[test]
    fn box_on_terrain_incline_sticks_below_mu_s_and_slides_above() {
        let make = |slope: f64, steps: u32| {
            let theta = slope.atan();
            let mut crate_body = body(
                0,
                "crate",
                BodyState::Dynamic,
                2.0,
                // Centre one half-extent along the slope normal
                // from the surface point (0, 0, 0).
                DVec3::new(-theta.sin() * 0.5, theta.cos() * 0.5, 0.0),
                DVec3::ZERO,
                RigidShape::Box {
                    half_extents_m: [0.5, 0.5, 0.5],
                    margin_m: 0.0,
                },
            );
            crate_body.rotation = DQuat::from_axis_angle(DVec3::Z, theta);
            let mut scene = make_scene(
                vec![crate_body],
                DVec3::new(0.0, -9.81, 0.0),
                1.0 / 60.0,
                steps,
            );
            scene.terrain = Some(slope_terrain(slope));
            scene
        };
        let mut scene = make(0.3, 600);
        let start = scene.bodies[0].position_m;
        RigidSolver::default().run(&mut scene).expect("stick run");
        let creep = (scene.bodies[0].position_m - start).length();
        assert!(creep < 0.01, "box crept {creep} m on a stick incline");
        assert!(scene.bodies[0].velocity_m_s.length() < 0.01);

        let mut scene = make(0.6, 60);
        RigidSolver::default().run(&mut scene).expect("slide run");
        let theta = 0.6_f64.atan();
        let tangent = DVec3::new(-theta.cos(), -theta.sin(), 0.0);
        let v_t = scene.bodies[0].velocity_m_s.dot(tangent);
        let analytic = 9.81 * (theta.sin() - 0.4 * theta.cos());
        assert!(
            (v_t - analytic).abs() <= 0.15 * analytic,
            "incline slide v_t {v_t} vs analytic {analytic} (±15%)"
        );
    }

    /// Torque gates (bands pre-stated): cube dropped corner-first
    /// (20° tilt, 0.2 m clearance) onto flat terrain settles flat
    /// in 2 s (|tilt| < 0.05 rad, y = 0.5 ± 0.02 m, |ω| < 0.05);
    /// sphere sliding at 2 m/s on flat terrain reaches rolling
    /// without slipping, final v within ±10% of
    /// v0/(1 + I/(m r²)) = 2/1.4 = 1.429 m/s (analytic corrected
    /// before measuring the fix: 2/3.5 was the friction impulse
    /// fraction, not the final speed) and |v − ωr| < 0.05 m/s.
    #[test]
    fn box_tips_flat_and_sphere_rolls_on_terrain() {
        let mut crate_body = body(
            0,
            "crate",
            BodyState::Dynamic,
            2.0,
            DVec3::new(0.0, 0.9, 0.0),
            DVec3::ZERO,
            RigidShape::Box {
                half_extents_m: [0.5, 0.5, 0.5],
                margin_m: 0.0,
            },
        );
        crate_body.rotation = DQuat::from_axis_angle(DVec3::Z, 20.0_f64.to_radians());
        let mut scene = make_scene(
            vec![crate_body],
            DVec3::new(0.0, -9.81, 0.0),
            1.0 / 60.0,
            120,
        );
        scene.terrain = Some(flat_terrain());
        RigidSolver::default().run(&mut scene).expect("tip run");
        let crate_body = &scene.bodies[0];
        let tilt = crate_body.rotation.angle_between(DQuat::IDENTITY);
        assert!(tilt < 0.05, "box did not settle flat: tilt {tilt} rad");
        assert!(
            (crate_body.position_m.y - 0.5).abs() <= 0.02,
            "box centre y {}",
            crate_body.position_m.y
        );
        assert!(crate_body.angular_velocity_rad_s.length() < 0.05);

        let mut scene = make_scene(
            vec![body(
                0,
                "ball",
                BodyState::Dynamic,
                1.0,
                DVec3::new(-2.0, 0.5, 0.0),
                DVec3::new(2.0, 0.0, 0.0),
                RigidShape::Sphere {
                    radius_m: 0.5,
                    shell: false,
                },
            )],
            DVec3::new(0.0, -9.81, 0.0),
            1.0 / 60.0,
            120,
        );
        scene.terrain = Some(flat_terrain());
        RigidSolver::default().run(&mut scene).expect("roll run");
        let ball = &scene.bodies[0];
        let analytic = 2.0 / 1.4;
        assert!(
            (ball.velocity_m_s.x - analytic).abs() <= 0.10 * analytic,
            "rolling v {} vs analytic {analytic} (±10%)",
            ball.velocity_m_s.x
        );
        let slip = ball.velocity_m_s.x + ball.angular_velocity_rad_s.z * 0.5;
        assert!(slip.abs() < 0.05, "still slipping: v - ωr = {slip}");
    }

    /// CCD-off bit-identical gate (band pre-stated): mixed scene
    /// (ground plane, sliding crate, stacked top box, ball-joint
    /// pendulum), gravity, dt = 1/60, 300 steps, CCD off. Final
    /// states below were measured on the pre-cycle-7 tree
    /// (c9c046d, pristine archive + probe example) and must be
    /// reproduced exactly — cycle-7 CCD/collider/joint changes
    /// must not perturb a scene that uses none of them.
    /// Integration re-pin (cycle 7): the mass-ratio worker's
    /// stick predict-drift fix intentionally changes the stacked
    /// crate/top resting pose (flatter: crate yaw -0.00093 vs
    /// -0.0208 rad pre-fix; pendulum bob bit-identical), so the
    /// golden now pins the post-fix trajectory measured on the
    /// integrated tree. The CCD-off no-perturbation intent for
    /// CCD/collider/joint code is unchanged.
    /// Re-pin (cycle 8): the positional-stick cone/beta change
    /// (cone charged against positional normal impulse, drift
    /// beta-relaxed; pitched edge-impact fix) intentionally
    /// changes the sliding crate's resting pose again — crate
    /// yaw -0.0230 rad, top yaw -0.0232, both rest flat
    /// (y 0.5000/1.5003, speeds ~1e-15, final energy lower:
    /// 34.5336 vs 34.5473 J); pendulum bob still bit-identical,
    /// max contact points/penetration unchanged.
    /// Re-pin (cycle 9): the coupled-friction diagonal
    /// regularisation (checkerboard decay; pitched-light /
    /// yaw+pitch stack fix) intentionally changes the sliding
    /// crate's resting pose again — crate stops at x 0.0817
    /// (was 0.1157), yaw -0.00267 rad (was -0.0460), top yaw
    /// -0.00219, both rest flat (y 0.5000/1.5010, speeds
    /// <= 7.4e-10, final energy 34.5412 vs 34.5336 J, still
    /// below the 36.2193 J initial); pendulum bob still
    /// bit-identical, max contact points/penetration
    /// unchanged.
    /// Re-pin (cycle 10): dense coupled friction as a cone QP
    /// plus speculative plane contact (sliding heavy-on-light
    /// improvement) intentionally changes the sliding crate's
    /// resting pose again — crate stops at x 0.0786 (was
    /// 0.0817), yaw -0.00019 rad, top yaw +0.000058, both rest
    /// flat (y 0.5000/1.5002, speeds <= 5.3e-8, final energy
    /// 34.5326 vs 34.5412 J, still below the 36.2193 J
    /// initial); pendulum bob still bit-identical, max contact
    /// points unchanged, max penetration 0.00907 (was 0.00635,
    /// the crate's 1 cm spawn drop landing).
    #[test]
    fn ccd_off_mixed_scene_matches_pre_cycle7_golden() {
        use crate::joint::{JointKind, JointParams, RigidJoint};
        let mut bodies = vec![
            body(
                0,
                "ground",
                BodyState::Static,
                0.0,
                DVec3::ZERO,
                DVec3::ZERO,
                RigidShape::Plane {
                    normal: [0.0, 1.0, 0.0],
                    offset_m: 0.0,
                },
            ),
            body(
                1,
                "crate",
                BodyState::Dynamic,
                2.0,
                DVec3::new(0.0, 0.51, 0.0),
                DVec3::new(1.0, 0.0, 0.2),
                RigidShape::Box {
                    half_extents_m: [0.5; 3],
                    margin_m: 0.0,
                },
            ),
            body(
                2,
                "top",
                BodyState::Dynamic,
                1.0,
                DVec3::new(0.1, 1.52, 0.05),
                DVec3::ZERO,
                RigidShape::Box {
                    half_extents_m: [0.5; 3],
                    margin_m: 0.0,
                },
            ),
            body(
                3,
                "pivot",
                BodyState::Static,
                0.0,
                DVec3::new(5.0, 2.0, 0.0),
                DVec3::ZERO,
                RigidShape::Sphere {
                    radius_m: 0.1,
                    shell: false,
                },
            ),
            body(
                4,
                "bob",
                BodyState::Dynamic,
                1.0,
                DVec3::new(5.3, 1.0460607985830543, 0.0),
                DVec3::ZERO,
                RigidShape::Sphere {
                    radius_m: 0.2,
                    shell: false,
                },
            ),
        ];
        bodies[4].rotation = DQuat::from_axis_angle(DVec3::Z, 0.3046926540153975);
        let joint = RigidJoint::new(
            JointParams {
                name: "pendulum",
                kind: JointKind::Ball,
                a: 3,
                b: 4,
                anchor_a_m: DVec3::ZERO,
                anchor_b_m: DVec3::new(0.0, 1.0, 0.0),
                axis_a: None,
                axis_b: None,
            },
            &bodies,
        )
        .expect("joint");
        let mut scene = make_scene(bodies, DVec3::new(0.0, -9.81, 0.0), 1.0 / 60.0, 300);
        scene.joints = vec![joint];
        let report = RigidSolver::default().run(&mut scene).expect("golden run");
        type GoldenState = ([f64; 3], [f64; 3], [f64; 3], [f64; 4]);
        let golden: [GoldenState; 5] = [
            (
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ),
            (
                [
                    0.07859029065185576,
                    0.500000058743489,
                    0.016175591904910084,
                ],
                [
                    -9.597983572438644e-16,
                    -5.936220112706752e-18,
                    1.3150296490031477e-15,
                ],
                [
                    1.3249441994103726e-16,
                    1.0732795884875072e-15,
                    6.8481598814229e-17,
                ],
                [
                    -5.874349169930132e-8,
                    -9.731470225687522e-5,
                    -5.71651234643506e-12,
                    0.9999999952649228,
                ],
            ),
            (
                [0.12134123270596334, 1.500166455281404, 0.05473099667713877],
                [
                    5.284279140142283e-8,
                    -3.0702821465850294e-12,
                    2.8754863762088778e-9,
                ],
                [
                    1.2473736980733106e-12,
                    2.146023848856711e-8,
                    -2.0471031575727305e-15,
                ],
                [
                    -6.25166231223116e-5,
                    2.875196993039008e-5,
                    -2.9049968863372037e-5,
                    0.9999999972105477,
                ],
            ),
            (
                [5.0, 2.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ),
            (
                [4.806084615093413, 1.018981741507055, 0.0],
                [-0.13630381265480795, 0.026778918131991226, 0.0],
                [0.0, 0.0, -0.13890949722500534],
                [0.0, 0.0, -0.0974211001453364, 0.9952432512941108],
            ),
        ];
        // The resting pose sits at the end of a quasi-static contact solve,
        // whose last bits depend on libm/CRT rounding (`f64::exp` is called
        // every step for damping). The stored golden was recorded on another
        // build and drifts by at most 4.2e-11 absolute here (crate z; the
        // documented x drift is 2.2e-11). Compare with an explicit band
        // (1e-8 relative + 1e-10 absolute): a real CCD/collider/joint change
        // moves a resting pose by orders of magnitude more, and same-process
        // bit-identity is pinned by `jointed_scene_determinism_bit_identical`.
        const REL_TOL: f64 = 1e-8;
        const ABS_TOL: f64 = 1e-10;
        let close = |got: f64, want: f64| -> bool {
            (got - want).abs() <= ABS_TOL + REL_TOL * want.abs()
        };
        for (body, (pos, vel, angvel, rot)) in scene.bodies.iter().zip(golden) {
            for (i, (got, want)) in body.position_m.to_array().iter().zip(pos).enumerate() {
                assert!(
                    close(*got, want),
                    "{} pos[{i}]: {got:e} vs golden {want:e} (diff {:e})",
                    body.name,
                    (got - want).abs()
                );
            }
            for (i, (got, want)) in body.velocity_m_s.to_array().iter().zip(vel).enumerate() {
                assert!(
                    close(*got, want),
                    "{} vel[{i}]: {got:e} vs golden {want:e} (diff {:e})",
                    body.name,
                    (got - want).abs()
                );
            }
            for (i, (got, want)) in body
                .angular_velocity_rad_s
                .to_array()
                .iter()
                .zip(angvel)
                .enumerate()
            {
                assert!(
                    close(*got, want),
                    "{} angvel[{i}]: {got:e} vs golden {want:e} (diff {:e})",
                    body.name,
                    (got - want).abs()
                );
            }
            for (i, (got, want)) in body.rotation.to_array().iter().zip(rot).enumerate() {
                assert!(
                    close(*got, want),
                    "{} rot[{i}]: {got:e} vs golden {want:e} (diff {:e})",
                    body.name,
                    (got - want).abs()
                );
            }
        }
        assert!(close(report.initial_energy_j, 36.21925643409977), "initial energy {}", report.initial_energy_j);
        assert!(close(report.final_energy_j, 34.53264724972967), "final energy {}", report.final_energy_j);
        assert_eq!(report.max_contact_points, 7);
        assert!(
            close(report.max_penetration_m, 0.009074999999999944),
            "max penetration {}",
            report.max_penetration_m
        );
        assert_eq!(report.ccd_hits, 0);
    }

    /// Regression (cycle 8, found via the UI demo scene): a
    /// resting stack beside a distant open mesh deck exploded at
    /// step ~30. Box corners sinking a fraction of a millimetre
    /// below the deck's plane extension signed their full
    /// Euclidean distance to the far quad (~4 m) as penetration.
    /// Band: stack rests at spawn heights +-0.01 m for 600 steps
    /// with the deck present; a sphere falling beside the deck
    /// (below its plane extension, metres away) free-falls.
    #[test]
    fn distant_open_mesh_does_not_launch_resting_stack() {
        let deck = TriangleMesh::new(
            "deck",
            vec![
                [2.5, 0.0, 0.5],
                [4.5, 0.0, 0.5],
                [4.5, 0.0, 2.5],
                [2.5, 0.0, 2.5],
            ],
            vec![[0, 2, 1], [0, 3, 2]],
        )
        .expect("deck");
        let crate_shape = RigidShape::Box {
            half_extents_m: [0.5; 3],
            margin_m: 0.0,
        };
        let mut scene = make_scene(
            vec![
                body(
                    0,
                    "ground",
                    BodyState::Static,
                    0.0,
                    DVec3::ZERO,
                    DVec3::ZERO,
                    RigidShape::Plane {
                        normal: [0.0, 1.0, 0.0],
                        offset_m: 0.0,
                    },
                ),
                body(1, "crate_a", BodyState::Dynamic, 2.0, DVec3::new(-1.5, 0.5, 0.0), DVec3::ZERO, crate_shape),
                body(2, "crate_b", BodyState::Dynamic, 2.0, DVec3::new(-1.5, 1.5, 0.0), DVec3::ZERO, crate_shape),
                body(3, "crate_c", BodyState::Dynamic, 2.0, DVec3::new(-1.5, 2.5, 0.0), DVec3::ZERO, crate_shape),
                body(
                    4,
                    "ball",
                    BodyState::Dynamic,
                    1.0,
                    DVec3::new(-3.0, 0.4, 1.5),
                    DVec3::ZERO,
                    RigidShape::Sphere {
                        radius_m: 0.5,
                        shell: false,
                    },
                ),
            ],
            DVec3::new(0.0, -9.81, 0.0),
            1.0 / 60.0,
            600,
        );
        scene.terrain = Some(flat_terrain());
        scene.static_meshes = vec![deck];
        let mut solver = RigidSolver::default();
        for _ in 0..600 {
            solver.step(&mut scene).expect("step");
        }
        for (body, want_y) in scene.bodies[1..4].iter().zip([0.5, 1.5, 2.5]) {
            assert!(
                (body.position_m.y - want_y).abs() < 0.01
                    && (body.position_m.x + 1.5).abs() < 0.01,
                "{} drifted to {:?}",
                body.name,
                body.position_m
            );
        }
        // The ball rests on the terrain/plane at y = r, not
        // launched by the deck's plane extension.
        let ball = &scene.bodies[4];
        assert!(
            (ball.position_m.y - 0.5).abs() < 0.01 && (ball.position_m.x + 3.0).abs() < 0.01,
            "ball at {:?}",
            ball.position_m
        );
    }

    fn closed_cube_mesh(name: &str, half: f64) -> TriangleMesh {
        let h = half;
        TriangleMesh::new(
            name,
            vec![
                [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
                [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h],
            ],
            vec![
                [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
            ],
        )
        .expect("cube mesh")
    }

    /// Refresh cycle 8: collider-spawn deep overlap is named
    /// (body/collider/depth/remedy) in the run report, with the
    /// threshold at half the smallest dimension (centre-inside
    /// line). Bands stated before measuring: sphere r=0.2 at the
    /// centre of a closed 2 m cube mesh: penetration
    /// 0.2 + 1.0 = 1.2 m > 0.2 m threshold, warns naming
    /// 'ball'/'vault'/1.200. Sphere resting on the cube top
    /// (centre y=1.2, penetration 0) and shallow-sunk (y=1.1,
    /// penetration 0.1 <= 0.2) do not warn. Sphere centre below
    /// flat terrain (y=-0.1, r=0.2: penetration 0.3 > 0.2) warns
    /// naming 'terrain'; resting on terrain (y=0.2) does not.
    /// Box half 0.5 sunk centre y=-0.1 into terrain: corner
    /// penetration 0.6 > 0.5 warns; resting y=0.5 does not.
    #[test]
    fn collider_spawn_deep_overlap_warns_by_name_and_shallow_does_not() {
        let ball = |y: f64| {
            body(
                0,
                "ball",
                BodyState::Dynamic,
                1.0,
                DVec3::new(0.0, y, 0.0),
                DVec3::ZERO,
                RigidShape::Sphere { radius_m: 0.2, shell: false },
            )
        };
        // Inside the closed cube.
        let mut scene = make_scene(vec![ball(0.0)], DVec3::ZERO, 1.0 / 60.0, 30);
        scene.static_meshes = vec![closed_cube_mesh("vault", 1.0)];
        let overlaps = collider_spawn_overlaps(&scene);
        assert_eq!(overlaps.len(), 1, "{overlaps:?}");
        assert_eq!(overlaps[0].body_name, "ball");
        assert_eq!(overlaps[0].collider_name, "vault");
        assert!((overlaps[0].penetration_m - 1.2).abs() < 1e-9, "{overlaps:?}");
        assert!((overlaps[0].threshold_m - 0.2).abs() < 1e-12);
        let report = RigidSolver::default().run(&mut scene).expect("eject run");
        assert!(
            report.warnings.iter().any(|w| {
                w.contains("rigid_collider_spawn_deep_overlap")
                    && w.contains("'ball'")
                    && w.contains("'vault'")
                    && w.contains("1.200")
                    && w.contains("Move 'ball' outside 'vault'")
            }),
            "warnings: {:?}",
            report.warnings
        );
        // Resting and shallow on the cube top: no warning.
        for y in [1.2, 1.1] {
            let mut scene = make_scene(vec![ball(y)], DVec3::new(0.0, -9.81, 0.0), 1.0 / 60.0, 30);
            scene.static_meshes = vec![closed_cube_mesh("vault", 1.0)];
            assert!(collider_spawn_overlaps(&scene).is_empty(), "y={y} must not warn");
            let report = RigidSolver::default().run(&mut scene).expect("rest run");
            assert!(
                !report.warnings.iter().any(|w| w.contains("spawn_deep_overlap")),
                "y={y} warnings: {:?}",
                report.warnings
            );
        }
        // Terrain: centre below surface warns, resting does not.
        let mut scene = make_scene(vec![ball(-0.1)], DVec3::ZERO, 1.0 / 60.0, 30);
        scene.terrain = Some(flat_terrain());
        let overlaps = collider_spawn_overlaps(&scene);
        assert_eq!(overlaps.len(), 1, "{overlaps:?}");
        assert_eq!(overlaps[0].collider_name, "terrain");
        assert!((overlaps[0].penetration_m - 0.3).abs() < 1e-9, "{overlaps:?}");
        let mut scene = make_scene(vec![ball(0.2)], DVec3::new(0.0, -9.81, 0.0), 1.0 / 60.0, 30);
        scene.terrain = Some(flat_terrain());
        assert!(collider_spawn_overlaps(&scene).is_empty());
        // Box sunk past centre line warns; resting does not.
        let crate_at = |y: f64| {
            body(
                0,
                "crate",
                BodyState::Dynamic,
                2.0,
                DVec3::new(0.0, y, 0.0),
                DVec3::ZERO,
                RigidShape::Box { half_extents_m: [0.5; 3], margin_m: 0.0 },
            )
        };
        let mut scene = make_scene(vec![crate_at(-0.1)], DVec3::ZERO, 1.0 / 60.0, 30);
        scene.terrain = Some(flat_terrain());
        let overlaps = collider_spawn_overlaps(&scene);
        assert_eq!(overlaps.len(), 1, "{overlaps:?}");
        assert!((overlaps[0].penetration_m - 0.6).abs() < 1e-9, "{overlaps:?}");
        let mut scene = make_scene(vec![crate_at(0.5)], DVec3::new(0.0, -9.81, 0.0), 1.0 / 60.0, 30);
        scene.terrain = Some(flat_terrain());
        assert!(collider_spawn_overlaps(&scene).is_empty());
        // Beside a distant open deck, below its plane extension:
        // no spawn warning (cycle-8 integration: the geometric
        // depth must carry the over-surface guard, or the signed
        // distance to the far quad reads as metres of overlap).
        let deck = TriangleMesh::new(
            "deck",
            vec![[2.5, 0.0, 0.5], [4.5, 0.0, 0.5], [4.5, 0.0, 2.5], [2.5, 0.0, 2.5]],
            vec![[0, 2, 1], [0, 3, 2]],
        )
        .expect("deck");
        let mut scene = make_scene(
            vec![body(
                0,
                "ball",
                BodyState::Dynamic,
                1.0,
                DVec3::new(-3.0, -0.4, 1.5),
                DVec3::ZERO,
                RigidShape::Sphere { radius_m: 0.2, shell: false },
            )],
            DVec3::ZERO,
            1.0 / 60.0,
            1,
        );
        scene.static_meshes = vec![deck];
        assert!(
            collider_spawn_overlaps(&scene).is_empty(),
            "beside-deck spawn must not warn: {:?}",
            collider_spawn_overlaps(&scene)
        );
        // A static body inside a collider is not clamped and
        // does not warn.
        let mut scene = make_scene(
            vec![body(
                0,
                "anchor",
                BodyState::Static,
                0.0,
                DVec3::ZERO,
                DVec3::ZERO,
                RigidShape::Sphere { radius_m: 0.2, shell: false },
            )],
            DVec3::ZERO,
            1.0 / 60.0,
            1,
        );
        scene.static_meshes = vec![closed_cube_mesh("vault", 1.0)];
        assert!(collider_spawn_overlaps(&scene).is_empty());
    }
    // ---- Cycle 9 gates. Bands stated in the worker report before
    // measuring; each test doc repeats its band. ----

    fn three_crate_stack() -> RigidScene {
        let crate_shape = RigidShape::Box {
            half_extents_m: [0.5; 3],
            margin_m: 0.0,
        };
        make_scene(
            vec![
                body(0, "crate_a", BodyState::Dynamic, 1.0, DVec3::new(0.0, 0.5, 0.0), DVec3::ZERO, crate_shape),
                body(1, "crate_b", BodyState::Dynamic, 1.0, DVec3::new(0.0, 1.5, 0.0), DVec3::ZERO, crate_shape),
                body(2, "crate_c", BodyState::Dynamic, 1.0, DVec3::new(0.0, 2.5, 0.0), DVec3::ZERO, crate_shape),
            ],
            DVec3::new(0.0, -9.81, 0.0),
            1.0 / 60.0,
            600,
        )
    }

    /// Cycle 9 gate (band pre-stated): three 1 m crates resting
    /// on flat terrain alone (no ground plane) and on a mesh quad
    /// alone, 600 steps dt=1/60: every centre within 0.01 m of
    /// spawn per axis, |v| <= 0.01 m/s, |omega| <= 0.01 rad/s,
    /// tilt <= 0.01 rad. Baseline (pre-fix): upper crates
    /// saturated at vy = -0.4905 m/s, sank ~36 mm by step 60 and
    /// toppled by ~step 300; the ground-plane control rested
    /// exactly. Root cause: the manifold velocity solve cannot
    /// see collider support, so the stack's common downward
    /// velocity was removed only from the bottom crate.
    #[test]
    fn terrain_and_mesh_only_three_crate_stack_rests() {
        for kind in ["terrain", "mesh"] {
            let mut scene = three_crate_stack();
            if kind == "terrain" {
                scene.terrain = Some(flat_terrain());
            } else {
                scene.static_meshes = vec![TriangleMesh::new(
                    "ground",
                    vec![
                        [-5.0, 0.0, -5.0],
                        [5.0, 0.0, -5.0],
                        [5.0, 0.0, 5.0],
                        [-5.0, 0.0, 5.0],
                    ],
                    vec![[0, 2, 1], [0, 3, 2]],
                )
                .expect("mesh")];
            }
            RigidSolver::default().run(&mut scene).expect("stack run");
            for (body, want_y) in scene.bodies.iter().zip([0.5, 1.5, 2.5]) {
                assert!(
                    body.position_m.x.abs() <= 0.01
                        && (body.position_m.y - want_y).abs() <= 0.01
                        && body.position_m.z.abs() <= 0.01,
                    "{kind} {} centre {:?} drifted from (0, {want_y}, 0)",
                    body.name,
                    body.position_m
                );
                assert!(
                    body.velocity_m_s.length() <= 0.01,
                    "{kind} {} velocity {:?}",
                    body.name,
                    body.velocity_m_s
                );
                assert!(
                    body.angular_velocity_rad_s.length() <= 0.01,
                    "{kind} {} omega {:?}",
                    body.name,
                    body.angular_velocity_rad_s
                );
                assert!(
                    body.rotation.angle_between(DQuat::IDENTITY) <= 0.01,
                    "{kind} {} tilt {}",
                    body.name,
                    body.rotation.angle_between(DQuat::IDENTITY)
                );
            }
        }
    }

    fn thin_wall_mesh() -> TriangleMesh {
        // Closed thin box x in [0, 0.02], y/z in [-2, 2], outward
        // winding. An open quad cannot witness tunnelling: its
        // signed distance pulls a passed corner back from any
        // depth (measured in the baseline probe).
        let vertices = vec![
            [0.0, -2.0, -2.0],
            [0.02, -2.0, -2.0],
            [0.02, 2.0, -2.0],
            [0.0, 2.0, -2.0],
            [0.0, -2.0, 2.0],
            [0.02, -2.0, 2.0],
            [0.02, 2.0, 2.0],
            [0.0, 2.0, 2.0],
        ];
        let quads = [
            [0, 4, 7, 3],
            [1, 2, 6, 5],
            [0, 1, 5, 4],
            [3, 7, 6, 2],
            [0, 3, 2, 1],
            [4, 5, 6, 7],
        ];
        let mut triangles = Vec::new();
        for q in quads {
            triangles.push([q[0], q[1], q[2]]);
            triangles.push([q[0], q[2], q[3]]);
        }
        TriangleMesh::new("wall", vertices, triangles).expect("wall mesh")
    }

    fn step_terrain() -> Heightfield {
        // h = 0 for x < 0, h = 2 plateau for x >= 0, sampled at
        // 0.002 m in x: a near-vertical step (slope 1000) a fast
        // body meets head-on. At 0.02 m sampling the slope-100
        // ramp's tangential slide (analytic capsule vy ~1 m/s,
        // vx residual ~0.01 m/s) measured the ramp angle, not
        // tunnelling — gate geometry corrected openly, bands
        // unchanged.
        let (rows, cols) = (5usize, 2001usize);
        let mut heights = Vec::new();
        for _ in 0..rows {
            for col in 0..cols {
                let x = -2.0 + 0.002 * col as f64;
                heights.push(if x < 0.0 { 0.0 } else { 2.0 });
            }
        }
        Heightfield::new([-2.0, -2.0], [0.002, 1.0], rows, cols, heights).expect("step terrain")
    }

    /// Cycle 9 gate (band pre-stated): fast box (half 0.1 m) and
    /// fast capsule (r 0.1, half-height 0.3, axis along X) at
    /// 100 m/s, dt=1/60, CCD on, 10 steps, against the closed
    /// thin mesh wall and the terrain step: box centre x in
    /// [-0.12, -0.09], capsule centre x in [-0.42, -0.39],
    /// |vx| <= 0.01, ccd_hits >= 1. CCD-off controls tunnel
    /// (x > 0.5). Baseline: all four CCD-on scenes tunnelled or
    /// were caught only by clamp teleport-back with hits = 0.
    #[test]
    fn fast_box_and_capsule_do_not_tunnel_terrain_or_mesh_with_ccd() {
        let shapes = [
            (
                RigidShape::Box {
                    half_extents_m: [0.1; 3],
                    margin_m: 0.0,
                },
                DQuat::IDENTITY,
                -0.12..=-0.09,
            ),
            (
                RigidShape::Capsule {
                    radius_m: 0.1,
                    half_height_m: 0.3,
                },
                DQuat::from_axis_angle(DVec3::Z, std::f64::consts::FRAC_PI_2),
                -0.42..=-0.39,
            ),
        ];
        for (shape, rotation, band) in shapes {
            for kind in ["mesh", "terrain"] {
                for ccd in [true, false] {
                    let mut shot = body(
                        0,
                        "shot",
                        BodyState::Dynamic,
                        1.0,
                        DVec3::new(-1.0, 0.5, 0.0),
                        DVec3::new(100.0, 0.0, 0.0),
                        shape,
                    );
                    shot.rotation = rotation;
                    let mut scene = make_scene(vec![shot], DVec3::ZERO, 1.0 / 60.0, 10);
                    scene.ccd_enabled = ccd;
                    if kind == "mesh" {
                        scene.static_meshes = vec![thin_wall_mesh()];
                    } else {
                        scene.terrain = Some(step_terrain());
                    }
                    let report = RigidSolver::default().run(&mut scene).expect("ccd run");
                    let shot = &scene.bodies[0];
                    if ccd {
                        assert!(
                            band.contains(&shot.position_m.x),
                            "{kind} {shape:?} centre x {} outside {band:?}",
                            shot.position_m.x
                        );
                        assert!(
                            shot.velocity_m_s.x.abs() <= 0.01,
                            "{kind} {shape:?} vx {}",
                            shot.velocity_m_s.x
                        );
                        assert!(report.ccd_hits >= 1, "{kind} {shape:?} hits {}", report.ccd_hits);
                    } else {
                        assert!(
                            shot.position_m.x > 0.5,
                            "{kind} {shape:?} control must tunnel, x {}",
                            shot.position_m.x
                        );
                        assert_eq!(report.ccd_hits, 0);
                    }
                }
            }
        }
    }

    /// Cycle 9 gate (band pre-stated, geometry corrected openly:
    /// corner radius 0.5025 m makes a wall at x=0.55 unreachable;
    /// at x=0.501 the leading corner crosses at angle -0.177 rad
    /// inside the step and the end pose is back at x=0.472, so
    /// only a sweep catches it; start angle -0.6 rad so the
    /// corner begins 60 mm from the wall — at -0.25 rad it
    /// begins inside the 5 mm collider velocity slop and the
    /// speculative contact, not the sweep, answers first,
    /// measured): bar half [0.5, 0.05, 0.05] spinning 30 rad/s
    /// about Z from -0.6 rad, mesh wall quad x=0.501, dt=1/60,
    /// CCD on, 1 step: final angle <= -0.10 rad, hits >= 1;
    /// CCD-off control reaches -0.1 rad with corner x > 0.501.
    #[test]
    fn rotating_box_tip_does_not_cross_mesh_wall_with_ccd() {
        for ccd in [true, false] {
            let mut bar = body(
                0,
                "bar",
                BodyState::Dynamic,
                1.0,
                DVec3::new(0.0, 0.5, 0.0),
                DVec3::ZERO,
                RigidShape::Box {
                    half_extents_m: [0.5, 0.05, 0.05],
                    margin_m: 0.0,
                },
            );
            bar.rotation = DQuat::from_axis_angle(DVec3::Z, -0.6);
            bar.angular_velocity_rad_s = DVec3::new(0.0, 0.0, 30.0);
            let mut scene = make_scene(vec![bar], DVec3::ZERO, 1.0 / 60.0, 1);
            scene.ccd_enabled = ccd;
            scene.static_meshes = vec![TriangleMesh::new(
                "wall",
                vec![
                    [0.501, -2.0, -2.0],
                    [0.501, -2.0, 2.0],
                    [0.501, 2.0, 2.0],
                    [0.501, 2.0, -2.0],
                ],
                vec![[0, 1, 2], [0, 2, 3]],
            )
            .expect("wall")];
            let report = RigidSolver::default().run(&mut scene).expect("ccd run");
            let bar = &scene.bodies[0];
            let angle = 2.0 * bar.rotation.z.atan2(bar.rotation.w);
            if ccd {
                assert!(angle <= -0.10, "angle {angle} crossed the wall sweep");
                assert!(report.ccd_hits >= 1, "hits {}", report.ccd_hits);
                for corner in box_corners(bar.position_m, bar.rotation, [0.5, 0.05, 0.05]) {
                    assert!(corner.x <= 0.502, "corner x {} past wall", corner.x);
                }
            } else {
                assert!(angle >= -0.11, "control angle {angle}");
                assert!(
                    box_corners(bar.position_m, bar.rotation, [0.5, 0.05, 0.05])
                        .iter()
                        .any(|corner| corner.x > 0.501),
                    "control corner must cross the wall plane"
                );
                assert_eq!(report.ccd_hits, 0);
            }
        }
    }

    /// Cycle 9 persistent-manifold semantics (bands pre-stated):
    /// a tilted crate resting on terrain keeps warm-start entries
    /// whose feature index matches the stored local anchor's
    /// corner signs (the pre-cycle-9 sorted-order zip could store
    /// one corner's impulse against another); entries survive a
    /// separation decayed by half per missed substep and are
    /// dropped after `MAX_COLLIDER_MANIFOLD_MISSED_STEPS`.
    #[test]
    fn persistent_collider_manifold_identity_and_ageing() {
        let mut crate_body = body(
            0,
            "crate",
            BodyState::Dynamic,
            1.0,
            DVec3::new(0.0, 0.51, 0.0),
            DVec3::ZERO,
            RigidShape::Box {
                half_extents_m: [0.5; 3],
                margin_m: 0.0,
            },
        );
        crate_body.rotation = DQuat::from_axis_angle(DVec3::X, 0.02);
        let mut scene = make_scene(
            vec![crate_body],
            DVec3::new(0.0, -9.81, 0.0),
            1.0 / 60.0,
            1,
        );
        scene.terrain = Some(flat_terrain());
        let mut solver = RigidSolver::default();
        for _ in 0..60 {
            solver.step(&mut scene).expect("step");
        }
        let snapshot = solver.snapshot(&scene);
        assert!(
            !snapshot.collider_impulses.is_empty(),
            "persistent entries held"
        );
        for entry in &snapshot.collider_impulses {
            assert_eq!(entry.mesh_index, None, "terrain source");
            assert_eq!(entry.missed_steps, 0);
            // Feature bits are the corner signs (x=bit0, y=bit1,
            // z=bit2 in box_corners order); the stored anchor
            // must be that corner.
            for (axis, bit) in [(0usize, 1u32), (1, 2), (2, 4)] {
                let want_positive = entry.feature & bit != 0;
                assert_eq!(
                    entry.local_anchor_m[axis] > 0.0,
                    want_positive,
                    "feature {} anchor {:?} axis {axis}",
                    entry.feature,
                    entry.local_anchor_m
                );
            }
        }
        // Separate the crate: entries decay, then drop.
        let lambda_before: f64 = snapshot
            .collider_impulses
            .iter()
            .map(|entry| entry.lambda_n)
            .sum();
        scene.bodies[0].position_m.y = 5.0;
        scene.bodies[0].velocity_m_s = DVec3::ZERO;
        scene.gravity_m_s2 = DVec3::ZERO;
        solver.step(&mut scene).expect("separated step");
        let snapshot = solver.snapshot(&scene);
        assert!(
            !snapshot.collider_impulses.is_empty(),
            "entries retained after one missed substep"
        );
        assert!(
            snapshot
                .collider_impulses
                .iter()
                .all(|entry| entry.missed_steps == 1),
            "missed age recorded"
        );
        let lambda_after: f64 = snapshot
            .collider_impulses
            .iter()
            .map(|entry| entry.lambda_n)
            .sum();
        assert!(
            (lambda_after - 0.5 * lambda_before).abs() <= 1e-12 * lambda_before.max(1.0),
            "impulse halved: {lambda_before} -> {lambda_after}"
        );
        for _ in 0..MAX_COLLIDER_MANIFOLD_MISSED_STEPS {
            solver.step(&mut scene).expect("ageing step");
        }
        let snapshot = solver.snapshot(&scene);
        assert!(
            snapshot.collider_impulses.is_empty(),
            "entries dropped past the missed bound"
        );
    }

    // ---- Cycle 10 gates. Bands stated in the worker report
    // before measuring; each test doc repeats its band. ----

    fn spike_mesh(centres_x: &[f64], apex_y: f64, half: f64) -> TriangleMesh {
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for &cx in centres_x {
            let base = vertices.len() as u32;
            vertices.extend([
                [cx, apex_y, 0.0],
                [cx - half, 0.0, -half],
                [cx + half, 0.0, -half],
                [cx + half, 0.0, half],
                [cx - half, 0.0, half],
            ]);
            for tri in [
                [0, 2, 1],
                [0, 3, 2],
                [0, 4, 3],
                [0, 1, 4],
                [1, 2, 3],
                [1, 3, 4],
            ] {
                triangles.push([base + tri[0], base + tri[1], base + tri[2]]);
            }
        }
        TriangleMesh::new("spike", vertices, triangles).expect("spike mesh")
    }

    /// Cycle 10 gate 1a/1b/1c (bands pre-stated): a collider
    /// vertex inside a box face / within a capsule radius of its
    /// core segment, invisible to corner/probe sampling, rests
    /// the body on the vertex. Mesh spike apex y=0.3, box half
    /// 0.5 spawned centre y=0.55 (apex 0.25 inside the face) and
    /// dropped from y=1.2: centre y in [0.78, 0.82], |v| <= 0.05,
    /// tilt <= 0.01 after 600 steps. Terrain peak node h=0.3:
    /// same band. Capsule r=0.1 half-height 0.5 axis X over two
    /// spike apexes y=0.45 at x=+-0.25 (between probes): centre
    /// y in [0.53, 0.57]. Baseline: box fell through the mesh
    /// spike (y=-490, zero contacts), rested sunk on the terrain
    /// peak (y=0.5), capsule fell past the apexes and tumbled.
    #[test]
    fn vertex_in_face_contacts_rest_on_spike() {
        for spawn_y in [0.55, 1.2] {
            let mut scene = make_scene(
                vec![body(
                    0,
                    "box",
                    BodyState::Dynamic,
                    1.0,
                    DVec3::new(0.0, spawn_y, 0.0),
                    DVec3::ZERO,
                    RigidShape::Box {
                        half_extents_m: [0.5; 3],
                        margin_m: 0.0,
                    },
                )],
                DVec3::new(0.0, -9.81, 0.0),
                1.0 / 60.0,
                600,
            );
            scene.static_meshes = vec![spike_mesh(&[0.0], 0.3, 0.25)];
            assert!(
                collider_spawn_overlaps(&scene).is_empty(),
                "shallow vertex spawn does not warn"
            );
            RigidSolver::default().run(&mut scene).expect("spike run");
            let b = &scene.bodies[0];
            assert!(
                (0.78..=0.82).contains(&b.position_m.y)
                    && b.velocity_m_s.length() <= 0.05
                    && b.rotation.angle_between(DQuat::IDENTITY) <= 0.01,
                "mesh spike spawn_y={spawn_y}: pos {:?} vel {:?}",
                b.position_m,
                b.velocity_m_s
            );
        }
        // Terrain peak node.
        let mut heights = vec![0.0; 121];
        heights[5 * 11 + 5] = 0.3;
        let mut scene = make_scene(
            vec![body(
                0,
                "box",
                BodyState::Dynamic,
                1.0,
                DVec3::new(0.0, 0.55, 0.0),
                DVec3::ZERO,
                RigidShape::Box {
                    half_extents_m: [0.5; 3],
                    margin_m: 0.0,
                },
            )],
            DVec3::new(0.0, -9.81, 0.0),
            1.0 / 60.0,
            600,
        );
        scene.terrain =
            Some(Heightfield::new([-2.5, -2.5], [0.5, 0.5], 11, 11, heights).expect("terrain"));
        RigidSolver::default().run(&mut scene).expect("peak run");
        let b = &scene.bodies[0];
        assert!(
            (0.78..=0.82).contains(&b.position_m.y) && b.velocity_m_s.length() <= 0.05,
            "terrain peak: pos {:?} vel {:?}",
            b.position_m,
            b.velocity_m_s
        );
        // Capsule over two apexes between probes.
        let mut capsule = body(
            0,
            "capsule",
            BodyState::Dynamic,
            1.0,
            DVec3::new(0.0, 0.6, 0.0),
            DVec3::ZERO,
            RigidShape::Capsule {
                radius_m: 0.1,
                half_height_m: 0.5,
            },
        );
        capsule.rotation = DQuat::from_axis_angle(DVec3::Z, std::f64::consts::FRAC_PI_2);
        let mut scene = make_scene(vec![capsule], DVec3::new(0.0, -9.81, 0.0), 1.0 / 60.0, 600);
        scene.static_meshes = vec![spike_mesh(&[-0.25, 0.25], 0.45, 0.25)];
        RigidSolver::default().run(&mut scene).expect("capsule run");
        let b = &scene.bodies[0];
        assert!(
            (0.53..=0.57).contains(&b.position_m.y) && b.velocity_m_s.length() <= 0.05,
            "capsule spikes: pos {:?} vel {:?}",
            b.position_m,
            b.velocity_m_s
        );
    }

    fn floor_wall_mesh() -> TriangleMesh {
        // Floor quad y=0 plus closed thin wall x in [0.5, 0.52].
        let mut vertices = vec![
            [-5.0, 0.0, -5.0],
            [5.0, 0.0, -5.0],
            [5.0, 0.0, 5.0],
            [-5.0, 0.0, 5.0],
        ];
        let mut triangles = vec![[0, 2, 1], [0, 3, 2]];
        let base = vertices.len() as u32;
        for x in [0.5, 0.52] {
            for y in [0.0, 2.0] {
                for z in [-2.0, 2.0] {
                    vertices.push([x, y, z]);
                }
            }
        }
        let idx = |xi: u32, yi: u32, zi: u32| base + xi * 4 + yi * 2 + zi;
        let quads = [
            [idx(0, 0, 0), idx(0, 0, 1), idx(0, 1, 1), idx(0, 1, 0)],
            [idx(1, 0, 0), idx(1, 1, 0), idx(1, 1, 1), idx(1, 0, 1)],
            [idx(0, 0, 0), idx(1, 0, 0), idx(1, 0, 1), idx(0, 0, 1)],
            [idx(0, 1, 0), idx(0, 1, 1), idx(1, 1, 1), idx(1, 1, 0)],
            [idx(0, 0, 0), idx(0, 1, 0), idx(1, 1, 0), idx(1, 0, 0)],
            [idx(0, 0, 1), idx(1, 0, 1), idx(1, 1, 1), idx(0, 1, 1)],
        ];
        for q in quads {
            triangles.push([q[0], q[1], q[2]]);
            triangles.push([q[0], q[2], q[3]]);
        }
        TriangleMesh::new("floor+wall", vertices, triangles).expect("floor wall")
    }

    /// Cycle 10 gate 2 (bands pre-stated): motion out of an
    /// existing collider contact is swept toward the obstacle
    /// ahead. Box/sphere half/radius 0.1 resting on a mesh floor
    /// sliding at 20 m/s into a thin wall (inner face x=0.5),
    /// CCD on, 10 steps: centre x in [0.38, 0.42], |vx| <= 0.5,
    /// hits >= 1; CCD-off box tunnels x > 1. Box touching a left
    /// wall separating at 30 m/s toward a right wall 0.3 m away
    /// (contact centre x=0.15), 1 step: x in [0.13, 0.17],
    /// hits >= 1. Box sliding on flat terrain into a terrain
    /// step (face x=0.5): x in [0.38, 0.42], hits >= 1 (it then
    /// climbs the near-vertical ramp at this dt — labelled
    /// artefact, rests at the face at dt=1/600). Baseline: every
    /// CCD-on scene tunnelled, bit-identical to CCD off where
    /// measured, because the sweep read fraction 0 against the
    /// surface being left and was discarded.
    #[test]
    fn motion_out_of_contact_is_swept() {
        for (label, shape) in [
            (
                "box",
                RigidShape::Box {
                    half_extents_m: [0.1; 3],
                    margin_m: 0.0,
                },
            ),
            (
                "sphere",
                RigidShape::Sphere {
                    radius_m: 0.1,
                    shell: false,
                },
            ),
        ] {
            for ccd in [true, false] {
                if label == "sphere" && !ccd {
                    continue;
                }
                let mut scene = make_scene(
                    vec![body(
                        0,
                        label,
                        BodyState::Dynamic,
                        1.0,
                        DVec3::new(-1.0, 0.1, 0.0),
                        DVec3::new(20.0, 0.0, 0.0),
                        shape,
                    )],
                    DVec3::new(0.0, -9.81, 0.0),
                    1.0 / 60.0,
                    10,
                );
                scene.static_meshes = vec![floor_wall_mesh()];
                scene.ccd_enabled = ccd;
                let report = RigidSolver::default().run(&mut scene).expect("slide run");
                let b = &scene.bodies[0];
                if ccd {
                    assert!(
                        (0.38..=0.42).contains(&b.position_m.x)
                            && b.velocity_m_s.x.abs() <= 0.5
                            && report.ccd_hits >= 1,
                        "{label} sliding CCD on: pos {:?} vel {:?} hits {}",
                        b.position_m,
                        b.velocity_m_s,
                        report.ccd_hits
                    );
                } else {
                    assert!(
                        b.position_m.x > 1.0,
                        "{label} sliding CCD off tunnels: pos {:?}",
                        b.position_m
                    );
                }
            }
        }
        // Separating from a wall into the opposite wall.
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for (x0, x1) in [(-0.27, -0.25), (0.25, 0.27)] {
            let base = vertices.len() as u32;
            for x in [x0, x1] {
                for y in [-2.0, 2.0] {
                    for z in [-2.0, 2.0] {
                        vertices.push([x, y, z]);
                    }
                }
            }
            let idx = |xi: u32, yi: u32, zi: u32| base + xi * 4 + yi * 2 + zi;
            let quads = [
                [idx(0, 0, 0), idx(0, 0, 1), idx(0, 1, 1), idx(0, 1, 0)],
                [idx(1, 0, 0), idx(1, 1, 0), idx(1, 1, 1), idx(1, 0, 1)],
                [idx(0, 0, 0), idx(1, 0, 0), idx(1, 0, 1), idx(0, 0, 1)],
                [idx(0, 1, 0), idx(0, 1, 1), idx(1, 1, 1), idx(1, 1, 0)],
                [idx(0, 0, 0), idx(0, 1, 0), idx(1, 1, 0), idx(1, 0, 0)],
                [idx(0, 0, 1), idx(1, 0, 1), idx(1, 1, 1), idx(0, 1, 1)],
            ];
            for q in quads {
                triangles.push([q[0], q[1], q[2]]);
                triangles.push([q[0], q[2], q[3]]);
            }
        }
        let mut scene = make_scene(
            vec![body(
                0,
                "box",
                BodyState::Dynamic,
                1.0,
                DVec3::new(-0.15, 0.5, 0.0),
                DVec3::new(30.0, 0.0, 0.0),
                RigidShape::Box {
                    half_extents_m: [0.1; 3],
                    margin_m: 0.0,
                },
            )],
            DVec3::ZERO,
            1.0 / 60.0,
            1,
        );
        scene.static_meshes = vec![TriangleMesh::new("walls", vertices, triangles).expect("walls")];
        scene.ccd_enabled = true;
        let report = RigidSolver::default()
            .run(&mut scene)
            .expect("separating run");
        let b = &scene.bodies[0];
        assert!(
            (0.13..=0.17).contains(&b.position_m.x) && report.ccd_hits >= 1,
            "separating: pos {:?} hits {}",
            b.position_m,
            report.ccd_hits
        );
        // Sliding on terrain into a terrain step.
        let (rows, cols) = (5usize, 2001usize);
        let mut heights = Vec::new();
        for _ in 0..rows {
            for col in 0..cols {
                let x = -1.5 + 0.002 * col as f64;
                heights.push(if x < 0.5 { 0.0 } else { 2.0 });
            }
        }
        let mut scene = make_scene(
            vec![body(
                0,
                "box",
                BodyState::Dynamic,
                1.0,
                DVec3::new(-1.0, 0.1, 0.0),
                DVec3::new(20.0, 0.0, 0.0),
                RigidShape::Box {
                    half_extents_m: [0.1; 3],
                    margin_m: 0.0,
                },
            )],
            DVec3::new(0.0, -9.81, 0.0),
            1.0 / 60.0,
            10,
        );
        scene.terrain =
            Some(Heightfield::new([-1.5, -2.0], [0.002, 1.0], rows, cols, heights).expect("step"));
        scene.ccd_enabled = true;
        let report = RigidSolver::default()
            .run(&mut scene)
            .expect("terrain slide run");
        let b = &scene.bodies[0];
        assert!(
            (0.38..=0.42).contains(&b.position_m.x) && report.ccd_hits >= 1,
            "terrain sliding: pos {:?} hits {}",
            b.position_m,
            report.ccd_hits
        );
    }

    /// Cycle 10 gate 4 (instrumentation): coupling rounds and
    /// residual are reported; a 3-crate terrain stack converges
    /// inside the round bound with no degraded substeps, an
    /// 8-crate stack hits the bound and the degradation is
    /// labelled in the report and warnings, never silent.
    #[test]
    fn coupling_rounds_reported_and_degradation_labelled() {
        let mut scene = three_crate_stack();
        scene.steps = 60;
        scene.terrain = Some(flat_terrain());
        let report = RigidSolver::default().run(&mut scene).expect("3-stack run");
        assert!(
            report.max_collider_coupling_rounds > 1
                && report.max_collider_coupling_rounds <= MAX_COLLIDER_COUPLING_ROUNDS
                && report.collider_coupling_degraded_substeps == 0,
            "3-stack rounds {} degraded {}",
            report.max_collider_coupling_rounds,
            report.collider_coupling_degraded_substeps
        );
        let bodies: Vec<RigidBody> = (0..8)
            .map(|i| {
                body(
                    i,
                    &format!("crate{i}"),
                    BodyState::Dynamic,
                    1.0,
                    DVec3::new(0.0, 0.5 + i as f64, 0.0),
                    DVec3::ZERO,
                    RigidShape::Box {
                        half_extents_m: [0.5; 3],
                        margin_m: 0.0,
                    },
                )
            })
            .collect();
        let mut scene = make_scene(bodies, DVec3::new(0.0, -9.81, 0.0), 1.0 / 60.0, 10);
        scene.terrain = Some(flat_terrain());
        let report = RigidSolver::default().run(&mut scene).expect("8-stack run");
        assert!(
            report.collider_coupling_degraded_substeps > 0
                && report.max_collider_coupling_residual_m_s
                    > COLLIDER_COUPLING_RESIDUAL_TOLERANCE_M_S
                && report
                    .warnings
                    .iter()
                    .any(|w| w.contains("coupling rounds hit their bound")),
            "8-stack degraded {} residual {:e} warnings {:?}",
            report.collider_coupling_degraded_substeps,
            report.max_collider_coupling_residual_m_s,
            report.warnings
        );
    }
}
