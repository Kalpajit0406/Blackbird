//! Static triangle-mesh collision (step R8): closest-point queries
//! against a triangle soup, accelerated by an exact branch-and-bound
//! AABB tree, with brute force kept as the gated reference (the R4
//! broadphase pattern).
//!
//! Implemented clean-room from the published literature: the
//! closest-point-on-triangle region tests follow Ericson,
//! *Real-Time Collision Detection* (2005), §5.1.5; the AABB tree is
//! the standard median-split static BVH also used by `broadphase`.
//! No engine source was consulted.
//!
//! Conventions and honest limits:
//!
//! - A mesh is a **static collider** in world space: it has no mass,
//!   no inertia, and never moves. Dynamic-vs-mesh contact in the
//!   evolution is the `colliders` persistent-manifold
//!   contact-point solve (coupled normal + Coulomb friction
//!   impulses with torque, warm-started by feature identity).
//! - Winding defines the outside: a triangle's outward normal is
//!   `(b - a) × (c - a)` normalised. The signed distance of a point
//!   is the distance to the closest triangle, signed by which side
//!   of that triangle's plane the point lies on. For a closed,
//!   consistently wound mesh this is the true inside/outside sign
//!   near the surface; deep inside a non-convex mesh the closest
//!   face still gives the shortest exit direction, which is what a
//!   push-out needs. An inconsistently wound mesh gives
//!   inconsistent signs — validation refuses degenerate triangles
//!   but cannot check global winding, so that stays the author's
//!   responsibility, stated here rather than guessed at.
//! - Degenerate triangles (zero area: repeated or collinear
//!   vertices) are refused by name at construction. A CAD export
//!   with a sliver triangle of tiny but non-zero area is admitted;
//!   its closest-point query is still exact.
//! - Deterministic: median splits break ties by triangle index,
//!   closest-point ties keep the lower triangle index, no hash
//!   iteration. The BVH query is exact branch-and-bound (a node is
//!   pruned only when its AABB distance exceeds the best triangle
//!   distance found), so it returns the brute-force answer; the
//!   randomized gate in this module measures that agreement.

use glam::DVec3;

use blackbird_core::scene::MAX_RIGID_POSITION_M;

use crate::error::RigidError;
use crate::geometry::Aabb;

/// Triangle budget for one static mesh collider. Each triangle is
/// tested by the clamp pass for every dynamic body it can touch;
/// the BVH keeps that near-logarithmic, but construction and the
/// brute-force reference are linear, so the count is capped by
/// name like bodies and joints.
pub const MAX_MESH_TRIANGLES: usize = 262_144;
/// Vertex budget for one static mesh collider.
pub const MAX_MESH_VERTICES: usize = 1_000_000;
/// Static mesh colliders per scene.
pub const MAX_STATIC_MESHES: usize = 64;

/// BVH leaf size and depth cap, matching `broadphase` (R4).
const BVH_LEAF_SIZE: usize = 4;
const BVH_MAX_DEPTH: usize = 24;

/// Closest point on a triangle to `point`, with the triangle's unit
/// outward normal. Ericson's region tests: the point is classified
/// into one of seven Voronoi regions (face, three edges, three
/// vertices) by dot-product signs.
pub fn closest_point_triangle(point: DVec3, a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = point - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = point - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = point - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    // Face region: barycentric projection onto the triangle plane.
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Unit outward normal of a triangle by winding, or `None` for a
/// degenerate (zero-area) triangle.
pub fn triangle_normal(a: DVec3, b: DVec3, c: DVec3) -> Option<DVec3> {
    let cross = (b - a).cross(c - a);
    let len_sq = cross.length_squared();
    if len_sq > 0.0 && len_sq.is_finite() {
        Some(cross / len_sq.sqrt())
    } else {
        None
    }
}

/// One closest-point answer against a mesh: the closest surface
/// point, the signed distance (positive outside per winding), the
/// outward normal at the closest point (pointing from the surface
/// toward the query point's side; for a point exactly on the
/// surface, the triangle's winding normal), and the triangle index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshClosest {
    pub point_m: DVec3,
    pub signed_distance_m: f64,
    pub normal: DVec3,
    pub triangle: usize,
}

/// A sphere-vs-mesh contact: penetration depth and the push-out
/// normal (from the mesh surface toward the sphere centre).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshContact {
    pub point_m: DVec3,
    pub normal: DVec3,
    pub penetration_m: f64,
    pub triangle: usize,
}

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

/// A static triangle-mesh collider in world space, with an exact
/// AABB-tree closest-point query.
#[derive(Debug, Clone)]
pub struct TriangleMesh {
    pub name: String,
    vertices_m: Vec<DVec3>,
    triangles: Vec<[u32; 3]>,
    /// Triangle indices in BVH leaf order.
    order: Vec<usize>,
    nodes: Vec<BvhNode>,
    bounds: Aabb,
}

impl TriangleMesh {
    /// Builds a mesh collider, refusing by name: an empty name,
    /// vertex/triangle counts over budget or zero, non-finite
    /// vertices, out-of-range indices, and degenerate triangles.
    pub fn new(
        name: &str,
        vertices_m: Vec<[f64; 3]>,
        triangles: Vec<[u32; 3]>,
    ) -> Result<Self, RigidError> {
        let bad = |detail: String| RigidError::BadMesh {
            name: name.to_string(),
            detail,
        };
        if name.trim().is_empty() {
            return Err(RigidError::BadMesh {
                name: name.to_string(),
                detail: "mesh name is empty: meshes are reported by name".into(),
            });
        }
        if vertices_m.is_empty() || vertices_m.len() > MAX_MESH_VERTICES {
            return Err(bad(format!(
                "{} vertices is outside 1..={MAX_MESH_VERTICES}",
                vertices_m.len()
            )));
        }
        if triangles.is_empty() || triangles.len() > MAX_MESH_TRIANGLES {
            return Err(bad(format!(
                "{} triangles is outside 1..={MAX_MESH_TRIANGLES}",
                triangles.len()
            )));
        }
        let mut vertices = Vec::with_capacity(vertices_m.len());
        for (index, v) in vertices_m.iter().enumerate() {
            let p = DVec3::from_array(*v);
            if !p.is_finite() || p.abs().max_element() > MAX_RIGID_POSITION_M {
                return Err(bad(format!(
                    "vertex {index} {v:?} is not finite or is past \
                     {MAX_RIGID_POSITION_M} m (world-coordinate cap, adversarial \
                     cycle 7: past it the closest-point arithmetic NaNs)"
                )));
            }
            vertices.push(p);
        }
        for (index, tri) in triangles.iter().enumerate() {
            for &vertex in tri {
                if vertex as usize >= vertices.len() {
                    return Err(bad(format!(
                        "triangle {index} names vertex {vertex}, but the mesh has {} vertices",
                        vertices.len()
                    )));
                }
            }
            let (a, b, c) = (
                vertices[tri[0] as usize],
                vertices[tri[1] as usize],
                vertices[tri[2] as usize],
            );
            if triangle_normal(a, b, c).is_none() {
                return Err(bad(format!(
                    "triangle {index} {tri:?} is degenerate (zero area: repeated or \
                     collinear vertices); remove it or fix the export"
                )));
            }
        }
        let bounds = vertices
            .iter()
            .fold(Aabb::from_point(vertices[0]), |acc, &p| {
                acc.union(&Aabb::from_point(p))
            });
        let centroids: Vec<DVec3> = triangles
            .iter()
            .map(|tri| {
                (vertices[tri[0] as usize] + vertices[tri[1] as usize] + vertices[tri[2] as usize])
                    / 3.0
            })
            .collect();
        let mut order: Vec<usize> = (0..triangles.len()).collect();
        let mut builder = BvhBuilder {
            vertices: &vertices,
            triangles: &triangles,
            centroids: &centroids,
            nodes: Vec::new(),
        };
        builder.build(&mut order, 0, triangles.len(), 0);
        let nodes = builder.nodes;
        Ok(Self {
            name: name.to_string(),
            vertices_m: vertices,
            triangles,
            order,
            nodes,
            bounds,
        })
    }

    /// World-space vertices [m], in declaration order (R9 scene
    /// fingerprint; UI display triangulation).
    pub fn vertices_m(&self) -> Vec<[f64; 3]> {
        self.vertices_m.iter().map(|v| v.to_array()).collect()
    }

    /// Triangle vertex-index triples, in declaration order.
    pub fn triangles(&self) -> &[[u32; 3]] {
        &self.triangles
    }

    /// Unit winding normal of one triangle (the stated outside
    /// convention), for contact plausibility checks that need the
    /// face plane, not the closest-point direction.
    pub fn triangle_face_normal(&self, triangle: usize) -> Option<DVec3> {
        let (a, b, c) = self.triangle_vertices(triangle);
        triangle_normal(a, b, c)
    }

    pub fn vertex_count(&self) -> usize {
        self.vertices_m.len()
    }

    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// World-space bounds of the mesh.
    pub fn bounds(&self) -> Aabb {
        self.bounds
    }

    fn triangle_vertices(&self, triangle: usize) -> (DVec3, DVec3, DVec3) {
        let tri = self.triangles[triangle];
        (
            self.vertices_m[tri[0] as usize],
            self.vertices_m[tri[1] as usize],
            self.vertices_m[tri[2] as usize],
        )
    }

    fn closest_on(&self, point: DVec3, triangle: usize) -> MeshClosest {
        let (a, b, c) = self.triangle_vertices(triangle);
        let closest = closest_point_triangle(point, a, b, c);
        let delta = point - closest;
        let distance = delta.length();
        let face_normal = triangle_normal(a, b, c).expect("validated non-degenerate");
        // Sign by winding: which side of the closest triangle's
        // plane the point lies on. On the plane itself the signed
        // distance is the unsigned distance (zero only if the point
        // is also over the triangle).
        let side = face_normal.dot(delta);
        let signed = if side < 0.0 { -distance } else { distance };
        let normal = if distance > 1e-12 {
            // Push-out direction: from the surface toward the point,
            // flipped when the point is inside so it still points
            // out of the solid.
            if side < 0.0 {
                -delta / distance
            } else {
                delta / distance
            }
        } else {
            // On the surface (within rounding): delta is rounding
            // noise, often tangential — a box corner resting on a
            // mesh quad measured a horizontal "normal" from a
            // 6e-16 m delta. The winding normal is the stated
            // convention for a point on the surface.
            face_normal
        };
        MeshClosest {
            point_m: closest,
            signed_distance_m: signed,
            normal,
            triangle,
        }
    }

    /// Closest point on the mesh to `point` (exact BVH
    /// branch-and-bound; same answer as [`Self::closest_brute_force`]).
    pub fn closest(&self, point: DVec3) -> MeshClosest {
        let mut best: Option<MeshClosest> = None;
        // Explicit stack, nearer child first so the bound tightens
        // early; order does not affect the answer, only the work.
        let mut stack: Vec<usize> = vec![0];
        while let Some(node_index) = stack.pop() {
            let node = &self.nodes[node_index];
            if let Some(best) = &best {
                if aabb_distance_squared(point, &node.aabb)
                    > best.signed_distance_m * best.signed_distance_m
                {
                    continue;
                }
            }
            match node.kind {
                BvhNodeKind::Leaf { start, count } => {
                    for &triangle in &self.order[start..start + count] {
                        let candidate = self.closest_on(point, triangle);
                        if is_better(&candidate, best.as_ref()) {
                            best = Some(candidate);
                        }
                    }
                }
                BvhNodeKind::Inner { left, right } => {
                    let dl = aabb_distance_squared(point, &self.nodes[left].aabb);
                    let dr = aabb_distance_squared(point, &self.nodes[right].aabb);
                    if dl <= dr {
                        stack.push(right);
                        stack.push(left);
                    } else {
                        stack.push(left);
                        stack.push(right);
                    }
                }
            }
        }
        best.expect("a mesh has at least one triangle")
    }

    /// Closest point by testing every triangle: the gated reference
    /// the BVH query is measured against.
    pub fn closest_brute_force(&self, point: DVec3) -> MeshClosest {
        let mut best: Option<MeshClosest> = None;
        for triangle in 0..self.triangles.len() {
            let candidate = self.closest_on(point, triangle);
            if is_better(&candidate, best.as_ref()) {
                best = Some(candidate);
            }
        }
        best.expect("a mesh has at least one triangle")
    }

    /// Triangles whose AABB intersects `bounds`, in triangle-index
    /// order (cycle 9 box/capsule CCD candidate set: every triangle
    /// that can be within the stated separation of a body whose
    /// AABB, expanded by that separation, is `bounds`). BVH-pruned;
    /// a node is skipped only when its AABB is disjoint from
    /// `bounds`, so the set is exact, not a heuristic.
    pub(crate) fn triangles_in_aabb(&self, bounds: &Aabb) -> Vec<[DVec3; 3]> {
        let overlaps = |aabb: &Aabb| {
            aabb.min.x <= bounds.max.x
                && aabb.max.x >= bounds.min.x
                && aabb.min.y <= bounds.max.y
                && aabb.max.y >= bounds.min.y
                && aabb.min.z <= bounds.max.z
                && aabb.max.z >= bounds.min.z
        };
        let mut indices: Vec<usize> = Vec::new();
        let mut stack: Vec<usize> = vec![0];
        while let Some(node_index) = stack.pop() {
            let node = &self.nodes[node_index];
            if !overlaps(&node.aabb) {
                continue;
            }
            match node.kind {
                BvhNodeKind::Leaf { start, count } => {
                    indices.extend_from_slice(&self.order[start..start + count]);
                }
                BvhNodeKind::Inner { left, right } => {
                    stack.push(right);
                    stack.push(left);
                }
            }
        }
        indices.sort_unstable();
        indices
            .into_iter()
            .map(|triangle| {
                let (a, b, c) = self.triangle_vertices(triangle);
                [a, b, c]
            })
            .collect()
    }

    /// Vertices of the triangles whose AABB intersects `bounds`,
    /// with duplicates where triangles share a vertex (the
    /// caller's deepest-per-face reduction is idempotent, and
    /// deduplicating 24k indices per contact generation measured
    /// ~7x the rest of a dense-mesh resting step) (cycle 10
    /// vertex-in-face
    /// contact query: a mesh vertex inside a box face or within a
    /// capsule radius of its core segment, which corner/probe
    /// sampling misses). At most `max_triangles` candidate
    /// triangles are scanned — the first ones the BVH traversal
    /// reaches, so the subset is deterministic for a given mesh —
    /// bounding the scan on a dense mesh under a large body; past
    /// the cap a vertex contact can be missed, the labelled
    /// residual of the bounded scan (see `colliders`).
    pub(crate) fn vertices_in_aabb(&self, bounds: &Aabb, max_triangles: usize) -> Vec<DVec3> {
        let overlaps = |aabb: &Aabb| {
            aabb.min.x <= bounds.max.x
                && aabb.max.x >= bounds.min.x
                && aabb.min.y <= bounds.max.y
                && aabb.max.y >= bounds.min.y
                && aabb.min.z <= bounds.max.z
                && aabb.max.z >= bounds.min.z
        };
        if !overlaps(&self.bounds) {
            return Vec::new();
        }
        let mut triangles: Vec<usize> = Vec::new();
        let mut stack: Vec<usize> = vec![0];
        while let Some(node_index) = stack.pop() {
            if triangles.len() >= max_triangles {
                break;
            }
            let node = &self.nodes[node_index];
            if !overlaps(&node.aabb) {
                continue;
            }
            match node.kind {
                BvhNodeKind::Leaf { start, count } => {
                    for &triangle in &self.order[start..start + count] {
                        if triangles.len() >= max_triangles {
                            break;
                        }
                        triangles.push(triangle);
                    }
                }
                BvhNodeKind::Inner { left, right } => {
                    stack.push(right);
                    stack.push(left);
                }
            }
        }
        let mut vertices: Vec<DVec3> = Vec::with_capacity(triangles.len() * 3);
        for triangle in triangles {
            for &vertex in &self.triangles[triangle] {
                vertices.push(self.vertices_m[vertex as usize]);
            }
        }
        vertices
    }

    /// Sphere contact against the mesh: `Some` when the sphere
    /// centre's signed distance is below the radius. The normal
    /// points from the surface toward the centre (the push-out
    /// direction); penetration is `radius - signed_distance`.
    pub fn sphere_contact(&self, centre_m: DVec3, radius_m: f64) -> Option<MeshContact> {
        let closest = self.closest(centre_m);
        if closest.signed_distance_m < radius_m {
            Some(MeshContact {
                point_m: closest.point_m,
                normal: closest.normal,
                penetration_m: radius_m - closest.signed_distance_m,
                triangle: closest.triangle,
            })
        } else {
            None
        }
    }
}

/// Tie-breaking shared by both queries: strictly closer wins; an
/// exact distance tie keeps the lower triangle index, so BVH and
/// brute force return the same triangle, not merely the same
/// distance.
fn is_better(candidate: &MeshClosest, best: Option<&MeshClosest>) -> bool {
    match best {
        None => true,
        Some(best) => {
            let cand_sq = candidate.signed_distance_m * candidate.signed_distance_m;
            let best_sq = best.signed_distance_m * best.signed_distance_m;
            cand_sq < best_sq || (cand_sq == best_sq && candidate.triangle < best.triangle)
        }
    }
}

fn aabb_distance_squared(point: DVec3, aabb: &Aabb) -> f64 {
    let clamped = point.clamp(aabb.min, aabb.max);
    (point - clamped).length_squared()
}

/// Recursive median-split BVH builder over `order[start..end]`.
/// Deterministic: the split axis is the largest centroid extent
/// (ties to the lowest axis), the median partition sorts by
/// (centroid, triangle index).
struct BvhBuilder<'a> {
    vertices: &'a [DVec3],
    triangles: &'a [[u32; 3]],
    centroids: &'a [DVec3],
    nodes: Vec<BvhNode>,
}

impl BvhBuilder<'_> {
    fn build(&mut self, order: &mut [usize], start: usize, end: usize, depth: usize) -> usize {
        let mut aabb: Option<Aabb> = None;
        let mut centroid_bounds: Option<Aabb> = None;
        for &triangle in &order[start..end] {
            for &vertex in &self.triangles[triangle] {
                let p = self.vertices[vertex as usize];
                aabb = Some(match aabb {
                    None => Aabb::from_point(p),
                    Some(acc) => acc.union(&Aabb::from_point(p)),
                });
            }
            let c = self.centroids[triangle];
            centroid_bounds = Some(match centroid_bounds {
                None => Aabb::from_point(c),
                Some(acc) => acc.union(&Aabb::from_point(c)),
            });
        }
        let aabb = aabb.expect("non-empty range");
        let count = end - start;
        let node_index = self.nodes.len();
        self.nodes.push(BvhNode {
            aabb,
            kind: BvhNodeKind::Leaf { start, count },
        });
        if count <= BVH_LEAF_SIZE || depth >= BVH_MAX_DEPTH {
            return node_index;
        }
        let extent = centroid_bounds.expect("non-empty range").size();
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        if extent[axis] <= 0.0 {
            return node_index;
        }
        let centroids = self.centroids;
        order[start..end].sort_by(|&a, &b| {
            centroids[a][axis]
                .total_cmp(&centroids[b][axis])
                .then(a.cmp(&b))
        });
        let mid = start + count / 2;
        let left = self.build(order, start, mid, depth + 1);
        let right = self.build(order, mid, end, depth + 1);
        self.nodes[node_index].kind = BvhNodeKind::Inner { left, right };
        node_index
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic LCG so the randomized gate needs no rand crate
    /// and reproduces bit-identically.
    struct Lcg(u64);
    impl Lcg {
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_f64()
        }
    }

    fn ground_quad() -> TriangleMesh {
        // Two triangles, wound so the outward normal is +Y.
        TriangleMesh::new(
            "ground",
            vec![
                [-5.0, 0.0, -5.0],
                [5.0, 0.0, -5.0],
                [5.0, 0.0, 5.0],
                [-5.0, 0.0, 5.0],
            ],
            vec![[0, 2, 1], [0, 3, 2]],
        )
        .expect("ground quad")
    }

    #[test]
    fn closest_point_regions_face_edge_vertex() {
        let (a, b, c) = (
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(2.0, 0.0, 0.0),
            DVec3::new(0.0, 0.0, 2.0),
        );
        // Face region.
        assert_eq!(
            closest_point_triangle(DVec3::new(0.5, 1.0, 0.5), a, b, c),
            DVec3::new(0.5, 0.0, 0.5)
        );
        // Edge AB region.
        assert_eq!(
            closest_point_triangle(DVec3::new(1.0, 0.5, -1.0), a, b, c),
            DVec3::new(1.0, 0.0, 0.0)
        );
        // Vertex B region.
        assert_eq!(
            closest_point_triangle(DVec3::new(3.0, 1.0, -1.0), a, b, c),
            b
        );
        // Hypotenuse edge region: midpoint of BC is (1,0,1).
        let p = closest_point_triangle(DVec3::new(2.0, 0.0, 2.0), a, b, c);
        assert!((p - DVec3::new(1.0, 0.0, 1.0)).length() < 1e-12, "{p}");
    }

    #[test]
    fn sphere_contact_known_cases() {
        let mesh = ground_quad();
        // Sphere centre 0.3 above the quad, radius 0.5: penetration
        // 0.2, normal +Y.
        let contact = mesh
            .sphere_contact(DVec3::new(1.0, 0.3, -2.0), 0.5)
            .expect("contact");
        assert!((contact.penetration_m - 0.2).abs() < 1e-12);
        assert!((contact.normal - DVec3::Y).length() < 1e-12);
        // Separated: no contact. Below the surface (inside per
        // winding): signed distance negative, push-out still +Y.
        assert!(mesh
            .sphere_contact(DVec3::new(0.0, 1.0, 0.0), 0.5)
            .is_none());
        let below = mesh.closest(DVec3::new(0.0, -0.25, 0.0));
        assert!((below.signed_distance_m + 0.25).abs() < 1e-12);
        assert!((below.normal - DVec3::Y).length() < 1e-12);
        // Past the quad edge: closest point is the edge, distance
        // measured to it.
        let edge = mesh.closest(DVec3::new(8.0, 0.0, 0.0));
        assert!((edge.signed_distance_m - 3.0).abs() < 1e-12);
        assert!((edge.point_m - DVec3::new(5.0, 0.0, 0.0)).length() < 1e-12);
    }

    #[test]
    fn invalid_meshes_are_refused_by_name() {
        for (vertices, triangles) in [
            (vec![], vec![[0, 1, 2]]),
            (vec![[0.0, 0.0, 0.0]], vec![]),
            (
                vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, f64::NAN]],
                vec![[0, 1, 2]],
            ),
            (
                vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                vec![[0, 1, 3]],
            ),
            // Collinear: degenerate.
            (
                vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                vec![[0, 1, 2]],
            ),
            // Adversarial cycle 7: finite vertex past the
            // world-coordinate cap (NaN'd the clamp at run).
            (
                vec![[1e308, 0.0, 0.0], [1e308, 1.0, 0.0], [1e308, 0.0, 1.0]],
                vec![[0, 1, 2]],
            ),
            // Repeated vertex: degenerate.
            (
                vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                vec![[0, 1, 1]],
            ),
        ] {
            let err = TriangleMesh::new("bad_mesh", vertices, triangles)
                .expect_err("invalid mesh must be refused");
            assert!(matches!(err, RigidError::BadMesh { .. }), "{err}");
            assert!(err.to_string().contains("bad_mesh"), "{err}");
        }
        assert!(TriangleMesh::new(
            "  ",
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            vec![[0, 1, 2]],
        )
        .is_err());
    }

    /// R8 gate (band stated before measuring): on a randomized
    /// triangle soup, the BVH closest-point query agrees with the
    /// brute-force reference — penetration difference <= 1e-9 m and,
    /// where penetration exceeds 1e-6 m, normal dot >= 1 - 1e-9.
    /// Contact / no-contact must agree except within 1e-9 m of the
    /// boundary. The BVH is exact branch-and-bound, so the expected
    /// measured agreement is bit-identical; the band is the
    /// contract, not a fit.
    #[test]
    fn bvh_closest_agrees_with_brute_force_randomized() {
        let mut rng = Lcg(0x5eed_1234);
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for _ in 0..400 {
            let base = DVec3::new(
                rng.range(-5.0, 5.0),
                rng.range(-2.0, 2.0),
                rng.range(-5.0, 5.0),
            );
            let start = vertices.len() as u32;
            for _ in 0..3 {
                let p = base
                    + DVec3::new(
                        rng.range(-1.0, 1.0),
                        rng.range(-1.0, 1.0),
                        rng.range(-1.0, 1.0),
                    );
                vertices.push(p.to_array());
            }
            triangles.push([start, start + 1, start + 2]);
        }
        // Random soup may contain a degenerate triangle by chance;
        // filter through the same normal test construction applies.
        triangles.retain(|tri| {
            let (a, b, c) = (
                DVec3::from_array(vertices[tri[0] as usize]),
                DVec3::from_array(vertices[tri[1] as usize]),
                DVec3::from_array(vertices[tri[2] as usize]),
            );
            triangle_normal(a, b, c).is_some()
        });
        let mesh = TriangleMesh::new("soup", vertices, triangles).expect("soup mesh");
        let radius = 0.4;
        let mut contacts = 0usize;
        for _ in 0..2000 {
            let centre = DVec3::new(
                rng.range(-6.0, 6.0),
                rng.range(-3.0, 3.0),
                rng.range(-6.0, 6.0),
            );
            let fast = mesh.closest(centre);
            let reference = mesh.closest_brute_force(centre);
            let pen_fast = radius - fast.signed_distance_m;
            let pen_ref = radius - reference.signed_distance_m;
            assert!(
                (pen_fast - pen_ref).abs() <= 1e-9,
                "penetration {pen_fast} vs brute {pen_ref} at {centre}"
            );
            if pen_ref > 1e-6 {
                contacts += 1;
                assert!(
                    fast.normal.dot(reference.normal) >= 1.0 - 1e-9,
                    "normal {} vs brute {} at {centre}",
                    fast.normal,
                    reference.normal
                );
            }
            if pen_ref.abs() > 1e-9 {
                assert_eq!(
                    pen_fast > 0.0,
                    pen_ref > 0.0,
                    "contact agreement at {centre}"
                );
            }
        }
        assert!(
            contacts > 100,
            "gate must exercise contacts, got {contacts}"
        );
    }
}
