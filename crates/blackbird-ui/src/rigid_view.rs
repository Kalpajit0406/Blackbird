//! Rigid-body display geometry (step R9): triangulates a
//! `blackbird-rigid` scene's bodies, terrain, and static meshes
//! into the `(positions, triangles, scalars)` shape
//! `mesh_field::build_triangle_mesh_snapshot` draws, and builds
//! the labelled built-in demo rigid scene the live panel opens
//! when the loaded scene carries no rigid solver block.
//!
//! Display only: no simulation logic lives here. Stepping is
//! `blackbird_rigid::LiveStepper`; this module reads body poses
//! and shapes and emits triangles. The scalar is each body's
//! speed |v| [m/s]; static collider surfaces (plane quad,
//! terrain, meshes) carry -1 so a resting body (speed 0) does
//! not vanish into the ground colour — the label states it.
//! Never an aero coefficient.

use blackbird_core::scene::{
    RigidBodySpec, RigidJointKindSpec, RigidJointSpec, RigidMeshSpec, RigidParams, RigidShapeSpec,
    RigidTerrainSpec, SolverChoice,
};
use blackbird_core::CaseScene;
use blackbird_rigid::{BodyState, RigidScene, RigidShape};
use glam::{DQuat, DVec3};

/// Triangulated rigid scene for `build_triangle_mesh_snapshot`:
/// positions [m], triangle index triples, one speed scalar per
/// position [m/s], and the colour-bar label.
pub struct RigidDisplayMesh {
    pub positions: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
    pub scalars: Vec<f64>,
    pub label: String,
}

/// Scalar for static collider surfaces: below any real speed so
/// resting bodies stay visible against the ground. Labelled.
pub const STATIC_COLLIDER_SCALAR: f64 = -1.0;

struct Builder {
    positions: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    scalars: Vec<f64>,
}

impl Builder {
    fn vertex(&mut self, point: DVec3, scalar: f64) -> usize {
        self.positions.push(point.to_array());
        self.scalars.push(scalar);
        self.positions.len() - 1
    }

    fn tri(&mut self, a: usize, b: usize, c: usize) {
        self.triangles.push([a, b, c]);
    }

    fn quad(&mut self, corners: [DVec3; 4], scalar: f64) {
        let ids: Vec<usize> = corners.iter().map(|p| self.vertex(*p, scalar)).collect();
        self.tri(ids[0], ids[1], ids[2]);
        self.tri(ids[0], ids[2], ids[3]);
    }
}

/// Sphere/capsule rings: `rings` latitude bands from pole to
/// pole, `segments` around. For a capsule the ring centres slide
/// along the body Y axis between the cap centres.
fn push_lat_long(
    builder: &mut Builder,
    centre: DVec3,
    rotation: DQuat,
    radius: f64,
    half_height: f64,
    scalar: f64,
) {
    const RINGS: usize = 10;
    const SEGMENTS: usize = 16;
    let mut grid: Vec<Vec<usize>> = Vec::new();
    for ring in 0..=RINGS {
        let phi = std::f64::consts::PI * ring as f64 / RINGS as f64;
        let y = radius * phi.cos();
        let ring_radius = radius * phi.sin();
        // Cap centre offset: top hemisphere rides at +half_height,
        // bottom at -half_height, equator band stretches between.
        let y_offset = if phi < std::f64::consts::FRAC_PI_2 {
            half_height
        } else {
            -half_height
        };
        let mut row = Vec::new();
        for segment in 0..SEGMENTS {
            let theta = 2.0 * std::f64::consts::PI * segment as f64 / SEGMENTS as f64;
            let local = DVec3::new(
                ring_radius * theta.cos(),
                y + y_offset,
                ring_radius * theta.sin(),
            );
            row.push(builder.vertex(centre + rotation * local, scalar));
        }
        grid.push(row);
    }
    for ring in 0..RINGS {
        for segment in 0..SEGMENTS {
            let next = (segment + 1) % SEGMENTS;
            let (a, b) = (grid[ring][segment], grid[ring][next]);
            let (c, d) = (grid[ring + 1][next], grid[ring + 1][segment]);
            builder.tri(a, d, c);
            builder.tri(a, c, b);
        }
    }
}

fn push_box(
    builder: &mut Builder,
    centre: DVec3,
    rotation: DQuat,
    half_extents: [f64; 3],
    scalar: f64,
) {
    let [hx, hy, hz] = half_extents;
    let corners: Vec<DVec3> = [
        [-hx, -hy, -hz],
        [hx, -hy, -hz],
        [hx, hy, -hz],
        [-hx, hy, -hz],
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [hx, hy, hz],
        [-hx, hy, hz],
    ]
    .iter()
    .map(|c| centre + rotation * DVec3::from_array(*c))
    .collect();
    // Outward-wound faces (front +z, back -z, right +x, left -x,
    // top +y, bottom -y).
    for face in [
        [4, 5, 6, 7],
        [1, 0, 3, 2],
        [5, 1, 2, 6],
        [0, 4, 7, 3],
        [7, 6, 2, 3],
        [0, 1, 5, 4],
    ] {
        builder.quad(
            [
                corners[face[0]],
                corners[face[1]],
                corners[face[2]],
                corners[face[3]],
            ],
            scalar,
        );
    }
}

/// Triangulates every body (box/sphere/capsule/plane quad sized
/// to the scene), the terrain grid, and the static meshes.
/// Plane bodies are infinite half-spaces; the drawn quad is a
/// display window on the surface, sized from the bounded bodies
/// (labelled in the panel text, not a physical extent).
pub fn rigid_display_mesh(scene: &RigidScene) -> RigidDisplayMesh {
    // Bounded-body bounds, for the plane quad size: the quad is a
    // display window around the bodies, not a ground sheet that
    // swallows the viewport (measured in the first screenshot).
    let mut bounds_min = DVec3::splat(f64::INFINITY);
    let mut bounds_max = DVec3::splat(f64::NEG_INFINITY);
    for body in &scene.bodies {
        if !matches!(body.shape, RigidShape::Plane { .. }) {
            bounds_min = bounds_min.min(body.position_m);
            bounds_max = bounds_max.max(body.position_m);
        }
    }
    let (bounds_centre, extent) = if bounds_min.x.is_finite() {
        (
            0.5 * (bounds_min + bounds_max),
            (0.5 * (bounds_max - bounds_min)).length() + 1.0,
        )
    } else {
        (DVec3::ZERO, 2.0)
    };
    let mut builder = Builder {
        positions: Vec::new(),
        triangles: Vec::new(),
        scalars: Vec::new(),
    };
    for body in &scene.bodies {
        let speed = if body.state == BodyState::Dynamic {
            body.velocity_m_s.length()
        } else {
            0.0
        };
        match body.shape {
            RigidShape::Sphere { radius_m, .. } => {
                push_lat_long(
                    &mut builder,
                    body.position_m,
                    body.rotation,
                    radius_m,
                    0.0,
                    speed,
                );
            }
            RigidShape::Capsule {
                radius_m,
                half_height_m,
            } => {
                push_lat_long(
                    &mut builder,
                    body.position_m,
                    body.rotation,
                    radius_m,
                    half_height_m,
                    speed,
                );
            }
            RigidShape::Box { half_extents_m, .. } => {
                push_box(
                    &mut builder,
                    body.position_m,
                    body.rotation,
                    half_extents_m,
                    speed,
                );
            }
            RigidShape::Plane { normal, offset_m } => {
                let n = DVec3::from_array(normal);
                let n = if n.length_squared() > 0.0 {
                    n.normalize()
                } else {
                    DVec3::Y
                };
                // Surface point in world: body origin plus the
                // rotated body-space surface point n*offset.
                let surface_point = body.position_m + body.rotation * (n * offset_m);
                let world_n = body.rotation * n;
                // Window centred under the bounded bodies.
                let centre = bounds_centre
                    - world_n * world_n.dot(bounds_centre - surface_point);
                let helper = if world_n.y.abs() < 0.9 {
                    DVec3::Y
                } else {
                    DVec3::X
                };
                let axis_u = world_n.cross(helper).normalize();
                let axis_v = world_n.cross(axis_u).normalize();
                let half = extent;
                builder.quad(
                    [
                        centre - axis_u * half - axis_v * half,
                        centre + axis_u * half - axis_v * half,
                        centre + axis_u * half + axis_v * half,
                        centre - axis_u * half + axis_v * half,
                    ],
                    STATIC_COLLIDER_SCALAR,
                );
            }
        }
    }
    if let Some(terrain) = &scene.terrain {
        let mut grid: Vec<Vec<usize>> = Vec::new();
        for row in 0..terrain.rows {
            let mut ids = Vec::new();
            for col in 0..terrain.cols {
                let x = terrain.origin_xz_m[0] + col as f64 * terrain.spacing_xz_m[0];
                let z = terrain.origin_xz_m[1] + row as f64 * terrain.spacing_xz_m[1];
                let y = terrain.heights_m[row * terrain.cols + col];
                ids.push(builder.vertex(DVec3::new(x, y, z), STATIC_COLLIDER_SCALAR));
            }
            grid.push(ids);
        }
        for row in 0..terrain.rows.saturating_sub(1) {
            for col in 0..terrain.cols.saturating_sub(1) {
                let (a, b) = (grid[row][col], grid[row][col + 1]);
                let (c, d) = (grid[row + 1][col + 1], grid[row + 1][col]);
                builder.tri(a, d, c);
                builder.tri(a, c, b);
            }
        }
    }
    for mesh in &scene.static_meshes {
        let base = builder.positions.len();
        for vertex in mesh.vertices_m() {
            builder.vertex(DVec3::from_array(vertex), STATIC_COLLIDER_SCALAR);
        }
        for triangle in mesh.triangles() {
            builder.tri(
                base + triangle[0] as usize,
                base + triangle[1] as usize,
                base + triangle[2] as usize,
            );
        }
    }
    RigidDisplayMesh {
        positions: builder.positions,
        triangles: builder.triangles,
        scalars: builder.scalars,
        label: "rigid body speed |v| [m/s] (static colliders -1, not a speed)".to_string(),
    }
}

/// The rigid params of a loaded case scene, when its solver block
/// is the rigid solver.
pub fn rigid_params_from_scene(scene: &CaseScene) -> Option<RigidParams> {
    match &scene.solver {
        SolverChoice::Rigid { rigid } => Some(rigid.clone()),
        _ => None,
    }
}

fn joint_spec(name: &str, kind: RigidJointKindSpec, a: &str, b: &str) -> RigidJointSpec {
    RigidJointSpec {
        name: name.to_string(),
        kind,
        body_a: a.to_string(),
        body_b: b.to_string(),
        anchor_a_m: [0.0; 3],
        anchor_b_m: [0.0; 3],
        axis_a: None,
        axis_b: None,
        angle_limits_rad: None,
        drive_target_angle_rad: None,
        drive_compliance_rad_per_nm: None,
        rest_length_m: None,
        length_limits_m: None,
        compliance_m_per_n: 0.0,
        angular_compliance_rad_per_nm: 0.0,
        break_force_n: None,
        break_torque_nm: None,
        slide_limits_m: None,
        slide_drive_target_m: None,
        slide_drive_compliance_m_per_n: None,
        linear_limits_m: None,
        angular_limits_rad: None,
        linear_drive_target_m: None,
        linear_drive_compliance_m_per_n: None,
        angular_drive_target_rad: None,
        angular_drive_compliance_rad_per_nm: None,
        friction_force_n: None,
        friction_torque_nm: None,
        plastic_yield_force_n: None,
        plastic_yield_torque_nm: None,
    }
}

/// Built-in demo rigid scene (labelled as such wherever shown):
/// a three-crate stack and a sliding crate on a ground plane
/// over flat terrain (a stack on terrain alone topples within
/// ~4 s — collider/manifold coupling limit, measured cycle 8;
/// the plane carries the stack, the terrain is drawn and still
/// contacts), a hinge pendulum, and a sphere on a mesh deck.
/// Used only when the loaded scene has no rigid solver block, so
/// the live panel always has real bodies to display.
pub fn demo_rigid_params() -> RigidParams {
    let body = |name: &str,
                mass_kg: f64,
                position_m: [f64; 3],
                velocity_m_s: [f64; 3],
                is_static: bool,
                shape: RigidShapeSpec| RigidBodySpec {
        name: name.to_string(),
        mass_kg,
        position_m,
        velocity_m_s,
        is_static,
        shape,
    };
    let crate_shape = RigidShapeSpec::Box {
        half_extents_m: [0.5, 0.5, 0.5],
    };
    let mut pendulum = joint_spec("pendulum", RigidJointKindSpec::Hinge, "pivot", "bob");
    pendulum.anchor_b_m = [-1.2, 0.8, 0.0];
    pendulum.axis_a = Some([0.0, 0.0, 1.0]);
    RigidParams {
        gravity_m_s2: [0.0, -9.81, 0.0],
        dt_s: 1.0 / 60.0,
        steps: 600,
        bodies: vec![
            body(
                "ground",
                0.0,
                [0.0, 0.0, 0.0],
                [0.0; 3],
                true,
                RigidShapeSpec::Plane {
                    normal: [0.0, 1.0, 0.0],
                    offset_m: 0.0,
                },
            ),
            body(
                "crate_a",
                2.0,
                [-1.5, 0.5, 0.0],
                [0.0; 3],
                false,
                crate_shape,
            ),
            body(
                "crate_b",
                2.0,
                [-1.5, 1.5, 0.0],
                [0.0; 3],
                false,
                crate_shape,
            ),
            body(
                "crate_c",
                2.0,
                [-1.5, 2.5, 0.0],
                [0.0; 3],
                false,
                crate_shape,
            ),
            body(
                "slider",
                2.0,
                [0.5, 0.5, 1.5],
                [1.5, 0.0, 0.0],
                false,
                crate_shape,
            ),
            body(
                "pivot",
                0.0,
                [2.0, 3.2, -1.0],
                [0.0; 3],
                true,
                RigidShapeSpec::Sphere { radius_m: 0.08 },
            ),
            body(
                "bob",
                2.0,
                [3.2, 2.4, -1.0],
                [0.0; 3],
                false,
                RigidShapeSpec::Box {
                    half_extents_m: [0.3, 0.3, 0.3],
                },
            ),
            body(
                "ball",
                1.0,
                [3.5, 0.5, 1.5],
                [0.4, 0.0, 0.0],
                false,
                RigidShapeSpec::Sphere { radius_m: 0.5 },
            ),
        ],
        joints: vec![pendulum],
        ccd_enabled: false,
        terrain: Some(RigidTerrainSpec {
            origin_xz_m: [-5.0, -5.0],
            spacing_xz_m: [1.0, 1.0],
            rows: 11,
            cols: 11,
            heights_m: vec![0.0; 121],
        }),
        static_meshes: vec![RigidMeshSpec {
            name: "deck".to_string(),
            vertices_m: vec![
                [2.5, 0.0, 0.5],
                [4.5, 0.0, 0.5],
                [4.5, 0.0, 2.5],
                [2.5, 0.0, 2.5],
            ],
            triangles: vec![[0, 2, 1], [0, 3, 2]],
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blackbird_rigid::{LiveStepper, RigidSolverSettings};

    #[test]
    fn demo_scene_triangulates_every_body_terrain_and_mesh() {
        let scene = RigidScene::from_params(&demo_rigid_params()).unwrap();
        let mesh = rigid_display_mesh(&scene);
        assert_eq!(mesh.positions.len(), mesh.scalars.len());
        // 4 crates x 12 + bob 12 + ground plane quad 2 +
        // pivot/ball lat-long 10x16x2 each + terrain 10x10x2 + deck 2.
        let expected = 5 * 12 + 2 + 2 * (10 * 16 * 2) + 200 + 2;
        assert_eq!(mesh.triangles.len(), expected);
        for triangle in &mesh.triangles {
            for index in triangle {
                assert!(*index < mesh.positions.len());
            }
        }
        assert!(mesh.label.contains("speed"));
        // Slider starts at 1.5 m/s: its vertices carry that scalar.
        assert!(mesh.scalars.iter().any(|s| (*s - 1.5).abs() < 1e-12));
    }

    #[test]
    fn rotated_box_corner_matches_body_pose() {
        let mut scene = RigidScene::from_params(&demo_rigid_params()).unwrap();
        scene.bodies[1].rotation = DQuat::from_axis_angle(DVec3::Z, std::f64::consts::FRAC_PI_2);
        let mesh = rigid_display_mesh(&scene);
        // crate_a centre (-1.5, 0.5, 0), half 0.5: rotated corners
        // stay at centre +/- (0.5, 0.5, 0.5) combinations.
        let centre = DVec3::new(-1.5, 0.5, 0.0);
        assert!(mesh.positions[4..28].iter().all(|p| {
            let d = DVec3::from_array(*p) - centre;
            (d.x.abs() - 0.5).abs() < 1e-12
                && (d.y.abs() - 0.5).abs() < 1e-12
                && (d.z.abs() - 0.5).abs() < 1e-12
        }));
    }

    #[test]
    fn demo_live_stepper_steps_and_summarizes() {
        let scene = RigidScene::from_params(&demo_rigid_params()).unwrap();
        let mut live =
            LiveStepper::with_default_ring(scene, RigidSolverSettings::default()).unwrap();
        let mut summary = live.summary();
        for _ in 0..120 {
            summary = live.step().unwrap();
        }
        assert_eq!(summary.step_index, 120);
        assert_eq!(summary.bodies.len(), 8);
        assert_eq!(summary.joints.len(), 1);
        assert_eq!(summary.headline_cl, 0.0);
        // Stack settled near its spawn heights, pendulum swung.
        let crate_c = &summary.bodies[3];
        assert!((crate_c.position_m[1] - 2.5).abs() < 0.05, "{crate_c:?}");
        let bob = &summary.bodies[6];
        assert!(bob.position_m[0] < 3.2, "pendulum did not swing: {bob:?}");
    }
}
