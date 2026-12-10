//! Standard-view gizmo helpers for the orbit camera: snap angles and
//! pure 2D projection and picking math for a small orientation overlay.

use crate::camera::OrbitCamera;
use glam::Vec3;
use std::f32::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StandardView {
    Front,
    Back,
    Left,
    Right,
    Top,
    Bottom,
}

impl StandardView {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Front => "+X",
            Self::Back => "-X",
            Self::Left => "-Z",
            Self::Right => "+Z",
            Self::Top => "+Y",
            Self::Bottom => "-Y",
        }
    }
}

pub const GIZMO_SIZE: f32 = 110.0; // square overlay side, pixels
pub const GIZMO_PICK_RADIUS: f32 = 14.0; // pick radius, pixels
pub const GIZMO_AXIS_LEN: f32 = GIZMO_SIZE / 2.0 - 18.0; // 37.0 px

pub fn snap_angles(view: StandardView) -> (f32, f32) {
    match view {
        StandardView::Front => (0.0, 0.0),
        StandardView::Back => (PI, 0.0),
        StandardView::Right => (PI / 2.0, 0.0),
        StandardView::Left => (-PI / 2.0, 0.0),
        StandardView::Top => (0.0, 1.52),
        StandardView::Bottom => (0.0, -1.52),
    }
}

pub fn apply_snap(camera: &mut OrbitCamera, view: StandardView) {
    let (azimuth_rad, elevation_rad) = snap_angles(view);
    camera.azimuth_rad = azimuth_rad;
    camera.elevation_rad = elevation_rad;
}

pub fn project_to_gizmo(camera: &OrbitCamera, direction: Vec3) -> (f32, f32) {
    let m = camera.view_matrix();
    let s = Vec3::new(m.x_axis.x, m.y_axis.x, m.z_axis.x);
    let u = Vec3::new(m.x_axis.y, m.y_axis.y, m.z_axis.y);
    (
        direction.dot(s) * GIZMO_AXIS_LEN,
        -direction.dot(u) * GIZMO_AXIS_LEN,
    )
}

pub fn projected_axis_ends(camera: &OrbitCamera) -> [(Vec3, StandardView); 6] {
    let end = |direction: Vec3| {
        let (x, y) = project_to_gizmo(camera, direction);
        Vec3::new(x, y, 0.0)
    };
    [
        (end(Vec3::X), StandardView::Front),
        (end(-Vec3::X), StandardView::Back),
        (end(Vec3::Y), StandardView::Top),
        (end(-Vec3::Y), StandardView::Bottom),
        (end(Vec3::Z), StandardView::Right),
        (end(-Vec3::Z), StandardView::Left),
    ]
}

pub fn pick_view(
    click: (f32, f32),
    ends: &[(Vec3, StandardView); 6],
    radius: f32,
) -> Option<StandardView> {
    let mut best_distance = f32::INFINITY;
    let mut best_view = None;
    for &(end, view) in ends.iter() {
        let dx = end.x - click.0;
        let dy = end.y - click.1;
        let distance = (dx * dx + dy * dy).sqrt();
        if distance <= radius && distance < best_distance {
            best_distance = distance;
            best_view = Some(view);
        }
    }
    best_view
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_six_snaps_point_eye_along_the_expected_axis() {
        let cases = [
            (StandardView::Front, Vec3::X),
            (StandardView::Back, -Vec3::X),
            (StandardView::Left, -Vec3::Z),
            (StandardView::Right, Vec3::Z),
            (StandardView::Top, Vec3::Y),
            (StandardView::Bottom, -Vec3::Y),
        ];
        for (view, expected) in cases {
            let mut camera = OrbitCamera::default();
            apply_snap(&mut camera, view);
            if matches!(view, StandardView::Top | StandardView::Bottom) {
                let eye = camera.eye();
                let ratio = (eye.y - camera.target.y).abs() / camera.distance;
                assert!(ratio > 0.99, "{view:?} should point mostly along Y");
                if view == StandardView::Top {
                    assert!(eye.y > camera.target.y, "Top should be above target");
                } else {
                    assert!(eye.y < camera.target.y, "Bottom should be below target");
                }
            } else {
                let direction = (camera.eye() - camera.target).normalize_or_zero();
                let error = (direction - expected).length();
                assert!(error < 1e-4, "{view:?} direction error was {error}");
            }
        }
    }

    #[test]
    fn snap_preserves_target_and_distance() {
        let views = [
            StandardView::Front,
            StandardView::Back,
            StandardView::Left,
            StandardView::Right,
            StandardView::Top,
            StandardView::Bottom,
        ];
        for view in views {
            let mut camera = OrbitCamera::default();
            let target = camera.target;
            let distance = camera.distance;
            apply_snap(&mut camera, view);
            assert_eq!(camera.target, target);
            assert_eq!(camera.distance, distance);
        }
    }

    #[test]
    fn view_matrix_stays_non_degenerate_after_every_snap() {
        let views = [
            StandardView::Front,
            StandardView::Back,
            StandardView::Left,
            StandardView::Right,
            StandardView::Top,
            StandardView::Bottom,
        ];
        for view in views {
            let mut camera = OrbitCamera::default();
            apply_snap(&mut camera, view);

            let point = camera.view_matrix().transform_point3(camera.target);
            assert!(point.x.is_finite() && point.y.is_finite() && point.z.is_finite());
            assert!(point.z < 0.0, "{view:?} target should be in front");

            let eye = camera.eye();
            assert!(eye.x.is_finite() && eye.y.is_finite() && eye.z.is_finite());
        }
    }

    #[test]
    fn pick_view_returns_clicked_axis_and_none_at_centre() {
        let camera = OrbitCamera::default();
        let ends = projected_axis_ends(&camera);

        let mut front_point = Vec3::ZERO;
        for &(point, view) in ends.iter() {
            if view == StandardView::Front {
                front_point = point;
            }
        }

        assert_eq!(
            pick_view((front_point.x, front_point.y), &ends, GIZMO_PICK_RADIUS),
            Some(StandardView::Front)
        );
        assert_eq!(pick_view((0.0, 0.0), &ends, GIZMO_PICK_RADIUS), None);
    }

    #[test]
    fn projected_axis_ends_are_six_opposite_pairs() {
        let camera = OrbitCamera::default();
        let ends = projected_axis_ends(&camera);
        assert_eq!(ends.len(), 6);

        let views = [
            StandardView::Front,
            StandardView::Back,
            StandardView::Left,
            StandardView::Right,
            StandardView::Top,
            StandardView::Bottom,
        ];
        for expected in views {
            let count = ends.iter().filter(|(_, view)| *view == expected).count();
            assert_eq!(count, 1, "{expected:?} should appear exactly once");
        }

        let find_point = |view: StandardView| {
            let mut point = Vec3::ZERO;
            for &(candidate, candidate_view) in ends.iter() {
                if candidate_view == view {
                    point = candidate;
                }
            }
            point
        };

        let front = find_point(StandardView::Front);
        let back = find_point(StandardView::Back);
        let left = find_point(StandardView::Left);
        let right = find_point(StandardView::Right);
        let top = find_point(StandardView::Top);
        let bottom = find_point(StandardView::Bottom);

        assert!((front + back).length() < 1e-4);
        assert!((left + right).length() < 1e-4);
        assert!((top + bottom).length() < 1e-4);
    }
}
