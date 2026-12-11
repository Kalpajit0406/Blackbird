//! Hand-rolled turntable orbit camera on `glam` (no camera/engine crate).

use glam::{Mat4, Vec3, Vec4};

#[derive(Debug, Clone, Copy)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub azimuth_rad: f32,
    pub elevation_rad: f32,
    pub distance: f32,
    pub fov_y_rad: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::new(0.5, 0.0, 0.0),
            azimuth_rad: 0.65,
            elevation_rad: 0.42,
            distance: 2.4,
            fov_y_rad: 45.0_f32.to_radians(),
            near: 0.02,
            far: 200.0,
        }
    }
}

impl OrbitCamera {
    pub fn eye(&self) -> Vec3 {
        let ce = self.elevation_rad.cos();
        let offset = Vec3::new(
            self.distance * ce * self.azimuth_rad.cos(),
            self.distance * self.elevation_rad.sin(),
            self.distance * ce * self.azimuth_rad.sin(),
        );
        self.target + offset
    }

    pub fn view_matrix(&self) -> Mat4 {
        let eye = self.eye();
        let f = (self.target - eye).normalize_or_zero();
        let s = f.cross(Vec3::Y).normalize_or_zero();
        let u = s.cross(f);
        Mat4::from_cols(
            Vec4::new(s.x, u.x, -f.x, 0.0),
            Vec4::new(s.y, u.y, -f.y, 0.0),
            Vec4::new(s.z, u.z, -f.z, 0.0),
            Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        )
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        let f = 1.0 / (0.5 * self.fov_y_rad).tan();
        let nf = 1.0 / (self.near - self.far);
        Mat4::from_cols(
            Vec4::new(f / aspect.max(0.1), 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, self.far * nf, -1.0),
            Vec4::new(0.0, 0.0, self.far * self.near * nf, 0.0),
        )
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    pub fn orbit(&mut self, delta_x_px: f32, delta_y_px: f32) {
        self.azimuth_rad -= delta_x_px * 0.008;
        self.elevation_rad = (self.elevation_rad + delta_y_px * 0.008).clamp(-1.52, 1.52);
    }

    pub fn pan(&mut self, delta_x_px: f32, delta_y_px: f32) {
        let eye = self.eye();
        let forward = (self.target - eye).normalize_or_zero();
        // Looking straight down, forward x Y is degenerate; fall back to X so
        // panning still moves the camera instead of doing nothing.
        let right = {
            let r = forward.cross(Vec3::Y);
            if r.length_squared() < 1e-8 {
                forward.cross(Vec3::X).normalize_or_zero()
            } else {
                r.normalize()
            }
        };
        let up = right.cross(forward).normalize_or_zero();
        let scale = self.distance * 0.0015;
        self.target += (-right * delta_x_px + up * delta_y_px) * scale;
    }

    pub fn dolly(&mut self, scroll_delta: f32) {
        let factor = (-scroll_delta * 0.0025).exp();
        self.distance = (self.distance * factor).clamp(0.25, 80.0);
    }

    pub fn frame_bounds(&mut self, min: Vec3, max: Vec3) {
        self.target = 0.5 * (min + max);
        let radius = (0.5 * (max - min)).length().max(0.2);
        self.distance = (radius / (0.5 * self.fov_y_rad).tan() * 1.35).clamp(0.4, 80.0);
    }

    /// Unprojects normalized screen coordinates `[0..1, 0..1]` into a world-space ray `(origin, dir)`.
    pub fn ray_from_uv(&self, u: f32, v: f32, aspect: f32) -> (Vec3, Vec3) {
        let ndc_x = 2.0 * u - 1.0;
        let ndc_y = 1.0 - 2.0 * v;
        let inv_vp = self.view_proj(aspect).inverse();
        let p_near = inv_vp.project_point3(Vec3::new(ndc_x, ndc_y, 0.0));
        let p_far = inv_vp.project_point3(Vec3::new(ndc_x, ndc_y, 1.0));
        let dir = (p_far - p_near).normalize_or_zero();
        (p_near, dir)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbit_camera_view_matrix_and_ray_are_consistent() {
        let mut cam = OrbitCamera {
            target: Vec3::ZERO,
            azimuth_rad: 0.0,
            elevation_rad: 0.0,
            distance: 5.0,
            ..Default::default()
        };
        let eye = cam.eye();
        assert!((eye - Vec3::new(5.0, 0.0, 0.0)).length() < 1e-5);
        let view = cam.view_matrix();
        let origin_in_view = view.transform_point3(Vec3::ZERO);
        assert!((origin_in_view - Vec3::new(0.0, 0.0, -5.0)).length() < 1e-4);

        let (ro, rd) = cam.ray_from_uv(0.5, 0.5, 1.0);
        assert!((rd - Vec3::new(-1.0, 0.0, 0.0)).length() < 1e-4);
        assert!(ro.x > 4.0);

        cam.dolly(100.0);
        assert!(cam.distance < 5.0);
    }

    #[test]
    fn panning_straight_down_still_moves_the_target() {
        // Top-down view: forward is parallel to Y, the usual right vector
        // collapses, and pan used to do nothing at all.
        let mut cam = OrbitCamera {
            target: Vec3::ZERO,
            azimuth_rad: 0.0,
            elevation_rad: std::f32::consts::FRAC_PI_2,
            distance: 4.0,
            ..Default::default()
        };
        let before = cam.target;
        cam.pan(50.0, 0.0);
        assert!(
            (cam.target - before).length() > 1e-4,
            "pan at the pole moved nothing"
        );
        cam.pan(0.0, 50.0);
        assert!((cam.target - before).length() > 1e-4);
    }

    #[test]
    fn frame_bounds_fits_the_model_in_the_frustum() {
        let mut cam = OrbitCamera::default();
        cam.frame_bounds(Vec3::new(-5.0, -1.0, -5.0), Vec3::new(5.0, 1.0, 5.0));
        assert!((cam.target - Vec3::ZERO).length() < 1e-6);
        let radius = (10.0_f32 * 10.0 + 2.0 * 2.0 + 10.0 * 10.0).sqrt() * 0.5;
        let half_fov = cam.fov_y_rad * 0.5;
        assert!(
            cam.distance > radius / half_fov.tan(),
            "distance {} must clear the bounding sphere radius {radius}",
            cam.distance
        );
    }
}
