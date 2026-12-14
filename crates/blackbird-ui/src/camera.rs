//! Hand-rolled turntable orbit camera on `glam` (no camera/engine crate).

use glam::{Mat4, Vec3, Vec4};

/// Closest the eye may come to its target, metres.
///
/// A stated floor: `frame_bounds` divides a radius by `tan(fov/2)`, and a target
/// the camera sits on would make the view direction degenerate. It is not a
/// physical length.
pub const CAMERA_MIN_DISTANCE_M: f32 = 0.25;

/// How much room past the framed sphere the far plane leaves, as a multiple of
/// that sphere's radius.
///
/// The camera frames a *window* of ground, not all of it, so a scene that is
/// mostly terrain has geometry outside the framed sphere (a 240 m terrain under
/// a 6 m wing). If the far plane only just held the framed sphere, the terrain
/// beyond the window would be clipped away and the horizon would end in a hard
/// edge that is not in the scene.
pub const CAMERA_FAR_REACH_M: f32 = 8.0;

/// Far plane the camera falls back to for a small model, metres.
///
/// The default 200 m is kept as a *floor* so a bracket-sized model does not get
/// a 3 m far plane and lose the grid it is standing on.
pub const CAMERA_FAR_FLOOR_M: f32 = 200.0;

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

    /// Dolly toward or away from the target.
    ///
    /// The upper limit is the camera's own far plane, not a fixed 80 m. The 80 m
    /// clamp could not frame a wing at 40 m over a 120 m terrain - `frame_bounds`
    /// asked for a 130 m eye distance and got 80, so the framed sphere overfilled
    /// the 45 deg vertical FOV by 17% and the wing was cut off at the top of the
    /// picture (`cases/sun_cloud_render`). It also meant a 240 m terrain could
    /// never be seen whole. Clamping to the far plane keeps the camera inside the
    /// world it is drawing instead of inside a number that fitted one model size.
    pub fn dolly(&mut self, scroll_delta: f32) {
        let factor = (-scroll_delta * 0.0025).exp();
        self.distance =
            (self.distance * factor).clamp(CAMERA_MIN_DISTANCE_M, 0.9 * self.far);
    }

    /// Frames `min..max`, and grows the depth range to hold the scene.
    ///
    /// The far plane used to be a fixed 200 m while the eye distance was capped
    /// at 80 m, so a scene wider than that was both under-framed and clipped. The
    /// far plane now follows the framed sphere: `distance + CAMERA_FAR_REACH_M *
    /// radius`, so terrain outside the framing window is still drawn.
    pub fn frame_bounds(&mut self, min: Vec3, max: Vec3) {
        self.target = 0.5 * (min + max);
        let radius = (0.5 * (max - min)).length().max(0.2);
        let framed = radius / (0.5 * self.fov_y_rad).tan() * 1.35;
        self.distance = framed.max(CAMERA_MIN_DISTANCE_M);
        self.far = (self.distance + CAMERA_FAR_REACH_M * radius).max(CAMERA_FAR_FLOOR_M);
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

    #[test]
    fn dolly_clamps_at_the_near_and_far_stops() {
        // `dolly` clamps to [0.25, 0.9*far] but no test ever scrolled past
        // a stop: an unbounded zoom would put the eye inside the model
        // or past the far plane with no way back except reset.
        let mut cam = OrbitCamera::default();
        cam.dolly(-10000.0);
        assert!((cam.distance - 0.9 * cam.far).abs() < 1e-6, "distance = {}", cam.distance);
        cam.dolly(10000.0);
        assert!((cam.distance - 0.25).abs() < 1e-6, "distance = {}", cam.distance);
    }

    #[test]
    fn orbit_clamps_elevation_at_the_poles() {
        // Elevation clamps to +/-1.52 rad (~87 deg): past that the
        // forward vector is vertical and the view matrix degenerates.
        let mut cam = OrbitCamera::default();
        cam.orbit(0.0, 10000.0);
        assert!((cam.elevation_rad - 1.52).abs() < 1e-6, "elevation = {}", cam.elevation_rad);
        cam.orbit(0.0, -10000.0);
        assert!((cam.elevation_rad + 1.52).abs() < 1e-6, "elevation = {}", cam.elevation_rad);
        // Azimuth is free: a full turn still gives a finite eye.
        cam.orbit(10000.0, 0.0);
        assert!(cam.eye().is_finite(), "eye = {:?}", cam.eye());
    }

    #[test]
    fn frame_bounds_on_a_point_does_not_collapse_the_view() {
        // A zero-size box (a single point) floors the radius at 0.2 m
        // and floors the distance at CAMERA_MIN_DISTANCE_M: the camera must end
        // up somewhere sane, not on top of the point.
        let mut cam = OrbitCamera::default();
        cam.frame_bounds(Vec3::new(1.0, 2.0, 3.0), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(cam.target, Vec3::new(1.0, 2.0, 3.0));
        assert!(
            cam.distance >= CAMERA_MIN_DISTANCE_M,
            "distance = {}",
            cam.distance
        );
        assert!(cam.eye().is_finite(), "eye = {:?}", cam.eye());
    }

    #[test]
    fn rays_from_the_screen_corners_are_finite_and_unit() {
        // Every corner of the screen must unproject to a usable pick
        // ray: finite origin, finite unit direction. A NaN here would
        // make picking silently pick nothing (or everything).
        let cam = OrbitCamera::default();
        for (u, v) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)] {
            let (origin, dir) = cam.ray_from_uv(u, v, 16.0 / 9.0);
            assert!(origin.is_finite() && dir.is_finite(), "u={u} v={v}");
            assert!(
                (dir.length() - 1.0).abs() < 1e-5,
                "ray direction must be unit, got {}",
                dir.length()
            );
        }
    }

    #[test]
    fn projection_with_a_degenerate_aspect_stays_finite() {
        // `proj_matrix` clamps the aspect to >= 0.1: a zero-width window
        // (or a negative aspect from a bad resize) must not produce an
        // infinite projection.
        let cam = OrbitCamera::default();
        for aspect in [0.0, -3.0] {
            let m = cam.proj_matrix(aspect);
            assert!(
                m.to_cols_array().iter().all(|x| x.is_finite()),
                "aspect {aspect}: {m:?}"
            );
        }
    }
    /// A framed sphere must fit inside the vertical FOV, and terrain past the
    /// frame must not be clipped away.
    ///
    /// `frame_bounds` used to clamp the eye distance to 80 m whatever it was
    /// asked for, and the far plane was a fixed 200 m. Any box whose sphere
    /// needed a 130 m eye to fit a 45 deg vertical FOV got the clamp instead,
    /// put the eye too close and cut the top of the picture; a 240 m terrain
    /// could not be zoomed out to at all.
    #[test]
    fn a_framed_sphere_fits_the_fov_and_the_far_plane_holds_the_terrain() {
        // The real `cases/sun_cloud_render` box now that `framing_bounds` is
        // sized by the model (10 m wing at 40 m): it spans the wing's 10 m plus
        // `GROUND_WINDOW_APRON`, not half the flight height, which is what makes
        // the wing the subject of its own picture.
        let mut cam = OrbitCamera::default();
        let (sun_lo, sun_hi) = (
            Vec3::new(-4.0, 37.4, -7.6),
            Vec3::new(4.0, 40.3, 7.6),
        );
        cam.frame_bounds(sun_lo, sun_hi);
        let framed_height = 2.0 * cam.distance * (0.5 * cam.fov_y_rad).tan();
        println!(
            "sun_cloud box: eye {:.1} m, framed height {:.1} m, far {:.0} m",
            cam.distance, framed_height, cam.far
        );
        // A 10 m wing in a frame 23 m high is a subject, not a speck.
        assert!(
            framed_height < 3.0 * 10.0,
            "the 10 m wing is framed in {framed_height:.1} m: {:.0} % of the frame",
            100.0 * 10.0 / framed_height
        );

        // The framed sphere must sit inside the vertical FOV: the half-angle it
        // subtends at the eye is asin(radius / distance). This is the invariant
        // that the 80 m clamp broke; a 40 m tall box still exercises it.
        let mut tall = OrbitCamera::default();
        let (tall_lo, tall_hi) = (Vec3::new(-22.7, 0.0, -25.0), Vec3::new(22.7, 40.5, 25.0));
        tall.frame_bounds(tall_lo, tall_hi);
        let radius = (0.5 * (tall_hi - tall_lo)).length();
        let half_angle = (radius / tall.distance).asin();
        println!(
            "40 m tall box: radius {radius:.1} m, eye {:.1} m, sphere subtends {:.1} deg",
            tall.distance,
            half_angle.to_degrees()
        );
        assert!(
            half_angle < 0.5 * tall.fov_y_rad,
            "the framed sphere subtends {:.2} deg, the half-FOV is {:.2} deg at \
             distance {:.1} m",
            half_angle.to_degrees(),
            0.5 * tall.fov_y_rad.to_degrees(),
            tall.distance
        );
        // The eye distance follows the sphere: no constant clamp can frame this.
        assert!(
            tall.distance > 80.0,
            "a 40 m tall box needs an eye past 80 m, not {:.1} m",
            tall.distance
        );
        // A 240 m terrain reaches 170 m from the target; the far plane must hold
        // it, or the horizon ends in an edge that is not in the scene.
        let terrain_corner = Vec3::new(120.0, 0.0, 120.0);
        assert!(
            cam.far > (terrain_corner - cam.target).length(),
            "far plane {} m clips a 240 m terrain at {:.0} m",
            cam.far,
            (terrain_corner - cam.target).length()
        );

        // Dollied out as far as it will go, the camera must still be inside its
        // own far plane - otherwise geometry is clipped by the depth range
        // rather than by the frame.
        let mut far_out = OrbitCamera::default();
        far_out.frame_bounds(Vec3::new(-60.0, 0.0, -60.0), Vec3::new(60.0, 30.0, 60.0));
        far_out.dolly(-100_000.0);
        assert!(
            far_out.distance <= far_out.far,
            "the eye is at {} m, past its own {} m far plane",
            far_out.distance,
            far_out.far
        );

        // A small model keeps the 200 m floor, so its grid and shadow are not
        // cut off to a few metres.
        let mut small = OrbitCamera::default();
        small.frame_bounds(Vec3::new(-0.05, 0.0, -0.05), Vec3::new(0.05, 0.02, 0.05));
        assert!(small.far >= CAMERA_FAR_FLOOR_M);
        assert!(small.distance >= CAMERA_MIN_DISTANCE_M);
    }

}
