//! Implicit collision shapes (step R1): sphere, box, capsule, plane.
//!
//! The contract, from the take-plan §3.4 implicit-object take, in
//! Blackbird naming: [`RigidShape::phi_with_normal`],
//! [`RigidShape::support`] / [`RigidShape::support_core`],
//! [`RigidShape::bounding_box`], [`RigidShape::inertia_diagonal_kg_m2`],
//! [`RigidShape::center_of_mass`]. Implemented from textbook geometry
//! (signed-distance functions, support mappings, analytic inertia of
//! uniform-density solids), not from any engine source.
//!
//! ## Conventions
//!
//! - Shapes live in body space, centred on the body origin (the plane is
//!   the exception: it is the half-space `normal · x <= offset_m`). The
//!   body origin is the actor-space origin of the R0 conventions; a shape
//!   query takes a body-space point. World-space queries transform the
//!   point into body space first (R2 narrowphase owns that), except
//!   [`RigidShape::bounding_box_transformed`], which takes the body's
//!   world position/rotation directly.
//! - `phi` is a signed distance in metres: **positive outside** the
//!   shape, zero on the surface, **negative inside** (magnitude = depth
//!   to the nearest surface point). The normal is the unit outward
//!   normal at the nearest surface point — the direction of increasing
//!   `phi`. Where the nearest surface point is not unique (sphere
//!   centre, capsule axis, box centre, box face ties) the normal is a
//!   documented deterministic fallback, never NaN; see each shape below.
//! - Every shape is **core + margin**: the physical shape is the core
//!   swept by a ball of radius `margin_m()` (Minkowski sum). The margin
//!   is physically part of the shape; it exists so GJK/EPA (R2) can work
//!   on the core and add the margin back, which is numerically robust.
//!   - Sphere: core is the centre point, margin is the radius.
//!   - Capsule: core is the Y-axis segment, margin is the radius.
//!   - Box: core is the box shrunk by the margin on every side, so the
//!     physical box has flat faces at the half extents and edges/corners
//!     rounded with the margin radius. The requested margin is clamped
//!     to the smallest half extent (half the smallest full extent), so
//!     the core never inverts; the default margin is 0, which is the
//!     sharp box. Inertia is computed on the full half extents either
//!     way (see below).
//!   - Plane: margin is 0 and the core is the plane itself. An infinite
//!     half-space needs no robustness margin, and a margin would only
//!     shift the surface along the normal, which `offset_m` already
//!     states exactly.
//! - `support(direction)` is the point of the physical shape (core +
//!   margin) maximising `direction · p`; `support_core` is the same for
//!   the core alone. For a non-zero direction on a bounded shape,
//!   `support(d) = support_core(d) + margin * d̂`. A zero direction has
//!   no maximiser direction, so both return the centre of mass (the
//!   plane's reference point, below) — a defined point, not necessarily
//!   on the surface. A non-finite direction returns `None`. The plane
//!   is unbounded: its support is `None` unless the direction points
//!   into the solid (`direction = -λ·normal`, λ > 0, where every plane
//!   point ties and the reference point is returned) or is zero.
//! - Inertia takes **mass** [kg] as its input, not density: the scene
//!   spec states mass, and mass is what the solver integrates. Callers
//!   holding a density use [`RigidShape::volume_m3`] to get the mass
//!   first. Shapes are uniform-density solids (the sphere may instead
//!   be a thin shell), so the inertia diagonal is about the centre of
//!   mass in body axes. The plane has no finite inertia and returns
//!   `None`; a non-finite or negative mass also returns `None`, and a
//!   zero mass returns a zero diagonal.
//!
//! All query methods assume the shape passed [`RigidShape::validate`]
//! (positive finite dimensions, finite non-zero plane normal) and the
//! query point is finite. Validation is the gate that refuses bad
//! dimensions by name; the queries do not re-check on the hot path. A
//! non-finite query point yields a NaN `phi`.

use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

use blackbird_core::scene::{MAX_RIGID_DIMENSION_M, MIN_RIGID_DIMENSION_M};

use crate::error::RigidError;

/// An axis-aligned bounding box [m]: `min <= max` component-wise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: DVec3,
    pub max: DVec3,
}

impl Aabb {
    /// Box of a single point.
    pub fn from_point(p: DVec3) -> Self {
        Self { min: p, max: p }
    }

    /// Centre of the box.
    pub fn center(&self) -> DVec3 {
        (self.min + self.max) * 0.5
    }

    /// Full extents (`max - min`).
    pub fn size(&self) -> DVec3 {
        self.max - self.min
    }

    /// The box grown by `margin_m` on every side (core + margin).
    pub fn expanded(&self, margin_m: f64) -> Self {
        let m = DVec3::splat(margin_m);
        Self {
            min: self.min - m,
            max: self.max + m,
        }
    }

    /// Smallest box containing both boxes.
    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Whether `p` is inside or on the box.
    pub fn contains(&self, p: DVec3) -> bool {
        p.cmpge(self.min).all() && p.cmple(self.max).all()
    }

    /// The box under a rigid transform (rotate, then translate),
    /// refitted axis-aligned from the eight transformed corners.
    pub fn transformed(&self, position_m: DVec3, rotation: DQuat) -> Self {
        let mut out: Option<Self> = None;
        for i in 0..8 {
            let corner = DVec3::new(
                if i & 1 == 0 { self.min.x } else { self.max.x },
                if i & 2 == 0 { self.min.y } else { self.max.y },
                if i & 4 == 0 { self.min.z } else { self.max.z },
            );
            let p = position_m + rotation * corner;
            out = Some(match out {
                None => Self::from_point(p),
                Some(b) => b.union(&Self::from_point(p)),
            });
        }
        out.expect("eight corners always produce a box")
    }
}

/// A collision shape: one of the four implicit primitives.
///
/// Units are metres. Dimensions must be positive and finite (a capsule
/// half-height may be zero, which is a sphere; a plane offset may be any
/// finite value; a box margin may be zero); [`RigidShape::validate`]
/// enforces this and names the body and the offending dimension. The
/// serde form is the scene-spec shape plus the two R1 fields
/// (`shell`, `margin_m`), both defaulted so R0 JSON still parses.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RigidShape {
    /// Sphere of `radius_m` about the body origin. The core is the
    /// centre point and the radius is the margin. `shell` selects a
    /// thin spherical shell (inertia 2/3 MR²) instead of a solid ball
    /// (2/5 MR²); it changes mass distribution only, not geometry, and
    /// a shell has no material volume ([`RigidShape::volume_m3`] is
    /// `None`). Scene specs build solid spheres.
    Sphere {
        radius_m: f64,
        #[serde(default)]
        shell: bool,
    },
    /// Box in body space, given by its half extents `[hx, hy, hz]`
    /// (full extents are twice these). `margin_m` is the requested
    /// core+margin rounding radius, clamped to the smallest half
    /// extent; 0 (the default, and what scene specs build) is the
    /// sharp box. See the module docs for the exact semantics.
    Box {
        half_extents_m: [f64; 3],
        #[serde(default)]
        margin_m: f64,
    },
    /// Capsule: a segment of half-length `half_height_m` along the body
    /// Y axis (the core), swept by a sphere of `radius_m` (the margin).
    /// Total height is `2 * (half_height_m + radius_m)`.
    Capsule { radius_m: f64, half_height_m: f64 },
    /// Infinite plane: the solid half-space `normal · x <= offset_m`,
    /// surface `normal · x = offset_m`. The normal need not be unit;
    /// queries normalise it (so the signed distance is
    /// `(normal · x - offset_m) / |normal|`). Margin is 0.
    Plane { normal: [f64; 3], offset_m: f64 },
}

impl RigidShape {
    /// The shape's kind name, for diagnostics.
    pub fn kind_name(&self) -> &'static str {
        match self {
            RigidShape::Sphere { .. } => "sphere",
            RigidShape::Box { .. } => "box",
            RigidShape::Capsule { .. } => "capsule",
            RigidShape::Plane { .. } => "plane",
        }
    }

    /// Refuses a shape whose dimensions the solver cannot use, naming
    /// the body and the dimension. Nothing is clamped or defaulted: a
    /// zero radius is a missing radius, not a point. (The one clamp in
    /// the contract is the box margin's upper bound, which is a
    /// definition of the effective margin, not a repair of bad input;
    /// a negative or non-finite margin is still refused here.)
    pub fn validate(&self, body_name: &str) -> Result<(), RigidError> {
        let bad = |detail: String| RigidError::BadShape {
            name: body_name.to_string(),
            detail,
        };
        // Dimension range (adversarial cycle 6): outside
        // [1e-9, 1e6] m inertia over/underflows f64 and the body
        // has no usable inertia at solve time.
        let dim_bad = |v: f64| {
            !v.is_finite() || !(MIN_RIGID_DIMENSION_M..=MAX_RIGID_DIMENSION_M).contains(&v)
        };
        match *self {
            RigidShape::Sphere { radius_m, .. } => {
                if dim_bad(radius_m) {
                    return Err(bad(format!("sphere radius_m {radius_m}")));
                }
            }
            RigidShape::Box {
                half_extents_m,
                margin_m,
            } => {
                for (axis, h) in half_extents_m.iter().enumerate() {
                    if dim_bad(*h) {
                        return Err(bad(format!("box half_extents_m[{axis}] {h}")));
                    }
                }
                if !margin_m.is_finite() || margin_m < 0.0 || margin_m > MAX_RIGID_DIMENSION_M {
                    return Err(bad(format!("box margin_m {margin_m}")));
                }
            }
            RigidShape::Capsule {
                radius_m,
                half_height_m,
            } => {
                if dim_bad(radius_m) {
                    return Err(bad(format!("capsule radius_m {radius_m}")));
                }
                if !half_height_m.is_finite()
                    || half_height_m < 0.0
                    || half_height_m > MAX_RIGID_DIMENSION_M
                {
                    return Err(bad(format!("capsule half_height_m {half_height_m}")));
                }
            }
            RigidShape::Plane { normal, offset_m } => {
                if !offset_m.is_finite() || offset_m.abs() > MAX_RIGID_DIMENSION_M {
                    return Err(bad(format!("plane offset_m {offset_m}")));
                }
                // Scale-free: a 1e-300 or 1e308 component is a valid
                // direction; its squared length under/overflows.
                let max_abs = normal.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
                if !max_abs.is_finite() || max_abs <= 0.0 {
                    return Err(bad(format!("plane normal {normal:?}")));
                }
            }
        }
        Ok(())
    }

    /// Effective margin [m]: the radius of the ball swept over the
    /// core. Sphere/capsule: the radius itself. Box: the requested
    /// margin clamped to the smallest half extent, so the core half
    /// extents stay non-negative. Plane: 0.
    pub fn margin_m(&self) -> f64 {
        match *self {
            RigidShape::Sphere { radius_m, .. } | RigidShape::Capsule { radius_m, .. } => radius_m,
            RigidShape::Box {
                half_extents_m,
                margin_m,
            } => {
                let smallest = half_extents_m.iter().copied().fold(f64::INFINITY, f64::min);
                if margin_m.is_finite() && smallest.is_finite() {
                    margin_m.clamp(0.0, smallest.max(0.0))
                } else {
                    0.0
                }
            }
            RigidShape::Plane { .. } => 0.0,
        }
    }

    /// Core half extents of a box (half extents shrunk by the effective
    /// margin); `None` for the other shapes, whose cores are a point,
    /// a segment, and the plane itself.
    pub fn core_half_extents_m(&self) -> Option<[f64; 3]> {
        match *self {
            RigidShape::Box { half_extents_m, .. } => {
                let m = self.margin_m();
                Some([
                    half_extents_m[0] - m,
                    half_extents_m[1] - m,
                    half_extents_m[2] - m,
                ])
            }
            _ => None,
        }
    }

    /// Centre of mass in body space [m]. The symmetric shapes are
    /// centred on the body origin. The plane is infinite and has no
    /// centre of mass; this returns its reference point, the surface
    /// point closest to the origin (`normal̂ * offset_m / |normal|`),
    /// which is the point support/zero-direction queries tie-break to.
    pub fn center_of_mass(&self) -> DVec3 {
        match *self {
            RigidShape::Plane { normal, offset_m } => {
                // unit * (offset / |normal|), computed scale-free so
                // extreme-but-valid normals do not under/overflow.
                let max_abs = normal.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
                let scaled = DVec3::from_array(normal) / max_abs;
                scaled.normalize() * (offset_m / (max_abs * scaled.length()))
            }
            _ => DVec3::ZERO,
        }
    }

    /// Signed distance to the surface and unit outward normal at the
    /// nearest surface point, for a body-space point. Positive `phi`
    /// is outside, negative inside; see the module docs.
    ///
    /// Degenerate normals are deterministic fallbacks: at the sphere
    /// centre the normal is +Y (every direction is equally near; +Y is
    /// up in the gravity convention); on the capsule's core segment it
    /// is +X (sideways is the nearest exit, distance `radius_m`, vs
    /// `radius_m + half_height_m` through a cap); inside a box it is
    /// the nearest face's outward axis, ties broken by lowest axis
    /// index and a zero coordinate counting as the positive side, so
    /// the box centre reports the smallest half extent's axis.
    pub fn phi_with_normal(&self, point_m: DVec3) -> (f64, DVec3) {
        match *self {
            RigidShape::Sphere { radius_m, .. } => {
                let d = point_m.length();
                if d > 0.0 {
                    (d - radius_m, point_m / d)
                } else {
                    (-radius_m, DVec3::Y)
                }
            }
            RigidShape::Box { half_extents_m, .. } => {
                let margin = self.margin_m();
                let core = DVec3::from_array(half_extents_m) - DVec3::splat(margin);
                // Signed distance to the core box, then subtract the
                // margin: the physical shape is core ⊕ ball(margin).
                let q = point_m.clamp(-core, core);
                let delta = point_m - q;
                let outside = delta.length();
                if outside > 0.0 {
                    (outside - margin, delta / outside)
                } else {
                    // Inside (or on) the core: depth to the nearest
                    // core face, plus the margin still to cross.
                    let depth = core - point_m.abs();
                    let (axis, nearest) = if depth.x <= depth.y && depth.x <= depth.z {
                        (DVec3::X, depth.x)
                    } else if depth.y <= depth.z {
                        (DVec3::Y, depth.y)
                    } else {
                        (DVec3::Z, depth.z)
                    };
                    let sign = if point_m.dot(axis) < 0.0 { -1.0 } else { 1.0 };
                    (-(nearest + margin), axis * sign)
                }
            }
            RigidShape::Capsule {
                radius_m,
                half_height_m,
            } => {
                // Closest point on the core segment, by projection.
                let closest = DVec3::new(0.0, point_m.y.clamp(-half_height_m, half_height_m), 0.0);
                let delta = point_m - closest;
                let d = delta.length();
                if d > 0.0 {
                    (d - radius_m, delta / d)
                } else {
                    (-radius_m, DVec3::X)
                }
            }
            RigidShape::Plane { normal, offset_m } => {
                let max_abs = normal.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
                let scaled = DVec3::from_array(normal) / max_abs;
                let unit = scaled.normalize();
                // (normal.p - offset)/|normal| without forming either
                // extreme product: unit.p - offset/|normal|.
                (
                    unit.dot(point_m) - offset_m / (max_abs * scaled.length()),
                    unit,
                )
            }
        }
    }

    /// Support point of the physical shape (core + margin) in
    /// `direction`: the point maximising `direction · p`. See the
    /// module docs for the zero-direction, non-finite, and plane
    /// (`None` when unbounded) behaviour.
    pub fn support(&self, direction: DVec3) -> Option<DVec3> {
        let core = self.support_core(direction)?;
        if direction == DVec3::ZERO {
            return Some(core);
        }
        match self {
            // The plane's margin is 0, and its support (when bounded)
            // is already a surface point.
            RigidShape::Plane { .. } => Some(core),
            _ => Some(core + direction.normalize() * self.margin_m()),
        }
    }

    /// Support point of the core alone in `direction`. Same
    /// zero-direction / non-finite / plane behaviour as
    /// [`RigidShape::support`].
    pub fn support_core(&self, direction: DVec3) -> Option<DVec3> {
        if !direction.is_finite() {
            return None;
        }
        if direction == DVec3::ZERO {
            return Some(self.center_of_mass());
        }
        match *self {
            RigidShape::Sphere { .. } => Some(DVec3::ZERO),
            RigidShape::Box { .. } => {
                let core = self.core_half_extents_m().expect("box core extents");
                Some(DVec3::new(
                    sign_component(direction.x) * core[0],
                    sign_component(direction.y) * core[1],
                    sign_component(direction.z) * core[2],
                ))
            }
            RigidShape::Capsule { half_height_m, .. } => Some(DVec3::new(
                0.0,
                sign_component(direction.y) * half_height_m,
                0.0,
            )),
            RigidShape::Plane { normal, .. } => {
                // Bounded only when the direction points straight into
                // the solid; then every surface point ties.
                let max_abs = normal.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
                let n = (DVec3::from_array(normal) / max_abs).normalize();
                let along = direction.normalize().dot(n);
                if along < -1.0 + 1e-12 {
                    Some(self.center_of_mass())
                } else {
                    None
                }
            }
        }
    }

    /// Axis-aligned bounding box of the physical shape (core + margin)
    /// in body space. `None` for the infinite plane.
    pub fn bounding_box(&self) -> Option<Aabb> {
        match *self {
            RigidShape::Sphere { radius_m, .. } => {
                let r = DVec3::splat(radius_m);
                Some(Aabb { min: -r, max: r })
            }
            RigidShape::Box { half_extents_m, .. } => {
                let h = DVec3::from_array(half_extents_m);
                Some(Aabb { min: -h, max: h })
            }
            RigidShape::Capsule {
                radius_m,
                half_height_m,
            } => {
                let e = DVec3::new(radius_m, half_height_m + radius_m, radius_m);
                Some(Aabb { min: -e, max: e })
            }
            RigidShape::Plane { .. } => None,
        }
    }

    /// Axis-aligned bounding box of the core alone in body space:
    /// `bounding_box()` shrunk by the margin. `None` for the plane.
    pub fn core_bounding_box(&self) -> Option<Aabb> {
        self.bounding_box().map(|b| b.expanded(-self.margin_m()))
    }

    /// World-space bounding box of the physical shape for a body at
    /// `position_m` with orientation `rotation` (the R0 actor-space
    /// transform). `None` for the infinite plane.
    pub fn bounding_box_transformed(&self, position_m: DVec3, rotation: DQuat) -> Option<Aabb> {
        self.bounding_box()
            .map(|b| b.transformed(position_m, rotation))
    }

    /// Material volume [m³] of the solid shape, for callers converting
    /// a density to a mass. `None` for the plane (infinite) and for a
    /// shell sphere (thin shell, no material volume). The box volume
    /// uses the full half extents; with a non-zero margin the rounded
    /// corners make the true volume slightly smaller, which is not
    /// modelled (margin is a collision-robustness parameter, not a
    /// mass-distribution one).
    pub fn volume_m3(&self) -> Option<f64> {
        match *self {
            RigidShape::Sphere { radius_m, shell } => {
                if shell {
                    None
                } else {
                    Some(4.0 / 3.0 * std::f64::consts::PI * radius_m.powi(3))
                }
            }
            RigidShape::Box { half_extents_m, .. } => {
                Some(8.0 * half_extents_m[0] * half_extents_m[1] * half_extents_m[2])
            }
            RigidShape::Capsule {
                radius_m,
                half_height_m,
            } => Some(
                std::f64::consts::PI
                    * radius_m
                    * radius_m
                    * (2.0 * half_height_m + 4.0 / 3.0 * radius_m),
            ),
            RigidShape::Plane { .. } => None,
        }
    }

    /// Inertia diagonal [kg·m²] about the centre of mass, in body
    /// axes, for a uniform-density solid of mass `mass_kg` (thin shell
    /// for a shell sphere). Textbook formulas:
    ///
    /// - sphere: 2/5 MR² solid, 2/3 MR² shell, all axes;
    /// - box: Ix = M/12 · (H² + D²) over the full extents H = 2hy,
    ///   D = 2hz, cyclically (full half extents even when a margin
    ///   rounds the collision corners; see [`RigidShape::volume_m3`]);
    /// - capsule: cylinder + two hemispherical caps, derived in the
    ///   code; about the Y (segment) axis and the transverse axes;
    /// - plane: `None` (no finite inertia).
    ///
    /// `None` also for a non-finite or negative mass; zero mass gives
    /// a zero diagonal (a massless static body).
    pub fn inertia_diagonal_kg_m2(&self, mass_kg: f64) -> Option<[f64; 3]> {
        if !mass_kg.is_finite() || mass_kg < 0.0 {
            return None;
        }
        match *self {
            RigidShape::Sphere { radius_m, shell } => {
                let k = if shell { 2.0 / 3.0 } else { 2.0 / 5.0 };
                let i = k * mass_kg * radius_m * radius_m;
                Some([i, i, i])
            }
            RigidShape::Box { half_extents_m, .. } => {
                let [hx, hy, hz] = half_extents_m;
                // M/12 * ((2hy)^2 + (2hz)^2) = M/3 * (hy^2 + hz^2).
                let k = mass_kg / 3.0;
                Some([
                    k * (hy * hy + hz * hz),
                    k * (hx * hx + hz * hz),
                    k * (hx * hx + hy * hy),
                ])
            }
            RigidShape::Capsule {
                radius_m: r,
                half_height_m: h,
            } => {
                // Uniform density: split the mass between the cylinder
                // (length 2h) and the two caps (together one sphere)
                // by volume. About Y: cylinder 1/2 Mc r^2, caps
                // 2/5 Ms r^2. About a transverse axis through the
                // centre: cylinder Mc (r^2/4 + h^2/3); each hemisphere
                // 2/5 M_hemi r^2 about a diameter of its base plane,
                // shifted to the centre by the parallel-axis theorem
                // through its own centre of mass (3r/8 from the base),
                // giving M_hemi (2r^2/5 + h^2 + 3hr/4) per cap.
                let v_cyl = 2.0 * h;
                let v_caps = 4.0 / 3.0 * r;
                let m_cyl = mass_kg * v_cyl / (v_cyl + v_caps);
                let m_caps = mass_kg - m_cyl;
                let i_y = 0.5 * m_cyl * r * r + 0.4 * m_caps * r * r;
                let i_x = m_cyl * (r * r / 4.0 + h * h / 3.0)
                    + m_caps * (0.4 * r * r + h * h + 0.75 * h * r);
                Some([i_x, i_y, i_x])
            }
            RigidShape::Plane { .. } => None,
        }
    }
}

/// Sign of a support direction component; zero counts as positive so
/// ties (a direction perpendicular to an axis) pick the positive face
/// deterministically.
fn sign_component(v: f64) -> f64 {
    if v < 0.0 {
        -1.0
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-12;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= EPS * expected.abs().max(1.0),
            "expected {expected}, got {actual}"
        );
    }

    fn assert_vec_close(actual: DVec3, expected: DVec3) {
        assert!(
            (actual - expected).length() <= 1e-12,
            "expected {expected}, got {actual}"
        );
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

    #[test]
    fn valid_shapes_pass() {
        assert!(sphere(0.5).validate("b").is_ok());
        assert!(sharp_box([0.5, 0.5, 0.5]).validate("b").is_ok());
        assert!(RigidShape::Box {
            half_extents_m: [0.5, 0.5, 0.5],
            margin_m: 0.1
        }
        .validate("b")
        .is_ok());
        assert!(RigidShape::Capsule {
            radius_m: 0.25,
            half_height_m: 0.5
        }
        .validate("b")
        .is_ok());
        // A zero half-height capsule is a sphere, not degenerate.
        assert!(RigidShape::Capsule {
            radius_m: 0.25,
            half_height_m: 0.0
        }
        .validate("b")
        .is_ok());
        assert!(RigidShape::Plane {
            normal: [0.0, 1.0, 0.0],
            offset_m: 0.0
        }
        .validate("b")
        .is_ok());
        // Extreme-but-valid normals: squared length under/overflows
        // f64, the direction does not (adversarial cycle 4). Phi must
        // agree with the unit-normal plane.
        for scale in [1e-300, 1e308] {
            let plane = RigidShape::Plane {
                normal: [0.0, scale, 0.0],
                offset_m: 0.0,
            };
            assert!(plane.validate("b").is_ok(), "scale {scale}");
            let (phi, n) = plane.phi_with_normal(DVec3::new(0.0, 2.0, 0.0));
            assert!((phi - 2.0).abs() < 1e-12, "scale {scale} phi {phi}");
            assert_eq!(n, DVec3::Y);
        }
    }

    #[test]
    fn degenerate_dimensions_are_refused_by_name() {
        let err = sphere(0.0).validate("ball").expect_err("zero radius");
        assert!(matches!(err, RigidError::BadShape { .. }));
        assert!(err.to_string().contains("ball"));
        assert!(err.to_string().contains("radius_m"));
        for shape in [
            sphere(-1.0),
            sphere(f64::NAN),
            sphere(f64::INFINITY),
            sharp_box([0.5, -1.0, 0.5]),
            sharp_box([0.5, 0.0, 0.5]),
            sharp_box([f64::NAN, 0.5, 0.5]),
            RigidShape::Box {
                half_extents_m: [0.5, 0.5, 0.5],
                margin_m: -0.1,
            },
            RigidShape::Box {
                half_extents_m: [0.5, 0.5, 0.5],
                margin_m: f64::NAN,
            },
            RigidShape::Capsule {
                radius_m: 0.0,
                half_height_m: 0.5,
            },
            RigidShape::Capsule {
                radius_m: 0.25,
                half_height_m: -0.5,
            },
            RigidShape::Capsule {
                radius_m: 0.25,
                half_height_m: f64::INFINITY,
            },
            RigidShape::Plane {
                normal: [0.0, 0.0, 0.0],
                offset_m: 0.0,
            },
            RigidShape::Plane {
                normal: [0.0, f64::NAN, 0.0],
                offset_m: 0.0,
            },
            RigidShape::Plane {
                normal: [0.0, 1.0, 0.0],
                offset_m: f64::INFINITY,
            },
        ] {
            let err = shape
                .validate("body_x")
                .expect_err("degenerate shape must be refused");
            assert!(matches!(err, RigidError::BadShape { .. }), "{shape:?}");
            assert!(err.to_string().contains("body_x"), "{err}");
        }
    }

    #[test]
    fn sphere_phi_inside_on_outside_and_centre() {
        let s = sphere(2.0);
        let (phi, n) = s.phi_with_normal(DVec3::new(3.0, 0.0, 0.0));
        assert_close(phi, 1.0);
        assert_vec_close(n, DVec3::X);
        let (phi, n) = s.phi_with_normal(DVec3::new(0.0, 0.0, -2.0));
        assert_close(phi, 0.0);
        assert_vec_close(n, -DVec3::Z);
        let (phi, n) = s.phi_with_normal(DVec3::new(0.0, 1.0, 0.0));
        assert_close(phi, -1.0);
        assert_vec_close(n, DVec3::Y);
        // Centre: phi is -radius, normal is the documented +Y fallback.
        let (phi, n) = s.phi_with_normal(DVec3::ZERO);
        assert_close(phi, -2.0);
        assert_vec_close(n, DVec3::Y);
        // Diagonal: |p| = 3 for p = (1,2,2), phi = 1, n = p/3.
        let (phi, n) = s.phi_with_normal(DVec3::new(1.0, 2.0, 2.0));
        assert_close(phi, 1.0);
        assert_vec_close(n, DVec3::new(1.0, 2.0, 2.0) / 3.0);
    }

    #[test]
    fn sphere_inertia_solid_and_shell_and_volume() {
        // M = 5 kg, R = 2 m: solid 2/5 * 5 * 4 = 8; shell 2/3 * 5 * 4.
        let solid = sphere(2.0).inertia_diagonal_kg_m2(5.0).unwrap();
        assert_eq!(solid, [8.0, 8.0, 8.0]);
        let shell = RigidShape::Sphere {
            radius_m: 2.0,
            shell: true,
        };
        let i = shell.inertia_diagonal_kg_m2(5.0).unwrap();
        for v in i {
            assert_close(v, 2.0 / 3.0 * 5.0 * 4.0);
        }
        assert_close(
            sphere(2.0).volume_m3().unwrap(),
            4.0 / 3.0 * std::f64::consts::PI * 8.0,
        );
        assert_eq!(shell.volume_m3(), None);
        // Shell geometry is the sphere's geometry.
        assert_eq!(shell.margin_m(), 2.0);
        assert_eq!(shell.phi_with_normal(DVec3::new(3.0, 0.0, 0.0)).0, 1.0);
    }

    #[test]
    fn box_phi_face_edge_corner_and_inside() {
        let b = sharp_box([1.0, 2.0, 3.0]);
        // Face region: nearest point on the +X face.
        let (phi, n) = b.phi_with_normal(DVec3::new(1.5, 0.5, -1.0));
        assert_close(phi, 0.5);
        assert_vec_close(n, DVec3::X);
        // Edge region: nearest point on the (+X, +Y) edge.
        let (phi, n) = b.phi_with_normal(DVec3::new(2.0, 3.0, 0.0));
        assert_close(phi, std::f64::consts::SQRT_2);
        assert_vec_close(n, DVec3::new(1.0, 1.0, 0.0).normalize());
        // Corner region.
        let (phi, n) = b.phi_with_normal(DVec3::new(2.0, 3.0, 4.0));
        assert_close(phi, 3.0_f64.sqrt());
        assert_vec_close(n, DVec3::new(1.0, 1.0, 1.0).normalize());
        // Inside, nearest the -Z face: depth 3 - 2.5 = 0.5.
        let (phi, n) = b.phi_with_normal(DVec3::new(0.0, 0.0, -2.5));
        assert_close(phi, -0.5);
        assert_vec_close(n, -DVec3::Z);
        // On the surface.
        let (phi, n) = b.phi_with_normal(DVec3::new(-1.0, 0.25, 0.25));
        assert_close(phi, 0.0);
        assert_vec_close(n, -DVec3::X);
        // Centre: nearest face is X (smallest half extent), + side.
        let (phi, n) = b.phi_with_normal(DVec3::ZERO);
        assert_close(phi, -1.0);
        assert_vec_close(n, DVec3::X);
    }

    #[test]
    fn box_inertia_matches_mass_over_twelve_full_extents() {
        // Half extents (1,2,3) -> full extents (2,4,6); M = 12 kg.
        // Ix = 12/12 * (4^2 + 6^2) = 52, Iy = 2^2 + 6^2 = 40,
        // Iz = 2^2 + 4^2 = 20.
        let i = sharp_box([1.0, 2.0, 3.0])
            .inertia_diagonal_kg_m2(12.0)
            .unwrap();
        assert_eq!(i, [52.0, 40.0, 20.0]);
        assert_close(sharp_box([1.0, 2.0, 3.0]).volume_m3().unwrap(), 48.0);
    }

    #[test]
    fn box_margin_clamps_to_smallest_half_extent_and_shrinks_core() {
        let b = RigidShape::Box {
            half_extents_m: [1.0, 2.0, 3.0],
            margin_m: 5.0, // requested beyond the smallest half extent
        };
        assert_eq!(b.margin_m(), 1.0);
        assert_eq!(b.core_half_extents_m(), Some([0.0, 1.0, 2.0]));
        // A margin inside the bound is kept as requested.
        let b2 = RigidShape::Box {
            half_extents_m: [1.0, 2.0, 3.0],
            margin_m: 0.25,
        };
        assert_eq!(b2.margin_m(), 0.25);
        assert_eq!(b2.core_half_extents_m(), Some([0.75, 1.75, 2.75]));
        // Faces stay at the half extents whatever the margin: a point
        // 0.5 beyond the +X face has phi 0.5.
        let (phi, n) = b2.phi_with_normal(DVec3::new(1.5, 0.0, 0.0));
        assert_close(phi, 0.5);
        assert_vec_close(n, DVec3::X);
        // Corners are rounded by the margin: along the (1,1,1)
        // diagonal the surface is the core corner (0.75,1.75,2.75)
        // plus margin along the diagonal, so phi there is 0 and the
        // sharp corner (1,2,3) is outside by |(.25,.25,.25)| - .25.
        let diag = DVec3::new(1.0, 1.0, 1.0).normalize();
        let surface = DVec3::new(0.75, 1.75, 2.75) + diag * 0.25;
        assert_close(b2.phi_with_normal(surface).0, 0.0);
        assert_close(
            b2.phi_with_normal(DVec3::new(1.0, 2.0, 3.0)).0,
            0.25 * 3.0_f64.sqrt() - 0.25,
        );
        // Support in the diagonal direction is that surface point:
        // core support + margin * direction.
        assert_vec_close(b2.support(diag).unwrap(), surface);
        assert_vec_close(b2.support_core(diag).unwrap(), DVec3::new(0.75, 1.75, 2.75));
        // Inside depth still measures to the face: centre depth is
        // the smallest half extent, margin or not.
        assert_close(b2.phi_with_normal(DVec3::ZERO).0, -1.0);
    }

    #[test]
    fn box_support_corners_and_ties() {
        let b = sharp_box([1.0, 2.0, 3.0]);
        assert_vec_close(
            b.support(DVec3::new(1.0, -1.0, 0.5)).unwrap(),
            DVec3::new(1.0, -2.0, 3.0),
        );
        // A zero component ties to the positive face.
        assert_vec_close(
            b.support(DVec3::new(0.0, -1.0, 0.0)).unwrap(),
            DVec3::new(1.0, -2.0, 3.0),
        );
        // Sharp box: core support is the support.
        assert_eq!(
            b.support_core(DVec3::new(-1.0, 1.0, -1.0)),
            b.support(DVec3::new(-1.0, 1.0, -1.0))
        );
    }

    #[test]
    fn capsule_phi_side_caps_and_inside() {
        let c = RigidShape::Capsule {
            radius_m: 0.5,
            half_height_m: 1.0,
        };
        // Side: projection lands mid-segment.
        let (phi, n) = c.phi_with_normal(DVec3::new(1.5, 0.25, 0.0));
        assert_close(phi, 1.0);
        assert_vec_close(n, DVec3::X);
        // Cap: projection clamps to the segment end (0,1,0);
        // p - q = (0, 1, 0), phi = 1 - 0.5.
        let (phi, n) = c.phi_with_normal(DVec3::new(0.0, 2.0, 0.0));
        assert_close(phi, 0.5);
        assert_vec_close(n, DVec3::Y);
        // Cap diagonal: p - q = (0.3, 0.4, 0), |.| = 0.5, on surface.
        let (phi, n) = c.phi_with_normal(DVec3::new(0.3, 1.4, 0.0));
        assert_close(phi, 0.0);
        assert_vec_close(n, DVec3::new(0.6, 0.8, 0.0));
        // Inside, off-axis.
        let (phi, n) = c.phi_with_normal(DVec3::new(0.25, -0.5, 0.0));
        assert_close(phi, -0.25);
        assert_vec_close(n, DVec3::X);
        // On the core segment: phi = -radius, normal is the +X fallback.
        let (phi, n) = c.phi_with_normal(DVec3::new(0.0, 0.5, 0.0));
        assert_close(phi, -0.5);
        assert_vec_close(n, DVec3::X);
        // Zero half-height capsule is exactly its sphere.
        let z = RigidShape::Capsule {
            radius_m: 0.5,
            half_height_m: 0.0,
        };
        assert_eq!(
            z.phi_with_normal(DVec3::new(0.0, 1.5, 0.0)),
            sphere(0.5).phi_with_normal(DVec3::new(0.0, 1.5, 0.0))
        );
    }

    #[test]
    fn capsule_support_and_volume() {
        let c = RigidShape::Capsule {
            radius_m: 0.5,
            half_height_m: 1.0,
        };
        // Sideways: core support is a segment end (tie to +Y), plus
        // margin along +X. phi of the support point is 0.
        let s = c.support(DVec3::X).unwrap();
        assert_vec_close(s, DVec3::new(0.5, 1.0, 0.0));
        assert_close(c.phi_with_normal(s).0, 0.0);
        // Along the axis: the cap tip.
        assert_vec_close(c.support(DVec3::Y).unwrap(), DVec3::new(0.0, 1.5, 0.0));
        assert_vec_close(c.support(-DVec3::Y).unwrap(), DVec3::new(0.0, -1.5, 0.0));
        assert_eq!(c.margin_m(), 0.5);
        // Volume: cylinder pi r^2 (2h) + sphere 4/3 pi r^3.
        assert_close(
            c.volume_m3().unwrap(),
            std::f64::consts::PI * 0.25 * (2.0 + 4.0 / 3.0 * 0.5),
        );
    }

    #[test]
    fn capsule_inertia_matches_slice_integration() {
        // Independent check: integrate horizontal disks (Simpson,
        // deterministic) instead of the cylinder+hemisphere split.
        // A disk at height y with radius a(y) and mass dm contributes
        // (1/2) dm a^2 about Y and ((1/4) a^2 + y^2) dm about X.
        let (r, h, mass) = (0.5_f64, 1.0_f64, 3.0_f64);
        let c = RigidShape::Capsule {
            radius_m: r,
            half_height_m: h,
        };
        let volume = c.volume_m3().unwrap();
        let density = mass / volume;
        let n = 20_000usize; // even, for Simpson
        let (y0, y1) = (-(h + r), h + r);
        let dy = (y1 - y0) / n as f64;
        let (mut ix, mut iy) = (0.0_f64, 0.0_f64);
        for i in 0..=n {
            let y = y0 + dy * i as f64;
            let over = (y.abs() - h).max(0.0);
            let a_sq = (r * r - over * over).max(0.0);
            let dm = density * std::f64::consts::PI * a_sq * dy;
            let w = if i == 0 || i == n {
                1.0 / 3.0
            } else if i % 2 == 1 {
                4.0 / 3.0
            } else {
                2.0 / 3.0
            };
            iy += w * 0.5 * dm * a_sq;
            ix += w * dm * (0.25 * a_sq + y * y);
        }
        let diag = c.inertia_diagonal_kg_m2(mass).unwrap();
        assert_eq!(diag[0], diag[2], "transverse axes agree by symmetry");
        assert!(
            (diag[0] - ix).abs() <= 2e-5 * ix,
            "Ix: formula {}, slice integration {ix}",
            diag[0]
        );
        assert!(
            (diag[1] - iy).abs() <= 2e-5 * iy,
            "Iy: formula {}, slice integration {iy}",
            diag[1]
        );
        // Zero half-height capsule inertia is the solid sphere's.
        let z = RigidShape::Capsule {
            radius_m: r,
            half_height_m: 0.0,
        };
        let zi = z.inertia_diagonal_kg_m2(mass).unwrap();
        for v in zi {
            assert_close(v, 0.4 * mass * r * r);
        }
    }

    #[test]
    fn plane_phi_support_and_unbounded_queries() {
        // Non-unit normal: surface is 2y = 2, i.e. y = 1; solid below.
        let p = RigidShape::Plane {
            normal: [0.0, 2.0, 0.0],
            offset_m: 2.0,
        };
        let (phi, n) = p.phi_with_normal(DVec3::new(5.0, 3.0, -7.0));
        assert_close(phi, 2.0);
        assert_vec_close(n, DVec3::Y);
        assert_close(p.phi_with_normal(DVec3::new(0.0, 1.0, 0.0)).0, 0.0);
        assert_close(p.phi_with_normal(DVec3::ZERO).0, -1.0);
        assert_eq!(p.margin_m(), 0.0);
        // Reference point / centre of mass: foot of the origin.
        assert_vec_close(p.center_of_mass(), DVec3::Y);
        assert_eq!(p.bounding_box(), None);
        assert_eq!(p.core_bounding_box(), None);
        assert_eq!(
            p.bounding_box_transformed(DVec3::ZERO, DQuat::IDENTITY),
            None
        );
        assert_eq!(p.volume_m3(), None);
        assert_eq!(p.inertia_diagonal_kg_m2(1.0), None);
        // Support: into the solid ties everywhere -> reference point;
        // tangential or outward is unbounded.
        assert_vec_close(p.support(-DVec3::Y).unwrap(), DVec3::Y);
        assert_vec_close(p.support(DVec3::ZERO).unwrap(), DVec3::Y);
        assert_eq!(p.support(DVec3::Y), None);
        assert_eq!(p.support(DVec3::X), None);
        assert_eq!(p.support(DVec3::new(1.0, -1.0, 0.0)), None);
    }

    #[test]
    fn bounding_boxes_core_plus_margin_and_transformed() {
        let s = sphere(2.0);
        let b = s.bounding_box().unwrap();
        assert_vec_close(b.min, DVec3::splat(-2.0));
        assert_vec_close(b.max, DVec3::splat(2.0));
        // Sphere core is a point: core box is degenerate at the centre,
        // and core expanded by the margin is the full box.
        let core = s.core_bounding_box().unwrap();
        assert_vec_close(core.min, DVec3::ZERO);
        assert_vec_close(core.max, DVec3::ZERO);
        assert_eq!(core.expanded(s.margin_m()), b);

        let c = RigidShape::Capsule {
            radius_m: 0.5,
            half_height_m: 1.0,
        };
        let b = c.bounding_box().unwrap();
        assert_vec_close(b.min, DVec3::new(-0.5, -1.5, -0.5));
        assert_vec_close(b.max, DVec3::new(0.5, 1.5, 0.5));
        let core = c.core_bounding_box().unwrap();
        assert_vec_close(core.min, DVec3::new(0.0, -1.0, 0.0));
        assert_vec_close(core.max, DVec3::new(0.0, 1.0, 0.0));
        assert_eq!(core.expanded(c.margin_m()), b);

        let bx = RigidShape::Box {
            half_extents_m: [1.0, 2.0, 3.0],
            margin_m: 0.25,
        };
        let b = bx.bounding_box().unwrap();
        assert_vec_close(b.size(), DVec3::new(2.0, 4.0, 6.0));
        assert_vec_close(b.center(), DVec3::ZERO);
        let core = bx.core_bounding_box().unwrap();
        assert_vec_close(core.max, DVec3::new(0.75, 1.75, 2.75));
        assert_eq!(core.expanded(bx.margin_m()), b);
        assert!(b.contains(DVec3::new(1.0, -2.0, 3.0)));
        assert!(!b.contains(DVec3::new(1.1, 0.0, 0.0)));

        // Transformed: a quarter turn about Z swaps the box's X/Y
        // extents; translation moves the centre.
        let rot = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
        let moved = bx
            .bounding_box_transformed(DVec3::new(10.0, 0.0, 0.0), rot)
            .unwrap();
        assert_vec_close(moved.center(), DVec3::new(10.0, 0.0, 0.0));
        assert_vec_close(moved.size(), DVec3::new(4.0, 2.0, 6.0));
        // A translated sphere's box is the sphere box at the position.
        let moved = s
            .bounding_box_transformed(DVec3::new(1.0, 2.0, 3.0), DQuat::IDENTITY)
            .unwrap();
        assert_vec_close(moved.min, DVec3::new(-1.0, 0.0, 1.0));
        assert_vec_close(moved.max, DVec3::new(3.0, 4.0, 5.0));
    }

    #[test]
    fn support_points_lie_on_the_surface_and_maximise() {
        // Spot-check support against phi (support point has phi 0)
        // and against candidate surface points (none beats it along
        // the direction), for every bounded shape, margin included.
        let shapes = [
            sphere(1.3),
            sharp_box([1.0, 2.0, 3.0]),
            RigidShape::Box {
                half_extents_m: [1.0, 2.0, 3.0],
                margin_m: 0.4,
            },
            RigidShape::Capsule {
                radius_m: 0.5,
                half_height_m: 1.0,
            },
        ];
        let directions = [
            DVec3::X,
            -DVec3::Y,
            DVec3::new(1.0, 2.0, 3.0),
            DVec3::new(-2.0, 0.5, 1.0),
            DVec3::new(0.3, -1.0, -0.7),
        ];
        for shape in shapes {
            for dir in directions {
                let s = shape.support(dir).unwrap();
                let phi = shape.phi_with_normal(s).0;
                assert!(
                    phi.abs() <= 1e-12,
                    "{shape:?} support {s} in {dir} has phi {phi}"
                );
                // Core + margin decomposition of the support point.
                let core = shape.support_core(dir).unwrap();
                assert_vec_close(s, core + dir.normalize() * shape.margin_m());
                // No point of a deterministic surface-ish sample beats
                // the support point along the direction: sample the
                // bounding box grid, keep points inside the shape.
                let bb = shape.bounding_box().unwrap();
                for i in 0..=4 {
                    for j in 0..=4 {
                        for k in 0..=4 {
                            let p = bb.min
                                + bb.size()
                                    * DVec3::new(i as f64 / 4.0, j as f64 / 4.0, k as f64 / 4.0);
                            if shape.phi_with_normal(p).0 <= 0.0 {
                                assert!(
                                    dir.dot(p) <= dir.dot(s) + 1e-12,
                                    "{shape:?}: interior {p} beats support {s} in {dir}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn zero_and_non_finite_directions_and_bad_mass() {
        for shape in [
            sphere(1.0),
            sharp_box([1.0, 2.0, 3.0]),
            RigidShape::Capsule {
                radius_m: 0.5,
                half_height_m: 1.0,
            },
        ] {
            // Zero direction: the centre of mass, both supports.
            assert_vec_close(shape.support(DVec3::ZERO).unwrap(), DVec3::ZERO);
            assert_vec_close(shape.support_core(DVec3::ZERO).unwrap(), DVec3::ZERO);
            assert_vec_close(shape.center_of_mass(), DVec3::ZERO);
            assert_eq!(shape.support(DVec3::new(f64::NAN, 0.0, 0.0)), None);
            assert_eq!(shape.support_core(DVec3::splat(f64::INFINITY)), None);
            // Zero mass: zero inertia; bad mass: None.
            assert_eq!(shape.inertia_diagonal_kg_m2(0.0), Some([0.0, 0.0, 0.0]));
            assert_eq!(shape.inertia_diagonal_kg_m2(-1.0), None);
            assert_eq!(shape.inertia_diagonal_kg_m2(f64::NAN), None);
        }
    }
}
