//! Display mesh builder (<= 200k tris), diverging Cp colormap, CPU RK2 streamlines,
//! mid-span velocity slice, and CPU ray-cast picking (AABB + Moller-Trumbore).
//!
//! The colours and picked Cp values come from saved run data only:
//! a list of `(x, cp)` pairs in Selig order (upper TE -> LE -> lower
//! TE). This module holds no solver logic. Streamlines and the
//! mid-span slice are display aids fed by the saved angle of attack
//! and lift coefficient; they are not saved data.

use blackbird_core::aircraft::{AircraftAssembly, ComponentKind, ComponentParams, EngineKind};
use blackbird_core::Airfoil;
use blackbird_live::{LiveFieldSnapshot, LiveFrame};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::sync::Arc;

pub const MAX_DISPLAY_TRIS: usize = 200_000;
/// Wireframe triangle budget for the display snapshot. Each edge is a
/// camera-facing ribbon of six vertices, so this costs `MAX_WIRE_TRIS * 18`
/// vertices; above it the wireframe is truncated and `wireframe_note` says so.
pub const MAX_WIRE_TRIS: usize = 12_000;
pub const MAX_STREAMLINES: usize = 200;
pub const MAX_STREAMLINE_PTS: usize = 200;

/// Default exaggeration applied to nodal *displacement* (never to the absolute
/// position) in the structural display.
///
/// The default is 1.0, i.e. the true deflection: a factor baked into the
/// renderer makes every picture look more flexible than the model is. The view
/// exposes it as a slider and the colour-bar label always states the factor in
/// force, so an exaggerated picture can never be mistaken for a true one.
pub const DEFAULT_DISPLACEMENT_EXAGGERATION: f32 = 1.0;

/// Drawn beam skin radius as a fraction of the mean element length.
const DISPLAY_SKIN_FRACTION: f32 = 0.35;
/// Cap on the drawn skin radius as a fraction of the whole member length, so a
/// two-element mesh does not render as a barrel.
const DISPLAY_SKIN_MAX_OF_LENGTH: f32 = 0.06;

/// Radius of the drawn beam skin for a member of `total_len` split into
/// elements of `mean_elem_len`. Kept small enough that the drawn tube never
/// grows past a few percent of the member length.
fn display_skin_radius(mean_elem_len: f32, total_len: f32) -> f32 {
    let by_element = DISPLAY_SKIN_FRACTION * mean_elem_len;
    let by_member = DISPLAY_SKIN_MAX_OF_LENGTH * total_len;
    by_element.min(by_member).max(MIN_BBOX_EXTENT)
}

/// Smallest allowed bounding-box side, so a degenerate (flat) part still has a
/// usable AABB for picking and camera framing.
const MIN_BBOX_EXTENT: f32 = 1e-3;

/// Smallest shadow-receiver half-extent and drop below the model [m].
///
/// Both exist for geometry, not physics: the receiver is a quad that has to have
/// a non-zero area to receive a shadow and sits just under the model so it does
/// not z-fight with it. A model whose own footprint is a line or a point would
/// otherwise produce a zero-area quad and no shadow at all.
const MIN_GROUND_RECEIVER_HALF_M: f32 = 1.0e-3;
const MIN_GROUND_RECEIVER_DROP_M: f32 = 1.0e-5;

/// Below this field span a contour has no ramp position to show, and the caller
/// draws the ramp's midpoint instead.
///
/// It is compared against a data range, not divided by, so the value only has to
/// separate "the field has a range" from "every sample is equal" - a denormal
/// range is not one a contour can resolve.
const COLOUR_SPAN_MIN: f32 = 1.0e-12;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
    /// Surface class, carried in a channel that nothing else uses.
    ///
    /// `x` is `0.0` for a modelled body and `1.0` for the environment (the
    /// ground quad or the terrain). The shader chooses the procedural texture's
    /// frequency from this: a material's wear pattern should have a consistent
    /// cell count across the *body*, while the ground's should have one across
    /// the *scene*. A single scene-wide frequency cannot do both ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â a 240 m
    /// terrain and a 6 m wing in one scene differ by 40x ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â so the two classes are
    /// separated here. `y` is reserved and currently always `0.0`.
    ///
    /// This was a `uv` channel holding world/chord coordinates that no code
    /// read; the positions it stored were already in `pos`.
    pub surface: [f32; 2],
    /// Packed PBR params.
    ///
    /// `x` metallic, `y` roughness, `z` dirt amount, and `w` the **unlit
    /// data flag**: `1.0` means the stored colour is a measured field (Cp,
    /// von Mises, temperature) and must be shown without procedural wear,
    /// dirt, specular or a tone curve, so the colour bar stays truthful.
    /// `0.0` is modelled geometry, which gets the full material shader.
    pub pbr: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RibbonVertex {
    pub pos: [f32; 3],
    pub tangent: [f32; 3],
    pub side: f32,
    pub color: [f32; 4],
}

/// What the scalar under the cursor means, so the readout never shows a
/// pressure-coefficient relation for a stress or temperature field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickQuantity {
    /// A pressure coefficient: `Cp = 1 - (V / V_inf)^2`.
    PressureCoefficient,
    /// Any other scalar (speed, stress, temperature): shown as a raw value.
    Scalar,
}

#[derive(Clone, Debug)]
pub struct PickHit {
    pub point: Vec3,
    /// Scalar at the hit, in the units of the current colour bar.
    pub value: f32,
    /// `|V| / V_inf` when the scalar is a pressure coefficient and the
    /// Bernoulli relation applies, otherwise `None`.
    pub speed_ratio: Option<f32>,
    pub quantity: PickQuantity,
    /// Aircraft component the hit triangle belongs to, when the snapshot
    /// carries an assembly. `None` for a section-only view. A non-wing
    /// body carries no Cp, so its hit reports the component and the
    /// point, never a pressure coefficient it does not have.
    pub component: Option<String>,
}

/// Where a drawn body's placement came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacementSource {
    /// The scene declares the placement (an engine `position`).
    Declared,
    /// The scene declares no placement for this component; the view
    /// derived one from the assembly by the convention documented on
    /// [`build_display_snapshot_with_assembly`]. The assembly note
    /// names every body placed this way.
    DerivedDefault,
    /// The wing itself: the reference body every other placement is
    /// measured from, drawn where it has always been drawn.
    Reference,
}

/// One named body in a multi-body [`DisplaySnapshot`]: a wing, fuselage,
/// nacelle or engine housing drawn from an aircraft assembly.
///
/// Component identity is preserved (name, kind, material, placement
/// source and the body's own bounds and buffer ranges) so selections
/// and materials can address a body instead of a merged blob. The
/// ranges index `mesh_vertices` / `mesh_indices` / `pick_tris` of the
/// owning snapshot.
#[derive(Clone, Debug)]
pub struct DisplayBody {
    pub name: String,
    pub kind: ComponentKind,
    pub material: Option<String>,
    pub placement: PlacementSource,
    pub bbox_min: Vec3,
    pub bbox_max: Vec3,
    pub vertex_range: std::ops::Range<usize>,
    pub index_range: std::ops::Range<usize>,
    pub pick_tri_range: std::ops::Range<usize>,
}

#[derive(Clone, Debug)]
pub struct DisplaySnapshot {
    pub version: u64,
    pub mesh_vertices: Vec<MeshVertex>,
    pub mesh_indices: Vec<u32>,
    pub wire_vertices: Vec<RibbonVertex>,
    pub grid_vertices: Vec<RibbonVertex>,
    pub stream_vertices: Vec<RibbonVertex>,
    pub slice_vertices: Vec<MeshVertex>,
    pub slice_indices: Vec<u32>,
    /// Model bounds. The ground is appended *after* these are taken, so this
    /// box is the body, not the scene.
    pub bbox_min: Vec3,
    pub bbox_max: Vec3,
    /// Span of the ground receiver (the terrain, when the case has one, or the
    /// shadow-catcher quad), metres ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â measured from the emitted vertices, so it
    /// is whatever was actually drawn rather than a re-derived guess.
    ///
    /// The shader derives the ground's procedural texture cell size from this.
    /// A body and its ground cannot share a texel density ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â a 6 m wing over a
    /// 240 m terrain differ by 40x ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â so the two scales travel separately and
    /// this is the only place the scene side is known.
    pub ground_extent_m: f32,
    /// Bounds of the ground receiver as drawn: the terrain when the case has
    /// one, otherwise the shadow-catcher quad. `None` when nothing was appended.
    ///
    /// The light frustum was fitted to `bbox` plus a quad *derived* from `bbox`,
    /// which is the model's own height. A 6 m wing at 30 m over a 90 m terrain
    /// put the real ground far outside that box, so the terrain sampled the
    /// shadow map outside [0,1] and the relief lost its shadow. Reporting the
    /// receiver's measured bounds is the one authority for where it actually is.
    pub ground_bounds: Option<(Vec3, Vec3)>,
    pub pick_positions: Vec<[f32; 3]>,
    /// Per pick vertex, the index into [`Self::bodies`] it belongs to.
    /// Parallel to `pick_positions`; `None` when the view has no assembly.
    pub pick_body: Vec<Option<u32>>,
    pub pick_cp: Vec<f32>,
    pub pick_tris: Vec<[u32; 3]>,
    /// Meaning of `pick_cp`, used for the hover/tooltip readout.
    pub pick_quantity: PickQuantity,
    /// `(drawn, total)` triangles when the wireframe vertex budget cut the mesh
    /// short. `None` means every triangle was drawn; a view that silently drops
    /// edges makes a coarse mesh look clean.
    pub wire_truncated: Option<(usize, usize)>,
    /// `(drawn, total)` triangles when the *surface* budget
    /// ([`MAX_DISPLAY_TRIS`]) cut the mesh short. `None` means the surface is
    /// the whole mesh.
    ///
    /// This is separate from [`Self::wire_truncated`] because the wireframe
    /// budget is far smaller, so the wireframe note always fired first and
    /// reported the *already truncated* surface count as if it were the mesh's
    /// total: a 300,000-triangle mesh read "of 200,000". The surface can be cut
    /// on its own if the wireframe is switched off, and then nothing said so.
    pub surface_truncated: Option<(usize, usize)>,
    /// Why the drawn planform is not the planform the scene asked for, when it
    /// is not. `None` means the sheet is the model's own span and chords.
    ///
    /// A wing the assembly describes (10 m span, 1.5 m root, 1.0 m tip) used to
    /// be drawn as a 2 m constant-chord slab, so the view showed an aeroplane
    /// nobody had asked for and said nothing. Any substitution now carries its
    /// reason here and the view prints it.
    pub planform_note: Option<String>,
    /// Why there is no schematic flow field, when the caller had no lift
    /// coefficient to seed one with.
    ///
    /// The streamlines and the mid-span slice are a display aid built from a
    /// bound-vortex model whose strength is cl/2; they are not a solved field
    /// even when a run supplies the cl. With no run at all there is no
    /// coefficient, and drawing a uniform freestream through a wing at 5 deg
    /// shows a flow the wing does not have. In that case both buffers are
    /// empty and this says why, so the two toggles can name the reason instead
    /// of silently doing nothing.
    pub flow_note: Option<String>,
    /// Named bodies drawn from an aircraft assembly (wing first, then
    /// fuselage / nacelle / engine components in scene order). Empty
    /// for a section-only view, which is exactly the old behaviour.
    pub bodies: Vec<DisplayBody>,
    /// Which assembly components are drawn, which placements are
    /// derived defaults, how the propeller is represented, and which
    /// components were skipped and why. `None` with no assembly.
    pub assembly_note: Option<String>,
    /// How high the model is drawn above the terrain, and whether that
    /// height is the scene's stated flight height or a labelled
    /// derived display default. `None` with no terrain: a scene with
    /// no ground description keeps the exact wing-only view, model at
    /// the origin over the shadow-catcher quad.
    pub terrain_note: Option<String>,
    /// Vertical offset applied to every model buffer (mesh, pick,
    /// wireframe, streamlines, slice, body bounds) so the wing plane
    /// sits at the flight height above the terrain datum (y = 0, the
    /// height the orographic decay is evaluated at). Zero with no
    /// terrain, and zero for a stated contact height.
    pub model_lift_m: f32,
    /// Terrain height under the model centre, in display y. `None`
    /// with no terrain. Initial framing and the shadow frustum union
    /// this ground point with the model box, so a model at a stated
    /// 30 m is first shown with the ground it flies over, not alone
    /// in the sky; `bbox_min/max` stay the model alone.
    pub ground_y_below_model_m: Option<f32>,
}

impl DisplaySnapshot {
    /// Bounds the camera should frame: the model, plus the ground under it.
    ///
    /// `bbox` deliberately excludes the ground, because the ground is a receiver
    /// and not part of the body. That is right for shading and picking, and it
    /// was wrong for framing only while the ground was a finite shadow-catcher
    /// quad: framing the wing then left the quad outside the frame and showed a
    /// body floating on nothing.
    ///
    /// The ground is a terrain mesh now (240 m across in the render cases), and
    /// it fills the background of any downward view on its own, so the frame is
    /// the *model* plus a window of `GROUND_WINDOW_APRON` of the model's
    /// half-diagonal all round. Ground is taken into the box only while it lies
    /// inside that window: a wing almost touching down brings the terrain (and
    /// its shadow) into frame, while a wing at 30 m does not drag the whole
    /// clearance into the box.
    ///
    /// The window is a fraction of the *model*, never of the clearance.
    /// `OrbitCamera::frame_bounds` fits a sphere, so scaling it by the gap
    /// measured 19 m of radius for a 3 m half-span and drew a 6 m wing at 20 m
    /// over 240 m of terrain as a 12 %-high speck with its span on the top edge
    /// (`cases/wing_gust_wind_re1e6`, `cases/wing_over_hills`). A frame that
    /// grows with altitude cannot have the model as its subject.
    pub fn framing_bounds(&self) -> (Vec3, Vec3) {
        let (mut lo, mut hi) = (self.bbox_min, self.bbox_max);
        let Some((glo, ghi)) = self.ground_bounds else {
            return (lo, hi);
        };
        // Horizontal half-extent of the model, and its half-diagonal, which sets
        // the window round it in every direction.
        let half_x = 0.5 * (hi.x - lo.x).abs();
        let half_z = 0.5 * (hi.z - lo.z).abs();
        let model_half = (half_x * half_x + half_z * half_z).sqrt().max(0.5);
        let window = GROUND_WINDOW_APRON * model_half;
        let reach_x = half_x.max(0.5) + window;
        let reach_z = half_z.max(0.5) + window;
        let cx = 0.5 * (lo.x + hi.x);
        let cz = 0.5 * (lo.z + hi.z);
        lo.x = lo.x.min(cx - reach_x);
        hi.x = hi.x.max(cx + reach_x);
        lo.z = lo.z.min(cz - reach_z);
        hi.z = hi.z.max(cz + reach_z);
        // The lowest ground *inside the window* below the model, and the highest
        // inside it above. `max`/`min` against the window edge is the whole rule:
        // ground further away than that stays out of the box and is still drawn.
        lo.y = lo.y.min(glo.y.max(lo.y - window));
        hi.y = hi.y.max(ghi.y.min(hi.y + window));
        (lo, hi)
    }

    /// The sentence the view shows when the drawn wing is not the scene's wing.
    pub fn planform_warning(&self) -> Option<&str> {
        self.planform_note.as_deref()
    }

    /// Appends a sentence to the view's single note channel.
    ///
    /// The panel and the log both read `planform_note`; a second channel would
    /// be a second thing to keep in step. `display_parts` reports the bodies it
    /// could not draw here, so a picture missing a nacelle says why.
    pub fn push_view_note(&mut self, note: String) {
        self.planform_note = Some(match self.planform_note.take() {
            Some(first) => format!("{first} {note}"),
            None => note,
        });
    }

    /// The sentence the view shows when the wireframe is incomplete.
    pub fn wireframe_note(&self) -> Option<String> {
        self.wire_truncated.map(|(drawn, total)| {
            format!(
                "Wireframe shows {drawn} of {total} triangles (vertex budget; raise it in Options)"
            )
        })
    }

    /// The sentence the view shows when the *surface itself* is incomplete.
    pub fn surface_note(&self) -> Option<String> {
        self.surface_truncated.map(|(drawn, total)| {
            let missing = total.saturating_sub(drawn);
            format!(
                "Surface shows {drawn} of {total} triangles ({missing} omitted by the display \
                 budget, {:.1}% of the mesh); the solve used the whole mesh",
                100.0 * missing as f64 / total.max(1) as f64
            )
        })
    }

    /// Every truncation sentence, in the order the view should show them.
    pub fn truncation_notes(&self) -> Vec<String> {
        [self.surface_note(), self.wireframe_note()]
            .into_iter()
            .flatten()
            .collect()
    }

    /// The assembly sentence: drawn components, derived placements,
    /// propeller representation and skipped components.
    pub fn assembly_note(&self) -> Option<&str> {
        self.assembly_note.as_deref()
    }

    /// The terrain sentence: stated or derived flight height, terrain
    /// peak, and any intersection the stated case itself implies.
    pub fn terrain_note(&self) -> Option<&str> {
        self.terrain_note.as_deref()
    }

    /// Bounds for the first framing of a scene: the model box, unioned
    /// with the ground point under the model when the case carries a
    /// terrain, so the separation the scene states is visible instead
    /// of the model floating in an empty frame. With no terrain this
    /// is exactly the model box. The Frame Model action keeps using
    /// `bbox_min/max` (the model alone) on purpose.
    pub fn initial_frame_bounds(&self) -> (Vec3, Vec3) {
        match self.ground_y_below_model_m {
            Some(ground_y) => (
                Vec3::new(
                    self.bbox_min.x,
                    self.bbox_min.y.min(ground_y),
                    self.bbox_min.z,
                ),
                Vec3::new(
                    self.bbox_max.x,
                    self.bbox_max.y.max(ground_y),
                    self.bbox_max.z,
                ),
            ),
            None => (self.bbox_min, self.bbox_max),
        }
    }

    /// Why the schematic flow field is absent, if it is.
    pub fn flow_note(&self) -> Option<&str> {
        self.flow_note.as_deref()
    }

    /// Drop the schematic streamlines and mid-span slice, recording the reason.
    ///
    /// The flow those lines draw comes from `cl/2` of bound circulation. When the
    /// caller has no solved `cl` - a scene opened without a run - there is no
    /// strength to put in the model, and the buffer that results is a uniform
    /// freestream passing through a wing at incidence: a picture of a flow field
    /// that neither the solver nor a run produced. Emptying it and saying why is
    /// the honest answer; the alternative is a toggle that shows fabricated air.
    pub fn drop_schematic_flow(&mut self, why: &str) {
        self.stream_vertices.clear();
        self.slice_vertices.clear();
        self.slice_indices.clear();
        self.flow_note = Some(why.to_string());
    }
}

/// One 256-row RGBA ramp supplied by a loaded mod `asset_pack` capability.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModLut {
    /// Extension that supplied the ramp, e.g. `user.paint`.
    pub ext_id: String,
    /// The capability's declaration id, e.g. `rainbow` (address
    /// `asset_pack:<ext_id>.<decl_id>`).
    pub decl_id: String,
    rows: [[u8; 4]; 256],
}

/// A scalar-to-colour ramp: one of the three built-in maps or a 256-row LUT a
/// loaded mod supplied.
///
/// The associated constants keep the old spelling (`ColorMap::Viridis`, ...)
/// at every call site. A mod LUT owns its table, so `ColorMap` is no longer
/// `Copy`; [`ColorMap::from_mod_lut`] is the only constructor for one and
/// refuses any row count but 256. The colour lookup for a mod ramp is the same
/// rule an overlay's own `colormap_lut` uses: the 256 rows are the ramp, and a
/// scalar truncates to a row index (`(t * 255) as usize`), so the host never
/// interpolates a table the mod already filled in. `name()` names the mod the
/// ramp came from; a project file still spells only the built-in maps
/// ([`ColorMap::builtin_project_str`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ColorMap {
    kind: ColorMapKind,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BuiltinColorMap {
    Viridis,
    Turbo,
    BlueWhiteRed,
}

impl BuiltinColorMap {
    fn name(self) -> &'static str {
        match self {
            BuiltinColorMap::Viridis => "Viridis",
            BuiltinColorMap::Turbo => "Turbo",
            BuiltinColorMap::BlueWhiteRed => "Blue-White-Red",
        }
    }

    fn project_str(self) -> &'static str {
        match self {
            BuiltinColorMap::Viridis => "viridis",
            BuiltinColorMap::Turbo => "turbo",
            BuiltinColorMap::BlueWhiteRed => "blue_white_red",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum ColorMapKind {
    Builtin(BuiltinColorMap),
    Mod(Arc<ModLut>),
}

#[allow(non_upper_case_globals)]
impl ColorMap {
    pub const Viridis: ColorMap = ColorMap {
        kind: ColorMapKind::Builtin(BuiltinColorMap::Viridis),
    };
    pub const Turbo: ColorMap = ColorMap {
        kind: ColorMapKind::Builtin(BuiltinColorMap::Turbo),
    };
    pub const BlueWhiteRed: ColorMap = ColorMap {
        kind: ColorMapKind::Builtin(BuiltinColorMap::BlueWhiteRed),
    };

    /// Builds a colour ramp from a mod's 256 RGBA rows.
    ///
    /// Refuses any row count but 256 naming the ramp and the count: the pack
    /// validator already enforces 256 at load, and this is the second
    /// authority so a caller cannot build a short ramp by hand.
    pub fn from_mod_lut(ext_id: &str, decl_id: &str, rows: &[[u8; 4]]) -> Result<Self, String> {
        let count = rows.len();
        let table: [[u8; 4]; 256] = rows.try_into().map_err(|_| {
            format!(
                "colour map `{decl_id}` from mod `{ext_id}` has {count} rows: a colour map is \
                 exactly 256 RGBA rows"
            )
        })?;
        Ok(Self {
            kind: ColorMapKind::Mod(Arc::new(ModLut {
                ext_id: ext_id.to_string(),
                decl_id: decl_id.to_string(),
                rows: table,
            })),
        })
    }

    /// Human-readable name; a mod ramp names the mod that supplied it.
    pub fn name(&self) -> String {
        match &self.kind {
            ColorMapKind::Builtin(b) => b.name().to_string(),
            ColorMapKind::Mod(lut) => format!("{} (mod {})", lut.decl_id, lut.ext_id),
        }
    }

    /// The project-file spelling of a built-in ramp; `None` for a mod LUT,
    /// because a project file names only the three built-in maps.
    pub fn builtin_project_str(&self) -> Option<&'static str> {
        match &self.kind {
            ColorMapKind::Builtin(b) => Some(b.project_str()),
            ColorMapKind::Mod(_) => None,
        }
    }

    /// True when the ramp is the built-in map for `builtin`.
    pub fn is_builtin(&self, builtin: &ColorMap) -> bool {
        self == builtin
    }

    /// True when the ramp came from a mod rather than the three built-ins.
    pub fn is_mod_lut(&self) -> bool {
        matches!(self.kind, ColorMapKind::Mod(_))
    }

    /// `(ext_id, decl_id)` for a mod ramp; `None` for a built-in.
    pub fn mod_source(&self) -> Option<(&str, &str)> {
        match &self.kind {
            ColorMapKind::Builtin(_) => None,
            ColorMapKind::Mod(lut) => Some((&lut.ext_id, &lut.decl_id)),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ScalarRange {
    pub label: String,
    pub min_val: f32,
    pub max_val: f32,
}

fn lerp_stops(t: f32, stops: &[[f32; 3]]) -> [f32; 4] {
    let tc = t.clamp(0.0, 1.0);
    let n = stops.len() - 1;
    let scaled = tc * (n as f32);
    let idx = (scaled.floor() as usize).min(n - 1);
    let f = scaled - (idx as f32);
    let a = stops[idx];
    let b = stops[idx + 1];
    [
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
        1.0,
    ]
}

pub fn map_scalar(t_01: f32, cmap: &ColorMap) -> [f32; 4] {
    match &cmap.kind {
        ColorMapKind::Builtin(b) => map_builtin(t_01, *b),
        ColorMapKind::Mod(lut) => {
            // The same lookup an overlay's own `colormap_lut` uses: the 256
            // rows are the ramp, so a scalar picks a row directly and the host
            // never interpolates a table the mod already filled in.
            let idx = ((t_01.clamp(0.0, 1.0) * 255.0) as usize).min(255);
            let [r, g, b, a] = lut.rows[idx];
            [
                r as f32 / 255.0,
                g as f32 / 255.0,
                b as f32 / 255.0,
                a as f32 / 255.0,
            ]
        }
    }
}

fn map_builtin(t_01: f32, cmap: BuiltinColorMap) -> [f32; 4] {
    match cmap {
        BuiltinColorMap::Viridis => lerp_stops(
            t_01,
            &[
                [0.267, 0.005, 0.329],
                [0.230, 0.322, 0.545],
                [0.128, 0.567, 0.551],
                [0.369, 0.789, 0.383],
                [0.993, 0.906, 0.144],
            ],
        ),
        // Google's Turbo (Mikhailov 2019), sampled from the published
        // 256-entry sRGB table at 64 uniform stops. The piecewise-linear
        // interpolation below is within 0.0065 of a channel of the full table
        // (Turbo's own 8-bit quantisation is 0.0039), so a rendered gradient
        // is the published map, not an impression of it.
        //
        // The previous five stops matched Turbo at both ends and nowhere in
        // between: at `t = 0.5` they gave `(0.392, 0.910, 0.353)` where Turbo
        // has `(0.644, 0.990, 0.234)` - a much yellower green - and at
        // `t = 0.25` they gave `(0.175, 0.545, 0.875)` where Turbo has
        // `(0.158, 0.736, 0.923)`, too dark and too violet by a visible margin.
        // Five points cannot follow Turbo's curvature (it turns hard twice, at
        // the blue and at the red end), and the orange shoulder is where the
        // error shows. Turbo exists because it is perceptual and CVD-friendly,
        // and a re-spaced approximation loses exactly the properties that
        // justify choosing it over a plain rainbow.
        BuiltinColorMap::Turbo => lerp_stops(
            t_01,
            &[
                [0.18995, 0.07176, 0.23217],
                [0.20860, 0.11802, 0.34607],
                [0.22500, 0.16354, 0.45096],
                [0.23915, 0.20833, 0.54686],
                [0.25107, 0.25237, 0.63374],
                [0.26074, 0.29568, 0.71162],
                [0.26816, 0.33825, 0.78050],
                [0.27334, 0.38008, 0.84037],
                [0.27628, 0.42118, 0.89123],
                [0.27698, 0.46153, 0.93309],
                [0.27543, 0.50115, 0.96594],
                [0.26878, 0.54995, 0.99303],
                [0.25425, 0.58950, 0.99896],
                [0.23288, 0.62923, 0.99202],
                [0.20708, 0.66866, 0.97423],
                [0.17923, 0.70732, 0.94761],
                [0.15173, 0.74472, 0.91416],
                [0.12698, 0.78037, 0.87590],
                [0.10738, 0.81381, 0.83484],
                [0.09532, 0.84455, 0.79299],
                [0.09320, 0.87211, 0.75237],
                [0.10342, 0.89600, 0.71500],
                [0.12733, 0.91701, 0.67627],
                [0.16319, 0.93609, 0.63137],
                [0.20877, 0.95304, 0.58199],
                [0.26180, 0.96765, 0.52981],
                [0.32006, 0.97974, 0.47654],
                [0.38127, 0.98909, 0.42386],
                [0.44321, 0.99551, 0.37345],
                [0.50362, 0.99879, 0.32701],
                [0.56026, 0.99873, 0.28623],
                [0.61088, 0.99514, 0.25280],
                [0.66428, 0.98524, 0.22370],
                [0.70553, 0.97255, 0.21032],
                [0.74617, 0.95593, 0.20406],
                [0.78563, 0.93579, 0.20336],
                [0.82333, 0.91253, 0.20663],
                [0.85868, 0.88655, 0.21230],
                [0.89112, 0.85826, 0.21880],
                [0.92004, 0.82806, 0.22456],
                [0.94489, 0.79634, 0.22800],
                [0.96507, 0.76352, 0.22754],
                [0.98000, 0.73000, 0.22161],
                [0.98986, 0.69382, 0.21043],
                [0.99535, 0.65341, 0.19577],
                [0.99672, 0.60977, 0.17842],
                [0.99419, 0.56386, 0.15918],
                [0.98799, 0.51667, 0.13883],
                [0.97837, 0.46920, 0.11817],
                [0.96555, 0.42241, 0.09798],
                [0.94977, 0.37729, 0.07905],
                [0.93125, 0.33482, 0.06218],
                [0.91024, 0.29599, 0.04814],
                [0.88066, 0.25334, 0.03521],
                [0.85380, 0.22170, 0.02677],
                [0.82399, 0.19182, 0.01966],
                [0.79125, 0.16368, 0.01387],
                [0.75556, 0.13731, 0.00942],
                [0.71692, 0.11268, 0.00629],
                [0.67535, 0.08980, 0.00449],
                [0.63082, 0.06868, 0.00401],
                [0.58336, 0.04931, 0.00486],
                [0.53295, 0.03169, 0.00705],
                [0.47960, 0.01583, 0.01055],
            ],
        ),
        BuiltinColorMap::BlueWhiteRed => lerp_stops(
            t_01,
            &[
                [0.12, 0.28, 0.92],
                [1.00, 1.00, 1.00],
                [1.00, 0.25, 0.18],
            ],
        ),
    }
}

/// Builds a subtle ground grid on `y_plane`, and an RGB XYZ axes triad.
///
/// **The triad stands on the ground beside the model, not at the scene origin.**
/// It used to fire from `(0, y, 0)`, which for every wing in this repo is the root
/// leading edge - inside the body. The model then covered the two horizontal arms
/// and the picture showed a single green `+Y` spike standing on the top of the
/// wing with no explanation (`first_flight_naca0012`, `cases/aircraft_trainer`).
/// It is a datum marker, so it belongs where it can be read: `AXES_CORNER_FRAC` of
/// the grid out along `+X` and `-Z`, which is outside the model box because the
/// grid is `1.5x` the model and the model therefore occupies the middle two
/// thirds.
///
/// It also starts `AXES_CLEARANCE_FRAC` of an arm length above the plane, so the
/// three arms cannot z-fight with the datum grid it stands on. Both are fractions
/// of the arm/grid, not of the altitude, so the marker reads the same on a 0.3 m
/// model and on a 60 m one.
///
/// **Where the grid is drawn matters as much as where it is.** The ribbon
/// pipeline does not write depth, so the grid must be submitted *after* the
/// opaque geometry; drawn before it, the ground surface painted straight over
/// every line and the picture showed a blank slab with one green spike on it.
/// See the draw order in `viewport.rs`.
pub fn build_ground_grid_and_axes(extent: f32, y_plane: f32) -> Vec<RibbonVertex> {
    build_ground_grid_and_axes_on(extent, |_, _| y_plane)
}

/// Samples along one ground-grid line when it has to follow a surface.
///
/// A flat grid draws one segment per line because a line on a plane is straight.
/// Over terrain it is not: a 240 m line sampled twice cuts straight through a
/// hill and shows as a pencil through the ground. `48` samples across the widest
/// shipped ground keeps a 5 m-cell hill field followed to under a cell.
const GRID_LINE_SAMPLES: usize = 48;

/// Builds the ground grid draped over an arbitrary surface, plus the axes triad.
///
/// `ground_at(x, z)` returns the *final* `y` for a grid vertex there - the caller
/// has already added whatever lift it wants above the surface. The flat form
/// [`build_ground_grid_and_axes`] is this with a constant closure.
///
/// **Why this exists.** A terrain scene used to draw the flat datum grid at
/// `y = 0`, which for `cases/wing_over_hills` is inside 8 m hills: the grid and
/// two of the triad's arms were invisible, and the picture had no scale aid at
/// all. The ground is the terrain there, so the grid follows it.
pub fn build_ground_grid_and_axes_on(
    extent: f32,
    ground_at: impl Fn(f32, f32) -> f32,
) -> Vec<RibbonVertex> {
    let mut verts = Vec::new();
    let step = (extent / 5.0).max(0.1);
    let col = [0.32, 0.35, 0.40, 0.45];
    // One line, subdivided so it follows the surface it is drawn on.
    let mut line = |from: (f32, f32), to: (f32, f32)| {
        let mut prev: Option<Vec3> = None;
        for i in 0..=GRID_LINE_SAMPLES {
            let f = i as f32 / GRID_LINE_SAMPLES as f32;
            let x = from.0 + (to.0 - from.0) * f;
            let z = from.1 + (to.1 - from.1) * f;
            let p = Vec3::new(x, ground_at(x, z), z);
            if let Some(q) = prev {
                push_segment(&mut verts, q, p, col);
            }
            prev = Some(p);
        }
    };
    for i in -5..=5 {
        let p = (i as f32) * step;
        line((-extent, p), (extent, p));
        line((p, -extent), (p, extent));
    }
    let ax = (extent * AXES_ARM_FRAC).max(0.05);
    let bx = extent * AXES_CORNER_FRAC;
    let bz = -extent * AXES_CORNER_FRAC;
    // The triad stands *on* the ground it marks, whatever shape that is, and
    // `AXES_CLEARANCE_FRAC` of an arm above it so its two horizontal arms cannot
    // z-fight the grid line they lie along.
    let base = Vec3::new(
        bx,
        ground_at(bx, bz) + AXES_CLEARANCE_FRAC * ax,
        bz,
    );
    push_segment(&mut verts, base, base + Vec3::new(ax, 0.0, 0.0), [0.95, 0.25, 0.25, 1.0]);
    push_segment(&mut verts, base, base + Vec3::new(0.0, ax, 0.0), [0.25, 0.95, 0.30, 1.0]);
    push_segment(&mut verts, base, base + Vec3::new(0.0, 0.0, ax), [0.28, 0.55, 0.98, 1.0]);
    verts
}

/// Axis-aligned bounds of a vertex list, padded so every side has a usable
/// extent. An empty list returns the unit box.
/// The span of a ground receiver: the larger of its two horizontal sides.
///
/// A terrain's own `extent_m` is half-width, so the full span is twice it. The
/// quad is sized from the model box by `ground_receiver_bounds`, and reading it
/// back from the emitted vertices keeps one authority for the size.
fn ground_span_of(vertices: &[MeshVertex], from: usize) -> f32 {
    let g = &vertices[from.min(vertices.len())..];
    if g.is_empty() {
        return 0.0;
    }
    let (lo, hi) = bbox_of(g);
    (hi.x - lo.x).max(hi.z - lo.z).max(0.0)
}

/// Bounds of the vertices appended after `from`, or `None` when there are none.
fn ground_bounds_of(vertices: &[MeshVertex], from: usize) -> Option<(Vec3, Vec3)> {
    let g = &vertices[from.min(vertices.len())..];
    if g.is_empty() {
        return None;
    }
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for v in g {
        let p = Vec3::from_array(v.pos);
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    Some((bmin, bmax))
}

fn bbox_of(vertices: &[MeshVertex]) -> (Vec3, Vec3) {
    if vertices.is_empty() {
        return (Vec3::ZERO, Vec3::ONE);
    }
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for v in vertices {
        let p = Vec3::from_array(v.pos);
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    pad_bbox(bmin, bmax)
}

fn bbox_from_points(points: &[[f64; 3]]) -> (Vec3, Vec3) {
    if points.is_empty() {
        return (Vec3::ZERO, Vec3::ONE);
    }
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for p in points {
        let v = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
        bmin = bmin.min(v);
        bmax = bmax.max(v);
    }
    pad_bbox(bmin, bmax)
}

fn pad_bbox(bmin: Vec3, bmax: Vec3) -> (Vec3, Vec3) {
    let mut lo = bmin;
    let mut hi = bmax;
    for k in 0..3 {
        if hi[k] - lo[k] < MIN_BBOX_EXTENT {
            let c = 0.5 * (hi[k] + lo[k]);
            lo[k] = c - 0.5 * MIN_BBOX_EXTENT;
            hi[k] = c + 0.5 * MIN_BBOX_EXTENT;
        }
    }
    (lo, hi)
}

fn push_segment(out: &mut Vec<RibbonVertex>, p0: Vec3, p1: Vec3, color: [f32; 4]) {
    // `normalize_or_zero` returns exactly zero for a degenerate segment, so this
    // is the only value that needs catching - a threshold on the length of a
    // unit vector could not mean anything.
    let tang = (p1 - p0).normalize_or_zero();
    if tang == Vec3::ZERO {
        return;
    }
    let idx_pairs = [
        (p0, -1.0f32),
        (p0, 1.0f32),
        (p1, 1.0f32),
        (p0, -1.0f32),
        (p1, 1.0f32),
        (p1, -1.0f32),
    ];
    for (pos, side) in idx_pairs {
        out.push(RibbonVertex {
            pos: pos.to_array(),
            tangent: tang.to_array(),
            side,
            color,
        });
    }
}

/// Map a field value onto a colormap through the run's own `[min, max]`.
///
/// The old path was a private `cp_to_rgb` over a fixed `[-1.5, 1.0]` window,
/// which ignored the colormap the user picked and silently saturated any
/// suction peak below -1.5 into the same blue. A contour is only readable if a
/// surface colour is exactly the colour the bar maps that value to, so the
/// window is the data range and the ramp is the selected `ColorMap`.
fn scalar_colour(value: f32, min: f32, max: f32, cmap: &ColorMap) -> [f32; 4] {
    let span = max - min;
    let t = if span.abs() < COLOUR_SPAN_MIN {
        // A field with no range has no position on a ramp: every value equals
        // both ends, so the mid colour is the stated convention rather than a
        // division by a span that is not there. A value *outside* a real range
        // is clamped, above.
        0.5
    } else {
        ((value - min) / span).clamp(0.0, 1.0)
    };
    map_scalar(t, cmap)
}

/// The viewer's choices for the 2D-to-3D wing sheet: how far the section is
/// extruded, how many span panels, and which colour ramp it is drawn with.
///
/// Grouped because a display function with eight positional arguments invites a
/// silent swap of span and panel count.
#[derive(Clone, Debug, PartialEq)]
pub struct WingDisplay {
    /// Total span of the extruded section, in metres.
    pub span_m: f32,
    /// Spanwise panels across that span (clamped to 4..=32 by the builder).
    pub span_panels: usize,
    /// Chord of the section at the centreline, metres.
    ///
    /// The airfoil is normalised to a unit chord, so this is the scale that turns
    /// it into the wing the scene names. It used to be fixed at 1 m, which drew a
    /// 1.5 m root chord as 1 m and a 1.0 m tip chord as 1 m: a tapered wing came
    /// out as a constant-chord slab.
    pub root_chord_m: f32,
    /// Chord at the tip, metres. Equal to [`Self::root_chord_m`] for a
    /// rectangular wing.
    pub tip_chord_m: f32,
    /// Leading-edge sweep, degrees. Positive sweeps the tip aft (`+x`).
    pub sweep_deg: f32,
    /// Dihedral, degrees. Positive raises each tip above the centreline.
    pub dihedral_deg: f32,
    /// Colour ramp for the surface contour and the wake.
    pub colormap: ColorMap,
    /// Height of the centreline above the ground plane [m].
    ///
    /// Zero is a section run against its own datum. A scene that states a flight
    /// height is a wing *above* a ground, and it was drawn at y = 0 regardless:
    /// cases/wing_over_hills says 30 m and the view put the wing inside the
    /// hills, which is a picture of a case nobody ran. The terrain's mean plane
    /// is y = 0 (Terrain::analytic is zero-mean), so this is measured from it.
    pub height_m: f32,
    /// Draw the zero-thickness lifting sheet at all.
    ///
    /// True for every scene this module built before the flag existed, because
    /// a section run's Cp lives on the sheet. An assembly wing that is drawn as
    /// a validated 3D CAD body (`blackbird_cad::build_wing`) has no zero-
    /// thickness surface to show: the sheet would sit *inside* the solid, and a
    /// second surface that is never visible is a second description of the same
    /// wing. Turning it off leaves the body, the plans and the terrain exactly
    /// as they were.
    pub suppress_sheet: bool,
}

impl WingDisplay {
    /// A rectangular display sheet with a unit chord and the given span and ramp.
    ///
    /// Kept for callers that only know a span (a 2D section run, a test sheet).
    /// A wing the scene describes should go through [`Self::tapered`].
    pub fn new(span_m: f32, span_panels: usize, colormap: ColorMap) -> Self {
        Self {
            span_m,
            span_panels,
            root_chord_m: 1.0,
            tip_chord_m: 1.0,
            sweep_deg: 0.0,
            dihedral_deg: 0.0,
            colormap,
            height_m: 0.0,
            suppress_sheet: false,
        }
    }

    /// A display sheet with a real planform: span, root chord, tip chord, ramp.
    ///
    /// A non-finite or non-positive chord is not a chord; the builder reports it
    /// through [`Self::planform_is_usable`] and falls back to a rectangular
    /// sheet rather than scaling the section by a nonsense number.
    pub fn tapered(
        span_m: f32,
        span_panels: usize,
        root_chord_m: f32,
        tip_chord_m: f32,
        colormap: ColorMap,
    ) -> Self {
        Self {
            span_m,
            span_panels,
            root_chord_m,
            tip_chord_m,
            sweep_deg: 0.0,
            dihedral_deg: 0.0,
            colormap,
            height_m: 0.0,
            suppress_sheet: false,
        }
    }

    /// Sweep and dihedral in the display's own units.
    ///
    /// A non-finite angle is not an angle; it is treated as zero and the
    /// builder's note says so, rather than shearing the wing by NaN.
    pub fn with_angles(mut self, sweep_deg: f32, dihedral_deg: f32) -> Self {
        self.sweep_deg = sweep_deg;
        self.dihedral_deg = dihedral_deg;
        self
    }

    /// Fly the drawn wing at height_m above the ground plane.
    ///
    /// An unusable height is not silently zeroed: [Self::height_is_usable] is
    /// false and the builder reports it through the planform note while drawing
    /// at 0, which is the only place left to stand.
    pub fn at_height(mut self, height_m: f32) -> Self {
        self.height_m = height_m;
        self
    }

    /// Draw only the assembly's CAD bodies: no zero-thickness section.
    ///
    /// Used when the wing is drawn as a validated 3D body, so the view shows
    /// one surface for one wing. Picking then has no wing surface to report a
    /// Cp for, which is correct: a VLM assembly run saves no section field.
    pub fn without_sheet(mut self) -> Self {
        self.suppress_sheet = true;
        self
    }

    /// Whether the stated height can place a wing.
    pub fn height_is_usable(&self) -> bool {
        self.height_m.is_finite() && self.height_m >= 0.0
    }

    /// Whether the chords can scale a section at all.
    pub fn planform_is_usable(&self) -> bool {
        let ok = |c: f32| c.is_finite() && c > 0.0;
        ok(self.root_chord_m) && ok(self.tip_chord_m) && self.span_m.is_finite() && self.span_m > 0.0
    }

    /// Whether the angles can rotate the planform at all.
    pub fn angles_are_usable(&self) -> bool {
        self.sweep_deg.is_finite() && self.dihedral_deg.is_finite()
    }
}

/// How far above the shadow receiver the datum grid and the axes triad sit, as
/// a fraction of the scene's diagonal.
///
/// A depth-bias constant, not a length. The grid has to be in front of the
/// receiver quad or the quad occludes it (that is exactly what a fixed 0.05 m
/// drop below the model did, because the quad only drops ~0.2 % of the model
/// height). Being a fraction of the scene, it is always several depth units and
/// never a visible step.
pub const GRID_LIFT_FRAC: f32 = 1.0e-3;

/// Horizontal margin of the shadow-receiving ground ring around the model,
/// as a multiple of the model's own half-extent.
pub const GROUND_RECEIVER_MARGIN: f32 = 1.0;

/// Bounds of the ground quad that catches the cast shadow.
///
/// The shadow pass fitted the light frustum to the model's own bounding box, so
/// a shadow had no surface to land on and the `shadow` term in the shader was
/// visible only as self-shadowing. This quad sits just under the model and
/// extends `GROUND_RECEIVER_MARGIN` times the half-extent outward; the viewport
/// unions the same rectangle into the shadow frustum so the mapping covers it.
pub fn ground_receiver_bounds(bbox_min: Vec3, bbox_max: Vec3) -> (Vec3, Vec3) {
    let half_x = (bbox_max.x - bbox_min.x).abs() * 0.5;
    let half_z = (bbox_max.z - bbox_min.z).abs() * 0.5;
    let half = half_x.max(half_z).max(MIN_GROUND_RECEIVER_HALF_M);
    let height = (bbox_max.y - bbox_min.y).abs();
    // Just under the lowest point, but never far enough to read as a step.
    let y = bbox_min.y - (height * 0.002).max(MIN_GROUND_RECEIVER_DROP_M);
    let cx = (bbox_min.x + bbox_max.x) * 0.5;
    let cz = (bbox_min.z + bbox_max.z) * 0.5;
    let m = half * (1.0 + GROUND_RECEIVER_MARGIN);
    (
        Vec3::new(cx - m, y, cz - m),
        Vec3::new(cx + m, y, cz + m),
    )
}

/// Appends the ground surface to an existing mesh buffer.
///
/// The surface uses `pbr.w = 0.0`, so it takes the lit PBR path (which samples
/// the shadow map) instead of the unlit contour path a data surface uses. It is
/// added after the bounds are taken, so it never grows the model's own box or
/// the camera framing.
///
/// With no terrain this is a lattice of quads whose outer ring dissolves into
/// the horizon (`GROUND_RECEIVER_COVERAGE`). A single quad put a hard
/// rectangular edge against the sky: in `cases/swept_wing_render` the ground
/// ended in a straight line and the picture read as a tabletop in fog. With a
/// terrain it is the terrain's own triangles, taken from
/// `blackbird_core::ground::Terrain::mesh`, and the normals are computed from
/// the neighbouring heights so a slope shades differently from a flat field.
/// The old code always emitted four vertices, so a hill looked like a painted
/// circle on a plane.
/// Cells per side in the flat shadow-catcher lattice. Twelve keeps the fade
/// band three cells wide, which is smooth at any framing a 6-40 m model is
/// viewed at, for 169 vertices.
const GROUND_RECEIVER_CELLS: u32 = 12;

/// Vertices in the flat shadow-catcher lattice: `(cells + 1)^2`.
///
/// The receiver used to be one quad, so every test that wanted "the model,
/// without the ground" sliced the last four vertices off. It is a lattice now,
/// and a magic 4 silently kept the ground in the model and made a position test
/// answer itself with ground vertices. Callers exclude it by this count, or by
/// `surface.x > 0.5`, never by arithmetic on their own.
pub const GROUND_RECEIVER_VERTICES: usize =
    (GROUND_RECEIVER_CELLS as usize + 1) * (GROUND_RECEIVER_CELLS as usize + 1);

/// Fraction of the half-extent where the flat receiver is still fully opaque.
/// Inside it the ground is ground; between it and the rim the colour converges
/// on the sky the ray would have shown (`fs_mesh` mixes toward
/// `sky_env(view_dir)` by `1 - surface.y`).
///
/// The rim band is narrow on purpose: it is the *guarantee* that no edge is
/// drawn, not the effect the eye sees. A ground plane's rim is always seen at a
/// grazing angle, and grazing incidence compresses world distance by the sine of
/// the angle, so this band measures a couple of pixels wide however wide it is -
/// at 0.55 it was still a line, and at 0.30 the whole floor was half dissolved and
/// the scene lost its ground. The visible dissolve is depth-based instead (see
/// `output.z`/`output.w` and `dissolve_ground`), which is the space grazing
/// compression happens in; this band closes the last few percent.
const GROUND_RECEIVER_OPAQUE_FRAC: f32 = 0.55;

/// How much of the ground at `rho` (0 at the centre, 1 at the rim) is real
/// ground rather than the horizon substitute. Opaque inside
/// `GROUND_RECEIVER_OPAQUE_FRAC`, then a cubic ease to zero at the rim.
fn ground_coverage_at(rho: f32) -> f32 {
    let span = 1.0 - GROUND_RECEIVER_OPAQUE_FRAC;
    let x = ((rho - GROUND_RECEIVER_OPAQUE_FRAC) / span).clamp(0.0, 1.0);
    1.0 - x * x * (3.0 - 2.0 * x)
}

fn push_ground_receiver(
    mesh_vertices: &mut Vec<MeshVertex>,
    mesh_indices: &mut Vec<u32>,
    bbox_min: Vec3,
    bbox_max: Vec3,
    // Where the ground *is*, when the case states it. A flight height is
    // measured from the terrain's mean plane, so a wing at 30 m with no terrain
    // still has a ground at y = 0. Deriving the quad from the model box put it
    // 30 m up, which drew the wing flying through its own floor.
    ground_plane_y: Option<f32>,
    terrain: Option<&blackbird_core::ground::Terrain>,
) {
    let Some(terrain) = terrain else {
        let (mut lo, mut hi) = ground_receiver_bounds(bbox_min, bbox_max);
        if let Some(y) = ground_plane_y {
            lo.y = y;
            hi.y = y;
        }
        let base = mesh_vertices.len() as u32;
        // A ground plane does not end. The receiver is finite because it is a
        // shadow catcher, so its rim fades out instead of drawing an edge: each
        // vertex carries the ground coverage in `surface.y`, 1 where the ground
        // is solid and 0 at the rim, and `fs_mesh` converges the colour on the
        // sky the same ray would show. The shadow map still sees the whole
        // lattice, so a cast shadow is unaffected.
        let cells = GROUND_RECEIVER_CELLS.max(1);
        let n = cells + 1;
        let cx = 0.5 * (lo.x + hi.x);
        let cz = 0.5 * (lo.z + hi.z);
        let hx = 0.5 * (hi.x - lo.x);
        let hz = 0.5 * (hi.z - lo.z);
        for iz in 0..n {
            for ix in 0..n {
                let u = (ix as f32 / cells as f32) * 2.0 - 1.0;
                let v = (iz as f32 / cells as f32) * 2.0 - 1.0;
                // Chebyshev distance, because the receiver is a rectangle and
                // not a disc: the rim is the rectangle's rim everywhere.
                let rho = u.abs().max(v.abs());
                mesh_vertices.push(MeshVertex {
                    pos: [cx + u * hx, lo.y, cz + v * hz],
                    normal: [0.0, 1.0, 0.0],
                    // The same dry-grass/soil tone the terrain uses, so the two
                    // ground paths agree: a neutral slate lit mostly by blue sky
                    // ambient reads as sheet ice, not ground. Dark enough to
                    // keep a cast shadow visible on it.
                    color: [0.20, 0.21, 0.17, 1.0],
                    surface: [1.0, ground_coverage_at(rho)],
                    // Matte and slightly dirtier than a machined body, matching
                    // the terrain's own material so the dissolve cannot show a
                    // seam where one ground ends and the other would begin.
                    pbr: [0.0, 0.92, 0.55, 0.0],
                });
            }
        }
        for iz in 0..cells {
            for ix in 0..cells {
                let i0 = base + iz * n + ix;
                let i1 = i0 + 1;
                let i2 = i0 + n;
                let i3 = i2 + 1;
                // +y facing: `(i0, i2, i1)` has cross(dz, dx) = +y, the same
                // winding the single quad used.
                mesh_indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        return;
    };

    // A terrain grids its heights in x/y. The viewport's up axis is y, so the
    // terrain's own `y` becomes world `z` and its height becomes world `y`.
    let (nodes, tris) = terrain.mesh();
    let base = mesh_vertices.len() as u32;
    let nx = terrain.nx;
    // Normals from the height field's own central differences: a real slope
    // normal, so a hillside is lit along its gradient rather than as a plane.
    for (ix, iy) in (0..terrain.ny).flat_map(|iy| (0..nx).map(move |ix| (ix, iy))) {
        let idx = iy * nx + ix;
        let x = nodes[idx][0];
        let z = nodes[idx][1];
        let h = nodes[idx][2];
        let hx = if ix + 1 < nx {
            nodes[idx + 1][2]
        } else {
            h
        };
        let hx0 = if ix > 0 { nodes[idx - 1][2] } else { h };
        let hy = if iy + 1 < terrain.ny {
            nodes[idx + nx][2]
        } else {
            h
        };
        let hy0 = if iy > 0 { nodes[idx - nx][2] } else { h };
        // `dx` spans **two** cells: `hx` and `hx0` are the neighbours either
        // side, so the gradient divides by `2*step` and not by `step`. Writing
        // it as `2 * extent/(n-1)` in the denominator is the same arithmetic
        // and says which one it is.
        let dx = (hx - hx0).max(-1.0e6) as f32;
        let dy = (hy - hy0).max(-1.0e6) as f32;
        let step_x = (terrain.extent_m / (nx.max(2) - 1) as f64) as f32;
        let step_y = (terrain.extent_m / (terrain.ny.max(2) - 1) as f64) as f32;
        // dP/dx = (step_x, dhx, 0), dP/dy = (0, dhy, step_y); cross gives the
        // upward normal.
        let n = Vec3::new(-dx / (2.0 * step_x), 1.0, -dy / (2.0 * step_y))
            .normalize_or(Vec3::Y);
        mesh_vertices.push(MeshVertex {
            pos: [x as f32, h as f32, z as f32],
            normal: [n.x, n.y, n.z],
            // Dry-grass/soil tint, varied by height so hills read as shade
            // bands. Dark enough to keep a cast shadow visible.
            color: {
                let t = (h as f32 / terrain.hill_amplitude_m.abs().max(1.0) as f32).clamp(-1.0, 1.0);
                [
                    0.19 + 0.05 * t,
                    0.20 + 0.06 * t,
                    0.17 + 0.02 * t,
                    1.0,
                ]
            },
            // A terrain is real ground to its own rim, so it is fully opaque:
            // `surface.y = 1` is no dissolve. `surface.x = 1` is the ground
            // texel density.
            surface: [1.0, 1.0],
            // Slightly rougher than the shadow-catcher quad, so the ground reads
            // as soil rather than polished slate.
            pbr: [0.0, 0.92, 0.55, 0.0],
        });
    }
    for t in &tris {
        // The terrain's own triangles are wound clockwise seen from above after
        // the axis mapping (`x/y/height` becomes `x/height/z`), so the index
        // order is reversed to face +y. Culling is off in the pipeline, but a
        // wrong winding still breaks `dpdx x dpdy` flat shading and any future
        // back-face pass.
        mesh_indices.extend_from_slice(&[base + t[0] as u32, base + t[2] as u32, base + t[1] as u32]);
    }
}

/// Build the display surface for a terrain, for a caller that has one and no model.
pub fn terrain_surface(terrain: &blackbird_core::ground::Terrain) -> (Vec<MeshVertex>, Vec<u32>) {
    let mut v = Vec::new();
    let mut i = Vec::new();
    push_ground_receiver(&mut v, &mut i, Vec3::ZERO, Vec3::ZERO, None, Some(terrain));
    (v, i)
}

/// Tick values for a colour bar, spanning `[min, max]` inclusive.
///
/// `count` ticks are spaced evenly. When the range straddles zero, `0.0` is
/// inserted as well, so a diverging ramp's neutral value is labelled rather
/// than left to be guessed from the two ends.
pub fn colour_bar_ticks(min: f32, max: f32, count: usize) -> Vec<f32> {
    let n = count.max(2);
    if !min.is_finite() || !max.is_finite() {
        return vec![0.0];
    }
    let mut ticks: Vec<f32> = (0..n)
        .map(|i| {
            let u = i as f32 / (n - 1) as f32;
            min + (max - min) * u
        })
        .collect();
    if min < 0.0 && max > 0.0 {
        ticks.push(0.0);
    }
    ticks.sort_by(|a, b| a.total_cmp(b));
    ticks.dedup_by(|a, b| (*a - *b).abs() <= (max - min).abs() * 1.0e-6 + 1.0e-9);
    ticks
}


/// A body mesh already transformed into display coordinates
/// (x aft from the root leading edge, y up, z span).
struct BodyMesh {
    positions: Vec<Vec3>,
    triangles: Vec<[usize; 3]>,
}

/// One assembly body waiting to be appended to the snapshot buffers.
struct PendingBody {
    name: String,
    kind: ComponentKind,
    material: Option<String>,
    placement: PlacementSource,
    /// Sentence fragment naming a derived placement, when there is one.
    placement_note: Option<String>,
    mesh: BodyMesh,
    color: [f32; 4],
    pbr: [f32; 4],
}

/// Transform a CAD body mesh into display coordinates.
///
/// The CAD builders (`build_fuselage` / `build_nacelle`) loft along
/// local +x from the nose / inlet lip (x = 0) to the tail / back face
/// (x = length), with rings in the local y/z plane. The display frame
/// is x aft from the wing root leading edge, y up, z span, so the
/// mapping is `x = centre.x + (x_cad - length/2)`, `y = centre.y +
/// z_cad`, `z = centre.z - y_cad` ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â a rotation about the body axis,
/// so winding and outward normals survive it.
fn cad_body_to_display(
    mesh: &blackbird_cad::ValidatedMesh,
    centre: Vec3,
    length_m: f64,
) -> BodyMesh {
    let positions = mesh
        .vertices_m
        .iter()
        .map(|v| {
            Vec3::new(
                centre.x + (v[0] - 0.5 * length_m) as f32,
                centre.y + v[2] as f32,
                centre.z - v[1] as f32,
            )
        })
        .collect();
    BodyMesh {
        positions,
        triangles: mesh.triangles.clone(),
    }
}

/// Static actuator-disk mesh for a propeller: a thin solid disc of the
/// propeller radius at the housing front plane, the same display
/// representation `blackbird-cad` writes for `aircraft build`. It is
/// deliberately not blades and it does not spin: the solver produces
/// BEMT numbers, not a rotating geometry, and a blurred disc would
/// claim motion nobody computed.
fn actuator_disk_mesh(radius_m: f32, centre: Vec3) -> BodyMesh {
    const RING: usize = 32;
    const HALF_THICKNESS_M: f32 = 0.01;
    let mut positions = Vec::with_capacity(2 * RING + 2);
    for dx in [-HALF_THICKNESS_M, HALF_THICKNESS_M] {
        for i in 0..RING {
            let a = 2.0 * std::f32::consts::PI * i as f32 / RING as f32;
            positions.push(Vec3::new(
                centre.x + dx,
                centre.y + radius_m * a.cos(),
                centre.z + radius_m * a.sin(),
            ));
        }
    }
    let front_centre = positions.len();
    positions.push(Vec3::new(centre.x - HALF_THICKNESS_M, centre.y, centre.z));
    let back_centre = positions.len();
    positions.push(Vec3::new(centre.x + HALF_THICKNESS_M, centre.y, centre.z));
    let mut triangles = Vec::with_capacity(4 * RING);
    for i in 0..RING {
        let j = (i + 1) % RING;
        // Side wall, front cap (faces -x, into the freestream), back cap.
        triangles.push([i, RING + i, RING + j]);
        triangles.push([i, RING + j, j]);
        triangles.push([front_centre, j, i]);
        triangles.push([back_centre, RING + i, RING + j]);
    }
    BodyMesh {
        positions,
        triangles,
    }
}

/// Neutral material colours for non-lifting bodies. They are geometry,
/// not a field: no Cp ramp, no fake pressure. Nacelle and engine
/// housing share a colour on purpose ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â in the trainer they are the
/// same numbers at the same place, and identical colours make the
/// coincident surfaces read as one tube instead of z-fighting.
const FUSELAGE_COLOUR: [f32; 4] = [0.60, 0.64, 0.68, 1.0];
const NACELLE_COLOUR: [f32; 4] = [0.44, 0.48, 0.53, 1.0];
const DISK_COLOUR: [f32; 4] = [0.10, 0.10, 0.11, 1.0];
/// Lit material path (unlit data flag 0): these bodies carry no field.
const BODY_PBR: [f32; 4] = [0.25, 0.50, 0.0, 0.0];

/// Build the non-wing bodies of an assembly, placed in display
/// coordinates, plus the note fragments and skipped-component lines.
///
/// Placement convention (the scene schema declares a position only
/// for engines; everything else is a labelled derived default):
/// - Display frame: x aft from the wing root leading edge (the wing
///   as drawn today), y up, z span with +z = the assembly's +y span
///   direction (`engine_right` at +2.5 m sits at z = +2.5 m).
/// - The assembly origin is taken at the wing root quarter-chord on
///   the centreline. A declared engine position
///   `[x_fwd, y_span, z_up]` (aircraft coords) is the housing centre,
///   mapped to `(0.25*root_chord - x_fwd, z_up, y_span)`.
/// - Fuselage (no declared position): centreline, wing plane, with
///   the wing quarter-chord at 40% of the fuselage length from the
///   nose ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â a conventional trainer layout, labelled as a default.
/// - Standalone nacelle (no declared position): at the matching
///   engine's declared position (matched by the `_left` / `_right`
///   name suffix, else the first engine), labelled as a default.
///   With no engine at all it sits on the centreline at the wing
///   quarter-chord, also labelled.
/// - Propeller: static actuator disk at the housing front plane.
///   Jet: housing only.
fn assembly_bodies(
    assembly: &AircraftAssembly,
    root_chord_m: f32,
) -> (Vec<PendingBody>, Vec<String>, Vec<String>) {
    let quarter_chord_x = 0.25 * root_chord_m;
    // Declared engine centres in display coordinates, by component name.
    let engine_centre = |position: [f64; 3]| {
        Vec3::new(
            quarter_chord_x - position[0] as f32,
            position[2] as f32,
            position[1] as f32,
        )
    };
    let engines: Vec<(&str, Vec3)> = assembly
        .components
        .iter()
        .filter_map(|c| match &c.params {
            ComponentParams::Engine { position, .. }
                if position.iter().all(|v| v.is_finite()) =>
            {
                Some((c.name.as_str(), engine_centre(*position)))
            }
            _ => None,
        })
        .collect();

    let mut pending: Vec<PendingBody> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut has_propeller_disk = false;
    let mut has_jet = false;

    for component in &assembly.components {
        match &component.params {
            ComponentParams::Wing { .. } => {
                // Drawn by the wing path; identity is recorded there.
            }
            ComponentParams::Fuselage {
                length_m,
                max_radius_m,
                axial_stations,
                radial_points,
            } => {
                let params = blackbird_cad::FuselageParams {
                    length_m: *length_m,
                    max_radius_m: *max_radius_m,
                    axial_stations: *axial_stations,
                    radial_points: *radial_points,
                };
                match blackbird_cad::build_fuselage(&params) {
                    Ok(mesh) => {
                        // Wing quarter-chord at 40% of the length from
                        // the nose: centre = quarter + (0.5 - 0.4)*L.
                        let centre = Vec3::new(
                            quarter_chord_x + 0.1 * *length_m as f32,
                            0.0,
                            0.0,
                        );
                        pending.push(PendingBody {
                            name: component.name.clone(),
                            kind: component.kind,
                            material: component.material.clone(),
                            placement: PlacementSource::DerivedDefault,
                            placement_note: Some(format!(
                                "{} centred on the wing quarter-chord at 40% of its length \
                                 from the nose",
                                component.name
                            )),
                            mesh: cad_body_to_display(&mesh, centre, *length_m),
                            color: FUSELAGE_COLOUR,
                            pbr: BODY_PBR,
                        });
                    }
                    Err(e) => skipped.push(format!("{} skipped ({e})", component.name)),
                }
            }
            ComponentParams::Nacelle {
                length_m,
                outer_radius_m,
                inner_radius_m,
                axial_stations,
                radial_points,
                position,
            } => {
                let params = blackbird_cad::NacelleParams {
                    length_m: *length_m,
                    outer_radius_m: *outer_radius_m,
                    inner_radius_m: *inner_radius_m,
                    axial_stations: *axial_stations,
                    radial_points: *radial_points,
                };
                // Matching engine by name suffix (`nacelle_left` ->
                // `engine_left`), else the first engine, else centreline.
                let suffix = component.name.rsplit('_').next().unwrap_or("");
                let matched = engines
                    .iter()
                    .find(|(name, _)| name.rsplit('_').next() == Some(suffix))
                    .or_else(|| engines.first());
                // A declared nacelle position (origin schema) wins over
                // the derived matching-engine placement.
                let declared = match position {
                    Some(pos) if pos.iter().all(|v| v.is_finite()) => {
                        Some(engine_centre(*pos))
                    }
                    Some(pos) => {
                        skipped.push(format!(
                            "{} skipped (declared position {pos:?} is not finite)",
                            component.name
                        ));
                        continue;
                    }
                    None => None,
                };
                let (centre, placement, placement_note) = match declared {
                    Some(centre) => (centre, PlacementSource::Declared, None),
                    None => {
                        let (centre, note) = match matched {
                            Some((engine_name, centre)) => (
                                *centre,
                                format!(
                                    "{} at {engine_name}'s declared position",
                                    component.name
                                ),
                            ),
                            None => (
                                Vec3::new(quarter_chord_x, 0.0, 0.0),
                                format!(
                                    "{} on the centreline at the wing quarter-chord (no engine \
                                     position to derive from)",
                                    component.name
                                ),
                            ),
                        };
                        (centre, PlacementSource::DerivedDefault, Some(note))
                    }
                };
                match blackbird_cad::build_nacelle(&params) {
                    Ok(mesh) => pending.push(PendingBody {
                        name: component.name.clone(),
                        kind: component.kind,
                        material: component.material.clone(),
                        placement,
                        placement_note,
                        mesh: cad_body_to_display(&mesh, centre, *length_m),
                        color: NACELLE_COLOUR,
                        pbr: BODY_PBR,
                    }),
                    Err(e) => skipped.push(format!("{} skipped ({e})", component.name)),
                }
            }
            ComponentParams::Engine {
                engine_kind,
                housing,
                position,
                propeller,
                ..
            } => {
                if !position.iter().all(|v| v.is_finite()) {
                    skipped.push(format!(
                        "{} skipped (declared position {position:?} is not finite)",
                        component.name
                    ));
                    continue;
                }
                let centre = engine_centre(*position);
                let params = blackbird_cad::NacelleParams {
                    length_m: housing.length_m,
                    outer_radius_m: housing.outer_radius_m,
                    inner_radius_m: housing.inner_radius_m,
                    axial_stations: housing.axial_stations,
                    radial_points: housing.radial_points,
                };
                match blackbird_cad::build_nacelle(&params) {
                    Ok(mesh) => pending.push(PendingBody {
                        name: component.name.clone(),
                        kind: component.kind,
                        material: component.material.clone(),
                        placement: PlacementSource::Declared,
                        placement_note: None,
                        mesh: cad_body_to_display(&mesh, centre, housing.length_m),
                        color: NACELLE_COLOUR,
                        pbr: BODY_PBR,
                    }),
                    Err(e) => {
                        skipped.push(format!("{} skipped ({e})", component.name));
                        continue;
                    }
                }
                match engine_kind {
                    EngineKind::Propeller => match propeller {
                        Some(prop)
                            if prop.radius_m.is_finite()
                                && prop.radius_m > 0.0
                                && prop.radius_m <= housing.outer_radius_m =>
                        {
                            let front = Vec3::new(
                                centre.x - 0.5 * housing.length_m as f32,
                                centre.y,
                                centre.z,
                            );
                            pending.push(PendingBody {
                                name: format!("{} (actuator disk)", component.name),
                                kind: component.kind,
                                material: component.material.clone(),
                                placement: PlacementSource::Declared,
                                placement_note: None,
                                mesh: actuator_disk_mesh(prop.radius_m as f32, front),
                                color: DISK_COLOUR,
                                pbr: BODY_PBR,
                            });
                            has_propeller_disk = true;
                        }
                        Some(prop) => skipped.push(format!(
                            "{} propeller disk skipped (radius {} m against housing outer \
                             radius {} m)",
                            component.name, prop.radius_m, housing.outer_radius_m
                        )),
                        None => skipped.push(format!(
                            "{} propeller disk skipped (propeller engine carries no \
                             propeller numbers)",
                            component.name
                        )),
                    },
                    EngineKind::Jet => has_jet = true,
                }
            }
        }
    }
    if has_propeller_disk {
        notes.push(
            "propellers are static actuator disks at the housing front plane (no blades, \
             no spin)"
                .to_string(),
        );
    }
    if has_jet {
        notes.push("jet engines are housing only (no exhaust drawn)".to_string());
    }
    // Coincident nacelle/housing pairs (the trainer's own numbers):
    // say so, so one visible tube is not read as a missing component.
    for nacelle in pending.iter().filter(|b| b.kind == ComponentKind::Nacelle) {
        for engine in pending
            .iter()
            .filter(|b| b.kind == ComponentKind::Engine && !b.name.contains("(actuator disk)"))
        {
            let same = nacelle.mesh.positions.len() == engine.mesh.positions.len()
                && nacelle
                    .mesh
                    .positions
                    .iter()
                    .zip(&engine.mesh.positions)
                    .all(|(a, b)| (*a - *b).length() < 1.0e-6);
            if same {
                notes.push(format!(
                    "{} coincides with {}'s housing (same numbers, same place), so the pair \
                     draws as one tube",
                    nacelle.name, engine.name
                ));
            }
        }
    }
    (pending, notes, skipped)
}

/// Append one pending body to the snapshot buffers, recording its
/// identity and ranges. Smooth vertex normals are averaged from the
/// body's own faces. Returns `false` when the surface budget refuses
/// the body (the caller names it in the note).
struct BodyBuffers<'a> {
    bodies: &'a mut Vec<DisplayBody>,
    mesh_vertices: &'a mut Vec<MeshVertex>,
    mesh_indices: &'a mut Vec<u32>,
    pick_positions: &'a mut Vec<[f32; 3]>,
    pick_body: &'a mut Vec<Option<u32>>,
    pick_cp: &'a mut Vec<f32>,
    pick_tris: &'a mut Vec<[u32; 3]>,
}

fn append_body(body: PendingBody, buf: &mut BodyBuffers<'_>) -> bool {
    let BodyBuffers {
        bodies,
        mesh_vertices,
        mesh_indices,
        pick_positions,
        pick_body,
        pick_cp,
        pick_tris,
    } = buf;
    if pick_tris.len() + body.mesh.triangles.len() > MAX_DISPLAY_TRIS {
        return false;
    }
    let body_index = bodies.len() as u32;
    let vertex_start = mesh_vertices.len();
    let index_start = mesh_indices.len();
    let pick_tri_start = pick_tris.len();
    let mut normals = vec![Vec3::ZERO; body.mesh.positions.len()];
    for tri in &body.mesh.triangles {
        let [a, b, c] = *tri;
        if a >= normals.len() || b >= normals.len() || c >= normals.len() {
            continue;
        }
        let n = (body.mesh.positions[b] - body.mesh.positions[a])
            .cross(body.mesh.positions[c] - body.mesh.positions[a]);
        normals[a] += n;
        normals[b] += n;
        normals[c] += n;
    }
    for (pos, normal) in body.mesh.positions.iter().zip(&normals) {
        let n = normal.normalize_or(Vec3::Y);
        mesh_vertices.push(MeshVertex {
            pos: pos.to_array(),
            normal: n.to_array(),
            color: body.color,
            surface: [0.0, 0.0],
            pbr: body.pbr,
        });
        pick_positions.push(pos.to_array());
        pick_body.push(Some(body_index));
        // No Cp on a non-lifting body; the pick readout reports the
        // component instead of this placeholder.
        pick_cp.push(0.0);
    }
    for tri in &body.mesh.triangles {
        let [a, b, c] = *tri;
        if a >= body.mesh.positions.len()
            || b >= body.mesh.positions.len()
            || c >= body.mesh.positions.len()
        {
            continue;
        }
        let tri = [
            (vertex_start + a) as u32,
            (vertex_start + b) as u32,
            (vertex_start + c) as u32,
        ];
        mesh_indices.extend_from_slice(&tri);
        pick_tris.push(tri);
    }
    let (bbox_min, bbox_max) = bbox_of(&mesh_vertices[vertex_start..]);
    bodies.push(DisplayBody {
        name: body.name,
        kind: body.kind,
        material: body.material,
        placement: body.placement,
        bbox_min,
        bbox_max,
        vertex_range: vertex_start..mesh_vertices.len(),
        index_range: index_start..mesh_indices.len(),
        pick_tri_range: pick_tri_start..pick_tris.len(),
    });
    true
}

/// Scene-level display inputs beyond the wing section: the case's own
/// ground and its aircraft assembly, when the scene carries them.
#[derive(Clone, Copy, Default)]
pub struct SceneDisplay<'a> {
    pub terrain: Option<&'a blackbird_core::ground::Terrain>,
    pub assembly: Option<&'a AircraftAssembly>,
    /// Stated flight height above the ground datum [m], from
    /// `CaseScene::flight_height_agl_m()` (scene `flight_height_m`,
    /// else the inline wing's `ground_height_m`, else
    /// `wind.flight_height_m`). `None` is "the scene did not say":
    /// with a terrain the builder then derives a labelled display
    /// default instead of drawing the model inside the hills. It is
    /// only read when `terrain` is present; a no-terrain scene is
    /// drawn exactly as before whatever this holds.
    pub flight_height_m: Option<f64>,
    /// Validated CAD parts (origin display_parts path). Parts already drawn
    /// as assembly bodies are not drawn twice; the wing part is drawn only
    /// when the sheet is suppressed.
    pub parts: &'a [DisplayPart],
}

/// Builds an extruded 3D finite-wing display mesh + streamlines + mid-span slice.
///
/// `cp` holds saved `(x, cp)` pairs in Selig order, matching the
/// airfoil points the run was solved on. The same saved Cp value is
/// shown at every span station (2D data extruded across the span).
/// `alpha_deg` and `cl` feed the display streamlines and slice
/// Most span panels the 2D-to-3D display wing will tessellate to.
///
/// A section solve gives a field that is constant across the span, so the
/// panel count changes only how smooth the extrusion looks. At 256 panels a
/// 10 m wing has a 39 mm segment, which no monitor resolves.
pub const MAX_DISPLAY_SPAN_PANELS: usize = 256;

/// A non-lifting body drawn with the wing: a fuselage, a nacelle or an engine
/// housing.
///
/// `positions`/`triangles` are exactly what `blackbird_cad::build_fuselage` and
/// `build_nacelle` produced and validated - the same bodies `aircraft build`
/// writes to STL - so the view shows real geometry rather than a stand-in. They
/// are display-only: a `DisplayPart` never enters picking (a pick would have to
/// report a pressure coefficient it does not have) and never enters a solve.
#[derive(Debug, Clone)]
pub struct DisplayPart {
    /// Component name from the assembly, for the note.
    pub name: String,
    /// Vertices in the view frame: x streamwise, y up, z spanwise.
    pub positions: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
    /// Linear RGB. `None` uses [`NEUTRAL_BODY_COLOUR`].
    pub tint: Option<[f32; 3]>,
    /// Whether the part's own frame put it where the picture draws it, or a
    /// stated position did. Reported, because the contract's part frames differ.
    pub placement: PartPlacement,
}

/// Where a [`DisplayPart`]'s coordinates came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartPlacement {
    /// `ComponentParams::Engine.position` ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â the one placement the assembly
    /// contract states, in the assembly frame.
    Declared,
    /// The component's own local frame, translated to the model's datum. The
    /// contract declares no position for a wing/fuselage/nacelle (only engines
    /// carry `position`), so this is where the builder left it.
    LocalFrame,
}

/// Colour of a body drawn with no scalar field, linear RGB.
///
/// Matches the triangle-mesh builder's neutral so a wing with no run and a CAD
/// part with no field look like the same material. Deliberately *not* a colormap
/// sample: a colormap position is a value, and there is no value.
pub const NEUTRAL_BODY_COLOUR: [f32; 4] = [0.62, 0.64, 0.67, 1.0];

/// Where the axes triad stands, as a fraction of the grid's half-width along
/// `+X` and `-Z`.
///
/// The grid is `1.5x` the model box, so the model occupies the middle two thirds
/// and anything past `1/3` of the grid is clear of it. `0.42` leaves a margin.
pub const AXES_CORNER_FRAC: f32 = 0.42;

/// Length of one axes-triad arm, as a fraction of the grid's half-width.
pub const AXES_ARM_FRAC: f32 = 0.18;

/// Height the axes triad is drawn at, as a fraction of one arm's length.
///
/// A display epsilon, not a length: it keeps the arms off the datum grid's own
/// plane so the two do not z-fight where they cross. One part in fifty of the arm
/// is invisible at any scene size and is many depth-buffer steps clear at the
/// default near/far.
pub const AXES_CLEARANCE_FRAC: f32 = 0.02;

/// How much room the frame leaves round the model, as a fraction of the model's
/// own horizontal half-diagonal.
///
/// A shape constant, not a length: what matters is the *ratio* between the body
/// and the frame, so the same value frames a 300 mm model and a 60 m transport.
/// It sets both the horizontal window and how far past the model the frame will
/// reach towards the ground. It used to be a fraction of the flight height
/// instead (`0.5 * gap` in `framing_bounds`), which made the frame scale with the
/// altitude and drew a 6 m wing at 20 m as a 12 %-high speck. See
/// `DisplaySnapshot::framing_bounds`.
pub const GROUND_WINDOW_APRON: f32 = 0.5;

/// Spanwise segment length the display wing aims for, in metres.
///
/// Resolution is chosen from the wing's own size rather than from the solver's
/// panel count: a 10 m trainer and a 300 mm model both come out with segments
/// this long, so neither is faceted and neither wastes vertices.
pub const DISPLAY_SPAN_SEGMENT_M: f32 = 0.08;

/// only; pass 0 when the run saved neither.
pub fn build_display_snapshot(
    version: u64,
    airfoil: &Airfoil,
    cp: &[(f64, f64)],
    alpha_deg: f64,
    cl: f64,
    wing: WingDisplay,
) -> (DisplaySnapshot, ScalarRange) {
    build_display_snapshot_with_terrain(version, airfoil, cp, alpha_deg, cl, wing, None)
}

/// Same as [`build_display_snapshot`], against a case's own ground.
///
/// The ground under a wing is not always a plane: a case measured over hills
/// carries a `TerrainSpec`, and the surface it is drawn on has to be that terrain
/// or the view is showing a different world from the one that was solved. A
/// `None` terrain keeps the single shadow-catching quad, which is the cheapest
/// correct answer for a case with no ground description.
pub fn build_display_snapshot_with_terrain(
    version: u64,
    airfoil: &Airfoil,
    cp: &[(f64, f64)],
    alpha_deg: f64,
    cl: f64,
    wing: WingDisplay,
    terrain: Option<&blackbird_core::ground::Terrain>,
) -> (DisplaySnapshot, ScalarRange) {
    build_wing_snapshot(version, airfoil, cp, alpha_deg, cl, wing, terrain, &[], None, None)
}

/// Same as [`build_display_snapshot_with_terrain`], plus an assembly's other
/// bodies as validated CAD parts; see [`DisplayPart`].
#[allow(clippy::too_many_arguments)]
pub fn build_display_snapshot_with_parts(
    version: u64,
    airfoil: &Airfoil,
    cp: &[(f64, f64)],
    alpha_deg: f64,
    cl: f64,
    wing: WingDisplay,
    terrain: Option<&blackbird_core::ground::Terrain>,
    parts: &[DisplayPart],
) -> (DisplaySnapshot, ScalarRange) {
    build_wing_snapshot(version, airfoil, cp, alpha_deg, cl, wing, terrain, parts, None, None)
}

/// Same as [`build_display_snapshot_with_terrain`], plus the scene's
/// aircraft assembly drawn as named bodies around the wing (see
/// [`SceneDisplay`]). Bodies are appended before wireframe/bounds/ground;
/// validated CAD parts in `scene.parts` that are not already drawn as
/// assembly bodies are appended too (the wing part only when the sheet
/// is suppressed, so one wing is never drawn as two surfaces).
pub fn build_display_snapshot_with_assembly(
    version: u64,
    airfoil: &Airfoil,
    cp: &[(f64, f64)],
    alpha_deg: f64,
    cl: f64,
    wing: WingDisplay,
    scene: SceneDisplay<'_>,
) -> (DisplaySnapshot, ScalarRange) {
    build_wing_snapshot(
        version, airfoil, cp, alpha_deg, cl, wing, scene.terrain, scene.parts,
        scene.assembly, scene.flight_height_m,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_wing_snapshot(
    version: u64,
    airfoil: &Airfoil,
    cp: &[(f64, f64)],
    alpha_deg: f64,
    cl: f64,
    wing: WingDisplay,
    terrain: Option<&blackbird_core::ground::Terrain>,
    parts: &[DisplayPart],
    assembly: Option<&AircraftAssembly>,
    flight_height_m: Option<f64>,
) -> (DisplaySnapshot, ScalarRange) {
    // `WingDisplay` owns its ramp now (a mod LUT is a 256-row table), so the
    // usability checks run before the destructuring move.
    let planform_is_usable = wing.planform_is_usable();
    let angles_are_usable = wing.angles_are_usable();
    let height_is_usable = wing.height_is_usable();
    let WingDisplay {
        span_m,
        span_panels,
        mut root_chord_m,
        mut tip_chord_m,
        mut sweep_deg,
        mut dihedral_deg,
        colormap,
        height_m,
        suppress_sheet,
    } = wing;
    // A chord that cannot scale a section is not a planform. Say so through the
    // returned note rather than drawing a wing from a NaN.
    let mut planform_note: Option<String> = None;
    if !planform_is_usable {
        planform_note = Some(format!(
            "Wing planform is not usable (span {span_m} m, root chord {root_chord_m} m, \
             tip chord {tip_chord_m} m); the view shows a rectangular 1 m section."
        ));
        root_chord_m = 1.0;
        tip_chord_m = 1.0;
    }
    // An angle that is not a number cannot rotate a wing. Zero is the safe
    // value, and the note says the sheet is unswept and flat rather than
    // shearing every vertex by NaN.
    if !angles_are_usable {
        let extra = format!(
            "Wing sweep/dihedral are not usable (sweep {sweep_deg} deg, dihedral \
             {dihedral_deg} deg); the view draws the wing unswept and flat."
        );
        planform_note = Some(match planform_note {
            Some(first) => format!("{first} {extra}"),
            None => extra,
        });
        sweep_deg = 0.0;
        dihedral_deg = 0.0;
    }
    // A height that is not a number cannot place a wing above anything. Zero is
    // where the section was already drawn, and the note says so.
    let mut ground_height_m = height_m;
    if !height_is_usable {
        let extra = format!(
            "Wing height {height_m} m is not a usable height above the ground plane; the view \
             draws the section on the plane (y = 0)."
        );
        planform_note = Some(match planform_note {
            Some(first) => format!("{first} {extra}"),
            None => extra,
        });
        ground_height_m = 0.0;
    }
    let pts = &airfoil.points;
    let n_sec = pts.len().min(200);
    // The span count is a display resolution, not a solver count. It used to
    // cap at 32, which on a 10 m wing is a 31 cm segment: enough to read the
    // extrusion, not enough to hide the facets under a specular highlight.
    // The mesh is a few thousand vertices either way (the field is constant
    // across the span), so the cap is set by where the segments stop being
    // visible, not by cost.
    let n_span = span_panels.clamp(4, MAX_DISPLAY_SPAN_PANELS);
    let half_b = 0.5 * span_m.max(0.2);

    let mut mesh_vertices = Vec::with_capacity(n_sec * (n_span + 1));
    let mut pick_positions = Vec::with_capacity(n_sec * (n_span + 1));
    let mut pick_cp = Vec::with_capacity(n_sec * (n_span + 1));

    // The colour window is the run's own pressure range. A degenerate field (a
    // single value, or no saved data at all) gets a half-unit window around it
    // so the surface renders at the ramp's neutral colour instead of being
    // painted as if it were one end of a gradient.
    let (field_min, field_max) = cp
        .iter()
        .map(|p| p.1)
        .filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    let (cp_min, cp_max) = if !field_min.is_finite() || !field_max.is_finite() {
        (-0.5_f32, 0.5_f32)
    } else if (field_max - field_min).abs() < 1.0e-9 {
        let v = field_min as f32;
        (v - 0.5, v + 0.5)
    } else {
        (field_min as f32, field_max as f32)
    };
    let has_cp = cp.iter().any(|p| p.1.is_finite());
    // No saved field means no data surface. Painting an unsolved section with
    // `scalar_colour(0)` gave it the colormap's midpoint, so a scene opened with
    // no run drew a teal wing that read as "Cp = 0 everywhere" while the bar
    // said "Cp (no saved data)" - a hue that is a data value with no data behind
    // it. Geometry with no field is a *body*: it gets the neutral machined
    // aluminium the triangle-mesh builder uses for the same case, and the
    // colormap is reserved for values that exist.
    let shade = |v: f32| {
        if has_cp {
            scalar_colour(v, cp_min, cp_max, &colormap)
        } else {
            NEUTRAL_BODY_COLOUR
        }
    };
    let range_label = if has_cp {
        "Cp"
    } else {
        "Cp (no saved data)"
    };

    // A saved Cp field is a data surface and is drawn unlit so the hue is
    // exactly the colour the bar maps to. A section with no saved data is
    // *geometry*, and geometry takes the lit material path -- the same rule the
    // triangle-mesh builder follows. This path used to set the unlit flag
    // unconditionally, so a wing with no run data was shaded flat and read as a
    // decal rather than a body.
    let material_w = if has_cp { 1.0_f32 } else { 0.0 };
    let material = [0.0_f32, 0.6, 0.0, material_w];

    let cp_at = cp_values_at_points(pts, n_sec, cp);
    // Chord at a span station, metres.
    //
    // The section is normalised to a unit chord, so the planform is applied by
    // scaling it. With `sweep_deg` and `dihedral_deg` at zero the leading edge
    // stays at `x = 0` for every station, which is the flat sheet the VLM
    // integrates. When they are not zero this draws the same geometry
    // `stations_from_planform` hands the lattice: leading edge at
    // `(|z|*tan(sweep), |z|*tan(dihedral))` and the chord at its own station.
    // The two must agree, because a viewer showing a swept wing for a solve that
    // ignored the sweep is the display claiming a model nobody solved.
    //
    // The sweep term is `|z|`, not `z`: sweep shears the whole span the same way,
    // so both tips go aft. The signed form moved one tip forward and drew the
    // wing as a chevron with a kink at the centreline - alt text in
    // `docs/VALIDATION_GATES.md` ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â§11, and `swept_wing_render` was the picture.
    let chord_at = |z: f32| -> f32 {
        let t = (z.abs() / half_b).clamp(0.0, 1.0);
        root_chord_m + (tip_chord_m - root_chord_m) * t
    };
    // `d c / d z` for the surface slope. The taper is symmetric about the
    // centreline, so the slope changes sign there.
    let dc_dz_at = |z: f32| -> f32 {
        let slope = (tip_chord_m - root_chord_m) / half_b;
        if z > 0.0 {
            slope
        } else if z < 0.0 {
            -slope
        } else {
            0.0
        }
    };
    // Sweep shears the section downstream (aft, `+x`) as the span grows; dihedral
    // lifts each tip in `y`. Both are zero for a rectangular, unswept sheet, so
    // that case keeps its old vertices exactly.
    let tan_sweep = sweep_deg.to_radians().tan();
    let tan_dihedral = dihedral_deg.to_radians().tan();
    // `d(|z|)/dz` for each planform angle: `+1` outboard on the right, `-1` on
    // the left, `0` on the centreline. The shear itself is `|z| * tan(angle)`,
    // and this is its derivative, so a flat/unswept wing reduces to zero and the
    // surface normal follows the shear the vertices got.
    let sign_z = |z: f32| -> f32 {
        if z > 0.0 {
            1.0
        } else if z < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    let sweep_at = |z: f32| -> f32 { sign_z(z) * tan_sweep };
    let dihedral_at = |z: f32| -> f32 { sign_z(z) * tan_dihedral };
    // Where a section point sits in the scene, metres. A leading-edge offset is
    // constant across the section, so the drawn planform keeps its chord.
    //
    // The wing is drawn at the height the case flies it at, not on the datum.
    // `cases/wing_over_hills` states 30 m over 8 m hills; drawn at y = 0 it sits
    // inside the relief and shows a case nobody asked for. The terrain is
    // zero-mean, so y = 0 is its mean plane and a scene height is measured
    // from there - the same datum the orographic decay uses.
    //
    // One definition, deliberately: an earlier edit left a second `place` below
    // this one, which shadowed it. The shadowed copy carried the chevron sweep
    // and the live copy carried the height, so a fix to either looked like it had
    // not taken. There is one `place` and it does both.
    let place = |x: f32, y: f32, c: f32, z: f32| -> [f32; 3] {
        [
            x * c + z * sweep_at(z),
            y * c + z * dihedral_at(z) + ground_height_m,
            z,
        ]
    };
    let emit_sheet = !suppress_sheet;
    let span_rings: Vec<usize> = if emit_sheet {
        (0..=n_span).collect()
    } else {
        Vec::new()
    };
    for j in span_rings {
        let z = -half_b + (j as f32 / n_span as f32) * (2.0 * half_b);
        let c_j = chord_at(z);
        let dc_dz = dc_dz_at(z);
        for i in 0..n_sec {
            let x = pts[i][0] as f32;
            let y = pts[i][1] as f32;
            let cp = cp_at[i];
            let prev = pts[i.saturating_sub(1)];
            let next = pts[(i + 1).min(n_sec - 1)];
            let dx = (next[0] - prev[0]) as f32;
            let dy = (next[1] - prev[1]) as f32;
            // True surface normal on a tapered sheet: the section tangent crossed
            // with the sweep direction `(x dc/dz, y dc/dz, 1)`. For a constant
            // chord `dc/dz = 0` and this reduces exactly to the old
            // `(dy, -dx, 0)`, but on a tapered wing the surface is no longer a
            // prism and a purely in-section normal shades it as if it were.
            // The span direction also carries the sweep and dihedral shear, so
            // a swept or raised wing shades as the surface it is.
            let t_span = Vec3::new(
                x * dc_dz + sweep_at(z),
                y * dc_dz + dihedral_at(z),
                1.0,
            );
            let n = Vec3::new(dx, dy, 0.0)
                .cross(t_span)
                .normalize_or(Vec3::Y);
            let pos = place(x, y, c_j, z);
            mesh_vertices.push(MeshVertex {
                pos,
                normal: n.to_array(),
                color: shade(cp),
                surface: [0.0, 0.0],
                pbr: material,
            });
            pick_positions.push(pos);
            pick_cp.push(cp);
        }
    }

    // The section is a closed loop in Selig order: the first and last points are
    // both the trailing edge. The old loop ran `0..(n_sec - 1)`, which stopped one
    // panel short and left an open slit along the trailing edge on every span
    // station. The strip is a ring now, and the duplicate trailing-edge point (when
    // the airfoil carries one) is what closes it.
    let loop_closed = {
        let (a, b) = (pts[0], pts[n_sec - 1]);
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt() < 1.0e-9
    };
    let n_ring = if loop_closed { n_sec - 1 } else { n_sec };
    // Wrap over the ring, not over the point list. A Selig section carries the
    // trailing edge twice (`[1.0, -1.7e-17]` and `[1.0, +1.7e-17]`), and those two
    // points are not bit-identical, so wrapping to `n_sec - 1` closed the strip onto
    // a vertex no other panel used and left a 36-edge slit down both trailing edges.
    let next_i = |i: usize| -> usize {
        if loop_closed {
            (i + 1) % n_ring
        } else {
            (i + 1) % n_sec
        }
    };

    let mut mesh_indices = Vec::new();
    let mut pick_tris = Vec::new();
    let mut surface_full = false;
    let span_cells = if emit_sheet { n_span } else { 0 };
    for j in 0..span_cells {
        if surface_full {
            break;
        }
        for i in 0..n_ring {
            if pick_tris.len() + 2 > MAX_DISPLAY_TRIS {
                surface_full = true;
                break;
            }
            let i2 = next_i(i);
            let a = (j * n_sec + i) as u32;
            let b = (j * n_sec + i2) as u32;
            let c = ((j + 1) * n_sec + i2) as u32;
            let d = ((j + 1) * n_sec + i) as u32;
            mesh_indices.extend_from_slice(&[a, b, c, a, c, d]);
            pick_tris.push([a, b, c]);
            pick_tris.push([a, c, d]);
        }
    }

    // Tip caps. Without them the extruded section is an open shell: looking down
    // the span showed the back face of the far surface and the wing read as a bent
    // sheet, not a body. Each cap is its own fan of vertices because a cap is a
    // flat face -- sharing the strip's contour normals would smooth-shade it into
    // the surface and hide the edge.
    let mut capped_tips = 0usize;
    if emit_sheet && pick_tris.len() + 4 * n_sec <= MAX_DISPLAY_TRIS {
        // Signed area of the section in x-y decides which way the loop runs, so
        // the fan winding can be chosen to face outward instead of guessing.
        let mut area2 = 0.0_f32;
        for i in 0..n_ring {
            let i2 = next_i(i);
            area2 += pts[i][0] as f32 * pts[i2][1] as f32 - pts[i2][0] as f32 * pts[i][1] as f32;
        }
        let loop_is_ccw = area2 > 0.0;
        for (j, outward) in [(0usize, -1.0_f32), (n_span, 1.0_f32)] {
            let z = -half_b + (j as f32 / n_span as f32) * (2.0 * half_b);
            // The cap is the same section at the same spanwise chord, so it
            // scales with the strip it closes. A unit-chord cap on a tapered tip
            // would leave a lip around the end of the wing.
            let c_tip = chord_at(z);
            let first = mesh_vertices.len() as u32;
            let (mut sx, mut sy, mut scp) = (0.0_f32, 0.0_f32, 0.0_f32);
            for i in 0..n_sec {
                let x = pts[i][0] as f32;
                let y = pts[i][1] as f32;
                let c = cp_at[i];
                sx += x;
                sy += y;
                scp += c;
                let cap_pos = place(x, y, c_tip, z);
                mesh_vertices.push(MeshVertex {
                    pos: cap_pos,
                    normal: [0.0, 0.0, outward],
                    color: shade(c),
                    surface: [0.0, 0.0],
                    pbr: material,
                });
                pick_positions.push(cap_pos);
                pick_cp.push(c);
            }
            let n = n_sec as f32;
            let centroid = mesh_vertices.len() as u32;
            let cap_centroid = place(sx / n, sy / n, c_tip, z);
            mesh_vertices.push(MeshVertex {
                pos: cap_centroid,
                normal: [0.0, 0.0, outward],
                color: shade(scp / n),
                surface: [0.0, 0.0],
                pbr: material,
            });
            pick_positions.push(cap_centroid);
            pick_cp.push(scp / n);
            // Outward at +z needs the loop one way, outward at -z the other.
            let keep_order = (outward > 0.0) == loop_is_ccw;
            for i in 0..n_ring {
                let i2 = next_i(i);
                let (p, q) = (first + i as u32, first + i2 as u32);
                let tri = [centroid, p, q];
                let tri = if keep_order { tri } else { [centroid, q, p] };
                mesh_indices.extend_from_slice(&tri);
                pick_tris.push(tri);
            }
            capped_tips += 1;
        }
    }

    // Assembly bodies (fuselage / nacelles / engine housings / disks)
    // are appended before the wireframe, bounding box and ground are
    // taken, so framing, picking, wireframe and clip all cover the
    // whole aircraft, not just the wing. The wing's own buffers above
    // are untouched: its Cp colouring path is exactly as before.
    let wing_pick_tri_count = pick_tris.len();
    let mut bodies: Vec<DisplayBody> = Vec::new();
    let mut pick_body: Vec<Option<u32>> = vec![None; pick_positions.len()];
    let mut assembly_note: Option<String> = None;
    let mut body_tris_refused = 0usize;
    if let Some(ac) = assembly {
        if let Some(wing_component) = ac.first_wing() {
            let (wing_bbox_min, wing_bbox_max) = bbox_of(&mesh_vertices);
            bodies.push(DisplayBody {
                name: wing_component.name.clone(),
                kind: ComponentKind::Wing,
                material: wing_component.material.clone(),
                placement: PlacementSource::Reference,
                bbox_min: wing_bbox_min,
                bbox_max: wing_bbox_max,
                vertex_range: 0..mesh_vertices.len(),
                index_range: 0..mesh_indices.len(),
                pick_tri_range: 0..wing_pick_tri_count,
            });
            pick_body.fill(Some(0));
        }
        let (pending, mut notes, mut skipped) = assembly_bodies(ac, root_chord_m);
        let mut placement_notes: Vec<String> = Vec::new();
        for mut body in pending {
            // Assembly bodies are built at the datum; the wing sheet is
            // already at ground_height_m, so lift bodies to match before
            // any terrain lift moves the whole model together.
            for pos in &mut body.mesh.positions { pos.y += ground_height_m; }
            let placement_note = body.placement_note.clone();
            let name = body.name.clone();
            let tri_count = body.mesh.triangles.len();
            let appended = append_body(
                body,
                &mut BodyBuffers {
                    bodies: &mut bodies,
                    mesh_vertices: &mut mesh_vertices,
                    mesh_indices: &mut mesh_indices,
                    pick_positions: &mut pick_positions,
                    pick_body: &mut pick_body,
                    pick_cp: &mut pick_cp,
                    pick_tris: &mut pick_tris,
                },
            );
            if appended {
                if let Some(note) = placement_note {
                    placement_notes.push(note);
                }
            } else {
                body_tris_refused += tri_count;
                skipped.push(format!(
                    "{name} skipped (display surface budget of {MAX_DISPLAY_TRIS} triangles)"
                ));
            }
        }
        let drawn: Vec<&str> = bodies.iter().map(|b| b.name.as_str()).collect();
        let mut note = format!(
            "Assembly '{}': drawn {}.",
            ac.name,
            if drawn.is_empty() {
                "no components".to_string()
            } else {
                drawn.join(", ")
            }
        );
        if !placement_notes.is_empty() {
            note.push_str(&format!(
                " Derived placement defaults (the scene declares no position for these): {}.",
                placement_notes.join("; ")
            ));
        }
        if bodies
            .iter()
            .any(|b| b.placement == PlacementSource::Declared)
        {
            note.push_str(
                " Engine housings sit at the scene's declared positions (housing centre,                  assembly origin at the wing root quarter-chord).",
            );
        }
        notes.append(&mut skipped);
        for extra in notes {
            note.push(' ');
            note.push_str(&extra);
            if !extra.ends_with('.') {
                note.push('.');
            }
        }
        assembly_note = Some(note);
    }

    // Wireframe edges as camera-facing quad ribbons (never LineList).
    // Assembly bodies go first: the wing alone can exceed the wire
    // budget, and a wireframe that never reaches the fuselage would
    // make the bodies look unmeshed. The count and truncation note
    // still cover every triangle.
    // The assembly's non-lifting bodies, after the wing so their vertices never
    // shift a wing index. They are appended to `mesh_vertices`/`mesh_indices`
    // only: `pick_positions` and `pick_cp` stay the wing's, because a fuselage
    // has no pressure coefficient and a pick on it must not invent one.
    let mut parts_note: Option<String> = None;
    if !parts.is_empty() {
        let mut drawn = 0usize;
        let mut local_frame: Vec<&str> = Vec::new();
        for part in parts {
            // Union rule: a part already drawn as a named assembly body is
            // not drawn twice. The wing part is drawn only when the sheet
            // is suppressed (otherwise sheet + CAD wing = two surfaces).
            let wing_name = assembly.and_then(|ac| ac.first_wing()).map(|w| w.name.as_str());
            if Some(part.name.as_str()) == wing_name {
                if !suppress_sheet { continue; }
            } else if bodies.iter().any(|b| b.name == part.name) {
                continue;
            }
            if part.positions.is_empty() || part.triangles.is_empty() {
                continue;
            }
            if part.placement == PartPlacement::LocalFrame {
                local_frame.push(part.name.as_str());
            }
            let base = mesh_vertices.len() as u32;
            let tint = part.tint.unwrap_or([
                NEUTRAL_BODY_COLOUR[0],
                NEUTRAL_BODY_COLOUR[1],
                NEUTRAL_BODY_COLOUR[2],
            ]);
            for p in &part.positions {
                let v = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
                mesh_vertices.push(MeshVertex {
                    pos: v.to_array(),
                    // Filled in from the triangles below: a part with no normals
                    // would shade as one flat patch whatever its curvature.
                    normal: [0.0, 1.0, 0.0],
                    color: [tint[0], tint[1], tint[2], 1.0],
                    surface: [0.0, 0.0],
                    pbr: [0.15, 0.42, 0.0, 0.0],
                });
            }
            let first_vertex = base as usize;
            for tri in &part.triangles {
                if tri[0] >= part.positions.len()
                    || tri[1] >= part.positions.len()
                    || tri[2] >= part.positions.len()
                {
                    continue;
                }
                let (i0, i1, i2) = (
                    first_vertex + tri[0],
                    first_vertex + tri[1],
                    first_vertex + tri[2],
                );
                // Area-weighted vertex normals from the part's own triangles, so a
                // fuselage shades as a body. `normalize_or` keeps a degenerate
                // triangle from writing NaN into every vertex that shares it.
                let a = Vec3::from_array(mesh_vertices[i0].pos);
                let b = Vec3::from_array(mesh_vertices[i1].pos);
                let c = Vec3::from_array(mesh_vertices[i2].pos);
                let n = (b - a).cross(c - a);
                for idx in [i0, i1, i2] {
                    let acc = Vec3::from_array(mesh_vertices[idx].normal);
                    mesh_vertices[idx].normal = (acc + n).to_array();
                }
                mesh_indices.extend_from_slice(&[i0 as u32, i1 as u32, i2 as u32]);
                drawn += 1;
            }
            // Normalise now that every triangle has contributed.
            for v in mesh_vertices.iter_mut().skip(first_vertex) {
                let n = Vec3::from_array(v.normal);
                if n.length_squared() > 1.0e-20 {
                    v.normal = n.normalize().to_array();
                } else {
                    v.normal = [0.0, 1.0, 0.0];
                }
            }
        }
        if drawn == 0 {
            parts_note = Some(
                "The assembly's non-lifting bodies are not drawn: every part had no \
vertices or no triangles.".to_string(),
            );
        } else if !local_frame.is_empty() {
            // The contract declares a placement for an engine only, so the rest
            // are drawn where their builder left them. Saying so is the whole
            // difference between a view aid and a claim about the aircraft.
            parts_note = Some(format!(
                "Non-lifting bodies are drawn from the assembly's validated CAD parts \
({drawn} triangles). {} have no declared position in the assembly contract (only an engine \
carries `position`), so they are drawn in their own local frame - this is a view \
aid, not a laid-out airframe.",
                local_frame.join(", ")
            ));
        } else {
            parts_note = Some(format!(
                "Non-lifting bodies are drawn from the assembly's validated CAD parts \
({drawn} triangles)."
            ));
        }
    }

    // Wireframe edges as camera-facing quad ribbons (never LineList)
    let mut wire_vertices = Vec::new();
    let wire_drawn = pick_tris.len().min(MAX_WIRE_TRIS);
    let wire_order = (wing_pick_tri_count..pick_tris.len())
        .chain(0..wing_pick_tri_count)
        .take(MAX_WIRE_TRIS);
    for tri_index in wire_order {
        let tri = &pick_tris[tri_index];
        for &(u, v) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let p0 = Vec3::from_array(pick_positions[u as usize]);
            let p1 = Vec3::from_array(pick_positions[v as usize]);
            push_ribbon_segment(&mut wire_vertices, p0, p1, [0.15, 0.18, 0.22, 0.85]);
        }
    }

    // CPU RK2 streamlines seeded from an upstream rake at mid-span (z = 0).
    // Display aid only: fed by the saved alpha and cl, not saved data.
    let alpha = (alpha_deg as f32).to_radians();
    let cl = cl as f32;
    let vel_at = |p: Vec3| -> Vec3 {
        let u_inf = Vec3::new(alpha.cos(), alpha.sin(), 0.0);
        // Bound vortex + doublet approximation around quarter-chord (0.25, 0, 0)
        let r = Vec3::new(p.x - 0.25, p.y, 0.0);
        let r2 = r.length_squared().max(0.035);
        let gamma = 0.5 * cl;
        let v_vortex = Vec3::new(r.y, -r.x, 0.0) * (gamma / (2.0 * std::f32::consts::PI * r2));
        u_inf + v_vortex
    };

    // The streamline and slice fields are computed in the section's normalised
    // space (there the vortex sits at `x = 0.25` of a unit chord and the doublet
    // core radius means something), then scaled into metres with the root chord
    // so they land on the section that is actually drawn.
    let c_ref = root_chord_m;
    let mut stream_vertices = Vec::new();
    let n_lines = 18.min(MAX_STREAMLINES);
    let n_steps = 80.min(MAX_STREAMLINE_PTS);
    let dt = 0.035_f32;
    for l in 0..n_lines {
        let y0 = -0.45 + 0.90 * (l as f32 / (n_lines - 1) as f32);
        let mut p = Vec3::new(-0.85, y0, 0.0);
        for _ in 0..n_steps {
            let k1 = vel_at(p);
            let k2 = vel_at(p + k1 * (0.5 * dt));
            let p_next = p + k2 * dt;
            let spd = k2.length();
            // With `vel_at` normalised by the freestream, `1 - (V/Vinf)^2`
            // is the incompressible pressure coefficient of the same flow, so
            // the wake is coloured on the same scale as the surface.
            let col = shade(1.0 - spd * spd);
            push_ribbon_segment(&mut stream_vertices, p * c_ref, p_next * c_ref, col);
            p = p_next;
        }
    }

    // Mid-span velocity slice colored quad grid
    let nx = 28usize;
    let ny = 16usize;
    let mut slice_vertices = Vec::with_capacity((nx + 1) * (ny + 1));
    for iy in 0..=ny {
        let y = -0.55 + 1.10 * (iy as f32 / ny as f32);
        for ix in 0..=nx {
            let x = -0.75 + 2.50 * (ix as f32 / nx as f32);
            let spd = vel_at(Vec3::new(x, y, 0.0)).length();
            let mut col = shade(1.0 - spd * spd);
            col[3] = 0.35;
            slice_vertices.push(MeshVertex {
                pos: [x * c_ref, y * c_ref, -0.002],
                normal: [0.0, 0.0, 1.0],
                color: col,
                surface: [0.0, 0.0],
                pbr: [0.0, 0.6, 0.0, 1.0],
            });
        }
    }
    let mut slice_indices = Vec::with_capacity(nx * ny * 6);
    for iy in 0..ny {
        for ix in 0..nx {
            let a = (iy * (nx + 1) + ix) as u32;
            let b = a + 1;
            let c = a + (nx as u32 + 1) + 1;
            let d = a + (nx as u32 + 1);
            slice_indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    let (mut bbox_min, mut bbox_max) = bbox_of(&mesh_vertices);

    // Flight height over terrain. The terrain heights are true heights
    // over the y = 0 datum (the datum the orographic decay
    // `exp(-2*pi*z/L)` is evaluated from), so the model is lifted to
    // the scene's stated flight height instead of being drawn at
    // ground level inside the hills. The lift is one translation of
    // every model buffer, applied before the ground is appended, so
    // mesh, pick positions, wireframe, streamlines, slice, body
    // bounds and the model box cannot disagree about where the model
    // is; the clip plane (z, span) is untouched by a y lift. With no
    // terrain nothing moves: the wing-only view is byte-identical.
    let mut terrain_note: Option<String> = None;
    let mut model_lift_m = 0.0_f32;
    let mut ground_y_below_model_m: Option<f32> = None;
    if let Some(t) = terrain {
        let peak = t
            .heights
            .iter()
            .copied()
            .filter(|h| h.is_finite())
            .fold(f64::NEG_INFINITY, f64::max);
        let trough = t
            .heights
            .iter()
            .copied()
            .filter(|h| h.is_finite())
            .fold(f64::INFINITY, f64::min);
        let (peak, trough) = if peak.is_finite() {
            (peak, trough)
        } else {
            (0.0, 0.0)
        };
        // Display x is terrain x; display z (span) is terrain y.
        let centre = 0.5 * (bbox_min + bbox_max);
        let ground_below = t.height_at(centre.x as f64, centre.z as f64);
        ground_y_below_model_m = Some(ground_below as f32);
        // A stated height the preflight would refuse (negative or not
        // a number) is not silently used or silently dropped: it is
        // named, and the derived default below is used instead.
        // Stated height may arrive via flight_height_m (assembly path)
        // or already applied to the wing via WingDisplay::at_height
        // (parts path); either way lift only the difference so the
        // model is never lifted twice.
        let stated = match flight_height_m {
            Some(h) if h.is_finite() && h >= 0.0 => Some(h),
            _ if ground_height_m != 0.0 => Some(ground_height_m as f64),
            _ => None,
        };
        let refused = match flight_height_m {
            Some(h) if stated.is_none() => {
                format!(" The stated flight height {h} m is not a non-negative number and was refused (preflight bad_flight_height).")
            }
            _ => String::new(),
        };
        let (lift, mut note) = if let Some(h) = stated {
            let lowest = bbox_min.y as f64 + (h - ground_height_m as f64);
            let mut note = format!(
                "Terrain: model drawn at the stated flight height {h:.1} m above the ground                  datum (wing plane; terrain peak {peak:.1} m, ground under the model centre                  {ground_below:.1} m, lowest point of the model {lowest:.1} m)."
            );
            if lowest < ground_below {
                note.push_str(
                    " That stated height puts the model into the ground under it; it is drawn                      as stated, not raised.",
                );
            } else if lowest < peak {
                note.push_str(
                    " The highest terrain rises above the model's lowest point, so hills near                      the peak can intersect the model; that is the stated case, drawn as stated.",
                );
            }
            ((h - ground_height_m as f64) as f32, note)
        } else if peak - trough > 1.0e-9 {
            // No stated height over hills: deriving one is a display
            // default, labelled as such, never a silent burial. The
            // lowest point of the model clears the highest terrain
            // point by the stated clearance.
            const DERIVED_CLEARANCE_M: f64 = 1.0;
            let lift = peak + DERIVED_CLEARANCE_M - bbox_min.y as f64;
            (
                lift as f32,
                format!(
                    "Terrain: the scene states no flight height (flight_height_m, wing                      ground_height_m, wind.flight_height_m), so a derived display default is                      used: the model's lowest point is drawn {DERIVED_CLEARANCE_M:.1} m above                      the highest terrain point (peak {peak:.1} m, wing plane {lift:.1} m above                      the ground datum). This height is display-only; `run` refuses terrain                      without a stated height (terrain_without_flight_height)."
                ),
            )
        } else {
            // Level terrain, no stated height: rest the model's lowest
            // point on the surface rather than burying it under a flat
            // plateau, and say that is what was derived.
            let lift = peak - bbox_min.y as f64;
            (
                lift as f32,
                format!(
                    "Terrain: level ground at {peak:.1} m and the scene states no flight                      height, so a derived display default rests the model's lowest point on                      the surface (wing plane {lift:.1} m above the ground datum). This height                      is display-only."
                ),
            )
        };
        note.push_str(&refused);
        if lift > 60.0 {
            note.push_str(
                " At this height the initial framing cannot include both model and ground                  (camera distance limit); Frame Model centres the aircraft.",
            );
        }
        terrain_note = Some(note);
        model_lift_m = lift;
        if lift != 0.0 {
            for v in &mut mesh_vertices {
                v.pos[1] += lift;
            }
            for pos in &mut pick_positions {
                pos[1] += lift;
            }
            for v in wire_vertices.iter_mut().chain(stream_vertices.iter_mut()) {
                v.pos[1] += lift;
            }
            for v in &mut slice_vertices {
                v.pos[1] += lift;
            }
            for body in &mut bodies {
                body.bbox_min.y += lift;
                body.bbox_max.y += lift;
            }
            bbox_min.y += lift;
            bbox_max.y += lift;
        }
    }

    // `WingDisplay::height_m` is a height above the terrain's mean plane, which
    // is the coordinate system's ground plane. Only a wing *above* that plane
    // moves the catcher and the datum grid down to it; at zero the section is on
    // the datum and the small drop keeps them from z-fighting with the lower
    // surface.
    let ground_plane_y = if height_is_usable && ground_height_m > 0.0 {
        Some(0.0)
    } else {
        None
    };
    // The datum grid belongs on the ground plane the case measures its height
    // from, and it has to span the model: it used to be a fixed 1.5 m square
    // sitting 0.35 m below the origin, which under a 10 m trainer (or a wing
    // drawn at 30 m) was a two-pixel speck that read as a stray line.
    let grid_span = ((bbox_max.x - bbox_min.x).abs())
        .max((bbox_max.z - bbox_min.z).abs())
        .max(1.5)
        * 1.5;
    // The grid belongs on the *same* plane as the shadow receiver, just above
    // it. It used to be dropped a flat 0.05 m below the model, while the
    // receiver quad sits only `0.002 * height` (or 1e-5 m) under it - so the
    // quad was on top and hid every grid line, and the axes triad standing on
    // the grid lost its two horizontal arms to the same quad and showed as a
    // lone green spike (`cases/swept_wing_render`, `first_flight_naca0012`).
    // The receiver's own plane is the authority; the lift is a fraction of the
    // scene's extent, so it clears depth precision at any model size and is
    // invisible to the eye.
    let receiver_plane_y = ground_plane_y.unwrap_or_else(|| {
        let (lo, _) = ground_receiver_bounds(bbox_min, bbox_max);
        lo.y
    });
    let scene_extent = (bbox_max - bbox_min).length().max(1.0);
    let grid_y = receiver_plane_y + GRID_LIFT_FRAC * scene_extent;
    // A terrain scene's ground is the terrain. A flat datum grid at `y = 0` is
    // *inside* the hills - `cases/wing_over_hills` has 8 m of relief - so the
    // grid was drawn and never seen, and the triad's two horizontal arms went
    // with it. The grid follows the surface there, over the terrain's own
    // extent, with the lift measured against that extent so it clears the mesh
    // at any scale.
    let grid_vertices = match terrain {
        Some(t) => {
            let half = 0.5 * t.extent_m as f32;
            let lift = GRID_LIFT_FRAC * t.extent_m as f32;
            build_ground_grid_and_axes_on(half, |x, z| {
                t.height_at(x as f64, z as f64) as f32 + lift
            })
        }
        None => build_ground_grid_and_axes(grid_span, grid_y),
    };
    // Report the shortfall instead of drawing a wireframe that looks complete
    // while part of the mesh has no edges.
    let wire_truncated =
        (wire_drawn < pick_tris.len()).then_some((wire_drawn, pick_tris.len()));

    // If the triangle budget (or a truncated surface) kept a tip cap off, the body
    // is still an open shell and the view must say so rather than show a hole that
    // reads as geometry.
    let expected_tris = n_span * n_ring * 2 + 2 * n_ring + body_tris_refused
        + (pick_tris.len() - wing_pick_tri_count);
    let surface_truncated = (emit_sheet && (capped_tips < 2 || pick_tris.len() < expected_tris))
        .then_some((pick_tris.len(), expected_tris.max(pick_tris.len())));

    // A cast shadow needs a surface to land on. The quad is appended after the
    // bounds above, so it neither grows the model box nor enters picking.
    let ground_from = mesh_vertices.len();
    push_ground_receiver(
        &mut mesh_vertices,
        &mut mesh_indices,
        bbox_min,
        bbox_max,
        ground_plane_y,
        terrain,
    );
    let ground_extent_m = ground_span_of(&mesh_vertices, ground_from);
    let ground_bounds = ground_bounds_of(&mesh_vertices, ground_from);

    let mut snap = DisplaySnapshot {
        version,
        mesh_vertices,
        mesh_indices,
        wire_vertices,
        grid_vertices,
        stream_vertices,
        slice_vertices,
        slice_indices,
        bbox_min,
        bbox_max,
        ground_extent_m,
        ground_bounds,
        pick_positions,
        pick_body,
        pick_cp,
        pick_tris,
        pick_quantity: PickQuantity::PressureCoefficient,
        wire_truncated,
        surface_truncated,
        planform_note,
        flow_note: None,
        bodies,
        assembly_note,
        terrain_note,
        model_lift_m,
        ground_y_below_model_m,
    };
    // The bodies that could not be drawn ride on the view's one note channel.
    if let Some(note) = parts_note {
        snap.push_view_note(note);
    }
    (
        snap,
        ScalarRange {
            label: range_label.to_string(),
            min_val: cp_min,
            max_val: cp_max,
        },
    )
}


/// Maps saved `(x, cp)` pairs to airfoil point indices.
///
/// Same count: same index. Different count: nearest saved `x` on
/// the same surface branch (upper surface up to and including the
/// leading-edge point, lower surface after it). Missing or
/// non-finite entries give Cp 0.
fn cp_values_at_points(pts: &[[f64; 2]], n_sec: usize, cp: &[(f64, f64)]) -> Vec<f32> {
    if cp.len() == n_sec {
        return (0..n_sec)
            .map(|i| {
                let v = cp[i].1;
                if v.is_finite() { v as f32 } else { 0.0 }
            })
            .collect();
    }
    if cp.is_empty() {
        return vec![0.0; n_sec];
    }
    let le = (0..n_sec)
        .min_by(|&a, &b| pts[a][0].total_cmp(&pts[b][0]))
        .unwrap_or(0);
    let xs: Vec<f64> = cp.iter().map(|c| c.0).collect();
    let saved_le = (0..xs.len())
        .min_by(|&a, &b| xs[a].total_cmp(&xs[b]))
        .unwrap_or(0);
    let branch = |idx: usize| -> usize {
        // Index range in the saved list for this branch, in list order.
        let range = if idx <= le {
            0..saved_le + 1
        } else {
            saved_le..xs.len()
        };
        range
            .min_by(|&a, &b| (xs[a] - pts[idx][0]).abs().total_cmp(&(xs[b] - pts[idx][0]).abs()))
            .unwrap_or(usize::MAX)
    };
    (0..n_sec)
        .map(|i| {
            let j = branch(i);
            if j == usize::MAX || !cp[j].1.is_finite() {
                0.0
            } else {
                cp[j].1 as f32
            }
        })
        .collect()
}

fn push_ribbon_segment(out: &mut Vec<RibbonVertex>, p0: Vec3, p1: Vec3, color: [f32; 4]) {
    let tan = (p1 - p0).normalize_or(Vec3::X).to_array();
    let v0l = RibbonVertex { pos: p0.to_array(), tangent: tan, side: -1.0, color };
    let v0r = RibbonVertex { pos: p0.to_array(), tangent: tan, side: 1.0, color };
    let v1r = RibbonVertex { pos: p1.to_array(), tangent: tan, side: 1.0, color };
    let v1l = RibbonVertex { pos: p1.to_array(), tangent: tan, side: -1.0, color };
    out.extend_from_slice(&[v0l, v0r, v1r, v0l, v1r, v1l]);
}

/// CPU ray-cast pick: AABB broadphase + Moller-Trumbore triangle intersection.
pub fn pick_mesh(snap: &DisplaySnapshot, ray_origin: Vec3, ray_dir: Vec3) -> Option<PickHit> {
    if !ray_intersects_aabb(ray_origin, ray_dir, snap.bbox_min - Vec3::splat(0.1), snap.bbox_max + Vec3::splat(0.1)) {
        return None;
    }
    let mut best_t = f32::INFINITY;
    let mut best_hit: Option<PickHit> = None;
    for &[i0, i1, i2] in &snap.pick_tris {
        let a = Vec3::from_array(snap.pick_positions[i0 as usize]);
        let b = Vec3::from_array(snap.pick_positions[i1 as usize]);
        let c = Vec3::from_array(snap.pick_positions[i2 as usize]);
        if let Some((t, u, v)) = moller_trumbore(ray_origin, ray_dir, a, b, c) {
            if t < best_t {
                best_t = t;
                let w = 1.0 - u - v;
                let value = w * snap.pick_cp[i0 as usize]
                    + u * snap.pick_cp[i1 as usize]
                    + v * snap.pick_cp[i2 as usize];
                // A non-wing assembly body carries no Cp: report the
                // component and the point, never a pressure coefficient
                // the body does not have.
                let body = snap
                    .pick_body
                    .get(i0 as usize)
                    .copied()
                    .flatten()
                    .and_then(|idx| snap.bodies.get(idx as usize));
                let is_field_body = body.is_none_or(|b| b.kind == ComponentKind::Wing);
                let quantity = if is_field_body {
                    snap.pick_quantity
                } else {
                    PickQuantity::Scalar
                };
                let speed_ratio = match quantity {
                    PickQuantity::PressureCoefficient => Some((1.0 - value).max(0.0).sqrt()),
                    PickQuantity::Scalar => None,
                };
                best_hit = Some(PickHit {
                    point: ray_origin + ray_dir * t,
                    value: if is_field_body { value } else { 0.0 },
                    speed_ratio,
                    quantity,
                    component: body.map(|b| b.name.clone()),
                });
            }
        }
    }
    best_hit
}

fn ray_intersects_aabb(ro: Vec3, rd: Vec3, bmin: Vec3, bmax: Vec3) -> bool {
    let mut tmin = f32::NEG_INFINITY;
    let mut tmax = f32::INFINITY;
    for k in 0..3 {
        let inv = if rd[k].abs() > 1e-8 { 1.0 / rd[k] } else { 1e8 };
        let t0 = (bmin[k] - ro[k]) * inv;
        let t1 = (bmax[k] - ro[k]) * inv;
        tmin = tmin.max(t0.min(t1));
        tmax = tmax.min(t0.max(t1));
    }
    tmax >= tmin.max(0.0)
}

/// One surface probe answer (item 19): where the ray landed, on which
/// triangle, on which component class, and the chordwise position x/c of
/// the hit within that component's own streamwise extent.
///
/// `x_over_c` is measured from the hit body's bounding box along the
/// scene's streamwise axis: a wing's box runs from its leading edge at
/// `x_min` to its trailing edge at `x_max`, so `x_over_c` is the fraction
/// of chord the hit point sits at ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â 0 at the leading edge, 1 at the
/// trailing edge. It is the raw fraction: a hit point outside the box
/// (possible only through float error on a grazing ray) reports a value
/// outside `[0, 1]` as measured, never a clamped sticker. `class` is the
/// component kind under the hit, or `None` for a section-only view with
/// no assembly. `triangle_id` indexes `DisplaySnapshot::pick_tris`, so
/// the answer is traceable to the exact drawn triangle.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeHit {
    pub point: Vec3,
    pub triangle_id: usize,
    pub class: Option<ComponentKind>,
    pub component: Option<String>,
    /// Streamwise fraction along the hit body's extent: 0 at `bbox_min.x`,
    /// 1 at `bbox_max.x`. `None` when the body has no streamwise extent
    /// (a degenerate box), because a fraction of nothing is not a number.
    pub x_over_c: Option<f64>,
    /// Scalar at the hit (Cp or the field scalar of the snapshot).
    pub value: f32,
    pub quantity: PickQuantity,
}

/// Probe the drawn surface at a ray: the nearest hit triangle, its
/// component class, and the chordwise fraction of the hit.
///
/// A miss returns `None` ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â a ray that touches nothing has no probe
/// answer, and inventing one (snapping to the nearest point, reporting
/// the ray origin) would put a sticker on a place the cursor never
/// touched. A hit on a body whose streamwise extent is zero reports
/// `x_over_c: None` for the same reason.
///
/// Axis convention: the scene's streamwise axis is `x` (nose at smaller
/// `x`, trailing edge at larger `x`), matching `VlmStation::x_le_m`
/// positivity ("positive is aft"). The fraction is taken from the hit
/// body's own box, so a wing, a fuselage and a nacelle each report x/c
/// against their own length rather than the whole aircraft's.
pub fn probe_mesh(
    snap: &DisplaySnapshot,
    ray_origin: Vec3,
    ray_dir: Vec3,
) -> Option<ProbeHit> {
    if !ray_intersects_aabb(ray_origin, ray_dir, snap.bbox_min - Vec3::splat(0.1), snap.bbox_max + Vec3::splat(0.1)) {
        return None;
    }
    let mut best_t = f32::INFINITY;
    let mut best: Option<ProbeHit> = None;
    for (tri_idx, &[i0, i1, i2]) in snap.pick_tris.iter().enumerate() {
        let (Some(p0), Some(p1), Some(p2)) = (
            snap.pick_positions.get(i0 as usize),
            snap.pick_positions.get(i1 as usize),
            snap.pick_positions.get(i2 as usize),
        ) else {
            return None;
        };
        let a = Vec3::from_array(*p0);
        let b = Vec3::from_array(*p1);
        let c = Vec3::from_array(*p2);
        if let Some((t, u, v)) = moller_trumbore(ray_origin, ray_dir, a, b, c) {
            if t < best_t {
                best_t = t;
                let w = 1.0 - u - v;
                let at = |i: u32| snap.pick_cp.get(i as usize).copied().unwrap_or(0.0);
                let value = w * at(i0) + u * at(i1) + v * at(i2);
                let body = snap
                    .pick_body
                    .get(i0 as usize)
                    .copied()
                    .flatten()
                    .and_then(|idx| snap.bodies.get(idx as usize));
                let point = ray_origin + ray_dir * t;
                let (lo, hi) = match body {
                    Some(b) => (b.bbox_min.x, b.bbox_max.x),
                    None => (snap.bbox_min.x, snap.bbox_max.x),
                };
                let extent = (hi - lo) as f64;
                let x_over_c = if extent > 0.0 && extent.is_finite() {
                    Some((point.x - lo) as f64 / extent)
                } else {
                    None
                };
                let is_field_body = body.is_none_or(|b| b.kind == ComponentKind::Wing);
                best = Some(ProbeHit {
                    point,
                    triangle_id: tri_idx,
                    class: body.map(|b| b.kind),
                    component: body.map(|b| b.name.clone()),
                    x_over_c,
                    value: if is_field_body { value } else { 0.0 },
                    quantity: if is_field_body {
                        snap.pick_quantity
                    } else {
                        PickQuantity::Scalar
                    },
                });
            }
        }
    }
    best
}

fn moller_trumbore(ro: Vec3, rd: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<(f32, f32, f32)> {
    let e1 = b - a;
    let e2 = c - a;
    let h = rd.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = ro - a;
    let u = inv_det * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = inv_det * rd.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = inv_det * e2.dot(q);
    (t > 1e-4).then_some((t, u, v))
}

/// Converts any `LiveFieldSnapshot` from a running solver into a 3D `DisplaySnapshot`
/// with a numeric `ScalarRange` for the color bar and hover readout.
pub fn build_live_snapshot(
    version: u64,
    frame: &LiveFrame,
    cmap: ColorMap,
    displacement_exaggeration: f32,
) -> (DisplaySnapshot, ScalarRange) {
    // A viewer-supplied factor must be a real number; anything else would draw
    // a geometry that is not the model, so it falls back to true scale.
    let exaggeration = if displacement_exaggeration.is_finite() && displacement_exaggeration >= 0.0 {
        displacement_exaggeration
    } else {
        DEFAULT_DISPLACEMENT_EXAGGERATION
    };
    match &frame.field {
        LiveFieldSnapshot::PoiseuilleProfile(profile) => {
            // A 1-point profile has no quads; draw it, do not index past it.
            let ny = profile.len();
            let u_max = profile.iter().copied().fold(1e-9_f64, f64::max) as f32;
            let mut mesh_vertices = Vec::with_capacity(ny * 2);
            let mut pick_positions = Vec::with_capacity(ny * 2);
            let mut pick_cp = Vec::with_capacity(ny * 2);
            let denom = (ny.max(2) - 1) as f32;
            for (iy, &u_val) in profile.iter().enumerate() {
                let y = iy as f32 / denom;
                let u_f = u_val as f32;
                let t = (u_f / u_max).clamp(0.0, 1.0);
                let col = map_scalar(t, &cmap);
                let h = 0.35 * t;
                for z in [-0.2_f32, 0.2_f32] {
                    let pos = [h, y - 0.5, z];
                    mesh_vertices.push(MeshVertex {
                        pos,
                        normal: [1.0, 0.0, 0.0],
                        color: col,
                        surface: [0.0, 0.0],
                        pbr: [0.0, 0.6, 0.0, 1.0],
                    });
                    pick_positions.push(pos);
                    pick_cp.push(u_f);
                }
            }
            let mut mesh_indices = Vec::new();
            let mut pick_tris = Vec::new();
            for iy in 0..ny.saturating_sub(1) {
                let a = (iy * 2) as u32;
                let b = a + 1;
                let c = a + 3;
                let d = a + 2;
                mesh_indices.extend_from_slice(&[a, b, c, a, c, d]);
                pick_tris.push([a, b, c]);
                pick_tris.push([a, c, d]);
            }
            let (bbox_min, bbox_max) = bbox_of(&mesh_vertices);
            let snap = DisplaySnapshot {
                version,
                mesh_vertices,
                mesh_indices,
                wire_vertices: Vec::new(),
                grid_vertices: build_ground_grid_and_axes(1.0, -0.6),
                stream_vertices: Vec::new(),
                slice_vertices: Vec::new(),
                slice_indices: Vec::new(),
                bbox_min,
                bbox_max,
                // No ground receiver is emitted on this path.
                ground_extent_m: 0.0,
                pick_body: vec![None; pick_positions.len()],
            ground_bounds: None,
                pick_positions,
                pick_cp,
                pick_tris,
                pick_quantity: PickQuantity::Scalar,
                wire_truncated: None,
            surface_truncated: None,
            // This path draws geometry, not a planform the scene named.
            planform_note: None,
            flow_note: None,
            bodies: Vec::new(),
            assembly_note: None,
            terrain_note: None,
            model_lift_m: 0.0,
            ground_y_below_model_m: None,
            };
            (
                snap,
                ScalarRange {
                    label: "u (m/s)".to_string(),
                    min_val: 0.0,
                    max_val: u_max,
                },
            )
        }
        LiveFieldSnapshot::ScalarTrace {
            label,
            primary,
            secondary,
        } => {
            // No spatial field: crack length and Miner damage are scalars, not a
            // flow profile. Draw nothing and report the scalars so the readout
            // says what they are instead of colouring them as a velocity.
            let snap = DisplaySnapshot {
                version,
                mesh_vertices: Vec::new(),
                mesh_indices: Vec::new(),
                wire_vertices: Vec::new(),
                grid_vertices: build_ground_grid_and_axes(1.0, -0.6),
                stream_vertices: Vec::new(),
                slice_vertices: Vec::new(),
                slice_indices: Vec::new(),
                bbox_min: Vec3::new(-1.0, -1.0, -1.0),
                bbox_max: Vec3::new(1.0, 1.0, 1.0),
                // No ground is emitted for a 2D slice; the field is the subject.
                ground_extent_m: 0.0,
            ground_bounds: None,
                pick_positions: Vec::new(),
                pick_body: Vec::new(),
                pick_cp: Vec::new(),
                pick_tris: Vec::new(),
                pick_quantity: PickQuantity::Scalar,
                wire_truncated: None,
            surface_truncated: None,
            // This path draws geometry, not a planform the scene named.
            planform_note: None,
            flow_note: None,
            bodies: Vec::new(),
            assembly_note: None,
            terrain_note: None,
            model_lift_m: 0.0,
            ground_y_below_model_m: None,
            };
            (
                snap,
                ScalarRange {
                    label: format!("{label}: {primary:.6e} / {secondary:.6e}"),
                    min_val: primary.min(*secondary) as f32,
                    max_val: primary.max(*secondary) as f32,
                },
            )
        }
        LiveFieldSnapshot::Flow2dSlice {
            nx,
            ny,
            ux,
            uy,
            q_crit: _,
            particles,
            streaklines,
        } => {
            let nx = (*nx).max(2);
            let ny = (*ny).max(2);
            let aspect = nx as f32 / ny as f32;
            let mut speeds = Vec::with_capacity(nx * ny);
            let mut s_max = 1e-6_f32;
            for idx in 0..(nx * ny) {
                let vx = *ux.get(idx).unwrap_or(&0.0) as f32;
                let vy = *uy.get(idx).unwrap_or(&0.0) as f32;
                let s = (vx * vx + vy * vy).sqrt();
                s_max = s_max.max(s);
                speeds.push(s);
            }
            let mut mesh_vertices = Vec::with_capacity(nx * ny);
            let mut pick_positions = Vec::with_capacity(nx * ny);
            let mut pick_cp = Vec::with_capacity(nx * ny);
            let mut stream_vertices = Vec::new();
            let stride_x = (nx / 24).max(1);
            let stride_y = (ny / 16).max(1);
            for iy in 0..ny {
                let y = iy as f32 / (ny - 1) as f32 - 0.5;
                for ix in 0..nx {
                    let x = (ix as f32 / (nx - 1) as f32) * aspect;
                    let idx = iy * nx + ix;
                    let spd = speeds[idx];
                    let col = map_scalar(spd / s_max, &cmap);
                    let pos = [x, y, 0.0];
                    mesh_vertices.push(MeshVertex {
                        pos,
                        normal: [0.0, 0.0, 1.0],
                        color: col,
                        surface: [0.0, 0.0],
                        pbr: [0.0, 0.6, 0.0, 1.0],
                    });
                    pick_positions.push(pos);
                    pick_cp.push(spd);

                    if ix % stride_x == 0 && iy % stride_y == 0 && spd > 1e-6 {
                        let vx = *ux.get(idx).unwrap_or(&0.0) as f32;
                        let vy = *uy.get(idx).unwrap_or(&0.0) as f32;
                        let scale = 0.05 / s_max;
                        let p0 = Vec3::new(x, y, 0.008);
                        let p1 = Vec3::new(x + vx * scale, y + vy * scale, 0.008);
                        push_segment(&mut stream_vertices, p0, p1, [1.0, 1.0, 1.0, 0.85]);
                    }
                }
            }
            let to_display = |pt: [f64; 2]| -> Vec3 {
                let px = pt[0].clamp(0.0, (nx - 1) as f64);
                let py = pt[1].clamp(0.0, (ny - 1) as f64);
                let x = (px as f32 / (nx - 1) as f32) * aspect;
                let y = py as f32 / (ny - 1) as f32 - 0.5;
                Vec3::new(x, y, 0.008)
            };
            for &p in particles {
                let c = to_display(p);
                push_ribbon_segment(
                    &mut stream_vertices,
                    Vec3::new(c.x - 0.008, c.y, 0.008),
                    Vec3::new(c.x + 0.008, c.y, 0.008),
                    [1.0, 1.0, 1.0, 0.9],
                );
                push_ribbon_segment(
                    &mut stream_vertices,
                    Vec3::new(c.x, c.y - 0.008, 0.008),
                    Vec3::new(c.x, c.y + 0.008, 0.008),
                    [1.0, 1.0, 1.0, 0.9],
                );
            }
            for line in streaklines {
                if line.len() < 2 {
                    continue;
                }
                let n_pts = line.len().min(200);
                for w in line[..n_pts].windows(2) {
                    let p0 = to_display(w[0]);
                    let p1 = to_display(w[1]);
                    push_segment(&mut stream_vertices, p0, p1, [0.35, 0.85, 1.0, 0.7]);
                }
            }
            let mut mesh_indices = Vec::with_capacity((nx - 1) * (ny - 1) * 6);
            let mut pick_tris = Vec::with_capacity((nx - 1) * (ny - 1) * 2);
            for iy in 0..(ny - 1) {
                for ix in 0..(nx - 1) {
                    let a = (iy * nx + ix) as u32;
                    let b = a + 1;
                    let c = a + nx as u32 + 1;
                    let d = a + nx as u32;
                    mesh_indices.extend_from_slice(&[a, b, c, a, c, d]);
                    pick_tris.push([a, b, c]);
                    pick_tris.push([a, c, d]);
                }
            }
            let snap = DisplaySnapshot {
                version,
                mesh_vertices,
                mesh_indices,
                wire_vertices: Vec::new(),
                grid_vertices: build_ground_grid_and_axes(aspect.max(1.5), -0.6),
                stream_vertices,
                slice_vertices: Vec::new(),
                slice_indices: Vec::new(),
                bbox_min: Vec3::new(0.0, -0.5, -0.05),
                bbox_max: Vec3::new(aspect, 0.5, 0.05),
                // No ground is emitted for an airfoil section view.
                ground_extent_m: 0.0,
                pick_body: vec![None; pick_positions.len()],
            ground_bounds: None,
                pick_positions,
                pick_cp,
                pick_tris,
                pick_quantity: PickQuantity::Scalar,
                wire_truncated: None,
            surface_truncated: None,
            // This path draws geometry, not a planform the scene named.
            planform_note: None,
            flow_note: None,
            bodies: Vec::new(),
            assembly_note: None,
            terrain_note: None,
            model_lift_m: 0.0,
            ground_y_below_model_m: None,
            };
            (
                snap,
                ScalarRange {
                    label: "|V| (lbm)".to_string(),
                    min_val: 0.0,
                    max_val: s_max,
                },
            )
        }
        LiveFieldSnapshot::WingCp {
            vertices,
            triangles,
            cp,
            wake_rings,
        } => {
            let mut cp_min = -1.5_f32;
            let mut cp_max = 1.0_f32;
            for &c in cp {
                let cf = c as f32;
                cp_min = cp_min.min(cf);
                cp_max = cp_max.max(cf);
            }
            // No floor: `cp_min` is seeded at -1.5 and `cp_max` at 1.0, so the
            // span starts at 2.5 and `.min()`/`.max()` can only widen it. It was
            // `(cp_max - cp_min).max(1e-4)`, a guard that provably cannot act on
            // any input ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â the kind of line that makes the next reader believe a
            // degenerate case exists here.
            let span_cp = cp_max - cp_min;
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);
            let mut mesh_vertices = Vec::with_capacity(vertices.len());
            let mut pick_positions = Vec::with_capacity(vertices.len());
            let mut pick_cp = Vec::with_capacity(vertices.len());
            for (i, v) in vertices.iter().enumerate() {
                let p = Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32);
                bmin = bmin.min(p);
                bmax = bmax.max(p);
                let c = *cp.get(i).unwrap_or(&0.0) as f32;
                let t = ((c - cp_min) / span_cp).clamp(0.0, 1.0);
                mesh_vertices.push(MeshVertex {
                    pos: p.to_array(),
                    normal: [0.0, 1.0, 0.0],
                    color: map_scalar(t, &cmap),
                    surface: [0.0, 0.0],
                    pbr: [0.0, 0.6, 0.0, 1.0],
                });
                pick_positions.push(p.to_array());
                pick_cp.push(c);
            }
            let mut mesh_indices = Vec::with_capacity(triangles.len() * 3);
            let mut pick_tris = Vec::with_capacity(triangles.len());
            for tri in triangles {
                let i0 = tri[0] as u32;
                let i1 = tri[1] as u32;
                let i2 = tri[2] as u32;
                mesh_indices.extend_from_slice(&[i0, i1, i2]);
                pick_tris.push([i0, i1, i2]);
            }
            let mut stream_vertices = Vec::new();
            for ring in wake_rings {
                for k in 0..4 {
                    let a = ring[k];
                    let b = ring[(k + 1) % 4];
                    let p0 = Vec3::new(a[0] as f32, a[1] as f32, a[2] as f32);
                    let p1 = Vec3::new(b[0] as f32, b[1] as f32, b[2] as f32);
                    push_segment(&mut stream_vertices, p0, p1, [0.35, 0.85, 1.0, 0.7]);
                }
            }
            if !bmin.is_finite() {
                bmin = Vec3::splat(-1.0);
                bmax = Vec3::splat(1.0);
            }
            let snap = DisplaySnapshot {
                version,
                mesh_vertices,
                mesh_indices,
                wire_vertices: Vec::new(),
                grid_vertices: build_ground_grid_and_axes(2.5, -0.5),
                stream_vertices,
                slice_vertices: Vec::new(),
                slice_indices: Vec::new(),
                bbox_min: bmin,
                bbox_max: bmax,
                // No ground receiver is emitted on this path.
                ground_extent_m: 0.0,
                pick_body: vec![None; pick_positions.len()],
            ground_bounds: None,
                pick_positions,
                pick_cp,
                pick_tris,
                pick_quantity: PickQuantity::PressureCoefficient,
                wire_truncated: None,
            surface_truncated: None,
            // This path draws geometry, not a planform the scene named.
            planform_note: None,
            flow_note: None,
            bodies: Vec::new(),
            assembly_note: None,
            terrain_note: None,
            model_lift_m: 0.0,
            ground_y_below_model_m: None,
            };
            (
                snap,
                ScalarRange {
                    label: "Cp".to_string(),
                    min_val: cp_min,
                    max_val: cp_max,
                },
            )
        }
        LiveFieldSnapshot::StructDisplaced {
            nodes,
            displaced_nodes,
            element_von_mises_pa,
            max_disp_m: _,
            max_vm_pa,
        } => {
            // Undeformed element length in real metres sets the drawn skin
            // radius, so a 1 m beam and a 20 mm beam both read correctly.
            let n_pts = nodes.len().min(displaced_nodes.len());
            let n_elem = n_pts.saturating_sub(1);
            let to_vec3 = |p: [f64; 3]| Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
            let (mean_len_m, total_len_m) = if n_elem > 0 {
                let mut total = 0.0_f32;
                for e in 0..n_elem {
                    total += (to_vec3(nodes[e + 1]) - to_vec3(nodes[e])).length();
                }
                let span = (to_vec3(nodes[n_elem]) - to_vec3(nodes[0])).length();
                (total / n_elem as f32, span)
            } else {
                (0.0, 0.0)
            };
            let half_w = display_skin_radius(mean_len_m, total_len_m);

            // Show a displaced node as node + exaggeration * (u_node - node).
            // The undeformed position stays at its true scale, so the beam
            // keeps its real length and the exaggeration is only visible in
            // the deflection.
            let shown = |i: usize| -> Vec3 {
                let base = to_vec3(nodes[i]);
                let d = to_vec3(displaced_nodes[i]) - base;
                base + d * exaggeration
            };
            // The colour scale is the field's own maximum. It used to be
            // `(max / 1e6).max(1e-3)`, a 1 kPa floor, which on a model whose
            // real peak stress was a few hundred Pa made the legend claim a
            // 1 kPa range while every element sat in the bottom tenth of the
            // colormap: a loaded beam looked unloaded, and the number printed
            // beside the colour bar was not the number in the results.
            //
            // A zero or non-finite maximum means there is no range to normalise
            // by (an unloaded model). Every element is then at the same stress,
            // so they all take the bottom of the colormap and the scale says 0.
            // Dividing by it would produce NaN, which `clamp` propagates and
            // `map_scalar` would turn into an arbitrary colour.
            let vm_max_mpa = (*max_vm_pa as f32) / 1.0e6;
            let vm_scale = if vm_max_mpa.is_finite() && vm_max_mpa > 0.0 {
                vm_max_mpa
            } else {
                0.0
            };
            let mut mesh_vertices = Vec::new();
            let mut mesh_indices = Vec::new();
            let mut pick_positions = Vec::new();
            let mut pick_cp = Vec::new();
            let mut pick_tris = Vec::new();

            for e in 0..n_elem {
                let p0 = shown(e);
                let p1 = shown(e + 1);
                let vm_mpa = (*element_von_mises_pa.get(e).unwrap_or(&0.0) as f32) / 1.0e6;
                let t = if vm_scale > 0.0 {
                    (vm_mpa / vm_scale).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let col = map_scalar(t, &cmap);
                // The beam skin is a square tube. Each face gets its own four
                // vertices carrying that face's true normal, so the box reads
                // with crisp edges instead of being shaded through four 45
                // degree diagonal corner normals (which smeared a square
                // section into a lumpy tube). The normal is taken from the
                // displaced corners, so bending bends the shading with it.
                let corners = [
                    Vec3::new(0.0, -half_w, -half_w),
                    Vec3::new(0.0, half_w, -half_w),
                    Vec3::new(0.0, half_w, half_w),
                    Vec3::new(0.0, -half_w, half_w),
                ];
                let ring = |k: usize| -> Vec3 {
                    let station = if k < 4 { p0 } else { p1 };
                    station + corners[k % 4]
                };
                let faces = [
                    [0usize, 1, 5, 4],
                    [1, 2, 6, 5],
                    [2, 3, 7, 6],
                    [3, 0, 4, 7],
                ];
                for f in faces {
                    let v0 = ring(f[0]);
                    let v1 = ring(f[1]);
                    let v2 = ring(f[2]);
                    let v3 = ring(f[3]);
                    let face_normal = (v1 - v0).cross(v3 - v0).normalize_or(Vec3::Y).to_array();
                    let base = mesh_vertices.len() as u32;
                    for vp in [v0, v1, v2, v3] {
                        mesh_vertices.push(MeshVertex {
                            pos: vp.to_array(),
                            normal: face_normal,
                            color: col,
                            surface: [0.0, 0.0],
                            pbr: [0.0, 0.6, 0.0, 1.0],
                        });
                        pick_positions.push(vp.to_array());
                        pick_cp.push(vm_mpa);
                    }
                    mesh_indices.extend_from_slice(&[
                        base,
                        base + 1,
                        base + 2,
                        base,
                        base + 2,
                        base + 3,
                    ]);
                    pick_tris.push([base, base + 1, base + 2]);
                    pick_tris.push([base, base + 2, base + 3]);
                }
            }
            let (bbox_min, bbox_max) = bbox_of(&mesh_vertices);
            let snap = DisplaySnapshot {
                version,
                mesh_vertices,
                mesh_indices,
                wire_vertices: Vec::new(),
                grid_vertices: build_ground_grid_and_axes((bbox_max - bbox_min).length().max(1.0) * 0.75, bbox_min.y - 0.05),
                stream_vertices: Vec::new(),
                slice_vertices: Vec::new(),
                slice_indices: Vec::new(),
                bbox_min,
                bbox_max,
                // No ground receiver is emitted on this path.
                ground_extent_m: 0.0,
                pick_body: vec![None; pick_positions.len()],
            ground_bounds: None,
                pick_positions,
                pick_cp,
                pick_tris,
                pick_quantity: PickQuantity::Scalar,
                wire_truncated: None,
            surface_truncated: None,
            // This path draws geometry, not a planform the scene named.
            planform_note: None,
            flow_note: None,
            bodies: Vec::new(),
            assembly_note: None,
            terrain_note: None,
            model_lift_m: 0.0,
            ground_y_below_model_m: None,
            };
            (
                snap,
                ScalarRange {
                    label: format!("von Mises (MPa), displacement x{exaggeration:.1}"),
                    min_val: 0.0,
                    // The scale the colours were actually mapped on, so the bar
                    // and the shading can never disagree.
                    max_val: vm_scale,
                },
            )
        }
    }
}

/// Builds a 3D `DisplaySnapshot` from an arbitrary triangle mesh (CAD FeatureTree,
/// Assembly Mates, EMAG field, or Cluster slab domains) with wireframe edges,
/// ground grid, and CPU ray-cast picking support.
///
/// `scalars`, when given, must hold one value per position; a shorter or
/// longer array is ignored (with a note in the colour-bar label) rather than
/// mixed with the geometric fallback, so a value and a coordinate can never be
/// drawn on the same colour bar. Without scalars the height `y` is coloured and
/// the label says so.
pub fn build_triangle_mesh_snapshot(
    version: u64,
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
    scalars: Option<&[f64]>,
    label: &str,
    colormap: ColorMap,
) -> (DisplaySnapshot, ScalarRange) {
    let scalar_len_ok = scalars.map(|s| s.len() == positions.len()).unwrap_or(false);
    let used_scalars = if scalar_len_ok { scalars } else { None };
    let mut label = label.to_string();
    if scalars.is_some() && !scalar_len_ok && !positions.is_empty() {
        label.push_str(&format!(
            " (scalars ignored: {} values for {} points, colouring height instead)",
            scalars.map(|s| s.len()).unwrap_or(0),
            positions.len()
        ));
    }
    // Every triangle-mesh case here draws a generic scalar (stress,
    // temperature, field magnitude), never a pressure coefficient.
    let pick_quantity = PickQuantity::Scalar;
    if used_scalars.is_none() {
        label = format!("{label} (height y)");
    }

    // The single value source for both the colour and the pick readout.
    let value_at = |i: usize| -> f64 {
        match used_scalars {
            Some(arr) => arr[i],
            None => positions[i][1],
        }
    };

    let (min_s, max_s) = if positions.is_empty() {
        (0.0, 1.0)
    } else {
        let lo = (0..positions.len()).map(value_at).fold(f64::INFINITY, f64::min);
        let hi = (0..positions.len())
            .map(value_at)
            .fold(f64::NEG_INFINITY, f64::max);
        if (hi - lo).abs() < 1e-12 {
            (lo, lo + 1.0)
        } else {
            (lo, hi)
        }
    };

    let mut pick_positions = Vec::with_capacity(positions.len());
    let mut pick_cp = Vec::with_capacity(positions.len());
    for (i, p) in positions.iter().enumerate() {
        let v = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
        pick_positions.push(v.to_array());
        pick_cp.push(value_at(i) as f32);
    }
    let (bmin, bmax) = bbox_from_points(positions);

    // A real scalar field is a data surface and must be shown unlit. Geometry
    // with no field (a CAD body coloured by height) keeps the material shader
    // so it reads as a machined part rather than a flat decal.
    let material = if used_scalars.is_some() {
        [0.0_f32, 0.6, 0.0, 1.0]
    } else {
        [0.25_f32, 0.45, 0.0, 0.0]
    };
    let max_tris = triangles.len().min(MAX_DISPLAY_TRIS);
    let mut mesh_vertices = Vec::with_capacity(max_tris * 3);
    let mut mesh_indices = Vec::with_capacity(max_tris * 3);
    let mut wire_vertices = Vec::with_capacity(max_tris * 18);
    let mut pick_tris = Vec::with_capacity(max_tris);

    // Every edge is a six-vertex ribbon, so an un-capped wireframe on a
    // 200,000-triangle mesh would upload 3.6M vertices. The cap is applied here
    // and the shortfall is reported through `wire_truncated`.
    let wire_cap = max_tris.min(MAX_WIRE_TRIS);
    let mut wire_drawn = 0usize;
    for (ti, t) in triangles.iter().take(max_tris).enumerate() {
        let [i0, i1, i2] = *t;
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let p0 = Vec3::new(positions[i0][0] as f32, positions[i0][1] as f32, positions[i0][2] as f32);
        let p1 = Vec3::new(positions[i1][0] as f32, positions[i1][1] as f32, positions[i1][2] as f32);
        let p2 = Vec3::new(positions[i2][0] as f32, positions[i2][1] as f32, positions[i2][2] as f32);
        let n = (p1 - p0).cross(p2 - p0).normalize_or(Vec3::Y).to_array();
        let base = mesh_vertices.len() as u32;
        for &idx in &[i0, i1, i2] {
            let norm_t = ((value_at(idx) - min_s) / (max_s - min_s)) as f32;
            let p = Vec3::new(
                positions[idx][0] as f32,
                positions[idx][1] as f32,
                positions[idx][2] as f32,
            );
            mesh_vertices.push(MeshVertex {
                pos: p.to_array(),
                normal: n,
                color: map_scalar(norm_t, &colormap),
                surface: [0.0, 0.0],
                pbr: material,
            });
        }
        mesh_indices.extend_from_slice(&[base, base + 1, base + 2]);
        pick_tris.push([i0 as u32, i1 as u32, i2 as u32]);
        if ti < wire_cap {
            let wc = [0.15, 0.18, 0.22, 0.85];
            push_ribbon_segment(&mut wire_vertices, p0, p1, wc);
            push_ribbon_segment(&mut wire_vertices, p1, p2, wc);
            push_ribbon_segment(&mut wire_vertices, p2, p0, wc);
            wire_drawn += 1;
        }
    }

    let extent = (bmax - bmin).length().max(1.0);
    let wire_truncated = (wire_drawn < pick_tris.len()).then_some((wire_drawn, pick_tris.len()));
    // The mesh's own triangle count, before either display budget: the
    // wireframe note must not report a truncated surface as the total.
    let surface_truncated =
        (max_tris < triangles.len()).then_some((max_tris, triangles.len()));
    let ground_from = mesh_vertices.len();
    push_ground_receiver(&mut mesh_vertices, &mut mesh_indices, bmin, bmax, None, None);
    let ground_extent_m = ground_span_of(&mesh_vertices, ground_from);
    let snap = DisplaySnapshot {
        version,
        mesh_vertices,
        mesh_indices,
        wire_vertices,
        grid_vertices: build_ground_grid_and_axes(extent * 0.75, bmin.y - 0.05),
        stream_vertices: Vec::new(),
        slice_vertices: Vec::new(),
        slice_indices: Vec::new(),
        bbox_min: bmin,
        bbox_max: bmax,
        ground_extent_m,
        pick_body: vec![None; pick_positions.len()],
        // A CAD triangle mesh carries no ground receiver.
        ground_bounds: None,
        pick_positions,
        pick_cp,
        pick_tris,
        pick_quantity,
        wire_truncated,
        surface_truncated,
        // A triangle mesh is the geometry it holds; there is no planform to
        // substitute, so there is nothing to warn about.
        planform_note: None,
        // A CAD triangle mesh carries no flow at all: the streamline and slice
        // buffers are empty and the view says why instead of offering toggles
        // that do nothing.
        flow_note: Some(
            "This is a triangle mesh (CAD geometry), not a fluid field: streamlines and the \
             mid-span slice need a solved case."
                .to_string(),
        ),
        bodies: Vec::new(),
        assembly_note: None,
            terrain_note: None,
            model_lift_m: 0.0,
            ground_y_below_model_m: None,
    };
    (
        snap,
        ScalarRange {
            label: label.to_string(),
            min_val: min_s as f32,
            max_val: max_s as f32,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn saved_cp(n: usize) -> Vec<(f64, f64)> {
        // Hand-made saved Cp in Selig order: steep suction at one
        // upper point, calm values elsewhere.
        let mut v: Vec<(f64, f64)> = (0..n).map(|i| (i as f64 / n as f64, -0.2)).collect();
        v[8] = (v[8].0, -1.2);
        v
    }

    /// Item 19 (probe fields): on a known plane ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â a flat wing plate whose
    /// streamwise extent is exactly [0, 2] m ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â a downward ray at x = 0.5 m
    /// reports class `Wing`, x/c = 0.25, and the hit triangle; a ray that
    /// misses the plate reports `None` rather than a clamped sticker.
    #[test]
    fn probe_reports_xc_class_and_miss_on_a_known_plane() {
        // A known wing: chord 2 m along x (0..2), span 4 m along y
        // (-2..2), flat at z = 0. Its body box is that extent exactly.
        let positions: Vec<[f64; 3]> = vec![
            [0.0, -2.0, 0.0],
            [2.0, -2.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ];
        let triangles: Vec<[usize; 3]> = vec![[0, 1, 2], [0, 2, 3]];
        let scalars = vec![0.0_f64; 4];
        let (mut snap, _) = build_triangle_mesh_snapshot(
            7,
            &positions,
            &triangles,
            Some(&scalars),
            "known wing",
            ColorMap::Viridis,
        );
        // Name it a wing body carrying the pick triangles, as an assembly
        // snapshot does.
        snap.bodies = vec![DisplayBody {
            name: "wing".to_string(),
            kind: ComponentKind::Wing,
            material: None,
            placement: PlacementSource::Reference,
            bbox_min: Vec3::new(0.0, -2.0, 0.0),
            bbox_max: Vec3::new(2.0, 2.0, 0.0),
            vertex_range: 0..4,
            index_range: 0..6,
            pick_tri_range: 0..2,
        }];
        snap.pick_body = vec![Some(0); 4];
        snap.bbox_min = Vec3::new(0.0, -2.0, 0.0);
        snap.bbox_max = Vec3::new(2.0, 2.0, 0.0);

        // Downward rays at three known chord fractions.
        for (x, want_xc) in [(0.5_f32, 0.25_f64), (1.0, 0.5), (1.9, 0.95)] {
            let hit = probe_mesh(&snap, Vec3::new(x, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0))
                .expect("a ray through the plate must hit");
            assert_eq!(hit.class, Some(ComponentKind::Wing), "class at x={x}");
            assert_eq!(hit.component.as_deref(), Some("wing"));
            let xc = hit.x_over_c.expect("the plate has a streamwise extent");
            assert!(
                (xc - want_xc).abs() < 1e-6,
                "x/c at x={x} m must be {want_xc}, got {xc}"
            );
            assert!(hit.triangle_id < 2, "triangle id {} out of range", hit.triangle_id);
        }
        // A ray off the plate misses, and a miss is `None`, not a sticker.
        let miss = probe_mesh(&snap, Vec3::new(5.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0));
        assert!(miss.is_none(), "a ray through empty air must miss, got {miss:?}");
    }

    /// Turbo must be the published map, not an impression of it.
    ///
    /// The five-stop table this replaced matched Turbo at both ends and missed
    /// the interior: at `t = 0.5` it gave a bright green where Turbo has a
    /// yellow-green, and at `t = 0.25` it was too dark and too violet. Those
    /// are the regions a contour plot's structure is read in, so the error is
    /// not cosmetic - it changes which band a colour looks like. The values
    /// below are Google's published 256-entry table (Mikhailov 2019,
    /// Apache-2.0) at `t = 0, 0.25, 0.5, 0.75, 1`; the tolerance is a little
    /// over Turbo's own 8-bit quantisation (0.0039).
    #[test]
    fn the_turbo_colormap_is_the_published_table() {
        let published = [
            (0.00_f32, [0.18995_f32, 0.07176, 0.23217]),
            (0.25, [0.15844, 0.73551, 0.92305]),
            (0.50, [0.64362, 0.98999, 0.23356]),
            (0.75, [0.98590, 0.50479, 0.13367]),
            (1.00, [0.47960, 0.01583, 0.01055]),
        ];
        for (t, rgb) in published {
            let got = map_scalar(t, &ColorMap::Turbo);
            for (k, (g, r)) in got.iter().zip(rgb.iter()).enumerate() {
                assert!(
                    (g - r).abs() < 0.02,
                    "Turbo at t={t}: channel {k} is {g} where the published table \
                     has {r}; the approximation has drifted from the map it \
                     claims to be"
                );
            }
        }

        // The old table's worst point, kept as an explicit negative so nothing
        // can drift back towards it unnoticed.
        let old_green = map_scalar(0.5, &ColorMap::Turbo);
        assert!(
            (old_green[0] - 0.392).abs() > 0.1,
            "t=0.5 is back at the old five-stop green ({old_green:?})"
        );

        // A colormap is a function of its argument: sampling it densely must not
        // find a step. A stop table that is out of order or missing an entry
        // shows up here as a jump, not as a slightly wrong shade.
        let mut prev = map_scalar(0.0, &ColorMap::Turbo);
        for i in 1..=1000 {
            let t = i as f32 / 1000.0;
            let c = map_scalar(t, &ColorMap::Turbo);
            let jump = c
                .iter()
                .zip(prev.iter())
                .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(jump < 0.01, "discontinuity of {jump} at t={t}");
            prev = c;
        }
    }

    /// A view with no solved `cl` must not draw a flow field.
    ///
    /// The streamlines and the mid-span slice come from a bound-vortex model of
    /// strength `cl/2`. With no run the caller has no `cl`, and passing `0.0`
    /// made the model a uniform freestream: a wing at 5 deg drawn with straight
    /// air passing through it, which is the one flow a lifting wing cannot have.
    #[test]
    fn no_solved_cl_means_no_drawn_flow_field() {
        let foil = Airfoil::naca4("0012", 24).unwrap();
        let (mut snap, _) = build_display_snapshot(
            1,
            &foil,
            &[],
            5.0,
            0.0,
            WingDisplay::new(2.0, 8, ColorMap::Viridis),
        );
        // The aid is what the builder emits when a caller does claim a lift
        // coefficient: this is what would be drawn if nobody dropped it.
        assert!(
            !snap.stream_vertices.is_empty(),
            "the schematic aid is still built for a caller that has a cl"
        );
        let before = snap.stream_vertices.len();

        let why = "no solve";
        snap.drop_schematic_flow(why);
        assert!(snap.stream_vertices.is_empty(), "streamlines must be gone");
        assert!(snap.slice_vertices.is_empty(), "slice vertices must be gone");
        assert!(snap.slice_indices.is_empty(), "slice indices must be gone");
        assert_eq!(snap.flow_note(), Some(why));
        // The geometry itself is untouched: dropping the flow field is not
        // dropping the wing.
        assert!(!snap.mesh_vertices.is_empty());
        assert!(!snap.pick_tris.is_empty());
        assert!(
            before > 0,
            "the test is meaningless if the builder emitted nothing to drop"
        );
        // A CAD triangle mesh has no flow either, and says so.
        let (mesh, _) = build_triangle_mesh_snapshot(
            2,
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            &[[0, 1, 2]],
            None,
            "test",
            ColorMap::Viridis,
        );
        assert!(mesh.stream_vertices.is_empty());
        assert!(mesh.flow_note().is_some(), "a CAD mesh must name why it has no flow");
    }

    #[test]
    fn saved_cp_shows_in_colours_and_pick_with_no_span_scaling() {
        let foil = Airfoil::naca4("0012", 20).unwrap();
        let cp = saved_cp(foil.points.len());
        assert_eq!(cp.len(), foil.points.len());
        let (snap, range) = build_display_snapshot(
            1,
            &foil,
            &cp,
            4.0,
            0.44,
            WingDisplay::new(2.0, 8, ColorMap::BlueWhiteRed),
        );
        assert!(snap.pick_tris.len() <= MAX_DISPLAY_TRIS);
        assert!(!snap.stream_vertices.is_empty());

        // Every span station holds the same saved value (no tip factor).
        let n_sec = foil.points.len();
        let le = (0..n_sec).min_by(|&a, &b| foil.points[a][0].total_cmp(&foil.points[b][0])).unwrap();
        let want = cp[8].1 as f32;
        for station in 0..=8usize {
            let idx = station * n_sec + 8;
            assert_eq!(snap.pick_cp[idx], want, "station {station} scaled the saved Cp");
            assert_eq!(
                snap.mesh_vertices[idx].color,
                scalar_colour(want, range.min_val, range.max_val, &ColorMap::BlueWhiteRed)
            );
        }

        // A ray down onto that station picks the saved Cp.
        let hit = pick_mesh(&snap, Vec3::new(foil.points[8][0] as f32, 2.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let hit = hit.expect("ray must hit the wing");
        assert!((hit.value - want).abs() < 0.35, "picked {} want {}", hit.value, want);
        assert_eq!(hit.quantity, PickQuantity::PressureCoefficient);
        let ratio = hit.speed_ratio.expect("a Cp pick must give a speed ratio");
        assert!((ratio - (1.0 - hit.value).max(0.0).sqrt()).abs() < 1e-6, "{ratio}");
        let _ = le;
    }

    #[test]
    fn the_pick_box_covers_the_whole_display_mesh() {
        let foil = Airfoil::naca4("0012", 40).unwrap();
        let (snap, _) = build_display_snapshot(
            1,
            &foil,
            &[],
            0.0,
            0.0,
            WingDisplay::new(6.0, 8, ColorMap::Viridis),
        );
        for v in &snap.mesh_vertices {
            // The shadow-receiving ground is the one deliberate exception: it
            // must extend past the model to catch a sideways shadow, and it is
            // never picked (see `the_ground_receiver_...`).
            if v.pbr[3] == 0.0 && (v.normal[1] - 1.0).abs() < 1.0e-6 {
                continue;
            }
            let p = Vec3::from_array(v.pos);
            assert!(
                p.cmpge(snap.bbox_min).all() && p.cmple(snap.bbox_max).all(),
                "vertex {p:?} outside bbox {:?}..{:?}",
                snap.bbox_min,
                snap.bbox_max
            );
        }
        // A ray aimed at the tip station must not be culled by the AABB.
        let tip_z = 0.5 * 6.0 * 0.95;
        assert!(
            pick_mesh(&snap, Vec3::new(0.5, 2.0, tip_z), Vec3::new(0.0, -1.0, 0.0)).is_some(),
            "tip pick was rejected by the bounding box"
        );
    }

    #[test]
    fn a_single_point_profile_draws_without_indexing_past_the_array() {
        let frame = LiveFrame {
            step_index: 1,
            sim_time_s: 0.001,
            wall_time_ms: 0.1,
            fidelity_label: "test".to_string(),
            bc_log: Vec::new(),
            field: LiveFieldSnapshot::PoiseuilleProfile(vec![0.7]),
        };
        let (snap, range) = build_live_snapshot(1, &frame, ColorMap::Viridis, 1.0);
        assert_eq!(snap.mesh_vertices.len(), 2);
        assert!(snap.mesh_indices.is_empty());
        assert!(snap.pick_tris.is_empty());
        assert_eq!(range.max_val, 0.7);
    }

    /// The von Mises colour scale is the field's own maximum, never a floor.
    ///
    /// The scale used to be `(max / 1e6).max(1e-3)` ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â 1 kPa. On a lightly loaded
    /// model (peak a few hundred Pa) that made the peak element map to `0.4` of
    /// the colormap and printed `0.001 MPa` beside the bar, so a loaded beam
    /// looked unloaded and the legend disagreed with the results. A zero peak
    /// must not divide either: that is `0/0`, and `clamp` propagates the NaN
    /// into an arbitrary colour.
    #[test]
    fn the_von_mises_scale_is_the_field_maximum_not_a_floor() {
        let frame = |max_vm_pa: f64, vm_pa: f64| LiveFrame {
            step_index: 1,
            sim_time_s: 0.001,
            wall_time_ms: 0.1,
            fidelity_label: "test".to_string(),
            bc_log: Vec::new(),
            field: LiveFieldSnapshot::StructDisplaced {
                nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                displaced_nodes: vec![[0.0, 0.0, 0.0], [1.0, -0.0016, 0.0]],
                element_von_mises_pa: vec![vm_pa],
                max_disp_m: 0.0016,
                max_vm_pa,
            },
        };

        // 400 Pa peak: the scale must be 4e-4 MPa, not the old 1e-3 floor, and
        // the peak element must take the top of the colormap.
        let (snap, range) = build_live_snapshot(1, &frame(400.0, 400.0), ColorMap::Viridis, 1.0);
        assert!(
            (range.max_val - 4.0e-4).abs() < 1.0e-9,
            "the scale must be the field maximum, got {}",
            range.max_val
        );
        let peak = map_scalar(1.0, &ColorMap::Viridis);
        assert!(!snap.mesh_vertices.is_empty());
        for v in &snap.mesh_vertices {
            assert_eq!(
                v.color, peak,
                "the peak element must sit at the top of the colormap"
            );
        }

        // An unloaded model: there is no range, so the scale is zero and every
        // colour is the bottom of the colormap. Nothing is NaN.
        let (snap0, range0) = build_live_snapshot(1, &frame(0.0, 0.0), ColorMap::Viridis, 1.0);
        assert_eq!(range0.max_val, 0.0);
        let low = map_scalar(0.0, &ColorMap::Viridis);
        assert!(!snap0.mesh_vertices.is_empty());
        for v in &snap0.mesh_vertices {
            assert_eq!(v.color, low, "an unloaded model is uniform, not NaN");
        }

        // A non-finite peak is treated as no range rather than scaled by.
        let (_, range_nan) =
            build_live_snapshot(1, &frame(f64::NAN, 0.0), ColorMap::Viridis, 1.0);
        assert_eq!(range_nan.max_val, 0.0);
    }

    #[test]
    fn structural_display_exaggerates_deflection_not_position() {
        let frame = LiveFrame {
            step_index: 1,
            sim_time_s: 0.001,
            wall_time_ms: 0.1,
            fidelity_label: "test".to_string(),
            bc_log: Vec::new(),
            field: LiveFieldSnapshot::StructDisplaced {
                nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                displaced_nodes: vec![[0.0, 0.0, 0.0], [1.0, -0.0016, 0.0]],
                element_von_mises_pa: vec![24.0e6],
                max_disp_m: 0.0016,
                max_vm_pa: 24.0e6,
            },
        };
        let (snap, range) = build_live_snapshot(1, &frame, ColorMap::Viridis, 1.0);
        assert_eq!(snap.pick_quantity, PickQuantity::Scalar);
        assert!(range.label.contains("x1.0"), "{}", range.label);
        let xs: Vec<f32> = snap.pick_positions.iter().map(|p| p[0]).collect();
        let x_max = xs.iter().cloned().fold(f32::MIN, f32::max);
        // The beam keeps its real 1 m length: only the deflection is scaled.
        assert!((x_max - 1.0).abs() < 0.1, "beam length drawn as {x_max}");
        let ys: Vec<f32> = snap.pick_positions.iter().map(|p| p[1]).collect();
        let y_min = ys.iter().cloned().fold(f32::MAX, f32::min);
        let expected = -0.0016_f32;
        let half_w = display_skin_radius(1.0, 1.0);
        assert!(
            (y_min - expected).abs() <= half_w + 1e-4,
            "deflection drawn at {y_min}, expected {expected} +/- the {} m skin radius",
            half_w
        );
    }

    #[test]
    fn skin_radius_stays_small_next_to_the_member() {
        // A two-element 1 m beam must not render as a barrel.
        assert!(display_skin_radius(0.5, 1.0) <= 0.06 + 1e-6);
        // A finely meshed member keeps a visible but thin skin.
        let fine = display_skin_radius(0.05, 1.0);
        assert!(fine > 0.0 && fine < 0.06, "{fine}");
        // A degenerate member still gets a non-zero radius.
        assert!(display_skin_radius(0.0, 0.0) >= MIN_BBOX_EXTENT);
    }

    #[test]
    fn a_short_scalar_array_is_refused_rather_than_mixed_with_coordinates() {
        let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 5.0, 0.0]];
        let triangles = vec![[0_usize, 1, 2]];
        let (_, range) = build_triangle_mesh_snapshot(
            1,
            &positions,
            &triangles,
            Some(&[7.0, 8.0]),
            "stress",
            ColorMap::Viridis,
        );
        assert!(range.label.contains("scalars ignored"), "{}", range.label);
        // Falls back to the geometric height only: no 7/8 values leak in.
        assert_eq!(range.min_val, 0.0);
        assert_eq!(range.max_val, 5.0);

        let (_, ok) = build_triangle_mesh_snapshot(
            1,
            &positions,
            &triangles,
            Some(&[7.0, 8.0, 9.0]),
            "stress",
            ColorMap::Viridis,
        );
        assert_eq!(ok.min_val, 7.0);
        assert_eq!(ok.max_val, 9.0);
        assert_eq!(ok.label, "stress");

        let (_, height) =
            build_triangle_mesh_snapshot(1, &positions, &triangles, None, "height", ColorMap::Viridis);
        assert!(height.label.contains("height y"), "{}", height.label);
    }

    #[test]
    fn mismatched_cp_count_maps_by_branch() {
        let foil = Airfoil::naca4("0012", 65).unwrap();
        // Coarse saved list: strong suction at x=0.05 only.
        let cp = vec![(1.0, 0.0), (0.05, -1.4), (0.0, -0.9), (0.05, 0.3), (1.0, 0.0)];
        let (snap, _) = build_display_snapshot(
            1,
            &foil,
            &cp,
            4.0,
            0.4,
            WingDisplay::new(2.0, 4, ColorMap::Turbo),
        );
        let n_sec = foil.points.len();
        let min_cp = snap.pick_cp[..n_sec].iter().copied().fold(f32::INFINITY, f32::min);
        assert_eq!(min_cp, -1.4);
        // Lower surface near x=0.05 must not take the upper suction value.
        let le = (0..n_sec).min_by(|&a, &b| foil.points[a][0].total_cmp(&foil.points[b][0])).unwrap();
        let lower_near = (le + 1..n_sec)
            .min_by(|&a, &b| (foil.points[a][0] - 0.05).abs().total_cmp(&(foil.points[b][0] - 0.05).abs()))
            .unwrap();
        assert_eq!(snap.pick_cp[lower_near], 0.3);
    }

    #[test]
    fn empty_cp_gives_zero_mesh() {
        let foil = Airfoil::naca4("0012", 20).unwrap();
        let (snap, _) = build_display_snapshot(
            1,
            &foil,
            &[],
            0.0,
            0.0,
            WingDisplay::new(2.0, 8, ColorMap::Viridis),
        );
        assert!(!snap.pick_tris.is_empty());
        assert!(snap.pick_cp.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn live_snapshot_and_colormaps_work() {
        let c0 = map_scalar(0.0, &ColorMap::Viridis);
        let c1 = map_scalar(1.0, &ColorMap::Turbo);
        assert!(c0[3] == 1.0 && c1[3] == 1.0);

        let frame = LiveFrame {
            step_index: 5,
            sim_time_s: 0.05,
            wall_time_ms: 0.5,
            fidelity_label: "test".to_string(),
            bc_log: Vec::new(),
            field: LiveFieldSnapshot::StructDisplaced {
                nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                displaced_nodes: vec![[0.0, 0.0, 0.0], [1.0, -0.0016, 0.0]],
                element_von_mises_pa: vec![24.0e6],
                max_disp_m: 0.0016,
                max_vm_pa: 24.0e6,
            },
        };
        let (snap, range) = build_live_snapshot(42, &frame, ColorMap::Viridis, 1.0);
        assert!(!snap.mesh_vertices.is_empty());
        assert!(!snap.grid_vertices.is_empty());
        assert!((range.max_val - 24.0).abs() < 1e-3);
    }

    fn flow_slice_frame(particles: Vec<[f64; 2]>, streaklines: Vec<Vec<[f64; 2]>>) -> LiveFrame {
        LiveFrame {
            step_index: 1,
            sim_time_s: 0.01,
            wall_time_ms: 0.5,
            fidelity_label: "test".to_string(),
            bc_log: Vec::new(),
            field: LiveFieldSnapshot::Flow2dSlice {
                nx: 12,
                ny: 8,
                ux: vec![0.05; 12 * 8],
                uy: vec![0.01; 12 * 8],
                q_crit: vec![0.0; 12 * 8],
                particles,
                streaklines,
            },
        }
    }

    #[test]
    fn live_flow_slice_renders_particles_and_streaklines() {
        let frame = flow_slice_frame(
            vec![[3.0, 4.0], [6.0, 2.0]],
            vec![vec![[2.0, 4.0], [3.0, 4.0], [4.0, 4.0]]],
        );
        let (snap, _) = build_live_snapshot(1, &frame, ColorMap::Viridis, 1.0);
        assert!(!snap.stream_vertices.is_empty());
        let bare = flow_slice_frame(Vec::new(), Vec::new());
        let (bare_snap, _) = build_live_snapshot(1, &bare, ColorMap::Viridis, 1.0);
        assert!(
            snap.stream_vertices.len() > bare_snap.stream_vertices.len(),
            "tracers must add segments: {} vs bare {}",
            snap.stream_vertices.len(),
            bare_snap.stream_vertices.len()
        );
    }

    #[test]
    fn live_flow_slice_particles_move_between_frames() {
        let a = flow_slice_frame(vec![[3.0, 4.0]], Vec::new());
        let b = flow_slice_frame(vec![[5.0, 4.0]], Vec::new());
        let (snap_a, _) = build_live_snapshot(1, &a, ColorMap::Viridis, 1.0);
        let (snap_b, _) = build_live_snapshot(1, &b, ColorMap::Viridis, 1.0);
        let pos_a: Vec<[f32; 3]> = snap_a.stream_vertices.iter().map(|v| v.pos).collect();
        let pos_b: Vec<[f32; 3]> = snap_b.stream_vertices.iter().map(|v| v.pos).collect();
        assert_ne!(pos_a, pos_b, "moved particles must move the rendered markers");
    }

    #[test]
    fn the_ground_receiver_sits_under_the_model_and_extends_past_it() {
        let lo = Vec3::new(-0.5, 0.0, -0.05);
        let hi = Vec3::new(0.5, 0.12, 0.05);
        let (glo, ghi) = ground_receiver_bounds(lo, hi);
        // Below the lowest point, so a shadow cannot z-fight the model.
        assert!(glo.y < lo.y, "ground at {} vs model bottom {}", glo.y, lo.y);
        assert!((glo.y - ghi.y).abs() < 1.0e-6, "the quad must be level");
        // Wider than the model footprint by GROUND_RECEIVER_MARGIN, so a shadow
        // cast sideways still has a surface under it.
        assert!(glo.x < lo.x - 0.4, "{glo:?}");
        assert!(ghi.x > hi.x + 0.4, "{ghi:?}");
        assert!(glo.z < lo.z, "{glo:?}");
        assert!(ghi.z > hi.z, "{ghi:?}");
        // Centred on the model, not on the world origin.
        assert!(((glo.x + ghi.x) * 0.5).abs() < 1.0e-6, "{glo:?} {ghi:?}");
        assert!(((glo.z + ghi.z) * 0.5).abs() < 1.0e-6, "{glo:?} {ghi:?}");

        // A model far from the origin keeps its own centre.
        let (flo, fhi) = ground_receiver_bounds(Vec3::new(9.0, 1.0, 4.0), Vec3::new(11.0, 2.0, 6.0));
        assert!(((flo.x + fhi.x) * 0.5 - 10.0).abs() < 1.0e-5, "{flo:?}");
        assert!(((flo.z + fhi.z) * 0.5 - 5.0).abs() < 1.0e-5, "{flo:?}");
    }

    /// The extruded section was always scaled by a unit chord, so the trainer's
    /// 10 m wing with a 1.5 m root and a 1.0 m tip came out as a 2 m
    /// constant-chord slab: a different aeroplane from the assembly, drawn
    /// without a word. The planform now comes from the scene.
    #[test]
    fn the_drawn_planform_is_the_scene_wing_and_not_a_unit_chord_slab() {
        let foil = blackbird_core::airfoil::Airfoil::naca4("0012", 41).unwrap();

        // The reference trainer wing.
        let tapered = WingDisplay::tapered(10.0, 20, 1.5, 1.0, ColorMap::Viridis);
        assert!(tapered.planform_is_usable());
        let (snap, _) = build_display_snapshot_with_terrain(
            1,
            &foil,
            &[],
            4.0,
            0.0,
            tapered,
            None,
        );

        // The root chord sets the widest station, and the tip is narrow: the
        // ratio of the widest to the narrowest station is the taper ratio.
        let half_b = 5.0_f32;
        // The ground lattice carries `surface.x = 1`; the wing is everything
        // else, whatever order the ground happens to be appended in.
        let body: Vec<&MeshVertex> = snap
            .mesh_vertices
            .iter()
            .filter(|v| v.surface[0] < 0.5)
            .collect();
        let root_span = body
            .iter()
            .filter(|v| v.pos[2].abs() < 0.5)
            .map(|v| v.pos[0])
            .fold(0.0_f32, f32::max);
        let tip_span = body
            .iter()
            .filter(|v| v.pos[2].abs() > half_b - 0.01)
            .map(|v| v.pos[0])
            .fold(0.0_f32, f32::max);
        assert!(
            (root_span - 1.5).abs() < 0.02,
            "the root chord must be 1.5 m, got {root_span}"
        );
        assert!(
            (tip_span - 1.0).abs() < 0.02,
            "the tip chord must be 1.0 m, got {tip_span}"
        );

        // The tip caps close the strip they belong to. A unit-chord cap would
        // leave a lip around the end of the wing.
        let cap_max_x = snap
            .mesh_vertices
            .iter()
            .enumerate()
            .filter(|(_, v)| v.normal[2].abs() > 0.99)
            .map(|(_, v)| v.pos[0])
            .fold(0.0_f32, f32::max);
        assert!(
            (cap_max_x - 1.0).abs() < 0.05,
            "the tip cap must match the tip chord (1.0 m), got {cap_max_x}"
        );

        // A rectangular sheet is the old behaviour exactly: same numbers, no
        // note. `tapered(.., 1.0, 1.0, ..)` and `new(..)` must agree bit for bit.
        let (rect_new, _) =
            build_display_snapshot_with_terrain(2, &foil, &[], 4.0, 0.0, WingDisplay::new(6.0, 8, ColorMap::Turbo), None);
        let (rect_taper, _) = build_display_snapshot_with_terrain(
            2,
            &foil,
            &[],
            4.0,
            0.0,
            WingDisplay::tapered(6.0, 8, 1.0, 1.0, ColorMap::Turbo),
            None,
        );
        assert_eq!(rect_new.mesh_vertices.len(), rect_taper.mesh_vertices.len());
        for (a, b) in rect_new.mesh_vertices.iter().zip(rect_taper.mesh_vertices.iter()) {
            for k in 0..3 {
                assert_eq!(
                    a.pos[k].to_bits(),
                    b.pos[k].to_bits(),
                    "a unit-chord tapered sheet must be the old rectangular one"
                );
            }
        }
        assert!(rect_new.planform_note.is_none());

        // A chord that cannot scale a section is refused *and reported*: the
        // fallback is drawn, but the view says the sheet is not the model.
        for bad in [
            WingDisplay::tapered(6.0, 8, f32::NAN, 1.0, ColorMap::Viridis),
            WingDisplay::tapered(6.0, 8, 1.0, 0.0, ColorMap::Viridis),
            WingDisplay::tapered(6.0, 8, -2.0, 1.0, ColorMap::Viridis),
            WingDisplay::tapered(0.0, 8, 1.0, 1.0, ColorMap::Viridis),
        ] {
            assert!(!bad.planform_is_usable(), "{bad:?} claimed to be usable");
            let (snap, _) =
                build_display_snapshot_with_terrain(3, &foil, &[], 4.0, 0.0, bad.clone(), None);
            assert!(
                snap.planform_warning().is_some(),
                "{bad:?} fell back to a slab without saying so"
            );
            for v in &snap.mesh_vertices {
                assert!(
                    v.pos.iter().all(|c| c.is_finite()),
                    "a NaN chord reached a vertex position"
                );
            }
        }
    }

    /// The display vertex channel used to hold `uv` coordinates that nothing
    /// read. It is the surface class now: 0 for a modelled body, 1 for the
    /// ground. The shader needs it because a body and its ground cannot share a
    /// texel density ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â a 6 m wing over a 240 m terrain differ by 40x ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â and a
    /// single scene-wide frequency makes one of them wrong.
    /// A wing is drawn at the height the case flies it at.
    ///
    /// `cases/wing_over_hills` states 30 m over 8 m hills and `terrain_glide_render`
    /// 35 m, and both used to be drawn on the datum: the wing sat inside the
    /// relief, which is a picture of a case that was never solved. The height is
    /// also the datum the orographic decay is evaluated at, so a view that drops
    /// it is showing a different clearance from the one the solver used.
    #[test]
    fn a_stated_height_lifts_the_drawn_wing_and_its_ground_plane() {
        let foil = Airfoil::naca4("0012", 32).unwrap();
        let flat = WingDisplay::tapered(6.0, 24, 1.0, 0.6, ColorMap::Viridis);
        let (low, _) = build_display_snapshot(1, &foil, &[], 4.0, 0.0, flat.clone());
        let (high, _) = build_display_snapshot(2, &foil, &[], 4.0, 0.0, flat.clone().at_height(30.0));

        // The section is the same shape, so the difference is exactly the height.
        let lift = high.bbox_max.y - low.bbox_max.y;
        assert!(
            (lift - 30.0).abs() < 1.0e-4,
            "a 30 m flight height moved the wing {lift} m"
        );
        // The ground plane is the datum the height is measured from, not the
        // model box: the shadow catcher must move down to it.
        let (_, hi) = high.ground_bounds.expect("a receiver is still emitted");
        assert!(
            hi.y.abs() < 1.0e-5,
            "the ground plane under a 30 m wing is at y = {}, not 0",
            hi.y
        );
        // At zero the section is on the datum, so the catcher keeps its small
        // drop rather than z-fighting with the lower surface.
        let (_, low_hi) = low.ground_bounds.expect("a receiver is still emitted");
        assert!(low_hi.y < 0.0, "the datum catcher should sit just under the wing");
        // A height that is not a number is refused through the note, and the
        // wing falls back to the datum rather than being sheared by NaN.
        let (bad, _) = build_display_snapshot(3, &foil, &[], 4.0, 0.0, flat.clone().at_height(f32::NAN));
        assert!(bad.planform_note.is_some(), "a NaN height must be reported");
        assert!(bad.bbox_max.y.is_finite());
        assert!((bad.bbox_max.y - low.bbox_max.y).abs() < 1.0e-4);
    }

    /// A terrain normal must be the height field's own gradient.
    ///
    /// The normal is built from a *central* difference over two cells, so the
    /// divide is by `2*step`. Dividing by one step would shade every hillside at
    /// twice its true slope; multiplying instead (as an earlier "fix" here did)
    /// at half. Pinning the arithmetic to a measured ramp is the only way either
    /// mistake stays out.
    #[test]
    fn terrain_normals_are_the_height_gradient() {
        // A one-sided ramp: 20 m of rise over a 100 m field, so `dh/dx = 0.2`
        // along x and zero along z, exactly.
        let nx = 11usize;
        let mut heights = Vec::with_capacity(nx * 3);
        for _iy in 0..3 {
            for ix in 0..nx {
                heights.push(20.0 * ix as f64 / (nx - 1) as f64);
            }
        }
        let terrain = blackbird_core::ground::Terrain::from_grid(100.0, heights, nx, 3)
            .expect("a ramp is a valid grid");
        let (verts, _) = terrain_surface(&terrain);
        assert_eq!(verts.len(), nx * 3);
        // Interior nodes carry the true normal; the two edge nodes clamp one
        // neighbour and are excluded from the comparison.
        let want = glam::Vec3::new(-0.2, 1.0, 0.0).normalize();
        for ix in 1..nx - 1 {
            for iy in 0..3 {
                let n = glam::Vec3::from_array(verts[iy * nx + ix].normal);
                let err = (n - want).length();
                assert!(
                    err < 1e-5,
                    "node ({ix},{iy}) normal {n:?} is not the gradient normal {want:?}"
                );
            }
        }
        // And the tangent of the slope must read 0.2, not 0.1.
        let n = glam::Vec3::from_array(verts[nx / 2].normal);
        let tangent = (n.x / n.y).abs();
        assert!(
            (tangent - 0.2).abs() < 1e-5,
            "the shaded slope is {tangent}, half of it is 0.1"
        );
    }

    #[test]
    fn the_ground_is_classed_as_environment_and_reports_its_own_span() {
        use blackbird_core::scene::CaseScene;

        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"hills","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":4.0,"reynolds_number":1000000.0},"terrain":{"extent_m":120.0,"nx":24,"ny":24,"hill_amplitude_m":5.0,"hill_wavelength_m":60.0,"seed":2}}"#,
        )
        .expect("valid scene");
        let spec = scene.terrain.expect("the scene names a ground");
        let terrain = spec.to_terrain().expect("a valid terrain");
        let foil = blackbird_core::airfoil::Airfoil::naca4("0012", 65).unwrap();

        let (with_terrain, _) = build_display_snapshot_with_terrain(
            1,
            &foil,
            &[],
            4.0,
            0.0,
            WingDisplay::new(6.0, 48, ColorMap::Viridis),
            Some(&terrain),
        );

        // The model box is the wing, not the 240 m ground: the ground is
        // appended after the box is taken, so the body keeps its own density.
        let model_span = (with_terrain.bbox_max - with_terrain.bbox_min).length();
        assert!(
            model_span < 20.0,
            "the model box must stay the body, got {model_span} m"
        );
        // The ground reports the terrain's own span, measured from the vertices
        // the terrain emitted. `extent_m` is the full side, so a 120 m terrain
        // spans 120 m.
        assert!(
            (with_terrain.ground_extent_m - 120.0).abs() < 1.0,
            "a 120 m terrain spans 120 m, reported {}",
            with_terrain.ground_extent_m
        );

        // Every ground vertex is classed environment, and every body vertex is
        // not. A single mis-tagged vertex would make one patch of soil shade at
        // panel scale (or one panel at hill scale).
        let body_verts = with_terrain.mesh_vertices.len() - terrain.nx * terrain.ny;
        for (k, v) in with_terrain.mesh_vertices.iter().enumerate() {
            let want = if k < body_verts { 0.0 } else { 1.0 };
            assert_eq!(
                v.surface[0], want,
                "vertex {k} of {} has surface class {} but should be {want}",
                with_terrain.mesh_vertices.len(),
                v.surface[0]
            );
        }

        // With no terrain the shadow-catcher quad is still environment, and the
        // snapshot reports its span so the shader has a real size to use.
        let (flat, _) = build_display_snapshot_with_terrain(
            2,
            &foil,
            &[],
            4.0,
            0.0,
            WingDisplay::new(6.0, 48, ColorMap::Viridis),
            None,
        );
        assert!(
            flat.ground_extent_m > 0.0,
            "the shadow-catcher quad must report a span, got {}",
            flat.ground_extent_m
        );
        let env_count = flat
            .mesh_vertices
            .iter()
            .filter(|v| v.surface[0] > 0.5)
            .count();
        assert_eq!(
            env_count, GROUND_RECEIVER_VERTICES,
            "the flat ground is the whole receiver lattice"
        );
    }

    /// The ground used to be four vertices no matter what the case was measured
    /// against, so a terrain case displayed as a flat plane with a painted
    /// circle. With a terrain the surface is the terrain's own triangles and its
    /// normals come from the height gradient.
    #[test]
    fn a_terrain_ground_is_its_own_triangles_with_slope_normals() {
        use blackbird_core::ground::Terrain;
        // 40 m domain, 21x21 samples, 3 m hills: a gradient of about
        // 2*pi*3/20 = 0.94 per metre at the steepest point.
        let terrain = Terrain::analytic(40.0, 21, 21, 3.0, 20.0, 1).expect("a valid terrain");
        let (verts, indices) = terrain_surface(&terrain);

        assert_eq!(
            verts.len(),
            terrain.nx * terrain.ny,
            "every height sample must become one vertex"
        );
        assert_eq!(
            indices.len(),
            (terrain.nx - 1) * (terrain.ny - 1) * 2 * 3,
            "two triangles per grid cell"
        );
        // A flat quad is four vertices and six indices; this must not be that.
        assert_ne!(verts.len(), 4, "a terrain must not collapse to one quad");

        // Every normal points up (a terrain is a graph over x/z, so no overhang)
        // and the steepest one is actually tilted: a flat normal field would mean
        // the height samples were ignored.
        let mut steepest = 0.0_f32;
        for v in &verts {
            let n = Vec3::from_array(v.normal);
            assert!(n.y > 0.0, "terrain normal points down: {n:?}");
            assert!(
                (n.length() - 1.0).abs() < 1e-4,
                "terrain normal is not unit length: {}",
                n.length()
            );
            steepest = steepest.max((1.0 - n.y).abs());
        }
        assert!(
            steepest > 0.05,
            "no slope was detected (steepest tilt {steepest}); the heights were ignored"
        );

        // The vertices sit on the terrain height, so display and physics agree.
        for (k, v) in verts.iter().enumerate() {
            let want = terrain.heights[k];
            assert!(
                (v.pos[1] as f64 - want).abs() < 1e-4,
                "vertex {k} is at y = {} but the terrain height is {want}",
                v.pos[1]
            );
        }
    }

    /// A level terrain is still a real grid, and its normals must be exactly up
    /// rather than merely close: a flat field has no gradient to normalise.
    #[test]
    fn a_level_terrain_has_vertical_normals_and_finite_geometry() {
        use blackbird_core::ground::Terrain;
        let terrain = Terrain::analytic(20.0, 9, 9, 0.0, 10.0, 0).expect("a level terrain");
        let (verts, indices) = terrain_surface(&terrain);
        assert_eq!(verts.len(), 81);
        for v in &verts {
            assert!((v.pos[1]).abs() < 1e-6, "level ground must be at y = 0");
            let n = Vec3::from_array(v.normal);
            assert!((n - Vec3::Y).length() < 1e-6, "level normal must be +Y, got {n:?}");
            assert!(v.pos.iter().all(|c| c.is_finite()));
        }
        assert!(indices.iter().all(|i| (*i as usize) < verts.len()));
    }

    #[test]
    fn the_ground_receiver_is_lit_geometry_and_does_not_grow_the_model_box() {
        let foil = Airfoil::naca4("0012", 20).unwrap();
        let cp = saved_cp(foil.points.len());
        let (snap, _) = build_display_snapshot(
            1,
            &foil,
            &cp,
            4.0,
            0.4,
            WingDisplay::new(2.0, 8, ColorMap::Viridis),
        );

        // The receiver lattice, drawn with the lit PBR path (pbr.w = 0) so the
        // shader's shadow lookup runs on it.
        let receiver: Vec<&MeshVertex> =
            snap.mesh_vertices.iter().filter(|v| v.pbr[3] == 0.0).collect();
        assert_eq!(
            receiver.len(),
            GROUND_RECEIVER_VERTICES,
            "ground receiver must be the whole lattice, not one quad and not more"
        );
        for v in &receiver {
            assert!((v.normal[1] - 1.0).abs() < 1.0e-6, "receiver must face up");
        }
        // It is not part of the model's own bounds, so the camera framing and the
        // data range are unchanged by it.
        assert!(
            snap.bbox_min.y > receiver[0].pos[1],
            "bounds grew down to the ground: bbox {:?} vs ground {}",
            snap.bbox_min,
            receiver[0].pos[1]
        );

        // Picking never reports a value on the ground.
        assert_eq!(snap.pick_positions.len(), snap.pick_cp.len());
        for p in &snap.pick_positions {
            assert!(p[1] > receiver[0].pos[1], "ground entered the pick set: {p:?}");
        }
    }

    #[test]
    fn a_wireframe_over_budget_says_how_much_it_dropped() {
        // A strip of triangles wide enough to blow the ribbon budget. Every edge
        // is a six-vertex ribbon, so the CAD path used to upload 18 vertices per
        // triangle with no cap at all.
        let cols = 200usize;
        let rows = 80usize;
        let mut positions = Vec::new();
        let mut triangles = Vec::new();
        for r in 0..=rows {
            for c in 0..=cols {
                if c == cols / 2 && r == 0 {
                    // Ring a hole so the strip stays a believable mesh.
                    positions.push([c as f64 * 0.01, 0.0, r as f64 * 0.01]);
                } else {
                    positions.push([c as f64 * 0.01, 0.0, r as f64 * 0.01]);
                }
            }
        }
        for r in 0..rows {
            for c in 0..cols {
                let a = r * (cols + 1) + c;
                let b = a + 1;
                let d = a + cols + 1;
                let e = d + 1;
                triangles.push([a, b, e]);
                triangles.push([a, e, d]);
            }
        }
        assert!(triangles.len() > MAX_WIRE_TRIS, "mesh too small");

        let (snap, _) =
            build_triangle_mesh_snapshot(1, &positions, &triangles, None, "strip", ColorMap::Viridis);
        let (drawn, total) = snap
            .wire_truncated
            .expect("an over-budget wireframe must report the shortfall");
        assert_eq!(drawn, MAX_WIRE_TRIS);
        assert_eq!(total, snap.pick_tris.len());
        // The buffers agree with the report: one ribbon triangle is 18 verts.
        assert_eq!(snap.wire_vertices.len(), drawn * 18);
        let note = snap.wireframe_note().unwrap();
        assert!(note.contains(&drawn.to_string()), "{note}");
        assert!(note.contains(&total.to_string()), "{note}");

        // A small mesh draws every edge and says nothing.
        let small_positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ];
        let small_tris = vec![[0usize, 1, 2], [0, 2, 3]];
        let (small, _) = build_triangle_mesh_snapshot(
            1,
            &small_positions,
            &small_tris,
            None,
            "quad",
            ColorMap::Viridis,
        );
        assert!(small.wire_truncated.is_none(), "{:?}", small.wire_truncated);
        assert!(small.wireframe_note().is_none());
        assert_eq!(small.wire_vertices.len() / 18, small.pick_tris.len());
    }

    #[test]
    fn the_cp_window_is_the_runs_own_range_not_a_fixed_one() {
        let foil = Airfoil::naca4("0012", 20).unwrap();
        // A field that lives entirely above the old fixed window: the old code
        // clamped all of it to one end of the ramp.
        let cp: Vec<(f64, f64)> = foil
            .points
            .iter()
            .enumerate()
            .map(|(i, p)| (p[0], 2.0 + 0.1 * i as f64))
            .collect();
        let (snap, range) = build_display_snapshot(
            1,
            &foil,
            &cp,
            0.0,
            0.0,
            WingDisplay::new(2.0, 4, ColorMap::Turbo),
        );
        // `naca4` returns one point per surface station plus a shared leading
        // edge, so the field maximum comes from the list length, not from 20.
        let want_max = 2.0 + 0.1 * (cp.len() - 1) as f64;
        assert!((range.min_val - 2.0).abs() < 1.0e-5, "min {}", range.min_val);
        assert!(
            (range.max_val as f64 - want_max).abs() < 1.0e-5,
            "max {} want {want_max}",
            range.max_val
        );
        assert_eq!(range.label, "Cp");
        // The extremes must land on the ends of the selected ramp.
        let lo = scalar_colour(range.min_val, range.min_val, range.max_val, &ColorMap::Turbo);
        let hi = scalar_colour(range.max_val, range.min_val, range.max_val, &ColorMap::Turbo);
        let first = snap.mesh_vertices[0].color;
        assert_eq!(first, lo);
        assert_ne!(lo, hi);
    }

    #[test]
    fn the_selected_colormap_changes_the_surface_colour() {
        let foil = Airfoil::naca4("0012", 20).unwrap();
        let cp = saved_cp(foil.points.len());
        let (viridis, r1) = build_display_snapshot(
            1,
            &foil,
            &cp,
            4.0,
            0.4,
            WingDisplay::new(2.0, 4, ColorMap::Viridis),
        );
        let (turbo, r2) = build_display_snapshot(
            1,
            &foil,
            &cp,
            4.0,
            0.4,
            WingDisplay::new(2.0, 4, ColorMap::Turbo),
        );
        assert_eq!(r1.min_val, r2.min_val);
        assert_eq!(r1.max_val, r2.max_val);
        assert_ne!(
            viridis.mesh_vertices[8].color, turbo.mesh_vertices[8].color,
            "the colour must follow the chosen colormap"
        );
    }

    #[test]
    fn a_missing_field_says_so_instead_of_inventing_a_scale() {
        let foil = Airfoil::naca4("0012", 20).unwrap();
        let (_, range) = build_display_snapshot(
            1,
            &foil,
            &[],
            0.0,
            0.0,
            WingDisplay::new(2.0, 4, ColorMap::BlueWhiteRed),
        );
        assert!(range.label.contains("no saved data"), "{}", range.label);
        assert!(range.min_val < range.max_val);
    }

    #[test]
    fn colour_bar_ticks_span_the_range_and_label_zero_when_it_is_inside() {
        let t = colour_bar_ticks(-1.2, 0.3, 5);
        assert!((t[0] + 1.2).abs() < 1.0e-6, "{t:?}");
        assert!((t.last().unwrap() - 0.3).abs() < 1.0e-6, "{t:?}");
        assert!(t.iter().any(|v| v.abs() < 1.0e-6), "zero must be labelled: {t:?}");
        let all_pos = colour_bar_ticks(0.0, 1.0, 5);
        assert_eq!(all_pos.len(), 5);
        assert!((all_pos[0] - 0.0).abs() < 1.0e-6);
        assert!((all_pos[4] - 1.0).abs() < 1.0e-6);
    }

    /// A truncated surface must say so with the mesh's real triangle count.
    ///
    /// The wireframe budget (`MAX_WIRE_TRIS`) is far smaller than the surface
    /// budget (`MAX_DISPLAY_TRIS`), so the wireframe note always fired first and
    /// reported the *already truncated* surface count as the total: a
    /// 300,000-triangle mesh read "of 200,000". With the wireframe switched off,
    /// a cut surface said nothing at all.
    /// Weld by position, then count unshared edges. The display mesh stores its
    /// tip caps with separate vertices so a flat face is not smooth-shaded into the
    /// surface, so the check has to be geometric, not by index.
    fn open_edges(snap: &DisplaySnapshot, skip_vertices_at_or_above: Option<u32>) -> usize {
        use std::collections::HashMap;
        let mut weld: HashMap<[u32; 3], u32> = HashMap::new();
        let mut ids = Vec::with_capacity(snap.mesh_vertices.len());
        for v in &snap.mesh_vertices {
            let key = [
                v.pos[0].to_bits(),
                v.pos[1].to_bits(),
                v.pos[2].to_bits(),
            ];
            let next = weld.len() as u32;
            ids.push(*weld.entry(key).or_insert(next));
        }
        let mut edges: HashMap<(u32, u32), usize> = HashMap::new();
        for tri in snap.mesh_indices.as_chunks::<3>().0 {
            if let Some(cut) = skip_vertices_at_or_above {
                if tri.iter().any(|&i| i >= cut) {
                    continue;
                }
            }
            for k in 0..3 {
                let (a, b) = (ids[tri[k] as usize], ids[tri[(k + 1) % 3] as usize]);
                if a == b {
                    continue;
                }
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        edges.values().filter(|&&count| count == 1).count()
    }

    /// The extruded section used to be an open shell: the spanwise strip stopped
    /// one panel short of the trailing edge and neither tip was capped, so looking
    /// down the span showed the back face of the far surface. A model that is not a
    /// closed body cannot be lit, shadowed or picked as one.
    #[test]
    fn the_display_wing_is_a_closed_body_not_an_open_shell() {
        let foil = Airfoil::naca4("0012", 65).unwrap();
        let (snap, _range) = build_display_snapshot(
            0,
            &foil,
            &[],
            4.0,
            0.5,
            WingDisplay::new(2.0, 16, ColorMap::Viridis),
        );
        // The ground receiver is appended last as a lattice; it is not part of
        // the wing, so it is excluded from the closed-body test.
        let ground_base = (snap.mesh_vertices.len() - GROUND_RECEIVER_VERTICES) as u32;
        assert_eq!(
            open_edges(&snap, Some(ground_base)),
            0,
            "the wing hull has open edges: it is a shell, not a body"
        );
        // Both tips must carry a cap: two centroid vertices with a +/-z normal.
        let caps: Vec<f32> = snap
            .mesh_vertices
            .iter()
            .filter(|v| v.normal == [0.0, 0.0, 1.0] || v.normal == [0.0, 0.0, -1.0])
            .map(|v| v.normal[2])
            .collect();
        assert!(caps.contains(&1.0), "the +z tip has no cap");
        assert!(caps.contains(&-1.0), "the -z tip has no cap");
        assert!(snap.surface_truncated.is_none(), "a 16-panel wing must fit the budget");
    }

    /// A cap wound the wrong way is invisible from outside and shades black inside
    /// the shadow pass, so the fan's winding is checked against the geometric
    /// normal of each triangle rather than trusted.
    #[test]
    fn the_tip_caps_face_outward() {
        let foil = Airfoil::naca4("2412", 41).unwrap();
        let (snap, _range) = build_display_snapshot(
            0,
            &foil,
            &[],
            2.0,
            0.3,
            WingDisplay::new(1.0, 8, ColorMap::Viridis),
        );
        // The ground receiver is appended last and reaches further in z than
        // either wing tip, so the tip z values come from the wing vertices only.
        let wing_top = snap.mesh_vertices.len() - GROUND_RECEIVER_VERTICES;
        let z_tip = snap.mesh_vertices[..wing_top]
            .iter()
            .map(|v| v.pos[2])
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), z| {
                (lo.min(z), hi.max(z))
            });
        let (mut neg_z, mut pos_z) = (0usize, 0usize);
        for tri in snap.mesh_indices.as_chunks::<3>().0 {
            let p = |i: u32| Vec3::from_array(snap.mesh_vertices[i as usize].pos);
            let (a, b, c) = (p(tri[0]), p(tri[1]), p(tri[2]));
            let n = (b - a).cross(c - a);
            if n.length() < 1.0e-12 {
                continue;
            }
            // Only the cap triangles are flat in z, i.e. every vertex at one tip.
            let zs = [a.z, b.z, c.z];
            if zs.iter().all(|z| z == &z_tip.0) {
                assert!(n.z < 0.0, "a -z tip cap triangle faces inward");
                neg_z += 1;
            } else if zs.iter().all(|z| z == &z_tip.1) {
                assert!(n.z > 0.0, "a +z tip cap triangle faces inward");
                pos_z += 1;
            }
        }
        assert!(neg_z > 0 && pos_z > 0, "no cap triangles were found");
    }

    /// A section with no saved Cp is geometry, so it takes the lit material path;
    /// a section with saved Cp is a data surface and stays unlit so the contour
    /// keeps exactly the colour the bar maps to.
    #[test]
    fn a_wing_with_no_field_is_lit_and_a_contour_is_not() {
        let foil = Airfoil::naca4("0012", 21).unwrap();
        let (plain, _) = build_display_snapshot(
            0,
            &foil,
            &[],
            2.0,
            0.2,
            WingDisplay::new(1.0, 8, ColorMap::Viridis),
        );
        for v in &plain.mesh_vertices {
            assert_eq!(v.pbr[3], 0.0, "a wing with no field must be lit");
        }
        let cp = saved_cp(foil.points.len());
        let (contour, _) = build_display_snapshot(
            0,
            &foil,
            &cp,
            2.0,
            0.2,
            WingDisplay::new(1.0, 8, ColorMap::Viridis),
        );
        // The ground receiver is always lit, so it is not part of this check.
        for v in &contour.mesh_vertices {
            if v.surface[0] > 0.5 {
                continue;
            }
            assert_eq!(v.pbr[3], 1.0, "a Cp contour must not be lit or weathered");
        }
    }

    #[test]
    fn a_truncated_surface_reports_the_mesh_total_not_the_truncated_total() {
        let mut tri = Vec::new();
        let mut pos = Vec::new();
        let n = MAX_DISPLAY_TRIS + 5_000;
        for i in 0..n {
            let base = pos.len() as u32;
            let x = (i % 100) as f64 * 0.01;
            let y = (i / 100) as f64 * 0.01;
            pos.push([x, y, 0.0]);
            pos.push([x + 0.005, y, 0.0]);
            pos.push([x, y + 0.005, 0.0]);
            tri.push([base as usize, base as usize + 1, base as usize + 2]);
        }
        let (snap, _range) =
            build_triangle_mesh_snapshot(0, &pos, &tri, None, "test", ColorMap::Viridis);
        let (drawn, total) = snap
            .surface_truncated
            .expect("a cut surface must report itself");
        assert_eq!(drawn, MAX_DISPLAY_TRIS, "the drawn count is the budget");
        assert_eq!(total, n, "the total must be the mesh's triangle count, not the cut one");
        let note = snap.surface_note().expect("a cut surface must produce a sentence");
        assert!(note.contains(&n.to_string()), "the note must name the real total: {note}");
        // And the wireframe note still reports its own budget separately.
        assert!(snap.wire_truncated.is_some());
        assert_eq!(snap.truncation_notes().len(), 2);

        // A mesh inside both budgets reports nothing.
        let small_pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let small_tri = vec![[0usize, 1, 2]];
        let (small, _) =
            build_triangle_mesh_snapshot(0, &small_pos, &small_tri, None, "small", ColorMap::Viridis);
        assert!(small.surface_truncated.is_none());
        assert!(small.truncation_notes().is_empty());
    }

    /// The axes triad must stand clear of the model, on the ground, with all
    /// three arms.
    ///
    /// It used to fire from the scene origin - the root leading edge of every
    /// wing in the repo - so the body covered the two horizontal arms and the
    /// picture showed one unexplained green spike. It also sat on the same plane
    /// as the shadow-catcher quad, which depth-tested the horizontal arms away
    /// for the same reason. Both are geometry, so both are asserted here.
    #[test]
    fn the_axes_triad_stands_clear_of_the_model_and_on_the_ground() {
        let verts = build_ground_grid_and_axes(9.0, -0.05);
        // 11 + 11 grid lines, each `GRID_LINE_SAMPLES` segments of six vertices,
        // plus three triad arms of one segment each.
        let grid = 22 * GRID_LINE_SAMPLES * 6;
        assert_eq!(verts.len(), grid + 3 * 6, "the triad must contribute three arms");
        let arms = &verts[grid..];
        let start = glam::Vec3::from_array(arms[0].pos);
        let arm = (9.0 * AXES_ARM_FRAC).max(0.05);
        // The three arms must be one per axis and each one `arm` long.
        let mut seen = [false; 3];
        for a in arms.chunks(6) {
            let p0 = glam::Vec3::from_array(a[0].pos);
            let p1 = glam::Vec3::from_array(a[2].pos);
            let d = p1 - p0;
            assert!((d.length() - arm).abs() < 1e-4, "arm {d:?} is not {arm} long");
            let axis = (0..3)
                .max_by(|&i, &j| d[i].abs().total_cmp(&d[j].abs()))
                .unwrap();
            assert!(d[axis] > 0.0, "each arm must point along +{axis}: {d:?}");
            let nonzero = [d.x, d.y, d.z].iter().filter(|v| v.abs() > 1e-6).count();
            assert_eq!(nonzero, 1, "arm {d:?} is not axis-aligned");
            assert!(!seen[axis], "two arms on axis {axis}");
            seen[axis] = true;
        }
        assert_eq!(seen, [true, true, true], "one arm per axis");
        // Clear of a 9 m grid's centre third: the model box is the middle two
        // thirds of the grid, so a marker past a third of it cannot be inside.
        assert!(
            start.x.abs() > 3.0 && start.z.abs() > 3.0,
            "the triad is inside the model box: {start:?}"
        );
        // On the ground, not under it.
        assert!(
            (start.y - (-0.05)).abs() < 0.05,
            "the triad must stand on the ground, not at {start:?}"
        );
    }

    /// The datum grid must be *in front of* the shadow receiver, never behind it.
    ///
    /// The grid was dropped a flat 0.05 m under the model while the receiver sat
    /// 0.002 * height below it, so the quad covered every grid line and the
    /// triad's horizontal arms: `cases/swept_wing_render` drew a wing on a blank
    /// slab with one green spike on it.
    #[test]
    fn the_grid_is_drawn_in_front_of_the_shadow_receiver() {
        let foil = Airfoil::naca4("0012", 65).expect("NACA 0012");
        let wing = WingDisplay::tapered(6.0, 8, 1.0, 0.6, ColorMap::Viridis);
        let (snap, _) = build_display_snapshot(1, &foil, &[], 4.0, 0.0, wing);
        let receiver_y = snap.ground_bounds.expect("a receiver is emitted").0.y;
        // Every grid vertex the view draws, at its own height.
        let lowest = snap
            .grid_vertices
            .iter()
            .map(|v| v.pos[1])
            .fold(f32::INFINITY, f32::min);
        assert!(
            lowest > receiver_y,
            "the grid at {lowest:.6} is behind the receiver at {receiver_y:.6}"
        );
    }

    /// The flat shadow catcher must dissolve at its rim, not end on a line.
    ///
    /// It was a single quad, so `cases/swept_wing_render` showed the ground cut
    /// off in a straight edge against the sky: a tabletop in fog. A ground plane
    /// has no edge, so the lattice now carries a per-vertex ground coverage in
    /// `surface.y` (1 solid, 0 sky) that `fs_mesh` mixes toward `sky_env` with.
    /// A coverage value that never reaches 0 leaves the edge; one that never
    /// reaches 1 puts the sky through the middle of the ground; and the shadow
    /// map must still see the same measured box, or the unioned light frustum
    /// shrinks and the ground samples outside the map.
    #[test]
    fn the_shadow_catcher_dissolves_at_its_rim() {
        let foil = Airfoil::naca4("0012", 65).expect("NACA 0012");
        let wing = WingDisplay::tapered(6.0, 8, 1.0, 0.6, ColorMap::Viridis).at_height(20.0);
        let (snap, _) = build_display_snapshot(1, &foil, &[], 4.0, 0.0, wing);

        let ground_from = snap.mesh_vertices.len() - (GROUND_RECEIVER_CELLS as usize + 1).pow(2);
        let ground = &snap.mesh_vertices[ground_from..];
        assert_eq!(
            ground.len(),
            (GROUND_RECEIVER_CELLS as usize + 1).pow(2),
            "the flat receiver must be the subdivided lattice, not one quad"
        );

        let solid = ground.iter().filter(|v| v.surface[1] >= 1.0).count();
        let sky = ground.iter().filter(|v| v.surface[1] <= 0.0).count();
        assert!(solid > 0, "no vertex is solid ground: the whole floor dissolves");
        assert!(sky > 0, "the rim is still opaque: the edge is still drawn");

        // The rim is exactly the vertices on the lattice border, and only those.
        let n = GROUND_RECEIVER_CELLS as usize + 1;
        for iz in 0..n {
            for ix in 0..n {
                let coverage = ground[iz * n + ix].surface[1];
                let on_rim = ix == 0 || iz == 0 || ix == n - 1 || iz == n - 1;
                if on_rim {
                    assert_eq!(coverage, 0.0, "rim vertex ({ix},{iz}) is not dissolved");
                }
                assert!((0.0..=1.0).contains(&coverage), "coverage out of range");
            }
        }

        // The lattice still measures the same ground the quad did, so the light
        // frustum union and the shadow map coverage are unchanged.
        let (lo, hi) = ground_receiver_bounds(snap.bbox_min, snap.bbox_max);
        let (glo, ghi) = snap.ground_bounds.expect("a receiver is emitted");
        assert!((glo.x - lo.x).abs() < 1e-4 && (ghi.x - hi.x).abs() < 1e-4);
        assert!((glo.z - lo.z).abs() < 1e-4 && (ghi.z - hi.z).abs() < 1e-4);

        // A terrain is real ground all the way to its rim: no dissolve there, or
        // the hills would turn into sky at their edges.
        use blackbird_core::scene::CaseScene;
        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"hills","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0,"mach":0.0},"flight_height_m":30.0,"terrain":{"extent_m":90.0,"nx":24,"ny":24,"hill_amplitude_m":6.0,"hill_wavelength_m":40.0,"seed":3}}"#,
        )
        .expect("valid scene");
        let terrain = scene
            .terrain
            .expect("the scene names a ground")
            .to_terrain()
            .expect("a valid terrain");
        let (hilly, _) = build_display_snapshot_with_terrain(
            1,
            &foil,
            &[],
            5.0,
            0.0,
            WingDisplay::tapered(6.0, 8, 1.0, 0.6, ColorMap::Viridis).at_height(30.0),
            Some(&terrain),
        );
        let from = hilly.mesh_vertices.len() - (terrain.nx * terrain.ny);
        assert!(
            hilly.mesh_vertices[from..].iter().all(|v| v.surface[1] >= 1.0),
            "terrain vertices must be opaque ground, not a horizon substitute"
        );
    }

    /// Over terrain the datum grid must follow the ground, not sink into it.
    ///
    /// A flat grid was drawn at the datum plane, which for a hill case is
    /// *inside* the hills: `cases/wing_over_hills` has 8 m of relief and a wing
    /// at 30 m, so the whole grid and two of the triad's three arms were under
    /// the surface. The picture had no scale aid at all and the defect was
    /// invisible in code because the buffer was full of vertices. Asserting the
    /// buffer is non-empty is exactly the check that missed it, so this gate
    /// asserts the geometry: every grid vertex stands above the ground it marks,
    /// and the grid spans the relief instead of being flat.
    #[test]
    fn the_ground_grid_follows_the_terrain_instead_of_sinking_into_it() {
        use blackbird_core::scene::CaseScene;

        let scene = CaseScene::from_json_str(
            r#"{"schema_version":"0.1.0","case_name":"hills","airfoil":{"kind":"naca4","code":"0012"},"operating_point":{"angle_of_attack_deg":5.0,"reynolds_number":1000000.0},"terrain":{"extent_m":240.0,"nx":48,"ny":48,"hill_amplitude_m":8.0,"hill_wavelength_m":90.0,"seed":0}}"#,
        )
        .expect("valid scene");
        let terrain = scene
            .terrain
            .expect("the scene names a ground")
            .to_terrain()
            .expect("a valid terrain");
        let foil = Airfoil::naca4("0012", 65).expect("NACA 0012");
        let wing = WingDisplay::tapered(6.0, 8, 1.0, 0.6, ColorMap::Viridis)
            .at_height(30.0);

        let (snap, _) =
            build_display_snapshot_with_terrain(1, &foil, &[], 5.0, 0.0, wing, Some(&terrain));

        // 22 grid lines, each `GRID_LINE_SAMPLES` segments of 2 triangles of 3
        // vertices, plus the triad's three arms.
        let grid_tris = 22 * GRID_LINE_SAMPLES * 6;
        assert_eq!(
            snap.grid_vertices.len(),
            grid_tris + 3 * 6,
            "the grid must be subdivided to follow the surface"
        );

        let mut lowest_margin = f32::INFINITY;
        let mut top = f32::NEG_INFINITY;
        let mut bottom = f32::INFINITY;
        for v in &snap.grid_vertices[..grid_tris] {
            let h = terrain.height_at(v.pos[0] as f64, v.pos[2] as f64) as f32;
            // Every vertex is above its own ground point, never inside it.
            lowest_margin = lowest_margin.min(v.pos[1] - h);
            top = top.max(v.pos[1]);
            bottom = bottom.min(v.pos[1]);
        }
        assert!(
            lowest_margin > 0.0,
            "a grid vertex sits {lowest_margin:.4} m below the ground it marks"
        );
        // And it is not a flat plane lifted up: it spans the relief.
        assert!(
            top - bottom > 4.0,
            "the grid is flat over 8 m hills: it spans {:.2} m",
            top - bottom
        );

        // The triad stands on the hill it marks, clear of it.
        let arms = &snap.grid_vertices[grid_tris..];
        let base = glam::Vec3::from_array(arms[0].pos);
        let ground = terrain.height_at(base.x as f64, base.z as f64) as f32;
        assert!(
            base.y > ground,
            "the triad at {base:?} is under its own ground ({ground:.3})"
        );
        let arm = (0.5 * terrain.extent_m as f32 * AXES_ARM_FRAC).max(0.05);
        assert!(
            (base.y - ground) < 0.05 * arm,
            "the triad floats {:.3} m above the ground on a {arm:.1} m arm",
            base.y - ground
        );
    }

    /// The frame is sized by the model, not by the flight height.
    ///
    /// `framing_bounds` used to reach `0.5 * gap` sideways and take the terrain's
    /// lowest point as the bottom, so a 6 m wing at 20 m over 240 m of terrain
    /// got a framed sphere of radius 18.9 m: the wing's span was 12 % of the
    /// frame height and sat on the top edge, and the same wing at 30 m over 8 m
    /// hills was clipped by the picture edge (`cases/wing_over_hills`). Two
    /// properties make the picture readable, and both are asserted here: the
    /// model holds a real share of the framed sphere, and the frame does not
    /// change size when the same wing flies higher.
    #[test]
    fn the_frame_is_sized_by_the_model_not_by_the_flight_height() {
        let foil = Airfoil::naca4("0012", 65).expect("NACA 0012");
        let terrain =
            blackbird_core::ground::Terrain::analytic(240.0, 64, 64, 2.0, 300.0, 0)
                .expect("a 240 m hill field");
        let frame_at = |height_m: f32| {
            let wing = WingDisplay::tapered(6.0, 8, 1.0, 0.6, ColorMap::Viridis)
                .at_height(height_m);
            let (snap, _) = build_display_snapshot_with_terrain(
                1,
                &foil,
                &[],
                4.0,
                0.0,
                wing,
                Some(&terrain),
            );
            let (lo, hi) = snap.framing_bounds();
            (lo, hi, 0.5 * (hi - lo).length())
        };
        let (lo20, hi20, radius20) = frame_at(20.0);
        let (_, _, radius30) = frame_at(30.0);
        // Half-span is 3 m. A framed radius of more than twice that puts the
        // span under half the frame height; 18.9 m put it at 12 %.
        assert!(
            radius20 < 2.0 * 3.0,
            "the 20 m frame has radius {radius20:.2} m for a 3 m half-span"
        );
        // Altitude is not a frame size. The old rule made the frame grow with the
        // gap, which is what drew the speck; a fixed model keeps the wing the
        // same size on screen however high the case flies it.
        assert!(
            (radius20 - radius30).abs() < 1e-4,
            "the frame grew with altitude: {radius20:.3} m at 20 m, {radius30:.3} m at 30 m"
        );
        // The model is inside the box it frames - both tips and the chord.
        assert!(lo20.y <= 20.0 && hi20.y >= 20.0, "{lo20:?}..{hi20:?}");
        assert!(
            hi20.z >= 2.95 && lo20.z <= -2.95,
            "the tips are outside the frame: {lo20:?}..{hi20:?}"
        );
        // 20 m up, the ground is outside the window and stays out of the box (it
        // is still drawn: the terrain is 240 m across).
        assert!(
            lo20.y > 0.0,
            "the 20 m frame dragged the ground in: {lo20:?}"
        );
        // A metre off the ground, the terrain - and the shadow on it - is inside
        // the window, so it is inside the box.
        let (lo_low, _, _) = frame_at(1.0);
        assert!(
            lo_low.y < 0.6,
            "a wing 1 m up must frame the hills: {lo_low:?}"
        );
    }

    /// Sweep and dihedral are geometry, not labels: a swept, raised sheet moves
    /// its tip aft and up, and each span station keeps its own chord.
    #[test]
    fn sweep_and_dihedral_move_the_tip_and_keep_each_chord() {
        let foil = Airfoil::naca4("0012", 65).expect("NACA 0012");
        let wing = WingDisplay::tapered(10.0, 8, 1.5, 1.0, ColorMap::Viridis).with_angles(20.0, 6.0);
        let (snap, _) = build_display_snapshot_with_terrain(1, &foil, &[], 0.0, 0.0, wing, None);
        assert!(snap.planform_note.is_none());

        let half_b = 5.0_f32;
        let chord_in_slice = |z_want: f32| -> (f32, f32) {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for v in &snap.mesh_vertices {
                // The ground lattice is level at the datum, so its vertices are
                // `y = 0` too: without the class test a chord measured through
                // the wing would be a chord of the entire floor.
                if v.surface[0] > 0.5 {
                    continue;
                }
                if (v.pos[2] - z_want).abs() < 1.0e-4 && v.pos[1].abs() < 1.0 {
                    lo = lo.min(v.pos[0]);
                    hi = hi.max(v.pos[0]);
                }
            }
            (lo, hi)
        };

        // A chord is measured at a station, so the sweep offset is constant there.
        for (z, c) in [(-half_b, 1.0_f32), (0.0, 1.5), (half_b, 1.0)] {
            let (lo, hi) = chord_in_slice(z);
            let drawn = hi - lo;
            assert!(
                (drawn - c).abs() / c < 0.01,
                "chord at z={z} is {drawn} m, expected {c} m within 1%"
            );
        }

        // The tip sits aft by half-span * tan(sweep) and above the centreline by
        // half-span * tan(dihedral).
        let tip_shift = half_b * 20.0_f32.to_radians().tan();
        let tip_rise = half_b * 6.0_f32.to_radians().tan();
        let root_le = chord_in_slice(0.0).0;
        let tip_le = chord_in_slice(half_b).0;
        assert!(
            (tip_le - root_le - tip_shift).abs() < 0.01,
            "swept tip leading edge is at {tip_le}, root at {root_le}, shift {tip_shift}"
        );
        // Both tips go the same way. This drew a chevron before the fix: the
        // left tip used `-half_b * tan(sweep)`, one tip forward and one aft, and
        // the screenshot of `cases/swept_wing_render` showed the kink at the
        // centreline. A straight leading edge is the whole point of sweep, so the
        // left tip must be aft by the same amount, not forward by it.
        let left_le = chord_in_slice(-half_b).0;
        assert!(
            (left_le - root_le - tip_shift).abs() < 0.01,
            "the left tip is at {left_le}, root at {root_le}: it must also be aft by \
             {tip_shift} m, not forward"
        );
        // A swept wing must not lean: the two tips sit at the same streamwise
        // station. A chevron is symmetric about the root but not about the
        // freestream, so this catches a sign flip that the single-tip test misses.
        assert!(
            (left_le - tip_le).abs() < 0.01,
            "tips are at x {left_le} and {tip_le}; a swept wing's tips are level"
        );
        // At the tip the leading edge sits on the section's y = 0 line, so its
        // height above the centreline is the dihedral rise alone (the section's
        // own thickness would otherwise be read as part of the rise). The left
        // tip rises too: `place` uses `z * dihedral_at(z)`, i.e. `|z|` for the
        // yardstick, not `z`.
        let tip_le_y = snap
            .mesh_vertices
            .iter()
            .filter(|v| {
                // A ground vertex at the same z is not the tip: it sits on the
                // datum, which would read as a tip that does not rise.
                v.surface[0] < 0.5
                    && (v.pos[2] - half_b).abs() < 1.0e-4
                    && v.pos[0] < tip_le + 1.0e-3
            })
            .map(|v| v.pos[1])
            .fold(f32::INFINITY, f32::min);
        assert!(
            (tip_le_y - tip_rise).abs() < 0.01,
            "dihedral should raise the tip leading edge by {tip_rise} m, it is at {tip_le_y}"
        );

        // A non-finite angle is refused the same way a bad chord is: zero, and
        // the note says the sheet is unswept and flat.
        let bad = WingDisplay::tapered(10.0, 8, 1.5, 1.0, ColorMap::Viridis)
            .with_angles(f32::NAN, 0.0);
        let (snap, _) = build_display_snapshot_with_terrain(2, &foil, &[], 0.0, 0.0, bad, None);
        assert!(snap.planform_warning().is_some());
        assert!(snap
            .mesh_vertices
            .iter()
            .all(|v| v.pos.iter().all(|c| c.is_finite())));
    }

    /// The trainer assembly from `cases/aircraft_trainer/scene.json`:
    /// 10 m wing, 6 m fuselage r 0.8, two 2 m nacelles r 0.6, two
    /// propeller engines r 0.45 at `[0.5, ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â±2.5, 0]`.
    fn trainer_assembly() -> AircraftAssembly {
        serde_json::from_str(
            r#"{"name":"trainer","components":[
              {"kind":"wing","name":"main_wing","material":"Al 7075-T6","params":
                {"kind":"wing","span_m":10.0,"root_chord_m":1.5,"tip_chord_m":1.0,
                 "thickness_ratio":0.12,"span_stations":9,"chord_points":24}},
              {"kind":"fuselage","name":"fuselage","material":"Al 6061-T6","params":
                {"kind":"fuselage","length_m":6.0,"max_radius_m":0.8,
                 "axial_stations":13,"radial_points":24}},
              {"kind":"nacelle","name":"nacelle_left","params":
                {"kind":"nacelle","length_m":2.0,"outer_radius_m":0.6,"inner_radius_m":0.45,
                 "axial_stations":6,"radial_points":24}},
              {"kind":"nacelle","name":"nacelle_right","params":
                {"kind":"nacelle","length_m":2.0,"outer_radius_m":0.6,"inner_radius_m":0.45,
                 "axial_stations":6,"radial_points":24}},
              {"kind":"engine","name":"engine_left","material":"Ti-6Al-4V","params":
                {"kind":"engine","engine_kind":"propeller",
                 "housing":{"length_m":2.0,"outer_radius_m":0.6,"inner_radius_m":0.45,
                            "axial_stations":6,"radial_points":24},
                 "position":[0.5,-2.5,0.0],
                 "propeller":{"radius_m":0.45,"num_blades":2,"rpm":4500.0}}},
              {"kind":"engine","name":"engine_right","material":"Ti-6Al-4V","params":
                {"kind":"engine","engine_kind":"propeller",
                 "housing":{"length_m":2.0,"outer_radius_m":0.6,"inner_radius_m":0.45,
                            "axial_stations":6,"radial_points":24},
                 "position":[0.5,2.5,0.0],
                 "propeller":{"radius_m":0.45,"num_blades":2,"rpm":4500.0}}}
            ]}"#,
        )
        .expect("trainer assembly parses")
    }

    fn trainer_snapshot(assembly: &AircraftAssembly) -> DisplaySnapshot {
        trainer_snapshot_over(assembly, None, None)
    }

    fn trainer_snapshot_over(
        assembly: &AircraftAssembly,
        terrain: Option<&blackbird_core::ground::Terrain>,
        flight_height_m: Option<f64>,
    ) -> DisplaySnapshot {
        let foil = Airfoil::naca4("0012", 65).unwrap();
        // 125 span panels is what `display_wing` picks for a 10 m span;
        // the wing alone then exceeds the wireframe budget.
        let wing = WingDisplay::tapered(10.0, 125, 1.5, 1.0, ColorMap::Viridis);
        build_display_snapshot_with_assembly(
            1,
            &foil,
            &[],
            5.0,
            0.0,
            wing,
            SceneDisplay {
                terrain,
                assembly: Some(assembly),
                flight_height_m,
                parts: &[],
            },
        )
        .0
    }

    /// The complex trainer case's ground: 240 m, 8 m hills, 90 m
    /// wavelength, seed 7, stated flight height 30 m.
    fn complex_terrain() -> blackbird_core::ground::Terrain {
        blackbird_core::ground::Terrain::analytic(240.0, 48, 48, 8.0, 90.0, 7)
            .expect("complex terrain is valid")
    }

    fn body<'a>(snap: &'a DisplaySnapshot, name: &str) -> &'a DisplayBody {
        snap.bodies
            .iter()
            .find(|b| b.name == name)
            .unwrap_or_else(|| panic!("body {name} missing from {:?}", snap.bodies.iter().map(|b| &b.name).collect::<Vec<_>>()))
    }

    /// Break #4: the viewport drew the wing only. The full assembly
    /// must draw as named bodies at the trainer's own numbers, with
    /// derived placements labelled and the propeller a static disk.
    #[test]
    fn the_trainer_assembly_draws_every_component_as_a_named_body() {
        let snap = trainer_snapshot(&trainer_assembly());
        let names: Vec<&str> = snap.bodies.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "main_wing",
                "fuselage",
                "nacelle_left",
                "nacelle_right",
                "engine_left",
                "engine_left (actuator disk)",
                "engine_right",
                "engine_right (actuator disk)",
            ]
        );
        // Fuselage: nominal 6 m tube, r 0.8, quarter-chord (x = 0.375)
        // at 40% of the nominal length from the nose ring -> rings at
        // -2.025..3.975. The CAD builder's apex caps extend 0.3*L/6
        // ahead and 0.2*L/6 behind (its own convention, the same mesh
        // `aircraft build` writes), so the drawn tube is 6.5 m tip to
        // tip: nose -2.325, tail 4.175.
        let fus = body(&snap, "fuselage");
        assert!((fus.bbox_min.x + 2.325).abs() < 0.01, "nose {}", fus.bbox_min.x);
        assert!((fus.bbox_max.x - 4.175).abs() < 0.01, "tail {}", fus.bbox_max.x);
        assert!((fus.bbox_max.y - 0.8).abs() < 0.01, "radius y {}", fus.bbox_max.y);
        assert!((fus.bbox_max.z - 0.8).abs() < 0.01, "radius z {}", fus.bbox_max.z);
        assert_eq!(fus.placement, PlacementSource::DerivedDefault);
        assert_eq!(fus.material.as_deref(), Some("Al 6061-T6"));
        // Nacelle at the matching engine's declared position: centre
        // x = 0.375 - 0.5 = -0.125, z = -2.5, r 0.6, length 2 m
        // (plus the CAD lip's small forward bulge).
        let nac = body(&snap, "nacelle_left");
        assert!((nac.bbox_min.z + 3.1).abs() < 0.01, "nacelle z {}", nac.bbox_min.z);
        assert!((nac.bbox_max.z + 1.9).abs() < 0.01, "nacelle z {}", nac.bbox_max.z);
        assert!((nac.bbox_max.y - 0.6).abs() < 0.01);
        assert!(nac.bbox_min.x < -1.1 && nac.bbox_min.x > -1.25, "lip {}", nac.bbox_min.x);
        assert!((nac.bbox_max.x - 0.875).abs() < 0.01, "back {}", nac.bbox_max.x);
        assert_eq!(nac.placement, PlacementSource::DerivedDefault);
        // Engine housing: declared placement, same tube on the right.
        let eng = body(&snap, "engine_right");
        assert_eq!(eng.placement, PlacementSource::Declared);
        assert!((eng.bbox_min.z - 1.9).abs() < 0.01);
        assert!((eng.bbox_max.z - 3.1).abs() < 0.01);
        // Propeller: static disk r 0.45 at the housing front plane.
        let disk = body(&snap, "engine_right (actuator disk)");
        assert!((disk.bbox_min.x + 1.135).abs() < 0.01, "disk x {}", disk.bbox_min.x);
        assert!((disk.bbox_max.y - 0.45).abs() < 0.01);
        assert!((disk.bbox_max.z - 2.95).abs() < 0.01);
        // Identity ranges are real, ordered and inside the buffers;
        // pick vertices stay parallel to mesh vertices.
        assert_eq!(snap.pick_positions.len(), snap.pick_body.len());
        assert_eq!(snap.pick_positions.len(), snap.pick_cp.len());
        for b in &snap.bodies {
            assert!(!b.vertex_range.is_empty(), "{} has no vertices", b.name);
            assert!(!b.index_range.is_empty(), "{} has no indices", b.name);
            assert!(!b.pick_tri_range.is_empty(), "{} is not pickable", b.name);
            assert!(b.vertex_range.end <= snap.mesh_vertices.len());
            assert!(b.index_range.end <= snap.mesh_indices.len());
            assert!(b.pick_tri_range.end <= snap.pick_tris.len());
        }
        // The note names the components, the defaults, the disk and
        // the coincident nacelle/housing pair.
        let note = snap.assembly_note().expect("assembly note");
        for want in [
            "main_wing",
            "fuselage",
            "nacelle_left",
            "engine_right",
            "Derived placement defaults",
            "static actuator disks",
            "coincides with engine_left's housing",
            "declared positions",
        ] {
            assert!(note.contains(want), "note misses {want:?}: {note}");
        }
        // Non-lifting bodies are neutral material, not Cp ramp: the
        // fuselage colour is the body colour and the unlit flag is off.
        let fus_vertex = &snap.mesh_vertices[fus.vertex_range.start];
        assert_eq!(fus_vertex.color, FUSELAGE_COLOUR);
        assert_eq!(fus_vertex.pbr[3], 0.0, "body must take the lit path");
    }

    /// Engine `position` semantics, pinned at the trainer numbers:
    /// `[0.5, 2.5, 0.0]` is the housing centre in aircraft coords
    /// (origin at the root quarter-chord, x fwd, y span, z up), so
    /// in display coords (x aft from root LE, y up, z span) the
    /// centre is `(0.375 - 0.5, 0, 2.5) = (-0.125, 0, 2.5)`, the
    /// housing back face is centre + length/2 aft, and the
    /// propeller disk sits on the front (inlet) plane centre -
    /// length/2. The same centre's y is propwash's slipstream
    /// centre (pinned in blackbird-solvers) and `aircraft build`
    /// reports it verbatim as `position_m`.
    #[test]
    fn engine_position_is_the_housing_centre_at_the_trainer_numbers() {
        let snap = trainer_snapshot(&trainer_assembly());
        let eng = body(&snap, "engine_right");
        // Spanwise and vertical centre exactly at the declared centre.
        assert!(((eng.bbox_min.z + eng.bbox_max.z) * 0.5 - 2.5).abs() < 0.01);
        assert!(((eng.bbox_min.y + eng.bbox_max.y) * 0.5).abs() < 0.01);
        // Back face at centre + half the 2 m housing; the front is
        // the inlet lip, a small bulge ahead of the front plane.
        assert!((eng.bbox_max.x - 0.875).abs() < 0.01, "back {}", eng.bbox_max.x);
        assert!(
            eng.bbox_min.x < -1.125 && eng.bbox_min.x > -1.25,
            "lip {} must bulge just ahead of the -1.125 front plane",
            eng.bbox_min.x
        );
        // Disk centre on the front plane, radius the propeller's.
        let disk = body(&snap, "engine_right (actuator disk)");
        assert!(((disk.bbox_min.x + disk.bbox_max.x) * 0.5 + 1.125).abs() < 0.01);
        assert!(((disk.bbox_min.z + disk.bbox_max.z) * 0.5 - 2.5).abs() < 0.01);
        // Left engine mirrors in span, same axial centre.
        let left = body(&snap, "engine_left");
        assert!(((left.bbox_min.z + left.bbox_max.z) * 0.5 + 2.5).abs() < 0.01);
        assert!((left.bbox_max.x - eng.bbox_max.x).abs() < 1e-4);
    }

    /// Framing, picking and wireframe cover the assembly, not the
    /// wing span alone.
    #[test]
    fn framing_picking_and_wireframe_cover_the_full_assembly() {
        let snap = trainer_snapshot(&trainer_assembly());
        // Bounds: fuselage nose/tail in x, wing span in z, fuselage
        // radius in y.
        assert!(snap.bbox_min.x < -2.0, "bbox nose {}", snap.bbox_min.x);
        assert!(snap.bbox_max.x > 3.9, "bbox tail {}", snap.bbox_max.x);
        assert!((snap.bbox_min.z + 5.0).abs() < 0.01);
        assert!((snap.bbox_max.z - 5.0).abs() < 0.01);
        assert!(snap.bbox_max.y > 0.79, "bbox top {}", snap.bbox_max.y);
        // frame_bounds on those bounds centres on the assembly.
        let mut cam = crate::camera::OrbitCamera::default();
        cam.frame_bounds(snap.bbox_min, snap.bbox_max);
        let centre = 0.5 * (snap.bbox_min + snap.bbox_max);
        assert!((cam.target - centre).length() < 1.0e-4, "target {:?}", cam.target);
        assert!(cam.distance > 8.0, "distance {} frames the wing only", cam.distance);
        // Picking hits the fuselage ahead of the wing and reports the
        // component, not a Cp.
        let hit = pick_mesh(&snap, Vec3::new(-1.5, 5.0, 0.0), Vec3::new(0.0, -1.0, 0.0))
            .expect("ray down the centreline ahead of the wing hits the fuselage");
        assert_eq!(hit.component.as_deref(), Some("fuselage"));
        assert_eq!(hit.quantity, PickQuantity::Scalar);
        assert!(hit.speed_ratio.is_none());
        assert!(hit.point.y > 0.3 && hit.point.y < 0.85, "hit {:?}", hit.point);
        // Picking the wing still reports Cp and the wing's name.
        let hit = pick_mesh(&snap, Vec3::new(0.5, 5.0, 4.0), Vec3::new(0.0, -1.0, 0.0))
            .expect("ray over the outer wing hits the wing");
        assert_eq!(hit.component.as_deref(), Some("main_wing"));
        assert_eq!(hit.quantity, PickQuantity::PressureCoefficient);
        // Wireframe: bodies are drawn even though the wing alone
        // exceeds the budget (a wire vertex sits at the fuselage nose).
        assert!(snap.wire_truncated.is_some());
        assert!(
            snap.wire_vertices.iter().any(|v| v.pos[0] < -2.0),
            "no wireframe edge reaches the fuselage nose"
        );
    }

    /// An unusable component is skipped by name; the rest still draws.
    #[test]
    fn an_unusable_fuselage_is_skipped_by_name_and_the_wing_still_draws() {
        let mut assembly = trainer_assembly();
        for component in &mut assembly.components {
            if let ComponentParams::Fuselage { max_radius_m, .. } = &mut component.params {
                *max_radius_m = 0.0;
            }
        }
        let snap = trainer_snapshot(&assembly);
        assert!(snap.bodies.iter().all(|b| b.name != "fuselage"));
        assert!(snap.bodies.iter().any(|b| b.name == "main_wing"));
        assert!(snap.bodies.iter().any(|b| b.name == "engine_left"));
        let note = snap.assembly_note().expect("assembly note");
        assert!(note.contains("fuselage skipped"), "note: {note}");
        // Bounds fall back to wing + nacelles, still the full span.
        assert!((snap.bbox_max.z - 5.0).abs() < 0.01);
        assert!(snap.bbox_min.x > -1.3, "no fuselage nose: {}", snap.bbox_min.x);
    }

    /// No assembly: exactly the old wing-only snapshot.
    #[test]
    fn a_wing_only_scene_renders_exactly_as_before() {
        let foil = Airfoil::naca4("0012", 65).unwrap();
        let wing = WingDisplay::tapered(10.0, 125, 1.5, 1.0, ColorMap::Viridis);
        let (snap, _) = build_display_snapshot_with_terrain(1, &foil, &[], 5.0, 0.0, wing, None);
        assert!(snap.bodies.is_empty());
        assert!(snap.assembly_note().is_none());
        assert!(snap.pick_body.iter().all(|b| b.is_none()));
        // Wing bounds only: LE at x = 0, span z = ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â±5.
        assert!(snap.bbox_min.x.abs() < 0.01, "bbox x {}", snap.bbox_min.x);
        assert!((snap.bbox_max.z - 5.0).abs() < 0.01);
        // And the assembly view's wing body is that same wing, vertex
        // for vertex.
        let with_assembly = trainer_snapshot(&trainer_assembly());
        let wing_body = body(&with_assembly, "main_wing");
        assert_eq!(wing_body.vertex_range.end, snap.pick_positions.len());
        for (a, b) in with_assembly.mesh_vertices[wing_body.vertex_range.clone()]
            .iter()
            .zip(&snap.mesh_vertices)
        {
            assert_eq!(a.pos, b.pos);
            assert_eq!(a.color, b.color);
        }
    }

    /// Terrain + stated flight height: the whole model (every buffer)
    /// is lifted to that height over the true terrain, instead of
    /// being drawn at ground level inside the hills.
    #[test]
    fn a_stated_flight_height_lifts_the_whole_assembly_above_the_terrain() {
        let assembly = trainer_assembly();
        let terrain = complex_terrain();
        let ground = trainer_snapshot(&assembly);
        let snap = trainer_snapshot_over(&assembly, Some(&terrain), Some(30.0));

        assert_eq!(snap.model_lift_m, 30.0);
        let peak = terrain
            .heights
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max) as f32;
        assert!(
            snap.bbox_min.y > peak,
            "lowest model point {} must clear terrain peak {peak}",
            snap.bbox_min.y
        );
        // Model box: y lifted by exactly the stated height, x/z (and
        // so the clip range) untouched.
        assert_eq!(snap.bbox_min.x, ground.bbox_min.x);
        assert_eq!(snap.bbox_max.z, ground.bbox_max.z);
        assert!((snap.bbox_min.y - ground.bbox_min.y - 30.0).abs() < 1e-4);
        assert!((snap.bbox_max.y - ground.bbox_max.y - 30.0).abs() < 1e-4);
        // Every model buffer moved by the same lift; none was left at
        // ground level. The terrain tail keeps its true heights.
        let model_verts = snap.mesh_vertices.len() - terrain.nx * terrain.ny;
        assert_eq!(model_verts, ground.mesh_vertices.len() - GROUND_RECEIVER_VERTICES);
        for (a, b) in snap.mesh_vertices[..model_verts]
            .iter()
            .zip(&ground.mesh_vertices)
        {
            assert_eq!(a.pos[0], b.pos[0]);
            assert_eq!(a.pos[2], b.pos[2]);
            assert!((a.pos[1] - b.pos[1] - 30.0).abs() < 1e-4);
        }
        for (k, v) in snap.mesh_vertices[model_verts..].iter().enumerate() {
            assert!((v.pos[1] as f64 - terrain.heights[k]).abs() < 1e-4);
        }
        for (a, b) in snap.pick_positions.iter().zip(&ground.pick_positions) {
            assert!((a[1] - b[1] - 30.0).abs() < 1e-4);
        }
        for (a, b) in snap.wire_vertices.iter().zip(&ground.wire_vertices) {
            assert!((a.pos[1] - b.pos[1] - 30.0).abs() < 1e-4);
        }
        for (a, b) in snap.stream_vertices.iter().zip(&ground.stream_vertices) {
            assert!((a.pos[1] - b.pos[1] - 30.0).abs() < 1e-4);
        }
        for (a, b) in snap.slice_vertices.iter().zip(&ground.slice_vertices) {
            assert!((a.pos[1] - b.pos[1] - 30.0).abs() < 1e-4);
        }
        for name in ["main_wing", "fuselage", "engine_right"] {
            let (a, b) = (body(&snap, name), body(&ground, name));
            assert!((a.bbox_min.y - b.bbox_min.y - 30.0).abs() < 1e-4, "{name}");
            assert_eq!(a.bbox_min.x, b.bbox_min.x, "{name}");
            assert_eq!(a.bbox_max.z, b.bbox_max.z, "{name}");
        }
        // Picking finds the fuselage at flight height, not at ground.
        let hit = pick_mesh(&snap, Vec3::new(-1.5, 35.0, 0.0), Vec3::new(0.0, -1.0, 0.0))
            .expect("ray down the centreline hits the lifted fuselage");
        assert_eq!(hit.component.as_deref(), Some("fuselage"));
        assert!(hit.point.y > 30.3 && hit.point.y < 30.85, "hit {:?}", hit.point);
        // The grid follows the terrain surface (origin behaviour), not
        // a plane under the aircraft and not the y = 0 datum inside
        // the hills: every grid vertex sits at terrain height (plus
        // the grid lift), well below the lifted model.
        let trough = terrain
            .heights
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min) as f32;
        assert!(snap.grid_vertices.iter().all(|v| v.pos[1] >= trough - 1e-4));
        assert!(snap.grid_vertices.iter().all(|v| v.pos[1] < snap.bbox_min.y));
        assert!(snap.grid_vertices.iter().any(|v| v.pos[1] < 0.0));
        // Initial framing unions the ground under the model; the model
        // box itself stays the aircraft.
        let (frame_min, frame_max) = snap.initial_frame_bounds();
        assert_eq!(frame_max, snap.bbox_max);
        assert!(frame_min.y < snap.bbox_min.y && frame_min.y <= peak);
        assert_eq!(frame_min.x, snap.bbox_min.x);
        let note = snap.terrain_note().expect("terrain note");
        for want in ["stated flight height 30.0 m", "terrain peak"] {
            assert!(note.contains(want), "note misses {want:?}: {note}");
        }
    }

    /// No stated height over hills: a labelled derived default clears
    /// the peak; a stated height that intersects is drawn as stated
    /// and labelled; a refused height is named, not used.
    #[test]
    fn an_unstated_or_bad_flight_height_is_a_labelled_derived_default() {
        let assembly = trainer_assembly();
        let terrain = complex_terrain();
        let peak = terrain
            .heights
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max) as f32;

        let snap = trainer_snapshot_over(&assembly, Some(&terrain), None);
        assert!(
            (snap.bbox_min.y - (peak + 1.0)).abs() < 1e-3,
            "lowest point {} must clear peak {peak} by the derived 1 m",
            snap.bbox_min.y
        );
        let note = snap.terrain_note().expect("terrain note");
        for want in [
            "states no flight height",
            "derived display default",
            "terrain_without_flight_height",
        ] {
            assert!(note.contains(want), "note misses {want:?}: {note}");
        }

        let low = trainer_snapshot_over(&assembly, Some(&terrain), Some(2.0));
        assert_eq!(low.model_lift_m, 2.0);
        let note = low.terrain_note().expect("terrain note");
        assert!(note.contains("drawn as stated"), "note: {note}");

        let bad = trainer_snapshot_over(&assembly, Some(&terrain), Some(-5.0));
        assert_eq!(bad.bbox_min.y, snap.bbox_min.y, "bad height must not be used");
        let note = bad.terrain_note().expect("terrain note");
        assert!(note.contains("bad_flight_height"), "note: {note}");
        assert!(note.contains("derived display default"), "note: {note}");
    }

    /// Level terrain with no stated height rests the model on the
    /// surface (labelled); a stated height over level ground lifts it.
    #[test]
    fn level_terrain_rests_or_lifts_the_model_and_says_which() {
        let assembly = trainer_assembly();
        let flat = blackbird_core::ground::Terrain::analytic(90.0, 24, 24, 0.0, 60.0, 5)
            .expect("level terrain is valid");
        let rest = trainer_snapshot_over(&assembly, Some(&flat), None);
        assert!(rest.bbox_min.y.abs() < 1e-3, "belly {}", rest.bbox_min.y);
        assert!(rest
            .terrain_note()
            .expect("terrain note")
            .contains("derived display default"));
        let flown = trainer_snapshot_over(&assembly, Some(&flat), Some(10.0));
        assert_eq!(flown.model_lift_m, 10.0);
        assert!((flown.bbox_min.y - 9.2).abs() < 0.01, "belly {}", flown.bbox_min.y);
    }

    /// No terrain: byte-identical behaviour, whatever flight height
    /// the caller passes. The height only places a model over a
    /// ground the scene actually describes.
    #[test]
    fn no_terrain_is_byte_identical_whatever_the_flight_height() {
        let assembly = trainer_assembly();
        let plain = trainer_snapshot(&assembly);
        let with_height = trainer_snapshot_over(&assembly, None, Some(30.0));
        assert!(with_height.terrain_note().is_none());
        assert_eq!(with_height.model_lift_m, 0.0);
        assert_eq!(with_height.initial_frame_bounds(), (plain.bbox_min, plain.bbox_max));
        assert_eq!(with_height.bbox_min, plain.bbox_min);
        assert_eq!(with_height.bbox_max, plain.bbox_max);
        assert_eq!(with_height.mesh_vertices.len(), plain.mesh_vertices.len());
        for (a, b) in with_height.mesh_vertices.iter().zip(&plain.mesh_vertices) {
            assert_eq!(a.pos, b.pos);
            assert_eq!(a.color, b.color);
        }
        assert_eq!(with_height.pick_positions, plain.pick_positions);
        for (a, b) in with_height.grid_vertices.iter().zip(&plain.grid_vertices) {
            assert_eq!(a.pos, b.pos);
        }
        for (a, b) in with_height.wire_vertices.iter().zip(&plain.wire_vertices) {
            assert_eq!(a.pos, b.pos);
        }
    }
    /// A cube as a [`DisplayPart`]: eight corners, twelve triangles, outward
    /// winding, so the normal test has something with a known answer.
    fn cube_part(name: &str, offset: [f64; 3], placement: PartPlacement) -> DisplayPart {
        let mut positions = Vec::new();
        for &(x, y, z) in &[
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
            (0.0, 1.0, 1.0),
        ] {
            positions.push([x + offset[0], y + offset[1], z + offset[2]]);
        }
        DisplayPart {
            name: name.to_string(),
            positions,
            triangles: vec![
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ],
            tint: None,
            placement,
        }
    }

    /// An assembly's other bodies are drawn, and drawing them disturbs nothing.
    ///
    /// A trainer scene carries a fuselage and two engine housings beside the
    /// wing, and the view drew only the wing - the screenshot in
    /// `docs/VALIDATION_GATES.md` ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â§11 is a flying plank. These bodies are now
    /// appended to the surface buffers, and the invariants are:
    ///
    /// - an empty part list is the old builder, buffer for buffer;
    /// - a part never enters `pick_positions`/`pick_cp`/`pick_tris`, so a pick
    ///   on a fuselage cannot report a pressure coefficient it does not have;
    /// - a part's indices address its own vertices, never the wing's;
    /// - every part normal is unit length and points away from its centre, so a
    ///   body shades as a solid rather than as a flat patch;
    /// - the part is inside the framing box, or the camera would frame a wing
    ///   and leave the fuselage off screen;
    /// - the view note says where the bodies came from.
    #[test]
    fn assembly_parts_are_drawn_and_touch_nothing_else() {
        let foil = Airfoil::naca4("0012", 65).expect("NACA 0012");
        let wing = || WingDisplay::new(6.0, 8, ColorMap::Turbo);
        let (old, _) = build_display_snapshot_with_terrain(1, &foil, &[], 4.0, 0.0, wing(), None);
        let (empty, _) =
            build_display_snapshot_with_parts(1, &foil, &[], 4.0, 0.0, wing(), None, &[]);
        assert_eq!(
            old.mesh_vertices.len(),
            empty.mesh_vertices.len(),
            "an empty part list must be the old builder"
        );
        assert_eq!(old.mesh_indices, empty.mesh_indices);
        assert_eq!(old.pick_positions, empty.pick_positions);
        assert_eq!(old.planform_note, empty.planform_note);

        // Offset clear of the wing and the ground quad, so a position test
        // cannot be answered by a vertex that was already there.
        let parts = vec![cube_part("fuselage", [20.0, 5.0, 0.0], PartPlacement::LocalFrame)];
        let (snap, _) =
            build_display_snapshot_with_parts(2, &foil, &[], 4.0, 0.0, wing(), None, &parts);

        // The cube's 8 vertices and 12 triangles are added, nothing removed.
        assert_eq!(
            snap.mesh_vertices.len(),
            old.mesh_vertices.len() + 8,
            "each part vertex must be appended once"
        );
        assert_eq!(
            snap.mesh_indices.len(),
            old.mesh_indices.len() + 36,
            "each part triangle must be appended once"
        );
        // Picking still sees exactly the wing: a fuselage has no Cp.
        assert_eq!(snap.pick_positions, old.pick_positions);
        assert_eq!(snap.pick_cp, old.pick_cp);
        assert_eq!(snap.pick_tris, old.pick_tris);

        // The part's own vertices, found by position, and the indices that
        // address them: 8 corners, 12 triangles, and not one index escapes the
        // part's own vertex range.
        // The receiver lattice spans twice the model's footprint, so it now
        // reaches the fuselage's own x as well; a part vertex is one that is
        // also not ground.
        let in_part = |v: &MeshVertex| {
            v.surface[0] < 0.5 && v.pos[0] >= 19.999 && v.pos[0] <= 21.001
        };
        let slots: Vec<usize> = snap
            .mesh_vertices
            .iter()
            .enumerate()
            .filter(|(_, v)| in_part(v))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(slots.len(), 8, "the part must contribute its 8 corners");
        let lo_slot = *slots.iter().min().unwrap();
        let hi_slot = *slots.iter().max().unwrap();
        assert_eq!(
            hi_slot - lo_slot,
            7,
            "the part's vertices must be contiguous, or its own indices are wrong"
        );
        let part_slots: std::collections::HashSet<usize> = slots.iter().copied().collect();
        let mut used = 0usize;
        for &i in &snap.mesh_indices {
            if part_slots.contains(&(i as usize)) {
                used += 1;
            }
        }
        assert_eq!(used, 36, "the part's 12 triangles must address its own vertices");

        let centre = Vec3::new(20.5, 5.5, 0.5);
        for v in snap.mesh_vertices.iter().filter(|v| in_part(v)) {
            let n = Vec3::from_array(v.normal);
            assert!(
                (n.length() - 1.0).abs() < 1.0e-4,
                "a part normal is not unit: {n:?}"
            );
            let outward = Vec3::from_array(v.pos) - centre;
            assert!(
                n.dot(outward) > 0.0,
                "a part normal points into the body: n={n:?} p={:?}",
                v.pos
            );
        }

        // The framing box contains the part, so a camera that frames the view
        // has the fuselage in shot.
        let (_, hi) = snap.framing_bounds();
        assert!(hi.x >= 21.0 && hi.y >= 6.0, "part outside framing: {hi:?}");

        let note = snap
            .planform_warning()
            .expect("the view says where these bodies came from");
        assert!(note.contains("validated CAD parts"), "{note}");
        assert!(note.contains("local frame"), "the position caveat is stated: {note}");
    }

    /// A part whose placement was not declared must not claim one.
    #[test]
    fn a_declared_engine_position_says_so_in_the_note() {
        let foil = Airfoil::naca4("0012", 65).expect("NACA 0012");
        let parts = vec![cube_part("engine", [3.0, 0.0, 2.5], PartPlacement::Declared)];
        let (snap, _) = build_display_snapshot_with_parts(
            1,
            &foil,
            &[],
            0.0,
            0.0,
            WingDisplay::new(6.0, 8, ColorMap::Turbo),
            None,
            &parts,
        );
        // The engine is at x 3..4, z 2.5..3.5, so the framing box must reach it.
        let (_, hi) = snap.framing_bounds();
        assert!(hi.x >= 4.0 && hi.z >= 3.5, "declared position not framed");
        let note = snap.planform_warning().expect("a note exists");
        assert!(
            !note.contains("local frame"),
            "a declared position must not be reported as a local frame: {note}"
        );
    }

    /// P2-3: a mod LUT colours a saved scalar through `scalar_colour`, and the
    /// built-in ramps keep their exact values.
    ///
    /// `scalar_colour` is what `build_display_snapshot_with_terrain` calls for
    /// a saved Cp field; checking it directly pins the same lookup the surface
    /// uses without building a mesh.
    #[test]
    fn a_mod_lut_colours_a_scalar_and_leaves_builtins_unchanged() {
        let rows: Vec<[u8; 4]> = (0..256)
            .map(|i| [(255 - i) as u8, i as u8, 17, 255])
            .collect();
        let cm = ColorMap::from_mod_lut("user.paint", "user.paint.ramp", &rows)
            .expect("256 rows build a palette");
        assert_eq!(cm.name(), "user.paint.ramp (mod user.paint)");
        assert_eq!(cm.mod_source(), Some(("user.paint", "user.paint.ramp")));
        assert!(cm.is_mod_lut());
        assert_eq!(cm.builtin_project_str(), None);
        // A value at the midpoint of a range maps to row 127/128, not to a
        // built-in ramp's colour.
        let mid = scalar_colour(0.0, -1.0, 1.0, &cm);
        assert_eq!(mid, map_scalar(0.5, &cm));
        let [r, g, b, a] = rows[127];
        assert_eq!(
            mid,
            [
                r as f32 / 255.0,
                g as f32 / 255.0,
                b as f32 / 255.0,
                a as f32 / 255.0
            ],
            "the mod table is the ramp; the host does not interpolate it"
        );
        // The ends are the table's ends and a zero span still picks the mid.
        assert_eq!(scalar_colour(-5.0, -1.0, 1.0, &cm), map_scalar(0.0, &cm));
        assert_eq!(scalar_colour(5.0, -1.0, 1.0, &cm), map_scalar(1.0, &cm));
        assert_eq!(scalar_colour(3.0, 3.0, 3.0, &cm), map_scalar(0.5, &cm));
        // Built-ins are unchanged: the mid of White/Red is white.
        assert_eq!(scalar_colour(0.0, -1.0, 1.0, &ColorMap::BlueWhiteRed), [1.0, 1.0, 1.0, 1.0]);
        let err = ColorMap::from_mod_lut("user.paint", "short", &rows[..10]).unwrap_err();
        assert!(err.contains("10") && err.contains("256"), "{err}");
    }

}
