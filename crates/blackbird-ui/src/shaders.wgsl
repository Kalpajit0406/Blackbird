struct Uniforms {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    flags: vec4<f32>, // x = ribbon_half_width, y = flat_shading (0/1), z = clip_enabled (0/1), w = clip_z
    sun_dir: vec4<f32>,
    light_vp: mat4x4<f32>,
    pbr_mode: vec4<f32>, // x = pbr on (0/1), y = sun intensity, z = env intensity, w = shadow strength
    // x = apply the sRGB OETF (1) or not (0), y = environment fine frequency,
    // z = horizon dissolve near distance (m), w = far distance (m).
    output: vec4<f32>,
    tex: vec4<f32>, // x = model coarse freq (cycles/m), y = model fine freq, z = model extent (m), w = env coarse freq
    // x = cloud cover (0..1), y = advection m/s, z = wavelength m, w = time s
    cloud: vec4<f32>,
    // x, y = the unit bearing the cloud pattern travels toward; z = deck
    // geometric thickness (m); w = raymarch step count. The bearing is a unit
    // vector, not an angle, because `cloud_density` projects the sample
    // position onto it: that projection is what makes `cloud.z` the real
    // distance between crests.
    cloud_deck: vec4<f32>,
    // Inverse of `view_proj`. The sky needs it to turn a screen position back
    // into the direction the eye looked, which is the inverse of exactly the
    // projection the geometry used.
    inv_view_proj: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

@group(0) @binding(1)
var shadow_map: texture_depth_2d;
@group(0) @binding(2)
var shadow_sampler: sampler_comparison;

struct MeshIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    // x: surface class (0 = modelled body, 1 = ground/terrain).
    // y: ground coverage, 1 = solid ground, 0 = the horizon substitute. `fs_mesh`
    //    converges on the sky the ray would show as coverage falls, so a finite
    //    shadow catcher has no visible rim.
    @location(3) surface: vec2<f32>,
    @location(4) pbr: vec4<f32>,
};

struct MeshOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) surface: vec2<f32>,
    @location(4) pbr: vec4<f32>,
};

@vertex
fn vs_mesh(in: MeshIn) -> MeshOut {
    var out: MeshOut;
    out.clip_pos = u.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    out.normal = normalize(in.normal);
    out.world_pos = in.pos;
    out.surface = in.surface;
    out.pbr = in.pbr;
    return out;
}

// --- procedural triplanar noise (FBM over value noise) -------------------
fn hash3(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.3183099 + vec3<f32>(0.1, 0.2, 0.3));
    q *= 17.0;
    return fract(q.x * q.y * q.z * (q.x + q.y + q.z));
}

fn vnoise(p: vec3<f32>) -> f32 {
    let ip = floor(p);
    let f = fract(p);
    let uu = f * f * (3.0 - 2.0 * f);
    let a = hash3(ip);
    let b = hash3(ip + vec3<f32>(1.0, 0.0, 0.0));
    let c = hash3(ip + vec3<f32>(0.0, 1.0, 0.0));
    let d = hash3(ip + vec3<f32>(1.0, 1.0, 0.0));
    let e = hash3(ip + vec3<f32>(0.0, 0.0, 1.0));
    let g = hash3(ip + vec3<f32>(1.0, 0.0, 1.0));
    let h = hash3(ip + vec3<f32>(0.0, 1.0, 1.0));
    let k = hash3(ip + vec3<f32>(1.0, 1.0, 1.0));
    let x00 = mix(a, b, uu.x);
    let x10 = mix(c, d, uu.x);
    let x01 = mix(e, g, uu.x);
    let x11 = mix(h, k, uu.x);
    return mix(mix(x00, x10, uu.y), mix(x01, x11, uu.y), uu.z);
}

fn fbm(p: vec3<f32>) -> f32 {
    var v = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i = 0; i < 4; i++) {
        v += amp * vnoise(q);
        q *= 2.03;
        amp *= 0.5;
    }
    return v;
}

fn triplanar(p: vec3<f32>, n: vec3<f32>, scale: f32) -> f32 {
    let w = pow(abs(n), vec3<f32>(4.0));
    let wn = w / max(w.x + w.y + w.z, 1e-5);
    let a = fbm(p.zyx * scale);
    let b = fbm(p.xzy * scale);
    let c = fbm(vec3<f32>(p.x * scale, p.y * scale, p.z * scale));
    return a * wn.x + b * wn.y + c * wn.z;
}

// --- PBR helpers ---------------------------------------------------------
fn ggx_d(nh: f32, rough: f32) -> f32 {
    let a = rough * rough;
    let a2 = a * a;
    let d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * d * d, 1e-6);
}

/// Perturb a normal by the gradient of the triplanar height field.
///
/// The old surface relief was an albedo multiply: `albedo * (0.82 + 0.3*wear)`.
/// That darkens a patch but leaves the normal untouched, so the lighting does
/// not respond to the pattern at all — it reads as a printed texture, not as a
/// surface. Bump mapping perturbs the normal along the height gradient instead,
/// which is what makes a rivet line catch the light and a dent show a shadow
/// side. The finite-difference step is one world unit scaled to the noise
/// frequency, so the relief stays the same physical size at any zoom level.
fn perturb_normal(base: vec3<f32>, p: vec3<f32>, scale: f32, strength: f32) -> vec3<f32> {
    if strength <= 0.0 {
        return base;
    }
    // Tangent basis from the shading normal. The reference axis is switched when
    // the normal lies near it, otherwise the cross product collapses and the
    // gradient is undefined.
    let ref_axis = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(base.x) > 0.9);
    let t = normalize(cross(ref_axis, base));
    let b = cross(base, t);
    let eps = 1.0 / max(scale, 1e-3) * 0.35;
    let h0 = fbm(p * scale);
    let ht = fbm((p + t * eps) * scale);
    let hb = fbm((p + b * eps) * scale);
    // `height_grad` is in units of the noise amplitude per eps of distance.
    let grad = vec2<f32>((ht - h0) / eps, (hb - h0) / eps);
    let bumped = base - (t * grad.x + b * grad.y) * strength;
    return normalize(select(base, bumped, length(bumped) > 1e-6));
}

/// Colour of the direct solar beam after its path through the atmosphere.
///
/// A low sun crosses far more air, so Rayleigh scattering removes the blue end
/// of the beam first and what reaches the surface is amber. That is a real
/// effect, but a renderer with a *fixed* exposure cannot also show the beam
/// losing several stops of intensity — it would just go black at dusk. So this
/// keeps the normalised chromatic shift from the same `beta` used by `sky_env`
/// and leaves the intensity to `pbr_mode.y`, which is a stated modelling
/// substitute: the hue is physical, the magnitude is not.
fn sun_radiance() -> vec3<f32> {
    let sun = normalize(u.sun_dir.xyz);
    let sun_mu = clamp(sun.y, 0.0, 1.0);
    let airmass = 1.0 / (sun_mu + 0.15 * pow(max(sun_mu, 1e-4), 0.2535));
    // Ratio of the red to the blue optical depth over the same path, from the
    // same relative scattering coefficients the sky uses (5.4 / 1.0).
    let ratio = clamp(exp(-0.085 * (5.4 - 1.0) * (airmass - 1.0) * 0.55), 0.0, 1.0);
    let warm = vec3<f32>(1.0, 0.55, 0.22);
    let white = vec3<f32>(1.0, 0.96, 0.90);
    return mix(warm, white, ratio);
}

fn geom_smith(nl: f32, nv: f32, rough: f32) -> f32 {
    // Smith shadowing-masking for direct lighting is `G1(N.L) * G1(N.V)`:
    // the light and view directions, never the half vector. The call site used
    // to pass `(nv, nh)`, so the term that should fade the highlight at grazing
    // light was computed from `N.H` instead. At a terminator (N.L -> 0, N.V -> 1)
    // the half vector stays well away from the horizon, `G` stayed near 1, and
    // the specular lobe did not decay into the shadow side — the surface read as
    // polished right up to the shaded limb. Both arguments are needed, so they
    // are named and checked rather than swapped silently.
    let k = rough * rough * 0.5;
    let gv = nv / max(nv * (1.0 - k) + k, 1e-6);
    let gl = nl / max(nl * (1.0 - k) + k, 1e-6);
    return gv * gl;
}

fn fresnel_schlick(cos_t: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = pow(1.0 - clamp(cos_t, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * m;
}

/// The sRGB opto-electronic transfer function, linear light -> display code.
///
/// The viewport target is a plain `*8Unorm` format, because egui's
/// `preferred_framebuffer_format` deliberately picks a non-sRGB swapchain and
/// does its own encoding. A `*UnormSrgb` target would be encoded by the
/// hardware; a plain `Unorm` target is not. Everything this shader computes in
/// the PBR path is linear radiance, so without this step the tone-mapped value
/// is written to the framebuffer as if it were already display-referred: linear
/// 0.2 lands at code 51 instead of code 124, and the model reads dark and flat
/// with its shadow detail crushed. The piecewise curve (linear below
/// 0.0031308, the 1/2.4 power above it) is the standard sRGB definition, not an
/// approximation.
fn srgb_oetf(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

/// One least-significant-bit dither from a 4x4 Bayer matrix, in units of the
/// 8-bit step.
///
/// Encoding linear light into 8 bits after a Reinhard curve leaves long, smooth
/// gradients — a fuselage tube, a ground plane, a sky reflection — showing
/// visible contour bands. Adding a sub-quantisation offset in a fixed pattern
/// turns the band edge into noise the eye does not resolve, at the cost of at
/// most half a code value. Without it the bands are a fidelity artefact of the
/// *target*, not of the lighting model.
fn bayer_dither(px: vec2<f32>) -> f32 {
    var bayer = array<f32, 16>(
        0.0, 8.0, 2.0, 10.0,
        12.0, 4.0, 14.0, 6.0,
        3.0, 11.0, 1.0, 9.0,
        15.0, 7.0, 13.0, 5.0,
    );
    let x = u32(max(px.x, 0.0)) % 4u;
    let y = u32(max(px.y, 0.0)) % 4u;
    let idx = y * 4u + x;
    return (bayer[idx] / 16.0 - 0.5) / 255.0;
}

/// Map tone-mapped linear radiance to the framebuffer's encoding, with the
/// dither applied only when the encoding step is going to quantise.
fn present(linear: vec3<f32>, px: vec2<f32>) -> vec3<f32> {
    let encoded = select(linear, srgb_oetf(linear), u.output.x > 0.5);
    let d = select(0.0, bayer_dither(px), u.output.x > 0.5);
    return clamp(encoded + vec3<f32>(d), vec3<f32>(0.0), vec3<f32>(1.0));
}

/// Converge a ground fragment on the sky the same ray would show.
///
/// A shadow catcher is finite because it is a map, not a planet, but the ground
/// it stands in for has no edge. Its rim therefore carries `coverage < 1` in
/// `surface.y`, and here the shaded ground is mixed toward the background the
/// ray would have hit (`sky_env(view_dir)`, through the same transfer function
/// `fs_sky` uses). At `coverage = 1` this is the identity; at 0 the fragment is
/// exactly the sky. Without it the ground ended on a straight line against the
/// horizon - `cases/swept_wing_render` read as a tabletop floating in fog.
fn dissolve_ground(
    display_col: vec3<f32>,
    coverage: f32,
    is_ground: bool,
    to_eye: vec3<f32>,
    px: vec2<f32>,
) -> vec3<f32> {
    // Only a *ground* fragment dissolves. `surface.y` is 0 on a body, and
    // reading that as `coverage = 0` replaced every model with the sky it was
    // silhouetted against: a wing rendered as its own inverted reflection.
    if !is_ground {
        return display_col;
    }
    // Two drivers, and the larger wins.
    //
    // * the per-vertex coverage, which is exactly 0 on the receiver's rim, so
    //   the geometry is always the guarantee that no edge is drawn;
    // * distance from the eye, because a flat ground's rim is always seen at a
    //   grazing angle, where a world-space band compresses to a line. A 45 %
    //   band measured as a two-pixel transition on `cases/swept_wing_render`.
    //   The depth band spans the same outer part of the receiver in distance,
    //   which is the space the compression happens in.
    let d = length(to_eye);
    let span = max(u.output.w - u.output.z, 1.0e-6);
    let by_distance = clamp((d - u.output.z) / span, 0.0, 1.0);
    let fade = clamp(max(1.0 - coverage, by_distance), 0.0, 1.0);
    if fade <= 0.0 {
        return display_col;
    }
    // `fs_sky` draws `sky_env(ray)` through `present`, so the colour that has to
    // appear at the rim is the same expression, not a matching constant. The ray
    // *leaves* the eye, so it is `-to_eye`: passing the surface-to-eye vector
    // sampled the zenith sky, and every ground plane converged on pale blue
    // overhead light instead of the horizon it meets.
    let horizon = present(sky_env(-to_eye), px);
    return mix(display_col, horizon, fade);
}

/// Rayleigh-ish single-scattering sky for a uniform atmosphere.
///
/// The old version mixed three hand-picked colours by height and added a sun
/// disc. That reads as a gradient, not as a sky: the horizon never brightens
/// toward the sun, the sky does not redden at low sun, and the zenith has a
/// fixed value no matter where the sun is. This evaluates the standard
/// Rayleigh phase function `(3/16pi)(1 + cos^2 theta)` against optical depth
/// along the view ray, with the sun's own path length setting how much blue is
/// scattered out of the direct beam. The two consequences that make a sky look
/// real fall out of the physics rather than being authored:
///
/// * the sky brightens and whitens toward the horizon and around the sun,
/// * with the sun low, `sun_path` is long, the beam is depleted and reddened,
///   and the anti-solar sky takes on the deeper blue.
///
/// It is a single-scatter model with a uniform density profile, so it has no
/// Earth shadow, no ozone layer and no aerosol haze. Those are stated limits,
/// not hidden assumptions.
fn sky_env(r: vec3<f32>) -> vec3<f32> {
    let dir = normalize(r);
    let sun = normalize(u.sun_dir.xyz);
    // Spherical-shell air mass: 1 at the zenith, ~38 at the horizon. The
    // classic 1/(cos + 0.15*cos^0.253) fit is used because it stays finite at
    // the horizon, where a plain 1/cos diverges.
    let mu = clamp(dir.y, -1.0, 1.0);
    let cos_z = max(mu, 0.0);
    let airmass = 1.0 / (cos_z + 0.15 * pow(max(cos_z, 1e-4), 0.2535));
    let sun_mu = clamp(sun.y, 0.0, 1.0);
    let sun_airmass = 1.0 / (sun_mu + 0.15 * pow(max(sun_mu, 1e-4), 0.2535));

    // Rayleigh scattering coefficient per metre at 680/550/440 nm, relative.
    // Blue is scattered out of the beam roughly 5.5x faster than red, which is
    // the whole reason a clear sky is blue and a low sun is orange.
    let beta = vec3<f32>(1.0, 2.1, 5.4);
    // Optical depth along the view and along the sun's path, from the same
    // air mass (uniform density), scaled so the zenith is optically thin.
    let tau_view = beta * (0.085 * airmass);
    let tau_sun = beta * (0.085 * sun_airmass);
    // Transmittance of sunlight reaching the scattering volume, and of the
    // scattered light reaching the eye.
    let sun_trans = exp(-(tau_sun));
    let view_trans = exp(-(tau_view));

    // Rayleigh phase, normalised to 1 at 90 degrees for readability.
    let cos_theta = dot(dir, sun);
    let phase = 1.0 + cos_theta * cos_theta;
    // In-scattered radiance: beta * phase * T_sun * (1 - T_view) / sigma.
    // The 1 - T_view term is the fraction of the ray that scattered at least
    // once, which is what makes the horizon look washed out and the zenith deep.
    let scatter = beta * phase * sun_trans * (vec3<f32>(1.0) - view_trans) / beta;

    // Sky below the horizon blends into a ground bounce. The ground is the
    // average albedo of dry soil and grass (~0.2) lit by the same beam, so it
    // darkens when the sun goes down without a second authored constant.
    let ground_albedo = vec3<f32>(0.22, 0.20, 0.15);
    let ground_lit = ground_albedo * sun_trans * 0.42 + vec3<f32>(0.06, 0.07, 0.09);
    let air_above = scatter * 0.62 + vec3<f32>(0.035, 0.048, 0.075);
    // Below the horizon this is the air **over** the rest of the planet's
    // ground, not a void. The air path to what is down there lengthens as the
    // ray flattens, so it washes out to the horizon air colour and only the
    // ground's own albedo survives well below it. A single constant here (the
    // old `ground`) painted the whole lower hemisphere one flat grey: every
    // picture's background was the same 105,103,98 that the finite terrain
    // simply ended in, and a landscape has no such edge.
    //
    // `downward` is 0 at the horizon and 1 at `mu = -0.55` (about -33 deg),
    // which is steeper than any framed view looks, so the sky above the
    // horizon is unchanged and only the region beyond the terrain is graded.
    let downward = 1.0 - smoothstep(-0.55, 0.0, mu);
    var c = mix(air_above, ground_lit, downward);

    // Mie forward-scatter glow around the sun: a real aureole, not a point.
    // An aerosol phase lobe this broad is what makes a sun look bright in a
    // hazy sky while the disc itself stays out of the way.
    let mie = pow(max(cos_theta, 0.0), 8.0) * 0.12 + pow(max(cos_theta, 0.0), 900.0) * 4.0;

    // --- the cloud deck ---------------------------------------------------
    //
    // The scene states a cloud cover, an advection speed and a spacing, and
    // until now those only darkened the ground: the sky overhead was always
    // clear, so `cases/sun_cloud_render` solved under 0.9 cover and showed a
    // cloudless blue sky. The deck below is the *same field* the shadow is
    // taken from (`cloud_density`), so what is overhead and what is dark on
    // the ground are one object.
    //
    // It is **marched through a slab**, not intersected with a plane. A single
    // intersection cannot express a cloud: the top of a deck is lit and its
    // underside is dark, a grazing view passes through more cloud than a steep
    // one, and a thick cell hides the cells behind it. One sample gave all
    // three the same answer, which is why the deck used to read as a painted
    // ceiling.
    //
    // The heights are named modelling substitutes: a scene carries no cloud
    // base and no depth, so `CLOUD_DECK_HEIGHT_M` is a cumulus base and the
    // thickness comes from `u.cloud_deck.z` (the view's own number).
    let cover = clamp(u.cloud.x, 0.0, 1.0);
    if cover > 0.0 && dir.y > 0.0 {
        let deck_base = max(u.eye_pos.y + CLOUD_DECK_HEIGHT_M, CLOUD_DECK_HEIGHT_M);
        let deck_top = deck_base + max(u.cloud_deck.z, 1.0);
        // The base is above the eye by construction, so `dir.y > 0` is the
        // only way in and the entry distance is the smaller root.
        let t0 = (deck_base - u.eye_pos.y) / max(dir.y, 1.0e-3);
        let t1 = (deck_top - u.eye_pos.y) / max(dir.y, 1.0e-3);
        let span = t1 - t0;
        let steps = max(u.cloud_deck.w, 1.0);
        let ds = span / steps;
        let spacing = cloud_deck_spacing_m();
        // Extinction per metre at unit density: a fully formed cell is opaque
        // after about 100 m of path, which is what makes the underside of a
        // thick deck dark rather than uniformly grey.
        let extinction = 1.0 / 100.0;
        // A direction-based dither, so the step phases do not line up into
        // rings around the eye. Direction rather than screen position keeps it
        // stable as the camera moves, and it costs no extra uniform.
        let dither = fract(sin(dot(dir.xz, vec2<f32>(12.9898, 78.233))) * 43758.5453);
        var trans = 1.0;
        var acc = vec3<f32>(0.0);
        let lit_top = sun_radiance() * sun_trans * 0.92 + air_above * 0.55;
        for (var i = 0u; i < CLOUD_DECK_MAX_STEPS; i = i + 1u) {
            if f32(i) >= steps || trans < 0.02 {
                break;
            }
            let t = t0 + ds * (f32(i) + dither);
            let p = u.eye_pos.xyz + dir * t;
            let d = cloud_density(p.xz, spacing) * cover;
            // The same threshold the shadow uses, so a cell that casts a dark
            // shadow is a cell that is drawn.
            let dens = smoothstep(0.42, 0.88, d);
            if dens > 0.002 {
                // Self-shadow: how much cloud sits between this sample and the
                // sun decides whether it is a lit top or a shaded underside.
                let sun_path = sun_shadow_into_deck(p, sun, spacing, cover);
                let shade = 1.0 - sun_path;
                let col = lit_top * (0.42 + 0.58 * shade);
                let a = 1.0 - exp(-dens * ds * extinction);
                acc += trans * a * col;
                trans *= 1.0 - a;
            }
        }
        // A deck seen at a grazing angle is a kilometre of cloud in a few
        // pixels, which aliases. The fade hands that band back to the clear-sky
        // colour, which is also what haze does to a distant deck.
        let fade = smoothstep(0.010, 0.11, dir.y);
        c = c * (1.0 - (1.0 - trans) * fade) + acc * fade;
        // A cloud in front of the sun has to hide it, or the aureole burns
        // through a solid deck.
        let glow = 1.0 - 0.92 * (1.0 - trans);
        c += sun_radiance() * mie * sun_trans * glow;
        return c;
    }
    c += sun_radiance() * mie * sun_trans;
    return c;
}

/// Fraction of the sunlight a point inside the deck loses on its way to the
/// sun, 0 (it sees the sun) to 1 (an overcast layer above it).
///
/// Two taps along the sun direction, spaced by the deck's own thickness
/// divided by the ray's vertical component, so a low sun looks through more
/// cloud than a high one. Two is a deliberate quality choice: it distinguishes
/// a lit top from a shaded underside, which is the effect the single-plane deck
/// could not draw at all.
fn sun_shadow_into_deck(p: vec3<f32>, sun: vec3<f32>, spacing: f32, cover: f32) -> f32 {
    let up = max(sun.y, 0.08);
    let thick = max(u.cloud_deck.z, 1.0);
    var trans = 1.0;
    for (var i = 1u; i <= 2u; i = i + 1u) {
        let q = p + sun * (thick * f32(i) / (2.0 * up));
        let d = cloud_density(q.xz, spacing) * cover;
        trans = trans * (1.0 - smoothstep(0.42, 0.88, d));
    }
    return 1.0 - trans;
}

fn shadow_pcf(world_pos: vec3<f32>, n: vec3<f32>) -> f32 {
    let lp = u.light_vp * vec4<f32>(world_pos, 1.0);
    if lp.w <= 0.0 { return 1.0; }
    var uv = lp.xy / lp.w;
    uv = uv * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    let depth = lp.z / lp.w;
    if uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || depth < 0.0 || depth > 1.0 {
        return 1.0;
    }
    let bias = clamp(0.004 * (1.0 - dot(n, normalize(u.sun_dir.xyz))), 0.0005, 0.01);
    let texel = 1.0 / 2048.0;
    var lit = 0.0;
    for (var dx = -1; dx <= 1; dx++) {
        for (var dy = -1; dy <= 1; dy++) {
            lit += textureSampleCompare(shadow_map, shadow_sampler, uv + vec2<f32>(f32(dx) * texel, f32(dy) * texel), depth - bias);
        }
    }
    return lit / 9.0;
}

// --- moving cloud shadow -------------------------------------------------
//
// The same pattern as `Lighting::cloud_shadow` on the Rust side, which carries
// the tests: a plane wave of wavelength `u.cloud.z` whose phase travels at the
// wind field's own advection speed, scaled by cover and divided by its own mean
// so cloud changes *where* the light lands and not how much there is.
//
// It is evaluated here, per fragment, rather than once at the model centre. The
// old code folded a single centre sample into the sun intensity uniform, so an
// overcast sky dimmed the whole picture evenly and the ground never showed a
// shadow. Clouds are modelled as an infinite sheet overhead rather than as
// discrete masses, so this is a light field, not a projected cloud: projecting
// one would need a cloud height and a sun-elevation displacement the scene does
// not carry.
/// Smallest cloud spacing a deck may be built from, as a fraction of its own
/// height.
///
/// A scene states `cloud_wavelength_m` as a spacing on the **ground** - how far
/// apart the shadow crests are - and that number is right for the ground: a
/// 10 m wing at 40 m flies under a pattern of tens of metres. It is the wrong
/// number for a deck seen at 3 km. Sampling value noise at a 40 m spacing from
/// 3 km gives cells a few pixels wide, billions of lattice points away, and the
/// field averages to a flat grey: measured on `cases/sun_cloud_render` (40 m
/// spacing, 0.7 cover) the first deck drew a uniform haze and no cloud at all.
///
/// A real fair-weather cumulus is a few hundred metres across at a kilometre,
/// so the deck's spacing has a named minimum of this fraction of its height.
/// The shadow is taken at that same spacing, because the shadow and the deck
/// are one object - the alternative was a ground pattern finer than the cloud
/// that casts it, which is a lie visible in one picture.
const CLOUD_DECK_CELL_MIN_FRAC: f32 = 0.18;

/// Cloud-base height used to draw the deck, metres above the eye.
///
/// A stated modelling substitute, not a measurement: a scene states a cover, a
/// speed and a spacing, and no cloud base, so the deck has to be placed
/// somewhere. 1200 m is a fair-weather cumulus base. It is deliberately **not**
/// derived from `u.cloud.z` (the shadow pattern's spacing): drawing the deck at
/// the pattern's own wavelength would put clouds a few body-lengths overhead,
/// and a spacing on the ground is not a height.
const CLOUD_DECK_HEIGHT_M: f32 = 1200.0;

/// The raymarch loop's compile-time bound.
///
/// WGSL needs a constant bound for the loop; the *runtime* count arrives as
/// `u.cloud_deck.w` and the loop breaks when it reaches it. This number must be
/// at least that one, and `viewport`'s `CLOUD_DECK_STEPS` is the authority: the
/// gate `the_deck_raymarch_bound_matches_the_step_count_it_is_sent` fails if
/// they drift apart, because a bound below the sent count would silently march
/// fewer samples than the rest of the code believes.
const CLOUD_DECK_MAX_STEPS: u32 = 16u;

fn cloud_shadow_at(p: vec3<f32>) -> f32 {
    let cover = clamp(u.cloud.x, 0.0, 1.0);
    if cover <= 0.0 {
        return 1.0;
    }
    let raw = 1.0 - cover * cloud_density(p.xz, u.cloud.z);
    return raw / (1.0 - 0.5 * cover);
}

/// Cloud density at a ground-plane position, 0 = clear sky, 1 = thick cloud.
///
/// **One field for both uses.** The shadow a cloud casts and the cloud that
/// casts it are the same object, so the ground shading and the deck drawn in
/// `sky_env` evaluate this one function. They used to be unrelated: the shadow
/// was a travelling sine and there was no deck at all, so a case stating 0.9
/// cloud cover (cases/sun_cloud_render) was solved under a broken sky and
/// pictured under a clear one.
///
/// The travelling sine is the deck's fundamental mode - the front that moves
/// across the ground at `u.cloud.y` m/s with `u.cloud.z` m between crests - and
/// the fbm detail breaks it into cloud-shaped cells. The mix keeps the mean at
/// about 0.5, which is what `cloud_shadow_at` divides by `(1 - 0.5*cover)`, so
/// the average illumination of the ground is unchanged by the detail.
///
/// The noise is sampled in wavelength units, so the deck's structure is a
/// physical size: it does not get finer as the camera moves, and a 400 m scene
/// and a 40 m one show cloud cells of their own scale.
/// The deck's own cell spacing: the scene's pattern spacing, floored to a
/// fraction of the deck's height.
///
/// Only the **deck** uses this. The ground's transmittance keeps the scene's
/// stated `cloud_wavelength_m` exactly, because that is the number the case
/// chose for its own ground and overriding it would make a stated parameter
/// stop mattering. The deck needs the floor for a different reason: a 40 m cell
/// seen at 1.2 km is a few pixels wide and ten thousand noise cells away, so it
/// aliases into flat grey. Measured on `cases/sun_cloud_render` (40 m spacing,
/// 0.7 cover): the deck drew no cloud at all until the floor was applied.
fn cloud_deck_spacing_m() -> f32 {
    return max(u.cloud.z, CLOUD_DECK_CELL_MIN_FRAC * CLOUD_DECK_HEIGHT_M);
}

/// `spacing_m` is the distance between pattern crests. The ground passes the
/// scene's own number; the deck passes `cloud_deck_spacing_m()`.
fn cloud_density(ground_xz: vec2<f32>, spacing_m: f32) -> f32 {
    let k = 6.28318530718 / max(spacing_m, 1.0);
    let omega = k * u.cloud.y;
    // The pattern travels along the bearing the scene's wind gives it. The
    // projection is onto a **unit** vector, so `u.cloud.z` is the actual
    // distance between crests on the ground: the old form used the
    // unnormalised diagonal `(1, 0.5)` of length 1.118, so the delivered
    // spacing was 1.118 wavelengths and the shadow never followed the wind.
    let bearing = u.cloud_deck.xy;
    let along = dot(ground_xz, bearing);
    let across = dot(ground_xz, vec2<f32>(-bearing.y, bearing.x));
    let phase = k * along - omega * u.cloud.w;
    let base = 0.5 + 0.5 * sin(phase);
    // 1.4 cells per wavelength, so the detail reads as structure inside the
    // front rather than as a second, unrelated pattern.
    let detail = fbm(vec3<f32>(along * k * 1.4, across * k * 1.4, 0.0));
    // Noise-dominant, so the field is cloud-shaped rather than a plane wave.
    // A pure travelling sine projects in perspective as a set of parallel
    // streaks across the sky - measured on the first deck, which read as a
    // corrugated roof. The sine stays in the mix as the front that carries the
    // cells along.
    return clamp(0.75 * detail + 0.40 * base - 0.10, 0.0, 1.0);
}

@fragment
fn fs_mesh(in: MeshOut) -> @location(0) vec4<f32> {
    if u.flags.z > 0.5 && in.world_pos.z > u.flags.w {
        discard;
    }
    var n = normalize(in.normal);
    if u.flags.y > 0.5 {
        let dpdx_p = dpdx(in.world_pos);
        let dpdy_p = dpdy(in.world_pos);
        let fn_vec = cross(dpdx_p, dpdy_p);
        if length(fn_vec) > 1e-6 {
            n = normalize(fn_vec);
        }
    }
    let albedo0 = in.color.rgb;
    let alpha = in.color.a;
    // Data surfaces (Cp, von Mises, temperature) must show the field colour
    // unmodified. Procedural wear, dirt, the GGX specular lobe and the Reinhard
    // curve all distort a contour: a +/-15% noise term and a white highlight
    // turn a measured field into decoration. Only a neutral light-to-shade
    // multiplier is applied, so the surface still reads as a 3D shape while the
    // hue is exactly the colour the bar maps to.
    if in.pbr.w > 0.5 {
        let key = normalize(u.sun_dir.xyz);
        let nl = max(dot(n, key), 0.0);
        // The same moving cloud field the BRDF path uses, so a contour on the
        // ground is lit by the sky it is actually under. It is still only a
        // brightness multiplier: the hue is exactly the bar's colour.
        let shade = clamp(0.55 + 0.45 * nl * cloud_shadow_at(in.world_pos), 0.0, 1.0);
        // Deliberately *not* run through `present`: a field colour arrives from
        // the Rust side already in display space (a colormap sample), and this
        // branch only scales its brightness. Encoding it again would brighten
        // every contour and break the match between the surface and its legend.
        return vec4<f32>(clamp(albedo0 * shade, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
    }
    if u.pbr_mode.x < 0.5 {
        // Legacy Lambert path (colormap / slice modes keep their data look).
        let key_dir = normalize(u.sun_dir.xyz);
        let fill_dir = normalize(vec3<f32>(-0.5, -0.3, 0.7));
        let view_dir = normalize(u.eye_pos.xyz - in.world_pos);
        let diff_key = max(dot(n, key_dir), 0.0);
        let diff_fill = max(abs(dot(n, fill_dir)), 0.0);
        let half_vec = normalize(key_dir + view_dir);
        let spec = pow(max(dot(n, half_vec), 0.0), 28.0) * 0.22;
        let shade = 0.28 + 0.58 * diff_key + 0.16 * diff_fill;
        let rgb = clamp(albedo0 * shade + vec3<f32>(spec), vec3<f32>(0.0), vec3<f32>(1.0));
        let dissolve =
            dissolve_ground(rgb, in.surface.y, in.surface.x > 0.5, view_dir, in.clip_pos.xy);
        return vec4<f32>(dissolve, alpha);
    }
    let metallic = clamp(in.pbr.x, 0.0, 1.0);
    let roughness = clamp(in.pbr.y, 0.04, 1.0);
    let dirt = clamp(in.pbr.z, 0.0, 1.0);
    // Frequencies come from the body's own extent (see `texel_frequencies` on
    // the Rust side), not from a fixed cycles-per-metre literal. A hardcoded
    // 6.0 made the material a different substance on every model: 60 cells
    // across a 10 m wing, 6 across a 1 m chord, and 0.12 across a 20 mm
    // bracket, which is why small parts read as one flat patch of colour.
    //
    // The ground takes the scene's density instead of the body's: in a case
    // with a 240 m terrain and a 6 m wing the two sizes differ by 40x, so one
    // number cannot serve both. `in.surface.x` selects which set applies.
    let is_env = in.surface.x > 0.5;
    let coarse_freq = select(u.tex.x, u.tex.w, is_env);
    let fine_freq = select(u.tex.y, u.output.y, is_env);
    let wear = triplanar(in.world_pos, n, coarse_freq);
    let grit = triplanar(in.world_pos, n, fine_freq);
    var albedo = albedo0 * (0.82 + 0.30 * wear);
    albedo = mix(albedo, vec3<f32>(0.30, 0.26, 0.20), dirt * smoothstep(0.45, 0.85, grit));
    let rough = clamp(roughness + (grit - 0.5) * 0.35 * dirt, 0.04, 1.0);
    // Surface relief: the wear field perturbs the normal so the pattern is lit
    // rather than only tinted. Two octaves at different strengths give a coarse
    // panel ripple plus a fine grain; the strength scales with how rough the
    // material is, because a mirror has to stay smooth.
    var nb = perturb_normal(n, in.world_pos, coarse_freq, 0.06 * rough);
    nb = perturb_normal(nb, in.world_pos, fine_freq, 0.025 * rough * (0.4 + dirt));
    let sun_dir = normalize(u.sun_dir.xyz);
    let view_dir = normalize(u.eye_pos.xyz - in.world_pos);
    let half_vec = normalize(sun_dir + view_dir);
    let nl = max(dot(nb, sun_dir), 0.0);
    let nv = max(dot(nb, view_dir), 1e-4);
    let nh = max(dot(nb, half_vec), 0.0);
    let hv = max(dot(half_vec, view_dir), 0.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let fres = fresnel_schlick(hv, f0);
    let d_ggx = ggx_d(nh, rough);
    let g_smith = geom_smith(nl, nv, rough);
    let denom = max(4.0 * nl * nv, 1e-4);
    let spec_brdf = d_ggx * g_smith * fres / denom;
    let kd = (vec3<f32>(1.0) - fres) * (1.0 - metallic);
    let shadow = mix(1.0, shadow_pcf(in.world_pos, n), u.pbr_mode.w);
    let sun_col = sun_radiance() * u.pbr_mode.y * cloud_shadow_at(in.world_pos);
    var col = (kd * albedo / 3.14159265 + spec_brdf) * sun_col * nl * shadow;
    // Environment: the same analytic sky the reflection sees, plus a hemisphere
    // term built from that sky's own zenith and horizon colours, so the ambient
    // responds to the sun's height instead of being a fixed pair of constants.
    let refl = reflect(-view_dir, nb);
    let env = sky_env(refl);
    let env_spec = env * fres * u.pbr_mode.z * (1.0 - rough * 0.72);
    let sky_up = sky_env(vec3<f32>(0.0, 1.0, 0.0));
    let sky_side = sky_env(vec3<f32>(1.0, 0.0, 0.0));
    let sky_down = sky_env(vec3<f32>(0.0, -1.0, 0.0));
    let hemi = mix(sky_down, mix(sky_side, sky_up, clamp(nb.y * 0.5 + 0.5, 0.0, 1.0)), 0.5);
    let env_diff = hemi * albedo * (1.0 - metallic) * u.pbr_mode.z;
    col += env_spec + env_diff * 0.55;
    col = col / (col + vec3<f32>(0.85));
    // `col` is now display-referred but still *linear*: it must go through the
    // target's transfer function before it is stored. See `srgb_oetf`.
    let shaded = present(col, in.clip_pos.xy);
    // The finite ground receiver dissolves into the horizon. A body always has
    // `surface.y = 0` except the ground lattice, so this is the identity for
    // every modelled surface.
    let dissolve = dissolve_ground(shaded, in.surface.y, is_env, view_dir, in.clip_pos.xy);
    return vec4<f32>(dissolve, alpha);
}

struct RibbonIn {
    @location(0) pos: vec3<f32>,
    @location(1) tangent: vec3<f32>,
    @location(2) side: f32,
    @location(3) color: vec4<f32>,
};

struct RibbonOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) world_pos: vec3<f32>,
};

@vertex
fn vs_ribbon(in: RibbonIn) -> RibbonOut {
    var out: RibbonOut;
    let to_eye = normalize(u.eye_pos.xyz - in.pos);
    let raw_perp = cross(in.tangent, to_eye);
    let perp = select(vec3<f32>(0.0, 1.0, 0.0), normalize(raw_perp), length(raw_perp) > 1e-6);
    let world_pos = in.pos + perp * (in.side * u.flags.x);
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.color = in.color;
    out.world_pos = world_pos;
    return out;
}

@fragment
fn fs_ribbon(in: RibbonOut) -> @location(0) vec4<f32> {
    if u.flags.z > 0.5 && in.world_pos.z > u.flags.w {
        discard;
    }
    return in.color;
}

// --- sky background -------------------------------------------------------
//
// The sky was computed by `sky_env` for reflections and for the ambient
// hemisphere, but the picture itself sat on a flat dark clear colour, so a model
// floated in a grey box while its own reflections showed a blue sky and a sun.
// This draws `sky_env` as the background: one full-screen triangle, no depth
// write, depth test `Always`, so it fills every pixel the geometry leaves.

struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
    // (-1,-1), (3,-1), (-1,3): one triangle that covers the viewport.
    var pts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: SkyOut;
    let p = pts[vid];
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    // Unproject the far plane and take the direction away from the eye. Using
    // the uploaded inverse means the background is the exact inverse of the
    // projection the geometry used: zoom, dolly and orbit all keep the horizon
    // in step with the ground plane instead of drifting off it.
    let far = u.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let delta = far.xyz / far.w - u.eye_pos.xyz;
    let ray = select(vec3<f32>(0.0, 1.0, 0.0), normalize(delta), length(delta) > 1e-9);
    // `sky_env` is linear, like every other shading result, so it goes through
    // the same transfer function and dither as the geometry.
    return vec4<f32>(present(sky_env(ray), in.clip_pos.xy), 1.0);
}

@group(1) @binding(0)
var blit_tex: texture_2d<f32>;
@group(1) @binding(1)
var blit_samp: sampler;

struct BlitOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blit(@builtin(vertex_index) vid: u32) -> BlitOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: BlitOut;
    out.clip_pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

@fragment
fn fs_blit(in: BlitOut) -> @location(0) vec4<f32> {
    return textureSample(blit_tex, blit_samp, in.uv);
}

// Depth-only pass for the shadow map.
@vertex
fn vs_shadow(in: MeshIn) -> @builtin(position) vec4<f32> {
    return u.light_vp * vec4<f32>(in.pos, 1.0);
}
