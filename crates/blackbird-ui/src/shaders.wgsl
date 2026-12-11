struct Uniforms {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    flags: vec4<f32>, // x = ribbon_half_width, y = flat_shading (0/1), z = clip_enabled (0/1), w = clip_z
    sun_dir: vec4<f32>,
    light_vp: mat4x4<f32>,
    pbr_mode: vec4<f32>, // x = pbr on (0/1), y = sun intensity, z = env intensity, w = shadow strength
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
    @location(3) uv: vec2<f32>,
    @location(4) pbr: vec4<f32>,
};

struct MeshOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) pbr: vec4<f32>,
};

@vertex
fn vs_mesh(in: MeshIn) -> MeshOut {
    var out: MeshOut;
    out.clip_pos = u.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    out.normal = normalize(in.normal);
    out.world_pos = in.pos;
    out.uv = in.uv;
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

fn geom_smith(nh: f32, nv: f32, rough: f32) -> f32 {
    let k = rough * rough * 0.5;
    let gv = nv / max(nv * (1.0 - k) + k, 1e-6);
    let gh = nh / max(nh * (1.0 - k) + k, 1e-6);
    return gv * gh;
}

fn fresnel_schlick(cos_t: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = pow(1.0 - clamp(cos_t, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * m;
}

fn sky_env(r: vec3<f32>) -> vec3<f32> {
    let t = clamp(r.y * 0.5 + 0.5, 0.0, 1.0);
    let horizon = vec3<f32>(0.72, 0.78, 0.86);
    let zenith = vec3<f32>(0.18, 0.38, 0.72);
    let ground = vec3<f32>(0.32, 0.30, 0.26);
    var c = mix(horizon, zenith, pow(t, 1.4));
    c = mix(ground, c, smoothstep(0.42, 0.55, t));
    let sun_amt = pow(max(dot(r, normalize(u.sun_dir.xyz)), 0.0), 350.0);
    c += vec3<f32>(1.0, 0.92, 0.78) * sun_amt * 6.0;
    return c;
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
        let shade = 0.55 + 0.45 * nl;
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
        return vec4<f32>(rgb, alpha);
    }
    let metallic = clamp(in.pbr.x, 0.0, 1.0);
    let roughness = clamp(in.pbr.y, 0.04, 1.0);
    let dirt = clamp(in.pbr.z, 0.0, 1.0);
    let wear = triplanar(in.world_pos, n, 6.0);
    let grit = triplanar(in.world_pos, n, 42.0);
    var albedo = albedo0 * (0.82 + 0.30 * wear);
    albedo = mix(albedo, vec3<f32>(0.30, 0.26, 0.20), dirt * smoothstep(0.45, 0.85, grit));
    let rough = clamp(roughness + (grit - 0.5) * 0.35 * dirt, 0.04, 1.0);
    let sun_dir = normalize(u.sun_dir.xyz);
    let view_dir = normalize(u.eye_pos.xyz - in.world_pos);
    let half_vec = normalize(sun_dir + view_dir);
    let nl = max(dot(n, sun_dir), 0.0);
    let nv = max(dot(n, view_dir), 0.0);
    let nh = max(dot(n, half_vec), 0.0);
    let hv = max(dot(half_vec, view_dir), 0.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let fres = fresnel_schlick(hv, f0);
    let d_ggx = ggx_d(nh, rough);
    let g_smith = geom_smith(nv, nh, rough);
    let denom = max(4.0 * nl * nv, 1e-4);
    let spec_brdf = d_ggx * g_smith * fres / denom;
    let kd = (vec3<f32>(1.0) - fres) * (1.0 - metallic);
    let shadow = mix(1.0, shadow_pcf(in.world_pos, n), u.pbr_mode.w);
    let sun_col = vec3<f32>(1.0, 0.95, 0.86) * u.pbr_mode.y;
    var col = (kd * albedo / 3.14159265 + spec_brdf) * sun_col * nl * shadow;
    // Environment: hemisphere sky + mirror-direction reflection (analytic PMREM substitute).
    let refl = reflect(-view_dir, n);
    let env = sky_env(refl);
    let env_spec = env * fres * u.pbr_mode.z * (1.0 - rough * 0.72);
    let hemi = mix(vec3<f32>(0.30, 0.28, 0.25), vec3<f32>(0.55, 0.65, 0.85), n.y * 0.5 + 0.5);
    let env_diff = hemi * albedo * (1.0 - metallic) * u.pbr_mode.z;
    col += env_spec + env_diff * 0.55;
    col = col / (col + vec3<f32>(0.85));
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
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
