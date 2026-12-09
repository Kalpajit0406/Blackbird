struct Uniforms {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    flags: vec4<f32>, // x = ribbon_half_width, y = flat_shading (0/1), z = clip_enabled (0/1), w = clip_z
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

struct MeshIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct MeshOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
};

@vertex
fn vs_mesh(in: MeshIn) -> MeshOut {
    var out: MeshOut;
    out.clip_pos = u.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    out.normal = normalize(in.normal);
    out.world_pos = in.pos;
    return out;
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
    let key_dir = normalize(vec3<f32>(0.45, 0.85, 0.35));
    let fill_dir = normalize(vec3<f32>(-0.5, -0.3, 0.7));
    let view_dir = normalize(u.eye_pos.xyz - in.world_pos);
    let diff_key = max(abs(dot(n, key_dir)), 0.0);
    let diff_fill = max(abs(dot(n, fill_dir)), 0.0);
    let half_vec = normalize(key_dir + view_dir);
    let spec = pow(max(abs(dot(n, half_vec)), 0.0), 28.0) * 0.22;
    let shade = 0.28 + 0.58 * diff_key + 0.16 * diff_fill;
    let rgb = clamp(in.color.rgb * shade + vec3<f32>(spec), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb, in.color.a);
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
