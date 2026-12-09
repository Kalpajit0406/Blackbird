struct Uniforms {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    flags: vec4<f32>, // x = ribbon_half_width, y = flat_shading (0 or 1)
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
};

@vertex
fn vs_mesh(in: MeshIn) -> MeshOut {
    var out: MeshOut;
    out.clip_pos = u.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    out.normal = normalize(in.normal);
    return out;
}

@fragment
fn fs_mesh(in: MeshOut) -> @location(0) vec4<f32> {
    let light_dir = normalize(vec3<f32>(0.4, 0.85, 0.35));
    let diff = max(abs(dot(normalize(in.normal), light_dir)), 0.25);
    let shade = 0.35 + 0.65 * diff;
    return vec4<f32>(in.color.rgb * shade, in.color.a);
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
};

@vertex
fn vs_ribbon(in: RibbonIn) -> RibbonOut {
    var out: RibbonOut;
    let to_eye = normalize(u.eye_pos.xyz - in.pos);
    let perp = normalize(cross(in.tangent, to_eye));
    let world_pos = in.pos + perp * (in.side * u.flags.x);
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_ribbon(in: RibbonOut) -> @location(0) vec4<f32> {
    return in.color;
}
