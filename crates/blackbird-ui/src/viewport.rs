//! `egui_wgpu::Callback` 3D viewport renderer sharing `eframe`'s single wgpu device/queue/surface,
//! using an offscreen 4x MSAA + `Depth24Plus` render target resolved to a 1x blit texture.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use egui_wgpu::wgpu;
use egui_wgpu::wgpu::util::DeviceExt;
use glam::Mat4;

use crate::camera::OrbitCamera;
use crate::mesh_field::{DisplaySnapshot, MeshVertex, RibbonVertex};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    eye_pos: [f32; 4],
    flags: [f32; 4], // x = ribbon_half_width, y = flat_shading, z = clip_enabled, w = clip_z
    sun_dir: [f32; 4],
    light_vp: [[f32; 4]; 4],
    pbr_mode: [f32; 4], // x = pbr on, y = sun intensity, z = env intensity, w = shadow strength
    output: [f32; 4],   // x = sRGB OETF flag, y = env fine frequency,
                        // z = horizon dissolve near distance (m), w = far distance (m)
    tex: [f32; 4],      // x = model coarse freq, y = model fine freq, z = model extent, w = env coarse freq
    cloud: [f32; 4],    // x = cover, y = advection m/s, z = wavelength m, w = time s
    /// x, y = the unit bearing the pattern travels toward; z = deck
    /// thickness m; w = raymarch step count.
    cloud_deck: [f32; 4],
    /// Inverse of `view_proj`, for the sky background's unprojection.
    inv_view_proj: [[f32; 4]; 4],
}

/// Whether the render target applies the sRGB transfer function itself.
///
/// egui's `preferred_framebuffer_format` returns a plain `Rgba8Unorm` or
/// `Bgra8Unorm` (it warns when it finds an `*Srgb` one), and the offscreen
/// textures here inherit that format. A `*UnormSrgb` target is encoded by the
/// hardware on write and a plain `*Unorm` target is not, so the shader has to
/// know which one it is writing into or it will either double-encode or not
/// encode at all. `TextureFormat::is_srgb` is not public in `wgpu-types` 31, so
/// the common surface formats are matched explicitly; anything else is treated
/// as un-encoded, which is what egui asks for.
fn target_is_srgb(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
    )
}

/// The `tex` uniform: model coarse frequency, model fine frequency, the model
/// extent (so a test can recover the value that set it), and the environment's
/// own coarse frequency. The environment's fine frequency rides in
/// `output.y` — the two vec4s are the free uniform slots.
fn tex_uniform(extent_m: f32, env_extent_m: f32) -> [f32; 4] {
    let (coarse, fine) = texel_frequencies(extent_m);
    [
        coarse,
        fine,
        extent_m,
        env_texel_frequencies(env_extent_m),
    ]
}

/// How many coarse noise cells span the environment (the ground quad or the
/// terrain). Far fewer than a body's [`TEX_CELLS_COARSE`]: ground is read at
/// hill scale, not at panel scale.
const ENV_CELLS_COARSE: f32 = 36.0;

/// Presentation bounds on the environment cell size, metres. Below ~5 cm a
/// ground cell is sub-pixel at any whole-scene view and shimmers; above ~8 m a
/// single field of grass is a flat polygon.
const ENV_CELL_MIN_M: f32 = 0.05;
const ENV_CELL_MAX_M: f32 = 8.0;

/// Coarse ground-noise frequency in cycles per metre, for an environment
/// spanning `extent_m`.
///
/// The body and the ground cannot share one frequency: a case with a 6 m wing
/// and a 240 m terrain differs by 40x, so the body's density gives the terrain
/// 1400 cells (aliased mush) and the terrain's gives the wing 4 (a flat patch).
/// Each gets its own cell count across its own extent instead.
fn env_texel_frequencies(extent_m: f32) -> f32 {
    let extent = if extent_m.is_finite() && extent_m > 0.0 {
        extent_m
    } else {
        ENV_CELL_MIN_M
    };
    let cell = (extent / ENV_CELLS_COARSE).clamp(ENV_CELL_MIN_M, ENV_CELL_MAX_M);
    1.0 / cell
}

/// The environment's fine frequency for the `output.y` slot, keeping the same
/// octave separation the body texture uses.
fn env_fine_frequency(env_extent_m: f32) -> f32 {
    env_texel_frequencies(env_extent_m) * TEX_FINE_RATIO
}

/// The `output.x` uniform value for a target format.
fn srgb_encode_flag(format: wgpu::TextureFormat) -> f32 {
    if target_is_srgb(format) {
        0.0
    } else {
        1.0
    }
}

const SHADOW_RES: u32 = 2048;

/// How many coarse noise cells span the model's largest dimension.
///
/// The surface pattern used to be evaluated at a fixed frequency in cycles per
/// metre (`triplanar(p, n, 6.0)`), which makes the material a different-looking
/// substance on every body: a 10 m wing got 60 mottling cells across it, a 1 m
/// chord got 6, a 20 mm bracket got 0.12 cells (so it read as one flat patch of
/// colour), and a 200 m terrain got 1200 (so it read as noise mush with visible
/// pixel aliasing). Texel density should follow the body, the way a real paint
/// film has the same orange-peel scale relative to the part it is on, not
/// relative to the world origin.
const TEX_CELLS_COARSE: f32 = 14.0;

/// Ratio of fine to coarse frequency. 0.167 m and 0.024 m in the old fixed
/// scheme is a factor of 7, and that separation is what makes two octaves read
/// as panel ripple plus grain rather than as one band.
const TEX_FINE_RATIO: f32 = 7.0;

/// Bounds on the coarse cell size in metres.
///
/// Below ~2 mm a cell is smaller than a pixel at any usable camera distance, so
/// it aliases into sparkle rather than texture. Above ~1.5 m the feature is
/// larger than a whole small part and stops reading as surface at all. Both are
/// *presentation* bounds and are stated here so a 1 mm micro-part and a 400 m
/// terrain case are clamped for a named reason instead of silently.
const TEX_CELL_MIN_M: f32 = 0.002;
const TEX_CELL_MAX_M: f32 = 1.5;

/// Noise frequencies `(coarse, fine)` in cycles per metre for a body spanning
/// `extent_m`. Derived, not guessed: the coarse octave always has
/// [`TEX_CELLS_COARSE`] cells across the body.
fn texel_frequencies(extent_m: f32) -> (f32, f32) {
    let extent = if extent_m.is_finite() && extent_m > 0.0 {
        extent_m
    } else {
        TEX_CELL_MIN_M
    };
    let cell = (extent / TEX_CELLS_COARSE).clamp(TEX_CELL_MIN_M, TEX_CELL_MAX_M);
    let coarse = 1.0 / cell;
    (coarse, coarse * TEX_FINE_RATIO)
}

/// Screen-space-ish ribbon half width in world units for a model spanning
/// `extent_m`. A fixed world width makes the wireframe invisible on a 10 m
/// wing and fat on a 20 mm part, so it tracks the model size with clamps.
fn ribbon_half_width(extent_m: f32) -> f32 {
    (extent_m * 0.0025).clamp(0.0012, 0.02)
}

fn sun_view_proj(bbox_min: glam::Vec3, bbox_max: glam::Vec3, dir: glam::Vec3) -> glam::Mat4 {
    let dir = dir.normalize_or(glam::Vec3::Y);
    let centre = (bbox_min + bbox_max) * 0.5;
    let radius = ((bbox_max - bbox_min).length() * 0.5).max(1.0e-3);
    let camera_dist = radius * 3.0;
    let light_eye = centre + dir * camera_dist;
    let f = (centre - light_eye).normalize_or_zero();
    // A light straight overhead has no usable cross product with up; pick a
    // horizontal reference so the basis stays orthonormal instead of collapsing
    // to zero and blacking out the shadow map.
    let up = if f.y.abs() > 0.999 {
        glam::Vec3::Z
    } else {
        glam::Vec3::Y
    };
    let s = f.cross(up).normalize_or(glam::Vec3::X);
    let u = s.cross(f).normalize_or(glam::Vec3::Z);

    // Fit the eight bounding-box corners in light space instead of using one
    // scalar for every axis. The old `extent` box was a guess: too small cut a
    // long wing's shadow off, too large wasted the depth range and let the
    // 2048 px map alias.
    let mut lo = glam::Vec3::splat(f32::INFINITY);
    let mut hi = glam::Vec3::splat(f32::NEG_INFINITY);
    for i in 0..8 {
        let c = glam::Vec3::new(
            if i & 1 == 0 { bbox_min.x } else { bbox_max.x },
            if i & 2 == 0 { bbox_min.y } else { bbox_max.y },
            if i & 4 == 0 { bbox_min.z } else { bbox_max.z },
        ) - centre;
        let p = glam::Vec3::new(c.dot(s), c.dot(u), c.dot(f));
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let margin = radius * 0.06 + 1.0e-3;
    let (l, r) = (lo.x - margin, hi.x + margin);
    let (b, t) = (lo.y - margin, hi.y + margin);
    // The light camera sits `camera_dist` behind the centre, so a caster's
    // view depth is `camera_dist + c.dot(f)`. A fixed 0.05 m near plane
    // therefore clipped the model itself on any part smaller than a few
    // centimetres and the shadow silently vanished. Depth is linear in an
    // orthographic projection, so a zero near plane costs no precision: the
    // far plane is fitted to the casters instead.
    let far = (camera_dist + hi.z + margin).max(1.0e-3);

    let view = glam::Mat4::from_cols(
        glam::Vec4::new(s.x, u.x, -f.x, 0.0),
        glam::Vec4::new(s.y, u.y, -f.y, 0.0),
        glam::Vec4::new(s.z, u.z, -f.z, 0.0),
        glam::Vec4::new(-s.dot(light_eye), -u.dot(light_eye), f.dot(light_eye), 1.0),
    );
    // Orthographic light projection with the wgpu depth convention
    // z_ndc in [0, 1]: a right-handed view looks down -Z, so the depth scale
    // is negative (z_view = -near maps to 0, z_view = -far maps to 1).
    let proj = glam::Mat4::from_cols(
        glam::Vec4::new(2.0 / (r - l), 0.0, 0.0, 0.0),
        glam::Vec4::new(0.0, 2.0 / (t - b), 0.0, 0.0),
        glam::Vec4::new(0.0, 0.0, -1.0 / far, 0.0),
        glam::Vec4::new(-(r + l) / (r - l), -(t + b) / (t - b), 0.0, 1.0),
    );
    proj * view
}

struct OffscreenTargets {
    width: u32,
    height: u32,
    msaa_color_view: wgpu::TextureView,
    resolved_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    blit_bg: wgpu::BindGroup,
}

pub struct ViewportRenderResources {
    target_format: wgpu::TextureFormat,
    sky_pipeline: wgpu::RenderPipeline,
    mesh_pipeline: wgpu::RenderPipeline,
    ribbon_pipeline: wgpu::RenderPipeline,
    slice_pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    blit_samp: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    shadow_pipeline: wgpu::RenderPipeline,
    shadow_view: wgpu::TextureView,
    uniform_only_bg: wgpu::BindGroup,
    offscreen: Option<OffscreenTargets>,
    uploaded_version: u64,
    mesh_vbuf: Option<wgpu::Buffer>,
    mesh_ibuf: Option<wgpu::Buffer>,
    mesh_icount: u32,
    wire_vbuf: Option<wgpu::Buffer>,
    wire_vcount: u32,
    grid_vbuf: Option<wgpu::Buffer>,
    grid_vcount: u32,
    stream_vbuf: Option<wgpu::Buffer>,
    stream_vcount: u32,
    slice_vbuf: Option<wgpu::Buffer>,
    slice_ibuf: Option<wgpu::Buffer>,
    slice_icount: u32,
}

impl ViewportRenderResources {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blackbird_ui_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });

        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("blackbird_shadow_map"),
            size: wgpu::Extent3d { width: SHADOW_RES, height: SHADOW_RES, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("blackbird_shadow_sampler"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blackbird_ui_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blackbird_ui_blit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let blit_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("blackbird_ui_blit_samp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("blackbird_ui_uniforms"),
            contents: bytemuck::bytes_of(&Uniforms {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                eye_pos: [0.0, 0.0, 3.0, 1.0],
                flags: [0.006, 0.0, 0.0, 0.0],
                sun_dir: Lighting::default().uniform_sun_dir(),
                light_vp: Mat4::IDENTITY.to_cols_array_2d(),
                pbr_mode: Lighting::default().uniform_pbr_mode(),
                output: [srgb_encode_flag(target_format), 0.0, 0.0, 0.0],
                tex: tex_uniform(1.0, 1.0),
                cloud: Lighting::default().uniform_cloud(),
                cloud_deck: Lighting::default().uniform_cloud_deck(),
                inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blackbird_ui_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&shadow_sampler) },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blackbird_ui_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let blit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blackbird_ui_blit_pl"),
            bind_group_layouts: &[Some(&bgl), Some(&blit_bgl)],
            immediate_size: 0,
        });

        let mesh_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<MeshVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 24, shader_location: 2 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 40, shader_location: 3 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 48, shader_location: 4 },
            ],
        };

        let ribbon_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<RibbonVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 24, shader_location: 2 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 28, shader_location: 3 },
            ],
        };

        let msaa_state = wgpu::MultisampleState {
            count: 4,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };

        let depth_rw = Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth24Plus,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        let depth_ro = Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth24Plus,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        // The sky background: a full-screen triangle drawn first. It writes no
        // depth (`Always` + `depth_write_enabled: false`), so it fills whatever
        // the geometry later leaves empty without occluding anything.
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blackbird_sky_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sky"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth24Plus,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: msaa_state,
            multiview_mask: None,
            cache: None,
        });

        let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blackbird_mesh_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                buffers: &[Some(mesh_layout.clone())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth_rw,
            multisample: msaa_state,
            multiview_mask: None,
            cache: None,
        });

        let slice_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blackbird_slice_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                buffers: &[Some(mesh_layout.clone())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth_ro.clone(),
            multisample: msaa_state,
            multiview_mask: None,
            cache: None,
        });

        let ribbon_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blackbird_ribbon_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_ribbon"),
                buffers: &[Some(ribbon_layout)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_ribbon"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth_ro,
            multisample: msaa_state,
            multiview_mask: None,
            cache: None,
        });

        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blackbird_blit_pipeline"),
            layout: Some(&blit_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_blit"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_blit"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let uniform_only_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blackbird_ui_bgl_uniform_only"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let uniform_only_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blackbird_ui_bg_uniform_only"),
            layout: &uniform_only_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() }],
        });
        // Shadow pipeline must use the uniform-only layout so its bind
        // group does not reference the shadow texture being written.
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blackbird_shadow_pl"),
            bind_group_layouts: &[Some(&uniform_only_bgl)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blackbird_shadow_pipeline2"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                buffers: &[Some(mesh_layout.clone())],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState { constant: 1, slope_scale: 1.0, clamp: 0.0 },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            target_format,
            sky_pipeline,
            mesh_pipeline,
            ribbon_pipeline,
            slice_pipeline,
            blit_pipeline,
            blit_bgl,
            blit_samp,
            uniform_buf,
            uniform_bg,
            shadow_pipeline,
            shadow_view,
            uniform_only_bg,
            offscreen: None,
            uploaded_version: 0,
            mesh_vbuf: None,
            mesh_ibuf: None,
            mesh_icount: 0,
            wire_vbuf: None,
            wire_vcount: 0,
            grid_vbuf: None,
            grid_vcount: 0,
            stream_vbuf: None,
            stream_vcount: 0,
            slice_vbuf: None,
            slice_ibuf: None,
            slice_icount: 0,
        }
    }

    fn ensure_offscreen(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        let w = w.max(1);
        let h = h.max(1);
        let needs = self
            .offscreen
            .as_ref()
            .is_none_or(|o| o.width != w || o.height != h);
        if needs {
            let size = wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            };
            let msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("blackbird_ui_msaa_color"),
                size,
                mip_level_count: 1,
                sample_count: 4,
                dimension: wgpu::TextureDimension::D2,
                format: self.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let resolved_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("blackbird_ui_resolved_color"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("blackbird_ui_msaa_depth"),
                size,
                mip_level_count: 1,
                sample_count: 4,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth24Plus,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let msaa_color_view = msaa_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let resolved_view = resolved_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("blackbird_ui_blit_bg"),
                layout: &self.blit_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&resolved_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.blit_samp),
                    },
                ],
            });
            self.offscreen = Some(OffscreenTargets {
                width: w,
                height: h,
                msaa_color_view,
                resolved_view,
                depth_view,
                blit_bg,
            });
        }
    }

    fn upload_snapshot_if_needed(&mut self, device: &wgpu::Device, snap: &DisplaySnapshot) {
        if self.uploaded_version == snap.version {
            return;
        }
        // An empty vertex/index list must clear the buffer instead of asking
        // the device for a zero-length buffer.
        fn vertex_buffer(
            device: &wgpu::Device,
            label: &str,
            data: &[u8],
        ) -> Option<wgpu::Buffer> {
            if data.is_empty() {
                None
            } else {
                Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: data,
                    usage: wgpu::BufferUsages::VERTEX,
                }))
            }
        }
        fn index_buffer(
            device: &wgpu::Device,
            label: &str,
            data: &[u32],
        ) -> Option<wgpu::Buffer> {
            if data.is_empty() {
                None
            } else {
                Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(data),
                    usage: wgpu::BufferUsages::INDEX,
                }))
            }
        }

        self.mesh_vbuf = vertex_buffer(device, "mesh_vbuf", bytemuck::cast_slice(&snap.mesh_vertices));
        self.mesh_ibuf = index_buffer(device, "mesh_ibuf", &snap.mesh_indices);
        self.mesh_icount = snap.mesh_indices.len() as u32;

        self.wire_vbuf = vertex_buffer(device, "wire_vbuf", bytemuck::cast_slice(&snap.wire_vertices));
        self.wire_vcount = snap.wire_vertices.len() as u32;

        self.grid_vbuf = vertex_buffer(device, "grid_vbuf", bytemuck::cast_slice(&snap.grid_vertices));
        self.grid_vcount = snap.grid_vertices.len() as u32;

        self.stream_vbuf =
            vertex_buffer(device, "stream_vbuf", bytemuck::cast_slice(&snap.stream_vertices));
        self.stream_vcount = snap.stream_vertices.len() as u32;

        self.slice_vbuf =
            vertex_buffer(device, "slice_vbuf", bytemuck::cast_slice(&snap.slice_vertices));
        self.slice_ibuf = index_buffer(device, "slice_ibuf", &snap.slice_indices);
        self.slice_icount = snap.slice_indices.len() as u32;

        self.uploaded_version = snap.version;
    }
}

/// Directional sunlight plus a hemispherical sky term.
///
/// The three numbers the shader consumes (sun direction, sun and sky
/// intensity, shadow strength) used to be two hardcoded literals, one in the
/// buffer seed and one in the per-frame upload, so the two could drift apart
/// and nothing in the UI could move the light. They live here instead, and the
/// direction is derived from a real azimuth and elevation rather than typed as
/// a vector nobody can interpret.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Lighting {
    /// Compass direction the light comes *from*, degrees. 0 = +X, 90 = +Z.
    pub sun_azimuth_deg: f32,
    /// Height above the horizon, degrees. 90 = straight down.
    pub sun_elevation_deg: f32,
    /// Sun irradiance scale, in units of the shader's reference exposure.
    pub sun_intensity: f32,
    /// Sky/ground ambient scale.
    pub env_intensity: f32,
    /// 0 disables the shadow lookup, 1 is full occlusion.
    pub shadow_strength: f32,
    /// Switches the material BRDF on or off (data surfaces bypass it anyway).
    pub pbr_enabled: bool,
    /// A real place and instant. When set, the sun direction comes from
    /// [`blackbird_core::solar`] and the two angles above are ignored, so the
    /// light in the picture is the light at that place and hour.
    pub sun_from_place: Option<blackbird_core::solar::SolarTime>,
    /// Cloud cover, 0 (clear) to 1 (overcast). The shadow it casts moves with
    /// the wind field's advection speed.
    pub cloud_cover: f32,
    /// Advection speed of the cloud pattern, m/s. A scene's wind field carries
    /// the same number, so the shadow moves with the weather it belongs to.
    pub cloud_advection_m_s: f32,
    /// Full wavelength of the cloud pattern, metres.
    ///
    /// This is the **actual distance between crests on the ground**, because
    /// `cloud_shadow` projects the sampling point onto the bearing's unit
    /// vector before applying `2*pi/lambda`. It used to be applied to an
    /// unnormalised `(1, 0.5)` diagonal, so the shipped crest spacing was
    /// `1.118 * cloud_wavelength_m` - a stated parameter that was not the
    /// number it claimed to be.
    pub cloud_wavelength_m: f32,
    /// Compass bearing the cloud pattern travels **toward**, degrees clockwise
    /// from `+x` (east) - the same convention as
    /// [`Self::sun_azimuth_deg`].
    ///
    /// The default is `atan2(0.5, 1) = 26.565` deg, which is the fixed diagonal
    /// the pattern used to travel on, so a scene with no wind renders the
    /// heading it always had. A scene that states a wind sets this from it; see
    /// [`Self::bearing_from_wind`].
    pub cloud_bearing_deg: f32,
    /// Geometric thickness of the cloud deck, metres.
    ///
    /// The deck is raymarched through this slab, so a thicker deck occludes
    /// more and a grazing view sees more cloud than a steep one. Zero is
    /// refused by the uniform (see [`Self::CLOUD_THICKNESS_MIN_M`]): a
    /// zero-thickness deck is not a cloud, it is a plane.
    pub cloud_thickness_m: f32,
    /// Scene time, seconds. Drives the cloud shadow's motion.
    pub time_s: f32,
}

impl Default for Lighting {
    fn default() -> Self {
        // Matches the direction the shader was tuned against:
        // (0.45, 0.85, 0.35) normalised is azimuth 37.9 deg, elevation 56.3 deg.
        Self {
            sun_azimuth_deg: 37.9,
            sun_elevation_deg: 56.3,
            sun_intensity: 3.0,
            env_intensity: 0.9,
            shadow_strength: 0.85,
            pbr_enabled: true,
            sun_from_place: None,
            cloud_cover: 0.0,
            cloud_advection_m_s: 10.0,
            cloud_wavelength_m: 400.0,
            cloud_bearing_deg: 26.565,
            cloud_thickness_m: CLOUD_DECK_THICKNESS_M,
            time_s: 0.0,
        }
    }
}

impl Lighting {
    /// The sun's altitude and azimuth, from the place and instant when one is
    /// set and from the typed angles otherwise.
    pub fn sun_angles(&self) -> (f32, f32) {
        if let Some(t) = self.sun_from_place {
            if let Ok(p) = t.position() {
                return (p.azimuth_deg as f32, p.elevation_deg as f32);
            }
        }
        (self.sun_azimuth_deg, self.sun_elevation_deg)
    }

    /// Shortest cloud pattern the model will draw, metres.
    ///
    /// The phase is `2*pi*x/lambda`, so a zero wavelength has no pattern at all
    /// and a sub-metre one is finer than any fragment. This is a domain guard on
    /// a construct (a wave needs a wavelength), not a floor on a measurement, and
    /// the CPU pattern and the shader's uniform read it from the same place.
    pub const CLOUD_WAVELENGTH_MIN_M: f32 = 1.0;

    /// Thinnest deck the raymarch will integrate, metres.
    ///
    /// A zero-thickness slab has no path length inside it, so every sample
    /// would have zero optical depth and the deck would vanish: the number is a
    /// geometric guard on a construct, not a floor on a measurement.
    pub const CLOUD_THICKNESS_MIN_M: f32 = 1.0;

    /// Compass bearing the pattern travels toward, from a meteorological wind
    /// direction in degrees.
    ///
    /// A meteorological direction is where the wind blows **from**; a cloud
    /// pattern is carried **toward** the opposite side. So the travel bearing
    /// is `direction_deg + 180`, wrapped into `[0, 360)`. Measured, not
    /// assumed: `bearing_from_wind(270.0)` is 90.0 (a westerly carries the
    /// pattern eastward, `+x`).
    pub fn bearing_from_wind(direction_deg: f64) -> f32 {
        let b = (direction_deg + 180.0).rem_euclid(360.0);
        b as f32
    }

    /// The `cloud_deck` uniform: bearing unit vector, thickness m, step count.
    ///
    /// The bearing is a **unit** vector, not an angle: the shader projects the
    /// sample position onto it, so a length-1 vector is what makes the stated
    /// wavelength the real crest spacing. A non-finite or zero angle falls back
    /// to the default diagonal rather than producing a NaN direction that would
    /// blank the whole sky.
    fn uniform_cloud_deck(&self) -> [f32; 4] {
        let deg = if self.cloud_bearing_deg.is_finite() {
            self.cloud_bearing_deg
        } else {
            26.565
        };
        let a = deg.to_radians();
        [
            a.cos(),
            a.sin(),
            self.cloud_thickness_m.clamp(Self::CLOUD_THICKNESS_MIN_M, 20_000.0),
            crate::viewport::CLOUD_DECK_STEPS as f32,
        ]
    }

    /// Sunlight scale after the moving cloud shadow at a point, in metres.
    ///
    /// The pattern is a unit-mean modulation, so cloud does not change the
    /// average irradiance, only where it lands. The phase advances at
    /// `cloud_advection_m_s`. It is the CPU twin of the shader's
    /// `cloud_shadow_at`, and this is the copy the tests measure: the shader is
    /// the one that shades the picture, at each fragment's own position.
    pub fn cloud_shadow(&self, x_m: f32, z_m: f32) -> f32 {
        let cover = self.cloud_cover.clamp(0.0, 1.0);
        if cover <= 0.0 {
            1.0
        } else {
            let k = std::f32::consts::TAU / self.cloud_wavelength_m.max(Self::CLOUD_WAVELENGTH_MIN_M);
            let omega = k * self.cloud_advection_m_s;
            // Project onto the travel bearing, so the stated wavelength is the
            // real crest spacing and the pattern follows the wind. The shader's
            // `cloud_density` does the same projection with the same unit
            // bearing; the two must agree or the shadow lands where the cloud
            // is not.
            let (along, _across) = self.pattern_coordinates(x_m, z_m);
            let phase = k * along - omega * self.time_s;
            let raw = 1.0 - cover * (0.5 + 0.5 * phase.sin());
            // Divide by the pattern's own mean so the average stays 1.
            raw / (1.0 - 0.5 * cover)
        }
    }

    /// A ground position in the cloud pattern's own frame: `along` the travel
    /// bearing, `across` perpendicular to it, both in metres.
    ///
    /// The projection is onto a **unit** vector, which is what makes
    /// `cloud_wavelength_m` the actual distance between crests. The old form
    /// used `k*x + 0.5*k*z`, i.e. the unnormalised direction `(1, 0.5)` of
    /// length 1.118, so the delivered crest spacing was 1.118 wavelengths.
    pub fn pattern_coordinates(&self, x_m: f32, z_m: f32) -> (f32, f32) {
        let deg = if self.cloud_bearing_deg.is_finite() {
            self.cloud_bearing_deg
        } else {
            26.565
        };
        let a = deg.to_radians();
        let (bx, bz) = (a.cos(), a.sin());
        let along = x_m * bx + z_m * bz;
        let across = -x_m * bz + z_m * bx;
        (along, across)
    }

    // `sun_intensity_now()` used to live here: the sun scale multiplied by the
    // cloud pattern sampled once, at the model centre. It is deliberately gone.
    // Nothing shades from it any more - the shader evaluates `cloud_shadow_at`
    // per fragment - and as a public helper it was a standing invitation to
    // fold a single centre sample back into the light, which dims every pixel
    // equally and never draws a shadow anywhere. The uniform carries the raw
    // `sun_intensity`; see `uniform_pbr_mode`.

    /// Unit vector pointing from the surface toward the sun.
    pub fn sun_direction(&self) -> glam::Vec3 {
        let (az_deg, el_deg) = self.sun_angles();
        let az = az_deg.to_radians();
        let el = el_deg.clamp(-90.0, 90.0).to_radians();
        let v = glam::Vec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin());
        if v.length_squared() > 1.0e-8 {
            v.normalize()
        } else {
            glam::Vec3::Y
        }
    }

    fn uniform_sun_dir(&self) -> [f32; 4] {
        let d = self.sun_direction();
        [d.x, d.y, d.z, 0.0]
    }

    /// The `pbr_mode` uniform: BRDF on/off, **raw** sun intensity, ambient
    /// scale, shadow strength.
    ///
    /// The intensity is deliberately the un-modulated `sun_intensity`. This slot
    /// used to hold `sun_intensity_now()`, which evaluates the cloud pattern
    /// once, at the model centre: the whole picture dimmed and brightened
    /// together, and nothing on screen showed *where* a cloud was. The shader now
    /// calls `cloud_shadow_at` per fragment, so folding the pattern in here as
    /// well would apply it twice — and the second time as a global gain.
    fn uniform_pbr_mode(&self) -> [f32; 4] {
        [
            if self.pbr_enabled { 1.0 } else { 0.0 },
            self.sun_intensity,
            self.env_intensity,
            self.shadow_strength,
        ]
    }

    /// The `cloud` uniform: cover, advection m/s, wavelength m, time s.
    ///
    /// The pattern's parameters, not the pattern: the shader needs them to
    /// evaluate the shadow at each fragment, which is what turns the old global
    /// dimmer into a shadow that lands on the ground.
    fn uniform_cloud(&self) -> [f32; 4] {
        [
            self.cloud_cover.clamp(0.0, 1.0),
            self.cloud_advection_m_s,
            self.cloud_wavelength_m.max(Self::CLOUD_WAVELENGTH_MIN_M),
            self.time_s,
        ]
    }
}

/// Fraction of the furthest ground point where the horizon dissolve starts.
///
/// The visible dissolve is a depth band, not a world-space ring: a flat ground's
/// rim is always seen at a grazing angle, and grazing incidence compresses world
/// distance by the sine of the angle (about 60:1 at one degree), so a ring wide
/// enough to see would dissolve the whole floor. From `GROUND_HAZE_NEAR_FRAC` of
/// the receiver's furthest point to `GROUND_HAZE_FAR_FRAC` of it the ground
/// converges on the sky along the same ray. Both ends are fractions of the
/// receiver, not of the camera, so orbiting and zooming do not move the haze.
const GROUND_HAZE_NEAR_FRAC: f32 = 0.35;
const GROUND_HAZE_FAR_FRAC: f32 = 0.98;

/// Geometric thickness of the cloud deck, metres.
///
/// A stated modelling substitute, like `CLOUD_DECK_HEIGHT_M` in the shader: a
/// scene states a cover, a speed and a spacing, and no cloud depth. 400 m is a
/// fair-weather cumulus depth, and it is the depth that decides how much a
/// grazing view occludes - the thing a single-plane deck could not express.
pub const CLOUD_DECK_THICKNESS_M: f32 = 400.0;

/// Raymarch samples through the cloud deck per sky pixel.
///
/// The step count is a quality/cost number, not physics: 12 steps over 400 m is
/// 33 m per sample, which resolves the deck's cells at the spacing
/// `cloud_deck_spacing_m()` floors them to. It is sent to the shader as
/// `u.cloud_deck.w` so the loop bound and this number cannot disagree.
pub const CLOUD_DECK_STEPS: u32 = 12;

/// The viewport shader, as uploaded to `wgpu`.
///
/// A named constant rather than a literal `include_str!` at the call site so
/// `shader_tests` can parse and validate the *same* bytes the renderer compiles.
/// Without that, a WGSL typo only surfaces on a machine with a GPU, as a blank
/// viewport.
pub const SHADER_SOURCE: &str = include_str!("shaders.wgsl");

pub struct ViewportCallback {
    pub camera: OrbitCamera,
    pub aspect: f32,
    pub snapshot: Arc<DisplaySnapshot>,
    pub lighting: Lighting,
    pub show_streamlines: bool,
    pub show_slice: bool,
    pub show_wireframe: bool,
    pub show_grid: bool,
    pub flat_shading: bool,
    pub clip_z: Option<f32>,
    pub viewport_px: [u32; 2],
}

impl egui_wgpu::CallbackTrait for ViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<ViewportRenderResources>() else {
            return Vec::new();
        };
        res.ensure_offscreen(device, self.viewport_px[0], self.viewport_px[1]);
        res.upload_snapshot_if_needed(device, &self.snapshot);

        let vp = self.camera.view_proj(self.aspect);
        let eye = self.camera.eye();
        let extent = ((self.snapshot.bbox_max - self.snapshot.bbox_min).length() * 0.75).max(0.05);
        // The ground receiver is appended after the model box is taken, so the
        // snapshot carries its span separately. A body and the ground under it
        // cannot share a texel density.
        let env_extent = self.snapshot.ground_extent_m;
        let light_dir = self.lighting.sun_direction();
        // Union the ground receiver into the light frustum. Without this the
        // shadow map covered only the model's own box, so the ground quad
        // sampled outside [0,1] (clamped) and anything beyond the silhouette
        // read as fully shadowed rather than lit.
        //
        // The receiver's measured bounds are used when the snapshot carries
        // them: a terrain is not a quad derived from the model box, and a wing
        // at 30 m over 90 m of hills had its ground 30 m below that derived
        // quad, so the relief sampled the map outside its own coverage.
        let (ground_lo, ground_hi) = self
            .snapshot
            .ground_bounds
            .unwrap_or_else(|| {
                crate::mesh_field::ground_receiver_bounds(
                    self.snapshot.bbox_min,
                    self.snapshot.bbox_max,
                )
            });
        let shadow_lo = self.snapshot.bbox_min.min(ground_lo);
        let shadow_hi = self.snapshot.bbox_max.max(ground_hi);
        // Where the finite receiver dissolves into the horizon, in metres from
        // the eye. The near end is a fraction of the furthest ground point, so
        // the ground under the model stays solid and the far part converges on
        // the sky it meets. Distance is the right space: a flat ground's rim is
        // seen at a grazing angle, where a world-space band compresses to a line.
        let ground_centre = (ground_lo + ground_hi) * 0.5;
        let ground_rim = (eye - ground_centre).length()
            + 0.5 * (ground_hi - ground_lo).length();
        let haze_far = (ground_rim * GROUND_HAZE_FAR_FRAC).max(1.0e-3);
        let haze_near = (haze_far * GROUND_HAZE_NEAR_FRAC).min(haze_far);
        let lvp = sun_view_proj(shadow_lo, shadow_hi, light_dir);
        let uniforms = Uniforms {
            view_proj: vp.to_cols_array_2d(),
            eye_pos: [eye.x, eye.y, eye.z, 1.0],
            flags: [
                ribbon_half_width(extent),
                if self.flat_shading { 1.0 } else { 0.0 },
                if self.clip_z.is_some() { 1.0 } else { 0.0 },
                self.clip_z.unwrap_or(0.0),
            ],
            sun_dir: self.lighting.uniform_sun_dir(),
            light_vp: lvp.to_cols_array_2d(),
            pbr_mode: self.lighting.uniform_pbr_mode(),
            output: [
                srgb_encode_flag(res.target_format),
                env_fine_frequency(env_extent),
                haze_near,
                haze_far,
            ],
            tex: tex_uniform(extent, env_extent),
            cloud: self.lighting.uniform_cloud(),
            cloud_deck: self.lighting.uniform_cloud_deck(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
        };
        queue.write_buffer(&res.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        if let (Some(vb), Some(ib)) = (&res.mesh_vbuf, &res.mesh_ibuf) {
            if res.mesh_icount > 0 {
                // Own encoder: the shadow texture is also bound as a
                // sampled resource in the main pass, and wgpu forbids
                // simultaneous conflicting usages in one encoder.
                let mut s_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("shadow_enc") });
                let mut spass = s_enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("blackbird_shadow_pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &res.shadow_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                spass.set_bind_group(0, &res.uniform_only_bg, &[]);
                spass.set_pipeline(&res.shadow_pipeline);
                spass.set_vertex_buffer(0, vb.slice(..));
                spass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                spass.draw_indexed(0..res.mesh_icount, 0, 0..1);
                drop(spass);
                let scb = s_enc.finish();
                queue.submit(std::iter::once(scb));
            }
        }

        if let Some(off) = &res.offscreen {
            let mut pass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blackbird_msaa_3d_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &off.msaa_color_view,
                    depth_slice: None,
                    resolve_target: Some(&off.resolved_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.06,
                            g: 0.075,
                            b: 0.10,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &off.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pass.set_bind_group(0, &res.uniform_bg, &[]);

            // Before the grid and the geometry, so the grid is drawn over sky.
            pass.set_pipeline(&res.sky_pipeline);
            pass.draw(0..3, 0..1);

            if let (Some(vb), Some(ib)) = (&res.mesh_vbuf, &res.mesh_ibuf) {
                if res.mesh_icount > 0 {
                    pass.set_pipeline(&res.mesh_pipeline);
                    pass.set_vertex_buffer(0, vb.slice(..));
                    pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..res.mesh_icount, 0, 0..1);
                }
            }

            // **After** the opaque geometry, never before it. The ribbon pipeline
            // does not write depth (`depth_ro`: `LessEqual`, write off), so a grid
            // drawn first leaves the depth buffer empty and the ground surface,
            // drawn next, paints straight over every line. That is exactly what
            // happened: the datum grid and the axes triad's two horizontal arms
            // vanished wherever the ground receiver covered them, so
            // `cases/swept_wing_render` showed a blank slab with one green spike
            // (the `+Y` arm, which stood clear of the ground's silhouette). Drawn
            // here, the grid's `LessEqual` test hides the parts behind the ground
            // and keeps the parts in front of it.
            if self.show_grid {
                if let Some(vb) = &res.grid_vbuf {
                    if res.grid_vcount > 0 {
                        pass.set_pipeline(&res.ribbon_pipeline);
                        pass.set_vertex_buffer(0, vb.slice(..));
                        pass.draw(0..res.grid_vcount, 0..1);
                    }
                }
            }

            if self.show_wireframe {
                if let Some(vb) = &res.wire_vbuf {
                    if res.wire_vcount > 0 {
                        pass.set_pipeline(&res.ribbon_pipeline);
                        pass.set_vertex_buffer(0, vb.slice(..));
                        pass.draw(0..res.wire_vcount, 0..1);
                    }
                }
            }

            if self.show_streamlines {
                if let Some(vb) = &res.stream_vbuf {
                    if res.stream_vcount > 0 {
                        pass.set_pipeline(&res.ribbon_pipeline);
                        pass.set_vertex_buffer(0, vb.slice(..));
                        pass.draw(0..res.stream_vcount, 0..1);
                    }
                }
            }

            if self.show_slice {
                if let (Some(vb), Some(ib)) = (&res.slice_vbuf, &res.slice_ibuf) {
                    if res.slice_icount > 0 {
                        pass.set_pipeline(&res.slice_pipeline);
                        pass.set_vertex_buffer(0, vb.slice(..));
                        pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..res.slice_icount, 0, 0..1);
                    }
                }
            }
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<ViewportRenderResources>() else {
            return;
        };
        let Some(off) = &res.offscreen else {
            return;
        };
        render_pass.set_pipeline(&res.blit_pipeline);
        render_pass.set_bind_group(0, &res.uniform_bg, &[]);
        render_pass.set_bind_group(1, &off.blit_bg, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ribbon_width_tracks_the_model_size() {
        // Small part, mid wing, large assembly: monotone and clamped.
        let small = ribbon_half_width(0.02);
        let mid = ribbon_half_width(1.0);
        let big = ribbon_half_width(20.0);
        assert!(small < mid && mid < big);
        assert!(small >= 0.0012 - 1e-9);
        assert!(big <= 0.02 + 1e-9);
        assert!((mid - 0.0025).abs() < 1e-6, "{mid}");
    }

    fn bbox_corners(min: glam::Vec3, max: glam::Vec3) -> Vec<glam::Vec3> {
        (0..8)
            .map(|i| {
                glam::Vec3::new(
                    if i & 1 == 0 { min.x } else { max.x },
                    if i & 2 == 0 { min.y } else { max.y },
                    if i & 4 == 0 { min.z } else { max.z },
                )
            })
            .collect()
    }

    fn assert_fits(min: glam::Vec3, max: glam::Vec3, dir: glam::Vec3) {
        let lvp = sun_view_proj(min, max, dir);
        for c in bbox_corners(min, max) {
            let clip = lvp * c.extend(1.0);
            let ndc = clip.truncate() / clip.w;
            assert!(
                ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0,
                "corner {c:?} outside the shadow map: {ndc:?}"
            );
            assert!(
                (0.0..=1.0).contains(&ndc.z),
                "corner {c:?} outside the depth range: {ndc:?}"
            );
        }
    }

    #[test]
    fn the_shadow_frustum_contains_the_whole_model() {
        // The old single-scalar box was an estimate; a long thin wing is the
        // case it cut off. Every corner of every box must land inside the map.
        for (min, max) in [
            (
                glam::Vec3::new(-0.5, 0.0, -0.05),
                glam::Vec3::new(0.5, 0.12, 0.05),
            ),
            (
                glam::Vec3::new(-1.0, -0.5, -10.0),
                glam::Vec3::new(12.0, 3.0, 10.0),
            ),
            (
                glam::Vec3::new(-0.01, -0.01, -0.01),
                glam::Vec3::new(0.01, 0.01, 0.01),
            ),
        ] {
            for dir in [
                glam::Vec3::new(0.45, 0.85, 0.35),
                glam::Vec3::Y,
                -glam::Vec3::Y,
                glam::Vec3::new(-1.0, 0.2, 0.0),
                glam::Vec3::new(0.0, 0.001, 1.0),
            ] {
                assert_fits(min, max, dir);
            }
        }
    }

    #[test]
    fn a_light_straight_overhead_does_not_collapse_the_shadow_basis() {
        // f x up is zero when the light is vertical; the old code normalised a
        // zero vector and produced a NaN matrix.
        let lvp = sun_view_proj(
            glam::Vec3::new(-1.0, 0.0, -1.0),
            glam::Vec3::new(1.0, 2.0, 1.0),
            glam::Vec3::Y,
        );
        for v in lvp.to_cols_array() {
            assert!(v.is_finite(), "non-finite light matrix: {lvp:?}");
        }
    }

    #[test]
    fn the_light_direction_is_a_unit_vector_from_azimuth_and_elevation() {
        let l = Lighting::default();
        let d = l.sun_direction();
        assert!((d.length() - 1.0).abs() < 1.0e-6, "{d:?}");
        // The default reproduces the direction the shader was tuned against.
        assert!((d.x - 0.4405).abs() < 5.0e-3, "{d:?}");
        assert!((d.y - 0.8317).abs() < 5.0e-3, "{d:?}");

        // Elevation 90 is straight up, 0 is on the horizon.
        let up = Lighting {
            sun_elevation_deg: 90.0,
            ..l
        };
        assert!((up.sun_direction().y - 1.0).abs() < 1.0e-6);
        let horizon = Lighting {
            sun_elevation_deg: 0.0,
            ..l
        };
        assert!(horizon.sun_direction().y.abs() < 1.0e-6);

        // Azimuth rotates around the vertical axis.
        let east = Lighting {
            sun_azimuth_deg: 0.0,
            sun_elevation_deg: 0.0,
            ..l
        };
        let north = Lighting {
            sun_azimuth_deg: 90.0,
            sun_elevation_deg: 0.0,
            ..l
        };
        assert!((east.sun_direction() - glam::Vec3::X).length() < 1.0e-6);
        assert!((north.sun_direction() - glam::Vec3::Z).length() < 1.0e-6);
    }

    #[test]
    fn the_uniform_pack_mirrors_the_lighting_state() {
        let l = Lighting {
            sun_intensity: 1.5,
            env_intensity: 0.25,
            shadow_strength: 0.5,
            pbr_enabled: false,
            ..Lighting::default()
        };
        assert_eq!(l.uniform_pbr_mode(), [0.0, 1.5, 0.25, 0.5]);
        let dir = l.uniform_sun_dir();
        assert_eq!(dir[3], 0.0);
        assert!((dir[0].powi(2) + dir[1].powi(2) + dir[2].powi(2) - 1.0).abs() < 1.0e-6);
    }

    /// The cloud pattern must reach the shader as *parameters*, and the sun
    /// intensity must reach it un-modulated.
    ///
    /// The pattern used to be evaluated once at the model centre and folded into
    /// `pbr_mode.y`. That dimmed every pixel by the same amount, so an overcast
    /// sky washed the whole picture out and no shadow was ever drawn anywhere;
    /// it also meant `cloud_shadow` could only ever be a scalar, whatever the
    /// scene looked like. The shader now evaluates it per fragment, which is only
    /// correct if this uniform stops carrying it.
    #[test]
    fn the_cloud_pattern_reaches_the_shader_as_parameters_not_a_global_gain() {
        use crate::viewport::Lighting;

        let mut l = Lighting {
            sun_intensity: 3.0,
            cloud_cover: 1.0,
            cloud_advection_m_s: 12.5,
            cloud_wavelength_m: 400.0,
            time_s: 7.25,
            ..Lighting::default()
        };
        // Full overcast, and the sunlight the shader is told about is still the
        // un-modulated 3.0. Anything else applies the shadow twice.
        assert_eq!(l.uniform_pbr_mode()[1], 3.0);
        assert_eq!(
            l.uniform_cloud(),
            [1.0, 12.5, 400.0, 7.25],
            "the pattern parameters must reach the shader unchanged"
        );

        // A cloud has to have a wavelength; the guard is shared with the CPU
        // pattern, so the picture and `cloud_shadow` cannot disagree about it.
        l.cloud_wavelength_m = 0.0;
        let guarded = l.uniform_cloud()[2];
        assert_eq!(guarded, Lighting::CLOUD_WAVELENGTH_MIN_M);
        // The uniform and the CPU pattern must use the same guard: the two
        // values are compared here rather than only against the constant, so a
        // future edit that changes one call site fails this test.
        l.cloud_wavelength_m = 0.1;
        assert_eq!(l.uniform_cloud()[2], guarded);
        // A real wavelength is passed through untouched.
        l.cloud_wavelength_m = 250.0;
        assert_eq!(l.uniform_cloud()[2], 250.0);
        // A cover outside 0..1 is clamped in the uniform, not passed through.
        l.cloud_cover = 4.0;
        assert_eq!(l.uniform_cloud()[0], 1.0);
        l.cloud_cover = -2.0;
        assert_eq!(l.uniform_cloud()[0], 0.0);
    }
}

#[cfg(test)]
mod shader_tests {
    use super::{
        CLOUD_DECK_STEPS, ENV_CELLS_COARSE, ENV_CELL_MAX_M, ENV_CELL_MIN_M, Lighting, SHADER_SOURCE,
        TEX_CELLS_COARSE, TEX_CELL_MAX_M, TEX_CELL_MIN_M, TEX_FINE_RATIO, env_fine_frequency,
        env_texel_frequencies, srgb_encode_flag, texel_frequencies,
    };
    use egui_wgpu::wgpu::TextureFormat;

    /// The renderer compiles the shader only when a real GPU device exists, so
    /// on a machine without one — and in CI, and in every headless build — a
    /// WGSL typo reaches the user as a blank viewport and no test fails.
    #[test]
    fn the_shipped_shader_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(SHADER_SOURCE)
            .unwrap_or_else(|e| panic!("shaders.wgsl does not parse: {e:?}"));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("shaders.wgsl parses but does not validate: {e}"));
    }

    /// Every entry point the Rust side asks for must exist, with the stage it is
    /// bound as, or `create_render_pipeline` fails at runtime only.
    #[test]
    fn every_entry_point_the_renderer_asks_for_exists() {
        let module = naga::front::wgsl::parse_str(SHADER_SOURCE).expect("shaders.wgsl must parse");
        let want = [
            ("vs_mesh", naga::ShaderStage::Vertex),
            ("fs_mesh", naga::ShaderStage::Fragment),
            ("vs_ribbon", naga::ShaderStage::Vertex),
            ("fs_ribbon", naga::ShaderStage::Fragment),
            ("vs_shadow", naga::ShaderStage::Vertex),
            ("vs_blit", naga::ShaderStage::Vertex),
            ("fs_blit", naga::ShaderStage::Fragment),
            ("vs_sky", naga::ShaderStage::Vertex),
            ("fs_sky", naga::ShaderStage::Fragment),
        ];
        for (name, stage) in want {
            assert!(
                module
                    .entry_points
                    .iter()
                    .any(|ep| ep.name == name && ep.stage == stage),
                "shader is missing entry point {name} as {stage:?}; found {:?}",
                module
                    .entry_points
                    .iter()
                    .map(|ep| (ep.name.as_str(), ep.stage))
                    .collect::<Vec<_>>()
            );
        }
    }

    /// Smith shadowing is `G1(N.L) * G1(N.V)`. The call site once passed
    /// `(nv, nh)`, computing the grazing-light term from the half vector, so the
    /// specular lobe did not decay into the shadow side and a surface read as
    /// polished right up to the terminal. A source assertion is the only way to
    /// catch an argument swap inside WGSL from Rust.
    #[test]
    fn smith_shadowing_is_called_with_the_light_and_view_terms() {
        assert!(
            SHADER_SOURCE.contains("geom_smith(nl, nv, rough)"),
            "geom_smith must be called with (N.L, N.V); N.H is not a shadowing term"
        );
        assert!(
            !SHADER_SOURCE.contains("geom_smith(nv, nh"),
            "the half-vector argument is back; Smith shadowing needs N.L"
        );
    }

    /// The sky pipeline must be bound and drawn **before** the grid and the
    /// geometry, and it must unproject with the inverse view-projection.
    ///
    /// A pipeline that is created but never bound passes every shader gate:
    /// `fs_sky` validates, the entry points exist, and the background stays the
    /// flat clear colour — which is the state this change set out to fix. Draw
    /// order matters as much: the sky writes no depth, so anything drawn after
    /// it covers it, and anything drawn before it would be painted over.
    #[test]
    fn the_sky_is_drawn_behind_the_grid_and_the_geometry() {
        let src = include_str!("viewport.rs");
        let sky = src
            .find("set_pipeline(&res.sky_pipeline)")
            .expect("the sky pipeline is never bound, so the background stays a clear colour");
        let grid = src
            .find("set_pipeline(&res.ribbon_pipeline)")
            .expect("the grid pipeline is never bound");
        let mesh = src
            .find("set_pipeline(&res.mesh_pipeline)")
            .expect("the mesh pipeline is never bound");
        assert!(
            sky < grid,
            "the grid is drawn before the sky, so the sky would cover it"
        );
        assert!(
            sky < mesh,
            "the geometry is drawn before the sky, so the sky would cover the model"
        );
        // The unprojection has to be the inverse of the projection the geometry
        // used, or the horizon drifts off the ground plane as the camera moves.
        assert!(
            SHADER_SOURCE.contains("u.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0)"),
            "the sky must unproject the far plane with `inv_view_proj`"
        );
        // And it must go through the same transfer function as the geometry, or
        // the background is encoded once and the model twice.
        assert!(SHADER_SOURCE.contains("present(sky_env(ray), in.clip_pos.xy)"));
        // Below the horizon the sky is the air over distant ground, graded into
        // the horizon colour - not one constant. The old single `ground` term
        // painted the whole lower hemisphere flat, so the background of every
        // picture was one grey the terrain edge simply ended in.
        assert!(
            SHADER_SOURCE.contains("let downward = 1.0 - smoothstep(-0.55, 0.0, mu);"),
            "the sky below the horizon is a flat colour again"
        );
        assert!(
            SHADER_SOURCE.contains("var c = mix(air_above, ground_lit, downward);"),
            "the below-horizon sky must blend the ground albedo into the air colour"
        );
        assert!(
            !SHADER_SOURCE.contains("let above = smoothstep(-0.02, 0.06, mu);"),
            "the old constant below-horizon term is back"
        );
        // The finite shadow catcher dissolves into that sky at its rim. The
        // helper has to sample the same `sky_env` through the same `present` as
        // `fs_sky`, or the rim leaves a seam instead of vanishing, and both
        // shading paths have to call it: the ground takes the Lambert path when
        // `pbr_enabled` is off.
        assert!(
            SHADER_SOURCE.contains("fn dissolve_ground("),
            "the ground receiver has no horizon dissolve"
        );
        assert!(
            SHADER_SOURCE.contains("let horizon = present(sky_env(-to_eye), px);"),
            "the dissolve must converge on the sky `fs_sky` draws, not a constant"
        );
        // `view_dir` points from the surface *toward* the eye. Passing it to
        // `sky_env` sampled the zenith, so every ground plane faded to pale
        // overhead blue instead of the horizon it meets. The ray has to leave
        // the eye, which is `-to_eye`.
        assert!(
            !SHADER_SOURCE.contains("present(sky_env(view_dir), px)"),
            "the dissolve is sampling the sky behind the eye again"
        );
        assert_eq!(
            SHADER_SOURCE
                .matches("dissolve_ground(")
                .count(),
            3,
            "one definition plus the Lambert and PBR call sites"
        );
    }

    /// The scene states a cloud cover; the sky has to show it, and the deck has
    /// to be a **volume**, not a painted plane.
    ///
    /// `cases/sun_cloud_render` states 0.7 cover and was solved under a broken
    /// sky while every picture showed a clear blue one: the cover only entered
    /// `cloud_shadow_at`, which darkens the ground and draws nothing overhead.
    /// The deck is the same density field (`cloud_density`), so what is overhead
    /// and what is dark on the ground are one object.
    ///
    /// The deck then had to become a volume. A single plane intersection gives
    /// the same answer for the top of a deck and its underside, for a grazing
    /// view and a steep one, and for a thin cell and a thick one - which is why
    /// it read as a painted ceiling. This gate pins the properties that make it
    /// a cloud instead of a plane:
    ///
    /// * one density field with an **explicit** spacing. Folding the deck's
    ///   floored spacing into the field itself silently overrode the scene's
    ///   stated ground spacing;
    /// * the ray enters and leaves a **slab** (two distances, not one hit);
    /// * transmittance is accumulated per step, so depth matters;
    /// * a sample's own path to the sun is sampled, so a top is lit and an
    ///   underside is not;
    /// * the ground still passes `u.cloud.z`, so a stated spacing is never
    ///   replaced.
    #[test]
    fn the_scene_cloud_cover_is_drawn_in_the_sky_it_shades() {
        assert!(
            SHADER_SOURCE.contains("fn cloud_density(ground_xz: vec2<f32>, spacing_m: f32) -> f32 {"),
            "the cloud field must take its spacing, not decide one"
        );
        // One definition, the ground shadow, the deck march and the sun-shadow
        // taps. A *call* count is pinned rather than only presence: a second
        // deck call site would integrate the same cloud twice.
        assert_eq!(
            SHADER_SOURCE.matches("cloud_density(").count(),
            4,
            "definition, the ground shadow, the deck march, and the sun-shadow taps"
        );
        assert!(
            SHADER_SOURCE.contains("cloud_density(p.xz, u.cloud.z)"),
            "the ground transmittance must use the scene's own cloud spacing"
        );
        assert!(
            SHADER_SOURCE.contains("cloud_density(p.xz, spacing) * cover"),
            "the deck march must sample the same field at the deck's own spacing"
        );
        assert!(
            SHADER_SOURCE.contains("const CLOUD_DECK_HEIGHT_M: f32 = 1200.0;"),
            "the deck needs a stated base; a direction alone cannot place it"
        );
        // A slab, not a plane: the entry and exit distances both exist.
        assert!(
            SHADER_SOURCE.contains("let t0 = (deck_base - u.eye_pos.y) / max(dir.y, 1.0e-3);")
                && SHADER_SOURCE
                    .contains("let t1 = (deck_top - u.eye_pos.y) / max(dir.y, 1.0e-3);"),
            "the deck must be a slab the ray enters and leaves, not one hit point"
        );
        assert!(
            SHADER_SOURCE.contains("let deck_top = deck_base + max(u.cloud_deck.z, 1.0);"),
            "the slab's own thickness is the view's number, not a constant"
        );
        // Transmittance accumulated per step: this is what makes depth visible.
        assert!(
            SHADER_SOURCE.contains("trans *= 1.0 - a;"),
            "the march must attenuate what is behind each sample"
        );
        assert!(
            SHADER_SOURCE.contains("acc += trans * a * col;"),
            "the march must accumulate the light the sample itself scatters"
        );
        // Self-shadowing: a lit top and a shaded underside.
        assert!(
            SHADER_SOURCE.contains("fn sun_shadow_into_deck("),
            "a sample's own path to the sun must be sampled"
        );
        assert!(
            SHADER_SOURCE.contains("let sun_path = sun_shadow_into_deck(p, sun, spacing, cover);")
                && SHADER_SOURCE.contains("let col = lit_top * (0.42 + 0.58 * shade);"),
            "the sample's colour must come from its own shadow, not from its density alone"
        );
        // The aureole is occluded by the *marched* transmittance, not a
        // single-sample alpha: a solid deck has to hide the sun.
        assert!(
            SHADER_SOURCE.contains("let glow = 1.0 - 0.92 * (1.0 - trans);"),
            "the sun's aureole must be occluded by the deck in front of it"
        );
        assert!(
            SHADER_SOURCE.contains("const CLOUD_DECK_CELL_MIN_FRAC: f32 = 0.18;"),
            "the deck's visible cell size needs its named floor"
        );
        // One definition, one doc reference in `cloud_density`'s own note, and
        // one call site: a second *call* site would draw the deck twice.
        assert_eq!(
            SHADER_SOURCE.matches("cloud_deck_spacing_m()").count(),
            3,
            "definition, its doc reference, and the deck call site"
        );
    }

    /// The pattern travels along the bearing the view gives it, and the stated
    /// wavelength is the **real** crest spacing.
    ///
    /// The old phase was `k*(x + 0.5*z)`, the unnormalised diagonal `(1, 0.5)`
    /// of length 1.118: two defects in one line. The delivered crest spacing was
    /// `1.118 * cloud_wavelength_m`, so a scene asking for 400 m got 447 m, and
    /// the pattern travelled on a fixed heading whatever the wind said, which is
    /// why the view note had to admit the shadow did not follow the bearing.
    #[test]
    fn the_cloud_pattern_follows_its_bearing_and_its_stated_wavelength() {
        let mut l = Lighting {
            cloud_cover: 1.0,
            cloud_advection_m_s: 0.0,
            cloud_wavelength_m: 400.0,
            time_s: 0.0,
            ..Lighting::default()
        };

        // A meteorological direction is where the wind comes FROM, so the
        // pattern travels the other way: a westerly (270) carries it east (+x).
        assert!((Lighting::bearing_from_wind(270.0) - 90.0).abs() < 1e-4);
        assert!((Lighting::bearing_from_wind(0.0) - 180.0).abs() < 1e-4);
        assert!((Lighting::bearing_from_wind(180.0) - 0.0).abs() < 1e-4);
        // Wrapped, never negative.
        assert!((Lighting::bearing_from_wind(-90.0) - 90.0).abs() < 1e-4);
        assert!((Lighting::bearing_from_wind(450.0) - 270.0).abs() < 1e-4);

        // Alee: sample along +x only and the crests must be one stated
        // wavelength apart. This is the assertion the old unnormalised diagonal
        // could not pass.
        // The bearing points along +x here, so `x` *is* the distance along
        // the pattern and the sine's own period is the stated wavelength. The
        // comparison has to be a quarter wavelength: at 0 and at lambda/2 the
        // sine is zero at both samples, so a "half a period" probe tests the
        // zero crossings against each other and cannot see the phase at all.
        l.cloud_bearing_deg = 0.0;
        let lambda = l.cloud_wavelength_m;
        let at0 = l.cloud_shadow(0.0, 0.0);
        let at_one_lambda = l.cloud_shadow(lambda, 0.0);
        let at_quarter = l.cloud_shadow(0.25 * lambda, 0.0);
        assert!(
            (at0 - at_one_lambda).abs() < 1e-5,
            "one stated wavelength is not one period: {at0} vs {at_one_lambda}"
        );
        assert!(
            (at0 - at_quarter).abs() > 0.2,
            "a quarter wavelength should be a quarter of a period apart: {at0} vs {at_quarter}"
        );

        // Rotate the bearing 90 deg and the same distance along +x is now
        // perpendicular to the travel, so the pattern does not advance.
        l.cloud_bearing_deg = 90.0;
        let across_0 = l.cloud_shadow(0.0, 0.0);
        let across_lambda = l.cloud_shadow(lambda, 0.0);
        assert!(
            (across_0 - across_lambda).abs() < 1e-5,
            "with the bearing along +z, moving along +x must not advance the \
             pattern: {across_0} vs {across_lambda}"
        );
        // ... and moving along +z does. Again a quarter wavelength: at a full
        // one the pattern is back where it started.
        let along_z = l.cloud_shadow(0.0, 0.25 * lambda);
        assert!(
            (across_0 - along_z).abs() > 0.2,
            "with the bearing along +z, moving along +z must advance the pattern"
        );

        // A NaN bearing must not blank the sky: the uniform falls back rather
        // than building a NaN direction vector.
        l.cloud_bearing_deg = f32::NAN;
        let u = l.uniform_cloud_deck();
        assert!(u[0].is_finite() && u[1].is_finite(), "NaN bearing -> {:?}", u);
        assert!((u[0] * u[0] + u[1] * u[1] - 1.0).abs() < 1e-5);
        // A zero-thickness deck is refused: it has no path to integrate.
        l.cloud_thickness_m = 0.0;
        assert_eq!(l.uniform_cloud_deck()[2], Lighting::CLOUD_THICKNESS_MIN_M);
    }

    /// The shader's compile-time loop bound must be at least the step count the
    /// uniform tells it to march.
    ///
    /// WGSL needs a constant bound; the runtime count rides in
    /// `u.cloud_deck.w`. If the bound were the smaller of the two the march
    /// would silently stop early, and every number the rest of the code
    /// believes about the deck (its thickness per step, and so its extinction)
    /// would be wrong with nothing on screen to say so.
    #[test]
    fn the_deck_raymarch_bound_matches_the_step_count_it_is_sent() {
        let bound = SHADER_SOURCE
            .split("const CLOUD_DECK_MAX_STEPS: u32 = ")
            .nth(1)
            .and_then(|rest| rest.split('u').next())
            .and_then(|n| n.trim().parse::<u32>().ok())
            .expect("the shader must state CLOUD_DECK_MAX_STEPS");
        assert!(
            bound >= CLOUD_DECK_STEPS,
            "the shader marches at most {bound} steps but is sent {CLOUD_DECK_STEPS}"
        );
        let default_steps = Lighting::default().uniform_cloud_deck()[3];
        assert_eq!(
            default_steps as u32, CLOUD_DECK_STEPS,
            "the uniform must send the same count this file declares"
        );
        // The loop must read the runtime count, not the bound, or the two
        // numbers would have to be equal for no reason.
        assert!(
            SHADER_SOURCE.contains("if f32(i) >= steps || trans < 0.02 {"),
            "the march must stop at the runtime step count and on opacity"
        );
    }

    /// The offscreen target inherits egui's swapchain format, which is a plain
    /// `*Unorm`. Without the shader-side OETF every linear value lands in the
    /// framebuffer unchanged and the model reads dark with flattened contrast.
    /// The flag must therefore be `1` for a `Unorm` target and `0` for an
    /// `*Srgb` one, where the hardware encodes on write.
    #[test]
    fn the_output_encoding_follows_the_target_format() {
        assert_eq!(
            srgb_encode_flag(TextureFormat::Bgra8Unorm),
            1.0,
            "a plain Unorm target is not encoded by the hardware"
        );
        assert_eq!(
            srgb_encode_flag(TextureFormat::Rgba8Unorm),
            1.0,
            "a plain Unorm target is not encoded by the hardware"
        );
        assert_eq!(
            srgb_encode_flag(TextureFormat::Bgra8UnormSrgb),
            0.0,
            "an Srgb target would be encoded twice"
        );
        assert_eq!(
            srgb_encode_flag(TextureFormat::Rgba8UnormSrgb),
            0.0,
            "an Srgb target would be encoded twice"
        );
        // The uniform field exists in the shader and the PBR path uses it.
        assert!(
            SHADER_SOURCE.contains("present(col, in.clip_pos.xy)"),
            "the PBR path must map through present() before it is stored"
        );
        assert!(
            SHADER_SOURCE.contains("fn srgb_oetf"),
            "the sRGB transfer function is missing from the shader"
        );
    }

    /// The sky is a single-scatter Rayleigh model, not three authored colours.
    /// These are the consequences that make it look like a sky; each is checked
    /// on the model itself, evaluated here from the same coefficients the shader
    /// uses, so a future edit that reintroduces a flat gradient fails.
    #[test]
    fn the_sky_model_scatters_blue_more_than_red() {
        // Relative Rayleigh coefficients the shader uses for 680/550/440 nm.
        let beta = [1.0_f64, 2.1, 5.4];
        assert!(
            beta[2] > beta[1] && beta[1] > beta[0],
            "blue must scatter most and red least"
        );
        // Optical depth grows with air mass, so a grazing ray is far bluer.
        let airmass = |cos_z: f64| 1.0 / (cos_z + 0.15 * cos_z.powf(0.2535));
        let zenith = airmass(1.0);
        let horizon = airmass(0.02);
        // This fit is not normalised to 1 at the zenith: `0.15` of the
        // denominator is the haze term, so the zenith value is 1/1.15. What
        // matters is that the scale is O(1) overhead and grows steeply toward
        // the horizon.
        assert!(
            (zenith - 1.0 / 1.15).abs() < 1e-12,
            "zenith air mass must be 1/(1+haze), got {zenith}"
        );
        assert!(
            horizon > 10.0,
            "a grazing ray must cross many air masses, got {horizon}"
        );
        assert!(
            airmass(0.5) > zenith && airmass(0.5) < horizon,
            "air mass must grow monotonically toward the horizon"
        );
        // Transmittance ratio red/blue falls with path length: that is why a low
        // sun reddens. `0.085` is the zenith optical-depth scale, so at the
        // zenith the beam keeps most of its blue (~0.69 of the red channel) and
        // at 13 air masses the ratio is ~1/140 — the blue end of the beam is
        // essentially gone. This is the actual number the model reproduces, not
        // a round target.
        let ratio = |air: f64| (-0.085 * (5.4 - 1.0) * air).exp();
        assert!(ratio(zenith) > 0.6, "zenith must keep most of the blue");
        let grazing = ratio(horizon);
        assert!(
            grazing < 0.01,
            "a grazing sun must lose the blue end, got {grazing}"
        );
        assert!(
            (grazing * 140.0 - 1.0).abs() < 0.2,
            "the measured red:blue ratio at the horizon should be about 140:1, got {:.1}:1",
            1.0 / grazing
        );
        // And the shader must be using that structure, not fixed endpoints.
        assert!(SHADER_SOURCE.contains("fn sky_env"));
        assert!(
            SHADER_SOURCE.contains("airmass"),
            "the sky must integrate along an air mass"
        );
        assert!(
            !SHADER_SOURCE.contains("let zenith = vec3<f32>(0.18, 0.38, 0.72)"),
            "the authored zenith colour is back; the sky must come from scattering"
        );
        assert!(
            SHADER_SOURCE.contains("fn sun_radiance"),
            "the direct beam colour must come from its own path length"
        );
    }

    /// Surface relief has to reach the normal, not just the albedo: a texture
    /// that only darkens leaves the lighting flat, which is what "the model
    /// looks static" means. The PBR path must perturb the normal and light with
    /// the perturbed normal.
    #[test]
    fn surface_relief_perturbs_the_normal_used_for_lighting() {
        assert!(
            SHADER_SOURCE.contains("fn perturb_normal"),
            "the bump function is missing"
        );
        assert!(
            SHADER_SOURCE.contains("let nl = max(dot(nb, sun_dir), 0.0)"),
            "the diffuse term must use the perturbed normal"
        );
        assert!(
            SHADER_SOURCE.contains("let nv = max(dot(nb, view_dir), 1e-4)"),
            "the specular term must use the perturbed normal"
        );
        assert!(
            SHADER_SOURCE.contains("reflect(-view_dir, nb)"),
            "the reflection must use the perturbed normal"
        );
        // `N.V` in the Smith term must never be exactly zero or the denominator
        // in `geom_smith` is only saved by its own guard.
        assert!(
            !SHADER_SOURCE.contains("let nv = max(dot(n, view_dir), 0.0)"),
            "a zero N.V makes the shadowing term 0/0 at grazing angles"
        );
    }

    /// Texel density must follow the body, not the world origin.
    ///
    /// The pattern was evaluated at a fixed 6 and 42 cycles per metre. That is
    /// 60 mottling cells across a 10 m wing but only 6 across a 1 m chord and
    /// 0.12 across a 20 mm bracket — so a small part was one flat colour patch
    /// and a large terrain was aliased mush. The frequency is now derived from
    /// the model's extent, which makes the cell count per body constant and the
    /// material read as the same substance at every size.
    #[test]
    fn texel_density_follows_the_body_not_the_world_origin() {
        // Inside the unclamped band the cell count per body is exactly constant.
        for extent in [0.5_f32, 1.0, 10.0] {
            let (coarse, fine) = texel_frequencies(extent);
            let cells_across = coarse * extent;
            assert!(
                (cells_across - TEX_CELLS_COARSE).abs() < 0.5,
                "a {extent} m body must span ~{TEX_CELLS_COARSE} coarse cells, got {cells_across}"
            );
            assert!(
                (fine / coarse - TEX_FINE_RATIO).abs() < 1e-4,
                "the two octaves must stay {TEX_FINE_RATIO}x apart"
            );
        }

        // Outside that band a presentation bound takes over. The contract is on
        // the *cell size* (that is what aliases), not on the count: it must stay
        // inside the stated band, so a feature is never smaller than 2 mm or
        // physically larger than 1.5 m.
        for extent in [1.0e-4_f32, 0.002, 0.02, 0.1, 1.0, 10.0, 100.0, 1.0e4] {
            let (coarse, _) = texel_frequencies(extent);
            let cell_m = 1.0 / coarse;
            assert!(
                (TEX_CELL_MIN_M * 0.999..=TEX_CELL_MAX_M * 1.001).contains(&cell_m),
                "a {extent} m body gave a {cell_m} m cell, outside the stated band"
            );
        }

        // The bounds are presentation limits with a stated reason, so they hold
        // at the extremes instead of the frequency running away.
        let (coarse_tiny, _) = texel_frequencies(1.0e-6);
        assert!(
            (coarse_tiny - 1.0 / TEX_CELL_MIN_M).abs() < 1e-3,
            "a micro-part must clamp to the 2 mm cell floor, got {coarse_tiny}"
        );
        let (coarse_huge, _) = texel_frequencies(1.0e6);
        assert!(
            (coarse_huge - 1.0 / TEX_CELL_MAX_M).abs() < 1e-3,
            "a terrain must clamp to the 1.5 m cell ceiling, got {coarse_huge}"
        );

        // A non-finite extent is not a body size; it must not produce NaN
        // frequencies that blank the whole surface.
        for bad in [f32::NAN, f32::INFINITY, 0.0, -3.0] {
            let (c, f) = texel_frequencies(bad);
            assert!(c.is_finite() && c > 0.0, "extent {bad} gave {c}");
            assert!(f.is_finite() && f > 0.0, "extent {bad} gave {f}");
        }
    }

    /// The ground cannot share the body's texel density. A case with a 6 m wing
    /// over a 240 m terrain differs by 40x, so the body's frequency gives the
    /// terrain 1400 cells (aliased mush) and the terrain's gives the wing four
    /// (a flat patch). Each side gets its own cell count across its own extent.
    #[test]
    fn the_ground_gets_its_own_texel_density() {
        // A terrain-scale scene: 240 m across.
        let env_240 = env_texel_frequencies(240.0);
        let cells_240 = env_240 * 240.0;
        assert!(
            (cells_240 - ENV_CELLS_COARSE).abs() < 0.5,
            "a 240 m ground must span ~{ENV_CELLS_COARSE} cells, got {cells_240}"
        );

        // The same scene's 6 m body: 14 cells across the body, which is *far*
        // more per metre than the ground. That ratio is the whole reason the
        // shader selects by surface class.
        let (body_coarse, _) = texel_frequencies(6.0);
        assert!(
            body_coarse > env_240 * 10.0,
            "a 6 m body must be an order of magnitude finer per metre than a 240 m \
             ground: body {body_coarse} cycles/m, ground {env_240} cycles/m"
        );

        // The environment has its own presentation bounds.
        for (extent, want_cell) in [(1.0e-4_f32, ENV_CELL_MIN_M), (1.0e6, ENV_CELL_MAX_M)] {
            let freq = env_texel_frequencies(extent);
            let cell = 1.0 / freq;
            assert!(
                (cell - want_cell).abs() < want_cell * 1e-3,
                "a {extent} m ground must clamp to {want_cell} m cells, got {cell}"
            );
        }

        // The fine octave keeps the body's separation on the ground too.
        let fine = env_fine_frequency(240.0);
        assert!(
            (fine / env_texel_frequencies(240.0) - TEX_FINE_RATIO).abs() < 1e-4,
            "the ground's two octaves must stay {TEX_FINE_RATIO}x apart"
        );

        // Non-finite input must not blank the ground either.
        for bad in [f32::NAN, f32::INFINITY, 0.0, -3.0] {
            let f = env_texel_frequencies(bad);
            assert!(f.is_finite() && f > 0.0, "env extent {bad} gave {f}");
        }
    }

    /// The shader must read the frequency from the uniform. A re-introduced
    /// literal is the exact defect this replaced, so it is checked at the
    /// source, not only through the number on the Rust side.
    #[test]
    fn the_shader_takes_its_noise_frequency_from_the_uniform() {
        // The frequency is chosen by surface class, so the two `select` calls
        // carry both the model's scale and the ground's.
        assert!(
            SHADER_SOURCE.contains("let coarse_freq = select(u.tex.x, u.tex.w, is_env);"),
            "the coarse frequency must come from the uniform, by surface class"
        );
        assert!(
            SHADER_SOURCE.contains("let fine_freq = select(u.tex.y, u.output.y, is_env);"),
            "the fine frequency must come from the uniform, by surface class"
        );
        assert!(
            SHADER_SOURCE.contains("let is_env = in.surface.x > 0.5;"),
            "the surface class must select between body and ground density"
        );
        for stale in [
            "triplanar(in.world_pos, n, 6.0)",
            "triplanar(in.world_pos, n, 42.0)",
            "perturb_normal(n, in.world_pos, 6.0",
            "perturb_normal(nb, in.world_pos, 42.0",
        ] {
            assert!(
                !SHADER_SOURCE.contains(stale),
                "a fixed cycles-per-metre literal is back: {stale}"
            );
        }
        // The uniform block must actually carry the field, or the two agree only
        // because `u.tex` would read as something else entirely.
        assert!(
            SHADER_SOURCE.contains("tex: vec4<f32>"),
            "the uniform block must declare tex"
        );
        assert!(
            SHADER_SOURCE.contains("@location(3) surface: vec2<f32>"),
            "the vertex channel must be the surface class, not an unused uv"
        );
        assert!(
            !SHADER_SOURCE.contains("@location(3) uv: vec2<f32>"),
            "the display mesh carries no uv data; the channel is the surface class"
        );
    }

    /// The cloud shadow must not dim the scene on average, and it must move at
    /// the wind field's advection speed. Both are measured on the pattern.
    /// The shader must call the per-fragment cloud field on both lit paths.
    ///
    /// A WGSL function nothing calls is the failure mode here: it compiles, the
    /// naga gate passes, and the picture is exactly the old global dimmer. One
    /// call in the BRDF path covers the body and the ground; one in the field
    /// path covers a contour drawn on either.
    #[test]
    fn the_shader_applies_the_cloud_field_per_fragment() {
        assert!(
            SHADER_SOURCE.contains("fn cloud_shadow_at(p: vec3<f32>) -> f32"),
            "the shader must define the cloud field"
        );
        let calls = SHADER_SOURCE
            .matches("cloud_shadow_at(in.world_pos)")
            .count();
        assert_eq!(
            calls, 2,
            "the BRDF path and the data-field path must both apply the cloud \
             shadow at the fragment's own position; found {calls} call(s)"
        );
        // The uniform it reads must exist, or the shader compiles to zero cover
        // and the shadow silently never appears.
        assert!(SHADER_SOURCE.contains("cloud: vec4<f32>"));
        assert!(SHADER_SOURCE.contains("u.cloud.x"));
        // The mean-preserving normalisation is what stops cloud changing the
        // total light. Deleting it would make an overcast sky brighter.
        assert!(SHADER_SOURCE.contains("raw / (1.0 - 0.5 * cover)"));
    }

    #[test]
    fn the_cloud_shadow_preserves_mean_light_and_moves_with_the_wind() {
        let l = crate::viewport::Lighting {
            cloud_cover: 0.8,
            cloud_advection_m_s: 12.0,
            cloud_wavelength_m: 400.0,
            // Along +x. The mean of a sine is only the mean over an exact
            // period when the sample spacing *is* the period; the default
            // bearing is 26.565 deg, so 400 m along +x advances the phase by
            // 0.894 * 2*pi and the sum over it is not a mean at all (measured
            // 0.9747 before this fixture said so).
            cloud_bearing_deg: 0.0,
            ..Default::default()
        };

        // Mean over a whole wavelength, at the wavelength's own resolution.
        let n = 2000;
        let lambda = l.cloud_wavelength_m;
        let mean: f32 = (0..n)
            .map(|i| l.cloud_shadow(lambda * i as f32 / n as f32, 0.0))
            .sum::<f32>()
            / n as f32;
        println!("cloud shadow mean over one wavelength: {mean:.6}");
        assert!(
            (mean - 1.0).abs() < 0.01,
            "cloud cover changed the mean irradiance: {mean}"
        );

        // The pattern moves at `advection` m/s: after one second the minimum has
        // moved by that many metres.
        let sample_min = |t: f32| -> f32 {
            let mut best = (f32::INFINITY, 0.0_f32);
            for i in 0..2000 {
                let x = lambda * i as f32 / 2000.0;
                let mut probe = l;
                probe.time_s = t;
                let v = probe.cloud_shadow(x, 0.0);
                if v < best.0 {
                    best = (v, x);
                }
            }
            best.1
        };
        let x0 = sample_min(0.0);
        let x1 = sample_min(1.0);
        let moved = (x1 - x0).rem_euclid(lambda);
        println!(
            "cloud shadow minimum moves {moved:.2} m in 1 s (advection {:.2} m/s)",
            l.cloud_advection_m_s
        );
        assert!(
            (moved - l.cloud_advection_m_s).abs() < 1.5,
            "the shadow must move at the advection speed: {moved} m/s"
        );
    }

    /// A place and an hour drive the sun direction, and a place the solar
    /// module refuses keeps the typed angles rather than going dark.
    #[test]
    fn a_place_and_an_hour_drive_the_sun() {
        let mut l = crate::viewport::Lighting {
            sun_from_place: Some(blackbird_core::solar::SolarTime {
                latitude_deg: 51.5,
                longitude_deg: 0.0,
                year: 2024,
                month: 6,
                day: 1,
                hour_utc: 12.0,
            }),
            ..Default::default()
        };
        let (az, el) = l.sun_angles();
        // London at local noon in June: high and close to due south.
        assert!(el > 55.0, "elevation {el}");
        assert!((az - 180.0).abs() < 20.0, "azimuth {az}");

        l.sun_from_place = Some(blackbird_core::solar::SolarTime {
            latitude_deg: 200.0, // not a latitude
            ..blackbird_core::solar::SolarTime {
                latitude_deg: 0.0,
                longitude_deg: 0.0,
                year: 2024,
                month: 1,
                day: 1,
                hour_utc: 0.0,
            }
        });
        assert_eq!(l.sun_angles(), (l.sun_azimuth_deg, l.sun_elevation_deg));
    }
}
