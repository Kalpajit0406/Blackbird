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
}

const SHADOW_RES: u32 = 2048;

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
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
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
        }
    }
}

impl Lighting {
    /// Unit vector pointing from the surface toward the sun.
    pub fn sun_direction(&self) -> glam::Vec3 {
        let az = self.sun_azimuth_deg.to_radians();
        let el = self.sun_elevation_deg.clamp(-90.0, 90.0).to_radians();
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

    fn uniform_pbr_mode(&self) -> [f32; 4] {
        [
            if self.pbr_enabled { 1.0 } else { 0.0 },
            self.sun_intensity,
            self.env_intensity,
            self.shadow_strength,
        ]
    }
}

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
        let light_dir = self.lighting.sun_direction();
        // Union the ground receiver into the light frustum. Without this the
        // shadow map covered only the model's own box, so the ground quad
        // sampled outside [0,1] (clamped) and anything beyond the silhouette
        // read as fully shadowed rather than lit.
        let (ground_lo, ground_hi) =
            crate::mesh_field::ground_receiver_bounds(self.snapshot.bbox_min, self.snapshot.bbox_max);
        let shadow_lo = self.snapshot.bbox_min.min(ground_lo);
        let shadow_hi = self.snapshot.bbox_max.max(ground_hi);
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

            if self.show_grid {
                if let Some(vb) = &res.grid_vbuf {
                    if res.grid_vcount > 0 {
                        pass.set_pipeline(&res.ribbon_pipeline);
                        pass.set_vertex_buffer(0, vb.slice(..));
                        pass.draw(0..res.grid_vcount, 0..1);
                    }
                }
            }

            if let (Some(vb), Some(ib)) = (&res.mesh_vbuf, &res.mesh_ibuf) {
                if res.mesh_icount > 0 {
                    pass.set_pipeline(&res.mesh_pipeline);
                    pass.set_vertex_buffer(0, vb.slice(..));
                    pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..res.mesh_icount, 0, 0..1);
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
}
