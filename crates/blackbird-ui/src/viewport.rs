//! `egui_wgpu::Callback` 3D viewport renderer sharing `eframe`'s single wgpu device/queue/surface.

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
    flags: [f32; 4],
}

pub struct ViewportRenderResources {
    mesh_pipeline: wgpu::RenderPipeline,
    ribbon_pipeline: wgpu::RenderPipeline,
    slice_pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    depth_tex: Option<(u32, u32, wgpu::TextureView)>,
    uploaded_version: u64,
    mesh_vbuf: Option<wgpu::Buffer>,
    mesh_ibuf: Option<wgpu::Buffer>,
    mesh_icount: u32,
    wire_vbuf: Option<wgpu::Buffer>,
    wire_vcount: u32,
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

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blackbird_ui_bgl"),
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

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("blackbird_ui_uniforms"),
            contents: bytemuck::bytes_of(&Uniforms {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                eye_pos: [0.0, 0.0, 3.0, 1.0],
                flags: [0.006, 0.0, 0.0, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blackbird_ui_bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blackbird_ui_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let mesh_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<MeshVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 24, shader_location: 2 },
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
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let slice_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blackbird_slice_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                buffers: &[Some(mesh_layout)],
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
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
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
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            mesh_pipeline,
            ribbon_pipeline,
            slice_pipeline,
            uniform_buf,
            uniform_bg,
            depth_tex: None,
            uploaded_version: 0,
            mesh_vbuf: None,
            mesh_ibuf: None,
            mesh_icount: 0,
            wire_vbuf: None,
            wire_vcount: 0,
            stream_vbuf: None,
            stream_vcount: 0,
            slice_vbuf: None,
            slice_ibuf: None,
            slice_icount: 0,
        }
    }

    fn ensure_depth(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        let needs = self
            .depth_tex
            .as_ref()
            .is_none_or(|(dw, dh, _)| *dw != w || *dh != h);
        if needs {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("blackbird_ui_depth"),
                size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth24Plus,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.depth_tex = Some((w, h, view));
        }
    }

    fn upload_snapshot_if_needed(&mut self, device: &wgpu::Device, snap: &DisplaySnapshot) {
        if self.uploaded_version == snap.version {
            return;
        }
        self.mesh_vbuf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh_vbuf"),
            contents: bytemuck::cast_slice(&snap.mesh_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        }));
        self.mesh_ibuf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh_ibuf"),
            contents: bytemuck::cast_slice(&snap.mesh_indices),
            usage: wgpu::BufferUsages::INDEX,
        }));
        self.mesh_icount = snap.mesh_indices.len() as u32;

        self.wire_vbuf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wire_vbuf"),
            contents: bytemuck::cast_slice(&snap.wire_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        }));
        self.wire_vcount = snap.wire_vertices.len() as u32;

        self.stream_vbuf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stream_vbuf"),
            contents: bytemuck::cast_slice(&snap.stream_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        }));
        self.stream_vcount = snap.stream_vertices.len() as u32;

        self.slice_vbuf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("slice_vbuf"),
            contents: bytemuck::cast_slice(&snap.slice_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        }));
        self.slice_ibuf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("slice_ibuf"),
            contents: bytemuck::cast_slice(&snap.slice_indices),
            usage: wgpu::BufferUsages::INDEX,
        }));
        self.slice_icount = snap.slice_indices.len() as u32;

        self.uploaded_version = snap.version;
    }
}

pub struct ViewportCallback {
    pub camera: OrbitCamera,
    pub aspect: f32,
    pub snapshot: Arc<DisplaySnapshot>,
    pub show_streamlines: bool,
    pub show_slice: bool,
    pub show_wireframe: bool,
    pub viewport_px: [u32; 2],
}

impl egui_wgpu::CallbackTrait for ViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<ViewportRenderResources>() else {
            return Vec::new();
        };
        res.ensure_depth(device, self.viewport_px[0], self.viewport_px[1]);
        res.upload_snapshot_if_needed(device, &self.snapshot);

        let vp = self.camera.view_proj(self.aspect);
        let eye = self.camera.eye();
        let uniforms = Uniforms {
            view_proj: vp.to_cols_array_2d(),
            eye_pos: [eye.x, eye.y, eye.z, 1.0],
            flags: [0.006, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&res.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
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

        render_pass.set_bind_group(0, &res.uniform_bg, &[]);

        if let (Some(vb), Some(ib)) = (&res.mesh_vbuf, &res.mesh_ibuf) {
            if res.mesh_icount > 0 {
                render_pass.set_pipeline(&res.mesh_pipeline);
                render_pass.set_vertex_buffer(0, vb.slice(..));
                render_pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                render_pass.draw_indexed(0..res.mesh_icount, 0, 0..1);
            }
        }

        if self.show_wireframe {
            if let Some(vb) = &res.wire_vbuf {
                if res.wire_vcount > 0 {
                    render_pass.set_pipeline(&res.ribbon_pipeline);
                    render_pass.set_vertex_buffer(0, vb.slice(..));
                    render_pass.draw(0..res.wire_vcount, 0..1);
                }
            }
        }

        if self.show_streamlines {
            if let Some(vb) = &res.stream_vbuf {
                if res.stream_vcount > 0 {
                    render_pass.set_pipeline(&res.ribbon_pipeline);
                    render_pass.set_vertex_buffer(0, vb.slice(..));
                    render_pass.draw(0..res.stream_vcount, 0..1);
                }
            }
        }

        if self.show_slice {
            if let (Some(vb), Some(ib)) = (&res.slice_vbuf, &res.slice_ibuf) {
                if res.slice_icount > 0 {
                    render_pass.set_pipeline(&res.slice_pipeline);
                    render_pass.set_vertex_buffer(0, vb.slice(..));
                    render_pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    render_pass.draw_indexed(0..res.slice_icount, 0, 0..1);
                }
            }
        }
    }
}
