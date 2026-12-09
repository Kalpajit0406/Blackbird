//! Blackbird 3D Viewport binary (`blackbird-ui`).

use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::Instant;

use blackbird_core::scene::{AirfoilSource, HeadlineCoefficients, sha256_hex};
use blackbird_core::{Airfoil, CaseScene, RunReceipt};
use blackbird_solvers::{Panel2dConfig, Panel2dResult, solve_airfoil_2d};
use blackbird_ui::camera::OrbitCamera;
use blackbird_ui::mesh_field::{DisplaySnapshot, PickHit, build_display_snapshot, pick_mesh};
use blackbird_ui::viewport::{ViewportCallback, ViewportRenderResources};
use eframe::egui;
use egui_plot::{Line, Plot, PlotPoints};

struct SolveOutput {
    scene_hash: String,
    receipt: RunReceipt,
    panel: Panel2dResult,
    polar: Vec<[f64; 2]>,
    snapshot: Arc<DisplaySnapshot>,
    log_line: String,
}

struct BlackbirdApp {
    airfoil_code: String,
    alpha_deg: f32,
    reynolds: f64,
    mach: f64,
    camera: OrbitCamera,
    show_streamlines: bool,
    show_slice: bool,
    show_wireframe: bool,
    snapshot: Arc<DisplaySnapshot>,
    last_panel: Option<Panel2dResult>,
    polar_points: Vec<[f64; 2]>,
    receipts: Vec<RunReceipt>,
    logs: Vec<String>,
    hover_hit: Option<PickHit>,
    solving: bool,
    rx: Option<mpsc::Receiver<SolveOutput>>,
    snapshot_counter: u64,
    last_frame_ms: f32,
    render_scale: f32,
    screenshot_out: Option<PathBuf>,
    frames_rendered: u32,
    screenshot_requested: bool,
}

impl BlackbirdApp {
    fn new(cc: &eframe::CreationContext<'_>, screenshot_out: Option<PathBuf>) -> Self {
        if let Some(render_state) = &cc.wgpu_render_state {
            let res = ViewportRenderResources::new(&render_state.device, render_state.target_format);
            render_state.renderer.write().callback_resources.insert(res);
        }

        let foil = Airfoil::naca4("0012", 65).expect("NACA 0012");
        let panel = solve_airfoil_2d(&foil, 4.0, &Panel2dConfig::default()).expect("initial solve");
        let snap = Arc::new(build_display_snapshot(1, &foil, &panel, 2.0, 12));
        let mut app = Self {
            airfoil_code: "0012".to_string(),
            alpha_deg: 4.0,
            reynolds: 1_000_000.0,
            mach: 0.0,
            camera: OrbitCamera::default(),
            show_streamlines: true,
            show_slice: true,
            show_wireframe: false,
            snapshot: snap,
            last_panel: Some(panel.clone()),
            polar_points: vec![[4.0, panel.cl]],
            receipts: Vec::new(),
            logs: vec!["Initialized Blackbird 3D viewport (NACA 0012, alpha=4.0 deg)".to_string()],
            hover_hit: None,
            solving: false,
            rx: None,
            snapshot_counter: 1,
            last_frame_ms: 16.0,
            render_scale: 1.0,
            screenshot_out,
            frames_rendered: 0,
            screenshot_requested: false,
        };
        app.trigger_solve();
        app
    }

    fn trigger_solve(&mut self) {
        if self.solving {
            return;
        }
        self.solving = true;
        self.snapshot_counter += 1;
        let ver = self.snapshot_counter;
        let code = self.airfoil_code.clone();
        let alpha = self.alpha_deg as f64;
        let re = self.reynolds;
        let mach = self.mach;
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);

        std::thread::spawn(move || {
            let scene = CaseScene {
                schema_version: "0.1.0".to_string(),
                case_name: format!("ui_naca_{code}"),
                seed: 0,
                airfoil: Some(AirfoilSource::Naca4 { code: code.clone() }),
                operating_point: blackbird_core::OperatingPoint {
                    angle_of_attack_deg: alpha,
                    reynolds_number: re,
                    mach,
                    n_crit: 9.0,
                },
                atmosphere: Default::default(),
                solver: Default::default(),
            };
            let scene_hash = scene.canonical_hash().unwrap_or_default();
            if let Ok(foil) = Airfoil::naca4(&code, 65) {
                let cfg = Panel2dConfig {
                    reynolds: re,
                    mach,
                    ..Default::default()
                };
                if let Ok(panel) = solve_airfoil_2d(&foil, alpha, &cfg) {
                    let mut polar = Vec::new();
                    for a in [-2, 0, 2, 4, 6, 8, 10] {
                        if let Ok(p) = solve_airfoil_2d(&foil, a as f64, &cfg) {
                            polar.push([a as f64, p.cl]);
                        }
                    }
                    let snap = Arc::new(build_display_snapshot(ver, &foil, &panel, 2.0, 12));
                    let results_hash = sha256_hex(
                        serde_json::to_vec(&panel).unwrap_or_default().as_slice(),
                    );
                    let receipt = RunReceipt {
                        run_id: format!("ui-{}", &scene_hash[..10]),
                        scene_hash: scene_hash.clone(),
                        solver: "panel_2d".to_string(),
                        solver_version: env!("CARGO_PKG_VERSION").to_string(),
                        seed: 0,
                        host_gpu: "eframe-wgpu".to_string(),
                        status: "completed".to_string(),
                        results_hash,
                        headline_coefficients: HeadlineCoefficients {
                            cl: panel.cl,
                            cd: panel.cd,
                            cm: panel.cm_quarter_chord,
                            attached_flow: panel.attached_flow,
                        },
                    };
                    let log_line = format!(
                        "Solved NACA {code} alpha={alpha:.1} Cl={:.4} Cd={:.5} hash={}",
                        panel.cl,
                        panel.cd,
                        &scene_hash[..10]
                    );
                    let _ = tx.send(SolveOutput {
                        scene_hash,
                        receipt,
                        panel,
                        polar,
                        snapshot: snap,
                        log_line,
                    });
                }
            }
        });
    }
}

impl eframe::App for BlackbirdApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let t0 = Instant::now();
        let ctx = ui.ctx().clone();

        // Poll worker solve result
        if let Some(rx) = &self.rx {
            if let Ok(out) = rx.try_recv() {
                self.snapshot = out.snapshot;
                self.last_panel = Some(out.panel);
                self.polar_points = out.polar;
                self.logs.push(format!("{} (scene {})", out.log_line, &out.scene_hash[..10]));
                self.receipts.push(out.receipt);
                self.solving = false;
                self.rx = None;
                ctx.request_repaint();
            }
        }

        egui::Panel::left("controls_panel").default_size(270.0).show(ui, |ui| {
            ui.heading("Blackbird Case");
            ui.horizontal(|ui| {
                ui.label("NACA 4-digit:");
                ui.text_edit_singleline(&mut self.airfoil_code);
            });
            ui.add(egui::Slider::new(&mut self.alpha_deg, -4.0..=12.0).text("Alpha [deg]"));
            ui.add(egui::Slider::new(&mut self.reynolds, 200_000.0..=6_000_000.0).logarithmic(true).text("Re"));
            ui.add(egui::Slider::new(&mut self.mach, 0.0..=0.6).text("Mach"));
            if ui.button(if self.solving { "Solving..." } else { "Run Case" }).clicked() {
                self.trigger_solve();
            }
            ui.separator();
            ui.checkbox(&mut self.show_streamlines, "Streamlines (RK2 quads)");
            ui.checkbox(&mut self.show_slice, "Mid-span velocity slice");
            ui.checkbox(&mut self.show_wireframe, "Wireframe");
            if ui.button("Frame Model (F)").clicked() {
                self.camera.frame_bounds(self.snapshot.bbox_min, self.snapshot.bbox_max);
            }
            ui.label(format!("Frame: {:.1} ms (scale {:.2}x)", self.last_frame_ms, self.render_scale));
            if let Some(p) = &self.last_panel {
                ui.separator();
                ui.label(format!("Cl = {:.4}", p.cl));
                ui.label(format!("Cd = {:.5}", p.cd));
                ui.label(format!("Cm = {:.4}", p.cm_quarter_chord));
                ui.label(format!("Attached = {}", p.attached_flow));
            }
            if let Some(hit) = &self.hover_hit {
                ui.separator();
                ui.label(format!("Pick Cp = {:.3} | |V|/Vinf = {:.3}", hit.cp, hit.speed));
            }
        });

        egui::Panel::bottom("results_panel").default_size(180.0).show(ui, |ui| {
            ui.columns(2, |cols| {
                cols[0].heading("Polar (Cl vs alpha)");
                let pts: PlotPoints<'_> = self.polar_points.iter().map(|p| [p[0], p[1]]).collect();
                Plot::new("polar_plot").height(135.0).show(&mut cols[0], |plot_ui| {
                    plot_ui.line(Line::new("Cl", pts));
                });
                cols[1].heading("Receipts & Logs");
                egui::ScrollArea::vertical().max_height(135.0).show(&mut cols[1], |ui| {
                    for line in self.logs.iter().rev().take(12) {
                        ui.label(line);
                    }
                });
            });
        });

        egui::CentralPanel::default().show(ui, |ui| {
            let avail = ui.available_size();
            let (rect, response) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());

            if response.dragged_by(egui::PointerButton::Primary) {
                let d = response.drag_delta();
                if ui.input(|i| i.modifiers.shift) {
                    self.camera.pan(d.x, d.y);
                } else {
                    self.camera.orbit(d.x, d.y);
                }
                ctx.request_repaint();
            }
            if response.dragged_by(egui::PointerButton::Secondary) {
                let d = response.drag_delta();
                self.camera.pan(d.x, d.y);
                ctx.request_repaint();
            }
            if response.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll.abs() > 0.01 {
                    self.camera.dolly(scroll);
                    ctx.request_repaint();
                }
                if let Some(pos) = response.hover_pos() {
                    let u = ((pos.x - rect.min.x) / rect.width().max(1.0)).clamp(0.0, 1.0);
                    let v = ((pos.y - rect.min.y) / rect.height().max(1.0)).clamp(0.0, 1.0);
                    let aspect = rect.width() / rect.height().max(1.0);
                    let (ro, rd) = self.camera.ray_from_uv(u, v, aspect);
                    self.hover_hit = pick_mesh(&self.snapshot, ro, rd);
                }
            }
            if ui.input(|i| i.key_pressed(egui::Key::F)) {
                self.camera.frame_bounds(self.snapshot.bbox_min, self.snapshot.bbox_max);
                ctx.request_repaint();
            }

            let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
            let ppp = ctx.pixels_per_point();
            let vp_px = [
                (rect.width() * ppp * self.render_scale).max(1.0) as u32,
                (rect.height() * ppp * self.render_scale).max(1.0) as u32,
            ];
            let cb = egui_wgpu::Callback::new_paint_callback(
                rect,
                ViewportCallback {
                    camera: self.camera,
                    aspect,
                    snapshot: self.snapshot.clone(),
                    show_streamlines: self.show_streamlines,
                    show_slice: self.show_slice,
                    show_wireframe: self.show_wireframe,
                    viewport_px: vp_px,
                },
            );
            ui.painter().add(cb);

            if let Some(hit) = &self.hover_hit {
                egui::Tooltip::always_open(
                    ctx.clone(),
                    ui.layer_id(),
                    egui::Id::unique("pick_tooltip"),
                    egui::PopupAnchor::Pointer,
                )
                .show(|ui| {
                    ui.label(format!("Cp = {:.3}\n|V|/Vinf = {:.3}", hit.cp, hit.speed));
                });
            }
        });

        self.last_frame_ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.render_scale = if self.last_frame_ms > 33.0 { 0.75 } else { 1.0 };
        self.frames_rendered += 1;

        if let Some(out_path) = self.screenshot_out.clone() {
            if !self.screenshot_requested && !self.solving && self.frames_rendered >= 4 {
                self.screenshot_requested = true;
                let ctx_c = ctx.clone();
                let cb = egui::ScreenshotCallback::new(move |image: Arc<egui::ColorImage>| {
                    if let Some(parent) = out_path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let _ = write_rgba_png(
                        &out_path,
                        image.resolution()[0],
                        image.resolution()[1],
                        bytemuck::cast_slice(image.pixels()),
                    );
                    ctx_c.send_viewport_cmd(egui::ViewportCommand::Close);
                });
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(cb));
            }
        }
    }
}

/// Writes an uncompressed 8-bit RGBA PNG (zero external image-crate dependency).
fn write_rgba_png(path: &PathBuf, width: usize, height: usize, rgba: &[u8]) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(rgba.len() + 256);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_png_chunk(&mut out, b"IHDR", &ihdr);

    let row_bytes = width * 4 + 1;
    let mut raw = Vec::with_capacity(row_bytes * height);
    for y in 0..height {
        raw.push(0); // filter type 0
        raw.extend_from_slice(&rgba[y * width * 4..(y + 1) * width * 4]);
    }
    let zlib = zlib_stored(&raw);
    push_png_chunk(&mut out, b"IDAT", &zlib);
    push_png_chunk(&mut out, b"IEND", &[]);
    std::fs::write(path, out)
}

fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 64);
    out.extend_from_slice(&[0x78, 0x01]); // zlib header
    let chunks: Vec<&[u8]> = data.chunks(65535).collect();
    for (idx, chunk) in chunks.iter().enumerate() {
        let is_last = if idx + 1 == chunks.len() { 1u8 } else { 0u8 };
        out.push(is_last);
        let len = chunk.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    let adler = adler32(data);
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn push_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_in = Vec::with_capacity(4 + data.len());
    crc_in.extend_from_slice(kind);
    crc_in.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_in).to_be_bytes());
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn main() -> eframe::Result<()> {
    let mut screenshot_out = None;
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--screenshot-out") {
        if let Some(p) = args.get(pos + 1) {
            screenshot_out = Some(PathBuf::from(p));
        }
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1200.0, 760.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Project Blackbird — 3D Aerodynamics Viewport",
        options,
        Box::new(move |cc| Ok(Box::new(BlackbirdApp::new(cc, screenshot_out)))),
    )
}
