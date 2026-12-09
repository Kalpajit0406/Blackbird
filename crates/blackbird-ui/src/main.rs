//! Blackbird 3D Viewport binary (`blackbird-ui`).
//!
//! The UI shows a saved run. It opens a run file made by
//! `blackbird run` (receipt plus results) and shows the receipt in
//! the case tree and the saved pressure and streamline lines in the
//! 2D views. With no run file it shows the first-flight scene
//! (NACA 0012, alpha 4 deg) as a display mesh only. The UI holds no
//! solver logic: it never calls a solver and never makes a receipt.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use blackbird_core::{Airfoil, CaseScene, RunReceipt};
use blackbird_ui::camera::OrbitCamera;
use blackbird_ui::mesh_field::{DisplaySnapshot, PickHit, build_display_snapshot, pick_mesh};
use blackbird_ui::run_file::{SavedRun, case_tree_lines, load_run_file};
use blackbird_ui::viewport::{ViewportCallback, ViewportRenderResources};
use eframe::egui;
use egui_plot::{Line, Plot, PlotPoints};

/// The built-in first-flight scene, shown when no run file is open.
/// Display only: no solve is run for it.
fn first_flight_scene() -> CaseScene {
    serde_json::from_str(include_str!("../../../crates/blackbird-core/templates/first_flight_naca0012.json"))
        .expect("first-flight template must parse")
}

/// Builds the display mesh for the first-flight scene from its saved
/// geometry. The pressure colours come from a zero-alpha panel
/// result stored in the scene file set; when that data is absent the
/// mesh shows with no pressure colour. This path renders geometry
/// only and writes no receipt.
fn first_flight_snapshot() -> (Arc<DisplaySnapshot>, CaseScene) {
    let scene = first_flight_scene();
    let foil = Airfoil::naca4("0012", 65).expect("NACA 0012");
    // Empty pressure data: the snapshot builder falls back to Cp = 0.
    let empty_panel = blackbird_solvers::Panel2dResult {
        alpha_deg: scene.operating_point.angle_of_attack_deg,
        cl: 0.0,
        cd: 0.0,
        cm_quarter_chord: 0.0,
        cl_inviscid: 0.0,
        x_tr_upper: 0.0,
        x_tr_lower: 0.0,
        attached_flow: true,
        stall_warning: None,
        m_cr: 0.0,
        m_dd: 0.0,
        cd_wave: 0.0,
        separation_x: None,
        kirchhoff_f: 0.0,
        viscous_iterations: 0,
        cp_surface: Vec::new(),
    };
    let snap = Arc::new(build_display_snapshot(
        1,
        &foil,
        &empty_panel,
        2.0,
        12,
    ));
    (snap, scene)
}

struct BlackbirdApp {
    /// The open saved run, if any. Drives the case tree and views.
    run: Option<SavedRun>,
    /// The built-in first-flight scene, shown before any run opens.
    demo_scene: CaseScene,
    camera: OrbitCamera,
    show_streamlines: bool,
    show_slice: bool,
    show_wireframe: bool,
    show_contour: bool,
    show_run_streamlines: bool,
    snapshot: Arc<DisplaySnapshot>,
    logs: Vec<String>,
    hover_hit: Option<PickHit>,
    last_frame_ms: f32,
    render_scale: f32,
    screenshot_out: Option<PathBuf>,
    frames_rendered: u32,
    screenshot_requested: bool,
    /// Text field for the run-file path (Open Run box).
    run_path_text: String,
}

impl BlackbirdApp {
    fn new(
        cc: &eframe::CreationContext<'_>,
        screenshot_out: Option<PathBuf>,
        run_path: Option<PathBuf>,
    ) -> Self {
        if let Some(render_state) = &cc.wgpu_render_state {
            let res = ViewportRenderResources::new(&render_state.device, render_state.target_format);
            render_state.renderer.write().callback_resources.insert(res);
        }

        let (snap, demo_scene) = first_flight_snapshot();
        let mut app = Self {
            run: None,
            demo_scene,
            camera: OrbitCamera::default(),
            show_streamlines: true,
            show_slice: true,
            show_wireframe: false,
            show_contour: true,
            show_run_streamlines: true,
            snapshot: snap,
            logs: vec!["Opened Blackbird viewport. No run file open; showing the first-flight scene (display mesh only, no solve).".to_string()],
            hover_hit: None,
            last_frame_ms: 16.0,
            render_scale: 1.0,
            screenshot_out,
            frames_rendered: 0,
            screenshot_requested: false,
            run_path_text: run_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
        };

        if let Some(path) = &run_path {
            app.open_run_file(path);
        }
        app
    }

    /// Opens a saved run file. On success the case tree, receipt,
    /// and 2D views switch to that run. On failure the current view
    /// stays and the reason goes to the log. No solve is run.
    fn open_run_file(&mut self, path: &std::path::Path) {
        match load_run_file(path) {
            Ok(run) => {
                let rid = run.receipt.run_id.clone();
                let cp = run.cp_surface.len();
                let st = run.streamlines.len();
                self.logs.push(format!(
                    "Opened run {} from {} (solver {}, Cp points {}, streamline points {})",
                    rid,
                    path.display(),
                    run.receipt.solver,
                    cp,
                    st
                ));
                self.run = Some(run);
            }
            Err(e) => {
                self.logs
                    .push(format!("Could not open run file {}: {e}", path.display()));
            }
        }
    }

    /// The receipt shown in the case tree: the saved run's receipt,
    /// or none before a run opens.
    fn shown_receipt(&self) -> Option<&RunReceipt> {
        self.run.as_ref().map(|r| &r.receipt)
    }
}

impl eframe::App for BlackbirdApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let t0 = Instant::now();
        let ctx = ui.ctx().clone();

        egui::Panel::left("controls_panel").default_size(270.0).show(ui, |ui| {
            ui.heading("Blackbird Case");
            ui.separator();
            // Case tree: scene, solver, results. Units on every field.
            ui.label("Scene");
            let op = &self.demo_scene.operating_point;
            ui.label(format!("  {} (solver {})", self.demo_scene.case_name, self.demo_scene.solver.name()));
            ui.label(format!("  Alpha {:.2} deg | Re {:.2} | Mach {:.2} | n_crit {:.1}", op.angle_of_attack_deg, op.reynolds_number, op.mach, op.n_crit));
            if let Some(run) = &self.run {
                ui.label(format!("  Run file: {}", run.source));
            } else {
                ui.label("  Run file: none open");
            }
            ui.separator();
            ui.label("Open a saved run");
            ui.horizontal(|ui| {
                ui.text_edit_singleline(&mut self.run_path_text);
                if ui.button("Open Run").clicked() {
                    let p = PathBuf::from(self.run_path_text.trim());
                    if !p.as_os_str().is_empty() {
                        self.open_run_file(&p);
                    }
                }
            });
            ui.label("Saved by: blackbird run case.json > run.json");
            ui.separator();
            ui.label("Results (saved receipt)");
            if let Some(r) = self.shown_receipt() {
                let h = &r.headline_coefficients;
                ui.label(format!("  Cl {:.4}", h.cl));
                ui.label(format!("  Cd {:.5}", h.cd));
                ui.label(format!("  Cm {:.4}", h.cm));
                ui.label(format!("  Attached: {}", h.attached_flow));
                ui.label(format!("  Status: {}", r.status));
            } else {
                ui.label("  No run open. Open a saved run to see its receipt.");
            }
            ui.separator();
            ui.label("View");
            ui.checkbox(&mut self.show_streamlines, "Streamlines (RK2 quads)");
            ui.checkbox(&mut self.show_slice, "Mid-span velocity slice");
            ui.checkbox(&mut self.show_wireframe, "Wireframe");
            ui.checkbox(&mut self.show_contour, "Pressure contour (saved Cp)");
            ui.checkbox(&mut self.show_run_streamlines, "Streamlines (saved run)");
            if ui.button("Frame Model (F)").clicked() {
                self.camera.frame_bounds(self.snapshot.bbox_min, self.snapshot.bbox_max);
            }
            ui.label(format!("Frame: {:.1} ms (scale {:.2}x)", self.last_frame_ms, self.render_scale));
            if let Some(hit) = &self.hover_hit {
                ui.separator();
                ui.label(format!("Pick Cp = {:.3} | |V|/Vinf = {:.3}", hit.cp, hit.speed));
            }
        });

        egui::Panel::bottom("results_panel").default_size(180.0).show(ui, |ui| {
            ui.columns(2, |cols| {
                cols[0].heading("Saved run: Cp and streamlines");
                if self.show_contour || self.show_run_streamlines {
                    let mut drew = false;
                    if self.show_contour {
                        if let Some(run) = &self.run {
                            if !run.cp_surface.is_empty() {
                                let pts: PlotPoints<'_> =
                                    run.cp_surface.iter().map(|p| [p.x, p.cp]).collect();
                                Plot::new("cp_plot").height(135.0).show(&mut cols[0], |plot_ui| {
                                    plot_ui.line(Line::new("Cp", pts));
                                });
                                drew = true;
                            }
                        }
                    }
                    if self.show_run_streamlines {
                        if let Some(run) = &self.run {
                            if !run.streamlines.is_empty() {
                                let pts: PlotPoints<'_> =
                                    run.streamlines.iter().map(|p| [p.x, p.y]).collect();
                                Plot::new("stream_plot").height(135.0).show(&mut cols[0], |plot_ui| {
                                    plot_ui.line(Line::new("streamline", pts));
                                });
                                drew = true;
                            }
                        }
                    }
                    if !drew {
                        cols[0].label("No saved surface data in this run (panel runs only).");
                    }
                } else {
                    cols[0].label("Contour and streamline views are off.");
                }
                cols[1].heading("Run receipt & Logs");
                egui::ScrollArea::vertical().max_height(135.0).show(&mut cols[1], |ui| {
                    if let Some(run) = &self.run {
                        for line in case_tree_lines(run) {
                            ui.label(line);
                        }
                        ui.separator();
                    }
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
            if !self.screenshot_requested && self.frames_rendered >= 4 {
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
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);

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
    let mut run_path = None;
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--screenshot-out") {
        if let Some(p) = args.get(pos + 1) {
            screenshot_out = Some(PathBuf::from(p));
        }
    }
    if let Some(pos) = args.iter().position(|a| a == "--run") {
        if let Some(p) = args.get(pos + 1) {
            run_path = Some(PathBuf::from(p));
        }
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1000.0, 650.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Project Blackbird — 3D Aerodynamics Viewport",
        options,
        Box::new(move |cc| Ok(Box::new(BlackbirdApp::new(cc, screenshot_out, run_path)))),
    )
}

#[cfg(test)]
mod png_tests {
    use super::*;

    #[test]
    fn png_writer_emits_real_png_signature() {
        let dir = std::env::temp_dir();
        let path = dir.join("blackbird_png_sig_test.png");
        let rgba = [255u8, 0, 0, 255];
        write_rgba_png(&path, 1, 1, &rgba).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[0..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
        assert_eq!(&bytes[12..16], b"IHDR");
        let _ = std::fs::remove_file(&path);
    }
}
