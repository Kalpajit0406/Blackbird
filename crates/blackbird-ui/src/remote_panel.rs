//! Remote jobs panel: a GUI view over `blackbird-remote`.
//!
//! Every network call goes through `WorkerClient` (the same client the CLI
//! and MCP tools use), every submission runs the same local preflight the CLI
//! does before anything is sent, and every returned result is verified with
//! `verify_result_bundle` (which quarantines a mismatch and names the file).
//! The bearer token is read from the named environment variable; it is never
//! stored in the panel state, shown, or logged.
//!
//! Actions run on a short-lived thread so the UI frame loop never blocks on a
//! network call; the panel polls the channel once per frame. Synchronous
//! `*_sync` methods are the same operations without the thread, for tests and
//! the `--phase3-probe` harness.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};

use blackbird_remote::{
    generate_colab_notebook, notebook_json, token_from_env, validate_notebook, verify_result_bundle,
    CaseBundle, ResultBundle, VerificationReport, WorkerClient, DEFAULT_TOKEN_ENV, HONEST_LIMITS,
};
use eframe::egui;
use serde_json::Value;

#[derive(Debug, Clone, PartialEq)]
pub struct JobRow {
    pub job_id: String,
    pub status: String,
    pub progress: f32,
    pub solver: String,
    pub scene_hash: String,
}

#[derive(Debug, Clone)]
pub struct VerifiedResult {
    pub job_id: String,
    pub bundle: ResultBundle,
    pub verification: VerificationReport,
    pub saved_path: Option<PathBuf>,
    pub raw: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ActionKind {
    Health,
    Jobs,
    Submit,
    Status,
    Cancel,
    Result,
    Notebook,
}

impl ActionKind {
    fn label(&self) -> &'static str {
        match self {
            ActionKind::Health => "checking worker health",
            ActionKind::Jobs => "reading jobs",
            ActionKind::Submit => "submitting scene",
            ActionKind::Status => "reading job status",
            ActionKind::Cancel => "cancelling job",
            ActionKind::Result => "fetching and verifying result",
            ActionKind::Notebook => "generating Colab notebook",
        }
    }
}

enum PanelUpdate {
    Health(Result<Value, String>),
    Jobs(Result<Value, String>),
    Submit(Result<String, String>),
    Status(Result<Value, String>),
    Cancel(Result<Value, String>),
    Result(Box<Result<VerifiedResult, String>>),
    Notebook(Result<PathBuf, String>),
}

pub struct RemotePanel {
    pub url: String,
    pub token_env: String,
    pub scene_path: String,
    pub out_dir: String,
    pub notebook_out: String,
    pub health: Option<Value>,
    pub health_error: Option<String>,
    pub jobs: Vec<JobRow>,
    pub queue_depth: Option<u64>,
    pub selected_job: String,
    pub job_status: Option<Value>,
    pub progress: f32,
    pub verified: Option<VerifiedResult>,
    pub verification_error: Option<String>,
    pub error: Option<String>,
    pub status_text: String,
    pub log: Vec<String>,
    /// The frame loop asks for a repaint while true.
    pub busy: bool,
    busy_action: Option<(ActionKind, Receiver<PanelUpdate>)>,
    pub notebook_validation: Option<String>,
    pub honesty_text: String,
    /// Optional first-show window position (the phase-3 probe tiles windows
    /// with it; interactive use keeps egui's default placement).
    pub window_pos: Option<[f32; 2]>,
}

impl Default for RemotePanel {
    fn default() -> Self {
        Self::new()
    }
}

impl RemotePanel {
    pub fn new() -> Self {
        Self {
            url: "http://127.0.0.1:7841".to_string(),
            token_env: DEFAULT_TOKEN_ENV.to_string(),
            scene_path: String::new(),
            out_dir: ".blackbird/remote".to_string(),
            notebook_out: String::new(),
            health: None,
            health_error: None,
            jobs: Vec::new(),
            queue_depth: None,
            selected_job: String::new(),
            job_status: None,
            progress: 0.0,
            verified: None,
            verification_error: None,
            error: None,
            status_text: "Idle. Check health, refresh jobs, or submit a scene.".to_string(),
            log: Vec::new(),
            busy: false,
            busy_action: None,
            notebook_validation: None,
            honesty_text: HONEST_LIMITS.to_string(),
            window_pos: None,
        }
    }

    fn push_log(&mut self, line: String) {
        self.log.push(line);
        if self.log.len() > 64 {
            let drop = self.log.len() - 64;
            self.log.drain(0..drop);
        }
    }

    fn apply_update(&mut self, update: PanelUpdate) {
        match update {
            PanelUpdate::Health(res) => match res {
                Ok(v) => {
                    self.health = Some(v);
                    self.health_error = None;
                    self.status_text = "Worker health: ok".to_string();
                }
                Err(e) => {
                    self.health = None;
                    self.health_error = Some(e.clone());
                    self.status_text = format!("Worker health failed: {e}");
                }
            },
            PanelUpdate::Jobs(res) => match res {
                Ok(v) => {
                    self.jobs = parse_job_rows(&v);
                    self.queue_depth = v.get("queue_depth").and_then(Value::as_u64);
                    if self.selected_job.is_empty() {
                        if let Some(j) = self.jobs.first() {
                            self.selected_job = j.job_id.clone();
                        }
                    }
                    self.error = None;
                    self.status_text = format!("{} job(s) on worker", self.jobs.len());
                }
                Err(e) => {
                    self.error = Some(format!("jobs: {e}"));
                    self.status_text = self.error.clone().unwrap_or_default();
                }
            },
            PanelUpdate::Submit(res) => match res {
                Ok(job_id) => {
                    self.selected_job = job_id.clone();
                    self.job_status = None;
                    self.progress = 0.0;
                    self.verified = None;
                    self.verification_error = None;
                    self.error = None;
                    self.status_text = format!("submitted job {job_id}");
                    self.push_log(format!("submitted job {job_id}"));
                }
                Err(e) => {
                    self.error = Some(format!("submit: {e}"));
                    self.status_text = self.error.clone().unwrap_or_default();
                    self.push_log(format!("submit refused: {e}"));
                }
            },
            PanelUpdate::Status(res) => match res {
                Ok(v) => {
                    self.progress = v
                        .get("progress")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0) as f32;
                    let state = v
                        .get("status")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_string();
                    let err = v.get("error").and_then(Value::as_str);
                    if let Some(row) = self
                        .jobs
                        .iter_mut()
                        .find(|r| r.job_id == self.selected_job)
                    {
                        row.status = state.clone();
                        row.progress = self.progress;
                    }
                    self.status_text = match err {
                        Some(e) => format!("job {}: {state} ({e})", self.selected_job),
                        None => format!("job {}: {state} {:.0}%", self.selected_job, self.progress * 100.0),
                    };
                    self.job_status = Some(v);
                    self.error = None;
                }
                Err(e) => {
                    self.error = Some(format!("status: {e}"));
                    self.status_text = self.error.clone().unwrap_or_default();
                }
            },
            PanelUpdate::Cancel(res) => match res {
                Ok(v) => {
                    self.status_text = format!(
                        "cancel requested for {}: {}",
                        self.selected_job,
                        v.get("status").and_then(Value::as_str).unwrap_or("unknown")
                    );
                    self.push_log(self.status_text.clone());
                    self.error = None;
                }
                Err(e) => {
                    self.error = Some(format!("cancel: {e}"));
                    self.status_text = self.error.clone().unwrap_or_default();
                    self.push_log(self.status_text.clone());
                }
            },
            PanelUpdate::Result(res) => match *res {
                Ok(r) => {
                    self.status_text = format!(
                        "job {} VERIFIED: results_hash {} ({} artifact(s))",
                        r.job_id,
                        r.verification.results_hash,
                        r.verification.artifacts.len()
                    );
                    self.push_log(self.status_text.clone());
                    self.verified = Some(r);
                    self.verification_error = None;
                    self.error = None;
                }
                Err(e) => {
                    self.verified = None;
                    self.verification_error = Some(e.clone());
                    self.status_text = format!("result REFUSED: {e}");
                    self.push_log(self.status_text.clone());
                    self.error = None;
                }
            },
            PanelUpdate::Notebook(res) => match res {
                Ok(path) => {
                    self.status_text = format!("Colab notebook written to {}", path.display());
                    self.push_log(self.status_text.clone());
                    self.error = None;
                }
                Err(e) => {
                    self.error = Some(format!("notebook: {e}"));
                    self.status_text = self.error.clone().unwrap_or_default();
                    self.push_log(self.status_text.clone());
                }
            },
        }
    }

    fn start<F>(&mut self, kind: ActionKind, job: F)
    where
        F: FnOnce() -> PanelUpdate + Send + 'static,
    {
        if self.busy_action.is_some() {
            self.status_text = format!(
                "busy: {} (wait for it to finish)",
                self.busy_action
                    .as_ref()
                    .map(|(k, _)| k.label())
                    .unwrap_or("an action")
            );
            return;
        }
        self.status_text = format!("{}...", kind.label());
        self.busy = true;
        let (tx, rx) = mpsc::channel();
        if let Err(e) = std::thread::Builder::new()
            .name("blackbird-ui-remote".to_string())
            .spawn(move || {
                let _ = tx.send(job());
            })
        {
            self.busy = false;
            self.error = Some(format!("spawning remote action thread: {e}"));
            self.busy_action = None;
            return;
        }
        self.busy_action = Some((kind, rx));
    }

    /// Drains a finished action, if any. Called once per frame.
    pub fn poll(&mut self) {
        let Some((kind, rx)) = &self.busy_action else {
            return;
        };
        let kind = kind.clone();
        match rx.try_recv() {
            Ok(update) => {
                self.busy_action = None;
                self.busy = false;
                let _ = kind;
                self.apply_update(update);
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                self.busy_action = None;
                self.busy = false;
                self.error = Some(format!("{}: action thread stopped without a message", kind.label()));
                self.status_text = self.error.clone().unwrap_or_default();
            }
        }
    }

    // -- synchronous operations (same functions the threads call) ----------

    pub fn check_health_sync(&mut self) -> bool {
        let res = do_health(&self.url);
        let ok = res.is_ok();
        self.apply_update(PanelUpdate::Health(res));
        ok
    }

    pub fn refresh_jobs_sync(&mut self) -> bool {
        let res = do_jobs(&self.url, &self.token_env);
        let ok = res.is_ok();
        self.apply_update(PanelUpdate::Jobs(res));
        ok
    }

    pub fn submit_sync(&mut self) -> bool {
        let res = do_submit(Path::new(&self.scene_path), &self.url, &self.token_env);
        let ok = res.is_ok();
        self.apply_update(PanelUpdate::Submit(res));
        ok
    }

    pub fn status_sync(&mut self) -> bool {
        let res = do_status(&self.url, &self.token_env, &self.selected_job);
        let ok = res.is_ok();
        self.apply_update(PanelUpdate::Status(res));
        ok
    }

    pub fn cancel_sync(&mut self) -> bool {
        let res = do_cancel(&self.url, &self.token_env, &self.selected_job);
        let ok = res.is_ok();
        self.apply_update(PanelUpdate::Cancel(res));
        ok
    }

    pub fn fetch_result_sync(&mut self) -> bool {
        let res = do_result(
            &self.url,
            &self.token_env,
            &self.selected_job,
            Path::new(&self.out_dir),
        );
        let ok = matches!(res, Ok(VerifiedResult { .. }));
        self.apply_update(PanelUpdate::Result(Box::new(res)));
        ok
    }

    pub fn generate_notebook_sync(&mut self) -> bool {
        let res = do_notebook(Path::new(&self.scene_path), Path::new(&self.notebook_out));
        let ok = res.is_ok();
        self.apply_update(PanelUpdate::Notebook(res));
        ok
    }

    pub fn show(&mut self, ctx: &egui::Context, open: &mut bool) {
        self.poll();
        if self.busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        let mut win = egui::Window::new("Remote Jobs")
            .open(open)
            .default_width(780.0)
            .default_height(640.0)
            .resizable(true);
        if let Some(pos) = self.window_pos {
            win = win.default_pos(pos);
        }
        win.show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Worker URL:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.url).desired_width(240.0),
                    );
                    ui.label("Token env var:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.token_env).desired_width(170.0),
                    );
                });
                ui.small(
                    "The token is read from that environment variable at call time and is never \
                     displayed or stored in the panel.",
                );
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(!self.busy, egui::Button::new("Check health"))
                        .clicked()
                    {
                        let url = self.url.clone();
                        self.start(ActionKind::Health, move || {
                            PanelUpdate::Health(do_health(&url))
                        });
                    }
                    if ui
                        .add_enabled(!self.busy, egui::Button::new("Refresh jobs"))
                        .clicked()
                    {
                        let url = self.url.clone();
                        let env = self.token_env.clone();
                        self.start(ActionKind::Jobs, move || {
                            PanelUpdate::Jobs(do_jobs(&url, &env))
                        });
                    }
                });
                if let Some(h) = &self.health {
                    ui.separator();
                    ui.colored_label(egui::Color32::from_rgb(120, 220, 120), "Worker health: OK");
                    ui.label(format!(
                        "status {} | version {} | profile {} | adapter {} | queue depth {} | loaded extensions {}",
                        h.get("status").and_then(Value::as_str).unwrap_or("?"),
                        h.get("version").and_then(Value::as_str).unwrap_or("?"),
                        h.get("profile").and_then(Value::as_str).unwrap_or("?"),
                        h.get("gpu_adapter").and_then(Value::as_str).unwrap_or("?"),
                        h.get("queue_depth").and_then(Value::as_u64).unwrap_or(0),
                        h.get("loaded_extensions")
                            .and_then(Value::as_array)
                            .map(|a| a.len())
                            .unwrap_or(0),
                    ));
                    if let Some(exts) = h.get("loaded_extensions").and_then(Value::as_array) {
                        if !exts.is_empty() {
                            ui.label(format!(
                                "loaded: {}",
                                exts.iter()
                                    .map(|e| format!(
                                        "{} ({})",
                                        e.get("id").and_then(Value::as_str).unwrap_or("?"),
                                        e.get("backend").and_then(Value::as_str).unwrap_or("?")
                                    ))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ));
                        }
                    }
                }
                if let Some(e) = &self.health_error {
                    ui.separator();
                    ui.colored_label(egui::Color32::LIGHT_RED, format!("Worker health failed: {e}"));
                }
                if let Some(e) = &self.error {
                    ui.colored_label(egui::Color32::LIGHT_RED, e);
                }

                ui.separator();
                ui.label(format!(
                    "Jobs ({}){}",
                    self.jobs.len(),
                    self.queue_depth
                        .map(|q| format!(" | queue depth {q}"))
                        .unwrap_or_default()
                ));
                egui::ScrollArea::vertical()
                    .id_salt("remote_jobs")
                    .max_height(130.0)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        egui::Grid::new("remote_jobs_grid")
                            .num_columns(5)
                            .striped(true)
                            .show(ui, |ui| {
                                ui.strong("Job");
                                ui.strong("Status");
                                ui.strong("Progress");
                                ui.strong("Solver");
                                ui.strong("Scene hash");
                                ui.end_row();
                                for j in &self.jobs {
                                    if ui
                                        .selectable_label(self.selected_job == j.job_id, &j.job_id)
                                        .clicked()
                                    {
                                        self.selected_job = j.job_id.clone();
                                    }
                                    ui.label(&j.status);
                                    ui.label(format!("{:.0}%", j.progress * 100.0));
                                    ui.label(&j.solver);
                                    ui.label(&j.scene_hash[..j.scene_hash.len().min(16)]);
                                    ui.end_row();
                                }
                            });
                    });
                ui.horizontal(|ui| {
                    ui.label("Selected job:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.selected_job)
                            .desired_width(240.0),
                    );
                    if ui
                        .add_enabled(!self.busy, egui::Button::new("Refresh status"))
                        .clicked()
                    {
                        let url = self.url.clone();
                        let env = self.token_env.clone();
                        let job = self.selected_job.clone();
                        self.start(ActionKind::Status, move || {
                            PanelUpdate::Status(do_status(&url, &env, &job))
                        });
                    }
                    if ui
                        .add_enabled(
                            !self.busy && !self.selected_job.trim().is_empty(),
                            egui::Button::new("Cancel job"),
                        )
                        .clicked()
                    {
                        let url = self.url.clone();
                        let env = self.token_env.clone();
                        let job = self.selected_job.clone();
                        self.start(ActionKind::Cancel, move || {
                            PanelUpdate::Cancel(do_cancel(&url, &env, &job))
                        });
                    }
                    if ui
                        .add_enabled(
                            !self.busy && !self.selected_job.trim().is_empty(),
                            egui::Button::new("Fetch & verify result"),
                        )
                        .clicked()
                    {
                        let url = self.url.clone();
                        let env = self.token_env.clone();
                        let job = self.selected_job.clone();
                        let out = PathBuf::from(self.out_dir.clone());
                        self.start(ActionKind::Result, move || {
                            PanelUpdate::Result(Box::new(do_result(&url, &env, &job, &out)))
                        });
                    }
                });
                if self.job_status.is_some() || self.progress > 0.0 {
                    ui.add(
                        egui::ProgressBar::new(self.progress.clamp(0.0, 1.0))
                            .show_percentage(),
                    );
                }
                if let Some(st) = &self.job_status {
                    let state = st.get("status").and_then(Value::as_str).unwrap_or("?");
                    ui.label(format!("status: {state}"));
                    if let Some(err) = st.get("error").and_then(Value::as_str) {
                        ui.colored_label(egui::Color32::LIGHT_RED, format!("job error: {err}"));
                    }
                    if let Some(lat) = st.get("cancel_latency_ms").and_then(Value::as_f64) {
                        ui.label(format!("cancel latency: {lat:.1} ms"));
                    }
                    if let Some(tail) = st.get("log_tail").and_then(Value::as_str) {
                        if !tail.trim().is_empty() {
                            ui.small(tail.lines().rev().take(4).collect::<Vec<_>>().join(" | "));
                        }
                    }
                }

                ui.separator();
                ui.label("Submit scene");
                ui.horizontal(|ui| {
                    ui.label("Scene:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.scene_path).desired_width(330.0),
                    );
                    if ui
                        .add_enabled(
                            !self.busy && !self.scene_path.trim().is_empty(),
                            egui::Button::new("Preflight & submit"),
                        )
                        .clicked()
                    {
                        let url = self.url.clone();
                        let env = self.token_env.clone();
                        let scene = PathBuf::from(self.scene_path.clone());
                        self.start(ActionKind::Submit, move || {
                            PanelUpdate::Submit(do_submit(&scene, &url, &env))
                        });
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Result / quarantine dir:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.out_dir).desired_width(330.0),
                    );
                });

                ui.separator();
                ui.label("Result");
                if let Some(v) = &self.verified {
                    ui.colored_label(
                        egui::Color32::from_rgb(120, 220, 120),
                        format!("VERIFIED - results_hash {}", v.verification.results_hash),
                    );
                    ui.label(format!(
                        "solver {} | scene_hash {} | run_id {} | worker {} ({}, {})",
                        v.bundle.receipt.solver,
                        v.bundle.receipt.scene_hash,
                        v.bundle.receipt.run_id,
                        v.bundle
                            .receipt
                            .worker
                            .as_ref()
                            .map(|w| w.host.as_str())
                            .unwrap_or("(local receipt: no worker identity)"),
                        v.bundle
                            .receipt
                            .worker
                            .as_ref()
                            .map(|w| w.blackbird_version.as_str())
                            .unwrap_or("?"),
                        v.bundle
                            .receipt
                            .worker
                            .as_ref()
                            .map(|w| w.profile.as_str())
                            .unwrap_or("?"),
                    ));
                    for a in &v.verification.artifacts {
                        ui.label(format!(
                            "artifact {} | sha256 {} | {} bytes | {}",
                            a.path,
                            a.sha256,
                            a.bytes,
                            if a.ok { "ok" } else { "MISMATCH" }
                        ));
                    }
                    if let Some(cl) = v.bundle.results.get("cl").and_then(Value::as_f64) {
                        ui.label(format!(
                            "headline: cl {} / cd {} / cm {} (attached_flow {})",
                            cl,
                            v.bundle.results.get("cd").and_then(Value::as_f64).unwrap_or(0.0),
                            v.bundle.results.get("cm").and_then(Value::as_f64).unwrap_or(0.0),
                            v.bundle
                                .results
                                .get("attached_flow")
                                .and_then(Value::as_bool)
                                .unwrap_or(false)
                        ));
                    }
                    if let Some(p) = &v.saved_path {
                        ui.small(format!("saved verified result: {}", p.display()));
                    }
                } else if let Some(e) = &self.verification_error {
                    ui.colored_label(egui::Color32::LIGHT_RED, format!("REFUSED: {e}"));
                } else {
                    ui.label("No result fetched for the selected job yet.");
                }

                ui.separator();
                ui.collapsing("Colab notebook (experimental)", |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Notebook out:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.notebook_out)
                                .desired_width(330.0),
                        );
                        if ui
                            .add_enabled(!self.busy, egui::Button::new("Generate notebook"))
                            .clicked()
                        {
                            let scene = PathBuf::from(self.scene_path.clone());
                            let out = PathBuf::from(self.notebook_out.clone());
                            self.start(ActionKind::Notebook, move || {
                                PanelUpdate::Notebook(do_notebook(&scene, &out))
                            });
                        }
                    });
                    if let Some(v) = &self.notebook_validation {
                        ui.label(v);
                    }
                    ui.label(egui::RichText::new(&self.honesty_text).monospace());
                });

                ui.separator();
                ui.label(&self.status_text);
                egui::ScrollArea::vertical()
                    .id_salt("remote_panel_log")
                    .max_height(60.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for line in &self.log {
                            ui.small(line);
                        }
                    });
            });
    }
}

fn parse_job_rows(value: &Value) -> Vec<JobRow> {
    value
        .get("jobs")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .map(|j| JobRow {
                    job_id: j
                        .get("job_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    status: j
                        .get("status")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    progress: j.get("progress").and_then(Value::as_f64).unwrap_or(0.0) as f32,
                    solver: j
                        .get("solver")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    scene_hash: j
                        .get("scene_hash")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                })
                .collect()
        })
        .unwrap_or_default()
}

fn do_health(url: &str) -> Result<Value, String> {
    WorkerClient::new(url, "")
        .health()
        .map_err(|e| e.to_string())
}

fn do_jobs(url: &str, token_env: &str) -> Result<Value, String> {
    let client = WorkerClient::from_env(url, token_env).map_err(|e| e.to_string())?;
    client.jobs().map_err(|e| e.to_string())
}

fn do_submit(scene_path: &Path, url: &str, token_env: &str) -> Result<String, String> {
    let raw = std::fs::read_to_string(scene_path)
        .map_err(|e| format!("reading scene {}: {e}", scene_path.display()))?;
    let scene = blackbird_core::CaseScene::from_json_str(&raw)
        .map_err(|e| format!("scene {}: {e}", scene_path.display()))?;
    let base_dir = scene_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    // The same local preflight the CLI runs before sending anything: a sealed
    // blocker stops here with the identical code and message.
    let report = blackbird_solvers::preflight_scene(&scene, &base_dir);
    if let Some(blocker) = report.blockers.first() {
        return Err(format!("preflight blocker {}: {}", blocker.code, blocker.message));
    }
    let bundle = CaseBundle::from_scene_json(&raw, &base_dir).map_err(|e| e.to_string())?;
    let client = WorkerClient::from_env(url, token_env).map_err(|e| e.to_string())?;
    client.submit(&bundle).map_err(|e| e.to_string())
}

fn do_status(url: &str, token_env: &str, job_id: &str) -> Result<Value, String> {
    if job_id.trim().is_empty() {
        return Err("no job id selected".to_string());
    }
    let client = WorkerClient::from_env(url, token_env).map_err(|e| e.to_string())?;
    client.status(job_id).map_err(|e| e.to_string())
}

fn do_cancel(url: &str, token_env: &str, job_id: &str) -> Result<Value, String> {
    if job_id.trim().is_empty() {
        return Err("no job id selected".to_string());
    }
    let client = WorkerClient::from_env(url, token_env).map_err(|e| e.to_string())?;
    client.cancel(job_id).map_err(|e| e.to_string())
}

fn do_result(
    url: &str,
    token_env: &str,
    job_id: &str,
    out_dir: &Path,
) -> Result<VerifiedResult, String> {
    if job_id.trim().is_empty() {
        return Err("no job id selected".to_string());
    }
    let client = WorkerClient::from_env(url, token_env).map_err(|e| e.to_string())?;
    let (bundle, raw) = client.result(job_id).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("creating {}: {e}", out_dir.display()))?;
    let quarantine = out_dir.join(format!("{job_id}.result.quarantine.json"));
    let verification = verify_result_bundle(&bundle, &raw, &quarantine).map_err(|e| e.to_string())?;
    let saved = out_dir.join(format!("{job_id}.result.json"));
    std::fs::write(&saved, &raw).map_err(|e| format!("writing {}: {e}", saved.display()))?;
    Ok(VerifiedResult {
        job_id: job_id.to_string(),
        bundle,
        verification,
        saved_path: Some(saved),
        raw,
    })
}

fn do_notebook(scene_path: &Path, out: &Path) -> Result<PathBuf, String> {
    let label = scene_path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("scene");
    let notebook = generate_colab_notebook(label).map_err(|e| e.to_string())?;
    validate_notebook(&notebook).map_err(|e| e.to_string())?;
    let text = notebook_json(label).map_err(|e| e.to_string())?;
    if out.as_os_str().is_empty() {
        return Err("notebook output path is empty".to_string());
    }
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("creating {}: {e}", parent.display()))?;
        }
    }
    std::fs::write(out, text).map_err(|e| format!("writing {}: {e}", out.display()))?;
    Ok(out.to_path_buf())
}

/// Validate a generated notebook's JSON text (used by callers that read the
/// file back from disk).
pub fn validate_notebook_text(text: &str) -> Result<String, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("notebook is not JSON: {e}"))?;
    validate_notebook(&v).map_err(|e| e.to_string())?;
    let cells = v.get("cells").and_then(Value::as_array).map(|a| a.len()).unwrap_or(0);
    Ok(format!("nbformat {} with {cells} cell(s)", v.get("nbformat").and_then(Value::as_u64).unwrap_or(0)))
}

/// Read the token from `env_name` without storing it; exposed so callers can
/// show the same "variable is not set" refusal as `WorkerClient::from_env`.
pub fn token_env_present(env_name: &str) -> Result<(), String> {
    token_from_env(env_name).map(|_| ()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "blackbird_ui_remote_panel_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    #[test]
    fn remote_panel_refuses_missing_token_without_echoing_values() {
        let root = temp_root("missing_token");
        let mut panel = RemotePanel::new();
        panel.url = "http://127.0.0.1:1".to_string();
        panel.token_env = "BLACKBIRD_UI_TEST_TOKEN_THAT_IS_NOT_SET".to_string();
        assert!(!panel.refresh_jobs_sync());
        let err = panel.error.clone().expect("error");
        assert!(err.contains("BLACKBIRD_UI_TEST_TOKEN_THAT_IS_NOT_SET"), "{err}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn remote_panel_submits_verifies_and_generates_notebook_against_loopback_worker() {
        use blackbird_remote::{start_worker, WorkerConfig};
        let root = temp_root("loopback");
        let token_env = format!("BLACKBIRD_UI_PANEL_TOKEN_{}", std::process::id());
        let token = "ui-panel-loopback-token-xyz";
        std::env::set_var(&token_env, token);
        let mut config = WorkerConfig::new("127.0.0.1:0", token, &root);
        config.profile = blackbird_ext_host::BootProfile::CoreOnly;
        let worker = start_worker(config).expect("start loopback worker");

        let scene = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("cases")
            .join("aircraft_trainer")
            .join("scene.json");
        let mut panel = RemotePanel::new();
        panel.url = format!("http://{}", worker.addr);
        panel.token_env = token_env.clone();
        panel.scene_path = scene.display().to_string();
        panel.out_dir = root.join("remote_out").display().to_string();
        panel.notebook_out = root.join("trainer_colab.ipynb").display().to_string();

        assert!(panel.check_health_sync(), "health: {:?}", panel.health_error);
        let health = panel.health.clone().expect("health");
        assert_eq!(health.get("status").and_then(Value::as_str), Some("ok"));
        assert_eq!(health.get("profile").and_then(Value::as_str), Some("core"));

        assert!(panel.submit_sync(), "submit: {:?}", panel.error);
        let job_id = panel.selected_job.clone();
        assert!(job_id.starts_with("job-"), "job id: {job_id}");
        assert!(panel.refresh_jobs_sync(), "jobs: {:?}", panel.error);
        assert!(panel.jobs.iter().any(|j| j.job_id == job_id));

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let mut state = String::new();
        while std::time::Instant::now() < deadline {
            assert!(panel.status_sync(), "status: {:?}", panel.error);
            state = panel
                .job_status
                .as_ref()
                .and_then(|v| v.get("status"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if state == "done" || state == "failed" {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(state, "done", "job did not finish: {:?}", panel.job_status);
        assert_eq!(panel.progress, 1.0);

        assert!(panel.fetch_result_sync(), "result: {:?}", panel.verification_error);
        let v = panel.verified.clone().expect("verified result");
        assert!(v.verification.verified);
        assert_eq!(v.verification.artifacts.len(), 2);
        assert!(v.saved_path.as_ref().is_some_and(|p| p.exists()));
        assert!(!v.raw.is_empty());
        let results_hash = v.verification.results_hash.clone();
        assert_eq!(v.bundle.receipt.results_hash, results_hash);
        assert!(v.bundle.receipt.worker.is_some());

        // A result for a job id that does not exist is refused, not shown.
        panel.selected_job = "job-does-not-exist".to_string();
        assert!(!panel.fetch_result_sync());
        assert!(panel.verified.is_none());
        assert!(panel
            .verification_error
            .as_ref()
            .is_some_and(|e| e.contains("404") || e.contains("not found")));

        assert!(panel.generate_notebook_sync(), "notebook: {:?}", panel.error);
        let text = std::fs::read_to_string(root.join("trainer_colab.ipynb")).expect("notebook");
        let summary = validate_notebook_text(&text).expect("valid notebook");
        assert!(summary.contains("nbformat 4"), "{summary}");
        assert!(text.contains("Honest limits"));

        drop(worker);
        std::env::remove_var(&token_env);
        let _ = std::fs::remove_dir_all(&root);
    }
}
