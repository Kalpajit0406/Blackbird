//! Live real-time simulation core (`blackbird-live`).
//! Provides `LiveStepper`, bounded `sync_channel` solver-to-UI transport,
//! separate lightweight monitor streaming, step-boundary `ParameterUpdate` BCs,
//! fixed-timestep accumulator, and live verification gates.

use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, sync_channel};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod cylinder;
pub mod fsi;
pub mod phase_l5;
pub mod poiseuille;
pub mod structures;
pub mod uvlm;
pub mod verify;

#[derive(Debug, Error)]
pub enum LiveError {
    #[error("solver error: {0}")]
    Solver(String),
    #[error("unsupported parameter update: {0}")]
    UnsupportedParameter(String),
    #[error("live channel disconnected")]
    Disconnected,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MonitorSample {
    pub step_index: usize,
    pub sim_time_s: f64,
    pub wall_time_ms: f64,
    pub residual_or_error: f64,
    pub primary_metric: f64,
    pub secondary_metric: f64,
    pub mass_or_energy: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ParameterUpdate {
    InletSpeed(f64),
    AoA(f64),
    TipLoad(f64),
    BodyForceX(f64),
    Viscosity(f64),
    GustAmplitude(f64),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BcChangeEvent {
    pub sim_time_s: f64,
    pub parameter: String,
    pub old_value: f64,
    pub new_value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum LiveFieldSnapshot {
    PoiseuilleProfile(Vec<f64>),
    Flow2dSlice {
        nx: usize,
        ny: usize,
        ux: Vec<f64>,
        uy: Vec<f64>,
        q_crit: Vec<f64>,
        /// Tracer particles advected by the solved field, lattice-index
        /// coords [0..nx) x [0..ny). Present only for the cylinder stepper.
        #[serde(default)]
        particles: Vec<[f64; 2]>,
        /// Streaklines injected from 8 upstream rake points, same coords.
        #[serde(default)]
        streaklines: Vec<Vec<[f64; 2]>>,
    },
    WingCp {
        vertices: Vec<[f64; 3]>,
        triangles: Vec<[usize; 3]>,
        cp: Vec<f64>,
        wake_rings: Vec<[[f64; 3]; 4]>,
    },
    StructDisplaced {
        nodes: Vec<[f64; 3]>,
        displaced_nodes: Vec<[f64; 3]>,
        element_von_mises_pa: Vec<f64>,
        max_disp_m: f64,
        max_vm_pa: f64,
    },
}

#[derive(Debug, Clone)]
pub struct StepOutput {
    pub step_index: usize,
    pub sim_time_s: f64,
    pub wall_time_ms: f64,
    pub monitors: MonitorSample,
    pub field: LiveFieldSnapshot,
}

#[derive(Debug, Clone)]
pub struct LiveFrame {
    pub step_index: usize,
    pub sim_time_s: f64,
    pub wall_time_ms: f64,
    pub fidelity_label: String,
    pub field: LiveFieldSnapshot,
    pub bc_log: Vec<BcChangeEvent>,
}

#[derive(Debug, Clone)]
pub enum LiveCommand {
    Run,
    Pause,
    StepOnce,
    SetSpeed(f64),
    UpdateParam(ParameterUpdate),
    Shutdown,
}

/// Every live solver implements `LiveStepper` so `step()` advances exactly one
/// physical time step and parameters are applied strictly at step boundaries.
pub trait LiveStepper: Send + 'static {
    fn name(&self) -> &str;
    fn fidelity_label(&self) -> String;
    fn dt_s(&self) -> f64;
    fn step(&mut self) -> Result<StepOutput, LiveError>;
    fn apply_parameter_update(&mut self, upd: &ParameterUpdate)
    -> Result<Vec<BcChangeEvent>, LiveError>;
}

/// Deterministic fixed-timestep accumulator (§3.3). Clamps `frame_dt <= 0.25 s`
/// and computes interpolation `alpha in [0, 1]` between two solved states only.
#[derive(Debug, Clone)]
pub struct FixedDtAccumulator {
    pub dt_s: f64,
    pub accumulator_s: f64,
}

impl FixedDtAccumulator {
    pub fn new(dt_s: f64) -> Self {
        Self {
            dt_s: dt_s.max(1e-9),
            accumulator_s: 0.0,
        }
    }

    /// Advances accumulator by `frame_dt` (clamped to `0.25 s`), returning
    /// `(steps_to_run, interpolation_alpha)`.
    pub fn advance(&mut self, frame_dt_s: f64, speed: f64) -> (usize, f64) {
        let clamped = frame_dt_s.clamp(0.0, 0.25) * speed.max(0.0);
        self.accumulator_s += clamped;
        let mut steps = 0_usize;
        while self.accumulator_s >= self.dt_s {
            self.accumulator_s -= self.dt_s;
            steps += 1;
            if steps >= 64 {
                self.accumulator_s = 0.0;
                break;
            }
        }
        let alpha = (self.accumulator_s / self.dt_s).clamp(0.0, 1.0);
        (steps, alpha)
    }

    pub fn invalidate_on_bc_change(&mut self) {
        self.accumulator_s = 0.0;
    }
}

/// Owns the solver thread and bounded channels to the UI.
pub struct LiveHandle {
    cmd_tx: SyncSender<LiveCommand>,
    frame_rx: Receiver<LiveFrame>,
    monitor_rx: Receiver<MonitorSample>,
    join: Option<JoinHandle<()>>,
}

impl LiveHandle {
    pub fn spawn<S: LiveStepper>(mut stepper: S, start_running: bool) -> Self {
        // Bounded depth-2 frame channel prevents slow UI from queueing unbounded memory.
        let (frame_tx, frame_rx) = sync_channel::<LiveFrame>(2);
        let (monitor_tx, monitor_rx) = sync_channel::<MonitorSample>(128);
        let (cmd_tx, cmd_rx) = sync_channel::<LiveCommand>(32);

        let join = thread::spawn(move || {
            let mut running = start_running;
            let mut speed = 1.0_f64;
            let mut bc_log: Vec<BcChangeEvent> = Vec::new();
            let mut acc = FixedDtAccumulator::new(stepper.dt_s());
            let mut last_tick = Instant::now();

            loop {
                let mut step_once = false;
                loop {
                    let msg = if running || step_once {
                        cmd_rx.try_recv()
                    } else {
                        match cmd_rx.recv_timeout(Duration::from_millis(16)) {
                            Ok(c) => Ok(c),
                            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                                Err(TryRecvError::Empty)
                            }
                            Err(_) => Err(TryRecvError::Disconnected),
                        }
                    };
                    match msg {
                        Ok(LiveCommand::Run) => {
                            running = true;
                            last_tick = Instant::now();
                        }
                        Ok(LiveCommand::Pause) => running = false,
                        Ok(LiveCommand::StepOnce) => {
                            running = false;
                            step_once = true;
                        }
                        Ok(LiveCommand::SetSpeed(s)) => speed = s.max(0.01),
                        Ok(LiveCommand::UpdateParam(upd)) => {
                            if let Ok(events) = stepper.apply_parameter_update(&upd) {
                                bc_log.extend(events);
                                acc.invalidate_on_bc_change();
                            }
                        }
                        Ok(LiveCommand::Shutdown) | Err(TryRecvError::Disconnected) => return,
                        Err(TryRecvError::Empty) => break,
                    }
                }

                let mut steps_to_run = 0_usize;
                if step_once {
                    steps_to_run = 1;
                } else if running {
                    let elapsed = last_tick.elapsed().as_secs_f64();
                    last_tick = Instant::now();
                    let (n, _) = acc.advance(elapsed, speed);
                    steps_to_run = n.max(1);
                }

                for _ in 0..steps_to_run {
                    if let Ok(out) = stepper.step() {
                        let _ = monitor_tx.try_send(out.monitors);
                        let frame = LiveFrame {
                            step_index: out.step_index,
                            sim_time_s: out.sim_time_s,
                            wall_time_ms: out.wall_time_ms,
                            fidelity_label: stepper.fidelity_label(),
                            field: out.field,
                            bc_log: bc_log.clone(),
                        };
                        let _ = frame_tx.try_send(frame);
                    }
                }

                if running {
                    thread::sleep(Duration::from_millis(1));
                }
            }
        });

        Self {
            cmd_tx,
            frame_rx,
            monitor_rx,
            join: Some(join),
        }
    }

    pub fn send(&self, cmd: LiveCommand) -> Result<(), LiveError> {
        self.cmd_tx
            .try_send(cmd)
            .map_err(|_| LiveError::Disconnected)
    }

    /// Drains at most the latest available frame (non-blocking).
    pub fn poll_latest_frame(&self) -> Option<LiveFrame> {
        let mut latest = None;
        while let Ok(f) = self.frame_rx.try_recv() {
            latest = Some(f);
        }
        latest
    }

    /// Drains pending monitor samples (non-blocking).
    pub fn poll_monitors(&self) -> Vec<MonitorSample> {
        let mut out = Vec::new();
        while let Ok(m) = self.monitor_rx.try_recv() {
            out.push(m);
        }
        out
    }
}

impl Drop for LiveHandle {
    fn drop(&mut self) {
        let _ = self.cmd_tx.try_send(LiveCommand::Shutdown);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}
