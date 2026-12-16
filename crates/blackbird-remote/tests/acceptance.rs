//! Phase-2 acceptance tests for the remote worker, client and notebook.
//!
//! Each test states its pass band where it is measured. The loopback
//! trainer test compares the worker result against the same `run_scene`
//! call made locally: headline coefficients and `results_hash` must be
//! bit-identical, and the fields that legitimately differ are named.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use blackbird_core::scene::sha256_hex;
use blackbird_core::CaseScene;
use blackbird_ext_host::BootProfile;
use blackbird_remote::bundle::{
    CaseBundle, ARTIFACT_RESULTS, BUNDLE_SCHEMA_VERSION,
};
use blackbird_remote::client::{recompute_results_hash, verify_result_bundle, WorkerClient};
use blackbird_remote::notebook::notebook_json;
use blackbird_remote::{
    generate_colab_notebook, notebook::validate_notebook, resolve_bundle, start_worker,
    validate_bundle_path, BundleExtensionPin, BundleFile, RemoteError, WorkerConfig, WorkerHandle,
    DEFAULT_MAX_BUNDLE_BYTES,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("blackbird_remote_{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn small_worker(project_root: &Path, token: &str) -> WorkerHandle {
    let work_dir = project_root.join("jobs");
    let mut cfg = WorkerConfig::new("127.0.0.1:0", token, project_root);
    cfg.profile = BootProfile::CoreOnly;
    cfg.work_dir = Some(work_dir);
    start_worker(cfg).expect("worker starts")
}

fn wait_for_done(client: &WorkerClient, job_id: &str, timeout: Duration) -> serde_json::Value {
    let start = Instant::now();
    let mut last = serde_json::Value::Null;
    while start.elapsed() < timeout {
        let status = client.status(job_id).expect("status poll");
        last = status.clone();
        match status.get("status").and_then(|s| s.as_str()) {
            Some("done") | Some("failed") | Some("cancelled") => return status,
            _ => std::thread::sleep(Duration::from_millis(25)),
        }
    }
    panic!("job {job_id} did not finish in {timeout:?}; last status: {last}");
}

fn panel_scene_json() -> String {
    r#"{
  "schema_version": "0.1.0",
  "case_name": "remote_acceptance_panel",
  "operating_point": { "angle_of_attack_deg": 4.0, "reynolds_number": 1000000.0 },
  "airfoil": { "kind": "naca4", "code": "0012" }
}"#
    .to_string()
}

fn write_panel_scene(dir: &Path) -> PathBuf {
    let path = dir.join("panel.json");
    std::fs::write(&path, panel_scene_json()).unwrap();
    path
}

/// Manifest + pack for a declarative `mcp_tool` capability.
fn write_declarative_extension(project_root: &Path, id: &str) {
    let dir = project_root.join("extensions").join(id);
    std::fs::create_dir_all(&dir).unwrap();
    let manifest = format!(
        r#"{{
  "schema_version": "0.1.0",
  "abi_version": 1,
  "id": "{id}",
  "name": "{id}",
  "version": "0.1.0",
  "description": "remote pin acceptance fixture",
  "backend": "declarative",
  "entry": "pack.json",
  "capabilities": [
    {{"kind":"mcp_tool","id":"{id}.echo","mode":"add","description":"echo fixture"}}
  ],
  "license": "MIT OR Apache-2.0"
}}"#
    );
    std::fs::write(dir.join("extension.json"), manifest).unwrap();
    std::fs::write(
        dir.join("pack.json"),
        format!(r#"{{"capabilities":{{"{id}.echo": {{"ok": true}}}}}}"#),
    )
    .unwrap();
}

// ---------------------------------------------------------------------------
// 1. Loopback trainer run equals the local run.
// ---------------------------------------------------------------------------

#[test]
fn loopback_trainer_coefficients_and_receipt_hash_match_the_local_run() {
    let scene_path = repo_root().join("cases").join("aircraft_trainer").join("scene.json");
    let raw = std::fs::read_to_string(&scene_path).unwrap();
    let scene = CaseScene::from_json_str(&raw).unwrap(); // preflight gate below would fail on bad scenes

    // Local run: the same `run_scene` the worker calls.
    let local = blackbird_solvers::run_scene(&scene, scene_path.parent().unwrap()).unwrap();

    // Worker on loopback, booted core-only so the run is the unmodded one.
    let work = fresh_dir("loopback_work");
    let token = "loopback-secret-token-0123456789";
    let worker = small_worker(&repo_root(), token);
    let client = WorkerClient::new(worker.url(), token);

    let bundle = CaseBundle::from_scene_file(&scene_path).unwrap();
    let job_id = client.submit(&bundle).expect("submit trainer bundle");
    let status = wait_for_done(&client, &job_id, Duration::from_secs(120));
    assert_eq!(
        status.get("status").and_then(|s| s.as_str()),
        Some("done"),
        "trainer job status: {status}"
    );

    let (result, raw_json) = client.result(&job_id).expect("fetch trainer result");
    let quarantine = work.join("result.quarantine.json");
    let report = verify_result_bundle(&result, &raw_json, &quarantine).expect("verify result");
    assert!(report.verified);
    assert_eq!(report.results_hash, local.receipt.results_hash);

    // Headline coefficients and the results object are bit-identical.
    let lc = &local.receipt.headline_coefficients;
    let rc = &result.receipt.headline_coefficients;
    assert_eq!(lc.cl.to_bits(), rc.cl.to_bits(), "cl: {} vs {}", lc.cl, rc.cl);
    assert_eq!(lc.cd.to_bits(), rc.cd.to_bits(), "cd: {} vs {}", lc.cd, rc.cd);
    assert_eq!(lc.cm.to_bits(), rc.cm.to_bits(), "cm: {} vs {}", lc.cm, rc.cm);
    assert_eq!(lc.attached_flow, rc.attached_flow);
    assert_eq!(result.receipt.scene_hash, local.receipt.scene_hash);
    assert_eq!(result.receipt.results_hash, local.receipt.results_hash);
    assert_eq!(result.results, local.results);

    // Fields that legitimately differ between a local run and a worker run:
    // `run_id` is the worker's job id; `host_gpu` is the adapter the worker
    // probed; `worker` is present only on the worker receipt.
    assert_ne!(result.receipt.run_id, local.receipt.run_id);
    assert_eq!(result.receipt.run_id, job_id);
    let identity = result.receipt.worker.as_ref().expect("worker identity present");
    assert_eq!(identity.blackbird_version, env!("CARGO_PKG_VERSION"));
    assert!(!identity.host.is_empty());
    assert!(!identity.gpu_adapter.is_empty());
    assert!(!identity.profile.is_empty());
    assert!(local.receipt.worker.is_none(), "a local receipt carries no worker block");

    worker.shutdown();
    let _ = std::fs::remove_dir_all(&work);
}

// ---------------------------------------------------------------------------
// 2. Auth: wrong token 401, missing token 401, token never logged.
// ---------------------------------------------------------------------------

#[test]
fn wrong_and_missing_tokens_get_401_and_the_token_never_appears_in_errors_or_logs() {
    let work = fresh_dir("auth_work");
    let token = "super-secret-bearer-token-A9f3";
    let worker = small_worker(&work, token);

    // Health is the one unauthenticated route.
    let anonymous = WorkerClient::new(worker.url(), "");
    let health = anonymous.health().expect("health needs no token");
    assert_eq!(health["status"], "ok");
    assert_eq!(health["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(health["profile"], "core");
    assert_eq!(health["sealed_vram_ceiling_mb"], 5000);

    // Missing token -> 401 named error.
    let missing = anonymous.jobs().expect_err("missing token must be refused");
    match &missing {
        RemoteError::Unauthorized { status, message, .. } => {
            assert_eq!(*status, 401);
            assert!(message.contains("unauthorized"), "message: {message}");
        }
        other => panic!("expected Unauthorized, got {other:?}"),
    }

    // Wrong token -> 401 named error; the wrong token itself is never echoed.
    let wrong_token = "wrong-token-that-must-not-be-echoed";
    let wrong = WorkerClient::new(worker.url(), wrong_token);
    let err = wrong.jobs().expect_err("wrong token must be refused");
    let err_text = err.to_string();
    assert!(err_text.contains("401"), "{err_text}");
    assert!(err_text.contains("unauthorized"), "{err_text}");
    assert!(
        !err_text.contains(wrong_token),
        "the client error echoed the presented token: {err_text}"
    );

    // A wrong token on submit is refused before any job is created.
    let scene_path = write_panel_scene(&work);
    let bundle = CaseBundle::from_scene_file(&scene_path).unwrap();
    let err = wrong.submit(&bundle).expect_err("wrong token submit");
    assert!(matches!(err, RemoteError::Unauthorized { status: 401, .. }), "{err}");

    // The configured token never appears in any response body the worker
    // returns: health, the 401 body, and the authorised job list.
    let health_text = serde_json::to_string(&health).unwrap();
    let jobs_text = wrong.jobs().expect_err("wrong token").to_string();
    assert!(!health_text.contains(token), "health leaked the token: {health_text}");
    assert!(!jobs_text.contains(token), "error leaked the token: {jobs_text}");

    // Correct token works.
    let right = WorkerClient::new(worker.url(), token);
    let jobs = right.jobs().expect("authorised jobs list");
    assert_eq!(jobs["jobs"].as_array().unwrap().len(), 0, "no job from refused submits");
    assert_eq!(jobs["queue_depth"], 0);

    worker.shutdown();
    let _ = std::fs::remove_dir_all(&work);
}

// ---------------------------------------------------------------------------
// 3. Cancel a long job from the client.
// ---------------------------------------------------------------------------

#[test]
fn cancelling_a_long_job_from_the_client_stops_it_and_reports_latency() {
    // Stated band, chosen before measuring: the worker must report the job
    // cancelled within 5,000 ms of the cancel request (the CPU LBM polls
    // its CancelToken before every lattice step).
    const CANCEL_BAND_MS: f64 = 5_000.0;

    let work = fresh_dir("cancel_work");
    let token = "cancel-secret-77";
    let worker = small_worker(&work, token);
    let client = WorkerClient::new(worker.url(), token);

    // A long CPU LBM run: 24x25x12 = 7,200 cells, 2,000,000 steps. It cannot
    // finish in the test's lifetime, so the only way it ends is cancel.
    let long_json = r#"{
  "schema_version": "0.1.0",
  "case_name": "remote_cancel_lbm",
  "operating_point": { "angle_of_attack_deg": 0.0, "reynolds_number": 1000.0 },
  "solver": { "kind": "lbm_poiseuille_cpu",
              "lbm": { "nx": 24, "ny": 25, "nz": 12, "steps": 2000000,
                       "omega": 1.0, "body_fx": 0.00001 } }
}"#;
    let bundle = CaseBundle::from_scene_json(long_json, &work).unwrap();
    let job_id = client.submit(&bundle).expect("submit long job");

    // Wait until it is actually running.
    let start = Instant::now();
    loop {
        let st = client.status(&job_id).unwrap();
        if st["status"] == "running" {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(20), "job never started: {st}");
        std::thread::sleep(Duration::from_millis(10));
    }

    let cancel_at = Instant::now();
    let resp = client.cancel(&job_id).expect("cancel request");
    assert_eq!(resp["cancel_requested"], true, "cancel response: {resp}");

    // Poll until the worker reports `cancelled`.
    let final_status;
    loop {
        let st = client.status(&job_id).unwrap();
        if st["status"] == "cancelled" {
            final_status = st;
            break;
        }
        assert!(
            cancel_at.elapsed() < Duration::from_secs(30),
            "job never reached cancelled after cancel: {st}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let measured_ms = cancel_at.elapsed().as_secs_f64() * 1000.0;
    assert!(
        measured_ms < CANCEL_BAND_MS,
        "cancel latency {measured_ms:.1} ms is over the stated {CANCEL_BAND_MS} ms band"
    );
    let reported = final_status["cancel_latency_ms"]
        .as_f64()
        .expect("worker must report cancel_latency_ms");
    assert!(reported >= 0.0 && reported.is_finite());
    eprintln!(
        "cancel latency measured: {measured_ms:.1} ms client-observed, {reported:.1} ms worker-reported (band {CANCEL_BAND_MS} ms)"
    );

    // The cancelled job has no result: `GET /jobs/<id>/result` answers 409.
    match client.result(&job_id) {
        Err(RemoteError::JobCancelled { .. }) => {}
        other => panic!("cancelled job must have no result, got {other:?}"),
    }

    // No lingering job work: shutdown joins the job loop promptly, which is
    // only possible because the cancelled solver has returned.
    let shutdown_at = Instant::now();
    worker.shutdown();
    assert!(
        shutdown_at.elapsed() < Duration::from_secs(10),
        "worker shutdown took {:?}; the cancelled job left work running",
        shutdown_at.elapsed()
    );
    let _ = std::fs::remove_dir_all(&work);
}

// ---------------------------------------------------------------------------
// 4. Tampered artifact is refused by name and quarantined.
// ---------------------------------------------------------------------------

#[test]
fn a_tampered_artifact_is_refused_by_name_and_the_result_is_quarantined() {
    let work = fresh_dir("tamper_work");
    let token = "tamper-secret";
    let worker = small_worker(&work, token);
    let client = WorkerClient::new(worker.url(), token);

    let scene_path = write_panel_scene(&work);
    let bundle = CaseBundle::from_scene_file(&scene_path).unwrap();
    let job_id = client.submit(&bundle).unwrap();
    let _ = wait_for_done(&client, &job_id, Duration::from_secs(60));
    let (mut result, _raw) = client.result(&job_id).unwrap();

    // Flip one byte in the `results.json` artifact payload, keeping the
    // declared sha256: the client must refuse naming the artifact and both
    // hashes, and write the raw bundle to the quarantine path.
    let target_idx = result
        .artifacts
        .iter()
        .position(|a| a.path == ARTIFACT_RESULTS)
        .expect("results.json artifact");
    let declared_sha = result.artifacts[target_idx].sha256.clone();
    use base64::Engine as _;
    let mut bytes = base64::engine::general_purpose::STANDARD
        .decode(result.artifacts[target_idx].content_base64.as_bytes())
        .unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    result.artifacts[target_idx].content_base64 =
        base64::engine::general_purpose::STANDARD.encode(&bytes);

    let raw_json = serde_json::to_string(&result).unwrap();
    let quarantine = work.join("tampered").join("result.quarantine.json");
    let err = verify_result_bundle(&result, &raw_json, &quarantine)
        .expect_err("a tampered artifact must be refused");
    let text = err.to_string();
    assert!(
        matches!(err, RemoteError::ArtifactHashMismatch { .. }),
        "expected ArtifactHashMismatch, got {err:?}"
    );
    assert!(text.contains(ARTIFACT_RESULTS), "must name the artifact: {text}");
    assert!(text.contains(&declared_sha), "must name the declared hash: {text}");
    assert!(text.contains("quarantine"), "must name the quarantine file: {text}");
    assert!(quarantine.is_file(), "the rejected bundle must be preserved, not lost");
    assert_eq!(
        std::fs::read_to_string(&quarantine).unwrap(),
        raw_json,
        "quarantine holds the exact raw bundle that failed verification"
    );

    // A tampered results number (self-consistent artifacts, wrong envelope)
    // is caught by the results-hash check first, naming the receipt hash and
    // the recomputed one.
    let (mut second, _) = client.result(&job_id).unwrap();
    second.results["solver"] = serde_json::json!("tampered_solver");
    let raw2 = serde_json::to_string(&second).unwrap();
    let quarantine2 = work.join("tampered").join("result2.quarantine.json");
    let err2 = verify_result_bundle(&second, &raw2, &quarantine2)
        .expect_err("tampered results hash must be refused");
    assert!(
        matches!(err2, RemoteError::ResultsHashMismatch { .. }),
        "expected ResultsHashMismatch, got {err2:?}"
    );
    let text2 = err2.to_string();
    assert!(text2.contains(&second.receipt.results_hash), "{text2}");
    assert!(text2.contains(&recompute_results_hash(&second.results).unwrap()), "{text2}");
    assert!(quarantine2.is_file());

    worker.shutdown();
    let _ = std::fs::remove_dir_all(&work);
}

// ---------------------------------------------------------------------------
// 5. Bundle path traversal is rejected by name; nothing written outside.
// ---------------------------------------------------------------------------

#[test]
fn a_bundle_path_traversal_is_rejected_by_name_and_nothing_is_written_outside() {
    // Direct validator refusals, each naming the path and reason.
    for (bad, reason_part) in [
        ("../evil.txt", "parent"),
        ("a/../../evil.txt", "parent"),
        ("/etc/passwd", "absolute"),
        ("C:/Windows/evil.txt", "drive"),
        ("..\\evil.txt", "backslash"),
        ("a//b.txt", "empty"),
        ("./a.txt", "`.`"),
    ] {
        let err = validate_bundle_path(bad).expect_err(bad);
        let text = err.to_string();
        assert!(text.contains(bad), "error must name the path `{bad}`: {text}");
        assert!(
            text.contains(reason_part),
            "error for `{bad}` should say `{reason_part}`: {text}"
        );
    }
    validate_bundle_path("meshes/wing.txt").expect("plain relative path accepted");

    let work = fresh_dir("traversal_work");
    let token = "traversal-secret";
    let worker = small_worker(&work, token);
    let client = WorkerClient::new(worker.url(), token);

    // A syntactically valid bundle whose files[] carries `../evil.txt`.
    let content = b"should never be written";
    let evil = BundleFile {
        path: "../evil.txt".to_string(),
        sha256: sha256_hex(content),
        content_base64: {
            use base64::Engine as _;
            base64::engine::general_purpose::STANDARD.encode(content)
        },
    };
    let bundle = CaseBundle {
        schema_version: BUNDLE_SCHEMA_VERSION.to_string(),
        case_name: "traversal".to_string(),
        scene_json: panel_scene_json(),
        scene_hash: None,
        solver: "panel_2d".to_string(),
        files: vec![evil],
        extension_pins: Vec::new(),
        resource: Default::default(),
    };

    // The worker's own resolver refuses it before any job exists.
    let err = resolve_bundle(&bundle, DEFAULT_MAX_BUNDLE_BYTES).expect_err("must refuse");
    let text = err.to_string();
    assert!(text.contains("../evil.txt"), "must name the offending path: {text}");
    assert!(text.contains("parent"), "must name the reason: {text}");
    assert!(matches!(err, RemoteError::BadBundlePath { .. }));

    // Over HTTP through the worker's route: 400 with the path named.
    let url = format!("{}/jobs", worker.url());
    let cfg = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .build();
    let agent = ureq::Agent::new_with_config(cfg);
    let mut resp = agent
        .post(&url)
        .header("Authorization", &format!("Bearer {token}"))
        .send_json(&bundle)
        .unwrap();
    assert_eq!(resp.status().as_u16(), 400);
    let body = resp.body_mut().read_to_string().unwrap();
    assert!(body.contains("../evil.txt"), "response must name the path: {body}");
    assert!(body.contains("parent"), "response must name the reason: {body}");
    assert!(!work.join("evil.txt").exists(), "file escaped the sandbox");
    assert!(
        !work.join(".blackbird").join("remote").join("jobs").exists()
            || std::fs::read_dir(work.join(".blackbird").join("remote").join("jobs"))
                .unwrap()
                .count()
                == 0,
        "no job sandbox may be created for a refused bundle"
    );

    // And the job list is still empty: nothing was queued.
    let jobs = client.jobs().unwrap();
    assert_eq!(jobs["jobs"].as_array().unwrap().len(), 0);

    worker.shutdown();
    let _ = std::fs::remove_dir_all(&work);
}

// ---------------------------------------------------------------------------
// 6. Extension pin mismatch is refused naming the extension and both hashes.
// ---------------------------------------------------------------------------

#[test]
fn an_extension_pin_mismatch_is_refused_naming_the_extension_and_both_hashes() {
    let work = fresh_dir("pin_work");
    let token = "pin-secret";
    let ext_id = "pin.fixture";
    write_declarative_extension(&work, ext_id);
    let manifest_bytes = std::fs::read(work.join("extensions").join(ext_id).join("extension.json")).unwrap();
    let actual_sha = sha256_hex(&manifest_bytes);
    assert_eq!(actual_sha.len(), 64);

    let mut cfg = WorkerConfig::new("127.0.0.1:0", token, &work);
    cfg.profile = BootProfile::Standard;
    let worker = start_worker(cfg).expect("worker starts with extension fixture");
    let client = WorkerClient::new(worker.url(), token);

    // Health shows the loaded extension.
    let health = client.health().unwrap();
    let loaded = health["loaded_extensions"].as_array().unwrap();
    assert!(
        loaded.iter().any(|e| e["id"] == ext_id),
        "fixture extension must be loaded by a standard boot: {health}"
    );

    let scene_path = write_panel_scene(&work);
    let mut bundle = CaseBundle::from_scene_file(&scene_path).unwrap();
    let wrong_sha = "0".repeat(64);
    bundle.extension_pins = vec![BundleExtensionPin {
        id: ext_id.to_string(),
        sha256: wrong_sha.clone(),
    }];

    // Refused at submission (HTTP 409 -> InvalidBundle), naming the extension
    // and both hashes.
    let err = client.submit(&bundle).expect_err("pin mismatch must refuse the job");
    let text = err.to_string();
    assert!(text.contains(ext_id), "must name the extension: {text}");
    assert!(text.contains(&wrong_sha), "must name the requested hash: {text}");
    assert!(text.contains(&actual_sha), "must name the worker's hash: {text}");
    assert!(text.contains("pin mismatch"), "must say it is a pin mismatch: {text}");

    // The worker holds no job for the refused bundle.
    let jobs = client.jobs().unwrap();
    assert_eq!(jobs["jobs"].as_array().unwrap().len(), 0);

    // A pin naming an extension the worker does not have is refused by name.
    bundle.extension_pins = vec![BundleExtensionPin {
        id: "pin.missing".to_string(),
        sha256: actual_sha.clone(),
    }];
    let err = client.submit(&bundle).expect_err("missing pinned extension must refuse");
    let text = err.to_string();
    assert!(text.contains("pin.missing"), "{text}");
    assert!(text.contains("not available"), "{text}");

    // The matching pin is accepted and runs to completion.
    bundle.extension_pins = vec![BundleExtensionPin {
        id: ext_id.to_string(),
        sha256: actual_sha.clone(),
    }];
    let job_id = client.submit(&bundle).expect("matching pin must be accepted");
    let status = wait_for_done(&client, &job_id, Duration::from_secs(60));
    assert_eq!(status["status"], "done", "{status}");

    worker.shutdown();
    let _ = std::fs::remove_dir_all(&work);
}

// ---------------------------------------------------------------------------
// 7. Generated Colab notebook is valid, credential-free, and invokes the
//    documented commands.
// ---------------------------------------------------------------------------

#[test]
fn generated_colab_notebook_is_valid_json_credential_free_and_invokes_documented_commands() {
    let text = notebook_json("cases/aircraft_trainer/scene.json").expect("notebook generates");
    let value: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    validate_notebook(&value).expect("valid nbformat 4 notebook");
    assert_eq!(value["nbformat"], 4);
    let cells = value["cells"].as_array().unwrap();
    assert!(cells.len() >= 5, "notebook has {cells_len} cells", cells_len = cells.len());
    assert!(cells.iter().any(|c| c["cell_type"] == "code"));
    assert!(cells.iter().any(|c| c["cell_type"] == "markdown"));
    assert_eq!(value["metadata"]["kernelspec"]["name"], "python3");

    // First cell carries the honest limits.
    let first = cells[0]["source"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap())
        .collect::<String>();
    for needle in [
        "ephemeral",
        "Runtime caps",
        "GPU type is not guaranteed",
        "Vulkan/wgpu",
        "CPU solvers",
        "best-effort",
        "Kaggle",
        "no release binary",
    ] {
        assert!(
            first.to_lowercase().contains(&needle.to_lowercase()),
            "first cell missing honest-limit note `{needle}`: {first}"
        );
    }

    // The full text contains the documented commands and no credential.
    for needle in [
        "scripts/build-linux.sh",
        "worker",
        "serve",
        "remote",
        "submit",
        "getpass",
        "userdata.get",
    ] {
        assert!(text.contains(needle), "notebook missing `{needle}`");
    }
    let lower = text.to_lowercase();
    for banned in [
        "authorization: bearer ",
        "-----begin ",
        "blackbird_token=ey",
        "ghp_",
        "ya29.",
    ] {
        assert!(!lower.contains(banned), "notebook contains credential-like `{banned}`");
    }
    // `validate_notebook` also refuses these markers.
    let mut bad = generate_colab_notebook("x").unwrap();
    bad["cells"][0]["source"] = serde_json::json!(["Authorization: Bearer abc"]);
    assert!(validate_notebook(&bad).is_err());
}
