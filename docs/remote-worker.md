# Remote worker protocol and client (`blackbird-remote`)

Status: **built** on Windows MSVC with loopback acceptance tests passing
(7 tests in `crates/blackbird-remote/tests/acceptance.rs`). Colab notebook
*generation* is run-proven; executing a notebook on Google Colab is the
user's step and has **not** been run by this project.

## Honest limits

- One job at a time per worker (`MAX_CONCURRENT_JOBS = 1`): every solver in
  this workspace is CPU or single-GPU, and the sealed 5,000 MB VRAM ceiling
  applies to the whole worker process. Additional submissions wait in
  `queued`.
- The worker speaks plain HTTP/1.1 on a loopback address. There is no TLS
  and no user management: put it behind a tunnel (SSH, `cloudflared`, ...)
  before exposing it beyond loopback. The bearer token is a single shared
  secret.
- The worker is not a sandbox in the OS sense: it is a trusted process that
  runs scenes for a token holder. Bundle paths are validated so no file can
  be written outside a job sandbox, but a scene runs the solvers the local
  CLI runs, with the same preflight and the same sealed blockers.
- `GET /health` is unauthenticated by design (it must be probeable before a
  token exists). It reports version, profile, loaded extension ids, the GPU
  adapter name, and queue depth only — never the token, job contents or
  results.

## Running a worker

```text
blackbird worker serve --bind 127.0.0.1:7841 --token-env BLACKBIRD_TOKEN [--profile ...] [--ext-dir ...]
```

- `--token-env <VAR>` reads the bearer token from an environment variable.
  `--token <value>` also exists but a value on the command line lands in
  shell history; prefer the environment. The token is never printed or
  logged; the startup line says `"token_configured": true` only.
- The extension boot profile is the global `--profile` flag (`standard` by
  default; `core` is the microkernel profile). `--ext-dir` appends a
  discovery root. The boot report's loaded extensions are listed by
  `GET /health`.
- Project root is the worker's current directory: `extensions/` is discovered
  there, and job sandboxes live at `.blackbird/remote/jobs/<job-id>/`.

## HTTP API

Every route except `GET /health` requires `Authorization: Bearer <token>`.
Missing or wrong token answers `401` with
`{"code":"unauthorized","error":"..."}`; the token value is never echoed.
The token comparison is `blackbird_remote::tokens_equal`, a constant-time
byte compare exported from this crate and shared with the MCP HTTP
transport (`blackbird-mcp --listen --token-env`, `POST /mcp`, same bearer
convention and same unauthenticated `GET /health`; loopback needs no token,
any non-loopback MCP bind refuses without one; see `AGENTS.md` §7) so the
two HTTP surfaces do not drift.

| Route | Auth | Meaning |
|---|---|---|
| `GET /health` | none | `{status, version, profile, loaded_extensions:[{id,version,backend,name}], gpu_adapter, queue_depth, sealed_vram_ceiling_mb, max_concurrent_jobs}` |
| `POST /jobs` | bearer | Body: case bundle (below). `201 {job_id, status:"queued"}`; `400` named bundle error; `409` extension pin refusal; `413` bundle over the size cap; `431` headers over 1 MiB |
| `GET /jobs` | bearer | `{jobs:[{job_id,status,progress,scene_hash,solver}], queue_depth}` |
| `GET /jobs/<id>` | bearer | `{job_id,status,progress,events,log_tail,error,scene_hash,solver,cancel_latency_ms}`; status is `queued` / `running` / `done` / `failed` / `cancelled` |
| `POST /jobs/<id>/cancel` | bearer | Cancels through the existing `CancelToken`; `{job_id,cancel_requested,status}`. Cancellation is cooperative: solvers that poll `CancelToken` (RANS, CPU LBM, GPU LBM bench/external) stop between iterations/steps; panel/VLM/propwash/unsteady run to completion and the finished result is discarded and the job marked `cancelled` |
| `GET /jobs/<id>/result` | bearer | `200` result bundle; `202` still queued/running; `409` `{status:"failed"|"cancelled",error}`; `404` unknown job |

`progress` is approximate (0.05 at start, 0.15 on `tier_chosen`, 0.5 on
`iteration_residual`, 0.8 on `running_coefficients`, 0.95 on `done`, 1.0
when the result is built). `events` keeps the last 512 `ProgressEvent`s from
the existing solver event stream. Cancellation latency is measured on the
worker from the cancel request to the job reaching `cancelled` and reported
in `cancel_latency_ms`.

## Case bundle (`POST /jobs`)

```json
{
  "schema_version": "0.1.0",
  "case_name": "aircraft_trainer",
  "scene_json": "<the scene file text>",
  "scene_hash": "<CaseScene::canonical_hash(); the worker recomputes and refuses a mismatch>",
  "solver": "<SolverChoice::name(); the worker refuses a mismatch>",
  "files": [{ "path": "airfoils/clark_y.dat", "sha256": "<hex>", "content_base64": "..." }],
  "extension_pins": [{ "id": "user.mod", "sha256": "<manifest sha256 hex>" }],
  "resource": { "gpu": false, "vram_budget_mb": 5000 }
}
```

- `files` carries every file the scene references by relative path: a UIUC
  `.dat` airfoil and a RANS `mesh_path`. Build a bundle from a scene with
  `blackbird remote bundle <scene.json> --out case.bundle.json`. A scene
  reference that is absolute, contains `..`, or is missing from `files` is
  refused by name.
- **Path rule**: every bundle file path must be forward-slash relative with
  plain segments — no leading `/`, no `\`, no drive prefix, no `.` or `..`
  segment, no empty segment, no NUL. Refused entries are named with the
  path and reason; nothing is written to disk before every path and hash has
  been checked, and no sandbox is created for a refused bundle.
- **Per-file hash**: each `sha256` is checked against the decoded bytes;
  a mismatch names the path and both hashes.
- **Size cap**: decoded bytes across `files` must stay at or under
  `DEFAULT_MAX_BUNDLE_BYTES = 64 MiB` (67,108,864 bytes), configurable with
  `worker serve --max-bundle-bytes <N>`. The HTTP body cap is the configured
  cap plus 4 KiB of JSON envelope.
- **Resource request**: `vram_budget_mb` must be 1..=5,000; the sealed
  ceiling is never raised by a bundle.
- **Extension pins**: for each pin the worker looks up its own registry by
  id. Unknown id → refused naming the id and the registry error. Hash
  differs → refused naming the extension, the requested hash and the
  worker's manifest hash. A discovered-but-unloaded extension → refused
  naming the id (a pin never silently runs unmodded). Pins are checked
  before a job is queued and again before the job runs.

## Execution path

The worker calls the same library entry points as the local CLI: preflight
first (`preflight_scene`; blockers fail the job with the same code and
message), then `run_scene_with_extensions_events` on the worker's registry
(the GPU LBM bench branch mirrors the daemon's `execute_scene`). There is no
second solver path. The receipt is the normal `RunReceipt` with:

- `run_id` = the worker `job_id`;
- `host_gpu` = the adapter the worker probed at startup;
- `worker: {host, blackbird_version, blackbird_commit, gpu_adapter, profile}`
  present **only** on worker runs (`skip_serializing_if` absent otherwise,
  so local receipts are byte-identical to before this field existed).

## Client (`blackbird run --remote`, `blackbird remote ...`)

```text
blackbird run --remote 127.0.0.1:7841 --token-env BLACKBIRD_TOKEN cases/aircraft_trainer/scene.json
blackbird remote health --url http://127.0.0.1:7841
blackbird remote jobs --url ... --token-env BLACKBIRD_TOKEN [--id job-1]
blackbird remote cancel job-1 --url ... --token-env BLACKBIRD_TOKEN
blackbird remote bundle cases/wing/scene.json --out case.bundle.json
blackbird remote submit --url ... --token-env BLACKBIRD_TOKEN --bundle case.bundle.json --wait
blackbird remote result job-1 --url ... --token-env BLACKBIRD_TOKEN
blackbird remote colab-notebook cases/aircraft_trainer/scene.json --out run.ipynb
```

- The token is read from the environment variable named by `--token-env`
  (default `BLACKBIRD_TOKEN`). `run --remote` rejects a Rune `.rn` script.
  No command logs the token, and no error message includes it.
- **Local preflight first**: `run --remote` runs the same
  `preflight_scene` as a local run; a sealed blocker stops locally with the
  identical code and message and nothing is submitted.
- Progress is polled (`transport: "http-polling"` labelled in `--progress`
  JSON lines); polling is the whole streaming mechanism today.
- **Local verification**: before a result is printed or saved, the client
  removes `results_hash` from the results object and recomputes SHA-256 to
  compare with `receipt.results_hash` (the same rule `build_receipt` hashed
  by), checks every artifact's `sha256` against the bytes received, and
  checks that the `receipt.json` / `results.json` artifacts agree with the
  envelope. A mismatch is a loud error naming the file and both hashes; the
  raw result bundle is written to `<out_dir or .>/<job_id>.result.quarantine.json`
  and is never presented as valid.

## MCP tools

`remote.health`, `remote.submit`, `remote.status`, `remote.cancel`,
`remote.result` mirror the CLI. Arguments: `url`, `token_env` (name only;
a literal token argument is not a key), `scene` (project-relative),
`job_id`, `out_dir` (project-relative), `wait`, `timeout_s`.

## Colab notebook generator (experimental)

`blackbird remote colab-notebook <scene.json> --out run.ipynb` writes a
Jupyter notebook (nbformat 4). It never logs in to Colab and embeds no
credentials: the user opens it in Colab and runs the cells themselves.

Honest limits, stated in the notebook's first cell:

- Colab sessions are ephemeral: the runtime can be recycled at any time and
  everything built in it is lost.
- Runtime caps apply (free tier sessions are cut off after hours; idle GPU
  runtimes disconnect). A long RANS/LBM job may not finish in one session.
- The GPU type is not guaranteed and changes between sessions.
- Vulkan/wgpu on Colab GPUs is unreliable (drivers/ICD vary by session), so
  GPU LBM is best-effort only. CPU solvers (panel, VLM, propwash, unsteady,
  RANS-CPU, LBM-CPU) are the reliable path.
- **No release binary is published**, so the notebook clones the repository
  and builds headless from source (`scripts/build-linux.sh headless`).
- The token is read at run time from a Colab secret named `BLACKBIRD_TOKEN`
  (`google.colab.userdata`) or a masked `getpass` prompt; it is never
  written into the notebook.
- Kaggle Notebooks: the same commands work in a Kaggle cell if you provide
  a Rust toolchain and clone the repository yourself; no Kaggle export is
  automated.

The notebook: clones + builds headless, takes a case bundle path or https
URL, loads the token, starts `blackbird worker serve --profile core` on
loopback, runs `blackbird remote submit --bundle ... --wait`, and writes
the verified result to a path the user chooses (optionally a mounted Drive
path).

Status: `.ipynb` generation and JSON/lint validation are run-proven by
`generated_colab_notebook_is_valid_json_credential_free_and_invokes_documented_commands`
and `blackbird remote colab-notebook`; an actual Colab execution is **not**
run-proven here.
