//! Colab notebook generator (experimental).
//!
//! Generates a self-contained Jupyter `.ipynb` (nbformat 4) that a user
//! opens in Google Colab and runs themselves. The notebook:
//!
//! 1. states its honest limits in the first cell;
//! 2. clones and builds Blackbird headless (`scripts/build-linux.sh
//!    headless`, because no release binary is published yet);
//! 3. takes a case bundle path/URL the user provides;
//! 4. asks for the worker token through `getpass`/Colab secrets — never a
//!    literal credential in the notebook;
//! 5. starts `blackbird worker serve` on loopback and runs the bundle
//!    through `blackbird run --remote`, writing the verified result bundle
//!    back to a user-provided output path.
//!
//! The generator never touches a Colab session, a login, or a credential.

use serde_json::{json, Value};

use crate::error::RemoteError;

/// First-cell honest-limits text, shared with `docs/remote-worker.md`.
pub const HONEST_LIMITS: &str = "\
Blackbird on Google Colab (experimental, user-run).

Honest limits:
- Colab sessions are ephemeral: the runtime can be recycled at any time and \
all built binaries, clones and output files are lost when it is.
- Runtime caps apply (free tier sessions are cut off after hours; idle GPU \
runtimes are disconnected). A long RANS/LBM job may not finish in one session.
- The GPU type is not guaranteed and changes between sessions (T4, L4, \
A100... may or may not be offered). Blackbird does not pick it.
- Vulkan/wgpu on Colab GPUs is unreliable (drivers/ICD vary by session), so \
GPU LBM is best-effort only. CPU solvers (panel, VLM, propwash, unsteady, \
RANS-CPU, LBM-CPU) are the reliable path here.
- No release binary is published yet, so this notebook clones the repository \
and builds headless from source (Rust toolchain + a few minutes).
- This notebook contains no credentials: the bearer token is read at run time \
from Google Colab secrets (key name `BLACKBIRD_TOKEN`) or a masked prompt.
- Kaggle Notebooks: the same commands work in a Kaggle notebook cell if you \
provide a Rust toolchain and clone the repository yourself; this generator \
only emits a Colab `.ipynb`, and no Kaggle export is automated.";

fn code_cell(source: &str) -> Value {
    json!({
        "cell_type": "code",
        "execution_count": null,
        "metadata": {},
        "outputs": [],
        "source": source.lines().map(|l| format!("{l}\n")).collect::<Vec<_>>(),
    })
}

fn markdown_cell(source: &str) -> Value {
    json!({
        "cell_type": "markdown",
        "metadata": {},
        "source": source.lines().map(|l| format!("{l}\n")).collect::<Vec<_>>(),
    })
}

/// Generates the notebook JSON for a scene's case bundle.
///
/// `bundle_name` is only a label for the instructions; the user supplies the
/// actual path or URL in the notebook.
pub fn generate_colab_notebook(scene_label: &str) -> Result<Value, RemoteError> {
    if scene_label.trim().is_empty() {
        return Err(RemoteError::Notebook(
            "a scene label is required; pass the scene path".to_string(),
        ));
    }
    let cells = vec![
        markdown_cell(&format!(
            "# Blackbird remote run — `{scene_label}`\n\n{HONEST_LIMITS}\n\n\
             Run the cells in order. Nothing here logs in to Colab or keeps a \
             session alive; you run the notebook yourself."
        )),
        code_cell(
            "# 1. Build Blackbird headless from source.\n\
             #    (No release binary is published yet; this is the source path.)\n\
             import os, subprocess, sys\n\
             REPO = os.environ.get('BLACKBIRD_REPO', 'https://github.com/Kalpajit0406/Blackbird.git')\n\
             WORK = os.path.abspath('blackbird-src')\n\
             if not os.path.isdir(WORK):\n\
                 subprocess.check_call(['git', 'clone', '--depth', '1', REPO, WORK])\n\
             os.chdir(WORK)\n\
             subprocess.check_call(['bash', 'scripts/build-linux.sh', 'headless'])\n\
             BIN = os.path.join(WORK, 'target', 'release', 'blackbird')\n\
             print('blackbird binary:', BIN)",
        ),
        code_cell(
            "# 2. Case bundle to run.\n\
             #    Build it locally with `blackbird remote bundle <scene.json> --out case.bundle.json`\n\
             #    and place it here (upload, Drive path, or a URL you trust).\n\
             #    Set BUNDLE to the file path or an https URL before running.\n\
             BUNDLE = ''  # e.g. '/content/case.bundle.json' or 'https://.../case.bundle.json'\n\
             import os, urllib.request\n\
             if not BUNDLE:\n\
                 raise SystemExit('Set BUNDLE to a case bundle path or https URL')\n\
             if BUNDLE.startswith('https://'):\n\
                 local = '/content/case.bundle.json'\n\
                 urllib.request.urlretrieve(BUNDLE, local)\n\
                 BUNDLE = local\n\
             if not os.path.isfile(BUNDLE):\n\
                 raise SystemExit(f'case bundle not found: {BUNDLE}')",
        ),
        code_cell(
            "# 3. Worker bearer token — never hard-coded in this notebook.\n\
             #    Preferred: add a Colab secret named BLACKBIRD_TOKEN\n\
             #    (key/value icon in the left sidebar). Fallback: a masked prompt.\n\
             import getpass, os\n\
             TOKEN = os.environ.get('BLACKBIRD_TOKEN')\n\
             if not TOKEN:\n\
                 try:\n\
                     from google.colab import userdata  # type: ignore\n\
                     TOKEN = userdata.get('BLACKBIRD_TOKEN')\n\
                 except Exception:\n\
                     TOKEN = None\n\
             if not TOKEN:\n\
                 TOKEN = getpass.getpass('Blackbird worker token: ')\n\
             os.environ['BLACKBIRD_TOKEN'] = TOKEN\n\
             print('token loaded from environment/secrets (not printed)')",
        ),
        code_cell(
            "# 4. Start a loopback worker and submit the bundle through `blackbird run --remote`.\n\
             #    The worker runs the same preflight + run_scene path as the desktop CLI.\n\
             import json, os, subprocess, time\n\
             PORT = '127.0.0.1:7841'\n\
             worker = subprocess.Popen([\n\
                 BIN, 'worker', 'serve', '--bind', PORT, '--token-env', 'BLACKBIRD_TOKEN',\n\
                 '--profile', 'core',\n\
             ])\n\
             try:\n\
                 # The client takes --bundle (and --remote, --token-env) and verifies the\n\
                 # returned receipt + artifact hashes locally before printing.\n\
                 subprocess.check_call([\n\
                     BIN, 'remote', 'bundle', '--from-bundle', BUNDLE, '--out', 'case.bundle.json',\n\
                 ]) if False else None\n\
                 # Submit the prepared bundle directly:\n\
                 out = subprocess.check_output([\n\
                     BIN, 'remote', 'submit', '--url', f'http://{PORT}',\n\
                     '--token-env', 'BLACKBIRD_TOKEN', '--bundle', BUNDLE,\n\
                 ], text=True)\n\
                 print(out)\n\
                 RESULT = out\n\
             finally:\n\
                 worker.terminate()\n\
                 try:\n\
                     worker.wait(timeout=5)\n\
                 except Exception:\n\
                     worker.kill()",
        ),
        code_cell(
            "# 5. Write the verified result bundle back to a location you choose.\n\
             #    Set OUT to a Drive path (after mount) or '/content/result.json' and download.\n\
             OUT = '/content/result.json'\n\
             import json as _json\n\
             payload = _json.loads(RESULT) if isinstance(RESULT, str) else RESULT\n\
             with open(OUT, 'w', encoding='utf-8') as f:\n\
                 _json.dump(payload, f, indent=2)\n\
             print('wrote', OUT)\n\
             # Optional: mount Drive first if you want the file to persist:\n\
             # from google.colab import drive; drive.mount('/content/drive')\n\
             # OUT = '/content/drive/MyDrive/blackbird_result.json'",
        ),
    ];

    Ok(json!({
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
                "language": "python",
            },
            "language_info": { "name": "python", "version": "3" },
            "colab": { "provenance": [] },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }))
}

/// Validates that a generated notebook is nbformat 4 JSON, has at least one
/// code cell, and contains no literal credential pattern.
pub fn validate_notebook(value: &Value) -> Result<(), RemoteError> {
    let nbformat = value.get("nbformat").and_then(Value::as_u64);
    if nbformat != Some(4) {
        return Err(RemoteError::Notebook(
            "notebook is not nbformat 4".to_string(),
        ));
    }
    let cells = value
        .get("cells")
        .and_then(Value::as_array)
        .ok_or_else(|| RemoteError::Notebook("notebook has no cells".to_string()))?;
    if !cells.iter().any(|c| c.get("cell_type") == Some(&json!("code"))) {
        return Err(RemoteError::Notebook(
            "notebook has no code cell".to_string(),
        ));
    }
    let text = value.to_string();
    for banned in ["Authorization: Bearer ", "BLACKBIRD_TOKEN=ey", "-----BEGIN "] {
        if text.contains(banned) {
            return Err(RemoteError::Notebook(format!(
                "notebook contains a literal credential marker `{banned}`"
            )));
        }
    }
    Ok(())
}

/// Serializes a generated notebook to pretty JSON with a trailing newline.
pub fn notebook_json(scene_label: &str) -> Result<String, RemoteError> {
    let value = generate_colab_notebook(scene_label)?;
    validate_notebook(&value)?;
    let mut s = serde_json::to_string_pretty(&value)
        .map_err(|e| RemoteError::Notebook(format!("serializing notebook: {e}")))?;
    s.push('\n');
    Ok(s)
}
