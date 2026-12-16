//! Remote compute for Project Blackbird: a versioned case bundle, a
//! bearer-token worker that runs bundles through the existing solver path,
//! a client that verifies what it gets back, and an experimental Colab
//! notebook generator.
//!
//! See `docs/remote-worker.md` for the protocol and the honest limits.

pub mod bundle;
pub mod client;
pub mod error;
pub mod notebook;
pub mod worker;

pub use bundle::{
    build_artifacts, referenced_paths, resolve_bundle, validate_bundle_path, Artifact, BundleFile,
    BundleExtensionPin, CaseBundle, ResourceRequest, ResultBundle, ResolvedBundle,
    ARTIFACT_RECEIPT, ARTIFACT_RESULTS, DEFAULT_MAX_BUNDLE_BYTES, MAX_VRAM_BUDGET_MB,
    BUNDLE_SCHEMA_VERSION,
};
pub use client::{
    recompute_results_hash, token_from_env, verify_result_bundle, ArtifactCheck, VerificationReport,
    WorkerClient, DEFAULT_TOKEN_ENV,
};
pub use error::RemoteError;
pub use notebook::{generate_colab_notebook, notebook_json, validate_notebook, HONEST_LIMITS};
pub use worker::{
    start_worker, tokens_equal, JobSnapshot, JobStatus, WorkerConfig, WorkerHandle,
    MAX_CONCURRENT_JOBS,
};
