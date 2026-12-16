//! `blackbird-vcs` — git-style versioning for Blackbird projects.
//!
//! # Store layout (`.blackbird/vcs/`)
//!
//! ```text
//! format                 "1\n" — this build reads and writes format 1
//! objects/<2>/<62>       content-addressed payloads (SHA-256 of the bytes)
//! refs/heads/<branch>    one line: the tip commit id
//! HEAD                   "ref: refs/heads/<branch>" or a detached commit id
//! ```
//!
//! Every object read re-hashes the bytes and compares with the id it was
//! asked for; a mismatch is [`VcsError::CorruptObject`] naming the id, a
//! missing file is [`VcsError::MissingObject`]. A scene's object id is the
//! scene's existing `CaseScene::canonical_hash()`, so versioning adds no
//! second scene identity.
//!
//! The API is a set of free functions over `root: &Path` (plus typed result
//! structs), usable from the CLI, the MCP server, the GUI and extension
//! capability slots. Nothing in this crate panics on user input: every
//! refusal is a typed [`VcsError`] naming the field, object or path.

pub mod diff;
pub mod error;
pub mod fsck;
pub mod merge;
pub mod model;
pub mod object;
pub mod ops;
pub mod refs;
pub mod repo;
pub mod snapshot;
pub mod util;

pub use error::VcsError;
pub use fsck::{fsck, FsckProblem, FsckReport};
pub use diff::{ChangeKind, DiffResult, FileDiff, RevisionLabel};
pub use model::{Commit, Tree, TreeEntry};
pub use object::ObjectKind;
pub use ops::{
    checkout, diff, merge, restore, status, CheckoutResult, MergeOptions, MergeResult,
    RestoreResult, StatusResult,
};
pub use repo::{
    branch_create, branch_delete, branch_list, commit, head_info, init, log, log_all,
    resolve_revision,
    BranchInfo, BranchListResult, BranchDeleteResult, CommitOptions, CommitResult, HeadInfo,
    InitResult, LogEntry, LogResult,
};

/// The crate version, reported by `vcs` tooling and receipts.
pub const VCS_VERSION: &str = env!("CARGO_PKG_VERSION");
