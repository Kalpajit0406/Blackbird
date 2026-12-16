//! Typed errors for the version store.
//!
//! Every variant names the field, object or path that caused it. Nothing in
//! this crate panics on user input: a malformed path, a bad ref name, a
//! corrupt object file or a scene that does not parse all come back here.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum VcsError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("not a versioned project: {path} is missing; run `blackbird vcs init` first")]
    NotInitialized { path: String },

    #[error(
        "unsupported version-store format `{found}` at {path}: this build reads format \
         `{expected}` and refuses to overwrite a store it does not understand"
    )]
    UnsupportedFormat {
        path: String,
        found: String,
        expected: String,
    },

    /// An object file exists but its bytes do not match its name, or its
    /// header is unreadable. The `id` is always the object's address.
    #[error("object `{id}` is corrupt: {reason}")]
    CorruptObject { id: String, reason: String },

    /// The object is not on disk but a tree, commit or ref names it.
    #[error("object `{id}` is missing ({context})")]
    MissingObject { id: String, context: String },

    #[error("invalid path `{path}`: {reason}")]
    InvalidPath { path: String, reason: String },

    #[error("invalid branch name `{name}`: {reason}")]
    InvalidRef { name: String, reason: String },

    #[error("invalid object kind `{kind}` in {path}")]
    BadObjectKind { path: String, kind: String },

    #[error("scene `{path}` is not valid: {message}")]
    BadScene { path: String, message: String },

    #[error("aircraft assembly `{path}` is not valid: {message}")]
    BadAircraft { path: String, message: String },

    #[error("referenced file `{path}` from scene `{scene}` {reason}")]
    BadReference {
        scene: String,
        path: String,
        reason: String,
    },

    #[error("nothing to commit: {reason}")]
    NothingToCommit { reason: String },

    #[error(
        "empty commit refused: tree `{tree}` is identical to parent `{parent}`; pass \
         --allow-empty to record it anyway"
    )]
    EmptyCommit { tree: String, parent: String },

    #[error("branch `{name}` not found")]
    RefNotFound { name: String },

    #[error("revision `{rev}` not found (no branch or commit has that name)")]
    RevisionNotFound { rev: String },

    #[error("ambiguous revision `{rev}`: matches {candidates}")]
    AmbiguousRevision { rev: String, candidates: String },

    #[error("HEAD is detached at `{commit}`; {action} needs a branch")]
    DetachedHead { commit: String, action: String },

    #[error(
        "checkout refused: locally modified files differ from HEAD: {}; commit them or pass \
         --force to overwrite",
        .paths.join(", ")
    )]
    LocalChanges { paths: Vec<String> },

    #[error("branch `{name}` already exists at {commit}")]
    BranchExists { name: String, commit: String },

    #[error("branch `{name}` does not exist")]
    BranchNotFound { name: String },

    #[error("cannot delete branch `{name}`: it is the checked-out branch; switch away first")]
    DeleteCurrentBranch { name: String },

    #[error(
        "branch `{name}` is not fully merged into `{into}` (tip {tip}); merge it first or pass \
         -D to force deletion"
    )]
    BranchNotMerged {
        name: String,
        into: String,
        tip: String,
    },

    #[error("path `{path}` is not in commit `{commit}`")]
    PathNotInCommit { path: String, commit: String },

    #[error(
        "merge refused: working tree has local changes: {}; commit or discard them first",
        .paths.join(", ")
    )]
    DirtyWorkingTree { paths: Vec<String> },

    #[error("merge refused: merged `{file}` is not a valid {kind}: {message}")]
    BadMergedFile {
        file: String,
        kind: String,
        message: String,
    },

    #[error("invalid merge strategy `{strategy}`: expected `ours` or `theirs`")]
    BadStrategy { strategy: String },

    #[error("not a directory: {path}")]
    NotADirectory { path: String },

    #[error("bad argument: {message}")]
    BadArgument { message: String },
}
