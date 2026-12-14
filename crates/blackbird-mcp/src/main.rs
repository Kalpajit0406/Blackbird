//! MCP stdio server (`blackbird-mcp`) serving `run.*`, `script.*`, and `aircraft.*` tools.

use std::io::{BufRead, Write};
use std::path::PathBuf;

use blackbird_mcp::McpServer;

fn main() {
    let root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    // A corrupt task store (or other startup refusal) is a named
    // diagnostic with a remedy, not a panic backtrace.
    let server = match McpServer::new(root) {
        Ok(server) => server,
        Err(e) => {
            eprintln!("blackbird-mcp: failed to initialize server: {e}");
            std::process::exit(1);
        }
    };
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        if let Some(resp) = server.handle_jsonrpc_line(&line) {
            let _ = writeln!(stdout, "{resp}");
            let _ = stdout.flush();
        }
    }
}
