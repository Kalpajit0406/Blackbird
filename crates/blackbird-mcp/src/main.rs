//! `blackbird-mcp`: MCP JSON-RPC server over stdio (default) or HTTP.
//!
//! The two transports call the same dispatcher (`McpServer`), so the tool
//! surface is the same. stdio is one JSON object per line on stdin/stdout.
//! HTTP (`--listen [ADDR]`) is one JSON-RPC request per `POST /mcp` and one
//! JSON-RPC response body; notifications answer `202` with no body. The
//! default HTTP bind is loopback `127.0.0.1:7850` and needs no token; a
//! non-loopback bind requires `--token-env <VAR>` naming an environment
//! variable that holds the bearer token (never a literal argument, never
//! logged). With a token configured, every route except `GET /health` needs
//! `Authorization: Bearer <token>`. There is no TLS here.

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;

use blackbird_mcp::http::{read_token_env, McpHttpConfig, McpHttpServer, DEFAULT_HTTP_BIND};
use blackbird_mcp::McpServer;

fn usage() -> &'static str {
    "blackbird-mcp: MCP JSON-RPC server\n\
     \n\
     usage: blackbird-mcp [--project DIR] [--listen [ADDR]] [--token-env VAR]\n\
     \n\
       --project DIR    project root for scene-relative paths (default: cwd)\n\
       --listen [ADDR]  serve JSON-RPC over HTTP on POST /mcp instead of stdio\n\
                        (default address: 127.0.0.1:7850, loopback)\n\
       --token-env VAR  read the HTTP bearer token from environment variable VAR\n\
                        (required for a non-loopback bind; optional on loopback,\n\
                        where every route except GET /health then needs it)\n\
       --help           this text\n\
     \n\
     With no flags the server speaks one JSON object per line on stdin/stdout.\n"
}

fn main() {
    let mut project = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut listen: Option<String> = None;
    let mut token_env: Option<String> = None;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                print!("{}", usage());
                return;
            }
            "--project" => {
                i += 1;
                match args.get(i) {
                    Some(p) => project = PathBuf::from(p),
                    None => fail("--project needs a directory"),
                }
            }
            "--listen" => {
                if let Some(next) = args.get(i + 1) {
                    if !next.starts_with("--") {
                        listen = Some(next.clone());
                        i += 1;
                    } else {
                        listen = Some(DEFAULT_HTTP_BIND.to_string());
                    }
                } else {
                    listen = Some(DEFAULT_HTTP_BIND.to_string());
                }
            }
            "--token-env" => {
                i += 1;
                match args.get(i) {
                    Some(v) if !v.trim().is_empty() => token_env = Some(v.trim().to_string()),
                    _ => fail("--token-env needs an environment variable name"),
                }
            }
            other => fail(&format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    let server = match McpServer::new(project) {
        Ok(server) => Arc::new(server),
        Err(e) => {
            eprintln!("blackbird-mcp: failed to initialize server: {e}");
            std::process::exit(1);
        }
    };

    match listen {
        Some(bind) => {
            let token = match &token_env {
                Some(var) => match read_token_env(var) {
                    Ok(t) => Some(t),
                    Err(e) => fail(&e),
                },
                None => None,
            };
            let http = match McpHttpServer::start(
                server,
                McpHttpConfig {
                    bind: bind.clone(),
                    token,
                },
            ) {
                Ok(s) => s,
                Err(e) => fail(&e),
            };
            eprintln!(
                "blackbird-mcp listening on {} (POST JSON-RPC; {}; GET /health)",
                http.url(),
                if token_env.is_some() {
                    "bearer token required"
                } else {
                    "loopback, no token"
                }
            );
            http.wait();
        }
        None => {
            if token_env.is_some() {
                eprintln!(
                    "blackbird-mcp: --token-env applies to --listen; stdio has no HTTP \
                     transport to authenticate, so the flag is ignored"
                );
            }
            serve_stdio(&server);
        }
    }
}

fn fail(message: &str) -> ! {
    eprintln!("blackbird-mcp: {message}");
    eprintln!("\n{}", usage());
    std::process::exit(2);
}

fn serve_stdio(server: &McpServer) {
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
