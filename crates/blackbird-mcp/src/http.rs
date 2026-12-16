//! HTTP transport for the MCP server (`blackbird-mcp --listen [ADDR]`).
//!
//! The stdio loop and this transport call the same
//! [`McpServer::handle_jsonrpc_line`], so the tool surface is identical: one
//! JSON-RPC request per `POST /mcp`, one JSON-RPC response as the body, or
//! `202 Accepted` with an empty body for a notification (no `id`). There is no
//! SSE stream, no session id and no `Mcp-Session-Id` header: this is a plain
//! JSON-RPC-over-HTTP request/response transport, not the MCP Streamable HTTP
//! session protocol.
//!
//! # Auth story
//!
//! The default bind is `127.0.0.1:7850` (loopback), where trust is the local
//! user's, the same boundary stdio already has. A non-loopback bind without a
//! token is refused at startup by name: put the token in an environment
//! variable and pass `--token-env <VAR>` (the token is never read from an
//! argument, never logged, and compared in constant time through
//! [`blackbird_remote::tokens_equal`], the same helper the Phase 2 remote
//! worker uses). With a token configured, every route except `GET /health`
//! requires `Authorization: Bearer <token>`, including unknown routes so a
//! wrong token cannot probe which routes exist. A token on loopback is
//! accepted too. There is no TLS here: exposing it off the machine needs a TLS
//! terminator or a trusted private network in front of it.

use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use serde_json::json;

use crate::McpServer;

/// Default bind address for `blackbird-mcp --listen`: loopback only.
pub const DEFAULT_HTTP_BIND: &str = "127.0.0.1:7850";
/// The one JSON-RPC route (`POST`).
pub const MCP_HTTP_PATH: &str = "/mcp";
/// Header bytes accepted before a request is refused (`431`).
const MAX_HEADER_BYTES: usize = 1_048_576;
/// JSON-RPC body bytes accepted; past this the request is refused (`413`).
/// A whole scene or script fits; the cap exists so an unauthenticated or
/// mistaken peer cannot make the server buffer without bound.
pub const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Configuration for [`McpHttpServer::start`].
#[derive(Debug, Clone)]
pub struct McpHttpConfig {
    /// Address to bind, e.g. `127.0.0.1:7850` or `127.0.0.1:0`.
    pub bind: String,
    /// Bearer token required on every route except `GET /health`. `None` is
    /// admitted only for a loopback bind address.
    pub token: Option<String>,
}

impl Default for McpHttpConfig {
    fn default() -> Self {
        Self {
            bind: DEFAULT_HTTP_BIND.to_string(),
            token: None,
        }
    }
}

/// Reads a bearer token from the named environment variable.
///
/// The token is never accepted as a literal command-line argument and never
/// echoed: a missing or empty variable is a named error.
pub fn read_token_env(env_name: &str) -> Result<String, String> {
    match std::env::var(env_name) {
        Ok(v) if !v.trim().is_empty() => Ok(v.trim().to_string()),
        _ => Err(format!(
            "environment variable '{env_name}' is not set or is empty; put the MCP HTTP \
             bearer token in it (the token is read from the environment only, never from \
             a literal argument, and is never logged)"
        )),
    }
}

/// The startup auth rule, split out so it is testable without opening a
/// public socket: a token must be non-empty if given, and a non-loopback bind
/// must have one.
pub fn validate_bind(local_addr: SocketAddr, token: Option<&str>) -> Result<(), String> {
    if let Some(t) = token {
        if t.trim().is_empty() {
            return Err(
                "the MCP HTTP bearer token is empty; put a non-empty value in the \
                 --token-env variable, or omit --token-env on a loopback bind"
                    .to_string(),
            );
        }
    }
    if token.is_none() && !local_addr.ip().is_loopback() {
        return Err(format!(
            "refusing to serve MCP over HTTP on {local_addr}: a non-loopback listener needs \
             a bearer token — pass --token-env <VAR> naming an environment variable that \
             holds it; the default bind {DEFAULT_HTTP_BIND} is loopback and needs none"
        ));
    }
    Ok(())
}

/// A running HTTP MCP server. Drop or [`shutdown`](Self::shutdown) stops the
/// accept loop; connection threads finish on their own read timeout.
pub struct McpHttpServer {
    local_addr: SocketAddr,
    stop: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl McpHttpServer {
    /// Binds, validates the auth rule, and starts accepting connections on a
    /// background thread. Returns once the listener is bound and the thread
    /// is running.
    pub fn start(server: Arc<McpServer>, config: McpHttpConfig) -> Result<Self, String> {
        let listener = TcpListener::bind(&config.bind).map_err(|e| {
            format!(
                "cannot bind MCP HTTP listener on '{}': {e}",
                config.bind
            )
        })?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| format!("MCP HTTP local_addr failed: {e}"))?;
        validate_bind(local_addr, config.token.as_deref())?;
        let token = config
            .token
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty());
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("MCP HTTP nonblocking listener: {e}"))?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();
        let accept_thread = std::thread::spawn(move || {
            loop {
                if stop_thread.load(Ordering::SeqCst) {
                    break;
                }
                match listener.accept() {
                    Ok((stream, _peer)) => {
                        let server = server.clone();
                        let token = token.clone();
                        std::thread::spawn(move || {
                            let _ = stream.set_nonblocking(false);
                            handle_connection(stream, &server, token.as_deref());
                        });
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                }
            }
        });
        Ok(Self {
            local_addr,
            stop,
            accept_thread: Some(accept_thread),
        })
    }

    /// The bound address (`127.0.0.1:<port>`; port is the OS-assigned one
    /// when the config asked for `:0`).
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// The JSON-RPC endpoint URL, e.g. `http://127.0.0.1:7850/mcp`.
    pub fn url(&self) -> String {
        format!("http://{}{}", self.local_addr, MCP_HTTP_PATH)
    }

    /// Stops the accept loop and waits for it to exit. In-flight requests
    /// finish on their own read timeout.
    pub fn shutdown(mut self) {
        self.stop_impl();
    }

    /// Blocks the calling thread until the accept loop exits (normally only
    /// when another handle stops it, or forever for the binary).
    pub fn wait(mut self) {
        if let Some(t) = self.accept_thread.take() {
            let _ = t.join();
        }
    }

    fn stop_impl(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.accept_thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for McpHttpServer {
    fn drop(&mut self) {
        if self.accept_thread.is_some() {
            self.stop_impl();
        }
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn http_response(status: u16, reason: &str, body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
         Cache-Control: no-store\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

fn json_error(code: &str, message: impl Into<String>) -> String {
    json!({ "code": code, "error": message.into() }).to_string()
}

fn write_and_flush(stream: &mut TcpStream, resp: &[u8]) {
    let _ = stream.write_all(resp);
    let _ = stream.flush();
}

fn handle_connection(mut stream: TcpStream, server: &McpServer, token: Option<&str>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        match stream.read(&mut chunk) {
            Ok(0) => {
                let _ = stream.shutdown(Shutdown::Both);
                return;
            }
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(_) => return,
        }
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > MAX_HEADER_BYTES {
            let resp = http_response(
                431,
                "Request Header Fields Too Large",
                &json_error("header_too_large", "request headers exceed 1 MiB"),
            );
            write_and_flush(&mut stream, &resp);
            return;
        }
    };
    let header_text = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = header_text.lines();
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("").to_string();

    let mut content_length: usize = 0;
    let mut bad_content_length: Option<String> = None;
    let mut authorization: Option<String> = None;
    for line in lines {
        let lower = line.to_ascii_lowercase();
        if let Some(v) = lower.strip_prefix("content-length:") {
            match v.trim().parse::<usize>() {
                Ok(n) => content_length = n,
                Err(_) => bad_content_length = Some(v.trim().to_string()),
            }
        } else if lower.starts_with("authorization:") {
            // Header *name* is case-insensitive; the token value is taken from
            // the original line and compared byte for byte.
            if let Some((_, value)) = line.split_once(':') {
                authorization = Some(value.trim().to_string());
            }
        }
    }

    if let Some(raw) = bad_content_length {
        let resp = http_response(
            400,
            "Bad Request",
            &json_error(
                "bad_content_length",
                format!("Content-Length '{raw}' is not a non-negative integer"),
            ),
        );
        write_and_flush(&mut stream, &resp);
        return;
    }

    let (path, _query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.clone(), String::new()),
    };

    // `GET /health` is the only unauthenticated route; every other path,
    // unknown ones included, is behind the bearer token when one is
    // configured.
    if method == "GET" && path == "/health" {
        let body = json!({
            "status": "ok",
            "transport": "http",
            "route": MCP_HTTP_PATH,
            "version": env!("CARGO_PKG_VERSION"),
        })
        .to_string();
        write_and_flush(&mut stream, &http_response(200, "OK", &body));
        return;
    }

    if let Some(expected) = token {
        let presented = authorization.as_deref().and_then(|a| {
            let (scheme, value) = a.split_once(' ')?;
            if !scheme.eq_ignore_ascii_case("bearer") {
                return None;
            }
            let value = value.trim();
            (!value.is_empty()).then_some(value)
        });
        let Some(presented) = presented else {
            let body = json_error(
                "unauthorized",
                "missing bearer token; send `Authorization: Bearer <token>`",
            );
            write_and_flush(&mut stream, &http_response(401, "Unauthorized", &body));
            return;
        };
        if !blackbird_remote::tokens_equal(presented, expected) {
            let body = json_error("unauthorized", "invalid bearer token");
            write_and_flush(&mut stream, &http_response(401, "Unauthorized", &body));
            return;
        }
    }

    if content_length > MAX_HTTP_BODY_BYTES {
        let body = json_error(
            "payload_too_large",
            format!(
                "body of {content_length} bytes exceeds the {MAX_HTTP_BODY_BYTES} byte \
                 MCP HTTP cap"
            ),
        );
        write_and_flush(&mut stream, &http_response(413, "Payload Too Large", &body));
        return;
    }

    let mut body: Vec<u8> = buf[header_end + 4..].to_vec();
    while body.len() < content_length {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => body.extend_from_slice(&chunk[..n]),
            Err(_) => break,
        }
    }
    body.truncate(content_length);
    if body.len() < content_length {
        let body = json_error(
            "incomplete_body",
            format!(
                "incomplete body: Content-Length {content_length} but only {} bytes arrived",
                body.len()
            ),
        );
        write_and_flush(&mut stream, &http_response(400, "Bad Request", &body));
        return;
    }

    let (status, reason, resp_body) = match (method.as_str(), path.as_str()) {
        ("POST", MCP_HTTP_PATH) => match std::str::from_utf8(&body) {
            Err(_) => (
                400,
                "Bad Request",
                json_error("invalid_utf8", "request body is not valid UTF-8"),
            ),
            Ok(text) => match server.handle_jsonrpc_line(text) {
                Some(reply) => match serde_json::to_string(&reply) {
                    Ok(s) => (200, "OK", s),
                    Err(e) => (
                        500,
                        "Internal Server Error",
                        json_error(
                            "serialize_failed",
                            format!("serializing the JSON-RPC reply failed: {e}"),
                        ),
                    ),
                },
                // A JSON-RPC notification has no id and no reply body.
                None => (202, "Accepted", String::new()),
            },
        },
        ("GET", MCP_HTTP_PATH) => (
            405,
            "Method Not Allowed",
            json_error(
                "method_not_allowed",
                "use POST /mcp with a JSON-RPC request body (one request per POST, one \
                 JSON-RPC response as the body; notifications answer 202 with no body)",
            ),
        ),
        _ => (
            404,
            "Not Found",
            json_error(
                "not_found",
                format!(
                    "no route for {method} {path}; the MCP HTTP surface is POST {MCP_HTTP_PATH} \
                     and GET /health"
                ),
            ),
        ),
    };
    write_and_flush(&mut stream, &http_response(status, reason, &resp_body));
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::sync::atomic::AtomicU64;

    static NEXT_DIR: AtomicU64 = AtomicU64::new(1);

    fn temp_project(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "bb-mcp-http-{tag}-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Raw HTTP/1.1 request helper (no client crate): sends `method path`,
    /// headers, body, and returns (status, body).
    fn http_request(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: &str,
        auth: Option<&str>,
    ) -> (u16, String) {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        if let Some(a) = auth {
            req.push_str(&format!("Authorization: {a}\r\n"));
        }
        req.push_str("\r\n");
        req.push_str(body);
        stream.write_all(req.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let text = String::from_utf8_lossy(&raw).into_owned();
        let (head, body) = text
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("malformed HTTP response: {text:?}"));
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or_else(|| panic!("no status in HTTP response: {head:?}"));
        (status, body.to_string())
    }

    /// Raw request with explicit headers and no body read-back games: used
    /// for the cap tests where the request is refused from its headers.
    fn http_headers_only(addr: SocketAddr, headers: &str) -> (u16, String) {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        stream.write_all(headers.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let text = String::from_utf8_lossy(&raw).into_owned();
        let (head, body) = text
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("malformed HTTP response: {text:?}"));
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap();
        (status, body.to_string())
    }

    /// The HTTP transport serves the exact same JSON-RPC answers as `stdio`
    /// (`handle_jsonrpc_line`), request for request, including notifications
    /// (no id -> no reply) and malformed JSON (a -32700 reply, not silence).
    #[test]
    fn http_and_stdio_answers_are_identical_for_the_same_jsonrpc() {
        let dir = temp_project("parity");
        // A small project file so a tools/call exercises real path handling.
        std::fs::write(
            dir.join("wing.json"),
            r#"{"name":"tiny","components":[{"name":"main_wing","kind":"wing","params":{"kind":"wing","span_m":6.0,"root_chord_m":1.0,"tip_chord_m":1.0,"thickness_ratio":0.12,"span_stations":9,"chord_points":24}}]}"#,
        )
        .unwrap();
        let srv = Arc::new(McpServer::new(dir.clone()).unwrap());
        let http = McpHttpServer::start(
            srv.clone(),
            McpHttpConfig {
                bind: "127.0.0.1:0".to_string(),
                token: None,
            },
        )
        .unwrap();
        let addr = http.local_addr();
        assert!(addr.ip().is_loopback(), "default tests bind loopback");
        assert_eq!(http.url(), format!("http://{addr}/mcp"));

        let requests = [
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#.to_string(),
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#.to_string(),
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"aircraft.list","arguments":{"assembly":"wing.json"}}}"#.to_string(),
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"script.check","arguments":{"kind":"text","source":"pub fn main() { std::fs::read_to_string(\"x\") }"}}}"#.to_string(),
            r#"{"jsonrpc":"2.0","id":5,"method":"no.such.method","params":{}}"#.to_string(),
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"aircraft.list","arguments":{"assembly":"../escape.json"}}}"#.to_string(),
            r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"selection.list","arguments":{"scene":"wing.json"}}}"#.to_string(),
            r#"{"jsonrpc":"2.0","id":8,"method": not json"#.to_string(),
        ];
        for req in &requests {
            let direct = srv
                .handle_jsonrpc_line(req)
                .unwrap_or_else(|| panic!("a request with an id must reply: {req}"));
            let (status, body) = http_request(addr, "POST", "/mcp", req, None);
            assert_eq!(status, 200, "body: {body}");
            let over_http: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(
                over_http, direct,
                "HTTP and stdio must answer the same JSON-RPC for {req}"
            );
        }
        // tools/list still advertises the whole surface over HTTP.
        let (status, body) = http_request(
            addr,
            "POST",
            "/mcp",
            r#"{"jsonrpc":"2.0","id":20,"method":"tools/list"}"#,
            None,
        );
        assert_eq!(status, 200);
        let listed: Value = serde_json::from_str(&body).unwrap();
        let tools = listed["result"]["tools"].as_array().unwrap();
        assert!(tools.len() >= 51, "full tool surface over HTTP: {}", tools.len());
        for expected in ["run.submit", "script.run", "vcs.status", "remote.health"] {
            assert!(
                tools.iter().any(|t| t["name"] == expected),
                "missing tool {expected} over HTTP"
            );
        }

        // A notification (no id) gets 202 with no body over HTTP, and no
        // reply from the dispatcher either.
        let note = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
        assert!(srv.handle_jsonrpc_line(note).is_none());
        let (status, body) = http_request(addr, "POST", "/mcp", note, None);
        assert_eq!(status, 202, "notification status; body: {body}");
        assert!(body.is_empty(), "notification must have no body: {body:?}");

        http.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The auth rule is refused at startup without opening a public socket:
    /// a non-loopback bind needs a token and a token must not be empty.
    #[test]
    fn non_loopback_without_a_token_is_refused_by_name() {
        let public: SocketAddr = "0.0.0.0:7850".parse().unwrap();
        let err = validate_bind(public, None).unwrap_err();
        assert!(err.contains("non-loopback"), "{err}");
        assert!(err.contains("--token-env"), "{err}");
        assert!(err.contains("loopback"), "{err}");
        let v6: SocketAddr = "[::]:7850".parse().unwrap();
        assert!(validate_bind(v6, None).is_err());

        let loopback: SocketAddr = "127.0.0.1:7850".parse().unwrap();
        assert!(validate_bind(loopback, None).is_ok());
        assert!(validate_bind(loopback, Some("token")).is_ok());
        assert!(validate_bind(public, Some("token")).is_ok());

        let blank = validate_bind(loopback, Some("   ")).unwrap_err();
        assert!(blank.contains("empty"), "{blank}");
        assert!(validate_bind(public, Some("")).is_err());
    }

    /// With a token configured, every route except `GET /health` is behind
    /// `Authorization: Bearer <token>`; a wrong or missing token cannot probe
    /// routes, and the right token gets the same JSON-RPC answer as stdio.
    #[test]
    fn a_configured_token_guards_every_route_but_health() {
        let dir = temp_project("auth");
        let srv = Arc::new(McpServer::new(dir.clone()).unwrap());
        let token = "test-token-0f1e2d3c";
        let http = McpHttpServer::start(
            srv.clone(),
            McpHttpConfig {
                bind: "127.0.0.1:0".to_string(),
                token: Some(token.to_string()),
            },
        )
        .unwrap();
        let addr = http.local_addr();
        let req = r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#;

        // Health is open and states the transport.
        let (status, body) = http_request(addr, "GET", "/health", "", None);
        assert_eq!(status, 200, "body: {body}");
        let health: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(health["status"], "ok");
        assert_eq!(health["transport"], "http");
        assert_eq!(health["route"], "/mcp");

        // Missing token: 401 naming the header.
        let (status, body) = http_request(addr, "POST", "/mcp", req, None);
        assert_eq!(status, 401, "body: {body}");
        let e: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(e["code"], "unauthorized");
        assert!(e["error"].as_str().unwrap().contains("Bearer"), "{e}");

        // A non-bearer scheme is treated as no bearer token (same as the
        // remote worker); a wrong bearer token is "invalid bearer token".
        let (status, body) = http_request(addr, "POST", "/mcp", req, Some("Basic dXNlcjpwYXNz"));
        assert_eq!(status, 401, "body: {body}");
        let e: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(e["code"], "unauthorized");
        assert!(e["error"].as_str().unwrap().contains("missing bearer token"), "{e}");
        let wrong = "Bearer wrong-token";
        let (status, body) = http_request(addr, "POST", "/mcp", req, Some(wrong));
        assert_eq!(status, 401, "body: {body}");
        let e: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(e["code"], "unauthorized");
        assert_eq!(e["error"], "invalid bearer token");
        assert!(!body.contains(token), "the token must never be echoed");

        // Unknown routes and a wrong method are behind the token too.
        let (status, _) = http_request(addr, "GET", "/nope", "", None);
        assert_eq!(status, 401, "an unauthenticated unknown route must not probe routes");
        let (status, body) = http_request(addr, "GET", "/nope", "", Some(&format!("Bearer {token}")));
        assert_eq!(status, 404, "body: {body}");
        assert!(body.contains("no route for GET /nope"), "{body}");
        let (status, body) = http_request(addr, "GET", "/mcp", "", Some(&format!("Bearer {token}")));
        assert_eq!(status, 405, "body: {body}");
        assert!(body.contains("POST /mcp"), "{body}");

        // Scheme is case-insensitive; the right token gets the stdio answer.
        let (status, body) = http_request(
            addr,
            "POST",
            "/mcp",
            req,
            Some(&format!("bearer {token}")),
        );
        assert_eq!(status, 200, "body: {body}");
        let over_http: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(over_http, srv.handle_jsonrpc_line(req).unwrap());

        http.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Malformed framing and oversized bodies are refused by name instead of
    /// being parsed as an empty JSON-RPC request.
    #[test]
    fn bad_framing_and_oversized_bodies_refuse_by_name() {
        let dir = temp_project("framing");
        let srv = Arc::new(McpServer::new(dir.clone()).unwrap());
        let http = McpHttpServer::start(
            srv,
            McpHttpConfig {
                bind: "127.0.0.1:0".to_string(),
                token: None,
            },
        )
        .unwrap();
        let addr = http.local_addr();

        // A Content-Length that is not a number is a framing error.
        let (status, body) = http_headers_only(
            addr,
            "POST /mcp HTTP/1.1\r\nHost: x\r\nContent-Length: ten\r\n\r\n",
        );
        assert_eq!(status, 400, "body: {body}");
        let e: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(e["code"], "bad_content_length");
        assert!(e["error"].as_str().unwrap().contains("ten"), "{e}");

        // Declared body past the cap is refused from its headers (413).
        let (status, body) = http_headers_only(
            addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n",
                MAX_HTTP_BODY_BYTES + 1
            ),
        );
        assert_eq!(status, 413, "body: {body}");
        let e: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(e["code"], "payload_too_large");
        assert!(
            e["error"]
                .as_str()
                .unwrap()
                .contains(&MAX_HTTP_BODY_BYTES.to_string()),
            "{e}"
        );

        // A peer that closes before its declared body arrived: 400.
        {
            let mut stream = TcpStream::connect(addr).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            stream
                .write_all(
                    b"POST /mcp HTTP/1.1\r\nHost: x\r\nContent-Length: 20\r\nConnection: close\r\n\r\n{\"a\":",
                )
                .unwrap();
            let _ = stream.shutdown(Shutdown::Write);
            let mut raw = Vec::new();
            stream.read_to_end(&mut raw).unwrap();
            let text = String::from_utf8_lossy(&raw).into_owned();
            assert!(text.starts_with("HTTP/1.1 400"), "{text:?}");
            let body = text.split_once("\r\n\r\n").unwrap().1;
            let e: Value = serde_json::from_str(body).unwrap();
            assert_eq!(e["code"], "incomplete_body");
        }

        // Invalid UTF-8 body: 400 invalid_utf8, not a JSON-RPC parse reply.
        {
            let mut stream = TcpStream::connect(addr).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let bytes = [0xffu8, 0xfe, 0x00];
            let mut req = format!(
                "POST /mcp HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                bytes.len()
            )
            .into_bytes();
            req.extend_from_slice(&bytes);
            stream.write_all(&req).unwrap();
            let mut raw = Vec::new();
            stream.read_to_end(&mut raw).unwrap();
            let text = String::from_utf8_lossy(&raw).into_owned();
            assert!(text.starts_with("HTTP/1.1 400"), "{text:?}");
            let body = text.split_once("\r\n\r\n").unwrap().1;
            let e: Value = serde_json::from_str(body).unwrap();
            assert_eq!(e["code"], "invalid_utf8");
        }

        // An overlong header block is refused with 431.
        {
            let mut stream = TcpStream::connect(addr).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let huge = "X-Pad: ".to_string() + &"a".repeat(MAX_HEADER_BYTES + 16) + "\r\n";
            let _ = stream.write_all(format!("POST /mcp HTTP/1.1\r\n{huge}").as_bytes());
            let mut raw = Vec::new();
            let _ = stream.read_to_end(&mut raw);
            let text = String::from_utf8_lossy(&raw).into_owned();
            assert!(text.starts_with("HTTP/1.1 431"), "{text:?}");
        }

        http.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The token comes from the environment variable only; a missing or
    /// empty variable is refused by name and never echoed.
    #[test]
    fn token_env_reads_the_environment_and_names_a_missing_variable() {
        let var = format!("BB_MCP_HTTP_TEST_TOKEN_{}", std::process::id());
        std::env::remove_var(&var);
        let err = read_token_env(&var).unwrap_err();
        assert!(err.contains(&var), "{err}");
        assert!(err.contains("not set or is empty"), "{err}");

        std::env::set_var(&var, "  secret-from-env  ");
        assert_eq!(read_token_env(&var).unwrap(), "secret-from-env");
        std::env::set_var(&var, "   ");
        let err = read_token_env(&var).unwrap_err();
        assert!(err.contains(&var), "{err}");
        std::env::remove_var(&var);
    }
}
