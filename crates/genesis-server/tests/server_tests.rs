use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::Ordering;

use genesis_server::{spawn_server, ServerConfig, ServerState};

fn http_request(port: u16, req_str: &str) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream.write_all(req_str.as_bytes()).unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    resp
}

#[test]
fn rust_server_health_checkpoints_security_and_generation() {
    let repo_root = Path::new("../..");
    let state = ServerState::new(repo_root).unwrap();

    // Path traversal blocked
    assert!(state.resolve_checkpoint_path("../secrets").is_err());
    assert!(state.resolve_checkpoint_path("/etc/passwd").is_err());

    let (port, stop_flag, handle) = spawn_server(ServerConfig::local(0, repo_root)).unwrap();

    let health = http_request(
        port,
        "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    );
    assert!(health.contains("200 OK"));
    assert!(health.contains("\"backend\":\"rust\""));

    let ckpts = http_request(
        port,
        "GET /api/checkpoints HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    );
    assert!(ckpts.contains("phase3_compositional_baseline/best"));

    let body = r#"{"checkpoint_id":"phase3_compositional_baseline/best","prompt":"the young owl","max_new_tokens":6,"temperature":0.0,"auto_bos":true}"#;
    let gen_req = format!(
        "POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let gen_resp = http_request(port, &gen_req);
    assert!(gen_resp.contains("200 OK"));
    assert!(gen_resp.contains("\"tokens_generated\":6"));

    stop_flag.store(true, Ordering::Relaxed);
    let _ = handle.join();
}
