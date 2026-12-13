//! Local-first Rust HTTP server, SSE telemetry, and Genesis Chat Lab backend.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread;

use genesis_core::GenesisError;
use genesis_generation::{generate_text, GenerationConfig};
use genesis_model::DecoderOnlyTransformer;
use genesis_tokenizer::ByteLevelBPETokenizer;
use serde::{Deserialize, Serialize};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

pub const MAX_BODY_BYTES: usize = 65_536;
pub const MAX_SSE_HISTORY: usize = 256;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub repo_root: PathBuf,
}

impl ServerConfig {
    pub fn local(port: u16, repo_root: impl Into<PathBuf>) -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port,
            repo_root: repo_root.into(),
        }
    }
}

pub struct CachedCheckpoint {
    pub model: DecoderOnlyTransformer,
    pub tokenizer: ByteLevelBPETokenizer,
}

pub struct TelemetryHub {
    history: VecDeque<String>,
    clients: Vec<Sender<String>>,
}

impl TelemetryHub {
    pub fn new() -> Self {
        Self {
            history: VecDeque::with_capacity(MAX_SSE_HISTORY),
            clients: Vec::new(),
        }
    }

    pub fn publish(&mut self, event_json: String) {
        if self.history.len() >= MAX_SSE_HISTORY {
            self.history.pop_front();
        }
        self.history.push_back(event_json.clone());
        self.clients
            .retain(|tx| tx.send(event_json.clone()).is_ok());
    }

    pub fn subscribe(&mut self) -> (Vec<String>, mpsc::Receiver<String>) {
        let (tx, rx) = mpsc::channel();
        self.clients.push(tx);
        (self.history.iter().cloned().collect(), rx)
    }

    pub fn client_count(&self) -> usize {
        self.clients.len()
    }
}

impl Default for TelemetryHub {
    fn default() -> Self {
        Self::new()
    }
}

pub struct ServerState {
    pub repo_root: PathBuf,
    pub checkpoints_dir: PathBuf,
    pub experiments_dir: PathBuf,
    pub dashboard_dir: PathBuf,
    pub cache: Mutex<HashMap<String, Arc<CachedCheckpoint>>>,
    pub gen_exec_lock: Mutex<()>,
    pub telemetry: Mutex<TelemetryHub>,
}

impl ServerState {
    pub fn new(repo_root: &Path) -> Result<Self, GenesisError> {
        let root = fs::canonicalize(repo_root)
            .map_err(|e| GenesisError::Storage(format!("Invalid repo_root: {e}")))?;
        Ok(Self {
            checkpoints_dir: root.join("checkpoints"),
            experiments_dir: root.join("experiments"),
            dashboard_dir: root.join("dashboard"),
            repo_root: root,
            cache: Mutex::new(HashMap::new()),
            gen_exec_lock: Mutex::new(()),
            telemetry: Mutex::new(TelemetryHub::new()),
        })
    }

    pub fn resolve_checkpoint_path(&self, ckpt_id: &str) -> Result<PathBuf, GenesisError> {
        let trimmed = ckpt_id.trim();
        if trimmed.is_empty() || trimmed.contains("..") || trimmed.starts_with('/') {
            return Err(GenesisError::SecurityViolation(format!(
                "Invalid checkpoint_id: {ckpt_id:?}"
            )));
        }
        let candidate = self.checkpoints_dir.join(trimmed);
        let resolved = fs::canonicalize(&candidate)
            .map_err(|_| GenesisError::NotFound(format!("Checkpoint not found: {ckpt_id}")))?;
        let base = fs::canonicalize(&self.checkpoints_dir)
            .map_err(|_| GenesisError::NotFound("Checkpoints directory missing".into()))?;
        if !resolved.starts_with(&base) {
            return Err(GenesisError::SecurityViolation(
                "Checkpoint path escapes checkpoints directory".into(),
            ));
        }
        Ok(resolved)
    }

    pub fn get_or_load_checkpoint(
        &self,
        ckpt_id: &str,
    ) -> Result<(Arc<CachedCheckpoint>, bool), GenesisError> {
        {
            let guard = self.cache.lock().unwrap();
            if let Some(entry) = guard.get(ckpt_id) {
                return Ok((Arc::clone(entry), true));
            }
        }
        let dir = self.resolve_checkpoint_path(ckpt_id)?;
        let model = DecoderOnlyTransformer::load_checkpoint(&dir)?;
        let tokenizer = ByteLevelBPETokenizer::from_json_file(&dir.join("tokenizer.json"))?;
        let entry = Arc::new(CachedCheckpoint { model, tokenizer });
        let mut guard = self.cache.lock().unwrap();
        guard.insert(ckpt_id.to_string(), Arc::clone(&entry));
        Ok((entry, false))
    }

    pub fn list_checkpoints(&self) -> Vec<serde_json::Value> {
        let mut out = Vec::new();
        if !self.checkpoints_dir.exists() {
            return out;
        }
        if let Ok(entries) = fs::read_dir(&self.checkpoints_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                let name = entry.file_name().to_string_lossy().to_string();
                let best = path.join("best");
                if best.join("config.json").exists() && best.join("weights.npz").exists() {
                    out.push(serde_json::json!({
                        "checkpoint_id": format!("{name}/best"),
                        "is_best_val": true,
                    }));
                } else if path.join("config.json").exists() && path.join("weights.npz").exists() {
                    out.push(serde_json::json!({
                        "checkpoint_id": name,
                        "is_best_val": false,
                    }));
                }
            }
        }
        out
    }
}

#[derive(Debug, Deserialize)]
struct GenerateRequest {
    checkpoint_id: String,
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_new_tokens: usize,
    #[serde(default = "default_temp")]
    temperature: f32,
    #[serde(default)]
    top_k: usize,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default = "default_true")]
    stop_on_eos: bool,
    #[serde(default)]
    auto_bos: bool,
    #[serde(default = "default_true")]
    show_token_probs: bool,
}

fn default_max_tokens() -> usize {
    36
}
fn default_temp() -> f32 {
    0.7
}
fn default_seed() -> u64 {
    42
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    error: String,
}

fn json_response(status: u16, body: &impl Serialize) -> Response<std::io::Cursor<Vec<u8>>> {
    let bytes = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let mut resp = Response::from_data(bytes).with_status_code(StatusCode(status));
    if let Ok(h) = Header::from_bytes("Content-Type", "application/json") {
        resp.add_header(h);
    }
    resp
}

pub fn handle_request(state: &Arc<ServerState>, mut req: Request) {
    let method = req.method().clone();
    let url = req.url().split('?').next().unwrap_or("/").to_string();

    if method == Method::Get && url == "/api/health" {
        let _ = req.respond(json_response(
            200,
            &serde_json::json!({"status": "ok", "backend": "rust", "active_run_id": null}),
        ));
        return;
    }

    if method == Method::Get && url == "/api/checkpoints" {
        let list = state.list_checkpoints();
        let _ = req.respond(json_response(
            200,
            &serde_json::json!({"checkpoints": list}),
        ));
        return;
    }

    if method == Method::Get && url == "/api/experiments" {
        let reg_path = state.experiments_dir.join("runs").join("registry.json");
        let val: serde_json::Value = fs::read_to_string(reg_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| serde_json::json!({"experiments": []}));
        let _ = req.respond(json_response(200, &val));
        return;
    }

    if method == Method::Get && url == "/api/runs" {
        let _ = req.respond(json_response(200, &serde_json::json!({"runs": []})));
        return;
    }

    if method == Method::Post && url == "/api/generate" {
        let mut body = Vec::new();
        let mut reader = req.as_reader().take((MAX_BODY_BYTES + 1) as u64);
        if reader.read_to_end(&mut body).is_err() || body.len() > MAX_BODY_BYTES {
            let _ = req.respond(json_response(
                413,
                &ErrorBody {
                    error: "Request body too large".into(),
                },
            ));
            return;
        }
        let parsed: GenerateRequest = match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                let _ = req.respond(json_response(
                    400,
                    &ErrorBody {
                        error: format!("Invalid JSON: {e}"),
                    },
                ));
                return;
            }
        };
        if parsed.prompt.trim().is_empty() || parsed.prompt.len() > 8192 {
            let _ = req.respond(json_response(
                400,
                &ErrorBody {
                    error: "Prompt must be non-empty and <= 8192 chars".into(),
                },
            ));
            return;
        }
        let Ok(_lock) = state.gen_exec_lock.try_lock() else {
            let _ = req.respond(json_response(
                429,
                &ErrorBody {
                    error: "Generation already in progress".into(),
                },
            ));
            return;
        };

        let (cached, cache_hit) = match state.get_or_load_checkpoint(&parsed.checkpoint_id) {
            Ok(v) => v,
            Err(GenesisError::SecurityViolation(m)) => {
                let _ = req.respond(json_response(403, &ErrorBody { error: m }));
                return;
            }
            Err(e) => {
                let _ = req.respond(json_response(
                    404,
                    &ErrorBody {
                        error: e.to_string(),
                    },
                ));
                return;
            }
        };

        let effective_prompt = if parsed.auto_bos && !parsed.prompt.starts_with("<|bos|>") {
            format!("<|bos|>{}", parsed.prompt)
        } else {
            parsed.prompt.clone()
        };

        let gen_cfg = GenerationConfig {
            max_new_tokens: parsed.max_new_tokens.clamp(1, 96),
            temperature: parsed.temperature.clamp(0.0, 2.5),
            top_k: parsed.top_k.min(cached.tokenizer.vocab_size()),
            stop_on_eos: parsed.stop_on_eos,
            seed: parsed.seed,
            top_candidates: 5,
        };

        match generate_text(
            &cached.model,
            &cached.tokenizer,
            &effective_prompt,
            &gen_cfg,
        ) {
            Ok(res) => {
                let payload = serde_json::json!({
                    "checkpoint_id": parsed.checkpoint_id,
                    "raw_prompt": parsed.prompt,
                    "effective_prompt": effective_prompt,
                    "generated_text": res.generated_text,
                    "tokens_generated": res.tokens_generated,
                    "elapsed_ms": res.elapsed_ms,
                    "tokens_per_sec": res.tokens_per_sec,
                    "stop_reason": res.stop_reason,
                    "cache_hit": cache_hit,
                    "model_parameter_count": cached.model.parameter_count(),
                    "steps": if parsed.show_token_probs { serde_json::to_value(&res.steps).unwrap() } else { serde_json::json!([]) },
                });
                if let Ok(mut hub) = state.telemetry.lock() {
                    hub.publish(
                        serde_json::json!({
                            "type": "generation",
                            "tokens_generated": res.tokens_generated,
                            "tokens_per_sec": res.tokens_per_sec,
                            "elapsed_ms": res.elapsed_ms,
                        })
                        .to_string(),
                    );
                }
                let _ = req.respond(json_response(200, &payload));
            }
            Err(e) => {
                let _ = req.respond(json_response(
                    500,
                    &ErrorBody {
                        error: e.to_string(),
                    },
                ));
            }
        }
        return;
    }

    // Static dashboard files
    if method == Method::Get {
        let rel = match url.as_str() {
            "/" | "/index.html" => Some(("index.html", "text/html; charset=utf-8")),
            "/styles.css" => Some(("styles.css", "text/css; charset=utf-8")),
            "/app.js" => Some(("app.js", "application/javascript; charset=utf-8")),
            _ => None,
        };
        if let Some((fname, ctype)) = rel {
            if let Ok(bytes) = fs::read(state.dashboard_dir.join(fname)) {
                let mut resp = Response::from_data(bytes);
                if let Ok(h) = Header::from_bytes("Content-Type", ctype) {
                    resp.add_header(h);
                }
                let _ = req.respond(resp);
                return;
            }
        }
    }

    let _ = req.respond(json_response(
        404,
        &ErrorBody {
            error: "Not found".into(),
        },
    ));
}

pub fn spawn_server(
    cfg: ServerConfig,
) -> Result<(u16, Arc<AtomicBool>, thread::JoinHandle<()>), GenesisError> {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let server = Server::http(&addr)
        .map_err(|e| GenesisError::Storage(format!("Failed to bind {addr}: {e}")))?;
    let bound_port = server
        .server_addr()
        .to_ip()
        .map(|a| a.port())
        .unwrap_or(cfg.port);
    let state = Arc::new(ServerState::new(&cfg.repo_root)?);
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop_flag);

    let handle = thread::spawn(move || {
        while !stop_clone.load(Ordering::Relaxed) {
            if let Ok(Some(req)) = server.recv_timeout(std::time::Duration::from_millis(100)) {
                let st = Arc::clone(&state);
                thread::spawn(move || handle_request(&st, req));
            }
        }
    });

    Ok((bound_port, stop_flag, handle))
}
