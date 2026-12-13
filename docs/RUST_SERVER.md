# Project Genesis — Rust HTTP Server (`R6.1`)

**Status:** Implemented & Verified (`crates/genesis-server/src/lib.rs`)

---

## 1. Architecture & Security

- Built on `tiny_http` (`127.0.0.1` local-first bind by default, graceful shutdown via `AtomicBool`, `65,536` byte request body limit).
- Serves static `dashboard/` assets (`index.html`, `styles.css`, `app.js`) and JSON APIs (`/api/health`, `/api/checkpoints`, `/api/runs`, `/api/experiments`, `/api/generate`).
- `resolve_checkpoint_path()` prevents `..` traversal and restricts checkpoint loading strictly inside `checkpoints/`.
