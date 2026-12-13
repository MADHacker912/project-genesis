# Project Genesis — Build and Run Guide (Rust Primary Runtime)

## 1. Prerequisites
- Stable Rust toolchain (`cargo`, `rustc`)
- CPU-only compatible (Intel Core i3-2310M / AVX1+, no AVX2/FMA/CUDA required)

## 2. Build
```bash
# Debug build
cargo build --workspace

# Release build (3.0M binary)
cargo build --release -p genesis-cli
```

## 3. Run CLI
```bash
./target/release/genesis --help
./target/release/genesis library add <file>
./target/release/genesis library list
./target/release/genesis library search "<query>"
```

## 4. Run Tests
```bash
cargo fmt --all -- --check
cargo clippy --workspace -- -D warnings
cargo test --workspace
```

## 5. Historical Python Reference Tests (Optional)
```bash
.venv/bin/pytest -q
```
