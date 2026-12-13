# Project Genesis — Rust Reverse-Mode Autograd (`R4.1`)

**Status:** Implemented & Verified (`crates/genesis-autograd/src/lib.rs`)

---

## 1. Implemented Capabilities

- `Tensor` (`f32` contiguous `Vec<f32>` + `Vec<usize>` shape) with iterative post-order `backward()` DAG traversal and gradient accumulation.
- `NoGradGuard` thread-local `is_grad_enabled()` scope.
- Broadcasting `add`, `sub`, `mul`, `neg` with `unbroadcast` gradient reduction.
- Batched/2D `matmul`, `silu`, `rsqrt`, `sum_all`, `softmax_last_dim`, and `cross_entropy(..., ignore_index)`.
- Verified against finite-difference numerical gradients in `crates/genesis-autograd/tests/autograd_tests.rs`.
