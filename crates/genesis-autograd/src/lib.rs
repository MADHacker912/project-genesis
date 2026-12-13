//! Reverse-mode automatic differentiation engine for Project Genesis (CPU-first, pure Rust).

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::rc::Rc;

use genesis_core::GenesisError;

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(|c| c.get())
}

pub struct NoGradGuard {
    prev: bool,
}

impl NoGradGuard {
    pub fn new() -> Self {
        let prev = is_grad_enabled();
        GRAD_ENABLED.with(|c| c.set(false));
        Self { prev }
    }
}

impl Default for NoGradGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|c| c.set(self.prev));
    }
}

type BackwardFn = Box<dyn Fn(&[f32])>;

struct TensorInner {
    data: Vec<f32>,
    shape: Vec<usize>,
    grad: Option<Vec<f32>>,
    requires_grad: bool,
    parents: Vec<Tensor>,
    backward_fn: Option<BackwardFn>,
}

#[derive(Clone)]
pub struct Tensor {
    inner: Rc<RefCell<TensorInner>>,
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let b = self.inner.borrow();
        f.debug_struct("Tensor")
            .field("shape", &b.shape)
            .field("requires_grad", &b.requires_grad)
            .finish()
    }
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product::<usize>().max(1)
}

fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, GenesisError> {
    let ndim = a.len().max(b.len());
    let mut out = vec![1; ndim];
    for i in 0..ndim {
        let da = if i < ndim - a.len() {
            1
        } else {
            a[i - (ndim - a.len())]
        };
        let db = if i < ndim - b.len() {
            1
        } else {
            b[i - (ndim - b.len())]
        };
        if da != db && da != 1 && db != 1 {
            return Err(GenesisError::InvalidInput(format!(
                "Cannot broadcast shapes {a:?} and {b:?}"
            )));
        }
        out[i] = da.max(db);
    }
    Ok(out)
}

fn broadcast_index(
    flat_idx: usize,
    out_shape: &[usize],
    in_shape: &[usize],
    in_strides: &[usize],
) -> usize {
    let ndim = out_shape.len();
    let pad = ndim - in_shape.len();
    let mut rem = flat_idx;
    let mut in_flat = 0usize;
    let out_strides = compute_strides(out_shape);
    for (d, &stride) in out_strides.iter().enumerate().take(ndim) {
        let coord = rem / stride;
        rem %= stride;
        if d >= pad {
            let id = d - pad;
            let c = if in_shape[id] == 1 { 0 } else { coord };
            in_flat += c * in_strides[id];
        }
    }
    in_flat
}

fn unbroadcast(grad: &[f32], out_shape: &[usize], target_shape: &[usize]) -> Vec<f32> {
    if out_shape == target_shape {
        return grad.to_vec();
    }
    let t_len = numel(target_shape);
    let mut out = vec![0.0f32; t_len];
    let t_strides = compute_strides(target_shape);
    for (i, &g) in grad.iter().enumerate() {
        let ti = broadcast_index(i, out_shape, target_shape, &t_strides);
        out[ti] += g;
    }
    out
}

impl Tensor {
    pub fn new(
        data: Vec<f32>,
        shape: Vec<usize>,
        requires_grad: bool,
    ) -> Result<Self, GenesisError> {
        let expected = numel(&shape);
        if data.len() != expected {
            return Err(GenesisError::InvalidInput(format!(
                "Data length {} does not match shape {:?} (expected {expected})",
                data.len(),
                shape
            )));
        }
        let rg = requires_grad && is_grad_enabled();
        Ok(Self {
            inner: Rc::new(RefCell::new(TensorInner {
                data,
                shape,
                grad: None,
                requires_grad: rg,
                parents: Vec::new(),
                backward_fn: None,
            })),
        })
    }

    pub fn zeros(shape: Vec<usize>, requires_grad: bool) -> Self {
        let n = numel(&shape);
        Self::new(vec![0.0; n], shape, requires_grad).unwrap()
    }

    pub fn ones(shape: Vec<usize>, requires_grad: bool) -> Self {
        let n = numel(&shape);
        Self::new(vec![1.0; n], shape, requires_grad).unwrap()
    }

    pub fn shape(&self) -> Vec<usize> {
        self.inner.borrow().shape.clone()
    }

    pub fn data(&self) -> Vec<f32> {
        self.inner.borrow().data.clone()
    }

    pub fn grad(&self) -> Option<Vec<f32>> {
        self.inner.borrow().grad.clone()
    }

    pub fn set_grad(&self, new_grad: Vec<f32>) {
        let mut b = self.inner.borrow_mut();
        if b.requires_grad && new_grad.len() == b.data.len() {
            b.grad = Some(new_grad);
        }
    }

    pub fn requires_grad(&self) -> bool {
        self.inner.borrow().requires_grad
    }

    pub fn item(&self) -> Result<f32, GenesisError> {
        let b = self.inner.borrow();
        if b.data.len() != 1 {
            return Err(GenesisError::InvalidInput(
                "item() requires scalar tensor".into(),
            ));
        }
        Ok(b.data[0])
    }

    pub fn zero_grad(&self) {
        self.inner.borrow_mut().grad = None;
    }

    fn accumulate_grad(&self, g: &[f32]) {
        let mut b = self.inner.borrow_mut();
        if !b.requires_grad {
            return;
        }
        match b.grad {
            Some(ref mut existing) => {
                for (e, &v) in existing.iter_mut().zip(g.iter()) {
                    *e += v;
                }
            }
            None => {
                b.grad = Some(g.to_vec());
            }
        }
    }

    fn ptr_id(&self) -> usize {
        Rc::as_ptr(&self.inner) as usize
    }

    pub fn backward(&self) -> Result<(), GenesisError> {
        if !self.requires_grad() {
            return Err(GenesisError::InvalidInput(
                "Called backward() on tensor with requires_grad=false".into(),
            ));
        }
        let mut topo: Vec<Tensor> = Vec::new();
        let mut visited: HashSet<usize> = HashSet::new();
        let mut stack: Vec<(Tensor, bool)> = vec![(self.clone(), false)];

        while let Some((node, expanded)) = stack.pop() {
            let id = node.ptr_id();
            if expanded {
                topo.push(node);
                continue;
            }
            if visited.contains(&id) {
                continue;
            }
            visited.insert(id);
            stack.push((node.clone(), true));
            let parents = node.inner.borrow().parents.clone();
            for p in parents {
                if !visited.contains(&p.ptr_id()) && p.requires_grad() {
                    stack.push((p, false));
                }
            }
        }

        let n = self.inner.borrow().data.len();
        self.inner.borrow_mut().grad = Some(vec![1.0; n]);

        for node in topo.into_iter().rev() {
            let grad_opt = node.inner.borrow().grad.clone();
            if let Some(g) = grad_opt {
                let b = node.inner.borrow();
                if let Some(ref fn_bwd) = b.backward_fn {
                    fn_bwd(&g);
                }
            }
        }
        Ok(())
    }

    pub fn add(&self, other: &Tensor) -> Result<Tensor, GenesisError> {
        let sa = self.shape();
        let sb = other.shape();
        let out_shape = broadcast_shape(&sa, &sb)?;
        let n = numel(&out_shape);
        let da = self.data();
        let db = other.data();
        let sta = compute_strides(&sa);
        let stb = compute_strides(&sb);

        let mut out_data = Vec::with_capacity(n);
        for i in 0..n {
            let ia = broadcast_index(i, &out_shape, &sa, &sta);
            let ib = broadcast_index(i, &out_shape, &sb, &stb);
            out_data.push(da[ia] + db[ib]);
        }

        let rg = (self.requires_grad() || other.requires_grad()) && is_grad_enabled();
        let out = Tensor::new(out_data, out_shape.clone(), rg)?;
        if rg {
            let a = self.clone();
            let b = other.clone();
            let os = out_shape;
            let mut inner = out.inner.borrow_mut();
            inner.parents = vec![self.clone(), other.clone()];
            inner.backward_fn = Some(Box::new(move |g| {
                if a.requires_grad() {
                    a.accumulate_grad(&unbroadcast(g, &os, &sa));
                }
                if b.requires_grad() {
                    b.accumulate_grad(&unbroadcast(g, &os, &sb));
                }
            }));
        }
        Ok(out)
    }

    pub fn sub(&self, other: &Tensor) -> Result<Tensor, GenesisError> {
        let neg_b = other.neg();
        self.add(&neg_b)
    }

    pub fn neg(&self) -> Tensor {
        let data: Vec<f32> = self.inner.borrow().data.iter().map(|&x| -x).collect();
        let rg = self.requires_grad() && is_grad_enabled();
        let out = Tensor::new(data, self.shape(), rg).unwrap();
        if rg {
            let a = self.clone();
            let mut inner = out.inner.borrow_mut();
            inner.parents = vec![self.clone()];
            inner.backward_fn = Some(Box::new(move |g| {
                let ng: Vec<f32> = g.iter().map(|&v| -v).collect();
                a.accumulate_grad(&ng);
            }));
        }
        out
    }

    pub fn mul(&self, other: &Tensor) -> Result<Tensor, GenesisError> {
        let sa = self.shape();
        let sb = other.shape();
        let out_shape = broadcast_shape(&sa, &sb)?;
        let n = numel(&out_shape);
        let da = self.data();
        let db = other.data();
        let sta = compute_strides(&sa);
        let stb = compute_strides(&sb);

        let mut out_data = Vec::with_capacity(n);
        for i in 0..n {
            let ia = broadcast_index(i, &out_shape, &sa, &sta);
            let ib = broadcast_index(i, &out_shape, &sb, &stb);
            out_data.push(da[ia] * db[ib]);
        }

        let rg = (self.requires_grad() || other.requires_grad()) && is_grad_enabled();
        let out = Tensor::new(out_data, out_shape.clone(), rg)?;
        if rg {
            let a = self.clone();
            let b = other.clone();
            let os = out_shape;
            let mut inner = out.inner.borrow_mut();
            inner.parents = vec![self.clone(), other.clone()];
            inner.backward_fn = Some(Box::new(move |g| {
                if a.requires_grad() {
                    let mut ga_full = Vec::with_capacity(n);
                    for (i, &gv) in g.iter().enumerate().take(n) {
                        let ib = broadcast_index(i, &os, &sb, &stb);
                        ga_full.push(gv * db[ib]);
                    }
                    a.accumulate_grad(&unbroadcast(&ga_full, &os, &sa));
                }
                if b.requires_grad() {
                    let mut gb_full = Vec::with_capacity(n);
                    for (i, &gv) in g.iter().enumerate().take(n) {
                        let ia = broadcast_index(i, &os, &sa, &sta);
                        gb_full.push(gv * da[ia]);
                    }
                    b.accumulate_grad(&unbroadcast(&gb_full, &os, &sb));
                }
            }));
        }
        Ok(out)
    }

    pub fn silu(&self) -> Tensor {
        let da = self.data();
        let mut sig = Vec::with_capacity(da.len());
        let mut out_data = Vec::with_capacity(da.len());
        for &x in &da {
            let s = if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                let ex = x.exp();
                ex / (1.0 + ex)
            };
            sig.push(s);
            out_data.push(x * s);
        }
        let rg = self.requires_grad() && is_grad_enabled();
        let out = Tensor::new(out_data, self.shape(), rg).unwrap();
        if rg {
            let a = self.clone();
            let mut inner = out.inner.borrow_mut();
            inner.parents = vec![self.clone()];
            inner.backward_fn = Some(Box::new(move |g| {
                let ga: Vec<f32> = g
                    .iter()
                    .enumerate()
                    .map(|(i, &gv)| gv * (sig[i] * (1.0 + da[i] * (1.0 - sig[i]))))
                    .collect();
                a.accumulate_grad(&ga);
            }));
        }
        out
    }

    pub fn rsqrt(&self) -> Tensor {
        let da = self.data();
        let out_data: Vec<f32> = da.iter().map(|&x| 1.0 / x.sqrt()).collect();
        let rg = self.requires_grad() && is_grad_enabled();
        let out = Tensor::new(out_data.clone(), self.shape(), rg).unwrap();
        if rg {
            let a = self.clone();
            let mut inner = out.inner.borrow_mut();
            inner.parents = vec![self.clone()];
            inner.backward_fn = Some(Box::new(move |g| {
                let ga: Vec<f32> = g
                    .iter()
                    .enumerate()
                    .map(|(i, &gv)| gv * (-0.5 * out_data[i].powi(3)))
                    .collect();
                a.accumulate_grad(&ga);
            }));
        }
        out
    }

    pub fn matmul(&self, other: &Tensor) -> Result<Tensor, GenesisError> {
        let sa = self.shape();
        let sb = other.shape();
        if sa.len() < 2 || sb.len() < 2 {
            return Err(GenesisError::InvalidInput(
                "matmul requires >= 2D tensors".into(),
            ));
        }
        let m = sa[sa.len() - 2];
        let k = sa[sa.len() - 1];
        let k2 = sb[sb.len() - 2];
        let n = sb[sb.len() - 1];
        if k != k2 {
            return Err(GenesisError::InvalidInput(format!(
                "matmul inner dim mismatch: {k} vs {k2}"
            )));
        }
        let batch_a = &sa[..sa.len() - 2];
        let batch_b = &sb[..sb.len() - 2];
        if batch_a != batch_b {
            return Err(GenesisError::InvalidInput(format!(
                "matmul batch dims must match: {batch_a:?} vs {batch_b:?}"
            )));
        }
        let batch_cnt: usize = batch_a.iter().product::<usize>().max(1);
        let mut out_shape = batch_a.to_vec();
        out_shape.push(m);
        out_shape.push(n);

        let da = self.data();
        let db = other.data();
        let mut out_data = vec![0.0f32; batch_cnt * m * n];
        for b in 0..batch_cnt {
            let a_off = b * m * k;
            let b_off = b * k * n;
            let o_off = b * m * n;
            for i in 0..m {
                for p in 0..k {
                    let a_val = da[a_off + i * k + p];
                    for j in 0..n {
                        out_data[o_off + i * n + j] += a_val * db[b_off + p * n + j];
                    }
                }
            }
        }

        let rg = (self.requires_grad() || other.requires_grad()) && is_grad_enabled();
        let out = Tensor::new(out_data, out_shape, rg)?;
        if rg {
            let a = self.clone();
            let b_t = other.clone();
            let mut inner = out.inner.borrow_mut();
            inner.parents = vec![self.clone(), other.clone()];
            inner.backward_fn = Some(Box::new(move |g| {
                if a.requires_grad() {
                    let mut ga = vec![0.0f32; batch_cnt * m * k];
                    for b in 0..batch_cnt {
                        for i in 0..m {
                            for p in 0..k {
                                let mut s = 0.0f32;
                                for j in 0..n {
                                    s += g[b * m * n + i * n + j] * db[b * k * n + p * n + j];
                                }
                                ga[b * m * k + i * k + p] = s;
                            }
                        }
                    }
                    a.accumulate_grad(&ga);
                }
                if b_t.requires_grad() {
                    let mut gb = vec![0.0f32; batch_cnt * k * n];
                    for b in 0..batch_cnt {
                        for p in 0..k {
                            for j in 0..n {
                                let mut s = 0.0f32;
                                for i in 0..m {
                                    s += da[b * m * k + i * k + p] * g[b * m * n + i * n + j];
                                }
                                gb[b * k * n + p * n + j] = s;
                            }
                        }
                    }
                    b_t.accumulate_grad(&gb);
                }
            }));
        }
        Ok(out)
    }

    pub fn sum_all(&self) -> Tensor {
        let s: f32 = self.inner.borrow().data.iter().sum();
        let rg = self.requires_grad() && is_grad_enabled();
        let out = Tensor::new(vec![s], vec![1], rg).unwrap();
        if rg {
            let a = self.clone();
            let len = self.inner.borrow().data.len();
            let mut inner = out.inner.borrow_mut();
            inner.parents = vec![self.clone()];
            inner.backward_fn = Some(Box::new(move |g| {
                a.accumulate_grad(&vec![g[0]; len]);
            }));
        }
        out
    }

    pub fn softmax_last_dim(&self) -> Result<Tensor, GenesisError> {
        let shape = self.shape();
        if shape.is_empty() {
            return Err(GenesisError::InvalidInput("softmax requires >= 1D".into()));
        }
        let cols = *shape.last().unwrap();
        let rows = numel(&shape) / cols;
        let da = self.data();
        let mut out_data = vec![0.0f32; da.len()];

        for r in 0..rows {
            let row = &da[r * cols..(r + 1) * cols];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for c in 0..cols {
                let e = (row[c] - max_v).exp();
                out_data[r * cols + c] = e;
                sum += e;
            }
            for c in 0..cols {
                out_data[r * cols + c] /= sum;
            }
        }

        let rg = self.requires_grad() && is_grad_enabled();
        let out = Tensor::new(out_data.clone(), shape, rg)?;
        if rg {
            let a = self.clone();
            let mut inner = out.inner.borrow_mut();
            inner.parents = vec![self.clone()];
            inner.backward_fn = Some(Box::new(move |g| {
                let mut ga = vec![0.0f32; out_data.len()];
                for r in 0..rows {
                    let mut dot = 0.0f32;
                    for c in 0..cols {
                        dot += g[r * cols + c] * out_data[r * cols + c];
                    }
                    for c in 0..cols {
                        let p = out_data[r * cols + c];
                        ga[r * cols + c] = p * (g[r * cols + c] - dot);
                    }
                }
                a.accumulate_grad(&ga);
            }));
        }
        Ok(out)
    }
}

pub fn cross_entropy(
    logits: &Tensor,
    targets: &[i64],
    ignore_index: i64,
) -> Result<Tensor, GenesisError> {
    let shape = logits.shape();
    if shape.len() != 2 {
        return Err(GenesisError::InvalidInput(
            "cross_entropy expects 2D [N, V] logits".into(),
        ));
    }
    let n = shape[0];
    let v = shape[1];
    if targets.len() != n {
        return Err(GenesisError::InvalidInput("targets length mismatch".into()));
    }
    let da = logits.data();
    let mut probs = vec![0.0f32; n * v];
    let mut loss_sum = 0.0f32;
    let mut valid_cnt = 0usize;

    for i in 0..n {
        let t = targets[i];
        if t == ignore_index {
            continue;
        }
        if t < 0 || (t as usize) >= v {
            return Err(GenesisError::InvalidInput(format!(
                "Target {t} out of range [0, {v})"
            )));
        }
        valid_cnt += 1;
        let row = &da[i * v..(i + 1) * v];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for j in 0..v {
            let e = (row[j] - max_v).exp();
            probs[i * v + j] = e;
            sum += e;
        }
        for j in 0..v {
            probs[i * v + j] /= sum;
        }
        loss_sum -= (probs[i * v + t as usize].max(1e-12)).ln();
    }

    let mean_loss = if valid_cnt > 0 {
        loss_sum / valid_cnt as f32
    } else {
        0.0
    };

    let rg = logits.requires_grad() && is_grad_enabled() && valid_cnt > 0;
    let out = Tensor::new(vec![mean_loss], vec![1], rg)?;
    if rg {
        let a = logits.clone();
        let targs = targets.to_vec();
        let mut inner = out.inner.borrow_mut();
        inner.parents = vec![logits.clone()];
        inner.backward_fn = Some(Box::new(move |g| {
            let scale = g[0] / valid_cnt as f32;
            let mut ga = vec![0.0f32; n * v];
            for i in 0..n {
                let t = targs[i];
                if t == ignore_index {
                    continue;
                }
                for j in 0..v {
                    let target_ind = if j == t as usize { 1.0 } else { 0.0 };
                    ga[i * v + j] = (probs[i * v + j] - target_ind) * scale;
                }
            }
            a.accumulate_grad(&ga);
        }));
    }
    Ok(out)
}

impl Tensor {
    pub fn set_data(&self, new_data: Vec<f32>) -> Result<(), GenesisError> {
        let mut b = self.inner.borrow_mut();
        if new_data.len() != b.data.len() {
            return Err(GenesisError::InvalidInput(
                "set_data length mismatch".into(),
            ));
        }
        b.data = new_data;
        Ok(())
    }

    pub fn scale(&self, s: f32) -> Tensor {
        let data: Vec<f32> = self.inner.borrow().data.iter().map(|&x| x * s).collect();
        let rg = self.requires_grad() && is_grad_enabled();
        let out = Tensor::new(data, self.shape(), rg).unwrap();
        if rg {
            let a = self.clone();
            let mut inner = out.inner.borrow_mut();
            inner.parents = vec![self.clone()];
            inner.backward_fn = Some(Box::new(move |g| {
                let ga: Vec<f32> = g.iter().map(|&v| v * s).collect();
                a.accumulate_grad(&ga);
            }));
        }
        out
    }

    pub fn add_scalar(&self, s: f32) -> Tensor {
        let data: Vec<f32> = self.inner.borrow().data.iter().map(|&x| x + s).collect();
        let rg = self.requires_grad() && is_grad_enabled();
        let out = Tensor::new(data, self.shape(), rg).unwrap();
        if rg {
            let a = self.clone();
            let mut inner = out.inner.borrow_mut();
            inner.parents = vec![self.clone()];
            inner.backward_fn = Some(Box::new(move |g| {
                a.accumulate_grad(g);
            }));
        }
        out
    }

    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Tensor, GenesisError> {
        let orig_shape = self.shape();
        if numel(&orig_shape) != numel(&new_shape) {
            return Err(GenesisError::InvalidInput(format!(
                "Cannot reshape {:?} to {:?}",
                orig_shape, new_shape
            )));
        }
        let rg = self.requires_grad() && is_grad_enabled();
        let out = Tensor::new(self.data(), new_shape, rg)?;
        if rg {
            let a = self.clone();
            let mut inner = out.inner.borrow_mut();
            inner.parents = vec![self.clone()];
            inner.backward_fn = Some(Box::new(move |g| {
                a.accumulate_grad(g);
            }));
        }
        Ok(out)
    }

    pub fn swapaxes(&self, axis1: usize, axis2: usize) -> Result<Tensor, GenesisError> {
        let shape = self.shape();
        let ndim = shape.len();
        if axis1 >= ndim || axis2 >= ndim {
            return Err(GenesisError::InvalidInput("swapaxes out of range".into()));
        }
        if axis1 == axis2 {
            return Ok(self.clone());
        }
        let mut out_shape = shape.clone();
        out_shape.swap(axis1, axis2);

        let in_strides = compute_strides(&shape);
        let out_strides = compute_strides(&out_shape);
        let n = numel(&shape);
        let da = self.data();
        let mut out_data = vec![0.0f32; n];

        for (out_flat, out_slot) in out_data.iter_mut().enumerate() {
            let mut rem = out_flat;
            let mut in_flat = 0usize;
            for (d, &stride) in out_strides.iter().enumerate().take(ndim) {
                let coord = rem / stride;
                rem %= stride;
                let src_d = if d == axis1 {
                    axis2
                } else if d == axis2 {
                    axis1
                } else {
                    d
                };
                in_flat += coord * in_strides[src_d];
            }
            *out_slot = da[in_flat];
        }

        let rg = self.requires_grad() && is_grad_enabled();
        let out = Tensor::new(out_data, out_shape.clone(), rg)?;
        if rg {
            let a = self.clone();
            let mut inner = out.inner.borrow_mut();
            inner.parents = vec![self.clone()];
            inner.backward_fn = Some(Box::new(move |g| {
                let mut ga = vec![0.0f32; n];
                for (in_flat, ga_slot) in ga.iter_mut().enumerate() {
                    let mut rem = in_flat;
                    let mut out_flat = 0usize;
                    for (d, &stride) in in_strides.iter().enumerate().take(ndim) {
                        let coord = rem / stride;
                        rem %= stride;
                        let dst_d = if d == axis1 {
                            axis2
                        } else if d == axis2 {
                            axis1
                        } else {
                            d
                        };
                        out_flat += coord * out_strides[dst_d];
                    }
                    *ga_slot = g[out_flat];
                }
                a.accumulate_grad(&ga);
            }));
        }
        Ok(out)
    }

    pub fn mean_last_dim(&self) -> Result<Tensor, GenesisError> {
        let shape = self.shape();
        if shape.is_empty() {
            return Err(GenesisError::InvalidInput(
                "mean_last_dim requires >= 1D".into(),
            ));
        }
        let cols = *shape.last().unwrap();
        let rows = numel(&shape) / cols;
        let da = self.data();
        let mut out_data = vec![0.0f32; rows];
        for r in 0..rows {
            out_data[r] = da[r * cols..(r + 1) * cols].iter().sum::<f32>() / cols as f32;
        }
        let mut out_shape = shape;
        *out_shape.last_mut().unwrap() = 1;

        let rg = self.requires_grad() && is_grad_enabled();
        let out = Tensor::new(out_data, out_shape, rg)?;
        if rg {
            let a = self.clone();
            let inv = 1.0 / cols as f32;
            let mut inner = out.inner.borrow_mut();
            inner.parents = vec![self.clone()];
            inner.backward_fn = Some(Box::new(move |g| {
                let mut ga = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    let gv = g[r] * inv;
                    for c in 0..cols {
                        ga[r * cols + c] = gv;
                    }
                }
                a.accumulate_grad(&ga);
            }));
        }
        Ok(out)
    }

    pub fn masked_fill(&self, mask: &[bool], value: f32) -> Result<Tensor, GenesisError> {
        let da = self.data();
        if mask.len() != da.len() {
            return Err(GenesisError::InvalidInput(
                "masked_fill mask length mismatch".into(),
            ));
        }
        let out_data: Vec<f32> = da
            .iter()
            .zip(mask.iter())
            .map(|(&x, &m)| if m { value } else { x })
            .collect();
        let rg = self.requires_grad() && is_grad_enabled();
        let out = Tensor::new(out_data, self.shape(), rg)?;
        if rg {
            let a = self.clone();
            let mask_vec = mask.to_vec();
            let mut inner = out.inner.borrow_mut();
            inner.parents = vec![self.clone()];
            inner.backward_fn = Some(Box::new(move |g| {
                let ga: Vec<f32> = g
                    .iter()
                    .zip(mask_vec.iter())
                    .map(|(&gv, &m)| if m { 0.0 } else { gv })
                    .collect();
                a.accumulate_grad(&ga);
            }));
        }
        Ok(out)
    }
}

pub fn embedding_lookup(weight: &Tensor, indices: &[usize]) -> Result<Tensor, GenesisError> {
    let w_shape = weight.shape();
    if w_shape.len() != 2 {
        return Err(GenesisError::InvalidInput(
            "embedding_lookup expects 2D weight [V, D]".into(),
        ));
    }
    let v = w_shape[0];
    let d = w_shape[1];
    let dw = weight.data();
    let mut out_data = vec![0.0f32; indices.len() * d];
    for (t, &idx) in indices.iter().enumerate() {
        if idx >= v {
            return Err(GenesisError::InvalidInput(format!(
                "Token id {idx} >= vocab_size {v}"
            )));
        }
        out_data[t * d..(t + 1) * d].copy_from_slice(&dw[idx * d..(idx + 1) * d]);
    }
    let rg = weight.requires_grad() && is_grad_enabled();
    let out = Tensor::new(out_data, vec![indices.len(), d], rg)?;
    if rg {
        let w = weight.clone();
        let idxs = indices.to_vec();
        let mut inner = out.inner.borrow_mut();
        inner.parents = vec![weight.clone()];
        inner.backward_fn = Some(Box::new(move |g| {
            let mut gw = vec![0.0f32; v * d];
            for (t, &idx) in idxs.iter().enumerate() {
                for j in 0..d {
                    gw[idx * d + j] += g[t * d + j];
                }
            }
            w.accumulate_grad(&gw);
        }));
    }
    Ok(out)
}

/// Apply RoPE to `[B, H, T, D_head]` tensor using `[T, D_head/2]` cos/sin tables.
pub fn apply_rope(x: &Tensor, cos: &[f32], sin: &[f32]) -> Result<Tensor, GenesisError> {
    let shape = x.shape();
    if shape.len() != 4 {
        return Err(GenesisError::InvalidInput(
            "apply_rope expects 4D [B, H, T, D]".into(),
        ));
    }
    let (bsz, n_heads, t_len, d_head) = (shape[0], shape[1], shape[2], shape[3]);
    let half = d_head / 2;
    if cos.len() != t_len * half || sin.len() != t_len * half {
        return Err(GenesisError::InvalidInput(
            "RoPE cos/sin table size mismatch".into(),
        ));
    }
    let da = x.data();
    let mut out_data = da.clone();
    for b in 0..bsz {
        for h in 0..n_heads {
            for t in 0..t_len {
                let base = ((b * n_heads + h) * t_len + t) * d_head;
                for i in 0..half {
                    let c = cos[t * half + i];
                    let s = sin[t * half + i];
                    let x0 = da[base + i];
                    let x1 = da[base + i + half];
                    out_data[base + i] = x0 * c - x1 * s;
                    out_data[base + i + half] = x0 * s + x1 * c;
                }
            }
        }
    }
    let rg = x.requires_grad() && is_grad_enabled();
    let out = Tensor::new(out_data, shape, rg)?;
    if rg {
        let a = x.clone();
        let cos_v = cos.to_vec();
        let sin_v = sin.to_vec();
        let mut inner = out.inner.borrow_mut();
        inner.parents = vec![x.clone()];
        inner.backward_fn = Some(Box::new(move |g| {
            let mut ga = vec![0.0f32; g.len()];
            for b in 0..bsz {
                for h in 0..n_heads {
                    for t in 0..t_len {
                        let base = ((b * n_heads + h) * t_len + t) * d_head;
                        for i in 0..half {
                            let c = cos_v[t * half + i];
                            let s = sin_v[t * half + i];
                            let g0 = g[base + i];
                            let g1 = g[base + i + half];
                            ga[base + i] = g0 * c + g1 * s;
                            ga[base + i + half] = -g0 * s + g1 * c;
                        }
                    }
                }
            }
            a.accumulate_grad(&ga);
        }));
    }
    Ok(out)
}
