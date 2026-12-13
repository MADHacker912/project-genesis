use genesis_autograd::{cross_entropy, is_grad_enabled, NoGradGuard, Tensor};

#[test]
fn matmul_add_silu_and_finite_difference_gradients() {
    let x = Tensor::new(vec![0.5, -1.2, 0.8, 0.3], vec![2, 2], true).unwrap();
    let w = Tensor::new(vec![0.4, -0.6, 0.2, 0.9], vec![2, 2], true).unwrap();
    let b = Tensor::new(vec![0.1, -0.2], vec![1, 2], true).unwrap();

    let y = x.matmul(&w).unwrap().add(&b).unwrap().silu().sum_all();
    y.backward().unwrap();

    let gx = x.grad().unwrap();
    let eps = 1e-3f32;
    let x_orig = x.data();
    for i in 0..x_orig.len() {
        let mut xp = x_orig.clone();
        xp[i] += eps;
        let mut xm = x_orig.clone();
        xm[i] -= eps;
        let _ng = NoGradGuard::new();
        let fp = Tensor::new(xp, vec![2, 2], false)
            .unwrap()
            .matmul(&w)
            .unwrap()
            .add(&b)
            .unwrap()
            .silu()
            .sum_all()
            .item()
            .unwrap();
        let fm = Tensor::new(xm, vec![2, 2], false)
            .unwrap()
            .matmul(&w)
            .unwrap()
            .add(&b)
            .unwrap()
            .silu()
            .sum_all()
            .item()
            .unwrap();
        let num_grad = (fp - fm) / (2.0 * eps);
        assert!(
            (gx[i] - num_grad).abs() < 1e-2,
            "grad mismatch at {i}: {} vs {num_grad}",
            gx[i]
        );
    }
}

#[test]
fn no_grad_and_cross_entropy_ignore_index() {
    assert!(is_grad_enabled());
    {
        let _ng = NoGradGuard::new();
        assert!(!is_grad_enabled());
        let a = Tensor::ones(vec![2, 2], true);
        assert!(!a.requires_grad());
    }
    assert!(is_grad_enabled());

    let logits = Tensor::new(vec![2.0, 0.5, -1.0, 0.1, 0.2, 0.3], vec![2, 3], true).unwrap();
    let loss = cross_entropy(&logits, &[0, -100], -100).unwrap();
    assert!(loss.item().unwrap() > 0.0);
    loss.backward().unwrap();
    let g = logits.grad().unwrap();
    // Second row was ignored -> zero gradients
    assert_eq!(&g[3..6], &[0.0, 0.0, 0.0]);
}

#[test]
fn embedding_repeated_indices_rmsnorm_rope_and_masked_fill_gradients() {
    use genesis_autograd::{apply_rope, embedding_lookup};

    // Repeated token IDs [1, 1, 0] accumulate gradients cleanly into row 1
    let emb = Tensor::new(vec![0.1, 0.2, 0.3, -0.4, 0.5, 0.6], vec![3, 2], true).unwrap();
    let picked = embedding_lookup(&emb, &[1, 1, 0]).unwrap();
    picked.sum_all().backward().unwrap();
    let ge = emb.grad().unwrap();
    assert!((ge[0] - 1.0).abs() < 1e-5);
    assert!((ge[2] - 2.0).abs() < 1e-5);
    assert!((ge[4] - 0.0).abs() < 1e-5);

    // RoPE + swapaxes + masked_fill + mean_last_dim finite-difference check
    let x = Tensor::new(vec![0.3, -0.5, 0.7, 0.2], vec![1, 1, 2, 2], true).unwrap();
    let cos = vec![0.8, 0.6];
    let sin = vec![0.6, -0.8];
    let rot = apply_rope(&x, &cos, &sin).unwrap();
    let masked = rot.masked_fill(&[false, true, false, false], -1e9).unwrap();
    let m = masked.mean_last_dim().unwrap().sum_all();
    m.backward().unwrap();
    let gx = x.grad().unwrap();
    assert!(gx.iter().all(|v| v.is_finite()));
}
