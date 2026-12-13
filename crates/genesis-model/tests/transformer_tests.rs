use std::path::Path;
use std::time::Instant;

use genesis_model::DecoderOnlyTransformer;
use genesis_tokenizer::{AllowedSpecial, ByteLevelBPETokenizer};

#[test]
fn phase3_checkpoint_loads_and_matches_python_logits_parity() {
    let ckpt = Path::new("../../checkpoints/phase3_compositional_baseline/best");
    let model = DecoderOnlyTransformer::load_checkpoint(ckpt).unwrap();
    assert_eq!(model.parameter_count(), 125_248);
    assert_eq!(model.config.n_layers, 2);
    assert_eq!(model.config.n_heads, 4);
    assert_eq!(model.config.d_model, 64);
    assert_eq!(model.config.max_seq_len, 32);
    assert_eq!(model.config.vocab_size, 384);

    let tok = ByteLevelBPETokenizer::from_json_file(&ckpt.join("tokenizer.json")).unwrap();
    let ids = tok.encode("<|bos|>the young owl", AllowedSpecial::All);
    assert_eq!(ids, vec![382, 257, 32, 121, 111, 117, 343, 32, 299, 108]);

    let t0 = Instant::now();
    let logits = model.forward(&ids).unwrap();
    let elapsed_us = t0.elapsed().as_micros();
    assert!(elapsed_us < 500_000);

    let v = model.config.vocab_size;
    let last_logits = &logits[(ids.len() - 1) * v..ids.len() * v];
    let mut indexed: Vec<(usize, f32)> = last_logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    // Exact Python reference top-5 IDs & logits for "<|bos|>the young owl"
    let expected_ids = [272usize, 346, 117, 265, 101];
    let expected_logits = [9.07519f32, 5.01801, 3.46922, 3.25284, 3.09616];
    for i in 0..5 {
        assert_eq!(indexed[i].0, expected_ids[i], "top-{i} token ID mismatch");
        assert!(
            (indexed[i].1 - expected_logits[i]).abs() < 1e-3,
            "top-{i} logit mismatch: {} vs {}",
            indexed[i].1,
            expected_logits[i]
        );
    }
}
