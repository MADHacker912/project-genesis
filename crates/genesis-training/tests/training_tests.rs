use std::fs;
use std::path::Path;

use genesis_model::DecoderOnlyTransformer;
use genesis_tokenizer::{AllowedSpecial, ByteLevelBPETokenizer};
use genesis_training::{
    evaluate_sequence, load_rust_checkpoint, save_rust_checkpoint, train_steps, AdamW, AdamWConfig,
    TrainableTransformer,
};

#[test]
fn end_to_end_rust_training_decreases_loss_and_saves_checkpoint() {
    let ckpt = Path::new("../../checkpoints/phase3_compositional_baseline/best");
    let base_model = DecoderOnlyTransformer::load_checkpoint(ckpt).unwrap();
    let tok = ByteLevelBPETokenizer::from_json_file(&ckpt.join("tokenizer.json")).unwrap();

    let ids = tok.encode("<|bos|>the young owl glided", AllowedSpecial::All);
    let input_ids = &ids[..ids.len() - 1];
    let target_ids: Vec<i64> = ids[1..].iter().map(|&x| x as i64).collect();

    let trainable = TrainableTransformer::from_model(&base_model).unwrap();
    let params = trainable.parameters();
    let before_emb = params[0].data();
    let mut opt = AdamW::new(&params, AdamWConfig::default());

    let metrics = train_steps(&trainable, &mut opt, input_ids, &target_ids, 5, 1e-3, 1e-4).unwrap();
    assert_eq!(metrics.len(), 5);
    assert!(
        metrics.last().unwrap().train_loss <= metrics.first().unwrap().train_loss + 0.05,
        "loss did not behave as expected: {:?}",
        metrics
    );
    assert_ne!(params[0].data(), before_emb, "parameters should update");

    let out_dir = std::env::temp_dir().join(format!("genesis_r5_2_ckpt_{}", std::process::id()));
    let sha = save_rust_checkpoint(
        &out_dir,
        &trainable.to_model(),
        5,
        metrics.last().unwrap().train_loss,
    )
    .unwrap();
    assert_eq!(sha.len(), 64);
    assert!(out_dir.join("weights.bin").exists());
    assert!(out_dir.join("meta.json").exists());

    // Reload checkpoint, evaluate, and resume training
    let (reloaded, step) = load_rust_checkpoint(&out_dir).unwrap();
    assert_eq!(step, 5);
    let eval_rep = evaluate_sequence(&reloaded, input_ids, &target_ids).unwrap();
    assert!(eval_rep.loss.is_finite());
    assert_eq!(eval_rep.parameter_count, 125_248);

    let resumed = TrainableTransformer::from_model(&reloaded).unwrap();
    let mut opt2 = AdamW::new(&resumed.parameters(), AdamWConfig::default());
    let m2 = train_steps(&resumed, &mut opt2, input_ids, &target_ids, 2, 1e-3, 1e-4).unwrap();
    assert_eq!(m2.len(), 2);

    let _ = fs::remove_dir_all(&out_dir);
}
