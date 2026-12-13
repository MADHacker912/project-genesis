use std::path::Path;

use genesis_generation::{generate_text, GenerationConfig};
use genesis_model::DecoderOnlyTransformer;
use genesis_tokenizer::ByteLevelBPETokenizer;

#[test]
fn rust_generation_greedy_and_seeded_sampling() {
    let ckpt = Path::new("../../checkpoints/phase3_compositional_baseline/best");
    let model = DecoderOnlyTransformer::load_checkpoint(ckpt).unwrap();
    let tok = ByteLevelBPETokenizer::from_json_file(&ckpt.join("tokenizer.json")).unwrap();

    let greedy = generate_text(
        &model,
        &tok,
        "<|bos|>the young owl",
        &GenerationConfig {
            max_new_tokens: 12,
            temperature: 0.0,
            top_k: 0,
            stop_on_eos: true,
            seed: 42,
            top_candidates: 3,
        },
    )
    .unwrap();
    assert_eq!(greedy.tokens_generated, 12);
    assert!(!greedy.generated_text.is_empty());
    assert_eq!(greedy.steps.len(), 12);

    // Deterministic seeded sampling
    let s1 = generate_text(
        &model,
        &tok,
        "<|bos|>the young owl",
        &GenerationConfig::default(),
    )
    .unwrap();
    let s2 = generate_text(
        &model,
        &tok,
        "<|bos|>the young owl",
        &GenerationConfig::default(),
    )
    .unwrap();
    assert_eq!(s1.generated_ids, s2.generated_ids);
    assert!(s1.tokens_per_sec > 0.0);
}
