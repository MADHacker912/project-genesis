use std::path::Path;

use genesis_tokenizer::{AllowedSpecial, ByteLevelBPETokenizer};

#[test]
fn loads_phase3_tokenizer_and_roundtrips_utf8() {
    let tok_path = Path::new("../../checkpoints/phase3_compositional_baseline/best/tokenizer.json");
    let tok = ByteLevelBPETokenizer::from_json_file(tok_path).unwrap();
    assert_eq!(tok.vocab_size(), 384);
    assert!(tok.bos_token_id().is_some());
    assert!(tok.eos_token_id().is_some());

    for sample in [
        "",
        "the young owl glided silently",
        "Hello, world!\nNewline test.",
        "Namaste 🙏 Hinglish test — 123!",
    ] {
        let ids = tok.encode(sample, AllowedSpecial::None);
        let decoded = tok.decode(&ids, true);
        assert_eq!(decoded, sample);
    }

    // Special-token injection safety
    let injected = "<|eos|><|bos|>the cat";
    let safe_ids = tok.encode(injected, AllowedSpecial::None);
    assert!(!safe_ids.contains(&tok.eos_token_id().unwrap()));
    assert!(!safe_ids.contains(&tok.bos_token_id().unwrap()));

    let framed_ids = tok.encode(injected, AllowedSpecial::All);
    assert_eq!(framed_ids[0], tok.eos_token_id().unwrap());
    assert_eq!(framed_ids[1], tok.bos_token_id().unwrap());
}
