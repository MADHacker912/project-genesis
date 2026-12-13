use std::fs;
use std::path::PathBuf;

use genesis_cognitive::{KnowledgeRecall, Provenance, RecallRequest, RecallStatus};
use genesis_library::{IngestStatus, SecureDocumentReader};

fn temp_dir(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("genesis_r3_recall_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn recall_empty_invalid_multi_book_and_contradictions() {
    let dir = temp_dir("api");
    let db_path = dir.join("recall.sqlite");
    let mut recall = KnowledgeRecall::open(&db_path, Some(&dir)).unwrap();

    // Empty library & invalid query
    let inv = recall.recall(&RecallRequest::new("   ")).unwrap();
    assert_eq!(inv.status, RecallStatus::InvalidQuery);

    let empty = recall
        .recall(&RecallRequest::new("Newton Second Law"))
        .unwrap();
    assert_eq!(empty.status, RecallStatus::EmptyLibrary);

    // Import 3 books across Physics & Chemistry
    let b1 = dir.join("physics_a.md");
    let b2 = dir.join("physics_b.md");
    let b3 = dir.join("chemistry.md");
    fs::write(
        &b1,
        "# Physics A\nAuthor: A. One\n\n## Dynamics\nNewton Second Law states F = m * a.\n",
    )
    .unwrap();
    fs::write(
        &b2,
        "# Physics B\nAuthor: B. Two\n\n## Wave Optics\nLight behaves as a wave.\n",
    )
    .unwrap();
    fs::write(
        &b3,
        "# Chemistry C\nAuthor: C. Three\n\n## Quantum\nLight behaves as a particle (photon).\n",
    )
    .unwrap();

    let reader = SecureDocumentReader::new(Some(&dir));
    let r1 = recall.ingest_book(&reader, &b1, 800).unwrap();
    let r2 = recall.ingest_book(&reader, &b2, 800).unwrap();
    let r3 = recall.ingest_book(&reader, &b3, 800).unwrap();
    assert_eq!(r1.status, IngestStatus::Inserted);

    // Multi-book recall
    let res = recall.recall(&RecallRequest::new("light")).unwrap();
    assert_eq!(res.status, RecallStatus::Found);
    assert_eq!(res.scaffold.retrieved_evidence.len(), 2);
    assert!(res.scaffold.generated_explanation.is_none());

    // Insufficient evidence
    let none = recall
        .recall(&RecallRequest::new("dark matter axions"))
        .unwrap();
    assert_eq!(none.status, RecallStatus::InsufficientEvidence);
    assert!(none.scaffold.unsupported_notice.is_some());

    // Contradictory claims preserved
    recall
        .store_mut()
        .add_claim(
            "light",
            "nature",
            "wave",
            Provenance::ExtractedFromBook,
            Some(&r2.book_id),
            None,
            "b2",
            "wave",
        )
        .unwrap();
    recall
        .store_mut()
        .add_claim(
            "light",
            "nature",
            "particle",
            Provenance::ExtractedFromBook,
            Some(&r3.book_id),
            None,
            "b3",
            "particle",
        )
        .unwrap();

    let res_c = recall.recall(&RecallRequest::new("light")).unwrap();
    assert_eq!(res_c.scaffold.contradictory_claims.len(), 2);

    // Book removal updates index
    assert!(recall.remove_book(&r1.book_id).unwrap());
    let after_del = recall.recall(&RecallRequest::new("acceleration")).unwrap();
    assert_eq!(after_del.status, RecallStatus::InsufficientEvidence);

    let _ = fs::remove_dir_all(&dir);
}
