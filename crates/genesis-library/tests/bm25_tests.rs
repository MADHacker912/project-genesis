use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use genesis_library::{
    tokenize, Bm25Config, KnowledgeStore, SearchHit, SecureDocumentReader, SparseBm25Index,
};

fn temp_dir(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("genesis_r2_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn tokenization_and_bm25_formula_basics() {
    assert_eq!(
        tokenize("Newton's Second Law: F = m * a!"),
        vec!["newton", "s", "second", "law", "f", "m", "a"]
    );

    let mut idx = SparseBm25Index::new(Bm25Config::default());
    idx.index_chunk(SearchHit {
        chunk_id: 1,
        book_id: "b1".into(),
        book_title: "Physics".into(),
        author: "Newton".into(),
        chapter_title: "Dynamics".into(),
        page_number: Some(12),
        chunk_index: 0,
        text: "Newton Second Law states that force equals mass times acceleration.".into(),
        provenance: "EXTRACTED_FROM_BOOK".into(),
        score: 0.0,
    });
    idx.index_chunk(SearchHit {
        chunk_id: 2,
        book_id: "b1".into(),
        book_title: "Physics".into(),
        author: "Newton".into(),
        chapter_title: "Optics".into(),
        page_number: Some(45),
        chunk_index: 1,
        text: "Light refracts through a glass prism into a spectrum.".into(),
        provenance: "EXTRACTED_FROM_BOOK".into(),
        score: 0.0,
    });

    assert_eq!(idx.doc_count(), 2);
    assert_eq!(idx.doc_freq("newton"), 1);
    assert!(idx.avg_doc_len() > 5.0);

    let hits = idx.search("Newton Second Law", None, None, 5, 0.0);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].chunk_id, 1);
    assert_eq!(hits[0].page_number, Some(12));
    assert!(hits[0].score > 0.0);

    assert!(idx.search("   ", None, None, 5, 0.0).is_empty());
    assert!(idx
        .search("quantum entanglement", None, None, 5, 0.0)
        .is_empty());
    assert!(idx.search("Newton", None, None, 0, 0.0).is_empty());
}

#[test]
fn sqlite_consistency_rebuild_filtering_and_deletion() {
    let dir = temp_dir("bm25_sqlite");
    let b1 = dir.join("mechanics.md");
    let b2 = dir.join("thermo.md");
    fs::write(
        &b1,
        "# Classical Mechanics\nAuthor: I. Newton\n\n## Second Law\nForce equals mass times acceleration.\n\n## Third Law\nEvery action has an equal and opposite reaction.\n",
    )
    .unwrap();
    fs::write(
        &b2,
        "# Thermodynamics\nAuthor: S. Carnot\n\n## Entropy\nEntropy of an isolated system never decreases.\n",
    )
    .unwrap();

    let db_path = dir.join("knowledge.sqlite");
    let reader = SecureDocumentReader::new(Some(&dir));
    let mut store = KnowledgeStore::open(&db_path, Some(&dir)).unwrap();
    let r1 = store.ingest_book(&reader, &b1, 800).unwrap();
    let _r2 = store.ingest_book(&reader, &b2, 800).unwrap();

    let mut idx = SparseBm25Index::build_from_store(&store, Bm25Config::default()).unwrap();
    assert!(idx.is_consistent_with(&store).unwrap());

    let fts_hits = store.search_chunks("acceleration", None, None, 5).unwrap();
    let bm25_hits = idx.search("acceleration", None, None, 5, 0.0);
    assert_eq!(fts_hits.len(), 1);
    assert_eq!(bm25_hits.len(), 1);
    assert_eq!(fts_hits[0].chunk_id, bm25_hits[0].chunk_id);

    let ch_hits = idx.search("reaction", Some(&r1.book_id), Some("Third Law"), 5, 0.0);
    assert_eq!(ch_hits.len(), 1);
    assert_eq!(ch_hits[0].chapter_title, "Third Law");

    // Delete book 1 from both store and index
    assert!(store.remove_book(&r1.book_id).unwrap());
    assert!(idx.remove_book(&r1.book_id) > 0);
    assert!(idx.is_consistent_with(&store).unwrap());
    assert!(idx.search("acceleration", None, None, 5, 0.0).is_empty());

    // Rebuild from store recovers exact state
    idx.rebuild_from_store(&store).unwrap();
    assert!(idx.is_consistent_with(&store).unwrap());
    assert_eq!(idx.search("entropy", None, None, 5, 0.0).len(), 1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn synthetic_retrieval_eval_and_benchmark() {
    let mut idx = SparseBm25Index::new(Bm25Config::default());
    let corpus = [
        (
            1,
            "b1",
            "Second Law",
            "Newton Second Law defines force as mass times acceleration.",
        ),
        (
            2,
            "b1",
            "First Law",
            "An object at rest stays at rest unless acted upon by a force.",
        ),
        (
            3,
            "b2",
            "Optics",
            "Light bends at the boundary between air and water.",
        ),
        (
            4,
            "b2",
            "Thermodynamics",
            "Heat flows spontaneously from hotter to colder bodies.",
        ),
        (
            5,
            "b3",
            "Electromagnetism",
            "Faraday law relates changing magnetic flux to induced EMF.",
        ),
    ];

    let t_build = Instant::now();
    for (cid, bid, ch, txt) in corpus {
        idx.index_chunk(SearchHit {
            chunk_id: cid,
            book_id: bid.into(),
            book_title: format!("Book {bid}"),
            author: "Author".into(),
            chapter_title: ch.into(),
            page_number: Some(cid),
            chunk_index: cid - 1,
            text: txt.into(),
            provenance: "EXTRACTED_FROM_BOOK".into(),
            score: 0.0,
        });
    }
    let build_us = t_build.elapsed().as_micros();

    let eval_queries = [
        ("Newton Second Law", 1i64),
        ("magnetic flux Faraday", 5i64),
        ("hotter colder heat", 4i64),
    ];

    let mut mrr_sum = 0.0;
    let t_search = Instant::now();
    for (q, expected_cid) in eval_queries {
        let hits = idx.search(q, None, None, 3, 0.0);
        let rank = hits
            .iter()
            .position(|h| h.chunk_id == expected_cid)
            .map(|i| i + 1);
        assert_eq!(
            rank,
            Some(1),
            "Expected chunk {expected_cid} at rank 1 for {q:?}"
        );
        mrr_sum += 1.0 / rank.unwrap() as f64;
    }
    let search_us = t_search.elapsed().as_micros();
    let mrr = mrr_sum / eval_queries.len() as f64;
    assert!((mrr - 1.0).abs() < 1e-9);
    assert!(build_us < 100_000);
    assert!(search_us < 100_000);
}
