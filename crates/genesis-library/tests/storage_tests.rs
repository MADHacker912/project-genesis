use std::fs;
use std::path::PathBuf;

use genesis_core::{GenesisError, Provenance};
use genesis_library::{IngestStatus, KnowledgeStore, SecureDocumentReader, SCHEMA_VERSION};

fn temp_dir(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("genesis_r1_2_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn db_init_ingest_duplicate_and_persistence() {
    let dir = temp_dir("persist");
    let book = dir.join("mechanics.md");
    fs::write(
        &book,
        "# Classical Mechanics\nAuthor: I. Newton\n\n## Second Law\nForce equals mass times acceleration.\n",
    )
    .unwrap();

    let db_path = dir.join("memory_store").join("knowledge.sqlite");
    let reader = SecureDocumentReader::new(Some(&dir));

    {
        let mut store = KnowledgeStore::open(&db_path, Some(&dir)).unwrap();
        assert_eq!(store.get_schema_version().unwrap(), SCHEMA_VERSION);
        assert!(store.fts5_enabled);

        let r1 = store.ingest_book(&reader, &book, 800).unwrap();
        assert_eq!(r1.status, IngestStatus::Inserted);
        assert!(r1.chunks_inserted >= 2);

        let r2 = store.ingest_book(&reader, &book, 800).unwrap();
        assert_eq!(r2.status, IngestStatus::Duplicate);
        assert_eq!(r2.book_id, r1.book_id);
        assert_eq!(r2.chunks_inserted, 0);
    }

    // Reopen from disk
    let store2 = KnowledgeStore::open(&db_path, Some(&dir)).unwrap();
    let books = store2.list_books().unwrap();
    assert_eq!(books.len(), 1);
    assert_eq!(books[0].title, "Classical Mechanics");

    let hits = store2
        .search_chunks("acceleration", None, None, 10)
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].chapter_title, "Second Law");
    assert_eq!(hits[0].provenance, "EXTRACTED_FROM_BOOK");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn multi_book_search_conflicting_claims_and_safe_removal() {
    let dir = temp_dir("multi");
    let b1 = dir.join("book_a.txt");
    let b2 = dir.join("book_b.txt");
    fs::write(&b1, "Chapter 1\nLight is a wave.\n").unwrap();
    fs::write(&b2, "Chapter 2\nLight is a particle.\n").unwrap();

    let db_path = dir.join("knowledge.sqlite");
    let reader = SecureDocumentReader::new(Some(&dir));
    let mut store = KnowledgeStore::open(&db_path, Some(&dir)).unwrap();

    let ra = store.ingest_book(&reader, &b1, 800).unwrap();
    let rb = store.ingest_book(&reader, &b2, 800).unwrap();

    let all_hits = store.search_chunks("light", None, None, 10).unwrap();
    assert_eq!(all_hits.len(), 2);

    let filtered = store
        .search_chunks("light", Some(&ra.book_id), Some("Chapter 1"), 10)
        .unwrap();
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].book_id, ra.book_id);

    store
        .add_claim(
            "light",
            "nature",
            "wave",
            Provenance::ExtractedFromBook,
            Some(&ra.book_id),
            None,
            "book_a",
            "Light is a wave.",
        )
        .unwrap();
    store
        .add_claim(
            "light",
            "nature",
            "particle",
            Provenance::ExtractedFromBook,
            Some(&rb.book_id),
            None,
            "book_b",
            "Light is a particle.",
        )
        .unwrap();
    store
        .add_claim(
            "gravity",
            "constant",
            "9.81 m/s^2",
            Provenance::UserStated,
            None,
            None,
            "user",
            "g = 9.81 m/s^2",
        )
        .unwrap();

    assert_eq!(store.get_claims("light").unwrap().len(), 2);
    assert!(store.remove_book(&ra.book_id).unwrap());
    assert!(!store.remove_book("nonexistent").unwrap());

    let rem_light = store.get_claims("light").unwrap();
    assert_eq!(rem_light.len(), 1);
    assert_eq!(rem_light[0].object_value, "particle");
    assert_eq!(store.get_claims("gravity").unwrap().len(), 1);
    assert!(store
        .search_chunks("wave", None, None, 10)
        .unwrap()
        .is_empty());
    assert_eq!(
        store
            .search_chunks("particle", None, None, 10)
            .unwrap()
            .len(),
        1
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn storage_root_security_and_invalid_inputs() {
    let dir = temp_dir("sec");
    let sub = dir.join("allowed");
    fs::create_dir_all(&sub).unwrap();
    let outside = dir.join("escape.sqlite");
    assert!(matches!(
        KnowledgeStore::open(&outside, Some(&sub)),
        Err(GenesisError::SecurityViolation(_))
    ));

    let db_path = sub.join("ok.sqlite");
    let mut store = KnowledgeStore::open(&db_path, Some(&sub)).unwrap();
    assert!(matches!(
        store.add_claim("", "p", "o", Provenance::UserStated, None, None, "u", ""),
        Err(GenesisError::InvalidInput(_))
    ));
    assert!(store
        .search_chunks("   ", None, None, 10)
        .unwrap()
        .is_empty());

    let _ = fs::remove_dir_all(&dir);
}
