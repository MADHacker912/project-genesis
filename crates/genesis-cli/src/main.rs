//! Project Genesis native Rust CLI (`genesis library ...`).

use std::env;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process;

use genesis_cognitive::{KnowledgeRecall, Provenance, RecallRequest, RecallStatus};
use genesis_library::{IngestStatus, SecureDocumentReader};

const DEFAULT_DB_REL: &str = "memory_store/genesis_library.sqlite";

fn print_usage() {
    eprintln!(
        "Project Genesis CLI\n\n\
         USAGE:\n  \
           genesis library add <file> [--db <path>]\n  \
           genesis library list [--db <path>]\n  \
           genesis library info <book_id> [--db <path>]\n  \
           genesis library search <query> [--top-k N] [--min-score F] [--book ID] [--chapter TITLE] [--provenance P] [--db <path>]\n  \
           genesis library remove <book_id> [--yes] [--db <path>]"
    );
}

fn parse_provenance(s: &str) -> Option<Provenance> {
    match s.to_ascii_uppercase().as_str() {
        "EXTRACTED_FROM_BOOK" => Some(Provenance::ExtractedFromBook),
        "USER_STATED" => Some(Provenance::UserStated),
        "LOCAL_TOOL_VERIFIED" => Some(Provenance::LocalToolVerified),
        "UNVERIFIED_HYPOTHESIS" => Some(Provenance::UnverifiedHypothesis),
        "CONTRADICTED" => Some(Provenance::Contradicted),
        _ => None,
    }
}

fn run_library(args: &[String]) -> Result<i32, String> {
    if args.is_empty() {
        print_usage();
        return Ok(1);
    }

    let sub = args[0].as_str();
    let rest = &args[1..];
    let mut db_path = PathBuf::from(DEFAULT_DB_REL);
    let mut positional: Vec<String> = Vec::new();
    let mut top_k: usize = 5;
    let mut min_score: f64 = 0.0;
    let mut book_filter: Option<String> = None;
    let mut chapter_filter: Option<String> = None;
    let mut prov_filter: Option<Provenance> = None;
    let mut yes_flag = false;

    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--db" => {
                i += 1;
                db_path = PathBuf::from(rest.get(i).ok_or("Missing value for --db")?);
            }
            "--top-k" => {
                i += 1;
                top_k = rest
                    .get(i)
                    .ok_or("Missing value for --top-k")?
                    .parse()
                    .map_err(|_| "Invalid --top-k integer")?;
            }
            "--min-score" => {
                i += 1;
                min_score = rest
                    .get(i)
                    .ok_or("Missing value for --min-score")?
                    .parse()
                    .map_err(|_| "Invalid --min-score float")?;
            }
            "--book" => {
                i += 1;
                book_filter = Some(rest.get(i).ok_or("Missing value for --book")?.clone());
            }
            "--chapter" => {
                i += 1;
                chapter_filter = Some(rest.get(i).ok_or("Missing value for --chapter")?.clone());
            }
            "--provenance" => {
                i += 1;
                let raw = rest.get(i).ok_or("Missing value for --provenance")?;
                prov_filter = Some(
                    parse_provenance(raw).ok_or_else(|| format!("Unknown provenance: {raw}"))?,
                );
            }
            "--yes" | "-y" => {
                yes_flag = true;
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }

    let mut recall = KnowledgeRecall::open(&db_path, None).map_err(|e| e.to_string())?;

    match sub {
        "add" => {
            let file_arg = positional
                .first()
                .ok_or("Missing <file> for `library add`")?;
            let file_path = Path::new(file_arg);
            let reader = SecureDocumentReader::new(None);

            println!("GENESIS LIBRARY\n");
            println!("Importing: {}\n", file_path.display());
            println!("[1/4] Validating document");
            let meta = reader.read_metadata(file_path).map_err(|e| e.to_string())?;
            println!("[2/4] Extracting content");
            println!("[3/4] Creating knowledge chunks");
            println!("[4/4] Storing knowledge\n");
            let res = recall
                .ingest_book(&reader, file_path, 800)
                .map_err(|e| e.to_string())?;

            match res.status {
                IngestStatus::Inserted => println!("Import completed.\n"),
                IngestStatus::Duplicate => println!("Duplicate book detected (already indexed).\n"),
            }
            println!("Book ID: {}", res.book_id);
            println!("Book: {}", res.title);
            println!("Author: {}", meta.author);
            println!("Chapters: {}", meta.total_chapters);
            println!("Chunks: {}", res.chunks_inserted);
            println!("Status: Indexed");
            Ok(0)
        }
        "list" => {
            let books = recall.list_books().map_err(|e| e.to_string())?;
            if books.is_empty() {
                println!("No books in library.");
                return Ok(0);
            }
            for b in books {
                println!(
                    "{} | {} | {} | {} | chapters={} | chunks={} | imported_at={:.0}",
                    b.book_id,
                    b.title,
                    b.author,
                    b.format,
                    b.total_chapters,
                    b.chunk_count,
                    b.imported_at_unix
                );
            }
            Ok(0)
        }
        "info" => {
            let book_id = positional
                .first()
                .ok_or("Missing <book_id> for `library info`")?;
            let Some(b) = recall.get_book(book_id).map_err(|e| e.to_string())? else {
                return Err(format!("Book not found: {book_id}"));
            };
            println!("Book ID: {}", b.book_id);
            println!("SHA-256: {}", b.sha256);
            println!("Title: {}", b.title);
            println!("Author: {}", b.author);
            println!("Format: {}", b.format);
            println!("Size: {} bytes", b.file_size_bytes);
            if let Some(p) = b.total_pages {
                println!("Pages: {p}");
            }
            println!("Chapters: {}", b.total_chapters);
            println!("Chunks: {}", b.chunk_count);
            Ok(0)
        }
        "search" => {
            let query = positional.join(" ");
            let req = RecallRequest {
                query,
                book_id: book_filter,
                chapter_title: chapter_filter,
                provenance: prov_filter,
                top_k,
                min_score,
            };
            let result = recall.recall(&req).map_err(|e| e.to_string())?;
            match result.status {
                RecallStatus::Found => {
                    for (idx, ev) in result.scaffold.retrieved_evidence.iter().enumerate() {
                        let page_str = ev
                            .page_number
                            .map(|p| format!("p.{p}"))
                            .unwrap_or_else(|| "n/a".into());
                        println!(
                            "[{}] score={:.4} | {} ({}) | {} ({}) | [{}]\n    {}\n",
                            idx + 1,
                            ev.score,
                            ev.book_title,
                            ev.author,
                            ev.chapter_title,
                            page_str,
                            ev.provenance,
                            ev.text.replace('\n', " ")
                        );
                    }
                    if !result.scaffold.contradictory_claims.is_empty() {
                        println!("Conflicting claims recorded in store:");
                        for c in &result.scaffold.contradictory_claims {
                            println!(
                                "  - {} {} {} [{}] (book={:?})",
                                c.subject,
                                c.predicate,
                                c.object_value,
                                c.verification_status,
                                c.book_id
                            );
                        }
                    }
                }
                _ => {
                    println!(
                        "{}",
                        result
                            .scaffold
                            .unsupported_notice
                            .unwrap_or_else(|| "No sufficient evidence found.".into())
                    );
                }
            }
            Ok(0)
        }
        "remove" => {
            let book_id = positional
                .first()
                .ok_or("Missing <book_id> for `library remove`")?;
            let Some(b) = recall.get_book(book_id).map_err(|e| e.to_string())? else {
                return Err(format!("Book not found: {book_id}"));
            };
            if !yes_flag {
                print!("Remove '{}' ({})? [y/N]: ", b.title, b.book_id);
                let _ = io::stdout().flush();
                let mut answer = String::new();
                io::stdin()
                    .read_line(&mut answer)
                    .map_err(|e| e.to_string())?;
                if !matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
                    println!("Cancelled.");
                    return Ok(0);
                }
            }
            recall.remove_book(book_id).map_err(|e| e.to_string())?;
            println!(
                "Removed book {} ({}) and updated index.",
                b.book_id, b.title
            );
            Ok(0)
        }
        other => Err(format!("Unknown library subcommand: {other}")),
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }

    let res = match args[0].as_str() {
        "library" => run_library(&args[1..]),
        other => Err(format!("Unknown command: {other}")),
    };

    match res {
        Ok(code) => process::exit(code),
        Err(err) => {
            eprintln!("Error: {err}");
            process::exit(1);
        }
    }
}
