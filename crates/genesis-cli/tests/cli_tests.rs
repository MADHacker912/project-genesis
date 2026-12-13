use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn temp_dir(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("genesis_r3_cli_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn cli_library_add_list_info_search_remove() {
    let dir = temp_dir("e2e");
    let db = dir.join("lib.sqlite");
    let book = dir.join("physics.md");
    fs::write(
        &book,
        "# Physics Fundamentals\nAuthor: G. Galilei\n\n## Second Law\nNewton Second Law states that force equals mass times acceleration.\n",
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_genesis");
    let db_str = db.to_str().unwrap();
    let book_str = book.to_str().unwrap();

    // 1. Add
    let add_out = Command::new(bin)
        .args(["library", "add", book_str, "--db", db_str])
        .output()
        .unwrap();
    assert!(add_out.status.success());
    let add_stdout = String::from_utf8_lossy(&add_out.stdout);
    assert!(add_stdout.contains("Import completed."));
    assert!(add_stdout.contains("Physics Fundamentals"));

    // Extract book_id from "Book ID: <id>"
    let book_id = add_stdout
        .lines()
        .find_map(|l| l.strip_prefix("Book ID: "))
        .unwrap()
        .trim()
        .to_string();

    // 2. Duplicate add
    let dup_out = Command::new(bin)
        .args(["library", "add", book_str, "--db", db_str])
        .output()
        .unwrap();
    assert!(dup_out.status.success());
    assert!(String::from_utf8_lossy(&dup_out.stdout).contains("Duplicate book detected"));

    // 3. List
    let list_out = Command::new(bin)
        .args(["library", "list", "--db", db_str])
        .output()
        .unwrap();
    assert!(list_out.status.success());
    assert!(String::from_utf8_lossy(&list_out.stdout).contains(&book_id));

    // 4. Info
    let info_out = Command::new(bin)
        .args(["library", "info", &book_id, "--db", db_str])
        .output()
        .unwrap();
    assert!(info_out.status.success());
    assert!(String::from_utf8_lossy(&info_out.stdout).contains("G. Galilei"));

    // 5. Search
    let search_out = Command::new(bin)
        .args(["library", "search", "Newton Second Law", "--db", db_str])
        .output()
        .unwrap();
    assert!(search_out.status.success());
    assert!(String::from_utf8_lossy(&search_out.stdout)
        .contains("force equals mass times acceleration"));

    // 6. Remove (--yes)
    let rm_out = Command::new(bin)
        .args(["library", "remove", &book_id, "--yes", "--db", db_str])
        .output()
        .unwrap();
    assert!(rm_out.status.success());
    assert!(String::from_utf8_lossy(&rm_out.stdout).contains("Removed book"));

    // 7. Invalid book ID fails cleanly
    let bad_info = Command::new(bin)
        .args(["library", "info", "nonexistent_id", "--db", db_str])
        .output()
        .unwrap();
    assert!(!bad_info.status.success());

    let _ = fs::remove_dir_all(&dir);
}
