use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;

use flate2::write::ZlibEncoder;
use flate2::Compression;
use genesis_core::GenesisError;
use genesis_library::{chunk_section, compute_file_sha256, BookFormat, SecureDocumentReader};
use zip::write::SimpleFileOptions;
use zip::ZipWriter;

fn temp_dir(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("genesis_r1_1_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn build_synthetic_pdf(path: &PathBuf, pages: &[&str], title: &str, author: &str) {
    let mut out = Vec::new();
    out.extend_from_slice(b"%PDF-1.4\n");
    out.extend_from_slice(
        format!("1 0 obj\n<< /Title ({title}) /Author ({author}) >>\nendobj\n").as_bytes(),
    );
    for (i, text) in pages.iter().enumerate() {
        let obj_id = i + 2;
        let stream_body = format!("BT\n/F1 12 Tf\n72 720 Td\n({text}) Tj\nET");
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(stream_body.as_bytes()).unwrap();
        let comp = enc.finish().unwrap();
        out.extend_from_slice(
            format!(
                "{obj_id} 0 obj\n<< /Length {} /Filter /FlateDecode >>\nstream\n",
                comp.len()
            )
            .as_bytes(),
        );
        out.extend_from_slice(&comp);
        out.extend_from_slice(b"\nendstream\nendobj\n");
    }
    out.extend_from_slice(b"%%EOF\n");
    fs::write(path, out).unwrap();
}

fn build_synthetic_epub(path: &PathBuf, chapters: &[(&str, &str)], title: &str, author: &str) {
    let file = File::create(path).unwrap();
    let mut zf = ZipWriter::new(file);
    let opts = SimpleFileOptions::default();

    zf.start_file("META-INF/container.xml", opts).unwrap();
    zf.write_all(
        br#"<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#,
    )
    .unwrap();

    let mut manifest = String::new();
    let mut spine = String::new();
    for i in 0..chapters.len() {
        manifest.push_str(&format!(
            "<item id=\"ch{i}\" href=\"ch{i}.xhtml\" media-type=\"application/xhtml+xml\"/>"
        ));
        spine.push_str(&format!("<itemref idref=\"ch{i}\"/>"));
    }

    zf.start_file("OEBPS/content.opf", opts).unwrap();
    zf.write_all(
        format!(
            "<?xml version=\"1.0\"?><package xmlns=\"http://www.idpf.org/2007/opf\" version=\"2.0\">\
            <metadata xmlns:dc=\"http://purl.org/dc/elements/1.1/\">\
            <dc:title>{title}</dc:title><dc:creator>{author}</dc:creator></metadata>\
            <manifest>{manifest}</manifest><spine>{spine}</spine></package>"
        )
        .as_bytes(),
    )
    .unwrap();

    for (i, (ch_title, body)) in chapters.iter().enumerate() {
        zf.start_file(format!("OEBPS/ch{i}.xhtml"), opts).unwrap();
        zf.write_all(
            format!(
                "<html><head><title>{ch_title}</title><style>body{{color:black;}}</style></head>\
                <body><h1>{ch_title}</h1><p>{body}</p></body></html>"
            )
            .as_bytes(),
        )
        .unwrap();
    }
    zf.finish().unwrap();
}

#[test]
fn pdf_extraction_metadata_pages_and_chunking() {
    let dir = temp_dir("pdf");
    let pdf = dir.join("physics.pdf");
    build_synthetic_pdf(
        &pdf,
        &[
            "Newton First Law inertia.",
            "Newton Second Law F equals ma.",
        ],
        "Classical Mechanics",
        "Isaac Test",
    );

    let reader = SecureDocumentReader::new(Some(&dir));
    let meta = reader.read_metadata(&pdf).unwrap();
    assert_eq!(meta.format, BookFormat::Pdf);
    assert_eq!(meta.title, "Classical Mechanics");
    assert_eq!(meta.author, "Isaac Test");
    assert_eq!(meta.total_pages, Some(2));

    let mut progress = Vec::new();
    let sections = reader
        .read_sections(&pdf, Some(|p| progress.push(p)))
        .unwrap();
    assert_eq!(sections.len(), 2);
    assert_eq!(sections[0].page_number, Some(1));
    assert!(sections[0].text.contains("Newton First Law"));
    assert_eq!(sections[1].page_number, Some(2));
    assert!(sections[1].text.contains("Newton Second Law"));
    assert_eq!(progress.last().unwrap().percent, Some(100.0));

    let chunks = chunk_section(&sections[1], 0, 128).unwrap();
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].page_number, Some(2));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn epub_extraction_and_metadata() {
    let dir = temp_dir("epub");
    let epub = dir.join("optics.epub");
    build_synthetic_epub(
        &epub,
        &[
            (
                "Reflection",
                "Angle of incidence equals angle of reflection.",
            ),
            (
                "Refraction",
                "Snell law relates angles and refractive indices.",
            ),
        ],
        "Optics Notes",
        "E. Researcher",
    );

    let reader = SecureDocumentReader::new(Some(&dir));
    let meta = reader.read_metadata(&epub).unwrap();
    assert_eq!(meta.format, BookFormat::Epub);
    assert_eq!(meta.title, "Optics Notes");
    assert_eq!(meta.author, "E. Researcher");
    assert_eq!(meta.total_chapters, 2);

    let sections = reader.read_sections::<fn(_)>(&epub, None).unwrap();
    assert_eq!(sections.len(), 2);
    assert_eq!(sections[0].title, "Reflection");
    assert!(sections[0].text.contains("incidence"));
    assert_eq!(sections[1].title, "Refraction");
    assert!(sections[1].text.contains("Snell"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn txt_md_and_duplicate_sha256() {
    let dir = temp_dir("txt_md");
    let md = dir.join("thermo.md");
    fs::write(
        &md,
        "# Thermodynamics\nAuthor: S. Carnot\n\n## First Law\nEnergy is conserved.\n\n## Second Law\nEntropy increases.\n",
    )
    .unwrap();

    let reader = SecureDocumentReader::new(Some(&dir));
    let meta = reader.read_metadata(&md).unwrap();
    assert_eq!(meta.format, BookFormat::Md);
    assert_eq!(meta.title, "Thermodynamics");
    assert_eq!(meta.author, "S. Carnot");
    assert_eq!(meta.total_chapters, 3);

    let sections = reader.read_sections::<fn(_)>(&md, None).unwrap();
    assert_eq!(sections.len(), 3);
    assert_eq!(sections[1].title, "First Law");
    assert!(sections[1].text.contains("Energy is conserved."));

    let f1 = dir.join("a.txt");
    let f2 = dir.join("b.txt");
    fs::write(&f1, "Force equals mass times acceleration.").unwrap();
    fs::write(&f2, "Force equals mass times acceleration.").unwrap();
    assert_eq!(
        compute_file_sha256(&f1).unwrap(),
        compute_file_sha256(&f2).unwrap()
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn malformed_and_security_restrictions() {
    let dir = temp_dir("sec");
    let reader = SecureDocumentReader::new(Some(&dir)).with_max_file_bytes(4096);

    let bad_ext = dir.join("script.py");
    fs::write(&bad_ext, "print(1)").unwrap();
    assert!(matches!(
        reader.read_metadata(&bad_ext),
        Err(GenesisError::UnsupportedFormat(_))
    ));

    let empty = dir.join("empty.txt");
    fs::write(&empty, "").unwrap();
    assert!(matches!(
        reader.read_metadata(&empty),
        Err(GenesisError::MalformedDocument(_))
    ));

    let bad_pdf = dir.join("corrupt.pdf");
    fs::write(&bad_pdf, b"NOT_A_PDF").unwrap();
    assert!(matches!(
        reader.read_metadata(&bad_pdf),
        Err(GenesisError::MalformedDocument(_))
    ));

    let big = dir.join("big.txt");
    fs::write(&big, "A".repeat(5000)).unwrap();
    assert!(matches!(
        reader.read_metadata(&big),
        Err(GenesisError::SecurityViolation(_))
    ));

    let evil_epub = dir.join("evil.epub");
    {
        let file = File::create(&evil_epub).unwrap();
        let mut zf = ZipWriter::new(file);
        zf.start_file("../../outside.txt", SimpleFileOptions::default())
            .unwrap();
        zf.write_all(b"pwned").unwrap();
        zf.finish().unwrap();
    }
    assert!(matches!(
        reader.read_metadata(&evil_epub),
        Err(GenesisError::SecurityViolation(_))
    ));

    let _ = fs::remove_dir_all(&dir);
}
