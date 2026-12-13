//! Secure, incremental document reader for PDF, EPUB, TXT, and Markdown.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Component, Path, PathBuf};

use flate2::read::ZlibDecoder;
use genesis_core::GenesisError;
use quick_xml::events::Event;
use quick_xml::Reader as XmlReader;
use sha2::{Digest, Sha256};
use zip::ZipArchive;

pub const DEFAULT_MAX_FILE_BYTES: u64 = 50 * 1024 * 1024;
pub const DEFAULT_MAX_EPUB_ENTRIES: usize = 2000;
pub const DEFAULT_MAX_EPUB_UNCOMPRESSED_BYTES: u64 = 100 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BookFormat {
    Pdf,
    Epub,
    Txt,
    Md,
}

impl BookFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pdf => "pdf",
            Self::Epub => "epub",
            Self::Txt => "txt",
            Self::Md => "md",
        }
    }

    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_ascii_lowercase().as_str() {
            "pdf" => Some(Self::Pdf),
            "epub" => Some(Self::Epub),
            "txt" => Some(Self::Txt),
            "md" | "markdown" => Some(Self::Md),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BookMetadata {
    pub book_id: String,
    pub sha256: String,
    pub title: String,
    pub author: String,
    pub format: BookFormat,
    pub file_size_bytes: u64,
    pub total_pages: Option<usize>,
    pub total_chapters: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BookSection {
    pub section_index: usize,
    pub title: String,
    pub page_number: Option<usize>,
    pub text: String,
    pub char_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IngestionProgress {
    pub processed_units: u64,
    pub total_units: Option<u64>,
    pub percent: Option<f64>,
}

/// Compute streaming SHA-256 hex digest in 64 KiB chunks.
pub fn compute_file_sha256(path: &Path) -> Result<String, GenesisError> {
    let mut file = File::open(path).map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

fn validate_zip_member_name(name: &str) -> Result<(), GenesisError> {
    if name.starts_with('/') || name.starts_with('\\') {
        return Err(GenesisError::SecurityViolation(format!(
            "Unsafe archive entry path: {name:?}"
        )));
    }
    for comp in Path::new(name).components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(GenesisError::SecurityViolation(format!(
                "Unsafe archive entry path: {name:?}"
            )));
        }
    }
    Ok(())
}

fn is_chapter_heading(line: &str) -> bool {
    let s = line.trim();
    if s.starts_with('#') {
        return true;
    }
    let lower = s.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("chapter") {
        let trimmed = rest.trim_start();
        return trimmed.chars().next().is_some_and(|c| c.is_ascii_digit());
    }
    false
}

fn extract_html_text(raw_html: &str) -> (String, Vec<String>) {
    let mut reader = XmlReader::from_str(raw_html);
    reader.config_mut().trim_text(false);
    let mut skip_depth = 0usize;
    let mut in_heading = false;
    let mut heading_buf = String::new();
    let mut headings = Vec::new();
    let mut parts = String::new();

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                let tag = String::from_utf8_lossy(e.name().as_ref()).to_ascii_lowercase();
                if matches!(tag.as_str(), "script" | "style" | "head") {
                    skip_depth += 1;
                } else if skip_depth == 0 && matches!(tag.as_str(), "h1" | "h2" | "h3") {
                    in_heading = true;
                    heading_buf.clear();
                } else if skip_depth == 0
                    && matches!(tag.as_str(), "p" | "div" | "br" | "li" | "tr")
                {
                    parts.push('\n');
                }
            }
            Ok(Event::End(e)) => {
                let tag = String::from_utf8_lossy(e.name().as_ref()).to_ascii_lowercase();
                if matches!(tag.as_str(), "script" | "style" | "head") && skip_depth > 0 {
                    skip_depth -= 1;
                } else if in_heading && matches!(tag.as_str(), "h1" | "h2" | "h3") {
                    in_heading = false;
                    let h = heading_buf.trim().to_string();
                    if !h.is_empty() {
                        headings.push(h);
                    }
                    parts.push('\n');
                } else if skip_depth == 0 && matches!(tag.as_str(), "p" | "div" | "li") {
                    parts.push('\n');
                }
            }
            Ok(Event::Text(e)) => {
                if skip_depth == 0 {
                    if let Ok(t) = e.unescape() {
                        parts.push_str(&t);
                        if in_heading {
                            heading_buf.push_str(&t);
                        }
                    }
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }

    let cleaned_lines: Vec<String> = parts
        .lines()
        .map(|ln| ln.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|ln| !ln.is_empty())
        .collect();
    (cleaned_lines.join("\n"), headings)
}

fn decode_pdf_literal(raw: &[u8]) -> String {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'\\' && i + 1 < raw.len() {
            match raw[i + 1] {
                b'n' => {
                    out.push(b'\n');
                    i += 2;
                    continue;
                }
                b'r' => {
                    out.push(b'\r');
                    i += 2;
                    continue;
                }
                b't' => {
                    out.push(b'\t');
                    i += 2;
                    continue;
                }
                b'(' | b')' | b'\\' => {
                    out.push(raw[i + 1]);
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        out.push(raw[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn extract_pdf_text_from_stream(stream_bytes: &[u8]) -> String {
    let mut texts = Vec::new();
    let mut pos = 0;
    while let Some(bt_rel) = find_subslice(&stream_bytes[pos..], b"BT") {
        let bt_start = pos + bt_rel + 2;
        let Some(et_rel) = find_subslice(&stream_bytes[bt_start..], b"ET") else {
            break;
        };
        let block = &stream_bytes[bt_start..bt_start + et_rel];
        let mut i = 0;
        while i < block.len() {
            if block[i] == b'(' {
                let (lit, next_i) = read_pdf_paren_string(block, i);
                let after = block[next_i..]
                    .iter()
                    .position(|b| !b.is_ascii_whitespace())
                    .map(|p| next_i + p);
                if let Some(op_idx) = after {
                    if block[op_idx..].starts_with(b"Tj") {
                        let s = decode_pdf_literal(&lit).trim().to_string();
                        if !s.is_empty() {
                            texts.push(s);
                        }
                    }
                }
                i = next_i;
                continue;
            }
            if block[i] == b'[' {
                if let Some(close_rel) = block[i + 1..].iter().position(|&b| b == b']') {
                    let arr = &block[i + 1..i + 1 + close_rel];
                    let after_idx = i + 1 + close_rel + 1;
                    let after = block[after_idx..]
                        .iter()
                        .position(|b| !b.is_ascii_whitespace())
                        .map(|p| after_idx + p);
                    if let Some(op_idx) = after {
                        if block[op_idx..].starts_with(b"TJ") {
                            let mut combined = String::new();
                            let mut j = 0;
                            while j < arr.len() {
                                if arr[j] == b'(' {
                                    let (lit, nj) = read_pdf_paren_string(arr, j);
                                    combined.push_str(&decode_pdf_literal(&lit));
                                    j = nj;
                                } else {
                                    j += 1;
                                }
                            }
                            let trimmed = combined.trim().to_string();
                            if !trimmed.is_empty() {
                                texts.push(trimmed);
                            }
                        }
                    }
                    i = after_idx;
                    continue;
                }
            }
            i += 1;
        }
        pos = bt_start + et_rel + 2;
    }
    texts.join("\n")
}

fn read_pdf_paren_string(buf: &[u8], open_idx: usize) -> (Vec<u8>, usize) {
    let mut out = Vec::new();
    let mut i = open_idx + 1;
    let mut depth = 1usize;
    while i < buf.len() && depth > 0 {
        if buf[i] == b'\\' && i + 1 < buf.len() {
            out.push(buf[i]);
            out.push(buf[i + 1]);
            i += 2;
            continue;
        }
        if buf[i] == b'(' {
            depth += 1;
            out.push(buf[i]);
        } else if buf[i] == b')' {
            depth -= 1;
            if depth > 0 {
                out.push(buf[i]);
            }
        } else {
            out.push(buf[i]);
        }
        i += 1;
    }
    (out, i)
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn extract_pdf_info_field(data: &[u8], key: &[u8]) -> String {
    let Some(kpos) = find_subslice(data, key) else {
        return String::new();
    };
    let rest = &data[kpos + key.len()..];
    if let Some(open_rel) = rest.iter().position(|&b| b == b'(') {
        let (lit, _) = read_pdf_paren_string(rest, open_rel);
        return decode_pdf_literal(&lit).trim().to_string();
    }
    String::new()
}

pub struct SecureDocumentReader {
    allowed_root: Option<PathBuf>,
    max_file_bytes: u64,
    max_epub_entries: usize,
    max_epub_uncompressed_bytes: u64,
}

impl Default for SecureDocumentReader {
    fn default() -> Self {
        Self::new(None)
    }
}

impl SecureDocumentReader {
    pub fn new(allowed_root: Option<&Path>) -> Self {
        Self {
            allowed_root: allowed_root.and_then(|p| fs::canonicalize(p).ok()),
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_epub_entries: DEFAULT_MAX_EPUB_ENTRIES,
            max_epub_uncompressed_bytes: DEFAULT_MAX_EPUB_UNCOMPRESSED_BYTES,
        }
    }

    pub fn with_max_file_bytes(mut self, max_bytes: u64) -> Self {
        self.max_file_bytes = max_bytes;
        self
    }

    pub fn validate_path(&self, path: &Path) -> Result<(PathBuf, BookFormat), GenesisError> {
        let resolved = fs::canonicalize(path).map_err(|e| {
            GenesisError::MalformedDocument(format!("Cannot resolve path {}: {e}", path.display()))
        })?;

        if let Some(ref root) = self.allowed_root {
            if !resolved.starts_with(root) {
                return Err(GenesisError::SecurityViolation(format!(
                    "Path outside allowed root: {}",
                    path.display()
                )));
            }
        }

        let meta = fs::metadata(&resolved).map_err(|e| {
            GenesisError::MalformedDocument(format!("Cannot stat {}: {e}", resolved.display()))
        })?;
        if !meta.is_file() {
            return Err(GenesisError::MalformedDocument(format!(
                "Not a regular file: {}",
                resolved.display()
            )));
        }

        let ext = resolved
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default();
        let fmt = BookFormat::from_extension(ext).ok_or_else(|| {
            GenesisError::UnsupportedFormat(format!("Unsupported format '.{ext}'"))
        })?;

        let size = meta.len();
        if size == 0 {
            return Err(GenesisError::MalformedDocument(format!(
                "Document is empty: {}",
                resolved.display()
            )));
        }
        if size > self.max_file_bytes {
            return Err(GenesisError::SecurityViolation(format!(
                "File size {size} exceeds limit {} bytes",
                self.max_file_bytes
            )));
        }

        Ok((resolved, fmt))
    }

    pub fn read_metadata(&self, path: &Path) -> Result<BookMetadata, GenesisError> {
        let (resolved, fmt) = self.validate_path(path)?;
        let sha256 = compute_file_sha256(&resolved)?;
        let file_size_bytes = fs::metadata(&resolved)
            .map_err(|e| GenesisError::MalformedDocument(e.to_string()))?
            .len();
        let book_id = sha256[..16].to_string();
        let default_title = resolved
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Untitled")
            .replace('_', " ")
            .trim()
            .to_string();

        match fmt {
            BookFormat::Txt | BookFormat::Md => {
                let file = File::open(&resolved)
                    .map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
                let reader = BufReader::new(file);
                let mut title = default_title.clone();
                let mut author = "Unknown".to_string();
                let mut chapters = 0usize;

                for (i, line_res) in reader.lines().enumerate() {
                    let line =
                        line_res.map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
                    let s = line.trim();
                    if i < 20 && title == default_title {
                        if let Some(h) = s.strip_prefix("# ") {
                            title = h.trim().to_string();
                        }
                    }
                    if i < 20 && s.to_ascii_lowercase().starts_with("author:") {
                        if let Some((_, a)) = s.split_once(':') {
                            let a_trim = a.trim();
                            if !a_trim.is_empty() {
                                author = a_trim.to_string();
                            }
                        }
                    }
                    if is_chapter_heading(s) {
                        chapters += 1;
                    }
                }
                Ok(BookMetadata {
                    book_id,
                    sha256,
                    title,
                    author,
                    format: fmt,
                    file_size_bytes,
                    total_pages: None,
                    total_chapters: chapters.max(1),
                })
            }
            BookFormat::Epub => {
                let (title, author, spine) = self.inspect_epub(&resolved)?;
                Ok(BookMetadata {
                    book_id,
                    sha256,
                    title: if title.is_empty() {
                        default_title
                    } else {
                        title
                    },
                    author: if author.is_empty() {
                        "Unknown".into()
                    } else {
                        author
                    },
                    format: BookFormat::Epub,
                    file_size_bytes,
                    total_pages: None,
                    total_chapters: spine.len(),
                })
            }
            BookFormat::Pdf => {
                let (title, author, streams) = self.inspect_pdf(&resolved)?;
                let n_pages = streams.len();
                Ok(BookMetadata {
                    book_id,
                    sha256,
                    title: if title.is_empty() {
                        default_title
                    } else {
                        title
                    },
                    author: if author.is_empty() {
                        "Unknown".into()
                    } else {
                        author
                    },
                    format: BookFormat::Pdf,
                    file_size_bytes,
                    total_pages: Some(n_pages),
                    total_chapters: n_pages,
                })
            }
        }
    }

    pub fn read_sections<F>(
        &self,
        path: &Path,
        mut on_progress: Option<F>,
    ) -> Result<Vec<BookSection>, GenesisError>
    where
        F: FnMut(IngestionProgress),
    {
        let (resolved, fmt) = self.validate_path(path)?;
        match fmt {
            BookFormat::Txt | BookFormat::Md => {
                self.read_text_sections(&resolved, &mut on_progress)
            }
            BookFormat::Epub => self.read_epub_sections(&resolved, &mut on_progress),
            BookFormat::Pdf => self.read_pdf_sections(&resolved, &mut on_progress),
        }
    }

    fn read_text_sections<F>(
        &self,
        resolved: &Path,
        on_progress: &mut Option<F>,
    ) -> Result<Vec<BookSection>, GenesisError>
    where
        F: FnMut(IngestionProgress),
    {
        let total_bytes = fs::metadata(resolved)
            .map_err(|e| GenesisError::MalformedDocument(e.to_string()))?
            .len();
        let file =
            File::open(resolved).map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
        let reader = BufReader::new(file);

        let mut sections = Vec::new();
        let mut bytes_read = 0u64;
        let mut sec_idx = 0usize;
        let mut cur_title = resolved
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Section")
            .to_string();
        let mut buf: Vec<String> = Vec::new();

        for line_res in reader.lines() {
            let line = line_res.map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
            bytes_read += line.len() as u64 + 1;
            let stripped = line.trim();
            if is_chapter_heading(stripped) {
                if !buf.is_empty() {
                    let text = buf.join("\n").trim().to_string();
                    buf.clear();
                    if !text.is_empty() {
                        let char_count = text.chars().count();
                        sections.push(BookSection {
                            section_index: sec_idx,
                            title: cur_title.clone(),
                            page_number: None,
                            text,
                            char_count,
                        });
                        sec_idx += 1;
                        if let Some(cb) = on_progress.as_mut() {
                            cb(IngestionProgress {
                                processed_units: bytes_read.min(total_bytes),
                                total_units: Some(total_bytes),
                                percent: Some(
                                    (100.0 * bytes_read as f64 / total_bytes as f64).min(100.0),
                                ),
                            });
                        }
                    }
                }
                let heading = stripped.trim_start_matches('#').trim();
                if !heading.is_empty() {
                    cur_title = heading.to_string();
                }
            } else {
                buf.push(line);
            }
        }

        if !buf.is_empty() {
            let text = buf.join("\n").trim().to_string();
            if !text.is_empty() {
                let char_count = text.chars().count();
                sections.push(BookSection {
                    section_index: sec_idx,
                    title: cur_title,
                    page_number: None,
                    text,
                    char_count,
                });
            }
        }
        if let Some(cb) = on_progress.as_mut() {
            cb(IngestionProgress {
                processed_units: total_bytes,
                total_units: Some(total_bytes),
                percent: Some(100.0),
            });
        }
        Ok(sections)
    }

    fn inspect_epub(&self, resolved: &Path) -> Result<(String, String, Vec<String>), GenesisError> {
        let file =
            File::open(resolved).map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
        let mut archive = ZipArchive::new(file)
            .map_err(|e| GenesisError::MalformedDocument(format!("Invalid EPUB archive: {e}")))?;

        if archive.len() > self.max_epub_entries {
            return Err(GenesisError::SecurityViolation(format!(
                "EPUB entry count {} exceeds limit {}",
                archive.len(),
                self.max_epub_entries
            )));
        }

        let mut total_uncomp = 0u64;
        for i in 0..archive.len() {
            let entry = archive
                .by_index(i)
                .map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
            validate_zip_member_name(entry.name())?;
            total_uncomp = total_uncomp.saturating_add(entry.size());
            if total_uncomp > self.max_epub_uncompressed_bytes {
                return Err(GenesisError::SecurityViolation(
                    "EPUB uncompressed size exceeds safety limit".into(),
                ));
            }
        }

        let container_xml = {
            let mut f = archive.by_name("META-INF/container.xml").map_err(|_| {
                GenesisError::MalformedDocument("EPUB missing META-INF/container.xml".into())
            })?;
            let mut s = String::new();
            f.read_to_string(&mut s)
                .map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
            s
        };

        let opf_path = extract_rootfile_path(&container_xml).ok_or_else(|| {
            GenesisError::MalformedDocument("EPUB container.xml missing rootfile".into())
        })?;
        validate_zip_member_name(&opf_path)?;

        let opf_xml = {
            let mut f = archive.by_name(&opf_path).map_err(|_| {
                GenesisError::MalformedDocument(format!("EPUB missing OPF: {opf_path}"))
            })?;
            let mut s = String::new();
            f.read_to_string(&mut s)
                .map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
            s
        };

        parse_opf(&opf_xml, Path::new(&opf_path).parent())
    }

    fn read_epub_sections<F>(
        &self,
        resolved: &Path,
        on_progress: &mut Option<F>,
    ) -> Result<Vec<BookSection>, GenesisError>
    where
        F: FnMut(IngestionProgress),
    {
        let (_, _, spine) = self.inspect_epub(resolved)?;
        let total = spine.len() as u64;
        let file =
            File::open(resolved).map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
        let mut archive =
            ZipArchive::new(file).map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;

        let mut sections = Vec::new();
        for (idx, member) in spine.iter().enumerate() {
            if let Ok(mut entry) = archive.by_name(member) {
                let mut raw_html = String::new();
                entry
                    .read_to_string(&mut raw_html)
                    .map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
                let (text, headings) = extract_html_text(&raw_html);
                let title = headings
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| format!("Chapter {}", idx + 1));
                if let Some(cb) = on_progress.as_mut() {
                    cb(IngestionProgress {
                        processed_units: (idx + 1) as u64,
                        total_units: Some(total),
                        percent: Some(100.0 * (idx + 1) as f64 / total as f64),
                    });
                }
                if !text.is_empty() {
                    let char_count = text.chars().count();
                    sections.push(BookSection {
                        section_index: idx,
                        title,
                        page_number: None,
                        text,
                        char_count,
                    });
                }
            }
        }
        Ok(sections)
    }

    fn inspect_pdf(&self, resolved: &Path) -> Result<(String, String, Vec<Vec<u8>>), GenesisError> {
        let data =
            fs::read(resolved).map_err(|e| GenesisError::MalformedDocument(e.to_string()))?;
        if !data.starts_with(b"%PDF-") {
            return Err(GenesisError::MalformedDocument(format!(
                "Invalid PDF header: {}",
                resolved.display()
            )));
        }

        let title = extract_pdf_info_field(&data, b"/Title");
        let author = extract_pdf_info_field(&data, b"/Author");

        let mut streams = Vec::new();
        let mut pos = 0usize;
        while let Some(obj_rel) = find_subslice(&data[pos..], b" obj") {
            let obj_start = pos + obj_rel + 4;
            let Some(endobj_rel) = find_subslice(&data[obj_start..], b"endobj") else {
                break;
            };
            let body = &data[obj_start..obj_start + endobj_rel];
            if let Some(stream_rel) = find_subslice(body, b"stream") {
                let mut s_start = stream_rel + 6;
                if body[s_start..].starts_with(b"\r\n") {
                    s_start += 2;
                } else if body[s_start..].starts_with(b"\n") {
                    s_start += 1;
                }
                if let Some(endstream_rel) = find_subslice(&body[s_start..], b"endstream") {
                    let mut s_end = s_start + endstream_rel;
                    if s_end >= 2 && &body[s_end - 2..s_end] == b"\r\n" {
                        s_end -= 2;
                    } else if s_end >= 1 && body[s_end - 1] == b'\n' {
                        s_end -= 1;
                    }
                    let raw_stream = &body[s_start..s_end];
                    let decoded = if find_subslice(&body[..stream_rel], b"/FlateDecode").is_some() {
                        let mut dec = ZlibDecoder::new(raw_stream);
                        let mut out = Vec::new();
                        dec.read_to_end(&mut out).map_err(|_| {
                            GenesisError::MalformedDocument(
                                "Corrupted FlateDecode stream in PDF".into(),
                            )
                        })?;
                        out
                    } else {
                        raw_stream.to_vec()
                    };
                    if find_subslice(&decoded, b"BT").is_some()
                        && find_subslice(&decoded, b"ET").is_some()
                    {
                        streams.push(decoded);
                    }
                }
            }
            pos = obj_start + endobj_rel + 6;
        }

        if streams.is_empty() {
            return Err(GenesisError::MalformedDocument(
                "PDF contains no extractable text streams".into(),
            ));
        }

        Ok((title, author, streams))
    }

    fn read_pdf_sections<F>(
        &self,
        resolved: &Path,
        on_progress: &mut Option<F>,
    ) -> Result<Vec<BookSection>, GenesisError>
    where
        F: FnMut(IngestionProgress),
    {
        let (_, _, streams) = self.inspect_pdf(resolved)?;
        let total = streams.len() as u64;
        let mut sections = Vec::new();
        for (idx, raw_stream) in streams.iter().enumerate() {
            let text = extract_pdf_text_from_stream(raw_stream);
            if let Some(cb) = on_progress.as_mut() {
                cb(IngestionProgress {
                    processed_units: (idx + 1) as u64,
                    total_units: Some(total),
                    percent: Some(100.0 * (idx + 1) as f64 / total as f64),
                });
            }
            if !text.is_empty() {
                let char_count = text.chars().count();
                sections.push(BookSection {
                    section_index: idx,
                    title: format!("Page {}", idx + 1),
                    page_number: Some(idx + 1),
                    text,
                    char_count,
                });
            }
        }
        Ok(sections)
    }
}

fn extract_rootfile_path(container_xml: &str) -> Option<String> {
    let mut reader = XmlReader::from_str(container_xml);
    loop {
        match reader.read_event() {
            Ok(Event::Empty(e)) | Ok(Event::Start(e)) => {
                let name = String::from_utf8_lossy(e.name().as_ref()).to_ascii_lowercase();
                if name.ends_with("rootfile") {
                    for attr in e.attributes().flatten() {
                        if attr.key.as_ref() == b"full-path" {
                            return Some(String::from_utf8_lossy(&attr.value).into_owned());
                        }
                    }
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
    None
}

fn parse_opf(
    opf_xml: &str,
    opf_dir: Option<&Path>,
) -> Result<(String, String, Vec<String>), GenesisError> {
    let mut reader = XmlReader::from_str(opf_xml);
    let mut title = String::new();
    let mut author = String::new();
    let mut in_title = false;
    let mut in_creator = false;
    let mut manifest: HashMap<String, String> = HashMap::new();
    let mut spine: Vec<String> = Vec::new();

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                let name = String::from_utf8_lossy(e.name().as_ref()).to_ascii_lowercase();
                if name.ends_with("title") {
                    in_title = true;
                } else if name.ends_with("creator") {
                    in_creator = true;
                } else if name.ends_with("item") {
                    record_manifest_item(&e, opf_dir, &mut manifest)?;
                } else if name.ends_with("itemref") {
                    record_spine_item(&e, &manifest, &mut spine);
                }
            }
            Ok(Event::Empty(e)) => {
                let name = String::from_utf8_lossy(e.name().as_ref()).to_ascii_lowercase();
                if name.ends_with("item") {
                    record_manifest_item(&e, opf_dir, &mut manifest)?;
                } else if name.ends_with("itemref") {
                    record_spine_item(&e, &manifest, &mut spine);
                }
            }
            Ok(Event::Text(e)) => {
                if in_title {
                    if let Ok(t) = e.unescape() {
                        title.push_str(&t);
                    }
                } else if in_creator {
                    if let Ok(t) = e.unescape() {
                        author.push_str(&t);
                    }
                }
            }
            Ok(Event::End(e)) => {
                let name = String::from_utf8_lossy(e.name().as_ref()).to_ascii_lowercase();
                if name.ends_with("title") {
                    in_title = false;
                } else if name.ends_with("creator") {
                    in_creator = false;
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }

    if spine.is_empty() {
        return Err(GenesisError::MalformedDocument(
            "EPUB spine contains no readable chapters".into(),
        ));
    }

    Ok((title.trim().to_string(), author.trim().to_string(), spine))
}

fn record_manifest_item(
    e: &quick_xml::events::BytesStart<'_>,
    opf_dir: Option<&Path>,
    manifest: &mut HashMap<String, String>,
) -> Result<(), GenesisError> {
    let mut id = None;
    let mut href = None;
    for attr in e.attributes().flatten() {
        match attr.key.as_ref() {
            b"id" => id = Some(String::from_utf8_lossy(&attr.value).into_owned()),
            b"href" => href = Some(String::from_utf8_lossy(&attr.value).into_owned()),
            _ => {}
        }
    }
    if let (Some(iid), Some(h)) = (id, href) {
        let full = match opf_dir {
            Some(d) if !d.as_os_str().is_empty() => format!("{}/{}", d.to_string_lossy(), h),
            _ => h,
        };
        validate_zip_member_name(&full)?;
        manifest.insert(iid, full);
    }
    Ok(())
}

fn record_spine_item(
    e: &quick_xml::events::BytesStart<'_>,
    manifest: &HashMap<String, String>,
    spine: &mut Vec<String>,
) {
    for attr in e.attributes().flatten() {
        if attr.key.as_ref() == b"idref" {
            let idref = String::from_utf8_lossy(&attr.value).into_owned();
            if let Some(path) = manifest.get(&idref) {
                spine.push(path.clone());
            }
        }
    }
}
