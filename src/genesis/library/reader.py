"""Secure, incremental document reader for PDF, EPUB, TXT, and Markdown."""

from __future__ import annotations

import hashlib
import re
import zipfile
import zlib
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterator
from xml.etree import ElementTree as ET

SUPPORTED_FORMATS = {".pdf": "pdf", ".epub": "epub", ".txt": "txt", ".md": "md", ".markdown": "md"}
DEFAULT_MAX_FILE_BYTES = 50 * 1024 * 1024  # 50 MiB
DEFAULT_MAX_EPUB_ENTRIES = 2000
DEFAULT_MAX_EPUB_UNCOMPRESSED_BYTES = 100 * 1024 * 1024  # 100 MiB


class SecurityError(ValueError):
    """Raised when a document violates sandbox or archive security limits."""


class MalformedDocumentError(ValueError):
    """Raised when a document cannot be safely parsed."""


class UnsupportedFormatError(ValueError):
    """Raised when a file extension is not in the supported format allowlist."""


@dataclass(frozen=True)
class BookMetadata:
    book_id: str
    sha256: str
    title: str
    author: str
    format: str
    file_size_bytes: int
    total_pages: int | None
    total_chapters: int


@dataclass(frozen=True)
class BookSection:
    section_index: int
    title: str
    page_number: int | None
    text: str
    char_count: int


@dataclass(frozen=True)
class IngestionProgress:
    processed_units: int
    total_units: int | None
    percent: float | None


def compute_file_sha256(path: str | Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hash streaming in fixed-size chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


class _HTMLTextExtractor(HTMLParser):
    """Minimal stdlib HTML/XHTML text extractor ignoring scripts and styles."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []
        self.headings: list[str] = []
        self._in_heading = False
        self._heading_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "head"):
            self._skip_depth += 1
        elif t in ("h1", "h2", "h3") and self._skip_depth == 0:
            self._in_heading = True
            self._heading_buf = []
        elif t in ("p", "div", "br", "li", "tr") and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "head") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t in ("h1", "h2", "h3") and self._in_heading:
            self._in_heading = False
            heading = "".join(self._heading_buf).strip()
            if heading:
                self.headings.append(heading)
            self._parts.append("\n")
        elif t in ("p", "div", "li") and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        self._parts.append(data)
        if self._in_heading:
            self._heading_buf.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        return "\n".join(ln for ln in lines if ln)


def _validate_zip_member_name(name: str) -> None:
    if name.startswith("/") or name.startswith("\\") or ".." in Path(name).parts:
        raise SecurityError(f"Unsafe archive entry path: {name!r}")


def _decode_pdf_literal(raw: bytes) -> str:
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        b = raw[i]
        if b == 0x5C and i + 1 < n:  # backslash escape
            nxt = raw[i + 1]
            if nxt in (0x6E,):  # \n
                out.append(0x0A)
                i += 2
                continue
            if nxt in (0x72,):  # \r
                out.append(0x0D)
                i += 2
                continue
            if nxt in (0x74,):  # \t
                out.append(0x09)
                i += 2
                continue
            if nxt in (0x28, 0x29, 0x5C):
                out.append(nxt)
                i += 2
                continue
        out.append(b)
        i += 1
    return out.decode("utf-8", errors="replace")


def _extract_pdf_text_from_stream(stream_bytes: bytes) -> str:
    """Extract text from PDF content stream BT...ET operators."""
    texts: list[str] = []
    for bt_match in re.finditer(rb"BT(.*?)ET", stream_bytes, flags=re.DOTALL):
        block = bt_match.group(1)
        # Match literal strings (...) followed by Tj or inside [...] TJ
        for m in re.finditer(rb"\((?:\\.|[^\\()])*\)\s*Tj|\[(.*?)\]\s*TJ", block, flags=re.DOTALL):
            if m.group(1) is not None:
                parts = [
                    _decode_pdf_literal(sub.group(0)[1:-1])
                    for sub in re.finditer(rb"\((?:\\.|[^\\()])*\)", m.group(1), flags=re.DOTALL)
                ]
                joined = "".join(parts).strip()
                if joined:
                    texts.append(joined)
            else:
                lit = m.group(0)
                end_paren = lit.rfind(b")")
                if end_paren > 1:
                    val = _decode_pdf_literal(lit[1:end_paren]).strip()
                    if val:
                        texts.append(val)
    return "\n".join(texts)


class SecureDocumentReader:
    """Incremental, sandbox-safe reader for PDF, EPUB, TXT, and Markdown."""

    def __init__(
        self,
        *,
        allowed_root: str | Path | None = None,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        max_epub_entries: int = DEFAULT_MAX_EPUB_ENTRIES,
        max_epub_uncompressed_bytes: int = DEFAULT_MAX_EPUB_UNCOMPRESSED_BYTES,
    ) -> None:
        self.allowed_root = Path(allowed_root).resolve() if allowed_root is not None else None
        self.max_file_bytes = max_file_bytes
        self.max_epub_entries = max_epub_entries
        self.max_epub_uncompressed_bytes = max_epub_uncompressed_bytes

    def validate_path(self, path: str | Path) -> tuple[Path, str]:
        p = Path(path)
        if p.is_symlink():
            resolved = p.resolve()
            if self.allowed_root is not None:
                try:
                    resolved.relative_to(self.allowed_root)
                except ValueError as exc:
                    raise SecurityError(f"Symlink escapes allowed root: {path}") from exc
        else:
            resolved = p.resolve()

        if self.allowed_root is not None:
            try:
                resolved.relative_to(self.allowed_root)
            except ValueError as exc:
                raise SecurityError(f"Path outside allowed root: {path}") from exc

        if not resolved.exists() or not resolved.is_file():
            raise MalformedDocumentError(f"File does not exist or is not a regular file: {path}")

        ext = resolved.suffix.lower()
        if ext not in SUPPORTED_FORMATS:
            raise UnsupportedFormatError(f"Unsupported format {ext!r}; supported: {sorted(SUPPORTED_FORMATS)}")

        size = resolved.stat().st_size
        if size == 0:
            raise MalformedDocumentError(f"Document is empty: {path}")
        if size > self.max_file_bytes:
            raise SecurityError(f"File size {size} exceeds limit {self.max_file_bytes} bytes")

        return resolved, SUPPORTED_FORMATS[ext]

    def read_metadata(self, path: str | Path) -> BookMetadata:
        resolved, fmt = self.validate_path(path)
        sha = compute_file_sha256(resolved)
        size = resolved.stat().st_size
        book_id = sha[:16]

        if fmt in ("txt", "md"):
            title = resolved.stem.replace("_", " ").strip() or resolved.name
            author = "Unknown"
            chapters = 0
            with resolved.open("r", encoding="utf-8", errors="replace") as f:
                for i, line in enumerate(f):
                    s = line.strip()
                    if i < 20 and s.startswith("# ") and title == (resolved.stem.replace("_", " ").strip() or resolved.name):
                        title = s[2:].strip()
                    if i < 20 and s.lower().startswith("author:"):
                        author = s.split(":", 1)[1].strip() or "Unknown"
                    if s.startswith("#") or re.match(r"^chapter\s+\d+", s, re.IGNORECASE):
                        chapters += 1
            return BookMetadata(
                book_id=book_id,
                sha256=sha,
                title=title,
                author=author,
                format=fmt,
                file_size_bytes=size,
                total_pages=None,
                total_chapters=max(1, chapters),
            )

        if fmt == "epub":
            title, author, spine_paths = self._inspect_epub(resolved)
            return BookMetadata(
                book_id=book_id,
                sha256=sha,
                title=title or resolved.stem,
                author=author or "Unknown",
                format="epub",
                file_size_bytes=size,
                total_pages=None,
                total_chapters=len(spine_paths),
            )

        # PDF
        title, author, page_streams = self._inspect_pdf(resolved)
        return BookMetadata(
            book_id=book_id,
            sha256=sha,
            title=title or resolved.stem,
            author=author or "Unknown",
            format="pdf",
            file_size_bytes=size,
            total_pages=len(page_streams),
            total_chapters=len(page_streams),
        )

    def iter_sections(
        self,
        path: str | Path,
        on_progress: Callable[[IngestionProgress], None] | None = None,
    ) -> Iterator[BookSection]:
        resolved, fmt = self.validate_path(path)
        if fmt in ("txt", "md"):
            yield from self._iter_text_sections(resolved, on_progress=on_progress)
        elif fmt == "epub":
            yield from self._iter_epub_sections(resolved, on_progress=on_progress)
        else:
            yield from self._iter_pdf_sections(resolved, on_progress=on_progress)

    def _iter_text_sections(
        self,
        resolved: Path,
        on_progress: Callable[[IngestionProgress], None] | None = None,
    ) -> Iterator[BookSection]:
        total_bytes = resolved.stat().st_size
        bytes_read = 0
        sec_idx = 0
        cur_title = resolved.stem
        buf: list[str] = []

        def _flush() -> BookSection | None:
            nonlocal sec_idx
            text = "\n".join(buf).strip()
            buf.clear()
            if not text:
                return None
            sec = BookSection(
                section_index=sec_idx,
                title=cur_title,
                page_number=None,
                text=text,
                char_count=len(text),
            )
            sec_idx += 1
            return sec

        with resolved.open("r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                bytes_read += len(raw_line.encode("utf-8", errors="replace"))
                s = raw_line.rstrip("\r\n")
                stripped = s.strip()
                is_heading = stripped.startswith("#") or bool(re.match(r"^chapter\s+\d+", stripped, re.IGNORECASE))
                if is_heading and buf:
                    emitted = _flush()
                    if emitted is not None:
                        if on_progress is not None:
                            on_progress(IngestionProgress(bytes_read, total_bytes, min(100.0, 100.0 * bytes_read / total_bytes)))
                        yield emitted
                    cur_title = stripped.lstrip("#").strip() or cur_title
                elif is_heading and not buf:
                    cur_title = stripped.lstrip("#").strip() or cur_title
                else:
                    buf.append(s)

        emitted = _flush()
        if emitted is not None:
            if on_progress is not None:
                on_progress(IngestionProgress(total_bytes, total_bytes, 100.0))
            yield emitted

    def _inspect_epub(self, resolved: Path) -> tuple[str, str, list[str]]:
        try:
            zf = zipfile.ZipFile(resolved, "r")
        except zipfile.BadZipFile as exc:
            raise MalformedDocumentError(f"Invalid EPUB archive: {resolved.name}") from exc

        with zf:
            infos = zf.infolist()
            if len(infos) > self.max_epub_entries:
                raise SecurityError(f"EPUB entry count {len(infos)} exceeds limit {self.max_epub_entries}")
            total_uncomp = 0
            for info in infos:
                _validate_zip_member_name(info.filename)
                total_uncomp += info.file_size
                if total_uncomp > self.max_epub_uncompressed_bytes:
                    raise SecurityError("EPUB uncompressed size exceeds safety limit")

            if "META-INF/container.xml" not in zf.namelist():
                raise MalformedDocumentError("EPUB missing META-INF/container.xml")

            container_xml = ET.fromstring(zf.read("META-INF/container.xml"))
            rootfile_el = container_xml.find(".//{*}rootfile")
            if rootfile_el is None or not rootfile_el.attrib.get("full-path"):
                raise MalformedDocumentError("EPUB container.xml missing rootfile")
            opf_path = rootfile_el.attrib["full-path"]
            _validate_zip_member_name(opf_path)
            if opf_path not in zf.namelist():
                raise MalformedDocumentError(f"EPUB missing OPF: {opf_path}")

            opf_xml = ET.fromstring(zf.read(opf_path))
            title_el = opf_xml.find(".//{http://purl.org/dc/elements/1.1/}title")
            author_el = opf_xml.find(".//{http://purl.org/dc/elements/1.1/}creator")
            title = title_el.text.strip() if title_el is not None and title_el.text else ""
            author = author_el.text.strip() if author_el is not None and author_el.text else ""

            opf_dir = Path(opf_path).parent
            manifest: dict[str, str] = {}
            for item in opf_xml.findall(".//{*}manifest/{*}item"):
                iid = item.attrib.get("id")
                href = item.attrib.get("href")
                if iid and href:
                    full_href = str((opf_dir / href).as_posix()) if str(opf_dir) != "." else href
                    _validate_zip_member_name(full_href)
                    manifest[iid] = full_href

            spine_paths: list[str] = []
            for itemref in opf_xml.findall(".//{*}spine/{*}itemref"):
                idref = itemref.attrib.get("idref")
                if idref and idref in manifest:
                    spine_paths.append(manifest[idref])

            if not spine_paths:
                raise MalformedDocumentError("EPUB spine contains no readable chapters")
            return title, author, spine_paths

    def _iter_epub_sections(
        self,
        resolved: Path,
        on_progress: Callable[[IngestionProgress], None] | None = None,
    ) -> Iterator[BookSection]:
        _, _, spine_paths = self._inspect_epub(resolved)
        total = len(spine_paths)
        with zipfile.ZipFile(resolved, "r") as zf:
            for idx, member in enumerate(spine_paths):
                if member not in zf.namelist():
                    continue
                raw_html = zf.read(member).decode("utf-8", errors="replace")
                parser = _HTMLTextExtractor()
                parser.feed(raw_html)
                parser.close()
                text = parser.get_text()
                sec_title = parser.headings[0] if parser.headings else f"Chapter {idx + 1}"
                if on_progress is not None:
                    on_progress(IngestionProgress(idx + 1, total, 100.0 * (idx + 1) / total))
                if text:
                    yield BookSection(
                        section_index=idx,
                        title=sec_title,
                        page_number=None,
                        text=text,
                        char_count=len(text),
                    )

    def _inspect_pdf(self, resolved: Path) -> tuple[str, str, list[bytes]]:
        data = resolved.read_bytes()
        if not data.startswith(b"%PDF-"):
            raise MalformedDocumentError(f"Invalid PDF header: {resolved.name}")

        title = ""
        author = ""
        m_title = re.search(rb"/Title\s*\(([^()]*)\)", data)
        if m_title:
            title = _decode_pdf_literal(m_title.group(1)).strip()
        m_author = re.search(rb"/Author\s*\(([^()]*)\)", data)
        if m_author:
            author = _decode_pdf_literal(m_author.group(1)).strip()

        streams: list[bytes] = []
        for m in re.finditer(rb"(\d+)\s+\d+\s+obj(.*?)endobj", data, flags=re.DOTALL):
            body = m.group(2)
            sm = re.search(rb"stream\r?\n(.*?)\r?\nendstream", body, flags=re.DOTALL)
            if sm is None:
                continue
            raw_stream = sm.group(1)
            if b"/FlateDecode" in body:
                try:
                    raw_stream = zlib.decompress(raw_stream)
                except zlib.error as exc:
                    raise MalformedDocumentError("Corrupted FlateDecode stream in PDF") from exc
            if b"BT" in raw_stream and b"ET" in raw_stream:
                streams.append(raw_stream)

        if not streams:
            raise MalformedDocumentError("PDF contains no extractable text streams")
        return title, author, streams

    def _iter_pdf_sections(
        self,
        resolved: Path,
        on_progress: Callable[[IngestionProgress], None] | None = None,
    ) -> Iterator[BookSection]:
        _, _, streams = self._inspect_pdf(resolved)
        total = len(streams)
        for idx, raw_stream in enumerate(streams):
            text = _extract_pdf_text_from_stream(raw_stream)
            if on_progress is not None:
                on_progress(IngestionProgress(idx + 1, total, 100.0 * (idx + 1) / total))
            if text:
                yield BookSection(
                    section_index=idx,
                    title=f"Page {idx + 1}",
                    page_number=idx + 1,
                    text=text,
                    char_count=len(text),
                )
