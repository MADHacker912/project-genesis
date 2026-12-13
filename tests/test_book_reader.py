"""Tests for Phase 5 M1.1 SecureDocumentReader (PDF, EPUB, TXT, Markdown)."""

from __future__ import annotations

import zipfile
import zlib
from pathlib import Path

import pytest

from genesis.library.reader import (
    MalformedDocumentError,
    SecureDocumentReader,
    SecurityError,
    UnsupportedFormatError,
    compute_file_sha256,
)


def _build_synthetic_pdf(path: Path, pages: list[str], title: str = "Physics Primer", author: str = "A. Scientist", compress: bool = True) -> None:
    objs: list[bytes] = []
    objs.append(f"1 0 obj\n<< /Title ({title}) /Author ({author}) >>\nendobj\n".encode("utf-8"))
    for idx, text in enumerate(pages, start=2):
        stream_body = f"BT\n/F1 12 Tf\n72 720 Td\n({text}) Tj\nET".encode("utf-8")
        if compress:
            comp = zlib.compress(stream_body)
            obj = (
                f"{idx} 0 obj\n<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n".encode("utf-8")
                + comp
                + b"\nendstream\nendobj\n"
            )
        else:
            obj = (
                f"{idx} 0 obj\n<< /Length {len(stream_body)} >>\nstream\n".encode("utf-8")
                + stream_body
                + b"\nendstream\nendobj\n"
            )
        objs.append(obj)
    path.write_bytes(b"%PDF-1.4\n" + b"".join(objs) + b"%%EOF\n")


def _build_synthetic_epub(path: Path, chapters: list[tuple[str, str]], title: str = "Optics Notes", author: str = "E. Researcher") -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        manifest_items = "\n".join(
            f'<item id="ch{i}" href="ch{i}.xhtml" media-type="application/xhtml+xml"/>'
            for i in range(len(chapters))
        )
        spine_items = "\n".join(f'<itemref idref="ch{i}"/>' for i in range(len(chapters)))
        zf.writestr(
            "OEBPS/content.opf",
            f'<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
            f'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            f'<dc:title>{title}</dc:title><dc:creator>{author}</dc:creator></metadata>'
            f'<manifest>{manifest_items}</manifest><spine>{spine_items}</spine></package>',
        )
        for i, (ch_title, body) in enumerate(chapters):
            zf.writestr(
                f"OEBPS/ch{i}.xhtml",
                f"<html><head><title>{ch_title}</title><style>body{{color:black;}}</style></head>"
                f"<body><h1>{ch_title}</h1><p>{body}</p></body></html>",
            )


def test_pdf_extraction_metadata_and_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "physics.pdf"
    _build_synthetic_pdf(
        pdf_path,
        pages=["Newton First Law inertia.", "Newton Second Law F equals ma."],
        title="Classical Mechanics",
        author="Isaac Test",
        compress=True,
    )
    reader = SecureDocumentReader(allowed_root=tmp_path)
    meta = reader.read_metadata(pdf_path)
    assert meta.format == "pdf"
    assert meta.title == "Classical Mechanics"
    assert meta.author == "Isaac Test"
    assert meta.total_pages == 2

    progress_events = []
    sections = list(reader.iter_sections(pdf_path, on_progress=progress_events.append))
    assert len(sections) == 2
    assert sections[0].page_number == 1
    assert "Newton First Law" in sections[0].text
    assert sections[1].page_number == 2
    assert "Newton Second Law" in sections[1].text
    assert progress_events[-1].percent == 100.0


def test_epub_extraction_and_metadata(tmp_path: Path) -> None:
    epub_path = tmp_path / "optics.epub"
    _build_synthetic_epub(
        epub_path,
        chapters=[
            ("Reflection", "Angle of incidence equals angle of reflection."),
            ("Refraction", "Snell law relates angles and refractive indices."),
        ],
    )
    reader = SecureDocumentReader(allowed_root=tmp_path)
    meta = reader.read_metadata(epub_path)
    assert meta.format == "epub"
    assert meta.title == "Optics Notes"
    assert meta.author == "E. Researcher"
    assert meta.total_chapters == 2

    sections = list(reader.iter_sections(epub_path))
    assert len(sections) == 2
    assert sections[0].title == "Reflection"
    assert "incidence" in sections[0].text
    assert sections[1].title == "Refraction"
    assert "Snell" in sections[1].text


def test_txt_and_markdown_incremental_ingestion(tmp_path: Path) -> None:
    md_path = tmp_path / "thermo.md"
    md_path.write_text(
        "# Thermodynamics\nAuthor: S. Carnot\n\n## First Law\nEnergy is conserved.\n\n## Second Law\nEntropy increases.\n",
        encoding="utf-8",
    )
    reader = SecureDocumentReader(allowed_root=tmp_path)
    meta = reader.read_metadata(md_path)
    assert meta.format == "md"
    assert meta.title == "Thermodynamics"
    assert meta.author == "S. Carnot"
    assert meta.total_chapters == 3

    sections = list(reader.iter_sections(md_path))
    assert len(sections) == 3
    assert sections[1].title == "First Law"
    assert "Energy is conserved." in sections[1].text
    assert sections[2].title == "Second Law"
    assert "Entropy increases." in sections[2].text


def test_duplicate_detection_via_sha256(tmp_path: Path) -> None:
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("Force equals mass times acceleration.", encoding="utf-8")
    f2.write_text("Force equals mass times acceleration.", encoding="utf-8")
    assert compute_file_sha256(f1) == compute_file_sha256(f2)


def test_malformed_and_security_restrictions(tmp_path: Path) -> None:
    reader = SecureDocumentReader(allowed_root=tmp_path, max_file_bytes=4096)

    # Unsupported format
    bad_ext = tmp_path / "script.py"
    bad_ext.write_text("print(1)", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        reader.read_metadata(bad_ext)

    # Empty file
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("", encoding="utf-8")
    with pytest.raises(MalformedDocumentError):
        reader.read_metadata(empty_txt)

    # Corrupted PDF
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"NOT_A_PDF")
    with pytest.raises(MalformedDocumentError):
        reader.read_metadata(bad_pdf)

    # Oversized file
    big_txt = tmp_path / "big.txt"
    big_txt.write_text("A" * 5000, encoding="utf-8")
    with pytest.raises(SecurityError):
        reader.read_metadata(big_txt)

    # Zip-slip path traversal inside EPUB
    evil_epub = tmp_path / "evil.epub"
    with zipfile.ZipFile(evil_epub, "w") as zf:
        zf.writestr("../../outside.txt", "pwned")
    with pytest.raises(SecurityError):
        reader.read_metadata(evil_epub)

    # Path outside allowed_root
    outside = tmp_path.parent / "outside_test_file.txt"
    outside.write_text("outside", encoding="utf-8")
    try:
        with pytest.raises(SecurityError):
            reader.read_metadata(outside)
    finally:
        outside.unlink(missing_ok=True)
