"""Load md / txt / html / pdf files as plain text (markdown-style headings)."""
import re
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader


def read_pdf(path):
    # returns [(page_number, text), ...]
    reader = PdfReader(str(path))
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def read_html(path):
    soup = BeautifulSoup(Path(path).read_text(encoding="utf-8"), "html.parser")
    for level in range(1, 7):
        for h in soup.find_all(f"h{level}"):
            h.string = "#" * level + " " + h.get_text(strip=True)
    for tag in soup.find_all(["p", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
        tag.append("\n")
    return [(None, soup.get_text(""))]


def read_text(path):
    return [(None, Path(path).read_text(encoding="utf-8"))]


def load_file(path):
    """Return a dict: metadata + pages [(page_no, text)]."""
    path = Path(path)
    readers = {".pdf": read_pdf, ".html": read_html, ".md": read_text, ".txt": read_text}
    pages = readers[path.suffix.lower()](path)
    all_text = "\n".join(t for _, t in pages)

    # Pull metadata out of the text with simple regexes
    doc_id = re.search(r"KB-[A-Z]+-\d{3}", all_text)
    version = re.search(r"[Vv]ersion\W*(\d+\.\d+)", all_text)
    updated = re.search(r"(?:updated|release date)\W*(\d{4}-\d{2}-\d{2})", all_text, re.I)

    return {
        "doc_id": doc_id.group() if doc_id else path.stem,
        "title": path.stem,
        "version": version.group(1) if version else None,
        "last_updated": updated.group(1) if updated else None,
        "source_path": str(path),
        "source": path.name,          # file name, shown in citations
        "pages": pages,
    }


def load_directory(folder):
    exts = {".pdf", ".html", ".md", ".txt"}
    return [load_file(p) for p in sorted(Path(folder).rglob("*")) if p.suffix.lower() in exts]