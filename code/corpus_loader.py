"""
corpus_loader.py
----------------
Loads and chunks all markdown support documents from the data/ directory.

Each corpus is stored under:
  data/hackerrank/  - HackerRank support articles
  data/claude/      - Claude help center articles
  data/visa/        - Visa consumer support pages

Returns a list of dicts:
  {
    "domain": "hackerrank" | "claude" | "visa",
    "file_path": str,
    "title": str,
    "text": str   (a chunk of ~500 tokens / ~2000 chars)
  }
"""

import os
import re
from pathlib import Path
from typing import List, Dict

# Maximum characters per chunk (approx 500 tokens)
CHUNK_SIZE = 2000
# Overlap between chunks to preserve context
CHUNK_OVERLAP = 200

# Resolve data directory relative to this file's parent
_CODE_DIR = Path(__file__).parent.resolve()
_REPO_ROOT = _CODE_DIR.parent
DATA_DIR = _REPO_ROOT / "data"

DOMAINS = {
    "hackerrank": DATA_DIR / "hackerrank",
    "claude": DATA_DIR / "claude",
    "visa": DATA_DIR / "visa",
}


def _extract_title(text: str, file_path: Path) -> str:
    """Extract title from markdown front-matter or first H1/H2 heading."""
    # Try YAML front-matter title
    fm_match = re.search(r'^title:\s*["\']?(.+?)["\']?\s*$', text, re.MULTILINE | re.IGNORECASE)
    if fm_match:
        return fm_match.group(1).strip()
    # Try first markdown heading
    h_match = re.search(r'^#{1,2}\s+(.+)$', text, re.MULTILINE)
    if h_match:
        return h_match.group(1).strip()
    # Fall back to filename stem
    return file_path.stem.replace("-", " ").replace("_", " ").title()


def _clean_markdown(text: str) -> str:
    """Remove YAML front-matter and reduce noise while keeping content."""
    # Remove YAML front-matter block
    text = re.sub(r'^---\s*\n.*?\n---\s*\n', '', text, flags=re.DOTALL)
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    # Collapse multiple blank lines
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Strip leading/trailing whitespace
    return text.strip()


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks, preferring paragraph boundaries."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:])
            break

        # Try to break at a paragraph or sentence boundary
        # Prefer double-newline break
        break_pos = text.rfind('\n\n', start, end)
        if break_pos == -1 or break_pos <= start:
            # Fall back to single newline
            break_pos = text.rfind('\n', start, end)
        if break_pos == -1 or break_pos <= start:
            # Fall back to space
            break_pos = text.rfind(' ', start, end)
        if break_pos == -1 or break_pos <= start:
            break_pos = end

        chunks.append(text[start:break_pos].strip())
        start = max(break_pos - overlap, start + 1)

    return [c for c in chunks if c.strip()]


def load_corpus() -> List[Dict[str, str]]:
    """
    Load and chunk all markdown files from all domains.

    Returns:
        List of passage dicts with keys: domain, file_path, title, text
    """
    passages = []

    for domain, domain_dir in DOMAINS.items():
        if not domain_dir.exists():
            print(f"[WARNING] Domain directory not found: {domain_dir}")
            continue

        md_files = list(domain_dir.rglob("*.md"))
        if not md_files:
            print(f"[WARNING] No markdown files found in {domain_dir}")
            continue

        print(f"[INFO] Loading {len(md_files)} files for domain: {domain}")

        for md_file in md_files:
            try:
                raw_text = md_file.read_text(encoding="utf-8", errors="ignore")
            except Exception as e:
                print(f"[WARNING] Could not read {md_file}: {e}")
                continue

            title = _extract_title(raw_text, md_file)
            clean_text = _clean_markdown(raw_text)

            if not clean_text:
                continue

            # Prepend title to each chunk for better retrieval signal
            chunks = _chunk_text(clean_text)
            for chunk in chunks:
                # Prepend title only if not already in chunk
                if title.lower() not in chunk[:200].lower():
                    chunk_with_title = f"[{title}]\n{chunk}"
                else:
                    chunk_with_title = chunk

                passages.append({
                    "domain": domain,
                    "file_path": str(md_file.relative_to(_REPO_ROOT)),
                    "title": title,
                    "text": chunk_with_title,
                })

    print(f"[INFO] Total passages loaded: {len(passages)}")
    return passages


if __name__ == "__main__":
    passages = load_corpus()
    for d in ["hackerrank", "claude", "visa"]:
        count = sum(1 for p in passages if p["domain"] == d)
        print(f"  {d}: {count} passages")
