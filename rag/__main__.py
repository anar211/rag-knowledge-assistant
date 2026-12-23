"""Index the sample documents: `python -m rag sample_docs/`"""
import sys
from pathlib import Path

from .config import get_settings
from .loaders import SUPPORTED, extract_text
from .service import RagService

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "sample_docs")
svc = RagService(get_settings())
for path in sorted(folder.iterdir()):
    if path.suffix.lower() in SUPPORTED:
        info = svc.ingest(path.stem, extract_text(path.name, path.read_bytes()))
        print(f"{'added' if info['created'] else 'skipped'}: {path.name} ({info['chunks']} chunks)")
