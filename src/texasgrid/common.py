"""Project paths and durable artifact writes."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os

ROOT = Path(os.environ.get('TEXASGRID_HOME',Path(__file__).resolve().parents[2])).resolve()
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'
FIGURES = RESULTS / 'figures'
for directory in (RAW, PROCESSED, RESULTS, FIGURES):
    directory.mkdir(parents=True, exist_ok=True)


def write_json(path, value):
    """Replace a JSON artifact atomically so retries cannot leave partial files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()
