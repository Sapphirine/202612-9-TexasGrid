"""Recompute the frozen research snapshot, keeping build status explicit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parent


def status(state,**fields):
    path=ROOT/'results'/'pipeline_status.json'
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(status=state,utc=datetime.now(timezone.utc).isoformat(),**fields),indent=2),encoding='utf-8')
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    modules=['texasgrid.etl','texasgrid.analysis','texasgrid.markets','texasgrid.evidence','texasgrid.figures']
    if args.download:modules.insert(0,'texasgrid.download')
    (ROOT/'results').mkdir(exist_ok=True)
    status('running')
    try:
        if not args.download:
            import hashlib
            manifest=json.loads((ROOT/'data'/'source_manifest.json').read_text())
            for source in manifest['sources']:
                path=ROOT/'data'/'raw'/source['filename']
                if hashlib.sha256(path.read_bytes()).hexdigest()!=source['sha256']:
                    raise ValueError('Source snapshot checksum differs: '+source['filename'])
        for module in modules:
            subprocess.run([sys.executable,'-m',module],cwd=ROOT,check=True)
    except Exception as error:
        status('failed',reason=str(error))
        raise
    status('complete',modules=modules)


if __name__=='__main__':main()
