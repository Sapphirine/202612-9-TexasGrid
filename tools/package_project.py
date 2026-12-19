"""Package source and frozen research data, excluding local build dependencies."""
from pathlib import Path
import hashlib
import json
import zipfile
import sqlite3

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'submission'/'xh2696_TexasGrid_Source.zip'
EXCLUDED={'.venv','models','runtime','.git','__pycache__','_qa','_video','texasgrid.egg-info',
          '_received','ercot_node_reports'}   # the backfill tool's raw replies and default save folder
# LaTeX by-products, as in report/.gitignore. The logs hold absolute local paths. The compiled
# paper is left out too; its submission copy is submitted separately.
LATEX_BYPRODUCTS=('.aux','.bbl','.blg','.log','.out','.toc','.lof','.lot','.fls','.fdb_latexmk',
                  '.synctex.gz','.run.xml','.bcf')


def is_report_byproduct(relative):
    if relative.parts[0]!='report':return False
    return (relative.parts[1:2]==('build',)or relative.name.endswith(LATEX_BYPRODUCTS)
            or relative.as_posix()=='report/TexasGrid_IEEE.pdf')


def main():
    TARGET.parent.mkdir(exist_ok=True)
    # SQLite's backup API takes a consistent snapshot even if the app is running.
    database=ROOT/'data'/'stream.sqlite'
    backup=ROOT/'tools'/'_qa'/'package_stream.sqlite'
    backup.parent.mkdir(parents=True,exist_ok=True)
    source_connection=sqlite3.connect(database)
    backup_connection=sqlite3.connect(backup)
    try:
        source_connection.backup(backup_connection)
    finally:
        backup_connection.close()
        source_connection.close()
    files=[]
    for path in ROOT.rglob('*'):
        if not path.is_file():continue
        relative=path.relative_to(ROOT)
        if set(relative.parts)&EXCLUDED:continue
        if relative.parts[0]=='submission':continue
        if path.suffix in ['.pyc','.part','.tmp']or path.name.endswith(('-wal','-shm')):continue
        if path.name=='download_log.tsv':continue   # the backfill tool's personal download log
        if is_report_byproduct(relative):continue
        files.append(path)
    temporary=TARGET.with_suffix('.part')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as archive:
        for path in sorted(files):
            source=backup if path==database else path
            archive.write(source,'TexasGrid_Project/'+path.relative_to(ROOT).as_posix())
    temporary.replace(TARGET)
    with zipfile.ZipFile(TARGET)as archive:
        bad=archive.testzip()
        if bad:raise ValueError('Corrupt ZIP member '+bad)
        names=archive.namelist()
        required=['README.md','requirements.txt','src/texasgrid/app.py','data/source_manifest.json',
                  'data/processed/study_hourly.parquet','results/risk_model.joblib',
                  'report/TexasGrid_IEEE.tex','report/references.bib','report/generated/numbers.tex']
        for item in required:
            if 'TexasGrid_Project/'+item not in names:raise ValueError('Missing '+item)
    receipt=dict(file=TARGET.name,bytes=TARGET.stat().st_size,files=len(files),
        sha256=hashlib.sha256(TARGET.read_bytes()).hexdigest(),
        contents='Source, tests, frozen official inputs, derived data, research outputs and document-generation scripts',
        external_dependencies='Third-party local LLM weights/runtime are available in the full local folder and linked in THIRD_PARTY.md')
    (ROOT/'submission'/'source_archive_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
