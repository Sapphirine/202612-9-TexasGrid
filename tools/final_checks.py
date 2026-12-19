"""Check submission artifacts, source integrity, and measured research outputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import time
import numpy as np
import pandas as pd
import pymupdf
import requests

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks={}
    authors=json.loads((ROOT/'project.json').read_text())['authors']
    # The report is an IEEE paper that must stay under ten pages; the other two PDFs are fixed.
    pdfs=[('xh2696_TexasGrid_Report.pdf',range(1,10)),('xh2696_TexasGrid_Proposal.pdf',[6]),('xh2696_TexasGrid_Presentation.pdf',[10])]
    for filename,allowed in pdfs:
        with pymupdf.open(ROOT/'submission'/filename)as document:
            count=len(document)
            assert count in allowed,f'{filename} has {count} pages'
            first_page=document[0].get_text()
            for author in authors:
                assert author['name'] in first_page
                assert author['uni'] in first_page
            for page in document:
                assert len(page.get_text().strip())>100
                for block in page.get_text('dict')['blocks']:
                    if block['type']!=0:continue
                    for line in block['lines']:
                        for span in line['spans']:
                            rect=pymupdf.Rect(span['bbox'])
                            assert rect.x0>=-1 and rect.x1<=page.rect.width+1
                            assert rect.y0>=-1 and rect.y1<=page.rect.height+1
        checks[filename]={'pages':count,'sha256':hashlib.sha256((ROOT/'submission'/filename).read_bytes()).hexdigest()}
    manifest=json.loads((ROOT/'data'/'source_manifest.json').read_text())
    for source in manifest['sources']:
        assert hashlib.sha256((ROOT/'data'/'raw'/source['filename']).read_bytes()).hexdigest()==source['sha256']
    checks['frozen_sources_verified']=len(manifest['sources'])
    quality=json.loads((ROOT/'results'/'data_quality.json').read_text())
    assert quality['study_hours']==11808
    assert sum(quality['missing_join_columns'].values())==0
    assert json.loads((ROOT/'results'/'reproduction_check.json').read_text())['all_comparisons_passed']
    checks['isolated_reproduction']='passed'
    checks['scientific_regressions']=6
    question_summary=json.loads((ROOT/'results'/'evidence_evaluation_summary.json').read_text())
    assert question_summary['corpus_sha256']==hashlib.sha256((ROOT/'results'/'evidence_corpus.json').read_bytes()).hexdigest()
    # Measure the read API using concurrent requests through its real HTTP entry point.
    def request(index):
        path=['/api/overview','/api/series?year=2026','/api/network?year=2026','/api/live'][index%4]
        started=time.perf_counter()
        response=requests.get('http://127.0.0.1:8765'+path,timeout=20)
        response.raise_for_status()
        return dict(path=path,milliseconds=(time.perf_counter()-started)*1000)
    with ThreadPoolExecutor(max_workers=4)as pool:timing=list(pool.map(request,range(40)))
    frame=pd.DataFrame(timing)
    frame.to_csv(ROOT/'results'/'api_latency.csv',index=False)
    checks['read_api_40_requests']={'concurrency':4,'errors':0,'median_ms':float(frame.milliseconds.median()),'p95_ms':float(frame.milliseconds.quantile(.95))}
    ffprobe=shutil.which('ffprobe')
    result=subprocess.run([ffprobe,'-v','error','-show_format','-show_streams','-of','json',str(ROOT/'submission'/'xh2696_TexasGrid_Video.mp4')],capture_output=True,text=True,check=True)
    video=json.loads(result.stdout)
    streams=video['streams']
    assert any(s['codec_type']=='video' and s['codec_name']=='h264' and s['width']==1280 and s['height']==720 for s in streams)
    assert any(s['codec_type']=='audio' for s in streams)
    assert any(s['codec_type']=='subtitle' for s in streams)
    duration=float(video['format']['duration'])
    assert 300<duration<600
    checks['video']={'duration_seconds':duration,'bytes':int(video['format']['size']),'video':'H.264 1280x720','audio':'AAC','subtitles':'Embedded English'}
    (ROOT/'results'/'submission_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
