"""Download official source snapshots with checksums and retryable local caching."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import requests
from .common import RAW, write_json, sha256, utc_now

YEARS = (2023, 2024, 2025, 2026)
# TEXASGRID_USER_AGENT replaces the contact string sent to the data providers.
USER_AGENT = os.environ.get('TEXASGRID_USER_AGENT','TexasGrid academic research (xh2696@columbia.edu)')
REPORT_LIST = 'https://www.ercot.com/misapp/servlets/IceDocListJsonWS'
DOWNLOAD = 'https://www.ercot.com/misdownload/servlets/mirDownload'


def fetch(url, filename, provider, params=None):
    target = RAW / filename
    metadata = target.with_suffix(target.suffix + '.metadata.json')
    if target.exists() and metadata.exists():
        import json
        cached = json.loads(metadata.read_text(encoding='utf-8'))
        requested_url = requests.Request('GET', url, params=params).prepare().url
        if cached['sha256'] == sha256(target) and cached['url'] == requested_url:
            print('CACHED', filename, flush=True)
            return cached
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, headers={'User-Agent': USER_AGENT}, timeout=(15, 120))
            response.raise_for_status()
            if filename.endswith('.zip') and not response.content.startswith(b'PK'):
                raise ValueError('Expected ZIP source')
            temporary = target.with_suffix(target.suffix + '.part')
            temporary.write_bytes(response.content)
            temporary.replace(target)
            record = dict(filename=filename, provider=provider, url=response.url,
                          retrieved_utc=utc_now(), http_status=response.status_code,
                          last_modified=response.headers.get('Last-Modified'), bytes=target.stat().st_size,
                          sha256=sha256(target))
            write_json(metadata, record)
            print('DOWNLOADED', filename, record['bytes'], flush=True)
            return record
        except (requests.RequestException, ValueError) as error:
            if attempt == 2:
                raise
            print('RETRY', filename, type(error).__name__, flush=True)
            time.sleep(4 * (attempt + 1))


def main():
    sources = []
    listing = fetch(REPORT_LIST, 'ercot_rtm_document_list.json', 'ERCOT', {'reportTypeId': 13061})
    import json
    documents = json.loads((RAW / listing['filename']).read_text())['ListDocsByRptTypeRes']['DocumentList']
    for year in YEARS:
        document = next(d['Document'] for d in documents if d['Document']['FriendlyName'] == f'RTMLZHBSPP_{year}')
        sources.append(fetch(DOWNLOAD, f'ercot_rtm_{year}.zip', 'ERCOT', {'doclookupId': document['DocID']}))
        time.sleep(0.8)
    jobs = []
    for year in YEARS:
        jobs.append((f'https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{year}_Jul_Dec.csv',
                     f'eia930_{year}_H2.csv', 'EIA'))
        prefix = '' if year == 2026 else 'archive/'
        jobs.append((f'https://www.eia.gov/electricity/data/eia860m/{prefix}xls/september_generator{year}.xlsx',
                     f'eia860m_september_{year}.xlsx', 'EIA'))
    with ThreadPoolExecutor(max_workers=3) as executor:
        for result in executor.map(lambda job: fetch(*job), jobs):
            sources.append(result)
    # Hourly reanalysis at three fixed population centres. UTC denotes interval start.
    # Fixed equal weights provide a reproducible temperature control, not a load-weighted Texas measure.
    for year in YEARS:
        try:
            sources.append(fetch('https://archive-api.open-meteo.com/v1/archive', f'weather_{year}.json', 'Open-Meteo',
                {'latitude':'29.76,32.78,30.27', 'longitude':'-95.37,-96.80,-97.74',
                 'start_date':f'{year}-07-01', 'end_date':f'{year}-11-01',
                 'hourly':'temperature_2m', 'timezone':'UTC', 'models':'era5'}))
        except requests.RequestException as error:
            print('WEATHER_UNAVAILABLE', year, str(error), flush=True)
    sources.append(fetch('https://www.eia.gov/dnav/ng/hist_xls/RNGWHHDd.xls', 'henry_hub_daily.xls', 'EIA'))
    write_json(RAW.parent / 'source_manifest.json', dict(study_cutoff='2026-10-31',
               seasonal_window='July 1 through October 31 in 2023-2026', sources=sources,
               data_terms={'EIA':'U.S. government data, public domain; cite EIA',
                           'ERCOT':'ERCOT public market data subject to ERCOT Terms of Use; source download URLs retained',
                           'Open-Meteo':'CC BY 4.0; ERA5 reanalysis; noncommercial academic use'}))
    print('DOWNLOAD_COMPLETE', len(sources), flush=True)


if __name__ == '__main__':
    main()
