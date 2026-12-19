"""Measure the TexasGrid read API on this machine with the protocol of tools/final_checks.py.

Usage: python measure_api.py <project copy> <output json>
The project copy is served by uvicorn on 127.0.0.1:8799 with network proxies pointed at a closed
port, so no request can reach ERCOT. Nothing in the copy is written except SQLite read state.
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

HOME = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
PORT = 8799
BASE = f'http://127.0.0.1:{PORT}'
PROTOCOL_PATHS = ['/api/overview', '/api/series?year=2026', '/api/network?year=2026', '/api/live']
SESSION_PROXIES = {'http': None, 'https': None}


def get(path, timeout=60):
    started = time.perf_counter()
    response = requests.get(BASE+path, timeout=timeout, proxies=SESSION_PROXIES)
    elapsed = (time.perf_counter()-started)*1000
    response.raise_for_status()
    return elapsed, response


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered)-1)*q
    low, high = int(position), min(int(position)+1, len(ordered)-1)
    return ordered[low]+(ordered[high]-ordered[low])*(position-low)


def main():
    env = dict(os.environ, TEXASGRID_HOME=str(HOME), PYTHONPATH=str(HOME/'src'),
               HTTP_PROXY='http://127.0.0.1:9', HTTPS_PROXY='http://127.0.0.1:9',
               http_proxy='http://127.0.0.1:9', https_proxy='http://127.0.0.1:9', NO_PROXY='', no_proxy='')
    env.pop('TEXASGRID_LLM_URL', None)
    log = open(OUT.with_suffix('.server.log'), 'w')
    server = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'texasgrid.app:app', '--host', '127.0.0.1',
                               '--port', str(PORT), '--log-level', 'warning'], cwd=HOME, env=env, stdout=log, stderr=log)
    try:
        for _ in range(240):
            try:
                if requests.get(BASE+'/', timeout=2, proxies=SESSION_PROXIES).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(0.5)
        else:
            raise SystemExit('server did not start')
        result = dict(
            date_utc=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            machine=dict(platform=platform.platform(), python=platform.python_version(), logical_cpus=os.cpu_count()),
            served_by='uvicorn texasgrid.app:app on 127.0.0.1, one worker, from a copy of the repository',
        )
        # First calls after start: the node overview is built on first use and then cached.
        cold = {}
        for path in ['/api/nodes', '/api/live']:
            cold[path] = round(get(path)[0], 1)
        overview = get('/api/nodes')[1].json()
        result['first_call_ms'] = cold
        # The protocol of tools/final_checks.py: 40 GET requests, round robin over four read paths,
        # four client threads, a new connection per request. Repeated five times.
        def request(index):
            path = PROTOCOL_PATHS[index % 4]
            return path, get(path)[0]
        runs = []
        for _ in range(5):
            with ThreadPoolExecutor(max_workers=4) as pool:
                runs.append(list(pool.map(request, range(40))))
        pooled = [ms for run in runs for _, ms in run]
        result['read_api_protocol'] = dict(
            description='tools/final_checks.py protocol (40 requests, 4 threads, round robin over '+', '.join(PROTOCOL_PATHS)+'), repeated 5 times',
            requests=len(pooled), errors=0,
            median_ms=round(statistics.median(pooled), 1), p95_ms=round(percentile(pooled, .95), 1),
            run_medians_ms=[round(statistics.median([ms for _, ms in run]), 1) for run in runs],
            path_medians_ms={path: round(statistics.median([ms for run in runs for p, ms in run if p == path]), 1) for path in PROTOCOL_PATHS})
        # Sequential (one client) medians of every read path the dashboard uses.
        sequential = {}
        paths = PROTOCOL_PATHS+['/api/nodes', '/api/nodes/interval?timestamp=2026-11-13T20:45:00Z',
                                '/api/nodes/interval?timestamp=2026-11-12T04:15:00Z',
                                '/api/replay?date=2026-08-28', '/api/replay/days', '/api/health']
        for path in paths:
            sequential[path] = round(statistics.median([get(path)[0] for _ in range(15)]), 1)
        result['sequential_median_ms'] = sequential
        result['notes'] = ['first_call_ms is measured right after the server answers GET /, which does not read the archive.',
                           'All timings are wall-clock milliseconds measured by the client on the same machine.']
        OUT.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2))
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == '__main__':
    main()
