"""Local research dashboard with live, replay, forecast, and evidence APIs."""
from collections import deque
import json
from pathlib import Path
from threading import Lock
import time
from typing import Literal
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .common import ROOT, RESULTS, FIGURES, PROCESSED
from .stream import latest_live, poll_once, replay_date
from .evidence import answer
from . import nodes

app = FastAPI(title='TexasGrid',version='1.0.0')
app.mount('/figures',StaticFiles(directory=FIGURES),name='figures')
app.mount('/results',StaticFiles(directory=RESULTS),name='results')
timings = deque(maxlen=1000)
refresh_lock = Lock()


def records(frame):
    return json.loads(frame.to_json(orient='records',date_format='iso'))


@app.middleware('http')
async def observe_requests(request,call_next):
    started = time.perf_counter()
    status_path=RESULTS/'pipeline_status.json'
    if request.url.path.startswith('/api/') and request.url.path!='/api/health' and status_path.exists():
        state=json.loads(status_path.read_text())
        if state['status']!='complete':
            return JSONResponse({'detail':'Research snapshot build is '+state['status']},status_code=503)
    response = await call_next(request)
    timings.append(time.perf_counter()-started)
    return response


@app.get('/')
def home():
    # Without this header a browser reuses its stored copy of the page for hours, so a page file
    # that was replaced would not appear. With it the browser asks on every visit.
    return FileResponse(ROOT/'web'/'index.html',headers={'Cache-Control':'no-cache'})


@app.get('/api/overview')
def overview():
    return dict(project=json.loads((ROOT/'project.json').read_text()),seasons=records(pd.read_csv(RESULTS/'season_summary.csv')),
        capacities=records(pd.read_csv(RESULTS/'battery_capacity.csv')),
        matching=records(pd.read_csv(RESULTS/'matched_comparisons.csv')),
        forecast=records(pd.read_csv(RESULTS/'forecast_metrics.csv')),
        arbitrage=records(pd.read_csv(RESULTS/'arbitrage_summary.csv')),
        protocol=json.loads((RESULTS/'forecast_protocol.json').read_text()),
        quality=json.loads((RESULTS/'data_quality.json').read_text()),
        graph_summary=records(pd.read_csv(RESULTS/'connectedness_summary.csv')))


@app.get('/api/series')
def series(year:int=Query(2026,ge=2023,le=2026)):
    data = pd.read_parquet(PROCESSED/'study_hourly.parquet')
    data = data.loc[data.year.eq(year),['timestamp','price_mean','price_max','net_load_mw','temperature_c','battery_net_mw']]
    return records(data)


@app.get('/api/network')
def network(year:int=Query(2026,ge=2023,le=2026)):
    return json.loads((RESULTS/'network_graph.json').read_text())[str(year)]


@app.get('/api/live')
def live():
    return latest_live()


@app.post('/api/live/refresh')
def refresh():
    if not refresh_lock.acquire(blocking=False):
        raise HTTPException(409,'A refresh is already running')
    try:
        snapshot = poll_once(4)
        return dict(fetch=snapshot,state=latest_live())
    except (requests.ConnectionError,requests.Timeout) as error:
        raise HTTPException(502,'ERCOT could not be reached. The stored prices are still shown. '
            f'({type(error).__name__})') from error
    except (requests.RequestException,ValueError,KeyError,TypeError) as error:
        raise HTTPException(502,'ERCOT sent an unexpected reply. The stored prices are still shown. '
            f'({type(error).__name__})') from error
    except Exception as error:
        raise HTTPException(500,'The fetched reports could not be stored on this computer. The stored prices are still shown. '
            f'({type(error).__name__})') from error
    finally:
        refresh_lock.release()


@app.get('/api/replay')
def replay(date:str='2026-08-28'):
    try:
        day = pd.Timestamp(date)
    except (TypeError,ValueError) as error:
        raise HTTPException(422,'Use an ISO calendar date') from error
    if day.year not in [2023,2024,2025,2026] or not 7<=day.month<=10:
        raise HTTPException(422,'Choose July-October 2023-2026')
    data = pd.read_parquet(PROCESSED/f'prices_{day.year}.parquet')
    local = data.timestamp.dt.tz_convert('America/Chicago')
    data = data.loc[local.dt.date.eq(day.date()) & data.settlement_point.eq('HB_HUBAVG')].sort_values('timestamp')
    predictions = pd.read_parquet(RESULTS/'test_predictions.parquet')
    name = json.loads((RESULTS/'forecast_protocol.json').read_text())['selected_model']
    predictions = predictions.loc[pd.to_datetime(predictions.date).dt.date.eq(day.date())].copy()
    predictions = predictions.rename(columns={name:'probability'}).reset_index()
    if 'timestamp' not in predictions.columns:
        predictions = predictions.rename(columns={predictions.columns[0]:'timestamp'})
    return dict(mode='historical replay',date=str(day.date()),intervals=records(data[['timestamp','price']]),
                forecasts=records(predictions[['timestamp','probability','label']]),
                forecasts_available=day.year==2026)


@app.get('/api/replay/days')
def replay_days():
    """Held-out 2026 days with an alert or a price at or above USD 200, with the alert outcome."""
    protocol = json.loads((RESULTS/'forecast_protocol.json').read_text())
    frame = pd.read_parquet(RESULTS/'test_predictions.parquet')
    frame['alert'] = frame[protocol['selected_model']].ge(protocol['alert_threshold'])
    frame['hit'] = frame.alert & frame.label.eq(1)
    days = frame.groupby(pd.to_datetime(frame.date).dt.strftime('%Y-%m-%d')).agg(
        spike_hours=('label','sum'),alerts=('alert','sum'),hits=('hit','sum'))
    days = days.loc[days.spike_hours.gt(0)|days.alerts.gt(0)].astype(int).rename_axis('date').reset_index()
    return dict(threshold=protocol['alert_threshold'],days=days.to_dict('records'))


ARCHIVE_ERROR = 'The node archive could not be read. Rebuild it with python -m texasgrid.nodes --rebuild'


@app.get('/api/nodes')
def node_overview():
    try:
        return nodes.overview()
    except Exception as error:
        raise HTTPException(500,f'{ARCHIVE_ERROR} ({type(error).__name__})') from error


@app.get('/api/nodes/interval')
def node_interval(timestamp:str=Query(min_length=10,max_length=40)):
    try:
        nodes.parse_timestamp(timestamp)
    except (ValueError,TypeError,OverflowError) as error:
        raise HTTPException(422,'Use an ISO timestamp such as 2026-12-01T18:00:00Z') from error
    try:
        return nodes.interval(timestamp)
    except KeyError as error:
        raise HTTPException(404,error.args[0]) from error
    except Exception as error:
        raise HTTPException(500,f'{ARCHIVE_ERROR} ({type(error).__name__})') from error


class ReplayInput(BaseModel):
    date:str = Field(min_length=10,max_length=10)


@app.post('/api/replay/ingest')
def ingest_replay(payload:ReplayInput):
    try:
        return replay_date(payload.date)
    except (ValueError,TypeError) as error:
        raise HTTPException(422,str(error)) from error


class Question(BaseModel):
    question:str = Field(min_length=3,max_length=1000)
    use_llm:bool = True


@app.post('/api/ask')
def ask(payload:Question):
    return answer(payload.question,use_llm=payload.use_llm)


@app.get('/api/evidence')
def evidence():
    return json.loads((RESULTS/'evidence_corpus.json').read_text())


@app.get('/api/health')
def health():
    state = latest_live()
    return dict(service='ok',local_live_state=state,requests_observed=len(timings),
        request_p95_ms=float(np.quantile(list(timings),.95)*1000) if timings else None,
        study_hours=json.loads((RESULTS/'data_quality.json').read_text())['study_hours'])


if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8765,log_level='info')
