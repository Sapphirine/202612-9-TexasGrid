"""Idempotent ingestion for live MIS reports and historical replay."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from threading import Lock
import time
import zipfile
import pandas as pd
import requests
from .common import ROOT, RAW, PROCESSED, RESULTS, utc_now, write_json, sha256
from .download import REPORT_LIST, DOWNLOAD, USER_AGENT
from .etl import normalize_prices

STREAM_DB = ROOT/'data'/'stream.sqlite'
ARCHIVE = RAW/'live'
ARCHIVE.mkdir(exist_ok=True)
replay_lock = Lock()
reported = set()


def connect():
    connection = sqlite3.connect(STREAM_DB,timeout=30)
    connection.execute('PRAGMA journal_mode=WAL')
    connection.execute('''CREATE TABLE IF NOT EXISTS observations (
        mode TEXT NOT NULL,timestamp TEXT NOT NULL,settlement_point TEXT NOT NULL,
        point_type TEXT NOT NULL,price REAL NOT NULL,source_id TEXT NOT NULL,
        observed_utc TEXT NOT NULL,
        PRIMARY KEY(mode,timestamp,settlement_point,point_type))''')
    connection.execute('''CREATE TABLE IF NOT EXISTS reports (
        source_id TEXT PRIMARY KEY,observed_utc TEXT NOT NULL,sha256 TEXT NOT NULL,rows INTEGER NOT NULL)''')
    return connection


def consume(frame,mode,source_id,source_hash=''):
    """Commit one complete report, including its receipt, in a single transaction."""
    observed = utc_now()
    values = [(mode,t.isoformat(),str(point),str(kind),float(price),source_id,observed)
              for t,point,kind,price in frame[['timestamp','settlement_point','point_type','price']].itertuples(index=False,name=None)]
    connection = connect()
    try:
        with connection:
            before = connection.total_changes
            connection.executemany('''INSERT INTO observations VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(mode,timestamp,settlement_point,point_type) DO UPDATE SET
                price=excluded.price,source_id=excluded.source_id,observed_utc=excluded.observed_utc
                WHERE observations.price!=excluded.price''',values)
            changed = connection.total_changes-before
            connection.execute('INSERT OR REPLACE INTO reports VALUES (?,?,?,?)',
                               (source_id,observed,source_hash,len(values)))
        return dict(input_rows=len(values),new_or_revised_rows=changed)
    finally:
        connection.close()


def intact_zip(data):
    """True when the bytes are a complete zip file and every member passes its checksum."""
    try:
        with zipfile.ZipFile(BytesIO(data)) as archive:
            return archive.testzip() is None
    except Exception:
        # Damage inside the compressed data surfaces as zlib.error, EOFError or NotImplementedError.
        return False


def parse_live_zip(data):
    if not intact_zip(data):
        raise zipfile.BadZipFile('The report is not a complete zip file')
    with zipfile.ZipFile(BytesIO(data)) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith('.csv'))
        frame = pd.read_csv(BytesIO(archive.read(name)))
    mapping = {'DeliveryDate':'Delivery Date','DeliveryHour':'Delivery Hour',
        'DeliveryInterval':'Delivery Interval','DSTFlag':'Repeated Hour Flag',
        'SettlementPointName':'Settlement Point Name','SettlementPointType':'Settlement Point Type',
        'SettlementPointPrice':'Settlement Point Price'}
    frame = frame.rename(columns=mapping)
    result = normalize_prices(frame[list(mapping.values())])
    if result.timestamp.isna().any() or result.price.isna().any():
        raise ValueError('Invalid live source rows')
    return result


def poll_once(max_reports=4):
    response = requests.get(REPORT_LIST,params={'reportTypeId':12301},
        headers={'User-Agent':USER_AGENT},timeout=(6,20))
    response.raise_for_status()
    entries = response.json()['ListDocsByRptTypeRes']['DocumentList']
    documents = [entry['Document'] for entry in entries if entry['Document']['FriendlyName'].endswith('_csv')]
    documents.sort(key=lambda item:item['PublishDate'],reverse=True)
    documents = list(reversed(documents[:max_reports]))
    receipts = []

    def skip(document,error):
        receipts.append(dict(source_id='mis:'+document['DocID'],published=document['PublishDate'],
            input_rows=0,new_or_revised_rows=0,error=error))

    for document in documents:
        source_id = 'mis:'+document['DocID']
        path = ARCHIVE/(document['DocID']+'.zip')
        # A stored copy that is not a complete zip file holds no readable prices, so it is fetched again.
        if not (path.exists() and intact_zip(path.read_bytes())):
            content = requests.get(DOWNLOAD,params={'doclookupId':document['DocID']},
                headers={'User-Agent':USER_AGENT},timeout=(6,20))
            content.raise_for_status()
            if not content.content.startswith(b'PK'):
                raise ValueError('Expected a zipped CSV report')
            time.sleep(.6)
            if not intact_zip(content.content):
                # A damaged download is not stored, so the next poll asks for the report again.
                skip(document,'BadZipFile')
                continue
            temporary = path.with_suffix('.part')
            temporary.write_bytes(content.content)
            temporary.replace(path)
        try:
            frame = parse_live_zip(path.read_bytes())
        except (ValueError,KeyError,StopIteration,zipfile.BadZipFile) as error:
            # A stored report is never removed here. The file is the only copy of its prices,
            # and a complete report that this parser refuses can be read after the parser is corrected.
            skip(document,type(error).__name__)
            continue
        receipt = consume(frame,'live',source_id,sha256(path))
        receipts.append(dict(source_id=source_id,published=document['PublishDate'],**receipt))
    # Keep the node-price Parquet archive in step with the reports archived above. The prices are
    # already stored at this point, so a failed export is reported without failing the fetch.
    from .nodes import export_partitions
    try:
        archive = export_partitions()
    except Exception as error:
        archive = dict(error=type(error).__name__,detail=str(error)[:200])
    snapshot = dict(fetched_utc=utc_now(),reports=receipts,mode='live',node_archive=archive)
    write_json(RESULTS/'latest_live_fetch.json',snapshot)
    return snapshot


def replay_date(date):
    timestamp = pd.Timestamp(date)
    if timestamp.year not in [2023,2024,2025,2026] or not 7<=timestamp.month<=10:
        raise ValueError('Replay date must be July-October 2023-2026')
    frame = pd.read_parquet(PROCESSED/f'prices_{timestamp.year}.parquet')
    day = frame.timestamp.dt.tz_convert('America/Chicago').dt.date
    frame = frame.loc[day.eq(timestamp.date())]
    # One check at a time: an overlapping check of the same date would clear rows between the two writes.
    with replay_lock:
        # Start from an empty copy of this replay so the first write is always a full write.
        connection = connect()
        try:
            with connection:
                cleared = connection.execute('DELETE FROM observations WHERE mode=?',('replay:'+date,)).rowcount
        finally:
            connection.close()
        first = consume(frame,'replay:'+date,'historical:'+date)
        retry = consume(frame,'replay:'+date,'historical:'+date)
    if retry['new_or_revised_rows']!=0:
        raise AssertionError('Identical replay changed persisted values')
    return dict(mode='replay',date=date,cleared_rows=cleared,first_ingestion=first,retry=retry)


def latest_live():
    connection = connect()
    try:
        frame = pd.read_sql_query("SELECT timestamp,settlement_point,point_type,price FROM observations WHERE mode='live' AND settlement_point='HB_HUBAVG' ORDER BY timestamp",connection)
    finally:
        connection.close()
    frame.timestamp = pd.to_datetime(frame.timestamp,utc=True)
    # The Parquet archive can hold reports that were captured outside this SQLite store.
    # If it cannot be read, the SQLite rows alone still describe the live state.
    from .nodes import hub_series, overview as node_overview
    problem = None
    try:
        archived = hub_series()
    except Exception as error:
        archived,problem = frame.iloc[:0][['timestamp','price']],error
    try:
        archive = node_overview()
    except Exception as error:
        archive,problem = dict(available=False),problem or error
    archive_error = f'{type(problem).__name__}: {problem}'[:200] if problem else None
    if archive_error and archive_error not in reported:
        # Each failure is printed once; the live state carries it on every call.
        reported.add(archive_error)
        print('NODE_ARCHIVE_ERROR',archive_error,flush=True)
    frame = pd.concat([frame[['timestamp','price']],archived],ignore_index=True)
    frame = frame.drop_duplicates('timestamp',keep='last').sort_values('timestamp').reset_index(drop=True)
    if frame.empty:
        return dict(available=False,archive_error=archive_error,reason='The node archive could not be read. Rebuild it with python -m texasgrid.nodes --rebuild'
            if archive_error else 'Collect live reports to initialize this view')
    latest = frame.iloc[-1]
    age = (pd.Timestamp.now(tz='UTC')-(latest.timestamp+pd.Timedelta(minutes=15))).total_seconds()/60
    hourly = frame.set_index('timestamp').price.resample('h').agg(['mean','max','count'])
    hourly = hourly.loc[hourly['count'].eq(4)].rename(columns={'mean':'price_mean','max':'price_max'}).reset_index()
    prediction = None
    forecast_status = 'Warm-up requires 25 contiguous complete hours'
    if len(hourly)>=25:
        import joblib
        from .analysis import price_features
        model = joblib.load(RESULTS/'risk_model.joblib')
        target = hourly.timestamp.max()+pd.Timedelta(hours=2)
        extended = pd.concat([hourly,pd.DataFrame({'timestamp':[target]})],ignore_index=True)
        features = price_features(extended).loc[[target],model['columns']]
        if target.tz_convert('America/Chicago').month not in [7,8,9,10]:
            forecast_status = 'The risk model is validated for July to October only. Open Event replay for the held-out 2026 alerts.'
        elif features.notna().all().all():
            probability = float(model['model'].predict_proba(features)[0,1])
            prediction = dict(target_hour_utc=target.isoformat(),probability=probability,
                alert=probability>=model['threshold'],model=model['name'],threshold=model['threshold'])
            forecast_status = 'Ready'
    recent = frame.loc[frame.timestamp.gt(latest.timestamp-pd.Timedelta(hours=24))]
    node = None
    if archive['available'] and archive['intervals'][-1]['timestamp']==latest.timestamp.isoformat():
        node = archive['intervals'][-1]
    return dict(available=True,latest_interval_start_utc=latest.timestamp.isoformat(),
        latest_price=float(latest.price),age_minutes=round(age,2),stale=bool(age>60),
        observed_intervals=len(frame),complete_hours=len(hourly),prediction=prediction,
        forecast_status=forecast_status,latest_node=node,archive_error=archive_error,
        recent=[dict(timestamp=t.isoformat(),price=float(price)) for t,price in zip(recent.timestamp,recent.price)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reports',type=int,default=4)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--interval',type=int,default=60)
    args = parser.parse_args()
    if args.reports<1 or args.reports>160:
        parser.error('--reports must be 1-160')
    while True:
        try:
            print(json.dumps(poll_once(args.reports)),flush=True)
        except Exception as error:
            print('POLL_ERROR',type(error).__name__,str(error),flush=True)
            if not args.watch:raise
        if not args.watch:break
        time.sleep(max(60,args.interval))


if __name__=='__main__':
    main()
