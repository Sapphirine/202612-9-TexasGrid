"""Node-level settlement prices: daily Parquet partitions built from archived live reports."""
import argparse
from contextlib import contextmanager
import json
import os
import re
import sys
import threading
import time
import zipfile
import pandas as pd
import requests
from .common import PROCESSED, RAW, utc_now, write_json

NODES = PROCESSED/'nodes'
ARCHIVE = RAW/'live'
HUB = 'HB_HUBAVG'
# Resource nodes, combined-cycle unit and plant nodes, and private-use network nodes.
NODE_TYPES = ('RN','PCCRN','LCCRN','PUN')
KEY = ['timestamp','settlement_point','point_type']
LOCAL = 'America/Chicago'
GAP_EDGES = [-50,-25,-10,-5,5,10,25,50,100,500]
ISO_TIMESTAMP = re.compile(r'\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?')
_cache = {}
# Seconds an export waits for another program that is exporting.
LOCK_WAIT = 30
# One writer or reader at a time: Windows cannot replace a partition while another thread reads it.
_lock = threading.RLock()


def manifest():
    path = NODES/'manifest.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(reports=[],days={})


def partitions():
    return sorted(NODES.glob('nodes_*.parquet'))


@contextmanager
def export_lock(wait=None):
    """Let one program at a time export: the dashboard, a poller and a capture can share the folder.

    The operating system holds the lock on an open file and releases it when the program ends,
    so a program that was stopped in the middle of an export cannot block the next one.
    """
    with open(NODES/'export.lock','a+b') as handle:
        if os.name=='nt':
            import msvcrt
            def change(mode):
                handle.seek(0)
                msvcrt.locking(handle.fileno(),mode,1)
            take,release = msvcrt.LK_NBLCK,msvcrt.LK_UNLCK
        else:
            import fcntl
            def change(mode):
                fcntl.flock(handle,mode)
            take,release = fcntl.LOCK_EX|fcntl.LOCK_NB,fcntl.LOCK_UN
        deadline = time.monotonic()+(LOCK_WAIT if wait is None else wait)
        while True:
            try:
                change(take)
                break
            except OSError:
                if time.monotonic()>deadline:
                    raise TimeoutError('Another program is exporting the node archive') from None
                time.sleep(.2)
        try:
            yield
        finally:
            change(release)


def _reports(number):
    return f'{number} report' if number==1 else f'{number} reports'


class ArchiveIncomplete(ValueError):
    """A rebuild was refused because it would drop prices whose reports are missing or cannot be read."""


class ListingFailed(RuntimeError):
    """The provider's list of reports could not be read, so nothing was downloaded."""


def exported_sources():
    """Document IDs of the reports whose prices are in the partition files."""
    if not partitions():
        return set()
    return {value[4:] for value in _query('SELECT DISTINCT source_id FROM read_parquet(?)').source_id}


def export_partitions(rebuild=False):
    """Add every archived report that is not yet exported to its Central-date partition.

    A report is parsed once. Each affected day is rewritten atomically with duplicate keys
    removed, so repeating the export leaves the partitions and the manifest unchanged.
    A rebuild parses every archived report again and replaces all partitions.
    """
    from .stream import parse_live_zip
    NODES.mkdir(parents=True,exist_ok=True)
    # The file lock comes first: while this program waits for another one, its own queries keep running.
    with export_lock(),_lock:
        archived = sorted(ARCHIVE.glob('*.zip'))
        if rebuild:
            # A rebuild keeps nothing of the old partitions, so it needs every report they were built from.
            # Each day file and the manifest are asked on their own: one that cannot be read has no prices to lose.
            known = set()
            for path in partitions():
                try:
                    known |= {value[4:] for value in pd.read_parquet(path,columns=['source_id']).source_id.unique()}
                except Exception:
                    pass
            try:
                known |= set(manifest()['reports'])
            except Exception:
                pass
            if not archived:
                raise ArchiveIncomplete(f'There are no reports in {ARCHIVE}.')
            state,changed = dict(reports=[],days={}),True
        else:
            state,changed = manifest(),False
            stored = {path.stem[len('nodes_'):]:path for path in partitions()}
            if set(stored)!=set(state['days']):
                # A lost day file is restored from its archived reports, and a day file that the manifest
                # does not list is counted. The other days stay as they are, and only the reports found
                # in the day files count as exported.
                import pyarrow.parquet as parquet
                state['days'] = {day:state['days'][day] if day in state['days'] else parquet.ParquetFile(path).metadata.num_rows
                                 for day,path in stored.items()}
                state['reports'],changed = sorted(exported_sources()),True
        exported = set(state['reports'])
        frames,unreadable = [],{}
        for path in archived:
            if path.stem in exported:
                continue
            try:
                frame = parse_live_zip(path.read_bytes())
            except (ValueError,KeyError,StopIteration,zipfile.BadZipFile) as error:
                # A damaged file is reported and tried again on the next run; it must not block the others.
                unreadable[path.stem] = type(error).__name__
                continue
            frame['source_id'] = 'mis:'+path.stem
            frames.append(frame)
            exported.add(path.stem)
        if rebuild:
            # Decided before the first write: a report that is gone, or is there but cannot be read any more.
            lost = sorted(known-exported)
            if lost:
                raise ArchiveIncomplete(f'A rebuild would drop prices: {_reports(len(lost))} that the day files were built from '
                    f'cannot be read or found in {ARCHIVE} (for example {", ".join(lost[:3])}). '
                    f'To rebuild from the reports that are left, delete the files in {NODES} first.')
        if frames:
            fresh = pd.concat(frames,ignore_index=True)
            fresh['day'] = fresh.timestamp.dt.tz_convert(LOCAL).dt.strftime('%Y-%m-%d')
            for day,part in fresh.groupby('day'):
                target = NODES/f'nodes_{day}.parquet'
                part = part.drop(columns='day')
                if target.exists() and not rebuild:
                    part = pd.concat([pd.read_parquet(target),part],ignore_index=True)
                # The highest document ID wins a repeated interval, whichever report was exported first.
                # IDs usually grow with publication time, but not strictly. No interval is repeated in the archive so far.
                order = pd.to_numeric(part.source_id.str.slice(4),errors='coerce').fillna(-1)
                part = part.loc[order.sort_values(kind='stable').index].drop_duplicates(KEY,keep='last').sort_values(KEY)
                temporary = target.with_suffix('.part')
                part.to_parquet(temporary,index=False,compression='zstd')
                temporary.replace(target)
                state['days'][day] = len(part)
        if rebuild:
            for path in partitions():
                if path.stem[len('nodes_'):] not in state['days']:
                    path.unlink()
        if changed or frames or unreadable!=state.get('unreadable',{}):
            # The manifest is tracked in git, so it is rewritten only when something changed.
            state['days'] = dict(sorted(state['days'].items()))
            state.update(reports=sorted(exported),rows=sum(state['days'].values()),unreadable=unreadable,updated_utc=utc_now())
            write_json(NODES/'manifest.json',state)
        return dict(new_reports=len(frames),reports=len(exported),days=len(state['days']),
                    rows=sum(state['days'].values()),unreadable=len(unreadable))


def capture(pause=.5,attempts=3,give_up=3):
    """Archive every listed 15-minute report that is not stored yet, oldest first, then export.

    The provider lists about seven days of reports, so running this at least once a week keeps
    the archive continuous. Stored reports are skipped, so an interrupted run can be repeated.
    A download is stored only when it is a complete zip file, and a stored copy that is not
    complete is downloaded again.
    """
    from .download import REPORT_LIST, DOWNLOAD, USER_AGENT
    from .stream import intact_zip
    headers = {'User-Agent':USER_AGENT}

    def get(url,params):
        for attempt in range(attempts):
            try:
                response = requests.get(url,params=params,headers=headers,timeout=(6,60))
                response.raise_for_status()
                return response
            except requests.RequestException:
                if attempt==attempts-1:
                    raise
                time.sleep(3*(attempt+1))

    ARCHIVE.mkdir(parents=True,exist_ok=True)
    try:
        entries = get(REPORT_LIST,{'reportTypeId':12301}).json()['ListDocsByRptTypeRes']['DocumentList']
        documents = [entry['Document'] for entry in entries if entry['Document']['FriendlyName'].endswith('_csv')]
        documents.sort(key=lambda item:item['PublishDate'])
    except (requests.ConnectionError,requests.Timeout) as error:
        raise ListingFailed('ERCOT could not be reached') from error
    except (requests.RequestException,ValueError,KeyError,TypeError) as error:
        raise ListingFailed('ERCOT sent an unexpected reply') from error

    def stored(document):
        path = ARCHIVE/(document['DocID']+'.zip')
        return path.exists() and intact_zip(path.read_bytes())

    new = streak = 0
    wanted = [document for document in documents if not stored(document)]
    print(f'{len(documents)} reports are listed, {len(wanted)} of them are not archived yet.',file=sys.stderr,flush=True)
    for count,document in enumerate(wanted,1):
        path = ARCHIVE/(document['DocID']+'.zip')
        if count%25==0 or count==len(wanted):
            print(f'Report {count} of {len(wanted)}',file=sys.stderr,flush=True)
        try:
            content = get(DOWNLOAD,{'doclookupId':document['DocID']}).content
            if not intact_zip(content):
                raise ValueError('Expected a complete zipped CSV report')
            # The name carries the process ID, so two programs fetching the same report cannot share a half-written file.
            temporary = path.with_name(f'{path.stem}.{os.getpid()}.part')
            temporary.write_bytes(content)
            temporary.replace(path)
            new,streak = new+1,0
        except (requests.RequestException,ValueError) as error:
            streak += 1
            print('CAPTURE_ERROR',document['DocID'],type(error).__name__,file=sys.stderr,flush=True)
            if streak==give_up:
                # Each report already had several attempts, so the connection or the provider is failing.
                print(f'Stopped after {give_up} failed downloads in a row.',file=sys.stderr,flush=True)
                break
        time.sleep(pause)
    # Every report that is listed and still not stored counts as failed, also those that were not tried.
    return dict(listed=len(documents),downloaded=new,failed=len(wanted)-new,**export_partitions())


def _query(sql):
    import duckdb
    with _lock:
        connection = duckdb.connect()
        try:
            connection.execute("SET TimeZone='UTC'")
            # A list of files, not a pattern: a folder name with [ ] would otherwise be read as a wildcard.
            return connection.execute(sql,[[str(path) for path in partitions()]]).df()
        finally:
            connection.close()


def hub_series():
    """Archived 15-minute hub-average prices, one row per interval start."""
    if not partitions():
        return pd.DataFrame(dict(timestamp=pd.Series(dtype='datetime64[ns, UTC]'),price=pd.Series(dtype=float)))
    frame = _query(f"""SELECT CAST(timestamp AS TIMESTAMPTZ) AS timestamp,price FROM read_parquet(?)
        WHERE settlement_point='{HUB}' ORDER BY 1""")
    frame.timestamp = pd.to_datetime(frame.timestamp,utc=True)
    return frame


def overview():
    """One row per archived interval: the hub average beside the highest node price."""
    path = NODES/'manifest.json'
    unavailable = dict(available=False,reason='Run python -m texasgrid.nodes to build the node archive')
    if not path.exists() or not partitions():
        return unavailable
    version = path.stat().st_mtime_ns
    if _cache.get('version')==version:
        return _cache['value']
    kinds = ','.join(f"'{kind}'" for kind in NODE_TYPES)
    # The window breaks price ties by name so the reported node does not depend on scan order.
    table = _query(f"""WITH observations AS (
            SELECT CAST(timestamp AS TIMESTAMPTZ) AS timestamp,settlement_point,point_type,price FROM read_parquet(?)),
        ranked AS (SELECT *,row_number() OVER (PARTITION BY timestamp ORDER BY price DESC,settlement_point) AS position
            FROM observations WHERE point_type IN ({kinds})),
        nodes AS (SELECT timestamp,max(price) AS node_max,min(price) AS node_min,
            max(settlement_point) FILTER (WHERE position=1) AS node_max_point,
            count(DISTINCT settlement_point) FILTER (WHERE price>=100) AS at_or_above_100,
            count(DISTINCT settlement_point) AS node_points FROM ranked GROUP BY 1)
        SELECT nodes.*,hub.price AS hub FROM nodes
        JOIN (SELECT timestamp,price FROM observations WHERE settlement_point='{HUB}') AS hub USING (timestamp)
        ORDER BY 1""")
    if table.empty:
        return unavailable
    table.timestamp = pd.to_datetime(table.timestamp,utc=True)
    # A capture window ends where consecutive archived intervals are more than a day apart.
    starts = [0]+[i for i in range(1,len(table)) if table.timestamp[i]-table.timestamp[i-1]>pd.Timedelta(days=1)]+[len(table)]
    windows = [dict(first=table.timestamp[a].isoformat(),last=table.timestamp[b-1].isoformat(),intervals=b-a,start_index=a)
               for a,b in zip(starts[:-1],starts[1:])]
    intervals = [dict(timestamp=row.timestamp.isoformat(),hub=float(row.hub),node_max=float(row.node_max),
                      node_max_point=row.node_max_point,at_or_above_100=int(row.at_or_above_100))
                 for row in table.itertuples()]
    state = manifest()
    value = dict(available=True,rows=int(state['rows']),reports=len(state['reports']),days=len(state['days']),
        intervals=intervals,windows=windows,node_points=int(table.node_points.max()),
        largest_gap_index=int((table.node_max-table.hub).to_numpy().argmax()),
        most_nodes_index=int(table.at_or_above_100.to_numpy().argmax()),latest_index=len(table)-1)
    _cache.update(version=version,value=value)
    return value


def parse_timestamp(text):
    """An ISO 8601 timestamp as UTC. Other spellings are refused instead of being guessed."""
    if not ISO_TIMESTAMP.fullmatch(str(text).strip()):
        raise ValueError('Use an ISO timestamp such as 2026-12-01T18:00:00Z')
    stamp = pd.Timestamp(str(text).strip())
    return stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')


def interval(timestamp):
    """Node prices in one 15-minute interval compared with the hub average of the same interval."""
    stamp = parse_timestamp(timestamp)
    path = NODES/f"nodes_{stamp.tz_convert(LOCAL).strftime('%Y-%m-%d')}.parquet"
    with _lock:
        if not path.exists():
            raise KeyError('No archived node prices for that day')
        frame = pd.read_parquet(path,columns=KEY+['price'])
    frame = frame.loc[frame.timestamp.eq(stamp)]
    hub = frame.loc[frame.settlement_point.eq(HUB),'price']
    nodes = frame.loc[frame.point_type.isin(NODE_TYPES)].copy()
    if hub.empty or nodes.empty:
        raise KeyError('No archived node prices for that interval')
    hub = float(hub.iloc[0])
    nodes['gap'] = (nodes.price-hub).round(2)
    nodes = nodes.sort_values(['price','settlement_point'],ascending=[False,True])
    edges = [float('-inf')]+GAP_EDGES+[float('inf')]
    labels = ['below -50']+[f'{a} to {b}' for a,b in zip(GAP_EDGES[:-1],GAP_EDGES[1:])]+['500 or more']
    counts = pd.cut(nodes.gap,edges,labels=labels,right=False).value_counts().reindex(labels)
    rows = lambda part:[dict(settlement_point=row.settlement_point,point_type=row.point_type,
                             price=float(row.price),gap=float(row.gap)) for row in part.itertuples()]
    return dict(timestamp=stamp.isoformat(),hub=hub,node_points=int(nodes.settlement_point.nunique()),
        node_max=float(nodes.price.max()),node_min=float(nodes.price.min()),
        at_or_above={str(level):int(nodes.loc[nodes.price.ge(level)].settlement_point.nunique()) for level in (100,200,500)},
        within_5_of_hub=float(counts['-5 to 5']/len(nodes)),
        highest=rows(nodes.head(10)),lowest=rows(nodes.tail(5).iloc[::-1]),
        histogram=[dict(label=label,count=int(count)) for label,count in counts.items()])


def main():
    parser = argparse.ArgumentParser(description='Build daily node-price Parquet partitions from data/raw/live')
    parser.add_argument('--rebuild',action='store_true',help='Parse every archived report again')
    parser.add_argument('--capture',action='store_true',help='First download every listed report that is not archived yet')
    args = parser.parse_args()
    try:
        result = capture() if args.capture else export_partitions(rebuild=args.rebuild)
    except ArchiveIncomplete as error:
        raise SystemExit(f'Nothing was changed. {error}')
    except ListingFailed as error:
        raise SystemExit(f'{error}, so nothing was downloaded. Check the internet connection and run the capture again.')
    print(json.dumps(result),flush=True)
    # The sentences go to the error stream, so the standard output stays one JSON line.
    if result['unreadable']:
        print(f"{_reports(result['unreadable'])} in the archive cannot be read. The IDs are listed under \"unreadable\" in {NODES/'manifest.json'}.",file=sys.stderr)
    if result.get('failed'):
        print(f"Not downloaded: {_reports(result['failed'])}. Run the capture again.",file=sys.stderr)
        raise SystemExit(2)
    if args.capture:
        print('Done. Every listed report is in the archive.',file=sys.stderr)


if __name__=='__main__':
    main()
