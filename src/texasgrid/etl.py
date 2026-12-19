"""Normalize source schemas, preserve UTC interval identity, and validate joins."""
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import json
import time
import zipfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from python_calamine import CalamineWorkbook
from .common import RAW, PROCESSED, RESULTS, write_json, sha256
from .download import YEARS

PRICE_COLUMNS = ['delivery_date', 'delivery_hour', 'delivery_interval', 'repeated_hour_flag',
                 'settlement_point', 'point_type', 'price']


def normalize_prices(frame):
    """An ERCOT delivery hour is hour-beginning + 1, with an explicit repeat flag."""
    frame = frame.copy()
    frame.columns = PRICE_COLUMNS
    hour = pd.to_numeric(frame.delivery_hour, errors='raise').astype('int16')
    interval = pd.to_numeric(frame.delivery_interval, errors='raise').astype('int8')
    if not hour.between(1,24).all() or not interval.between(1,4).all():
        raise ValueError('ERCOT delivery hours must be 1-24 and intervals 1-4')
    local_start = pd.to_datetime(frame.delivery_date) + pd.to_timedelta(hour - 1, unit='h') + pd.to_timedelta((interval - 1) * 15, unit='m')
    repeated = frame.repeated_hour_flag.astype(str).str.strip().str.upper().eq('Y')
    frame['timestamp'] = local_start.dt.tz_localize('America/Chicago', ambiguous=~repeated, nonexistent='NaT').dt.tz_convert('UTC')
    frame['price'] = pd.to_numeric(frame.price, errors='coerce')
    return frame[['timestamp', 'settlement_point', 'point_type', 'price']]


def prices_for_year(year):
    target = PROCESSED / f'prices_{year}.parquet'
    stamp = target.with_suffix('.json')
    source_hash = sha256(RAW / f'ercot_rtm_{year}.zip')
    if target.exists() and stamp.exists():
        record = json.loads(stamp.read_text())
        if record.get('source_sha256') == source_hash and record.get('etl_version') == 2:
            return record
    started = time.perf_counter()
    with zipfile.ZipFile(RAW / f'ercot_rtm_{year}.zip') as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith('.xlsx'))
        workbook = CalamineWorkbook.from_filelike(BytesIO(archive.read(name)))
    writer = None
    rows_total = duplicates = invalid = input_rows = 0
    points = set()
    temporary = target.with_suffix('.part')
    try:
        for sheet in workbook.sheet_names:
            rows = workbook.get_sheet_by_name(sheet).to_python()
            if len(rows) < 2:
                continue
            frame = normalize_prices(pd.DataFrame(rows[1:], columns=rows[0]))
            input_rows += len(frame)
            bad = frame.timestamp.isna() | ~np.isfinite(frame.price)
            invalid += int(bad.sum())
            frame = frame.loc[~bad].copy()
            duplicate = frame.duplicated(['timestamp', 'settlement_point', 'point_type'], keep='last')
            duplicates += int(duplicate.sum())
            frame = frame.loc[~duplicate].sort_values(['timestamp', 'settlement_point'])
            points.update(frame.settlement_point.unique())
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(temporary, table.schema, compression='zstd')
            writer.write_table(table)
            rows_total += len(frame)
        if writer is None:
            raise ValueError(f'No price rows for {year}')
    finally:
        if writer is not None:
            writer.close()
    temporary.replace(target)
    record = dict(year=year, etl_version=2, source_sha256=source_hash, rows=rows_total, input_rows=input_rows,
                  duplicate_rows_removed=duplicates, invalid_rows_removed=invalid,
                  settlement_points=sorted(points), seconds=round(time.perf_counter()-started, 3),
                  parquet_bytes=target.stat().st_size)
    write_json(stamp, record)
    print('NORMALIZED_PRICES', year, rows_total, flush=True)
    return record


def eia_for_year(year):
    output = []
    total = 0
    for chunk in pd.read_csv(RAW / f'eia930_{year}_H2.csv', chunksize=50000, low_memory=False):
        total += len(chunk)
        frame = chunk.loc[chunk['Balancing Authority'].eq('ERCO')].copy()
        if frame.empty:
            continue
        def fuel(label):
            names = [c for c in frame if c.startswith(f'Net Generation (MW) from {label}') and '(Adjusted)' not in c and '(Imputed)' not in c]
            return frame[names].apply(pd.to_numeric, errors='coerce').sum(axis=1, min_count=1) if names else pd.Series(np.nan, index=frame.index)
        output.append(pd.DataFrame(dict(
            timestamp=pd.to_datetime(frame['UTC Time at End of Hour'], utc=True) - pd.Timedelta(hours=1),
            demand_mw=pd.to_numeric(frame['Demand (MW)'], errors='coerce'),
            solar_mw=fuel('Solar'), wind_mw=fuel('Wind'), battery_net_mw=fuel('Battery Storage'),
            gas_generation_mw=fuel('Natural Gas'))))
    result = pd.concat(output, ignore_index=True).sort_values('timestamp')
    if result.duplicated('timestamp').any():
        raise ValueError('EIA duplicate ERCO UTC hours')
    result['net_load_mw'] = result.demand_mw - result.solar_mw - result.wind_mw
    return result, total


def inventory():
    units = []
    for year in YEARS:
        workbook = CalamineWorkbook.from_path(str(RAW / f'eia860m_september_{year}.xlsx'))
        rows = workbook.get_sheet_by_name('Operating').to_python()
        header = next(i for i, row in enumerate(rows) if row[0] == 'Entity ID')
        frame = pd.DataFrame(rows[header+1:], columns=rows[header])
        frame = frame.loc[frame['Balancing Authority Code'].eq('ERCO') & frame.Technology.eq('Batteries')].copy()
        keep = ['Plant ID', 'Plant Name', 'Generator ID', 'Nameplate Capacity (MW)', 'Nameplate Energy Capacity (MWh)', 'Operating Month', 'Operating Year', 'Latitude', 'Longitude']
        frame = frame[keep]
        frame.columns = ['plant_id', 'plant_name', 'generator_id', 'capacity_mw', 'energy_mwh', 'operating_month', 'operating_year', 'latitude', 'longitude']
        for column in ['capacity_mw', 'energy_mwh', 'operating_month', 'operating_year', 'latitude', 'longitude']:
            frame[column] = pd.to_numeric(frame[column], errors='coerce')
        frame['snapshot_year'] = year
        units.append(frame)
    units = pd.concat(units, ignore_index=True)
    units.to_parquet(PROCESSED / 'battery_units.parquet', index=False)
    summary = units.groupby('snapshot_year').agg(capacity_mw=('capacity_mw','sum'), energy_mwh=('energy_mwh','sum'), units=('plant_id','size')).reset_index()
    summary.to_csv(RESULTS / 'battery_capacity.csv', index=False)
    return summary


def main():
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        price_records = list(pool.map(prices_for_year, YEARS))
    all_eia = []
    eia_raw_rows = 0
    for year in YEARS:
        frame, count = eia_for_year(year)
        all_eia.append(frame)
        eia_raw_rows += count
    eia = pd.concat(all_eia, ignore_index=True)
    eia.to_parquet(PROCESSED / 'eia_hourly.parquet', index=False)
    weather_frames = []
    for year in YEARS:
        responses = json.loads((RAW / f'weather_{year}.json').read_text())
        if isinstance(responses, dict):
            responses = [responses]
        cities = []
        for response in responses:
            cities.append(pd.Series(response['hourly']['temperature_2m'], index=pd.to_datetime(response['hourly']['time'], utc=True)))
        temperatures = pd.concat(cities, axis=1)
        weather_frames.append(pd.DataFrame({'timestamp':temperatures.index, 'temperature_c':temperatures.mean(axis=1).values}))
    weather = pd.concat(weather_frames, ignore_index=True)
    weather.to_parquet(PROCESSED / 'weather_hourly.parquet', index=False)
    gas = pd.read_excel(RAW / 'henry_hub_daily.xls', sheet_name='Data 1', skiprows=2)
    gas.columns = ['date', 'henry_hub_usd_mmbtu']
    gas.date = pd.to_datetime(gas.date)
    gas = gas.set_index('date').reindex(pd.date_range('2023-01-01','2026-11-01',freq='D')).ffill().rename_axis('date').reset_index()
    gas.to_parquet(PROCESSED / 'gas_daily.parquet', index=False)
    capacity = inventory()
    # Use SQL to scan the full price lake without materializing every node in pandas.
    import duckdb
    connection = duckdb.connect()
    connection.execute("SET TimeZone='UTC'")
    sql_path = str(PROCESSED / 'prices_*.parquet').replace('\\','/')
    hourly = connection.execute("""SELECT date_trunc('hour', CAST(timestamp AS TIMESTAMPTZ)) AS timestamp,
        avg(price) AS price_mean, max(price) AS price_max, min(price) AS price_min,
        count(*) AS intervals FROM read_parquet(?) WHERE settlement_point='HB_HUBAVG'
        GROUP BY 1 ORDER BY 1""", [sql_path]).df()
    hourly.timestamp = pd.to_datetime(hourly.timestamp, utc=True)
    hourly['date'] = hourly.timestamp.dt.tz_convert('America/Chicago').dt.tz_localize(None).dt.normalize()
    hourly['year'] = hourly.date.dt.year
    hourly['month'] = hourly.date.dt.month
    hourly['hour'] = hourly.timestamp.dt.tz_convert('America/Chicago').dt.hour
    study = hourly.loc[hourly.year.isin(YEARS) & hourly.month.between(7,10)].copy()
    study = study.merge(eia, on='timestamp', how='left', validate='one_to_one').merge(weather, on='timestamp', how='left', validate='one_to_one').merge(gas, on='date', how='left', validate='many_to_one')
    study['spike_200'] = study.price_max.ge(200).astype(int)
    study['spike_500'] = study.price_max.ge(500).astype(int)
    study['spike_1000'] = study.price_max.ge(1000).astype(int)
    study.to_parquet(PROCESSED / 'study_hourly.parquet', index=False)
    hourly.to_parquet(PROCESSED / 'price_hourly.parquet', index=False)
    quality = dict(price_sources=price_records, total_price_rows=sum(r['rows'] for r in price_records),
        eia_input_rows=eia_raw_rows, study_hours=len(study), expected_study_hours=4*123*24,
        by_year=study.groupby('year').size().to_dict(),
        missing_join_columns=study[['demand_mw','net_load_mw','temperature_c','henry_hub_usd_mmbtu']].isna().sum().to_dict(),
        incomplete_price_hours=int(study.intervals.ne(4).sum()),
        battery_dispatch_missing_by_year=study.groupby('year').battery_net_mw.apply(lambda x:int(x.isna().sum())).to_dict(),
        elapsed_seconds=round(time.perf_counter()-started,3),
        time_convention='All timestamps are UTC interval starts. ERCOT HE1/Q1 starts 00:00 local. EIA hour-ending timestamps are reduced by one hour. Weather is UTC interval-start.',
        fuel_schema='Sum the available raw solar/wind subcategories. EIA battery dispatch is missing before the reporting schema introduces it. Missing dispatch is retained as missing.')
    if quality['study_hours'] != quality['expected_study_hours'] or quality['incomplete_price_hours']:
        raise ValueError(f'Study coverage check failed: {quality}')
    if any(quality['missing_join_columns'].values()):
        raise ValueError(f'Incomplete source joins: {quality["missing_join_columns"]}')
    write_json(RESULTS / 'data_quality.json', quality)
    print('ETL_COMPLETE', quality['total_price_rows'], len(study), flush=True)


if __name__ == '__main__':
    main()
