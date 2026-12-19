#!/usr/bin/env python3
r"""Build the IEEE paper's numbers, figures and PDF from the saved results.

Run from the repository root:

    PYTHONPATH=src python tools/build_report.py              numbers, figures and the PDF
    PYTHONPATH=src python tools/build_report.py --no-pdf     numbers and figures only
    PYTHONPATH=src python tools/build_report.py --previews   also PNG previews of each figure

Every number the paper cites is computed here from results/, data/ and the source code that
wrote them, and printed the way the paper shows it. Nothing is typed in by hand. A number from
the earlier report that the saved artifacts cannot reproduce is listed in MACROS.md as
NOT DERIVABLE instead of being restated.

Outputs
    report/generated/numbers.tex    one \newcommand per number, for \input in the paper
    report/generated/numbers.json   name -> printed text, value, source, formula and meaning
    report/generated/MACROS.md      table for writers: macro, printed value, meaning, source
    report/figures/*.pdf            vector figures at IEEE widths (3.5 in column, 7.16 in page)
    report/build/                   LaTeX by-products and PNG previews (ignored by git)
    submission/xh2696_TexasGrid_Report.pdf   the compiled paper, copied after its checks pass

TEXASGRID_HOME selects the project folder whose results/ and data/ are read (default: this
repository). Only the standard library, numpy, pandas, duckdb, matplotlib, scikit-learn and
PyMuPDF are used. The texasgrid package is imported only for an optional cross-check of the
node-archive statistics against texasgrid.nodes.
"""
import argparse
import ast
from datetime import timedelta
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
from statistics import NormalDist
import subprocess
import sys
import tempfile
from zoneinfo import ZoneInfo

import duckdb
import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

try:
    import pymupdf
except ImportError:  # PyMuPDF releases before 1.24 only offer the old name
    import fitz as pymupdf

REPO = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get('TEXASGRID_HOME') or REPO).resolve()
RESULTS = HOME/'results'
DATA = HOME/'data'
NODES = DATA/'processed'/'nodes'
CODE = REPO/'src'/'texasgrid'
REPORT = REPO/'report'
GENERATED = REPORT/'generated'
FIGURES = REPORT/'figures'
BUILD = REPORT/'build'
PAPER = 'TexasGrid_IEEE'
SUBMISSION = REPO/'submission'/'xh2696_TexasGrid_Report.pdf'
CENTRAL = ZoneInfo('America/Chicago')
PAGE_LIMIT = 10

YEARS = (2023, 2024, 2025, 2026)
YEAR_WORDS = {2023: 'TwentyThree', 2024: 'TwentyFour', 2025: 'TwentyFive', 2026: 'TwentySix'}
THRESHOLDS = (200, 500, 1000)
THRESHOLD_WORDS = {200: 'TwoHundred', 500: 'FiveHundred', 1000: 'Thousand'}
HUB_WORDS = {'HB_HUBAVG': 'HubAvg', 'HB_HOUSTON': 'Houston', 'HB_WEST': 'West'}
ENERGY_WORDS = {2: 'TwoMWh', 4: 'FourMWh'}
CANDIDATES = {'Logistic price + calendar': 'Logistic', 'Boosted price + calendar': 'Boosted',
              'Boosted calendar only': 'CalendarOnly'}
BASELINES = {'Training prevalence': 'TrainFrequency', '2025 prevalence': 'RecentFrequency'}
SPLITS = {'validation_2025': 'Validation', 'test_2026': 'Test'}
MONTHS = {7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct'}
IEEE_MONTHS = ['Jan.', 'Feb.', 'Mar.', 'Apr.', 'May', 'Jun.', 'Jul.', 'Aug.', 'Sep.', 'Oct.', 'Nov.', 'Dec.']


def yr(year):
    return 'Yr' + YEAR_WORDS[int(year)]


def rel(path):
    """A path as the paper's readers know it: relative to the project or repository folder."""
    path = Path(path).resolve()
    for base in (HOME, REPO):
        try:
            return path.relative_to(base).as_posix()
        except ValueError:
            pass
    return path.as_posix()


# ----------------------------------------------------------------------------------------------
# Printing numbers the way the paper shows them
# ----------------------------------------------------------------------------------------------

MINUS = '$-$'


def exact(value):
    """The shortest decimal that reproduces the float, so rounding follows the printed digits."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, (bool, np.bool_)):
        raise TypeError('A truth value is not a number')
    if isinstance(value, (int, np.integer)):
        return Decimal(int(value))
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'Cannot print {value}')
    return Decimal(repr(value))


def num(value, decimals=0):
    """Thousands separators, fixed decimals, half-up rounding, $-$ as the minus sign, no -0."""
    rounded = exact(value).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    if rounded == 0:
        rounded = abs(rounded)
    text = format(abs(rounded), f',.{decimals}f')
    return MINUS+text if rounded < 0 else text


def percent_decimals(points):
    """Two decimals for shares of at least 0.1 percent, three below, none for exactly zero."""
    if points == 0:
        return 0
    return 2 if abs(points) >= Decimal('0.1') else 3


def pct(share, decimals=None):
    """A share (0.0434) printed as a percentage (4.34\\%)."""
    points = exact(share)*100
    return num(points, percent_decimals(points) if decimals is None else decimals)+r'\%'


def points(difference, decimals=2):
    """A difference of shares printed in percentage points (no unit in the text)."""
    return num(exact(difference)*100, decimals)


def sci(value, digits=1):
    """A very small number as $m\\times10^{e}$."""
    mantissa, exponent = f'{float(value):.{digits}e}'.split('e')
    return f'${mantissa}\\times10^{{{int(exponent)}}}$'


def tex_escape(text):
    return re.sub(r'([\\%&#_{}$])', lambda match: '\\textbackslash{}' if match.group(1) == '\\' else '\\'+match.group(1), str(text))


def ieee_date(stamp):
    return f'{IEEE_MONTHS[stamp.month-1]}~{stamp.day}, {stamp.year}'


def plain(printed, space='\u00a0'):
    """What a LaTeX value looks like on the page, for MACROS.md and for figure labels."""
    text = re.sub(r'\$([0-9.]+)\\times10\^\{(-?\d+)\}\$',
                  lambda match: f'{match.group(1)}\u00d710^{match.group(2).replace("-", chr(0x2212))}', printed)
    text = text.replace(MINUS, '\u2212').replace('\\%', '%').replace('\\,', '\u2009').replace('~', space)
    return re.sub(r'\\([_&#%{}$])', r'\1', text).replace('\\textbackslash{}', '\\')


def native(value):
    """Plain JSON values for numbers.json."""
    if isinstance(value, dict):
        return {str(key): native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [native(item) for item in value]
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


class Numbers:
    """Every cited number with its printed text, raw value, source and formula."""

    def __init__(self):
        self.entries = {}
        self.section = None

    def start(self, title):
        self.section = title

    def add(self, name, printed, value, source, formula, meaning):
        if not re.fullmatch(r'[A-Za-z]+', name):
            raise ValueError(f'Macro names use letters only: {name}')
        if name in self.entries:
            raise ValueError(f'Macro defined twice: {name}')
        if '\n' in printed or printed.count('$') % 2:
            raise ValueError(f'Unbalanced value for {name}: {printed}')
        self.entries[name] = dict(printed=printed, value=native(value), source=source, formula=formula,
                                  meaning=meaning, section=self.section)

    def __getitem__(self, name):
        return self.entries[name]['printed']


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_results(name):
    return pd.read_csv(RESULTS/name)


# ----------------------------------------------------------------------------------------------
# Configuration values read from the code that uses them
# ----------------------------------------------------------------------------------------------

def source_tree(path):
    return ast.parse(Path(path).read_text(encoding='utf-8'))


def function_default(path, function, parameter):
    for node in ast.walk(source_tree(path)):
        if isinstance(node, ast.FunctionDef) and node.name == function:
            names = [argument.arg for argument in node.args.args]
            defaults = dict(zip(names[len(names)-len(node.args.defaults):], node.args.defaults))
            return ast.literal_eval(defaults[parameter])
    raise KeyError(f'{function} not found in {path}')


def module_constant(path, name):
    for node in source_tree(path).body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f'{name} not found in {path}')


def call_keywords(path, callee):
    """Literal keyword arguments of every call to a function or class with this name."""
    calls = []
    for node in ast.walk(source_tree(path)):
        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', None)
            if name == callee:
                keywords = {}
                for keyword in node.keywords:
                    try:
                        keywords[keyword.arg] = ast.literal_eval(keyword.value)
                    except ValueError:
                        keywords[keyword.arg] = ast.unparse(keyword.value)
                calls.append(keywords)
    return calls


def source_match(path, pattern, group=1):
    matches = re.findall(pattern, Path(path).read_text(encoding='utf-8'))
    check(matches, f'Pattern {pattern!r} not found in {rel(path)}')
    values = {match if isinstance(match, str) else match[group-1] for match in matches}
    check(len(values) == 1, f'Pattern {pattern!r} has several values in {rel(path)}: {values}')
    return values.pop()


def count_tests(path):
    return sum(1 for node in ast.walk(source_tree(path)) if isinstance(node, ast.ClassDef)
               for item in node.body if isinstance(item, ast.FunctionDef) and item.name.startswith('test'))


# ----------------------------------------------------------------------------------------------
# Node archive: the same definitions as texasgrid.nodes.overview() and interval()
# ----------------------------------------------------------------------------------------------

NODE_TYPES = tuple(module_constant(CODE/'nodes.py', 'NODE_TYPES'))
HUB = module_constant(CODE/'nodes.py', 'HUB')
GAP_EDGES = module_constant(CODE/'nodes.py', 'GAP_EDGES')


def node_partitions():
    paths = sorted(NODES.glob('nodes_*.parquet'))
    check(paths, f'No node partitions in {NODES}')
    return paths


def node_query(sql):
    connection = duckdb.connect()
    try:
        connection.execute("SET TimeZone='UTC'")
        return connection.execute(sql, [[str(path) for path in node_partitions()]]).df()
    finally:
        connection.close()


def node_overview():
    """One row per archived interval, exactly as texasgrid.nodes.overview() builds it."""
    kinds = ','.join(f"'{kind}'" for kind in NODE_TYPES)
    table = node_query(f"""WITH observations AS (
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
    check(not table.empty, 'The node archive has no interval with both node and hub prices')
    table.timestamp = pd.to_datetime(table.timestamp, utc=True)
    table['spread'] = table.node_max-table.hub
    return table


def node_interval(stamp):
    """Node prices of one interval against the hub, exactly as texasgrid.nodes.interval() reports them."""
    path = NODES/f"nodes_{stamp.tz_convert(CENTRAL).strftime('%Y-%m-%d')}.parquet"
    frame = pd.read_parquet(path, columns=['timestamp', 'settlement_point', 'point_type', 'price'])
    frame = frame.loc[frame.timestamp.eq(stamp)]
    hub = float(frame.loc[frame.settlement_point.eq(HUB), 'price'].iloc[0])
    nodes = frame.loc[frame.point_type.isin(NODE_TYPES)].copy()
    nodes['gap'] = (nodes.price-hub).round(2)
    nodes = nodes.sort_values(['price', 'settlement_point'], ascending=[False, True])
    edges = [float('-inf')]+list(GAP_EDGES)+[float('inf')]
    labels = ['below -50']+[f'{a} to {b}' for a, b in zip(GAP_EDGES[:-1], GAP_EDGES[1:])]+['500 or more']
    counts = pd.cut(nodes.gap, edges, labels=labels, right=False).value_counts().reindex(labels)
    return dict(hub=hub, node_points=int(nodes.settlement_point.nunique()), node_max=float(nodes.price.max()),
                node_min=float(nodes.price.min()), highest=str(nodes.settlement_point.iloc[0]),
                at_or_above={level: int(nodes.loc[nodes.price.ge(level)].settlement_point.nunique()) for level in (100, 200, 500)},
                within_5_of_hub=float(counts['-5 to 5']/len(nodes)))


def cross_check_nodes(table, largest, most, details):
    """Compare with texasgrid.nodes itself when the package and its dependencies are importable."""
    try:
        sys.path.insert(0, str(REPO/'src'))
        from texasgrid import nodes as project
    except Exception as error:  # the cross-check is optional; the statistics above stand alone
        return f'skipped ({type(error).__name__}: texasgrid.nodes could not be imported)'
    if Path(project.NODES).resolve() != NODES.resolve():
        return f'skipped (texasgrid.nodes reads {project.NODES}, not {NODES})'
    overview = project.overview()
    check(overview['available'], 'texasgrid.nodes.overview() reports no archive')
    check(len(overview['intervals']) == len(table), 'Interval count differs from texasgrid.nodes.overview()')
    check(overview['largest_gap_index'] == largest and overview['most_nodes_index'] == most,
          'Highlighted intervals differ from texasgrid.nodes.overview()')
    check(overview['node_points'] == int(table.node_points.max()), 'Node count differs from overview()')
    for index, detail in details.items():
        reference = project.interval(table.timestamp[index].isoformat())
        for key in ('hub', 'node_points', 'node_max', 'node_min', 'within_5_of_hub'):
            check(math.isclose(reference[key], detail[key], abs_tol=1e-12), f'interval() {key} differs at index {index}')
        check(reference['highest'][0]['settlement_point'] == detail['highest'], 'Highest node differs from interval()')
        check({int(k): v for k, v in reference['at_or_above'].items()} == detail['at_or_above'], 'Counts differ from interval()')
    return 'passed (texasgrid.nodes.overview() and interval() agree)'


# ----------------------------------------------------------------------------------------------
# Numbers, section by section
# ----------------------------------------------------------------------------------------------

def data_numbers(nb):
    nb.start('Data volumes and provenance')
    quality_path = RESULTS/'data_quality.json'
    quality, src = read_json(quality_path), rel(quality_path)
    sources = quality['price_sources']
    check(quality['total_price_rows'] == sum(item['rows'] for item in sources), 'Price rows do not add up')
    nb.add('PriceRows', num(quality['total_price_rows']), quality['total_price_rows'], src, 'total_price_rows',
           'ERCOT real-time hub and load-zone 15-minute price rows in the four yearly Parquet partitions')
    for item in sources:
        year = item['year']
        nb.add('PriceRows'+yr(year), num(item['rows']), item['rows'], src, f'price_sources[year={year}].rows',
               f'Price rows kept for {year} (the 2026 file ends in October)')
        nb.add('PriceInputRows'+yr(year), num(item['input_rows']), item['input_rows'], src,
               f'price_sources[year={year}].input_rows', f'Price rows read from the {year} ERCOT workbook')
    duplicates = sum(item['duplicate_rows_removed'] for item in sources)
    invalid = sum(item['invalid_rows_removed'] for item in sources)
    nb.add('PriceDuplicateRowsRemoved', num(duplicates), duplicates, src, 'sum of duplicate_rows_removed',
           'Price rows dropped as repeated (timestamp, point, type) keys')
    nb.add('PriceInvalidRowsRemoved', num(invalid), invalid, src, 'sum of invalid_rows_removed',
           'Price rows dropped for a missing timestamp or non-finite price')
    parquet = sum(item['parquet_bytes'] for item in sources)
    nb.add('PriceParquetMiB', num(parquet/2**20, 1), parquet, src, 'sum(parquet_bytes)/2^20',
           'Size of the four zstd Parquet price partitions (MiB)')
    points = sorted(set().union(*[item['settlement_points'] for item in sources]))
    nb.add('PriceSettlementPoints', num(len(points)), points, src, 'count of distinct price_sources[].settlement_points',
           'Named hub and load-zone settlement points in the price lake')
    paths = sorted((DATA/'processed').glob('prices_*.parquet'))
    connection = duckdb.connect()
    series, kinds, rows = connection.execute("""SELECT count(DISTINCT (settlement_point, point_type)),
        count(DISTINCT point_type), count(*) FROM read_parquet(?)""", [[str(path) for path in paths]]).fetchone()
    connection.close()
    check(rows == quality['total_price_rows'], 'Parquet rows differ from data_quality.json')
    lake = 'data/processed/prices_*.parquet'
    nb.add('PriceSeries', num(series), series, lake, 'count(DISTINCT (settlement_point, point_type))',
           'Point-type series in the price lake (load zones appear as LZ and LZEW)')
    nb.add('PricePointTypes', num(kinds), kinds, lake, 'count(DISTINCT point_type)',
           'Settlement point types in the price lake (AH, HU, LZ, LZEW, SH)')
    nb.add('EiaInputRows', num(quality['eia_input_rows']), quality['eia_input_rows'], src, 'eia_input_rows',
           'EIA-930 balance rows read across all balancing authorities (four July-December files)')
    check(quality['study_hours'] == quality['expected_study_hours'], 'Study hours are incomplete')
    nb.add('StudyHours', num(quality['study_hours']), quality['study_hours'], src, 'study_hours',
           'July-October hours in the joined study table, 2023-2026')
    by_year = {int(year): count for year, count in quality['by_year'].items()}
    for year, count in by_year.items():
        nb.add('SeasonHours'+yr(year), num(count), count, src, f'by_year[{year}]', f'July-October hours in {year}')
    check(len(set(by_year.values())) == 1, 'Seasons differ in length')
    hours = next(iter(by_year.values()))
    check(hours % 24 == 0, 'A season is not a whole number of days')
    nb.add('SeasonHours', num(hours), hours, src, 'by_year (equal in every year)', 'Hours in one July-October season')
    nb.add('SeasonDays', num(hours//24), hours//24, src, 'by_year/24', 'Days in one July-October season')
    nb.add('SeasonYears', num(len(by_year)), len(by_year), src, 'count of by_year', 'Seasons in the study')
    nb.add('IncompletePriceHours', num(quality['incomplete_price_hours']), quality['incomplete_price_hours'], src,
           'incomplete_price_hours', 'Study hours without four 15-minute hub prices')
    missing = sum(quality['missing_join_columns'].values())
    nb.add('MissingJoinValues', num(missing), missing, src, 'sum of missing_join_columns',
           'Missing demand, net-load, temperature or gas values after the joins')
    for year, count in quality['battery_dispatch_missing_by_year'].items():
        nb.add('BatteryDispatchMissing'+yr(year), num(count), count, src, f'battery_dispatch_missing_by_year[{year}]',
               f'Study hours in {year} without EIA-930 battery dispatch')
        present = int(quality['expected_study_hours'])//len(YEARS)-int(count)
        nb.add('BatteryDispatchHours'+yr(year), num(present), present, src,
               f'expected_study_hours/4 - battery_dispatch_missing_by_year[{year}]',
               f'Study hours in {year} with an EIA-930 battery dispatch value (the hourly battery profile rests on these)')
    manifest_path = DATA/'source_manifest.json'
    manifest, msrc = read_json(manifest_path), rel(manifest_path)
    snapshots = manifest['sources']
    total = sum(item['bytes'] for item in snapshots)
    nb.add('SourceSnapshots', num(len(snapshots)), len(snapshots), msrc, 'len(sources)',
           'Bulk source snapshots with URL, retrieval time, size and SHA-256')
    nb.add('SourceSnapshotsMiB', num(total/2**20, 1), total, msrc, 'sum(bytes)/2^20', 'Total size of the snapshots (MiB)')
    nb.add('SourceSnapshotsMB', num(total/1e6, 1), total, msrc, 'sum(bytes)/10^6', 'Total size of the snapshots (MB)')
    providers = {'ERCOT': 'Ercot', 'EIA': 'Eia', 'Open-Meteo': 'OpenMeteo'}
    check({item['provider'] for item in snapshots} == set(providers), 'Unexpected provider in the source manifest')
    for provider, word in providers.items():
        chosen = [item for item in snapshots if item['provider'] == provider]
        size = sum(item['bytes'] for item in chosen)
        nb.add('SourceSnapshots'+word, num(len(chosen)), [item['filename'] for item in chosen], msrc,
               f'count of sources with provider={provider}', f'{provider} snapshots')
        nb.add('SourceSnapshots'+word+'MiB', num(size/2**20, 1), size, msrc, f'sum(bytes)/2^20 for provider={provider}',
               f'Size of the {provider} snapshots (MiB)')
    dates = sorted({pd.Timestamp(item['retrieved_utc']).date() for item in snapshots})
    check(len(dates) == 1, f'Snapshots were retrieved on several dates: {dates}')
    nb.add('SourceRetrievalDate', ieee_date(dates[0]), str(dates[0]), msrc, 'date of every retrieved_utc (UTC)',
           'Date on which every bulk snapshot was downloaded')
    cutoff = pd.Timestamp(manifest['study_cutoff'])
    nb.add('StudyCutoff', ieee_date(cutoff), manifest['study_cutoff'], msrc, 'study_cutoff', 'Last day of the study data')
    cities = {year: len(read_json(DATA/'raw'/f'weather_{year}.json')) for year in YEARS}
    check(len(set(cities.values())) == 1, 'Weather files differ in city count')
    nb.add('WeatherCities', num(cities[2023]), cities, 'data/raw/weather_*.json', 'number of city responses per file',
           'Cities averaged into the temperature control (Houston, Dallas, Austin)')
    database = DATA/'stream.sqlite'
    connection = sqlite3.connect(database.as_uri()+'?mode=ro&immutable=1', uri=True)
    try:
        observations, reports, series_live = connection.execute("""SELECT count(*), count(DISTINCT source_id),
            count(DISTINCT settlement_point||'|'||point_type) FROM observations WHERE mode='live'""").fetchone()
        low, high = connection.execute("""SELECT min(rows), max(rows) FROM reports WHERE source_id IN
            (SELECT DISTINCT source_id FROM observations WHERE mode='live')""").fetchone()
    finally:
        connection.close()
    check(low == high == series_live and observations == reports*low, 'Live reports differ in size')
    dsrc = rel(database)
    nb.add('LiveCaptureReports', num(reports), reports, dsrc, "count(DISTINCT source_id) WHERE mode='live'",
           'MIS reports in the first live capture (SQLite store)')
    nb.add('LiveLocationsPerReport', num(low), low, dsrc, 'reports.rows of every live report',
           'Settlement locations in each live report')
    nb.add('LiveObservations', num(observations), observations, dsrc, "count(*) WHERE mode='live'",
           'Live observations in the SQLite store')


def spike_numbers(nb):
    nb.start('Raw price tails (HB_HUBAVG, July-October)')
    seasons = read_results('season_summary.csv').set_index('year')
    src = 'results/season_summary.csv'
    for year, row in seasons.iterrows():
        for threshold in THRESHOLDS:
            word = THRESHOLD_WORDS[threshold]
            rate, hours = row[f'spike_{threshold}_rate'], int(row[f'spike_{threshold}_hours'])
            check(abs(rate*row.hours-hours) < 1e-9, 'Spike rate and hours disagree')
            nb.add(f'RawSpikeRate{word}'+yr(year), pct(rate), rate, src, f'spike_{threshold}_rate',
                   f'Share of {year} season hours with a 15-minute hub price >= USD {threshold:,}/MWh')
            nb.add(f'SpikeHours{word}'+yr(year), num(hours), hours, src, f'spike_{threshold}_hours',
                   f'Hours in {year} with a 15-minute hub price >= USD {threshold:,}/MWh (of {int(row.hours):,})')
        nb.add('MeanPrice'+yr(year), num(row.mean_price, 2), row.mean_price, src, 'mean_price',
               f'Mean hourly HB_HUBAVG price in {year} (USD/MWh)')
        nb.add('MaxPrice'+yr(year), num(row.max_price, 2), row.max_price, src, 'max_price',
               f'Highest 15-minute HB_HUBAVG price in the {year} season (USD/MWh)')
        nb.add('PriceNinetyNine'+yr(year), num(row.p99_price, 2), row.p99_price, src, 'p99_price',
               f'99th percentile of the hourly maximum 15-minute price in {year} (USD/MWh)')
        nb.add('MeanDemandGW'+yr(year), num(row.mean_demand_mw/1000, 1), row.mean_demand_mw, src, 'mean_demand_mw/1000',
               f'Mean ERCOT demand in the {year} season (GW)')
        nb.add('MeanNetLoadGW'+yr(year), num(row.mean_net_load_mw/1000, 1), row.mean_net_load_mw, src,
               'mean_net_load_mw/1000', f'Mean net load (demand minus solar and wind) in {year} (GW)')
        nb.add('MeanTemperature'+yr(year), num(row.mean_temperature_c, 1), row.mean_temperature_c, src,
               'mean_temperature_c', f'Mean three-city temperature in the {year} season (degrees C)')
    for threshold in THRESHOLDS:
        first, last = seasons.loc[2023, f'spike_{threshold}_rate'], seasons.loc[2026, f'spike_{threshold}_rate']
        decline = 1-last/first
        nb.add(f'RawSpikeRateDecline{THRESHOLD_WORDS[threshold]}', pct(decline, 1), decline, src,
               f'1 - spike_{threshold}_rate[2026]/spike_{threshold}_rate[2023]',
               f'Relative fall of the raw USD {threshold:,} spike rate from 2023 to 2026')
    monthly = read_results('monthly_summary.csv')
    for row in monthly.itertuples():
        name = MONTHS[row.month]+yr(row.year)
        nb.add('MonthlySpikeRateFiveHundred'+name, pct(row.spike_500_rate), row.spike_500_rate, 'results/monthly_summary.csv',
               'spike_500_rate', f'Share of {MONTHS[row.month]} {row.year} hours with a price >= USD 500/MWh')
        nb.add('MonthlyMeanPrice'+name, num(row.mean_price, 2), row.mean_price, 'results/monthly_summary.csv',
               'mean_price', f'Mean hourly hub price in {MONTHS[row.month]} {row.year} (USD/MWh)')
    nb.start('Hourly profiles (mean by local hour)')
    profiles, psrc = read_results('hourly_profiles.csv'), 'results/hourly_profiles.csv'
    for year, group in profiles.groupby('year'):
        peak = group.loc[group.net_load_mw.idxmax()]
        nb.add('NetLoadPeakGW'+yr(year), num(peak.net_load_mw/1000, 1), peak.net_load_mw, psrc, 'max over hours of net_load_mw/1000',
               f'Highest mean net load by local hour in {year} (GW)')
        nb.add('NetLoadPeakHour'+yr(year), f'{int(peak.hour):02d}:00', int(peak.hour), psrc, 'hour of that maximum',
               f'Local hour (start) of the {year} net-load peak')
        dispatch = group.dropna(subset=['battery_net_mw'])
        if len(dispatch) == 24:
            top, bottom = dispatch.loc[dispatch.battery_net_mw.idxmax()], dispatch.loc[dispatch.battery_net_mw.idxmin()]
            nb.add('BatteryDischargePeakGW'+yr(year), num(top.battery_net_mw/1000, 2), top.battery_net_mw, psrc,
                   'max over hours of battery_net_mw/1000', f'Highest mean net battery discharge by hour in {year} (GW)')
            nb.add('BatteryDischargePeakHour'+yr(year), f'{int(top.hour):02d}:00', int(top.hour), psrc, 'hour of that maximum',
                   f'Local hour (start) of the {year} discharge peak')
            nb.add('BatteryNetLowGW'+yr(year), num(bottom.battery_net_mw/1000, 2), bottom.battery_net_mw, psrc,
                   'min over hours of battery_net_mw/1000',
                   f'Lowest mean net battery output by local hour in {year} (GW; negative means net charging)')
            nb.add('BatteryNetLowHour'+yr(year), f'{int(bottom.hour):02d}:00', int(bottom.hour), psrc, 'hour of that minimum',
                   f'Local hour (start) of the {year} lowest net battery output')
            if bottom.battery_net_mw < 0:
                # Only a negative hourly mean is net charging. In 2024 and 2025 the EIA-930 battery series never
                # goes negative in any hourly mean, so no charging peak exists to report for those years.
                nb.add('BatteryChargePeakGW'+yr(year), num(-bottom.battery_net_mw/1000, 2), bottom.battery_net_mw, psrc,
                       '-min over hours of battery_net_mw/1000 (only when that minimum is negative)',
                       f'Highest mean net battery charging by local hour in {year} (GW)')
                nb.add('BatteryChargePeakHour'+yr(year), f'{int(bottom.hour):02d}:00', int(bottom.hour), psrc,
                       'hour of that minimum', f'Local hour (start) of the {year} charging peak')


def capacity_numbers(nb):
    nb.start('September battery inventory (EIA-860M, ERCO)')
    capacity, src = read_results('battery_capacity.csv').set_index('snapshot_year'), 'results/battery_capacity.csv'
    for year, row in capacity.iterrows():
        nb.add('BatteryCapacityMW'+yr(year), num(row.capacity_mw, 1), row.capacity_mw, src, 'capacity_mw',
               f'Operating battery nameplate capacity, September {year} (MW)')
        nb.add('BatteryCapacityGW'+yr(year), num(row.capacity_mw/1000, 1), row.capacity_mw, src, 'capacity_mw/1000',
               f'Operating battery nameplate capacity, September {year} (GW)')
        nb.add('BatteryEnergyMWh'+yr(year), num(row.energy_mwh, 1), row.energy_mwh, src, 'energy_mwh',
               f'Battery nameplate energy, September {year} (MWh)')
        nb.add('BatteryEnergyGWh'+yr(year), num(row.energy_mwh/1000, 1), row.energy_mwh, src, 'energy_mwh/1000',
               f'Battery nameplate energy, September {year} (GWh)')
        nb.add('BatteryUnits'+yr(year), num(row.units), row.units, src, 'units', f'Battery generator units, September {year}')
        nb.add('BatteryDurationHours'+yr(year), num(row.energy_mwh/row.capacity_mw, 2), row.energy_mwh/row.capacity_mw, src,
               'energy_mwh/capacity_mw', f'Fleet energy-to-power ratio, September {year} (hours)')
    growth = capacity.loc[2026, 'capacity_mw']/capacity.loc[2023, 'capacity_mw']
    nb.add('BatteryCapacityGrowth', num(growth, 1), growth, src, 'capacity_mw[2026]/capacity_mw[2023]',
           'Multiple by which capacity grew from September 2023 to September 2026')
    added = (capacity.loc[2026, 'capacity_mw']-capacity.loc[2023, 'capacity_mw'])/1000
    nb.add('BatteryCapacityAddedGW', num(added, 1), added, src, '(capacity_mw[2026]-capacity_mw[2023])/1000',
           'Capacity added between the 2023 and 2026 snapshots (GW)')


def matching_numbers(nb):
    nb.start('Matched comparisons (reference 2023, 300-day bootstrap)')
    matched, src = read_results('matched_comparisons.csv'), 'results/matched_comparisons.csv'
    analysis = CODE/'analysis.py'
    for row in matched.itertuples():
        name = THRESHOLD_WORDS[row.threshold]+yr(row.year)
        label = f'{row.year} vs 2023, USD {row.threshold:,}'
        nb.add('MatchedRefRate'+name, pct(row.reference_rate), row.reference_rate, src, 'reference_rate',
               f'Standardized 2023 spike rate on common cells ({label})')
        nb.add('MatchedCompRate'+name, pct(row.comparison_rate), row.comparison_rate, src, 'comparison_rate',
               f'Standardized comparison-year spike rate ({label})')
        nb.add('MatchedDiff'+name, points(row.difference), row.difference, src, 'difference*100',
               f'Standardized rate difference in percentage points ({label})')
        nb.add('MatchedDiffLow'+name, points(row.ci_low), row.ci_low, src, 'ci_low*100',
               f'Lower end of the 95% day-bootstrap interval, pp ({label})')
        nb.add('MatchedDiffHigh'+name, points(row.ci_high), row.ci_high, src, 'ci_high*100',
               f'Upper end of the 95% day-bootstrap interval, pp ({label})')
        relative = 1-row.comparison_rate/row.reference_rate
        nb.add('MatchedRelativeDecline'+name, pct(relative, 1), relative, src, '1 - comparison_rate/reference_rate',
               f'Relative reduction of the standardized rate ({label})')
    columns = ['common_strata', 'reference_coverage', 'comparison_coverage', 'net_load_smd', 'temperature_smd']
    for year, group in matched.groupby('year'):
        check(len(group[columns].drop_duplicates()) == 1, f'Matching support differs across thresholds in {year}')
        row = group.iloc[0]
        nb.add('MatchedCommonStrata'+yr(year), num(row.common_strata), row.common_strata, src, 'common_strata',
               f'Cells shared by 2023 and {year}')
        nb.add('MatchedRefCoverage'+yr(year), pct(row.reference_coverage, 1), row.reference_coverage, src, 'reference_coverage',
               f'Share of 2023 hours on common support when compared with {year}')
        nb.add('MatchedCompCoverage'+yr(year), pct(row.comparison_coverage, 1), row.comparison_coverage, src,
               'comparison_coverage', f'Share of {year} hours on common support')
        nb.add('MatchedNetLoadSMD'+yr(year), num(row.net_load_smd, 3), row.net_load_smd, src, 'net_load_smd',
               f'Standardized mean difference in net load after matching ({year} vs 2023)')
        nb.add('MatchedTemperatureSMD'+yr(year), num(row.temperature_smd, 3), row.temperature_smd, src, 'temperature_smd',
               f'Standardized mean difference in temperature after matching ({year} vs 2023)')
    worst = matched[['net_load_smd', 'temperature_smd']].abs().to_numpy().max()
    nb.add('MatchedMaxAbsSMD', num(worst, 3), worst, src, 'max |net_load_smd|, |temperature_smd|',
           'Largest absolute standardized mean difference across the matched comparisons')
    replicates = function_default(analysis, 'matched_estimate', 'bootstrap')
    asrc = rel(analysis)
    nb.add('MatchingBootstrapReplicates', num(replicates), replicates, asrc, 'matched_estimate(bootstrap=...) default',
           'Day-bootstrap replicates per matched comparison')
    for name, parameter, meaning in [('MatchingNetLoadBins', 'quantiles', 'Net-load quantile bins (quintiles)'),
                                     ('MatchingTemperatureBinC', 'temperature_bin', 'Temperature bin width (degrees C)'),
                                     ('MatchingHourBlock', 'hour_block', 'Local-hour block length (hours)')]:
        value = function_default(analysis, 'strata_frame', parameter)
        nb.add(name, num(value), value, asrc, f'strata_frame({parameter}=...) default', meaning)
    nb.start('Matching sensitivity (2026 vs 2023, USD 500, bootstrap off)')
    sensitivity, ssrc = read_results('matching_sensitivity.csv'), 'results/matching_sensitivity.csv'
    primary = matched.loc[matched.year.eq(2026) & matched.threshold.eq(500)].iloc[0]
    base = sensitivity.loc[sensitivity.net_load_bins.eq(5) & sensitivity.temperature_bin_c.eq(5) & sensitivity.hour_block.eq(3)]
    check(len(base) == 1 and math.isclose(base.difference.iloc[0], primary.difference, abs_tol=1e-15),
          'The primary specification is missing from the sensitivity table')
    nb.add('SensitivityVariants', num(len(sensitivity)), len(sensitivity), ssrc, 'rows',
           'Coarsening variants (including the primary specification)')
    for name, printed, value, formula, meaning in [
            ('SensitivityDiffMin', points(sensitivity.difference.min()), sensitivity.difference.min(), 'min(difference)*100',
             'Most negative difference across variants (pp)'),
            ('SensitivityDiffMax', points(sensitivity.difference.max()), sensitivity.difference.max(), 'max(difference)*100',
             'Least negative difference across variants (pp)'),
            ('SensitivityRefCoverageMin', pct(sensitivity.reference_coverage.min(), 1), sensitivity.reference_coverage.min(),
             'min(reference_coverage)', 'Lowest 2023 common-support share across variants'),
            ('SensitivityRefCoverageMax', pct(sensitivity.reference_coverage.max(), 1), sensitivity.reference_coverage.max(),
             'max(reference_coverage)', 'Highest 2023 common-support share across variants'),
            ('SensitivityCompCoverageMin', pct(sensitivity.comparison_coverage.min(), 1), sensitivity.comparison_coverage.min(),
             'min(comparison_coverage)', 'Lowest 2026 common-support share across variants'),
            ('SensitivityCompCoverageMax', pct(sensitivity.comparison_coverage.max(), 1), sensitivity.comparison_coverage.max(),
             'max(comparison_coverage)', 'Highest 2026 common-support share across variants'),
            ('SensitivityStrataMin', num(sensitivity.common_strata.min()), sensitivity.common_strata.min(), 'min(common_strata)',
             'Fewest common cells across variants'),
            ('SensitivityStrataMax', num(sensitivity.common_strata.max()), sensitivity.common_strata.max(), 'max(common_strata)',
             'Most common cells across variants')]:
        nb.add(name, printed, value, ssrc, formula, meaning)
    worst = sensitivity[['net_load_smd', 'temperature_smd']].abs().to_numpy().max()
    nb.add('SensitivityMaxAbsSMD', num(worst, 3), worst, ssrc, 'max |net_load_smd|, |temperature_smd|',
           'Largest absolute standardized mean difference across variants')
    low, high = sensitivity.loc[sensitivity.difference.idxmin()], sensitivity.loc[sensitivity.difference.idxmax()]
    return dict(low=low, high=high)


def support_numbers(nb):
    """Where the matched differences come from: the ten-bin support, and the cells shared by all four seasons.

    Recomputed with texasgrid.analysis (strata_frame, matched_estimate without bootstrap) from the seasonal panel,
    and checked against results/matching_sensitivity.csv and results/matched_comparisons.csv.
    """
    nb.start('Matching support: the ten-bin variant and the cells shared by all four seasons')
    sys.path.insert(0, str(REPO/'src'))
    from texasgrid.analysis import strata_frame, matched_estimate
    panel = DATA/'processed'/'study_hourly.parquet'
    study, src = pd.read_parquet(panel), rel(panel)
    sensitivity, matched = read_results('matching_sensitivity.csv'), read_results('matched_comparisons.csv')
    default, ten = strata_frame(study), strata_frame(study, 10, 5, 3)

    def years(frame, year):
        return frame.loc[frame.year.eq(2023)], frame.loc[frame.year.eq(year)]

    primary = matched.loc[matched.year.eq(2026) & matched.threshold.eq(500)].iloc[0]
    check(math.isclose(matched_estimate(*years(default, 2026), 'spike_500', bootstrap=0)['difference'], primary.difference,
                       abs_tol=1e-12), 'The default cells no longer reproduce results/matched_comparisons.csv')
    saved = sensitivity.loc[sensitivity.net_load_bins.eq(10) & sensitivity.temperature_bin_c.eq(5) & sensitivity.hour_block.eq(3)]
    check(len(saved) == 1 and math.isclose(saved.difference.iloc[0], sensitivity.difference.max(), abs_tol=1e-15),
          'The ten-bin variant is no longer the smallest decline in results/matching_sensitivity.csv')
    ten_reference, ten_comparison = years(ten, 2026)
    estimate = matched_estimate(ten_reference, ten_comparison, 'spike_500', bootstrap=0)
    check(math.isclose(estimate['difference'], saved.difference.iloc[0], abs_tol=1e-12),
          'The ten-bin estimate differs from results/matching_sensitivity.csv')
    shared = set(ten_reference.stratum) & set(ten_comparison.stratum)
    kept_reference, kept_comparison = ten_reference.stratum.isin(shared), ten_comparison.stratum.isin(shared)
    dropped = ten_reference.loc[~kept_reference]
    dropped_spikes = dropped.loc[dropped.spike_500.eq(1)]
    top_decile = np.quantile(study.loc[study.year.le(2025), 'net_load_mw'], 0.9)
    check(len(dropped_spikes) > 0 and bool(dropped_spikes.net_load_mw.ge(top_decile).all()),
          'Not every 2023 spike hour outside the ten-bin support is in the top residual-demand decile')
    nb.add('TenBinDroppedHours', num(len(dropped)), len(dropped), src, '2023 hours whose ten-bin cell has no 2026 hour',
           '2023 hours outside the ten-bin common support (2026 vs 2023)')
    nb.add('TenBinDroppedSpikeHours', num(len(dropped_spikes)), len(dropped_spikes), src, 'spike_500 hours among them',
           '2023 USD 500 spike hours outside the ten-bin common support (all in the top residual-demand decile of 2023-2025)')
    coolest = float(dropped_spikes.temperature_c.min())
    nb.add('TenBinDroppedSpikeMinTempC', num(math.floor(coolest*10)/10, 1), coolest, src, 'min(temperature_c) of those hours',
           'Lowest temperature among those spike hours (degrees C, rounded down)')
    default_reference, default_comparison = years(default, 2026)
    trimmed = matched_estimate(default_reference.loc[kept_reference], default_comparison.loc[kept_comparison], 'spike_500', bootstrap=0)
    nb.add('TenBinTrimDefaultDiff', points(trimmed['difference']), trimmed['difference'], src,
           'difference*100, default cells on the hours of the ten-bin common support',
           'Matched difference 2026 vs 2023 at USD 500 with the default cells, restricted to the ten-bin support (pp)')
    seasons = [default.loc[default.year.eq(year)] for year in YEARS]
    common = sorted(set.intersection(*[set(frame.stratum) for frame in seasons]))
    reference = seasons[0]
    nb.add('AllSeasonCells', num(len(common)), len(common), src, 'cells (default definition) present in all four seasons',
           'Cells shared by all four seasons')
    nb.add('AllSeasonRefCoverage', pct(reference.stratum.isin(common).mean(), 1), float(reference.stratum.isin(common).mean()),
           src, 'share of 2023 hours in those cells', 'Share of 2023 hours in the cells shared by all four seasons')
    for threshold in THRESHOLDS:
        label = f'spike_{threshold}'
        for year, frame in zip(YEARS[1:], seasons[1:]):
            result = matched_estimate(reference.loc[reference.stratum.isin(common)], frame.loc[frame.stratum.isin(common)],
                                      label, bootstrap=0)
            check(result['common_strata'] == len(common), 'Restricted comparison lost shared cells')
            name = THRESHOLD_WORDS[threshold]+yr(year)
            nb.add('AllSeasonDiff'+name, points(result['difference']), result['difference'], src,
                   'difference*100 on the cells shared by all four seasons (2023 weights)',
                   f'Matched difference {year} vs 2023 at USD {threshold:,} on the cells shared by all four seasons (pp)')
            if year == 2026:
                nb.add('AllSeasonRefRate'+THRESHOLD_WORDS[threshold], pct(result['reference_rate']), result['reference_rate'], src,
                       'reference_rate on the shared cells', f'Standardized 2023 rate at USD {threshold:,} on the shared cells')


def storage_numbers(nb):
    nb.start('Storage energy margins (1 MW price taker, July-October)')
    summary, src = read_results('arbitrage_summary.csv'), 'results/arbitrage_summary.csv'
    daily, dsrc = read_results('arbitrage_daily.csv'), 'results/arbitrage_daily.csv'
    assumptions_path = RESULTS/'storage_assumptions.json'
    assumptions, asrc = read_json(assumptions_path), rel(assumptions_path)
    check(assumptions['days_solved'] == len(daily) == summary.days.sum(), 'Storage day counts disagree')
    check(assumptions['milp_days'] == int(daily.milp_required.sum()) == summary.milp_days.sum(), 'MILP day counts disagree')
    recomputed = daily.groupby(['year', 'hub', 'energy_mwh']).agg(oracle=('oracle_usd', 'mean'), fixed=('fixed_clock_usd', 'mean'))
    for row in summary.itertuples():
        key = (row.year, row.hub, row.energy_mwh)
        check(math.isclose(recomputed.loc[key, 'oracle'], row.oracle_usd_per_mw_day, rel_tol=1e-12)
              and math.isclose(recomputed.loc[key, 'fixed'], row.fixed_clock_usd_per_mw_day, rel_tol=1e-12),
              f'Daily storage file does not reproduce the summary for {key}')
    table = summary.set_index(['hub', 'energy_mwh', 'year'])
    for (hub, energy), group in summary.groupby(['hub', 'energy_mwh']):
        case = HUB_WORDS[hub]+ENERGY_WORDS[energy]
        label = f'{hub}, 1 MW/{energy} MWh'
        for row in group.itertuples():
            for metric, column, policy in [('Foresight', 'oracle_usd_per_mw_day', 'perfect-foresight'),
                                           ('FixedClock', 'fixed_clock_usd_per_mw_day', 'fixed-clock')]:
                value = getattr(row, column)
                nb.add(metric+case+yr(row.year), num(value, 1), value, src, column,
                       f'Mean daily {policy} energy margin, {label}, {row.year} (USD per MW-day)')
                nb.add(metric+'Rounded'+case+yr(row.year), num(value), value, src, f'{column}, no decimals',
                       f'Same as \\{metric}{case}{yr(row.year)}, rounded to whole dollars')
            capture = row.fixed_clock_usd_per_mw_day/row.oracle_usd_per_mw_day
            nb.add('FixedClockCapture'+case+yr(row.year), pct(capture, 1), capture, src,
                   'fixed_clock_usd_per_mw_day/oracle_usd_per_mw_day', f'Fixed-clock margin as a share of foresight, {label}, {row.year}')
            if row.year > 2023:
                for metric, column in [('ForesightDecline', 'oracle_usd_per_mw_day'), ('FixedClockDecline', 'fixed_clock_usd_per_mw_day')]:
                    first = table.loc[(hub, energy, 2023), column]
                    decline = 1-getattr(row, column)/first
                    nb.add(metric+case+yr(row.year), pct(decline, 1), decline, src, f'1 - {column}[{row.year}]/{column}[2023]',
                           f'Fall of the mean margin from 2023 to {row.year}, {label}')
    for year in YEARS:
        for metric, column in [('DurationUpliftForesight', 'oracle_usd_per_mw_day'), ('DurationUpliftFixedClock', 'fixed_clock_usd_per_mw_day')]:
            uplift = table.loc[('HB_HUBAVG', 4, year), column]/table.loc[('HB_HUBAVG', 2, year), column]-1
            nb.add(metric+yr(year), pct(uplift, 1), uplift, src, f'{column}[4 MWh]/{column}[2 MWh] - 1 (HB_HUBAVG)',
                   f'Extra mean margin from 4 MWh instead of 2 MWh at HB_HUBAVG in {year}')
    hubavg = daily.loc[daily.hub.eq('HB_HUBAVG') & daily.energy_mwh.eq(2)]
    for year, group in hubavg.groupby('year'):
        ranked = group.oracle_usd.sort_values(ascending=False)
        negative = int(group.fixed_clock_usd.lt(0).sum())
        for name, printed, value, formula, meaning in [
                ('ForesightMedian', num(group.oracle_usd.median(), 1), group.oracle_usd.median(), 'median(oracle_usd)',
                 'Median daily foresight margin (USD per MW-day)'),
                ('ForesightMax', num(group.oracle_usd.max(), 1), group.oracle_usd.max(), 'max(oracle_usd)',
                 'Best single day under perfect foresight (USD per MW-day)'),
                ('FixedClockMedian', num(group.fixed_clock_usd.median(), 1), group.fixed_clock_usd.median(),
                 'median(fixed_clock_usd)', 'Median daily fixed-clock margin (USD per MW-day)'),
                ('FixedClockMin', num(group.fixed_clock_usd.min(), 1), group.fixed_clock_usd.min(), 'min(fixed_clock_usd)',
                 'Worst single fixed-clock day (USD per MW-day)'),
                ('FixedClockNegativeDays', num(negative), negative, 'count(fixed_clock_usd < 0)',
                 'Days on which the fixed-clock policy lost money'),
                ('ForesightTopTenShare', pct(ranked.head(10).sum()/ranked.sum(), 1), ranked.head(10).sum()/ranked.sum(),
                 'sum of the 10 largest oracle_usd / sum(oracle_usd)', 'Share of the season foresight total earned on its 10 best days')]:
            nb.add(name+yr(year), printed, value, dsrc, formula, meaning+f', HB_HUBAVG 1 MW/2 MWh, {year}')
    for year, group in daily.groupby('year'):
        count = int(group.milp_required.sum())
        nb.add('StorageMilpDays'+yr(year), num(count), count, dsrc, 'count(milp_required)',
               f'Daily cases in {year} whose LP relaxation cycled and needed the MILP')
    nb.add('StorageDailyCases', num(assumptions['days_solved']), assumptions['days_solved'], asrc, 'days_solved',
           'Daily dispatch problems solved (4 seasons x 123 days x 4 hub/size cases)')
    nb.add('StorageMilpDays', num(assumptions['milp_days']), assumptions['milp_days'], asrc, 'milp_days',
           'Daily cases that needed the operating-mode MILP correction')
    nb.add('StorageMilpShare', pct(assumptions['milp_days']/assumptions['days_solved'], 1),
           assumptions['milp_days']/assumptions['days_solved'], asrc, 'milp_days/days_solved', 'Share of daily cases needing the MILP')
    nb.add('StorageMaxMipGap', sci(assumptions['max_mip_gap']), assumptions['max_mip_gap'], asrc, 'max_mip_gap',
           'Largest relative MILP gap reported by HiGHS')
    nb.add('StorageSolveSeconds', num(assumptions['wall_seconds'], 1), assumptions['wall_seconds'], asrc, 'wall_seconds',
           'Wall time to solve every daily case on the project laptop (s)')
    days = set(summary.days)
    check(len(days) == 1, 'Seasons have different numbers of storage days')
    nb.add('StorageDaysPerYear', num(days.pop()), int(summary.days.iloc[0]), src, 'days', 'Days per season in each storage case')
    nb.add('StorageHubs', num(summary.hub.nunique()), sorted(summary.hub.unique()), src, 'count(DISTINCT hub)',
           'Hubs in the storage benchmark')
    nb.add('StoragePowerMW', num(assumptions['power_mw']), assumptions['power_mw'], asrc, 'power_mw', 'Battery power (MW)')
    small, large = sorted(assumptions['energy_mwh'])
    nb.add('StorageEnergySmallMWh', num(small), small, asrc, 'min(energy_mwh)', 'Main battery energy (MWh)')
    nb.add('StorageEnergyLargeMWh', num(large), large, asrc, 'max(energy_mwh)', 'Duration-sensitivity battery energy (MWh)')
    nb.add('StorageRoundTripEfficiency', pct(assumptions['round_trip_efficiency'], 0), assumptions['round_trip_efficiency'],
           asrc, 'round_trip_efficiency', 'Round-trip efficiency')
    nb.add('StorageIntervalHours', num(assumptions['interval_hours'], 2), assumptions['interval_hours'], asrc, 'interval_hours',
           'Settlement interval (hours)')
    windows = re.findall(r'if (\d+)<=hour<(\d+):', (CODE/'markets.py').read_text(encoding='utf-8'))
    check(len(windows) == 2, 'Fixed-clock windows not found in markets.py')
    msrc = rel(CODE/'markets.py')
    for (start, end), word in zip(windows, ['Charge', 'Discharge']):
        nb.add(f'FixedClock{word}Start', f'{int(start):02d}:00', int(start), msrc, 'fixed_clock_dispatch window start',
               f'Fixed-clock {word.lower()} window start (local time)')
        nb.add(f'FixedClock{word}End', f'{int(end):02d}:00', int(end), msrc, 'fixed_clock_dispatch window end (exclusive)',
               f'Fixed-clock {word.lower()} window end (local time)')


def plain_value(printed):
    """The number a printed value shows (percent signs dropped), for labels that reuse a macro's value."""
    return float(plain(printed).replace('\u2212', '-').replace(',', '').rstrip('%'))


def forecast_numbers(nb):
    nb.start('Spike-risk forecasting (target: hub price >= USD 200 in the hour)')
    metrics, src = read_results('forecast_metrics.csv'), 'results/forecast_metrics.csv'
    protocol_path = RESULTS/'forecast_protocol.json'
    protocol, psrc = read_json(protocol_path), rel(protocol_path)
    predictions = pd.read_parquet(RESULTS/'test_predictions.parquet')
    tsrc = 'results/test_predictions.parquet'
    analysis = CODE/'analysis.py'
    asrc = rel(analysis)
    for row in metrics.itertuples():
        split = SPLITS[row.split]
        model = CANDIDATES.get(row.model) or BASELINES[row.model]
        label = f'{row.model}, {row.split}'
        nb.add(f'Brier{model}{split}', num(row.brier, 5), row.brier, src, 'brier', f'Brier score ({label})')
        nb.add(f'LogLoss{model}{split}', num(row.log_loss, 4), row.log_loss, src, 'log_loss', f'Log loss ({label})')
        if row.model not in CANDIDATES:
            continue
        true_positives = row.precision*row.alerts
        check(abs(true_positives-round(true_positives)) < 1e-9 and abs(row.recall*row.positives-true_positives) < 1e-9,
              f'Precision and recall do not give whole counts for {label}')
        true_positives = int(round(true_positives))
        for name, printed, value, formula, meaning in [
                ('AvgPrecision', num(row.average_precision, 3), row.average_precision, 'average_precision', 'Average precision'),
                ('RocAuc', num(row.roc_auc, 3), row.roc_auc, 'roc_auc', 'ROC AUC'),
                ('Precision', num(row.precision, 3), row.precision, 'precision', 'Alert precision at the validation threshold'),
                ('Recall', num(row.recall, 3), row.recall, 'recall', 'Alert recall at the validation threshold'),
                ('Alerts', num(row.alerts), row.alerts, 'alerts', 'Hours with an alert'),
                ('TruePositives', num(true_positives), true_positives, 'precision*alerts', 'Alerts in spike hours'),
                ('FalsePositives', num(row.alerts-true_positives), row.alerts-true_positives, 'alerts - true positives',
                 'Alerts in hours without a spike'),
                ('MissedPositives', num(row.positives-true_positives), row.positives-true_positives,
                 'positives - true positives', 'Spike hours without an alert')]:
            nb.add(f'{name}{model}{split}', printed, value, src, formula, f'{meaning} ({label})')
    for name, model in CANDIDATES.items():
        thresholds = set(metrics.loc[metrics.model.eq(name), 'alert_threshold'])
        check(len(thresholds) == 1, f'Alert threshold differs between splits for {name}')
        value = thresholds.pop()
        nb.add('AlertThreshold'+model, num(value, 3), value, src, 'alert_threshold',
               f'Probability threshold chosen by maximum validation F1 ({name})')
    validation = metrics.loc[metrics.split.eq('validation_2025') & metrics.model.isin(list(CANDIDATES))]
    selected = protocol['selected_model']
    check(validation.loc[validation.brier.idxmin(), 'model'] == selected, 'The selected model is not the validation Brier minimum')
    nb.add('SelectedModel', tex_escape(selected), selected, psrc, 'selected_model',
           'Candidate with the lowest validation Brier score (as named in the code)')
    nb.add('SelectedAlertThreshold', num(protocol['alert_threshold'], 3), protocol['alert_threshold'], psrc, 'alert_threshold',
           'Alert threshold of the selected model')
    alert = predictions[selected].ge(protocol['alert_threshold'])
    label = predictions.label.astype(bool)
    counts = dict(alerts=int(alert.sum()), tp=int((alert & label).sum()), fp=int((alert & ~label).sum()), miss=int((~alert & label).sum()))
    test_row = metrics.loc[metrics.model.eq(selected) & metrics.split.eq('test_2026')].iloc[0]
    check(counts['alerts'] == test_row.alerts and counts['tp'] == round(test_row.precision*test_row.alerts),
          'Saved predictions do not reproduce the alert counts')
    for name, key, meaning in [('SelectedTestAlerts', 'alerts', 'Alerts on the 2026 test season'),
                               ('SelectedTestTruePositives', 'tp', 'Test alerts in spike hours'),
                               ('SelectedTestFalsePositives', 'fp', 'Test alerts in hours without a spike'),
                               ('SelectedTestMisses', 'miss', 'Test spike hours without an alert')]:
        nb.add(name, num(counts[key]), counts[key], tsrc, f'{selected} >= alert_threshold vs label', meaning+' (selected model)')
    sizes = dict(Train=protocol['train_n'], Validation=protocol['validation_n'], Test=protocol['test_n'])
    positives = dict(Train=protocol['train_prevalence']*protocol['train_n'])
    check(abs(positives['Train']-round(positives['Train'])) < 1e-6, 'Training positives are not a whole number')
    positives['Train'] = int(round(positives['Train']))
    for split, key in [('Validation', 'validation_2025'), ('Test', 'test_2026')]:
        values = set(metrics.loc[metrics.split.eq(key), 'positives'])
        check(len(values) == 1 and set(metrics.loc[metrics.split.eq(key), 'n']) == {sizes[split]}, f'{split} sizes disagree')
        positives[split] = int(values.pop())
    check(positives['Test'] == int(predictions.label.sum()) and len(predictions) == sizes['Test'], 'Test predictions differ')
    seasons = dict(Train='July-October 2023 and 2024', Validation='July-October 2025', Test='July-October 2026')
    for split in ('Train', 'Validation', 'Test'):
        nb.add(split+'Hours', num(sizes[split]), sizes[split], psrc, f'{split.lower()}_n', f'Hours in the {split.lower()} split ({seasons[split]})')
        nb.add(split+'Positives', num(positives[split]), positives[split], psrc if split == 'Train' else src,
               'train_prevalence*train_n' if split == 'Train' else 'positives', f'Spike hours in the {split.lower()} split')
        nb.add(split+'EventRate', pct(positives[split]/sizes[split]), positives[split]/sizes[split], psrc,
               'positives/hours', f'Spike frequency in the {split.lower()} split')
    recent = metrics.loc[metrics.model.eq('2025 prevalence') & metrics.split.eq('test_2026')].iloc[0]
    train = metrics.loc[metrics.model.eq('Training prevalence') & metrics.split.eq('test_2026')].iloc[0]
    check(math.isclose(protocol['test_brier_delta_vs_2025_prevalence'], test_row.brier-recent.brier, abs_tol=1e-12)
          and math.isclose(protocol['test_brier_delta_vs_prevalence'], test_row.brier-train.brier, abs_tol=1e-12),
          'Brier differences in the protocol do not match the metrics')
    for name, key, meaning in [('Recent', 'test_brier_delta_vs_2025_prevalence', 'the constant 2025 spike frequency'),
                               ('Train', 'test_brier_delta_vs_prevalence', 'the constant 2023-2024 spike frequency')]:
        interval = protocol['test_brier_delta_vs_2025_prevalence_95ci' if name == 'Recent' else 'test_brier_delta_95ci']
        check(interval[0] <= interval[1], f'Bootstrap interval out of order for {key}')
        nb.add('BrierDelta'+name, num(protocol[key], 5), protocol[key], psrc, key,
               f'Test Brier score of the selected model minus that of {meaning} (negative is better)')
        nb.add('BrierDelta'+name+'Low', num(interval[0], 5), interval[0], psrc, 'lower 2.5% of 1,000 paired day resamples',
               f'Lower end of the 95% paired day-bootstrap interval for that difference')
        nb.add('BrierDelta'+name+'High', num(interval[1], 5), interval[1], psrc, 'upper 97.5% of 1,000 paired day resamples',
               f'Upper end of the 95% paired day-bootstrap interval for that difference')
        reference = recent if name == 'Recent' else train
        skill = 1-test_row.brier/reference.brier
        nb.add('BrierSkill'+name, pct(skill, 1), skill, src, f'1 - brier(selected)/brier({reference.model})',
               f'Brier skill score of the selected model against {meaning}')
    choices = {node.args[1].elts[0].value for node in ast.walk(source_tree(analysis)) if isinstance(node, ast.Call)
               and isinstance(node.func, ast.Attribute) and node.func.attr == 'choice' and len(node.args) > 1
               and isinstance(node.args[1], ast.Tuple) and isinstance(node.args[1].elts[0], ast.Constant)}
    check(len(choices) == 1, f'Brier bootstrap sizes differ: {choices}')
    replicates = choices.pop()
    nb.add('BrierBootstrapReplicates', num(replicates), replicates, asrc, 'rng.choice(daily, (replicates, days))',
           'Paired day-bootstrap replicates for the Brier differences')
    nb.add('ForecastSeed', str(protocol['seed']), protocol['seed'], psrc, 'seed', 'Random seed for models and bootstraps')
    test_days = int(pd.Series(predictions.date).nunique())
    nb.add('ForecastTestDays', num(test_days), test_days, tsrc, 'count(DISTINCT date)', 'Local days resampled in the test bootstrap')
    nb.add('ForecastFeatureCount', num(len(protocol['features'])), protocol['features'], psrc, 'len(features)',
           'Inputs of the price + calendar models')
    target = int(source_match(analysis, r'features\[.label.\] = frame\.price_max\.ge\((\d+)\)'))
    nb.add('ForecastThreshold', num(target), target, asrc, 'price_max.ge(...) in price_features()',
           'Spike threshold of the forecast target (USD/MWh)')
    boosted = call_keywords(analysis, 'HistGradientBoostingClassifier')
    check(len(boosted) == 2 and boosted[0] == boosted[1], 'The two boosted models use different settings')
    settings = boosted[0]
    for name, key, decimals, meaning in [('BoostIterations', 'max_iter', 0, 'Boosting iterations'),
                                         ('BoostLearningRate', 'learning_rate', 2, 'Boosting learning rate'),
                                         ('BoostMaxLeafNodes', 'max_leaf_nodes', 0, 'Leaves per boosted tree'),
                                         ('BoostMinSamplesLeaf', 'min_samples_leaf', 0, 'Minimum hours per leaf'),
                                         ('BoostLTwoPenalty', 'l2_regularization', 0, 'L2 regularization of the boosted models')]:
        nb.add(name, num(settings[key], decimals), settings[key], asrc, f'HistGradientBoostingClassifier({key}=...)', meaning)
    logistic = call_keywords(analysis, 'LogisticRegression')
    check(len(logistic) == 1, 'Expected one logistic regression')
    nb.add('LogisticInverseRegularization', num(logistic[0]['C']), logistic[0]['C'], asrc, 'LogisticRegression(C=...)',
           'Inverse L2 regularization strength C of the logistic model (inputs standardized)')
    nb.start('Calibration of the selected model on the 2026 test season')
    probability = predictions[selected]
    mean_predicted, observed = float(probability.mean()), float(predictions.label.mean())
    nb.add('CalibMeanPredicted', pct(mean_predicted), mean_predicted, tsrc, f'mean({selected})', 'Mean predicted spike probability')
    nb.add('CalibObserved', pct(observed), observed, tsrc, 'mean(label)', 'Observed spike frequency')
    bins = reliability_bins(predictions, selected)
    top = bins.iloc[-1]
    error = float((bins.n*(bins.rate-bins.probability).abs()).sum()/bins.n.sum())
    for name, printed, value, formula, meaning in [
            ('CalibTopBinPredicted', pct(top.probability), top.probability, 'mean probability in the top decile bin',
             'Mean predicted probability in the highest of ten equal-count bins'),
            ('CalibTopBinObserved', pct(top.rate), top.rate, 'spike frequency in the top decile bin', 'Observed frequency in that bin'),
            ('CalibTopBinPositives', num(top.k), top.k, 'spike hours in the top decile bin', 'Spike hours in that bin'),
            ('CalibTopBinHours', num(top.n), top.n, 'hours in the top decile bin', 'Hours in that bin'),
            ('CalibTopBinPositiveShare', pct(top.k/positives['Test'], 1), top.k/positives['Test'],
             'top-bin spike hours / test spike hours', 'Share of all test spike hours that fall in the top bin'),
            ('CalibErrorTenBins', points(error, 2), error, 'sum_b n_b |observed_b - predicted_b| / n, x100',
             'Expected calibration error over ten equal-count bins (percentage points)')]:
        nb.add(name, printed, value, tsrc, formula, meaning)
    return bins


def reliability_bins(predictions, selected):
    """Ten equal-count bins of predicted probability, as in texasgrid.figures."""
    bins = pd.qcut(predictions[selected], 10, duplicates='drop')
    grouped = predictions.groupby(bins, observed=True).agg(probability=(selected, 'mean'), k=('label', 'sum'),
                                                          n=('label', 'size')).reset_index(drop=True)
    grouped['rate'] = grouped.k/grouped.n
    return grouped


def connectedness_numbers(nb):
    nb.start('Generalized FEVD connectedness (15 hubs and zones)')
    summary, src = read_results('connectedness_summary.csv').set_index('year'), 'results/connectedness_summary.csv'
    for year, row in summary.iterrows():
        nb.add('TotalConnectedness'+yr(year), pct(row.total_connectedness_pct/100, 2), row.total_connectedness_pct, src,
               'total_connectedness_pct', f'Total connectedness, {year} season')
        matrix = pd.read_csv(RESULTS/f'connectedness_{year}.csv', index_col=0).to_numpy()
        msrc = f'results/connectedness_{year}.csv'
        check(np.allclose(matrix.sum(axis=1), 1, atol=1e-12), f'Rows of the {year} matrix do not sum to one')
        total = (matrix.sum()-np.trace(matrix))/len(matrix)*100
        check(math.isclose(total, row.total_connectedness_pct, rel_tol=1e-12), f'Total connectedness differs for {year}')
        own, cross = np.diag(matrix), matrix[~np.eye(len(matrix), dtype=bool)]
        for name, value, formula in [('OwnShareMin', own.min(), 'min of the diagonal'), ('OwnShareMax', own.max(), 'max of the diagonal'),
                                     ('CrossShareMin', cross.min(), 'min off the diagonal'),
                                     ('CrossShareMax', cross.max(), 'max off the diagonal')]:
            nb.add(name+yr(year), pct(value, 1), value, msrc, formula, f'{formula.capitalize()} of the {year} FEVD share matrix')
    for name, column, meaning in [('ConnectednessNodes', 'nodes', 'Hubs and load zones in each VAR'),
                                  ('ConnectednessHours', 'hours', 'Differenced hourly observations per season'),
                                  ('VarLagOrder', 'lag_order', 'VAR lag order'),
                                  ('FevdHorizonHours', 'horizon_hours', 'FEVD horizon (hours)')]:
        values = set(summary[column])
        check(len(values) == 1, f'{column} differs between seasons')
        value = values.pop()
        nb.add(name, num(value), value, src, column, meaning)
    stable = int(summary.stable.astype(bool).sum())
    nb.add('StableVarCount', num(stable), stable, src, 'count(stable)', 'Seasonal VARs that pass the companion-matrix stability check')
    drop = summary.loc[2023, 'total_connectedness_pct']-summary.loc[2026, 'total_connectedness_pct']
    nb.add('ConnectednessDecline', num(drop, 2), drop, src, 'total[2023] - total[2026]',
           'Fall in total connectedness from 2023 to 2026 (percentage points)')
    nodes = int(summary.nodes.iloc[0])
    nb.add('UniformShare', pct(1/nodes, 2), 1/nodes, src, '1/nodes', 'Share each source would have if all were equal')


def system_numbers(nb):
    nb.start('System: query benchmark, hardware, API latency and live service')
    timing, src = read_results('query_benchmark.csv'), 'results/query_benchmark.csv'
    quality = read_json(RESULTS/'data_quality.json')
    check(set(timing.rows) == {quality['total_price_rows']}, 'Benchmark rows differ from the price lake')
    median = timing.groupby('engine').seconds.median()
    runs = timing.groupby('engine').size()
    check(set(runs) == {runs.iloc[0]}, 'Engines ran a different number of times')
    nb.add('QueryMedianDuckDB', num(median['DuckDB'], 4), median['DuckDB'], src, 'median(seconds) for DuckDB',
           'Median group-by time with DuckDB (s)')
    nb.add('QueryMedianPandas', num(median['pandas'], 4), median['pandas'], src, 'median(seconds) for pandas',
           'Median group-by time with pandas (s)')
    nb.add('QuerySpeedup', num(median['pandas']/median['DuckDB'], 1), median['pandas']/median['DuckDB'], src,
           'median pandas / median DuckDB', 'How many times faster DuckDB ran the same group-by')
    nb.add('QueryRuns', num(runs.iloc[0]), int(runs.iloc[0]), src, 'runs per engine', 'Timed runs per engine (alternating order)')
    rows = int(timing.rows.iloc[0])
    nb.add('QueryRows', num(rows), rows, src, 'rows', 'Parquet rows scanned by the benchmark query')
    nb.add('QueryRowsMillion', num(rows/1e6, 2), rows, src, 'rows/10^6', 'Rows scanned by the benchmark query (millions)')
    environment_path = RESULTS/'runtime_environment.json'
    environment, esrc = read_json(environment_path), rel(environment_path)
    # analysis.py records the platform and Python version. The processor, cores and memory of the laptop
    # that produced the committed results were added to the file by hand, so a re-run of the pipeline
    # drops them; the report then names the machine by its platform only.
    hardware = ['cpu', 'physical_cores', 'logical_processors', 'installed_ram_gib']
    machine_record = {key: environment.get(key) for key in ['platform', 'python']+hardware}
    if all(key in environment for key in hardware):
        nb.add('BenchmarkCpu', tex_escape(environment['cpu']), environment['cpu'], esrc, 'cpu', 'Benchmark processor')
        nb.add('BenchmarkCores', num(environment['physical_cores']), environment['physical_cores'], esrc, 'physical_cores', 'Physical cores')
        nb.add('BenchmarkLogicalProcessors', num(environment['logical_processors']), environment['logical_processors'], esrc,
               'logical_processors', 'Logical processors')
        nb.add('BenchmarkRamGiB', num(environment['installed_ram_gib'], 1), environment['installed_ram_gib'], esrc,
               'installed_ram_gib', 'Installed memory (GiB)')
        machine = (f"the authors' laptop ({nb['BenchmarkCpu']}, {nb['BenchmarkCores']} cores, "
                   f"{nb['BenchmarkRamGiB']}~GiB of memory)")
        machine_short = 'the laptop'
    else:
        print(f'WARNING: {esrc} does not describe the processor or memory: the pipeline was re-run on this machine. '
              'The report names the machine by its platform, and its timings are those of the re-run.')
        machine = (f"a {tex_escape(environment['platform'])} machine with Python~{tex_escape(environment['python'])} "
                   '(processor and memory not recorded)')
        machine_short = r'the machine that wrote \texttt{results/}'
    nb.add('BenchmarkMachine', machine, machine_record, esrc, 'cpu, physical_cores and installed_ram_gib when recorded, else platform and python',
           'Machine that produced the pipeline outputs in results/ (prose)')
    nb.add('BenchmarkMachineShort', machine_short, machine_record, esrc, "'the laptop' when the hardware is recorded",
           'Short name of that machine (prose)')
    nb.add('BenchmarkPython', tex_escape(environment['python']), environment['python'], esrc, 'python', 'Python version of the timed run')
    nb.add('DuckDBThreads', num(environment['duckdb_threads']), environment['duckdb_threads'], esrc, 'duckdb_threads', 'DuckDB threads')
    limit = re.fullmatch(r'(\d+)\s*GB', environment['duckdb_memory_limit'])
    check(limit, 'Unexpected DuckDB memory limit')
    nb.add('DuckDBMemoryLimitGB', num(int(limit.group(1))), environment['duckdb_memory_limit'], esrc, 'duckdb_memory_limit',
           'DuckDB memory limit (GB)')
    latency, lsrc = read_results('api_latency.csv'), 'results/api_latency.csv'
    checks = read_json(RESULTS/'submission_checks.json')['read_api_40_requests']
    overall, p95 = latency.milliseconds.median(), np.percentile(latency.milliseconds, 95)
    check(math.isclose(overall, checks['median_ms'], abs_tol=1e-9) and math.isclose(p95, checks['p95_ms'], abs_tol=1e-9),
          'API latency summary differs from submission_checks.json')
    nb.add('ApiRequests', num(len(latency)), len(latency), lsrc, 'rows', 'Timed read-API requests')
    nb.add('ApiConcurrency', num(checks['concurrency']), checks['concurrency'], 'results/submission_checks.json',
           'read_api_40_requests.concurrency', 'Concurrent clients in the API timing')
    nb.add('ApiErrors', num(checks['errors']), checks['errors'], 'results/submission_checks.json', 'read_api_40_requests.errors',
           'Failed requests in the API timing')
    nb.add('ApiMedianMs', num(overall, 1), overall, lsrc, 'median(milliseconds)', 'Median API response time (ms)')
    nb.add('ApiPNinetyFiveMs', num(p95, 1), p95, lsrc, '95th percentile (linear) of milliseconds', '95th-percentile API response time (ms)')
    for path, word in [('/api/overview', 'Overview'), ('/api/series?year=2026', 'Series'), ('/api/network?year=2026', 'Network'),
                       ('/api/live', 'Live')]:
        values = latency.loc[latency.path.eq(path), 'milliseconds']
        nb.add(f'ApiMedian{word}Ms', num(values.median(), 1), values.median(), lsrc, f'median(milliseconds) for {path}',
               f'Median response time of {path} (ms, {len(values)} requests)')
    stream, nodes_code = CODE/'stream.py', CODE/'nodes.py'
    report_type = source_match(stream, r"'reportTypeId':(\d+)")
    check(report_type == source_match(nodes_code, r"'reportTypeId':(\d+)"), 'Live poller and capture use different reports')
    nb.add('MisReportType', report_type, int(report_type), rel(stream), "params={'reportTypeId':...}",
           'ERCOT MIS report type of the 15-minute settlement point prices (NP6-905-CD)')
    stale = int(source_match(stream, r'stale=bool\(age>(\d+)\)'))
    nb.add('LiveStaleMinutes', num(stale), stale, rel(stream), 'stale=bool(age>...)', 'Age after which the live view is marked stale (minutes)')
    poll = int(source_match(stream, r'time\.sleep\(max\((\d+),args\.interval\)\)'))
    nb.add('PollMinimumSeconds', num(poll), poll, rel(stream), 'time.sleep(max(...,args.interval))',
           'Shortest interval between two polls of the watch process (seconds)')
    views = sorted(set(re.findall(r'data-view="([a-z]+)"', (REPO/'web'/'index.html').read_text(encoding='utf-8'))))
    nb.add('DashboardViews', num(len(views)), views, 'web/index.html', 'count of distinct data-view attributes',
           'Views of the browser dashboard (' + ', '.join(views) + ')')
    nb.start('Tests and reproduction')
    tests = {path.name: count_tests(path) for path in sorted((REPO/'tests').glob('test_*.py'))}
    nb.add('UnitTests', num(sum(tests.values())), tests, 'tests/test_*.py', 'count of test methods in TestCase classes',
           'Automated tests in the repository')
    nb.add('ScientificRegressionTests', num(tests['test_invariants.py']), tests['test_invariants.py'], 'tests/test_invariants.py',
           'count of test methods', 'Scientific invariant tests (time identity, price types, leakage, dispatch, FEVD, idempotence)')
    reproduction = read_json(RESULTS/'reproduction_check.json')
    check(reproduction['all_comparisons_passed'], 'The saved reproduction check did not pass')
    nb.add('ReproducedTables', num(len(reproduction['numerical_tables'])), [item['file'] for item in reproduction['numerical_tables']],
           'results/reproduction_check.json', 'len(numerical_tables)', 'Result tables compared in the isolated reproduction')
    nb.add('ReproducedPredictionRows', num(reproduction['prediction_rows']), reproduction['prediction_rows'],
           'results/reproduction_check.json', 'prediction_rows', 'Test predictions compared in the isolated reproduction')
    nb.add('ReproductionTolerance', sci(reproduction['floating_tolerance']['tables_absolute'], 0),
           reproduction['floating_tolerance']['tables_absolute'], 'results/reproduction_check.json',
           'floating_tolerance.tables_absolute', 'Absolute tolerance for table values in the reproduction')
    checks = read_json(RESULTS/'submission_checks.json')
    nb.add('FrozenSourcesVerified', num(checks['frozen_sources_verified']), checks['frozen_sources_verified'],
           'results/submission_checks.json', 'frozen_sources_verified', 'Source snapshots whose checksums were verified')
    rerun_path = RESULTS/'reproduction_rerun_linux.json'
    if rerun_path.exists():
        rerun, rsrc = read_json(rerun_path), rel(rerun_path)
        nb.add('LinuxRerunUnitTests', num(rerun['unit_tests']['run']), rerun['unit_tests']['run'], rsrc, 'unit_tests.run',
               'Tests run in the independent Linux re-run')
        nb.add('LinuxRerunFailures', num(rerun['unit_tests']['failures']), rerun['unit_tests']['failures'], rsrc,
               'unit_tests.failures', 'Test failures in the Linux re-run')
        nb.add('LinuxRerunSeconds', num(rerun['pipeline']['wall_clock_seconds']), rerun['pipeline']['wall_clock_seconds'], rsrc,
               'pipeline.wall_clock_seconds', 'Wall time of the full pipeline in the Linux re-run (s)')
        nb.add('LinuxRerunIdenticalTables', num(len(rerun['comparison_with_committed_results']['identical_values_rtol_1e-9'])),
               rerun['comparison_with_committed_results']['identical_values_rtol_1e-9'], rsrc,
               'len(identical_values_rtol_1e-9)', 'Result files with identical values (rtol 1e-9) in the Linux re-run')


def evidence_numbers(nb):
    nb.start('Evidence assistant')
    summary_path = RESULTS/'evidence_evaluation_summary.json'
    summary, src = read_json(summary_path), rel(summary_path)
    corpus = read_json(RESULTS/'evidence_corpus.json')
    evaluation = read_json(RESULTS/'evidence_evaluation.json')
    labelled = [row for row in evaluation if row['expected_evidence']]
    check(len(evaluation) == summary['questions'] and len(labelled) == summary['answerable'], 'Evidence counts disagree')
    nb.add('EvidenceChunks', num(len(corpus)), [item['id'] for item in corpus], 'results/evidence_corpus.json', 'len(corpus)',
           'Evidence chunks built from the result tables and the market-reform notice')
    evidence_code = CODE/'evidence.py'
    esrc = rel(evidence_code)
    nb.add('EvidenceRetrievedChunks', num(function_default(evidence_code, 'retrieve', 'limit')),
           function_default(evidence_code, 'retrieve', 'limit'), esrc, 'retrieve(limit=...) default', 'Chunks retrieved per question')
    score = source_match(evidence_code, r"evidence\[0\]\['score'\]<([0-9.]+)")
    nb.add('EvidenceAbstainScore', num(Decimal(score), 2), float(score), esrc, "evidence[0]['score']<...",
           'TF-IDF score below which the assistant abstains')
    for name, key, meaning in [('EvidenceQuestions', 'questions', 'Hand-authored evaluation questions'),
                               ('EvidenceAnswerable', 'answerable', 'Questions the evidence can answer'),
                               ('EvidenceUnanswerable', 'unanswerable', 'Out-of-scope questions'),
                               ('EvidenceAbstained', 'abstained_on_unanswerable', 'Out-of-scope questions answered with an abstention'),
                               ('EvidenceLlmCases', 'local_llm_cases', 'Questions sent through the local language model'),
                               ('EvidenceAcceptedGenerations', 'accepted_generations', 'Generations that passed the citation and number guard'),
                               ('EvidenceGuardedExtracts', 'guarded_extracts', 'Generations replaced by the cited extract')]:
        nb.add(name, num(summary[key]), summary[key], src, key, meaning)
    for name, key, where in [('EvidenceRecallAtOne', 'recall_at_1', 'is the first'),
                             ('EvidenceRecallAtThree', 'recall_at_3', 'is among the three')]:
        nb.add(name, pct(summary[key], 0), summary[key], src, key,
               f'Retrieval recall@{key[-1]}: share of answerable questions whose expected chunk {where} retrieved')
    nb.add('EvidenceMedianLlmSeconds', num(summary['median_llm_seconds'], 2), summary['median_llm_seconds'], src, 'median_llm_seconds',
           'Median end-to-end time of the generation cases (s)')
    command = (REPO/'START_LLM.cmd').read_text(encoding='utf-8')
    threads = int(re.search(r' -t (\d+) ', command).group(1))
    context = int(re.search(r' -c (\d+) ', command).group(1))
    model = re.search(r'models\\([^"\\]+\.gguf)', command).group(1)
    nb.add('LlmThreads', num(threads), threads, 'START_LLM.cmd', 'llama-server -t', 'CPU threads of the local model server')
    nb.add('LlmContextTokens', num(context), context, 'START_LLM.cmd', 'llama-server -c', 'Context window of the local model (tokens)')
    nb.add('LlmModelFile', tex_escape(model), model, 'START_LLM.cmd', 'llama-server -m', 'Quantized model file served locally')
    tokens = int(source_match(evidence_code, r"'max_tokens':(\d+)"))
    nb.add('LlmMaxTokens', num(tokens), tokens, esrc, "'max_tokens'", 'Generation limit per answer (tokens)')


def node_numbers(nb, table):
    nb.start('Node archive (ERCOT NP6-905-CD, 15-minute settlement point prices)')
    manifest_path = NODES/'manifest.json'
    manifest, msrc = read_json(manifest_path), rel(manifest_path)
    lake = 'data/processed/nodes/nodes_*.parquet'
    totals = node_query("""SELECT count(*) AS rows, count(DISTINCT source_id) AS sources, count(DISTINCT timestamp) AS intervals,
        count(DISTINCT settlement_point) AS points, count(DISTINCT (settlement_point, point_type)) AS series FROM read_parquet(?)""").iloc[0]
    kinds = ','.join(f"'{kind}'" for kind in NODE_TYPES)
    by_type = node_query(f"""SELECT point_type, count(DISTINCT settlement_point) AS points FROM read_parquet(?)
        WHERE point_type IN ({kinds}) GROUP BY 1""").set_index('point_type').points
    node_rows, node_points = node_query(f"""SELECT count(*) AS rows, count(DISTINCT settlement_point) AS points
        FROM read_parquet(?) WHERE point_type IN ({kinds})""").iloc[0]
    check(int(totals.rows) == manifest['rows'] and int(totals.sources) == len(manifest['reports']), 'Manifest and partitions disagree')
    check(int(totals.intervals) == len(table) == len(manifest['reports']), 'Expected one report and one interval per 15 minutes')
    check(not manifest.get('unreadable'), 'The manifest lists unreadable reports')
    steps = table.timestamp.diff().dropna()
    check(steps.eq(pd.Timedelta(minutes=15)).all(), 'The node archive has gaps')
    zips = [DATA/'raw'/'live'/f'{report}.zip' for report in manifest['reports']]
    nb.add('NodeReports', num(len(manifest['reports'])), len(manifest['reports']), msrc, 'len(reports)',
           'Archived NP6-905-CD reports (one per 15-minute interval)')
    nb.add('NodeArchiveRows', num(manifest['rows']), manifest['rows'], msrc, 'rows (equals count(*) over the partitions)',
           'Price rows in the node archive (all settlement point types)')
    nb.add('NodeArchiveDays', num(len(manifest['days'])), len(manifest['days']), msrc, 'len(days)', 'Daily Parquet partitions (Central dates)')
    nb.add('NodeIntervals', num(len(table)), len(table), lake, 'intervals with hub and node prices', 'Archived 15-minute intervals')
    nb.add('NodeRows', num(node_rows), int(node_rows), lake, f'count(*) WHERE point_type IN {NODE_TYPES}', 'Node price rows (RN, PCCRN, LCCRN, PUN)')
    nb.add('NodeRowShare', pct(node_rows/manifest['rows'], 1), node_rows/manifest['rows'], lake, 'node rows / all rows',
           'Share of archive rows that are node prices')
    nb.add('NodeSettlementPoints', num(node_points), int(node_points), lake, 'count(DISTINCT settlement_point) of node types',
           'Distinct node settlement points seen in the archive')
    for kind in NODE_TYPES:
        nb.add('NodePoints'+kind, num(by_type[kind]), int(by_type[kind]), lake, f'count(DISTINCT settlement_point) WHERE point_type={kind}',
               f'Distinct {kind} settlement points')
    changed = int(by_type.sum()-node_points)
    nb.add('NodeTypeChangers', num(changed), changed, lake, 'sum over types - distinct points',
           'Node settlement points listed under two node types during the archive')
    nb.add('ArchiveSettlementPoints', num(totals.points), int(totals.points), lake, 'count(DISTINCT settlement_point)',
           'Distinct settlement point names of every type')
    nb.add('ArchiveSeries', num(totals.series), int(totals.series), lake, 'count(DISTINCT (settlement_point, point_type))',
           'Point-type series of every type')
    nb.add('NodesPerIntervalMin', num(table.node_points.min()), int(table.node_points.min()), lake, 'min(node_points) per interval',
           'Fewest node points in one interval')
    nb.add('NodesPerIntervalMax', num(table.node_points.max()), int(table.node_points.max()), lake, 'max(node_points) per interval',
           'Most node points in one interval')
    zip_bytes = sum(path.stat().st_size for path in zips if path.exists())
    if all(path.exists() for path in zips):
        nb.add('NodeReportZipMiB', num(zip_bytes/2**20, 1), zip_bytes, 'data/raw/live/*.zip', 'sum of report sizes/2^20',
               'Size of the archived report zip files (MiB)')
    parquet = sum(path.stat().st_size for path in node_partitions())
    nb.add('NodeParquetMiB', num(parquet/2**20, 1), parquet, lake, 'sum of partition sizes/2^20', 'Size of the node Parquet partitions (MiB)')
    first, last = table.timestamp.iloc[0].tz_convert(CENTRAL), table.timestamp.iloc[-1].tz_convert(CENTRAL)
    zones = {table.timestamp.iloc[i].tz_convert(CENTRAL).tzname() for i in range(len(table))}
    check(len(zones) == 1, 'The archive spans a daylight-saving change; print the zone with each time')
    zone = zones.pop()
    for word, stamp in [('First', first), ('Last', last)]:
        nb.add(f'Node{word}Date', ieee_date(stamp), stamp.isoformat(), lake, f'{word.lower()} interval start, Central time',
               f'Date of the {word.lower()} archived interval (Central)')
        nb.add(f'Node{word}Time', stamp.strftime('%H:%M'), stamp.isoformat(), lake, f'{word.lower()} interval start, Central time',
               f'Start time of the {word.lower()} archived interval (Central)')
    nb.add('NodeTimeZone', zone, zone, lake, 'tzname of every interval in America/Chicago', 'Time-zone abbreviation of the archive period')
    hub, spread = table.hub, table.spread
    prices = node_query(f"SELECT min(price) AS low, max(price) AS high FROM read_parquet(?) WHERE point_type IN ({kinds})").iloc[0]
    for name, value, formula, meaning in [
            ('NodeHubMin', hub.min(), 'min(hub)', 'Lowest 15-minute HB_HUBAVG price in the archive (USD/MWh)'),
            ('NodeHubMax', hub.max(), 'max(hub)', 'Highest 15-minute HB_HUBAVG price in the archive (USD/MWh)'),
            ('NodeHubMedian', hub.median(), 'median(hub)', 'Median 15-minute HB_HUBAVG price in the archive (USD/MWh)'),
            ('NodeHubMean', hub.mean(), 'mean(hub)', 'Mean 15-minute HB_HUBAVG price in the archive (USD/MWh)'),
            ('NodePriceMin', prices.low, 'min(price) of node types', 'Lowest node price in the archive (USD/MWh)'),
            ('NodePriceMax', prices.high, 'max(price) of node types', 'Highest node price in the archive (USD/MWh)'),
            ('SpreadMedian', spread.median(), 'median(node_max - hub)', 'Median per-interval highest-node-minus-hub spread (USD/MWh)'),
            ('SpreadPNinety', spread.quantile(.9), '90th percentile (linear) of node_max - hub', '90th percentile of that spread (USD/MWh)'),
            ('SpreadPNinetyNine', spread.quantile(.99), '99th percentile (linear) of node_max - hub', '99th percentile of that spread (USD/MWh)'),
            ('SpreadMax', spread.max(), 'max(node_max - hub)', 'Largest per-interval spread (USD/MWh)')]:
        nb.add(name, num(value, 2), float(value), lake, formula, meaning)
    above = int(spread.ge(100).sum())
    nb.add('SpreadHundredIntervals', num(above), above, lake, 'count(node_max - hub >= 100)',
           'Intervals with at least one node USD 100/MWh or more above the hub')
    nb.add('SpreadHundredShare', pct(above/len(table), 1), above/len(table), lake, 'count(node_max - hub >= 100)/intervals',
           'Share of intervals with at least one node USD 100/MWh or more above the hub')
    equal = int(spread.eq(0).sum())
    nb.add('SpreadZeroIntervals', num(equal), equal, lake, 'count(node_max = hub)', 'Intervals in which no node priced above the hub')
    largest = int(spread.to_numpy().argmax())
    most = int(table.at_or_above_100.to_numpy().argmax())
    details = {largest: node_interval(table.timestamp[largest]), most: node_interval(table.timestamp[most])}
    for prefix, index, meaning in [('LargestGap', largest, 'the interval with the largest highest-node-minus-hub gap'),
                                   ('MostNodes', most, 'the interval with the most nodes at or above USD 100/MWh')]:
        stamp, detail = table.timestamp[index].tz_convert(CENTRAL), details[index]
        check(detail['node_points'] == table.node_points[index] and detail['at_or_above'][100] == table.at_or_above_100[index]
              and math.isclose(detail['node_max'], table.node_max[index]) and detail['highest'] == table.node_max_point[index],
              'interval() and overview() definitions disagree')
        gap = detail['node_max']-detail['hub']
        share = detail['at_or_above'][100]/detail['node_points']
        for name, printed, value, formula, text in [
                ('Date', ieee_date(stamp), stamp.isoformat(), 'interval start, Central date', 'Central date of '),
                ('Time', stamp.strftime('%H:%M'), stamp.isoformat(), 'interval start, Central time', 'Central start time of '),
                ('Hub', num(detail['hub'], 2), detail['hub'], 'HB_HUBAVG price', 'Hub price (USD/MWh) in '),
                ('NodeMax', num(detail['node_max'], 2), detail['node_max'], 'max node price', 'Highest node price (USD/MWh) in '),
                ('Node', tex_escape(detail['highest']), detail['highest'], 'node with the highest price (ties by name)',
                 'Node with the highest price in '),
                ('Gap', num(gap, 2), gap, 'node_max - hub', 'Highest node minus hub (USD/MWh) in '),
                ('NodesAtHundred', num(detail['at_or_above'][100]), detail['at_or_above'][100], 'nodes with price >= 100',
                 'Nodes at or above USD 100/MWh in '),
                ('NodesAtTwoHundred', num(detail['at_or_above'][200]), detail['at_or_above'][200], 'nodes with price >= 200',
                 'Nodes at or above USD 200/MWh in '),
                ('NodesAtFiveHundred', num(detail['at_or_above'][500]), detail['at_or_above'][500], 'nodes with price >= 500',
                 'Nodes at or above USD 500/MWh in '),
                ('NodePoints', num(detail['node_points']), detail['node_points'], 'node points priced', 'Node points priced in '),
                ('NodesAtHundredShare', pct(share, 1), share, 'nodes >= 100 / node points', 'Share of node points at or above USD 100/MWh in '),
                ('WithinFiveShare', pct(detail['within_5_of_hub'], 1), detail['within_5_of_hub'], 'share of nodes with -5 <= gap < 5',
                 'Share of nodes within USD 5 of the hub in ')]:
            nb.add(prefix+name, printed, value, lake, formula, text+meaning)
    status = cross_check_nodes(table, largest, most, details)
    return dict(largest=largest, most=most, details=details, cross_check=status)


def supplementary_numbers(nb):
    """Statistics that the pipeline does not write to results/, recomputed from its saved inputs.

    The persistence rule and the residual correlations were added for the paper; they are
    descriptive and change no pipeline output.
    """
    nb.start('Supplementary statistics for the paper')
    processed = DATA/'processed'
    study = pd.read_parquet(processed/'study_hourly.parquet')
    panel_source = rel(processed/'study_hourly.parquet')

    # Seasonal context
    spikes = study.groupby('year').spike_500.sum()
    nb.add('SpikeFiveHundredAllSeasons', num(spikes.sum()), int(spikes.sum()), panel_source,
           'sum of spike_500 over the four seasons', 'Hours with a USD 500 spike in all four seasons')
    first = study.loc[study.year.eq(2023) & study.spike_500.eq(1)]
    nb.add('SpikeFiveHundredAugYrTwentyThree', num(first.month.eq(8).sum()), int(first.month.eq(8).sum()), panel_source,
           'USD 500 spike hours of 2023 in local August', 'August share of the 2023 USD 500 spike hours (count)')
    nb.add('SpikeFiveHundredDaysYrTwentyThree', num(first.date.nunique()), int(first.date.nunique()), panel_source,
           'distinct local dates of 2023 USD 500 spike hours', 'Days of 2023 with a USD 500 spike hour')
    for year in (2023, 2026):
        season = study.loc[study.year.eq(year)]
        solar = season.solar_mw.mean()/1000
        nb.add(f'MeanSolarGW{yr(year)}', num(solar, 1), solar, panel_source,
               'seasonal mean of EIA-930 solar generation / 1000', f'Mean July-October solar generation in {year} (GW)')
        gas = season.henry_hub_usd_mmbtu.mean()
        nb.add(f'MeanGas{yr(year)}', num(gas, 2), gas, panel_source,
               'seasonal mean of the forward-filled daily Henry Hub price', f'Mean Henry Hub price in the {year} season (USD/MMBtu)')
    battery = study.loc[study.year.eq(2026), 'battery_net_mw']
    nb.add('BatteryNegativeShareYrTwentySix', pct(battery.lt(0).mean(), 1), battery.lt(0).mean(), panel_source,
           'share of 2026 seasonal hours with negative EIA-930 battery output', 'EIA-930 battery output below zero, 2026')
    lowest = study.loc[study.year.eq(2025), 'battery_net_mw'].min()
    nb.add('BatteryMinYrTwentyFive', num(lowest), lowest, panel_source,
           'minimum EIA-930 battery output in the 2025 season', 'Lowest EIA-930 battery output in 2025 (MW)')

    # Balance before stratification, with the pooled SD of analysis.matched_estimate
    for year in (2024, 2025, 2026):
        a, b = study.loc[study.year.eq(2023)], study.loc[study.year.eq(year)]
        for column, label in (('net_load_mw', 'NetLoad'), ('temperature_c', 'Temperature')):
            smd = (b[column].mean()-a[column].mean())/np.sqrt((a[column].var()+b[column].var())/2)
            nb.add(f'RawSMD{label}{yr(year)}', num(smd, 3), smd, panel_source,
                   'unweighted mean difference over all seasonal hours / pooled SD (as in analysis.matched_estimate)',
                   f'Standardized mean difference of {label} before stratification, {year} vs 2023')

    # Storage
    daily = read_results('arbitrage_daily.csv')
    hub = daily.loc[daily.hub.eq('HB_HUBAVG') & daily.energy_mwh.eq(2)]
    best = hub.loc[hub.year.eq(2023), 'oracle_usd'].max()
    nb.add('ForesightBestDayYrTwentyThree', num(best), best, rel(RESULTS/'arbitrage_daily.csv'),
           'max of oracle_usd, HB_HUBAVG, 2 MWh, 2023', 'Best 2023 foresight day (USD/MW-day)')
    medians = hub.groupby('year').oracle_usd.median()
    decline = 1-medians[2026]/medians[2023]
    nb.add('ForesightMedianDecline', pct(decline, 1), decline, rel(RESULTS/'arbitrage_daily.csv'),
           '1 - median 2026 / median 2023 (HB_HUBAVG, 2 MWh)', 'Decline of the median foresight day, 2023 to 2026')
    cycles = hub.groupby('year').discharge_mwh.mean()/2
    nb.add('StorageCyclesMin', num(cycles.min(), 1), cycles.min(), rel(RESULTS/'arbitrage_daily.csv'),
           'min over seasons of mean daily discharge / 2 MWh', 'Equivalent full cycles per day, lowest season')
    nb.add('StorageCyclesMax', num(cycles.max(), 1), cycles.max(), rel(RESULTS/'arbitrage_daily.csv'),
           'max over seasons of mean daily discharge / 2 MWh', 'Equivalent full cycles per day, highest season')
    prices = pd.concat([pd.read_parquet(processed/f'prices_{year}.parquet') for year in YEARS])
    prices = prices.loc[prices.settlement_point.isin(list(HUB_WORDS))]
    local = prices.timestamp.dt.tz_convert(CENTRAL)
    prices = prices.assign(date=local.dt.date.astype(str), month=local.dt.month)
    prices = prices.loc[prices.month.between(7, 10)]
    negative = prices.groupby(['settlement_point', 'date']).price.min().lt(0).rename('negative').reset_index()
    joined = daily.merge(negative, left_on=['hub', 'date'], right_on=['settlement_point', 'date'], how='left')
    check(not joined.negative.isna().any(), 'A storage day has no prices')
    milp = joined.loc[joined.milp_required.astype(bool)]
    nb.add('MilpDaysWithNegativePrice', num(milp.negative.sum()), int(milp.negative.sum()),
           f"{rel(RESULTS/'arbitrage_daily.csv')}; {rel(processed)}/prices_*.parquet",
           'MILP days whose 96 prices include a negative value', 'MILP days that contain a negative price')

    # Forecasting
    protocol = read_json(RESULTS/'forecast_protocol.json')
    predictions = pd.read_parquet(RESULTS/'test_predictions.parquet')
    selected = protocol['selected_model']
    nb.add('ForecastMeanPrediction', num(predictions[selected].mean(), 4), predictions[selected].mean(),
           rel(RESULTS/'test_predictions.parquet'), 'mean of the selected model probability, 2026',
           'Mean predicted probability of the selected model in 2026')
    nb.add('ForecastTrainRate', pct(protocol['train_prevalence'], 1), protocol['train_prevalence'],
           rel(RESULTS/'forecast_protocol.json'), 'train_prevalence', 'Event frequency of the 2023-2024 training seasons')
    positive_days = predictions.loc[predictions.label.eq(1), 'date'].nunique()
    nb.add('ForecastPositiveDays', num(positive_days), int(positive_days), rel(RESULTS/'test_predictions.parquet'),
           'distinct dates with a positive test hour', 'Days of 2026 with a USD 200 spike hour')
    # The pipeline's paired day bootstrap, repeated to report the share of replicates above zero.
    delta = (predictions[selected]-predictions.label)**2-(predictions['2025 prevalence']-predictions.label)**2
    daily_delta = delta.groupby(predictions.date).mean().to_numpy()
    samples = np.random.default_rng(protocol['seed']).choice(daily_delta, (1000, len(daily_delta)), replace=True).mean(axis=1)
    low, high = np.quantile(samples, [.025, .975])
    check(np.allclose([low, high], protocol['test_brier_delta_vs_2025_prevalence_95ci'], rtol=0, atol=1e-12),
          'The repeated bootstrap no longer reproduces forecast_protocol.json')
    nb.add('BootstrapShareAboveZero', pct((samples > 0).mean(), 1), (samples > 0).mean(),
           f"{rel(RESULTS/'test_predictions.parquet')}; {rel(RESULTS/'forecast_protocol.json')}",
           'share of the 1,000 paired day-bootstrap means (seed of the protocol) above zero',
           'Bootstrap replicates in which the 2025 frequency scores better than the model')
    hourly = pd.read_parquet(processed/'price_hourly.parquet').set_index('timestamp').sort_index().asfreq('h')
    spike = hourly.price_max.ge(200).astype(float).where(hourly.price_max.notna())
    local = hourly.index.tz_convert(CENTRAL)
    frame = pd.DataFrame({'y': spike, 'persist': spike.shift(2), 'year': local.year, 'month': local.month})
    test = frame.loc[frame.year.eq(2026) & frame.month.between(7, 10)].dropna()
    check(len(test) == len(predictions) and int(test.y.sum()) == int(predictions.label.sum()),
          'The persistence sample differs from the forecast test sample')
    y, p = test.y.astype(int), test.persist.astype(int)
    tp, fp, fn = int((p & y).sum()), int((p & (1-y)).sum()), int(((1-p) & y).sum())
    persistence_source = rel(processed/'price_hourly.parquet')
    rule = 'alert in hour t when hour t-2 had a USD 200 spike, July-October 2026'
    for name, value, meaning in (('PersistAlerts', int(p.sum()), 'Persistence alerts'),
                                 ('PersistTruePositives', tp, 'Correct persistence alerts'),
                                 ('PersistFalsePositives', fp, 'False persistence alerts'),
                                 ('PersistMisses', fn, 'Spike hours without a persistence alert')):
        nb.add(name, num(value), value, persistence_source, rule, meaning)
    precision, recall = tp/(tp+fp), tp/(tp+fn)
    f1 = 2*precision*recall/(precision+recall)
    from sklearn.metrics import brier_score_loss, roc_auc_score
    for name, printed, value, formula in (
            ('PersistPrecision', num(precision, 3), precision, 'true positives / alerts'),
            ('PersistRecall', num(recall, 3), recall, 'true positives / positives'),
            ('PersistFOne', num(f1, 2), f1, 'harmonic mean of precision and recall'),
            ('PersistBrier', num(brier_score_loss(y, p), 5), brier_score_loss(y, p), 'Brier score of the 0/1 forecast'),
            ('PersistAP', num(average_precision_score(y, p), 3), average_precision_score(y, p), 'average precision of the 0/1 forecast'),
            ('PersistAUC', num(roc_auc_score(y, p), 3), roc_auc_score(y, p), 'ROC AUC of the 0/1 forecast')):
        nb.add(name, printed, value, persistence_source, f'{formula}; {rule}', f'Persistence rule: {formula}')
    metrics = read_results('forecast_metrics.csv')
    row = metrics.loc[metrics.model.eq(selected) & metrics.split.eq('test_2026')].iloc[0]
    f1 = 2*row.precision*row.recall/(row.precision+row.recall)
    nb.add('ModelFOne', num(f1, 2), f1, rel(RESULTS/'forecast_metrics.csv'),
           'harmonic mean of test precision and recall', 'F1 of the selected model at its threshold, 2026')

    # Connectedness: how close the innovation covariance is to rank one
    from statsmodels.tsa.api import VAR
    connection = duckdb.connect()
    connection.execute("SET TimeZone='UTC'")
    files = '['+','.join(f"'{path.as_posix()}'" for path in sorted(processed.glob('prices_*.parquet')))+']'
    rows = connection.execute(f"""SELECT date_trunc('hour',CAST(timestamp AS TIMESTAMPTZ)) AS timestamp,
        settlement_point,avg(price) AS price FROM read_parquet({files})
        WHERE point_type IN ('SH','AH','HU','LZ') GROUP BY 1,2 ORDER BY 1,2""").df()
    connection.close()
    rows.timestamp = pd.to_datetime(rows.timestamp, utc=True)
    panel = rows.pivot(index='timestamp', columns='settlement_point', values='price')
    local = panel.index.tz_convert(CENTRAL)
    for year in (2023, 2026):
        season = panel.loc[(local.year == year) & local.month.isin([7, 8, 9, 10])]
        fit = VAR(np.arcsinh(season/100).diff().dropna().to_numpy()).fit(2, trend='c')
        sigma = np.asarray(fit.sigma_u)
        corr = sigma/np.sqrt(np.outer(np.diag(sigma), np.diag(sigma)))
        median = np.median(corr[~np.eye(len(corr), dtype=bool)])
        try:
            from texasgrid.markets import generalized_fevd
        except ImportError:
            generalized_fevd = None
        if generalized_fevd is not None:
            theta = generalized_fevd(fit.coefs, sigma)
            total = (theta.sum()-np.trace(theta))/len(theta)*100
            saved = read_results('connectedness_summary.csv').set_index('year').total_connectedness_pct[year]
            check(abs(total-saved) < 1e-9, f'The VAR refit for {year} does not reproduce connectedness_summary.csv')
        nb.add(f'ResidualCorrMedian{yr(year)}', num(median, 2), median,
               f'{rel(processed)}/prices_*.parquet (VAR refit as in markets.py)',
               'median off-diagonal correlation of the VAR(2) innovations',
               f'Median correlation between VAR innovations of different series, {year}')
    # Node archive: report size, daily growth and the reports recovered from ERCOT's Public API
    stamps = node_query('SELECT CAST(timestamp AS TIMESTAMPTZ) AS timestamp, count(*) AS rows FROM read_parquet(?) GROUP BY 1 ORDER BY 1')
    per_report = stamps.rows.mean()
    nb.add('NodeRowsPerReport', num(per_report), per_report, rel(NODES), 'mean rows per 15-minute report',
           'Mean rows per nodal report')
    nb.add('NodeRowsPerDayThousand', num(per_report*96/1000), per_report*96/1000, rel(NODES),
           'mean rows per report x 96 / 1000', 'Rows added per day by the nodal report (thousands)')
    tool = REPO/'tools'/'backfill_node_archive.py'
    gaps = module_constant(tool, 'GAPS')
    central = pd.to_datetime(stamps.timestamp, utc=True).dt.tz_convert(CENTRAL).dt.tz_localize(None)
    recovered = sum(int(((central >= pd.Timestamp(start)) & (central < pd.Timestamp(end))).sum()) for start, end in gaps)
    expected = sum(int((pd.Timestamp(end)-pd.Timestamp(start))/pd.Timedelta(minutes=15)) for start, end in gaps)
    check(recovered == expected, 'The archive does not hold every interval of the backfilled stretches')
    nb.add('NodeBackfilledReports', num(recovered), recovered, f'{rel(tool)} GAPS; {rel(NODES)}',
           'archive intervals inside the backfill stretches (start inclusive, end exclusive, Central time)',
           'Reports recovered from the ERCOT Public API archive')
    nb.add('NodeListedReports', num(len(stamps)-recovered), len(stamps)-recovered, f'{rel(tool)} GAPS; {rel(NODES)}',
           'archive intervals outside the backfill stretches', 'Reports captured from the public MIS list')
    nb.add('ConnectednessCeiling', pct(Decimal(14)/Decimal(15), 1), 14/15, 'definition',
           '100 (N-1)/N with N = 15', 'Total connectedness when all innovations are perfectly correlated')


# ERCOT's data-product page for NP6-905-CD gives its first run date (an external fact, cited in the paper).
NODAL_REPORT_FIRST_RUN = pd.Timestamp('2010-11-30')


def measurement_numbers(nb):
    """Measurements taken for this paper on the Linux machine, and sizes that the paper derives from the files."""
    nb.start('Linux measurements, store sizes and derived ratios')
    path = RESULTS/'api_latency_linux.json'
    api, src = read_json(path), rel(path)
    protocol, sequential = api['read_api_protocol'], api['sequential_median_ms']
    check(protocol['errors'] == 0 and protocol['requests'] == 40*len(protocol['run_medians_ms']),
          'The Linux API measurement does not follow the 40-request protocol')
    nb.add('ApiLinuxDate', ieee_date(pd.Timestamp(api['date_utc'])), api['date_utc'], src, 'date_utc', 'Date of the Linux API measurement')
    nb.add('ApiLinuxCpus', num(api['machine']['logical_cpus']), api['machine']['logical_cpus'], src, 'machine.logical_cpus',
           'Logical CPUs of the Linux machine')
    nb.add('ApiLinuxRuns', num(len(protocol['run_medians_ms'])), len(protocol['run_medians_ms']), src, 'len(run_medians_ms)',
           'Repetitions of the 40-request protocol')
    nb.add('ApiLinuxRequests', num(protocol['requests']), protocol['requests'], src, 'read_api_protocol.requests',
           'Timed requests over all repetitions')
    nb.add('ApiLinuxMedianMs', num(protocol['median_ms']), protocol['median_ms'], src, 'read_api_protocol.median_ms',
           'Median response time with four concurrent clients (ms)')
    nb.add('ApiLinuxPNinetyFiveMs', num(protocol['p95_ms']), protocol['p95_ms'], src, 'read_api_protocol.p95_ms',
           '95th-percentile response time with four concurrent clients (ms)')
    live = protocol['path_medians_ms']['/api/live']
    check(live == max(protocol['path_medians_ms'].values()), '/api/live is not the slowest path under concurrency')
    nb.add('ApiLinuxLiveConcurrentMs', num(live), live, src, "path_medians_ms['/api/live']",
           'Median time of /api/live with four concurrent clients (ms)')
    others = [value for key, value in protocol['path_medians_ms'].items() if key != '/api/live']
    nb.add('ApiLinuxOtherMaxConcurrentMs', num(max(others)), max(others), src, 'max of the other path medians',
           'Slowest median of the other three paths under concurrency (ms)')
    nb.add('ApiLinuxLiveSequentialMs', num(sequential['/api/live']), sequential['/api/live'], src,
           "sequential_median_ms['/api/live']", 'Median time of /api/live with one client (ms)')
    first = api['first_call_ms']['/api/nodes']
    nb.add('ApiLinuxNodesFirstSeconds', num(first/1000, 2), first/1000, src, "first_call_ms['/api/nodes']/1000",
           'First /api/nodes call after start, which builds the archive overview (s)')
    nb.add('ApiLinuxNodesWarmMs', num(sequential['/api/nodes']), sequential['/api/nodes'], src, "sequential_median_ms['/api/nodes']",
           'Median /api/nodes time once the overview is cached (ms)')
    detail = max(value for key, value in sequential.items() if key.startswith('/api/nodes/interval'))
    nb.add('ApiLinuxIntervalMaxMs', num(detail), detail, src, 'max of the /api/nodes/interval medians',
           'Median time of one interval detail, slower of the two timed intervals (ms)')
    nb.add('ApiMedianRoundedMs', num(nb.entries['ApiMedianMs']['value']), nb.entries['ApiMedianMs']['value'],
           'results/api_latency.csv', 'median(milliseconds), rounded', 'Laptop median API time before the node archive (ms)')
    nb.add('ApiPNinetyFiveRoundedMs', num(nb.entries['ApiPNinetyFiveMs']['value']), nb.entries['ApiPNinetyFiveMs']['value'],
           'results/api_latency.csv', '95th percentile, rounded', 'Laptop 95th-percentile API time before the node archive (ms)')
    app = CODE/'app.py'
    routes = re.findall(r"@app\.(?:get|post)\('(/api/[^']*)'", app.read_text(encoding='utf-8'))
    check(len(routes) == len(set(routes)), 'An API route is defined twice')
    nb.add('ApiEndpoints', num(len(routes)), routes, rel(app), 'count of @app.get/@app.post routes under /api', 'API endpoints')
    # The query benchmark as re-run on the Linux machine.
    rerun_path = RESULTS/'reproduction_rerun_linux.json'
    rerun, rsrc = read_json(rerun_path), rel(rerun_path)
    bench = pd.DataFrame(rerun['benchmark_on_rerun_machine']['runs'])
    median = bench.groupby('engine').seconds.median()
    check(math.isclose(median['DuckDB'], rerun['benchmark_on_rerun_machine']['duckdb_median_seconds'], rel_tol=1e-12) and
          math.isclose(median['pandas'], rerun['benchmark_on_rerun_machine']['pandas_median_seconds'], rel_tol=1e-12),
          'The Linux benchmark medians do not match their runs')
    nb.add('LinuxQueryMedianDuckDB', num(median['DuckDB'], 3), median['DuckDB'], rsrc, 'median of the DuckDB runs',
           'Median group-by time with DuckDB on the Linux machine (s)')
    nb.add('LinuxQueryMedianPandas', num(median['pandas'], 3), median['pandas'], rsrc, 'median of the pandas runs',
           'Median group-by time with pandas on the Linux machine (s)')
    nb.add('LinuxQuerySpeedup', num(median['pandas']/median['DuckDB']), median['pandas']/median['DuckDB'], rsrc,
           'median pandas / median DuckDB', 'Speed ratio on the Linux machine')
    model = rerun['risk_model_comparison']
    check(model['selected_model_same'] and model['feature_columns_same'], 'The Linux re-run selected a different model')
    worst = max(value for key, value in model.items() if key.startswith('max_abs_diff'))
    nb.add('LinuxRerunMaxParameterDiff', sci(worst, 1), worst, rsrc, 'max of the max_abs_diff_* entries',
           'Largest absolute difference of a fitted model parameter in the Linux re-run')
    # Sizes of the seasonal panel and of the transactional store.
    panel = DATA/'processed'/'study_hourly.parquet'
    hours = duckdb.connect().execute('SELECT count(*) FROM read_parquet(?)', [str(panel)]).fetchone()[0]
    check(hours == nb.entries['StudyHours']['value'], 'The seasonal panel does not hold every study hour')
    nb.add('PanelParquetMiB', num(panel.stat().st_size/2**20, 1), panel.stat().st_size, rel(panel), 'bytes/2^20',
           'Size of the seasonal panel (MiB)')
    store = DATA/'stream.sqlite'
    with tempfile.TemporaryDirectory() as folder:
        # A copy is read so that opening the store cannot change it; the write-ahead log is copied with it.
        copies = []
        for suffix in ('', '-wal'):
            original = Path(str(store)+suffix)
            if original.exists():
                copies.append(Path(shutil.copy2(original, Path(folder)/('stream.sqlite'+suffix))))
        connection = sqlite3.connect(copies[0])
        try:
            rows = connection.execute('SELECT count(*) FROM observations').fetchone()[0]
            live_reports = connection.execute("SELECT count(DISTINCT source_id) FROM observations WHERE mode='live'").fetchone()[0]
            replay_days = connection.execute("SELECT count(DISTINCT mode) FROM observations WHERE mode LIKE 'replay:%'").fetchone()[0]
            first, last = connection.execute("SELECT min(timestamp), max(timestamp) FROM observations WHERE mode='live'").fetchone()
        finally:
            connection.close()
    size = sum(Path(str(store)+suffix).stat().st_size for suffix in ('', '-wal') if Path(str(store)+suffix).exists())
    nb.add('StreamRows', num(rows), rows, rel(store), 'count(*) FROM observations', 'Rows in the submitted SQLite stream store')
    nb.add('StreamMiB', num(size/2**20, 1), size, rel(store), '(database + write-ahead log bytes)/2^20', 'Size of the stream store (MiB)')
    nb.add('StreamLiveReports', num(live_reports), live_reports, rel(store), "count(DISTINCT source_id) WHERE mode='live'",
           'Polled reports in the submitted store')
    nb.add('StreamReplayDays', num(replay_days), replay_days, rel(store), "count of replay modes", 'Replayed days in the submitted store')
    first, last = pd.Timestamp(first).tz_convert(CENTRAL), pd.Timestamp(last).tz_convert(CENTRAL)
    nb.add('StreamLiveFirstDate', ieee_date(first), first, rel(store), 'first live interval (Central)', 'First polled interval')
    nb.add('StreamLiveLastDate', ieee_date(last), last, rel(store), 'last live interval (Central)', 'Last polled interval')
    # What the full nodal history since the report began would amount to at the archive's current rate and compression.
    per_day = nb.entries['NodeRowsPerDayThousand']['value']*1000
    archive_rows, parquet_bytes = nb.entries['NodeArchiveRows']['value'], nb.entries['NodeParquetMiB']['value']
    last_day = pd.Timestamp(sorted(read_json(NODES/'manifest.json')['days'])[-1])
    days = (last_day-NODAL_REPORT_FIRST_RUN).days+1
    per_row = parquet_bytes/archive_rows
    nb.add('NodeBytesPerRow', num(per_row, 1), per_row, f'{rel(NODES)}', 'partition bytes / archive rows',
           'Parquet bytes per nodal row')
    nb.add('NodalHistoryYears', num(days/365.25), days/365.25, 'NODAL_REPORT_FIRST_RUN and the last archived day',
           'days/365.25', 'Years since the nodal report was first produced')
    nb.add('NodalHistoryBillionRows', num(days*per_day/1e9, 2), days*per_day, 'derived', 'days x rows per day / 10^9',
           'Nodal rows since the report began, at the current daily rate (billions)')
    nb.add('NodalHistoryGiB', num(days*per_day*per_row/2**30, 1), days*per_day*per_row, 'derived',
           'days x rows per day x bytes per row / 2^30', 'Parquet size of that history at the current compression (GiB)')
    # Short forms used inside the architecture figure.
    price_rows = nb.entries['PriceRows']['value']
    nb.add('PriceRowsMillion', num(price_rows/1e6, 2), price_rows, 'results/data_quality.json', 'rows/10^6',
           'Rows of the price lake (millions)')
    nb.add('NodeArchiveRowsMillion', num(archive_rows/1e6, 2), archive_rows, rel(NODES), 'rows/10^6',
           'Rows of the nodal archive (millions)')
    days_held = sorted(pd.Timestamp(day) for day in read_json(NODES/'manifest.json')['days'])
    start, end = days_held[0], days_held[-1]
    check(start.year == end.year, 'The archive spans two years; the short span needs both years')
    nb.add('NodeSpanShort', f'{IEEE_MONTHS[start.month-1]}~{start.day}--{IEEE_MONTHS[end.month-1]}~{end.day}, {end.year}',
           [start, end], f'{rel(NODES)}/manifest.json', 'first and last Central day', 'Days covered by the nodal archive')
    # Ratios that the text states.
    ap, rate = nb.entries['AvgPrecisionLogisticTest']['value'], nb.entries['TestEventRate']['value']
    nb.add('AvgPrecisionLiftLogisticTest', num(ap/rate), ap/rate, 'results/forecast_metrics.csv; test predictions',
           'average precision / event rate', 'Average precision of the selected model as a multiple of the event rate')
    chunks, retrieved = len(nb.entries['EvidenceChunks']['value']), nb.entries['EvidenceRetrievedChunks']['value']
    nb.add('EvidenceRandomTopOne', pct(Decimal(1)/Decimal(chunks), 1), 1/chunks, 'evidence corpus', '1 / chunks',
           'Top-1 recall of random retrieval')
    nb.add('EvidenceRandomTopK', pct(Decimal(retrieved)/Decimal(chunks), 1), retrieved/chunks, 'evidence corpus', 'k / chunks',
           'Top-k recall of random retrieval')


def write_authors():
    """The author block and title note from project.json, so the author order is edited in one place."""
    project = read_json(REPO/'project.json')
    blocks = [f"\\IEEEauthorblockN{{{tex_escape(person['name'])} ({tex_escape(person['uni'])})}}\n"
              f"\\IEEEauthorblockA{{Columbia University\\\\ New York, NY, USA}}" for person in project['authors']]
    cutoff = pd.Timestamp(project['study_cutoff'])
    note = (f"\\thanks{{Final project for {tex_escape(project['course'])}, {tex_escape(project['term'])}. "
            f"The seasonal analysis uses data through {ieee_date(cutoff)}. Code, data snapshots and results are in the submitted source archive.}}")
    text = '% Generated by tools/build_report.py from project.json. Do not edit by hand.\n'+'\n\\and\n'.join(blocks)+'\n'+note+'\n'
    (GENERATED/'authors.tex').write_text(text, encoding='utf-8')
    return [person['name'] for person in project['authors']]


# ----------------------------------------------------------------------------------------------
# Old report: where each hard-coded number of tools/build_documents.py paper() comes from now.
# paper() is the generator of the earlier report; it exists at commit 4e9e0f7 and was retired with the IEEE rewrite.
# ----------------------------------------------------------------------------------------------

OLD_REPORT = [
    # (phrase in the old paper() text, value it printed, macro that now produces it)
    ('11,808 July-October hours', '11,808', 'StudyHours'),
    ('a 15-node price network', '15', 'ConnectednessNodes'),
    ('3,091,108 rows', '3,091,108', 'PriceRows'),
    ('15 named settlement points', '15', 'PriceSettlementPoints'),
    ('23 point-type series', '23', 'PriceSeries'),
    ('996,105 input rows across authorities', '996,105', 'EiaInputRows'),
    ('Houston, Dallas and Austin coordinates', '3', 'WeatherCities'),
    ('All 2023 hours ... lack the separate battery field', '2,952', 'BatteryDispatchMissingYrTwentyThree'),
    ('2,736 of the 2024 seasonal hours', '2,736', 'BatteryDispatchMissingYrTwentyFour'),
    ('2,952 complete price hours', '2,952', 'SeasonHours'),
    ('zero missing demand, residual demand, temperature or gas joins', '0', 'MissingJoinValues'),
    ('zero invalid ... full keys', '0', 'PriceInvalidRowsRemoved'),
    ('zero ... duplicate full keys', '0', 'PriceDuplicateRowsRemoved'),
    ('capacity 3,156.4 MW (2023)', '3,156.4', 'BatteryCapacityMWYrTwentyThree'),
    ('capacity 5,707.4 MW (2024)', '5,707.4', 'BatteryCapacityMWYrTwentyFour'),
    ('capacity 10,977.1 MW (2025)', '10,977.1', 'BatteryCapacityMWYrTwentyFive'),
    ('capacity 19,194.6 MW (2026)', '19,194.6', 'BatteryCapacityMWYrTwentySix'),
    ('17 bulk source snapshots', '17', 'SourceSnapshots'),
    ('totaling 263.6 MiB', '263.6', 'SourceSnapshotsMiB'),
    ('residual-demand quintile', '5', 'MatchingNetLoadBins'),
    ('5-degree-Celsius temperature bin', '5', 'MatchingTemperatureBinC'),
    ('three-hour local block', '3', 'MatchingHourBlock'),
    ('300 resamples of local days', '300', 'MatchingBootstrapReplicates'),
    ('86.6% of the 2023 sample', '86.6%', 'MatchedRefCoverageYrTwentySix'),
    ('82.6% of 2026', '82.6%', 'MatchedCompCoverageYrTwentySix'),
    ('-0.049 for residual demand', '-0.049', 'MatchedNetLoadSMDYrTwentySix'),
    ('-0.064 for temperature', '-0.064', 'MatchedTemperatureSMDYrTwentySix'),
    ('Six coarsening variants', '6', 'SensitivityVariants'),
    ('1-MW price-taking battery', '1', 'StoragePowerMW'),
    ('stores 2 MWh', '2', 'StorageEnergySmallMWh'),
    ('85% round-trip efficiency', '85%', 'StorageRoundTripEfficiency'),
    ('A 4-MWh HB_HUBAVG case', '4', 'StorageEnergyLargeMWh'),
    ('interval length d = 0.25 hours', '0.25', 'StorageIntervalHours'),
    ('Of 1,968 daily cases', '1,968', 'StorageDailyCases'),
    ('75 require this correction', '75', 'StorageMilpDays'),
    ('averaged over 123 days per year (Figure 3)', '123', 'StorageDaysPerYear'),
    ('charges from 11:00', '11:00', 'FixedClockChargeStart'),
    ('to 15:00', '15:00', 'FixedClockChargeEnd'),
    ('discharges from 18:00', '18:00', 'FixedClockDischargeStart'),
    ('to 22:00 local time', '22:00', 'FixedClockDischargeEnd'),
    ('declines by 89.6% between 2023 and 2026', '89.6%', 'ForesightDeclineHubAvgTwoMWhYrTwentySix'),
    ('at or above USD 200/MWh in the target hour', '200', 'ForecastThreshold'),
    ('sample sizes 5,904', '5,904', 'TrainHours'),
    ('2,952 (validation)', '2,952', 'ValidationHours'),
    ('2,952 (test)', '2,952', 'TestHours'),
    ('The test period supplies 31 positive hours', '31', 'TestPositives'),
    ('It produces 13 alerts', '13', 'SelectedTestAlerts'),
    ('including 6 true positives', '6', 'SelectedTestTruePositives'),
    ('and 7 false positives', '7', 'SelectedTestFalsePositives'),
    ('while missing 25 positive hours', '25', 'SelectedTestMisses'),
    ('15 standard hubs and zones', '15', 'ConnectednessNodes'),
    ('an order-2 vector autoregression', '2', 'VarLagOrder'),
    ('A 24-hour generalized forecast-error variance decomposition', '24', 'FevdHorizonHours'),
    ('All four fitted VARs pass the companion stability check', '4', 'StableVarCount'),
    ('Connectedness declines from 92.82%', '92.82%', 'TotalConnectednessYrTwentyThree'),
    ('to 90.88%', '90.88%', 'TotalConnectednessYrTwentySix'),
    ('MIS product 12301', '12301', 'MisReportType'),
    ('The initial capture contains 128 reports', '128', 'LiveCaptureReports'),
    ('with 1,147 locations per report', '1,147', 'LiveLocationsPerReport'),
    ('or 146,816 observations', '146,816', 'LiveObservations'),
    ('A sixty-minute age threshold', '60', 'LiveStaleMinutes'),
    ('polls no more frequently than once per minute', '60', 'PollMinimumSeconds'),
    ('AMD Ryzen 7 7840H', 'AMD Ryzen 7 7840H', 'BenchmarkCpu'),
    ('with eight cores', '8', 'BenchmarkCores'),
    ('sixteen logical processors', '16', 'BenchmarkLogicalProcessors'),
    ('15.3 GiB of installed RAM', '15.3', 'BenchmarkRamGiB'),
    ('configured for four threads', '4', 'DuckDBThreads'),
    ('a 1-GB memory limit', '1', 'DuckDBMemoryLimitGB'),
    ('Runs: 3 (benchmark table)', '3', 'QueryRuns'),
    ('Group-by over 3.09 million Parquet rows (figures.py)', '3.09', 'QueryRowsMillion'),
    ('Eight evidence chunks', '8', 'EvidenceChunks'),
    ('TF-IDF retrieves three chunks', '3', 'EvidenceRetrievedChunks'),
    ('served by llama.cpp on four CPU threads', '4', 'LlmThreads'),
    ('The evaluation contains 30 hand-authored questions', '30', 'EvidenceQuestions'),
    ('including 26 answerable study questions', '26', 'EvidenceAnswerable'),
    ('and four out-of-scope requests', '4', 'EvidenceUnanswerable'),
    ('Eight questions additionally exercise generation', '8', 'EvidenceLlmCases'),
    ('Five of eight raw responses failed the combined guard', '5', 'EvidenceGuardedExtracts'),
    ('misses 25 of 31 test positives', '25', 'SelectedTestMisses'),
    ('Regression checks cover [six listed invariants]', '6', 'ScientificRegressionTests'),
    ('Forecast evaluation contains only 31 positive hours', '31', 'TestPositives'),
    ('Study cutoff October 31, 2026 (title block)', 'Oct. 31, 2026', 'StudyCutoff'),
]

NOT_DERIVABLE = [
    ('Browser checks exercise all five views (Section 9.2)',
     'The dashboard now has six views (see \\DashboardViews), so "five views" is out of date. tools/check_demo.py was '
     're-run on Dec. 16, 2026 on Linux (headless Chromium, local model not running): results/demo_checks.json records '
     'its API status codes, overflow flags and replay retry, and results/screenshots/ holds one screenshot per view. '
     'Neither is a macro: the paper states only that the test drives every view.'),
    ('RTC+B implementation for operating day December 5, 2025 (Sections 4 and 7 of the old report)',
     'An external fact, not a computed result: cite ERCOT market notice M-F110525-04, which confirms the go-live.'),
    ('NP6-905-CD first produced on Nov. 30, 2010 (NODAL_REPORT_FIRST_RUN)',
     'An external fact from ERCOT\'s data-product page for NP6-905-CD, cited as ercot_np6905; it dates the nodal history estimate.'),
]


def write_numbers(nb, extras):
    GENERATED.mkdir(parents=True, exist_ok=True)
    lines = ['% Generated by tools/build_report.py from results/, data/ and src/. Do not edit by hand.',
             '% Use the macros in text mode (negative values contain $-$); see MACROS.md for meanings and sources.']
    section = None
    for name, entry in nb.entries.items():
        if entry['section'] != section:
            section = entry['section']
            lines += ['', f'% {section}']
        lines.append(f'\\newcommand{{\\{name}}}{{{entry["printed"]}}}')
    (GENERATED/'numbers.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    (GENERATED/'numbers.json').write_text(json.dumps(nb.entries, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    cell = lambda text: str(text).replace('|', '\\|').replace('\n', ' ')
    doc = ['# Numbers for the IEEE report', '',
           'Generated by `tools/build_report.py`; do not edit. Every value is computed from `results/`, `data/` or the code '
           'that wrote them, and `numbers.json` records the formula of each one. In the paper, `\\input{generated/numbers.tex}` '
           'and use a macro in text mode, followed by `{}` before a space (for example `\\PriceRows{} rows`).', '',
           'Printing rules: thousands separators; half-up rounding of the stored value; negative values use a true minus '
           '(`$-$`), so a macro cannot sit inside `$...$`. Percentages include the `\\%` sign; percentage-point differences, '
           'prices, sizes and times are bare numbers and the unit is written in the text. Rates below 0.1% print with three '
           'decimals, others with two, and exact zeros as 0%. Dates use IEEE month abbreviations; times are interval starts in '
           'Central time (America/Chicago).', '']
    section = None
    for name, entry in nb.entries.items():
        if entry['section'] != section:
            section = entry['section']
            doc += ['', f'## {section}', '', '| Macro | Prints as | Meaning | Source |', '|---|---|---|---|']
        doc.append(f'| `\\{name}` | {cell(plain(entry["printed"], " "))} | {cell(entry["meaning"])} | `{entry["source"]}` |')
    doc += ['', '## Numbers hard-coded in the earlier report (tools/build_documents.py paper())', '',
            'Each number that the earlier report typed in by hand (paper() in tools/build_documents.py as of commit 4e9e0f7), '
            'the macro that now computes it, and whether the value is unchanged.', '',
            '| Earlier text | Earlier value | Macro | Prints as now | Status |', '|---|---|---|---|---|']
    for phrase, old, name in OLD_REPORT:
        if name not in nb.entries:      # hardware not recorded after a re-run (see system_numbers)
            doc.append(f'| {cell(phrase)} | {cell(old)} | `\\{name}` | not recorded in this run | not recorded |')
            continue
        now = plain(nb[name], ' ')
        status = 'same' if now.replace('\u2212', '-') == old else 'CHANGED'
        doc.append(f'| {cell(phrase)} | {cell(old)} | `\\{name}` | {cell(now)} | {status} |')
    doc += ['', '## NOT DERIVABLE', '', 'Statements of the earlier report that the saved results cannot reproduce. Do not restate them as computed values.', '',
            '| Earlier text | Why |', '|---|---|']
    for phrase, reason in NOT_DERIVABLE:
        doc.append(f'| {cell(phrase)} | {cell(reason)} |')
    doc += ['', '## Notes', '']
    for note in extras:
        doc.append(f'- {note}')
    (GENERATED/'MACROS.md').write_text('\n'.join(doc)+'\n', encoding='utf-8')
    changed = [name for phrase, old, name in OLD_REPORT
               if name in nb.entries and plain(nb[name], ' ').replace('\u2212', '-') != old]
    return changed


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------

COLUMN, PAGE = 3.5, 7.16        # IEEE single-column and full-page figure widths (inches)
INK = '#191919'                 # primary ink for text
AXIS = '#4d4d4d'                # axis lines and ticks (darker than screen chrome so they print)
GRID = '#e3e3e3'                # hairline grid
REFERENCE = '#666666'           # secondary ink: reference and zero lines
# Categorical slots: Okabe-Ito blue, vermillion and bluish green. Validated with the dataviz skill's
# validate_palette.js (light mode, adjacent and all pairs): CVD dE >= 11.0, normal-vision dE >= 18.7,
# every slot >= 3:1 on white. Markers or line styles always back up the colour for grayscale print.
BLUE, VERMILLION, GREEN = '#0072b2', '#d55e00', '#009e73'
BAR = '#8c8c8c'                 # one contextual series (capacity) that is not one of the categories
# Sequential ramp for magnitudes: the documented single-hue blue ramp (steps 100 to 700), light to dark.
SEQUENTIAL = ['#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1', '#519ced', '#338ced', '#257de0',
              '#2370cd', '#1b64be', '#1757ac', '#0f4a96', '#0e3d7e']
THRESHOLD_STYLE = {200: dict(color=BLUE, marker='o', linestyle='-'),
                   500: dict(color=VERMILLION, marker='s', linestyle='--'),
                   1000: dict(color=GREEN, marker='^', linestyle=':')}
MODEL_STYLE = {'Logistic price + calendar': dict(color=BLUE, linestyle='-', label='Logistic, price + calendar'),
               'Boosted price + calendar': dict(color=VERMILLION, linestyle='--', label='Boosted, price + calendar'),
               'Boosted calendar only': dict(color=GREEN, linestyle='-.', label='Boosted, calendar only')}
DASHED = (0, (3.5, 2.5))
DOTTED = (0, (1, 1.5))           # reference lines that share a panel with a dashed series
RC = {
    'font.family': 'serif',
    'font.serif': ['STIXGeneral', 'Liberation Serif', 'FreeSerif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.linewidth': 0.5, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK, 'text.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True, 'axes.labelpad': 2.5,
    'axes.unicode_minus': True,
    'xtick.color': AXIS, 'ytick.color': AXIS, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
    'xtick.major.pad': 2, 'ytick.major.pad': 2,
    'grid.color': GRID, 'grid.linewidth': 0.4, 'grid.linestyle': '-',
    'lines.linewidth': 1.0, 'lines.markersize': 4, 'lines.markeredgewidth': 0.6, 'lines.solid_capstyle': 'round',
    'lines.dash_capstyle': 'butt',
    'patch.linewidth': 0.6,
    'legend.frameon': False, 'legend.handlelength': 2.2, 'legend.handletextpad': 0.5, 'legend.borderaxespad': 0.2,
    'legend.borderpad': 0.2, 'legend.columnspacing': 1.2, 'legend.labelspacing': 0.25,
    'figure.dpi': 100, 'savefig.dpi': 600, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'figure.constrained_layout.w_pad': 0.03, 'figure.constrained_layout.h_pad': 0.03,
    'figure.constrained_layout.wspace': 0.04, 'figure.constrained_layout.hspace': 0.04,
    'pdf.compression': 9,
}
PDF_METADATA = {'Creator': 'TexasGrid tools/build_report.py', 'CreationDate': None}


def thousands(value, position=None):
    """Tick labels with thousands separators and a true minus sign."""
    if value == 0:
        return '0'
    text = f'{abs(value):,.0f}' if abs(value) >= 1 else f'{abs(value):g}'
    return ('\u2212' if value < 0 else '')+text


def panel_tag(axis, text, x=-0.02):
    axis.text(x, 1.0, text, transform=axis.transAxes, ha='right', va='bottom', fontsize=8, fontweight='bold')


def save_figure(figure, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES/f'{name}.pdf'
    figure.savefig(path, format='pdf', metadata=PDF_METADATA)
    plt.close(figure)
    return path


def wilson(k, n, level=.95):
    z = NormalDist().inv_cdf(.5+level/2)
    share = k/n
    centre = (share+z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(share*(1-share)/n+z*z/(4*n*n))/(1+z*z/n)
    return centre-half, centre+half


def figure_tail_frequency(nb):
    seasons = read_results('season_summary.csv').sort_values('year')
    capacity = read_results('battery_capacity.csv').sort_values('snapshot_year')
    figure = plt.figure(figsize=(COLUMN, 2.25), layout='constrained')
    grid = figure.add_gridspec(2, 1, height_ratios=[1.85, 1])
    top = figure.add_subplot(grid[0])
    bottom = figure.add_subplot(grid[1], sharex=top)
    years = seasons.year.to_numpy()
    hours = int(seasons.hours.iloc[0])
    floor = 0.011   # percent; seasons without any qualifying hour are drawn on this line
    offsets = {200: -0.09, 500: 0.0, 1000: 0.09}
    for threshold, style in THRESHOLD_STYLE.items():
        x = years+offsets[threshold]
        rate = seasons[f'spike_{threshold}_rate'].to_numpy()*100
        seen = rate > 0
        top.plot(x[seen], rate[seen], color=style['color'], linestyle=style['linestyle'], lw=0.9, marker=style['marker'],
                 markersize=3.8, markeredgecolor='white', markeredgewidth=0.5,
                 label=f'\u2265 USD {threshold:,}/MWh', zorder=3)
        for xi in x[~seen]:
            top.plot([xi], [floor], marker=style['marker'], markersize=3.8, markerfacecolor='white',
                     markeredgecolor=style['color'], markeredgewidth=0.8, linestyle='none', clip_on=False, zorder=4)
            top.annotate('0 h', (xi, floor), xytext=(4, 1.5), textcoords='offset points', fontsize=7, ha='left', va='bottom',
                         color=INK)
    one_hour = 100/hours
    top.axhline(one_hour, color=REFERENCE, lw=0.5, zorder=1)   # solid hairline: the 500 series is dashed
    top.annotate(f'1 h of {hours:,}', (2026.33, one_hour), xytext=(0, 1.5), textcoords='offset points', ha='right',
                 va='bottom', fontsize=7, color=REFERENCE)
    top.set_yscale('log')
    top.set_ylim(floor, 12)
    top.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10]))
    top.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f'{value:g}'))
    top.yaxis.set_minor_formatter(NullFormatter())
    top.set_ylabel('Hours at or above\nthreshold (%)')
    top.grid(axis='y', which='major')
    top.legend(loc='upper right', handlelength=2.6)
    top.tick_params(axis='x', labelbottom=False)
    gigawatts = capacity.capacity_mw.to_numpy()/1000
    bars = bottom.bar(capacity.snapshot_year, gigawatts, width=0.5, color=BAR, edgecolor='none', zorder=2)
    for bar, year in zip(bars, capacity.snapshot_year):
        bottom.annotate(plain(nb['BatteryCapacityGW'+yr(year)]), (bar.get_x()+bar.get_width()/2, bar.get_height()),
                        xytext=(0, 1.5), textcoords='offset points', ha='center', va='bottom', fontsize=7)
    bottom.set_ylim(0, 24)
    bottom.yaxis.set_major_locator(FixedLocator([0, 10, 20]))
    bottom.set_ylabel('Sep. battery\ncapacity (GW)')
    bottom.grid(axis='y')
    bottom.set_xticks(years)
    bottom.set_xticklabels([str(year) for year in years])
    bottom.set_xlim(2022.55, 2026.45)
    bottom.set_xlabel('Year')
    figure.align_ylabels([top, bottom])
    return save_figure(figure, 'tail_frequency')


def figure_storage_margins(nb):
    daily = read_results('arbitrage_daily.csv')
    data = daily.loc[daily.hub.eq('HB_HUBAVG') & daily.energy_mwh.eq(2)]
    figure, axis = plt.subplots(figsize=(COLUMN, 2.1), layout='constrained')
    hour = {name: str(int(nb['FixedClock'+name].split(':')[0])) for name in
            ('ChargeStart', 'ChargeEnd', 'DischargeStart', 'DischargeEnd')}   # windows parsed from markets.py
    clock = f"Fixed clock {hour['ChargeStart']}\u2013{hour['ChargeEnd']} h / {hour['DischargeStart']}\u2013{hour['DischargeEnd']} h"
    policies = [('oracle_usd', BLUE, '#bfd9ea', -0.19, 'Perfect foresight'),
                ('fixed_clock_usd', VERMILLION, 'white', 0.19, clock)]
    axis.axhline(0, color=REFERENCE, lw=0.5, zorder=1)
    for column, color, face, offset, label in policies:
        stats = []
        for year in YEARS:
            values = data.loc[data.year.eq(year), column].to_numpy()
            low, q1, median, q3, high = np.percentile(values, [5, 25, 50, 75, 95])
            stats.append(dict(med=median, q1=q1, q3=q3, whislo=low, whishi=high, mean=values.mean(),
                              fliers=values[(values < low) | (values > high)], label=str(year)))
        axis.bxp(stats, positions=np.arange(len(YEARS))+offset, widths=0.3, patch_artist=True, showmeans=True,
                 showfliers=True, manage_ticks=False,
                 boxprops=dict(facecolor=face, edgecolor=color, linewidth=0.7),
                 medianprops=dict(color=color, linewidth=1.1, solid_capstyle='butt'),
                 whiskerprops=dict(color=color, linewidth=0.7), capprops=dict(color=color, linewidth=0.7),
                 flierprops=dict(marker='o', markersize=1.8, markerfacecolor=color, markeredgecolor='none', alpha=0.75),
                 meanprops=dict(marker='D', markersize=3.2, markerfacecolor=INK, markeredgecolor='white', markeredgewidth=0.4))
    axis.set_yscale('symlog', linthresh=10, linscale=0.5)
    axis.set_ylim(-400, 30000)
    axis.yaxis.set_major_locator(FixedLocator([-100, 0, 10, 100, 1000, 10000]))
    axis.yaxis.set_major_formatter(FuncFormatter(thousands))
    axis.yaxis.set_minor_locator(FixedLocator(np.concatenate([-np.arange(20, 100, 10), -np.arange(200, 400, 100),
                                                              np.arange(20, 100, 10), np.arange(200, 1000, 100),
                                                              np.arange(2000, 10000, 1000), np.arange(20000, 30001, 10000)])))
    axis.set_xticks(range(len(YEARS)))
    axis.set_xticklabels([str(year) for year in YEARS])
    axis.set_xlim(-0.55, len(YEARS)-0.45)
    axis.set_xlabel('Season (July\u2013October)')
    axis.set_ylabel('Daily energy margin\n(USD per MW-day)')
    axis.grid(axis='y', which='major')
    handles = [Patch(facecolor=face, edgecolor=color, linewidth=0.7, label=label) for _, color, face, _, label in policies]
    handles.append(Line2D([], [], marker='D', markersize=3.2, markerfacecolor=INK, markeredgecolor='white', linestyle='none',
                          label='Mean'))
    figure.legend(handles=handles, loc='outside upper center', ncol=3, handlelength=1.4, columnspacing=0.9)
    return save_figure(figure, 'storage_margins')


def figure_forecast(nb, bins):
    predictions = pd.read_parquet(RESULTS/'test_predictions.parquet')
    metrics = read_results('forecast_metrics.csv')
    protocol = read_json(RESULTS/'forecast_protocol.json')
    selected = protocol['selected_model']
    figure, (curve, reliability) = plt.subplots(1, 2, figsize=(COLUMN, 2.15), layout='constrained')
    handles = []
    for name, style in MODEL_STYLE.items():
        precision, recall, _ = precision_recall_curve(predictions.label, predictions[name])
        stored = metrics.loc[metrics.model.eq(name) & metrics.split.eq('test_2026'), 'average_precision'].iloc[0]
        check(math.isclose(average_precision_score(predictions.label, predictions[name]), stored, rel_tol=1e-9),
              f'Saved predictions do not reproduce the average precision of {name}')
        word = CANDIDATES[name]
        line, = curve.plot(recall, precision, drawstyle='steps-post', color=style['color'], linestyle=style['linestyle'], lw=0.9,
                           label=f"{style['label']} (AP {plain(nb['AvgPrecision'+word+'Test'])})")
        handles.append(line)
    frequency = predictions.label.mean()
    reference = curve.axhline(frequency, color=REFERENCE, lw=0.8, linestyle=DOTTED,
                              label=f"2026 event frequency ({plain(nb['TestEventRate'])})")
    handles.append(reference)
    curve.set_xlim(0, 1)
    curve.set_ylim(0, 1.02)
    curve.set_xlabel('Recall')
    curve.set_ylabel('Precision')
    curve.set_aspect('equal', adjustable='box')
    curve.grid(True)
    lows, highs = zip(*(wilson(int(row.k), int(row.n)) for row in bins.itertuples()))
    observed = bins.rate.to_numpy()*100
    predicted = bins.probability.to_numpy()*100
    limit = math.ceil(max(max(highs)*100, predicted.max())/2)*2
    reliability.plot([0, limit], [0, limit], color=REFERENCE, lw=0.8, linestyle=DOTTED, zorder=1)
    reliability.errorbar(predicted, observed, yerr=[observed-np.array(lows)*100, np.array(highs)*100-observed], fmt='o',
                         color=BLUE, markersize=3.2, markeredgecolor='white', markeredgewidth=0.4, elinewidth=0.7, zorder=3)
    reliability.annotate('Perfect\ncalibration', (limit*0.62, limit*0.62), xytext=(-2, 4), textcoords='offset points',
                         ha='right', va='bottom', fontsize=7, color=REFERENCE, rotation=0)
    reliability.set_xlim(0, limit)
    reliability.set_ylim(0, limit)
    reliability.set_aspect('equal', adjustable='box')
    reliability.set_xlabel('Mean predicted (%)')
    reliability.set_ylabel('Observed frequency (%)')
    step = 4 if limit > 8 else 2
    for axis in (reliability.xaxis, reliability.yaxis):
        axis.set_major_locator(FixedLocator(np.arange(0, limit+0.1, step)))
    reliability.grid(True)
    panel_tag(curve, '(a)', x=-0.2)
    panel_tag(reliability, '(b)', x=-0.2)
    figure.legend(handles=handles, loc='outside lower center', ncol=1, handlelength=2.4)
    return save_figure(figure, 'forecast')


def figure_connectedness():
    """The 2026 generalized FEVD shares in one column; the 2023 matrix is nearly uniform and is summarized in the caption."""
    matrices = {year: pd.read_csv(RESULTS/f'connectedness_{year}.csv', index_col=0) for year in (2023, 2026)}
    names = list(matrices[2026].columns)
    check(all(list(matrix.columns) == names and list(matrix.index) == names for matrix in matrices.values()),
          'The connectedness matrices list different nodes')
    labels = [name.replace('HB_', 'H:').replace('LZ_', 'Z:') for name in names]
    values = matrices[2026].to_numpy()*100
    low, high = math.floor(values.min()), math.ceil(values.max())
    cmap = LinearSegmentedColormap.from_list('texasgrid_blue', SEQUENTIAL)
    norm = Normalize(low, high)
    figure, axis = plt.subplots(figsize=(COLUMN, 2.4), layout='constrained')
    size = len(names)
    mesh = axis.pcolormesh(np.arange(size+1), np.arange(size+1), values, cmap=cmap, norm=norm,
                           edgecolors='white', linewidth=0.5, antialiased=False)
    axis.set_xlim(0, size)
    axis.set_ylim(size, 0)
    axis.set_aspect('equal')
    axis.set_xticks(np.arange(size)+0.5)
    axis.set_xticklabels(labels, rotation=90)
    axis.set_yticks(np.arange(size)+0.5)
    axis.set_yticklabels(labels)
    axis.tick_params(length=0, pad=1.5)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_xlabel('Shock source (column j)')
    axis.set_ylabel('Forecast-error receiver (row i)')
    bar = figure.colorbar(mesh, ax=axis, shrink=0.86, aspect=24, pad=0.02)
    bar.set_label('Generalized FEVD share, 2026 (%)')
    bar.outline.set_linewidth(0.4)
    bar.ax.tick_params(width=0.5, length=2.5)
    bar.set_ticks(np.arange(low, high+0.1, 2))
    return save_figure(figure, 'connectedness')


def figure_node_archive(nb, table):
    figure = plt.figure(figsize=(PAGE, 1.65), layout='constrained')
    grid = figure.add_gridspec(1, 2, width_ratios=[2.35, 1])
    series = figure.add_subplot(grid[0])
    ecdf = figure.add_subplot(grid[1])
    time = table.timestamp
    series.plot(time, table.node_max, color=VERMILLION, lw=0.45, label='Highest node price', zorder=2)
    # The hub is never above the highest node (the spread is >= 0), so it is the lower envelope; a heavier stroke and the
    # darker hue keep it apart from the node series in grayscale as well.
    check((table.spread >= 0).all(), 'A hub price lies above the highest node price')
    series.plot(time, table.hub, color=BLUE, lw=0.75, label='HB_HUBAVG (hub average)', zorder=3)
    series.set_yscale('symlog', linthresh=10, linscale=0.5)
    series.set_ylim(-60, 6000)
    series.yaxis.set_major_locator(FixedLocator([-10, 0, 10, 100, 1000]))
    series.yaxis.set_major_formatter(FuncFormatter(thousands))
    series.yaxis.set_minor_locator(FixedLocator(np.concatenate([-np.arange(20, 61, 10), np.arange(20, 100, 10),
                                                                np.arange(200, 1000, 100), np.arange(2000, 6001, 1000)])))
    series.set_ylabel('Price (USD/MWh)')
    start, end = time.iloc[0], time.iloc[-1]+pd.Timedelta(minutes=15)
    series.set_xlim(start, end)
    series.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, tz=CENTRAL))
    series.xaxis.set_minor_locator(mdates.DayLocator(tz=CENTRAL))
    series.xaxis.set_major_formatter(FuncFormatter(lambda value, position: (lambda day: f'{day:%b} {day.day}')(
        mdates.num2date(value, tz=CENTRAL))))
    series.set_xlabel(f'Interval start, Central time ({start.tz_convert(CENTRAL).year})')
    series.grid(axis='y', which='major')
    # The interval with the largest node-hub gap gets a ring and a short label; its date, time and size are
    # printed in the caption from the LargestGap* macros, which come from the same row.
    largest = int(table.spread.to_numpy().argmax())
    when, peak = table.timestamp[largest], table.node_max[largest]
    check(math.isclose(table.spread[largest], plain_value(nb['LargestGapGap']), abs_tol=0.005),
          'The marked interval is not the one the LargestGap macros describe')
    series.plot([when], [peak], marker='o', markersize=5, markerfacecolor='none', markeredgecolor=INK, markeredgewidth=0.7,
                linestyle='none', zorder=4)
    series.annotate('Largest node\u2013hub gap', (when, peak), xytext=(5, 0), textcoords='offset points', ha='left',
                    va='center', fontsize=7)
    series.legend(loc='lower left', ncol=2, handlelength=1.6)
    spread = np.sort(table.spread.to_numpy())
    share = np.arange(1, len(spread)+1)/len(spread)*100
    ecdf.step(spread, share, where='post', color=INK, lw=0.9)
    ecdf.set_xscale('symlog', linthresh=1, linscale=0.4)
    ecdf.set_xlim(0, 5000)
    ecdf.set_ylim(0, 100)
    ecdf.xaxis.set_major_locator(FixedLocator([0, 1, 10, 100, 1000]))
    ecdf.xaxis.set_major_formatter(FuncFormatter(thousands))
    ecdf.xaxis.set_minor_locator(FixedLocator(np.concatenate([np.arange(2, 10), np.arange(20, 100, 10), np.arange(200, 1000, 100),
                                                              np.arange(2000, 5001, 1000)])))
    ecdf.yaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    ecdf.axvline(100, color=REFERENCE, lw=0.7, linestyle=DASHED)
    below = 100-plain_value(nb['SpreadHundredShare'])
    # The label sits in the empty upper left and a hairline leads to where the curve crosses USD 100.
    ecdf.annotate(f"{plain(nb['SpreadHundredShare'])} of intervals:\nnode \u2265 hub + USD 100", (100, below),
                  xytext=(0.04, 0.97), textcoords='axes fraction', ha='left', va='top', fontsize=7,
                  arrowprops=dict(arrowstyle='-', color=REFERENCE, lw=0.5, relpos=(1, 0), shrinkA=1, shrinkB=1.5))
    ecdf.plot([100], [below], marker='o', markersize=3, markerfacecolor='white', markeredgecolor=INK, markeredgewidth=0.6,
              linestyle='none', zorder=4)
    ecdf.set_xlabel('Highest node minus hub (USD/MWh)')
    ecdf.set_ylabel('Intervals at or below (%)')
    ecdf.grid(True, which='major')
    panel_tag(series, '(a)', x=-0.045)
    panel_tag(ecdf, '(b)', x=-0.13)
    return save_figure(figure, 'node_archive')


EXPECTED_WIDTH = {'tail_frequency': COLUMN, 'storage_margins': COLUMN, 'forecast': COLUMN,
                  'connectedness': COLUMN, 'node_archive': PAGE}


def pdf_fonts(document):
    """{(name, type): embedded} for every font of every page, including fonts inside included figures (Form
    XObjects), plus any Type 3 font object anywhere in the file. A font counts as embedded only if every use is."""
    fonts = {}
    for page in document:
        for xref, extension, kind, base, *_ in page.get_fonts(full=True):
            fonts[(base, kind)] = fonts.get((base, kind), True) and extension not in ('n/a', '')
    for xref in range(1, document.xref_length()):
        if document.xref_get_key(xref, 'Type') == ('name', '/Font') and \
                document.xref_get_key(xref, 'Subtype') == ('name', '/Type3'):
            kind, name = document.xref_get_key(xref, 'BaseFont')
            fonts[(name.lstrip('/') if kind == 'name' else f'unnamed font object {xref}', 'Type3')] = False
    return fonts


def check_figures(paths):
    results = []
    for path in paths:
        with pymupdf.open(path) as document:
            check(document.page_count == 1, f'{path.name} has {document.page_count} pages')
            rect = document[0].rect
            width, height = rect.width/72, rect.height/72
            check(abs(width-EXPECTED_WIDTH[path.stem]) < 0.005, f'{path.name} is {width:.3f} in wide')
            fonts = pdf_fonts(document)
            bad = [f'{name} ({kind})' for (name, kind), embedded in fonts.items() if kind == 'Type3' or not embedded]
            check(not bad, f'{path.name} has Type 3 or unembedded fonts: {bad}')
            results.append(f'{path.name}: {width:.2f} x {height:.2f} in, fonts {sorted({name.split("+")[-1] for name, _ in fonts})}')
    return results


def previews(paths):
    folder = BUILD/'previews'
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for path in paths:
        with pymupdf.open(path) as document:
            page = document[0]
            for scale, suffix in [(1, '1x'), (2, '2x')]:
                pixmap = page.get_pixmap(dpi=96*scale, alpha=False)
                target = folder/f'{path.stem}_{suffix}.png'
                pixmap.save(target)
                written.append(target)
            gray = page.get_pixmap(dpi=192, colorspace=pymupdf.csGRAY, alpha=False)
            target = folder/f'{path.stem}_gray.png'
            gray.save(target)
            written.append(target)
    return written


# ----------------------------------------------------------------------------------------------
# LaTeX build
# ----------------------------------------------------------------------------------------------

def run_tool(command, cwd, name):
    result = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding='utf-8', errors='replace')
    return result.returncode, result.stdout


def latex_problems(log):
    errors = [line for line in log.splitlines() if line.startswith('!') or re.match(r'^\S+\.tex:\d+: ', line)]
    undefined = re.findall(r"(?:Reference|Citation) `[^']+' on page \d+ undefined", log)
    missing = re.findall(r'Missing character: There is no .*', log)
    overfull = re.findall(r'Overfull \\hbox \((\d+\.\d+)pt too wide\)', log)
    return errors, undefined, missing, [float(width) for width in overfull]


def build_pdf():
    source = REPORT/f'{PAPER}.tex'
    if not source.exists():
        print(f'PDF: skipped, {rel(source)} does not exist yet.')
        return None
    if shutil.which('pdflatex') is None:
        print('PDF: pdflatex was not found, so the PDF was not built and the existing PDF was left untouched.')
        return None
    BUILD.mkdir(parents=True, exist_ok=True)
    latex = ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', '-file-line-error', f'-output-directory={BUILD.name}', source.name]
    passes = [latex]
    if (REPORT/'references.bib').exists():
        if shutil.which('bibtex') is None:
            raise SystemExit('PDF: report/references.bib exists but bibtex was not found.')
        passes += [['bibtex', f'{BUILD.name}/{PAPER}'], latex, latex]
    else:
        passes += [latex, latex]
    for command in passes:
        code, output = run_tool(command, REPORT, command[0])
        if command[0] == 'bibtex':
            if code >= 2:
                raise SystemExit(f'PDF: bibtex failed:\n{output[-3000:]}')
            warnings = [line for line in output.splitlines() if line.startswith('Warning--')]
            if warnings:
                print('PDF: bibtex warnings:\n  '+'\n  '.join(warnings))
            continue
        log = (BUILD/f'{PAPER}.log').read_text(encoding='utf-8', errors='replace') if (BUILD/f'{PAPER}.log').exists() else output
        errors, _, _, _ = latex_problems(log)
        if code != 0 or errors:
            raise SystemExit('PDF: LaTeX stopped with errors:\n  '+'\n  '.join(errors[:20] or output.splitlines()[-30:]))
    log = (BUILD/f'{PAPER}.log').read_text(encoding='utf-8', errors='replace')
    if 'Rerun to get' in log:   # LaTeX or hyperref saw labels move on the last pass: one more pass, then insist
        code, output = run_tool(latex, REPORT, 'pdflatex')
        log = (BUILD/f'{PAPER}.log').read_text(encoding='utf-8', errors='replace')
        if code != 0 or 'Rerun to get' in log:
            raise SystemExit('PDF: cross-references still change after an extra LaTeX pass; see '+rel(BUILD/(PAPER+'.log')))
    errors, undefined, missing, overfull = latex_problems(log)
    if undefined:
        raise SystemExit('PDF: undefined references or citations after the final pass:\n  '+'\n  '.join(sorted(set(undefined))))
    if missing:
        raise SystemExit('PDF: characters missing from the fonts:\n  '+'\n  '.join(sorted(set(missing))))
    if overfull:
        print(f'PDF: {len(overfull)} overfull lines (widest {max(overfull):.1f} pt); see {rel(BUILD/(PAPER+".log"))}')
    built = BUILD/f'{PAPER}.pdf'
    target = REPORT/f'{PAPER}.pdf'
    shutil.copyfile(built, target)
    with pymupdf.open(target) as document:
        pages = document.page_count
        fonts = pdf_fonts(document)
    print(f'PDF: {rel(target)} has {pages} pages')
    if pages >= PAGE_LIMIT:
        raise SystemExit(f'PDF: {pages} pages; the paper must stay under {PAGE_LIMIT} pages. The submission copy was not replaced.')
    bad = sorted(f'{name} ({kind})' for (name, kind), embedded in fonts.items() if kind == 'Type3' or not embedded)
    if bad:
        raise SystemExit('PDF: Type 3 or unembedded fonts; the submission copy was not replaced:\n  '+'\n  '.join(bad))
    print(f'PDF: all {len(fonts)} fonts are embedded and none is Type 3')
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(target, SUBMISSION)
    print(f'PDF: copied to {rel(SUBMISSION)}')
    return target


# ----------------------------------------------------------------------------------------------

def battery_note(nb):
    """Warn writers that the EIA-930 battery series shows no net charging before 2026."""
    years = [year for year in YEARS if 'BatteryNetLowGW'+yr(year) in nb.entries]
    lows = '; '.join(f"{year}: {plain(nb['BatteryNetLowGW'+yr(year)])} GW at {nb['BatteryNetLowHour'+yr(year)]}" for year in years)
    charging = [year for year in years if 'BatteryChargePeakGW'+yr(year) in nb.entries]
    missing = [year for year in YEARS if year not in years]
    coverage = '; '.join(f"{year}: {nb['BatteryDispatchHours'+yr(year)]} of {nb['SeasonHours']} hours" for year in years)
    return (f'Hourly battery profiles (results/hourly_profiles.csv): the lowest mean net battery output by local hour is '
            f'{lows}. Only {", ".join(map(str, charging)) or "no year"} has a negative hourly mean, so BatteryChargePeak* '
            f'exists only there; in the other years the EIA-930 battery series shows net discharge in every hourly mean, so '
            f'dispatch shapes are not comparable across years without a note on how the series records charging. '
            f'Hours with a battery value ({coverage}); no battery series: {", ".join(map(str, missing)) or "none"}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--no-pdf', action='store_true', help='Write numbers and figures but do not run LaTeX')
    parser.add_argument('--previews', action='store_true', help='Also render PNG previews into report/build/previews')
    arguments = parser.parse_args()
    for path in (RESULTS, DATA, NODES):
        if not path.exists():
            raise SystemExit(f'{path} does not exist; set TEXASGRID_HOME to the project folder.')
    nb = Numbers()
    table = node_overview()
    data_numbers(nb)
    spike_numbers(nb)
    capacity_numbers(nb)
    sensitivity = matching_numbers(nb)
    support_numbers(nb)
    storage_numbers(nb)
    bins = forecast_numbers(nb)
    connectedness_numbers(nb)
    system_numbers(nb)
    evidence_numbers(nb)
    archive = node_numbers(nb, table)
    supplementary_numbers(nb)
    measurement_numbers(nb)
    notes = [
        f'Node-archive statistics follow texasgrid.nodes overview() and interval(); cross-check with the package: {archive["cross_check"]}.',
        'Spread percentiles use linear interpolation (pandas quantile). Highlighted intervals are the first in time among ties, '
        'as numpy argmax in overview() returns.',
        f'Matching sensitivity: the most negative difference comes from {int(sensitivity["low"].net_load_bins)} net-load bins, '
        f'{sensitivity["low"].temperature_bin_c:g} C temperature bins and {int(sensitivity["low"].hour_block)}-hour blocks; the least '
        f'negative from {int(sensitivity["high"].net_load_bins)} bins, {sensitivity["high"].temperature_bin_c:g} C and '
        f'{int(sensitivity["high"].hour_block)}-hour blocks.',
        'Storage figure: boxes span the 25th to 75th percentile, the line is the median, whiskers reach the 5th and 95th '
        'percentiles, dots are the days beyond them and diamonds are means. The y axis is symmetric-log (linear within USD 10).',
        'Forecast figure: reliability bins are ten equal-count bins of the selected model\'s test probability (as in '
        'texasgrid.figures); vertical bars are 95% Wilson intervals of the observed frequency.',
        'Timing values (query benchmark, API latency, storage solve time, model latency) come from the project laptop '
        'described by the Benchmark macros, except the ApiLinux* and LinuxQuery* values, which were measured on the Linux '
        'machine (results/api_latency_linux.json, results/reproduction_rerun_linux.json). Timings do not reproduce across machines.',
        battery_note(nb),
    ]
    changed = write_numbers(nb, notes)
    print('Authors: '+', '.join(write_authors())+f' written to {rel(GENERATED)}/authors.tex')
    print(f'Numbers: {len(nb.entries)} macros written to {rel(GENERATED)}/numbers.tex, numbers.json and MACROS.md')
    if changed:
        print('Numbers: values that differ from the earlier report: '+', '.join(changed))
    plt.rcParams.update(RC)
    figures = [figure_tail_frequency(nb), figure_storage_margins(nb),
               figure_forecast(nb, bins), figure_connectedness(), figure_node_archive(nb, table)]
    for line in check_figures(figures):
        print('Figure: '+line)
    if arguments.previews:
        written = previews(figures)
        print(f'Previews: {len(written)} PNG files in {rel(BUILD/"previews")}')
    if arguments.no_pdf:
        print('PDF: skipped (--no-pdf).')
    else:
        build_pdf()


if __name__ == '__main__':
    main()
