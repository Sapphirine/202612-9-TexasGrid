#!/usr/bin/env python3
"""Download the node price reports TexasGrid was missing (ERCOT report NP6-905-CD) from ERCOT's
Public API archive. It needs nothing but Python 3 (3.8 or later).

ERCOT's public web list keeps each 15-minute report for only about a week. Older reports stay in
ERCOT's Public API archive, which needs your own account at https://apiexplorer.ercot.com: sign in,
subscribe to the "Public API" product, and copy the Primary key from your Profile page.

By default it fetches the two stretches TexasGrid was missing until Dec 16 2026 (Central time):
    Nov 7 2026 8:45 PM  to  Nov 25 2026 11:45 PM    1,740 reports
    Dec 7 2026 7:15 PM  to  Dec 7 2026 11:45 PM        18 reports

    python3 backfill_node_archive.py --dry-run    sign in and check what ERCOT has; download nothing
    python3 backfill_node_archive.py              download them

It asks for your ERCOT email, password and Primary key (or reads ERCOT_API_USERNAME,
ERCOT_API_PASSWORD and ERCOT_API_SUBSCRIPTION_KEY). What you type is not shown or saved.
Each report is saved as <docId>.zip, the layout of the repo's data/raw/live, in a folder named
ercot_node_reports next to this script, or in --save-to FOLDER (in the repo: --save-to data/raw/live).
A report whose 15-minute interval is already in that folder is not downloaded again, so running it
again only fetches what is still missing. Then, in the repo: put the .zip files in data/raw/live and
run  python -m texasgrid.nodes

ERCOT's terms: use your own account (no shared logins), and download the same report at most three
times in 12 months, so keep the files. ERCOT restricts access from outside the United States.

Version of Dec 16 2026: the archive is listed half a day at a time. If ERCOT refuses the list request,
the script prints ERCOT's reason and tries a few other forms of the request, each once (they only
list; nothing is downloaded), and goes on with the first form that works, or reads the whole list
page by page. The first download is a small one (5 reports). Downloads are written to
download_log.tsv in the save folder, and no report is asked for more than twice, which leaves one of
ERCOT's three. A download that may have delivered something (cut off, damaged, an ERCOT failure) is
not repeated in the same run; ERCOT's reply is kept in the _received folder and the run stops.
"""
import argparse
import getpass
import http.client
import http.cookiejar
import io
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

VERSION = 'version of Dec 16 2026'
BASE_URL = 'https://api.ercot.com/api/public-reports'
TOKEN_URL = ('https://ercotb2c.b2clogin.com/ercotb2c.onmicrosoft.com/'
             'B2C_1_PUBAPI-ROPC-FLOW/oauth2/v2.0/token')
CLIENT_ID = 'fec253ea-0d06-4272-a5e6-b478baeecd70'
REPORT = 'np6-905-cd'
USER_AGENT = 'TexasGrid academic research (course project)'
FOLDER_NAME = 'ercot_node_reports'
QUARTER = timedelta(minutes=15)
# Report names carry the END of the 15-minute interval in Central time, e.g.
# SPPHLZNP6905_20261106_1300_csv holds 12:45-13:00; ..._20261126_0000_csv holds Nov 25 23:45-24:00.
LABEL = re.compile(r'(\d{8})_(\d{4})(xhr)?', re.IGNORECASE)
# The stretches that had no data until Dec 16 2026, Central time: the last report before the first ends Nov 7 20:45 and the
# first after it ends Nov 26 00:00; the second runs from Dec 7 19:15 to the Dec 8 00:00 report.
GAPS = (('2026-11-07T20:45', '2026-11-25T23:45'), ('2026-12-07T19:15', '2026-12-07T23:45'))
# Archive listings are by posting time (about two minutes after an interval ends). Each stretch is
# listed with a wide margin, also in case ERCOT reads the times as UTC; only reports whose own
# interval is wanted are downloaded.
MARGIN_BEFORE, MARGIN_AFTER = timedelta(hours=7), timedelta(hours=8)
FIRST_BATCH = 5
LEDGER_NAME = 'download_log.tsv'
INBOX_NAME = '_received'
MAX_REQUESTS = 2   # ERCOT allows three downloads of a report in 12 months; keep one spare
# The archive is listed in spans of this length (the posting times of about 100 reports).
CHUNK = timedelta(hours=12)
# Forms of the archive list request: (description, report name in the path, time format, page size,
# shorter span or None). The first is what working clients send (gridstatus 0.37: postDatetimeFrom/To
# as 2026-11-07T13:45:00, size 1000, page). The others are tried once each, only when ERCOT refuses it.
FORMS = (
    ('the usual request', REPORT, '%Y-%m-%dT%H:%M:%S', 1000, None),
    ('without page size', REPORT, '%Y-%m-%dT%H:%M:%S', None, None),
    ('100 per page', REPORT, '%Y-%m-%dT%H:%M:%S', 100, None),
    ('times without seconds', REPORT, '%Y-%m-%dT%H:%M', 1000, None),
    ('dates only', REPORT, '%Y-%m-%d', 1000, None),
    ('report name in capitals', REPORT.upper(), '%Y-%m-%dT%H:%M:%S', 1000, None),
    ('one hour at a time', REPORT, '%Y-%m-%dT%H:%M:%S', 1000, timedelta(hours=1)),
)
# Used only when ERCOT refuses every form above but lists without times: the whole list, page by page.
PAGED = ('the whole list without times, page by page', REPORT, None, 1000, None)
MAX_PAGES = 600
SEND_OUTPUT = 'Please send this whole output (it contains no password or key).'
CERT_HELP = ("Could not check the security certificate of ERCOT's website.\n"
             "If you installed Python from python.org: open Applications > Python 3.x, double-click\n"
             "'Install Certificates.command', then run this again.")


class ApiError(Exception):
    def __init__(self, text, status=None, reason='', unclear=False):
        super().__init__(text)
        # unclear: a download that may have delivered files (cut off, an ERCOT failure, an odd reply)
        self.status, self.reason, self.unclear = status, reason, unclear


class Ledger:
    """download_log.tsv: one line per document per download request that may have delivered it."""

    def __init__(self, folder):
        self.path = folder / LEDGER_NAME
        self.counts = Counter()
        if self.path.is_file():
            for line in self.path.read_text(encoding='utf-8', errors='replace').splitlines():
                doc_id = line.split('\t', 1)[0].strip()
                if doc_id and not doc_id.startswith('#'):
                    self.counts[doc_id] += 1

    def add(self, doc_ids, what):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        with self.path.open('a', encoding='utf-8') as out:
            for doc_id in doc_ids:
                out.write(f'{doc_id}\t{stamp}\t{what}\n')
                self.counts[str(doc_id)] += 1


class NetworkError(Exception):
    pass


def parse_time(text):
    for form in ('%Y-%m-%dT%H:%M', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M'):
        try:
            return datetime.strptime(text, form)
        except ValueError:
            pass
    raise argparse.ArgumentTypeError(f'{text!r} is not a time like 2026-11-07T20:45')


def ends(start, stop):
    """The 15-minute intervals that make up start..stop, by the time each one ends."""
    found, end = [], start + QUARTER
    while end <= stop:
        found.append(end)
        end += QUARTER
    return found


def label_of(name):
    match = LABEL.search(name or '')
    return (match.group(1), match.group(2), (match.group(3) or '').lower()) if match else None


def label_for(end):
    return end.strftime('%Y%m%d'), end.strftime('%H%M'), ''


def label_time(label):
    return datetime.strptime(label[0] + label[1], '%Y%m%d%H%M')


def show(label):
    return f'{label_time(label) - QUARTER:%b %d %I:%M %p}'


def csv_member(data):
    """Name of the CSV inside a complete report zip, or None if the bytes are not one."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if archive.testzip() is not None:
                return None
            return next((n for n in archive.namelist() if n.lower().endswith('.csv')), None)
    except Exception:
        return None


def as_report_zip(name, data):
    """A report zip holding one CSV, the layout of the saved reports."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, data)
    return buffer.getvalue()


def number(text):
    return int(text) if str(text).isdigit() else 0


def find_key(value, key):
    if isinstance(value, dict):
        if key in value:
            return value[key]
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            found = find_key(item, key)
            if found is not None:
                return found
    return None


def scrub(text, secrets):
    for secret in secrets:
        if secret and len(secret) > 3:
            text = text.replace(secret, '***')
    return text


def reason_of(body, secrets=()):
    """ERCOT's own explanation in an error reply, shortened, with any password, key or token removed."""
    text = ''
    try:
        data = json.loads(body.decode('utf-8', 'replace')) if body else None
    except ValueError:
        data = None
    if isinstance(data, dict):
        parts = [str(data[k]) for k in ('message', 'error_message', 'error_description', 'error', 'title', 'detail')
                 if data.get(k)]
        for k in ('errors', 'data'):
            if data.get(k):
                parts.append(json.dumps(data[k])[:200])
        text = ' | '.join(parts) or json.dumps(data)[:300]
    elif body:
        text = body[:300].decode('utf-8', 'replace')
        if '<html' in text.lower() or '<!doctype' in text.lower():
            text = 'a web page'
    return scrub(' '.join(text.split())[:400], secrets)


def spans_of(windows, length):
    pieces = []
    for low, high in windows:
        while low < high:
            pieces.append((low, min(low + length, high)))
            low += length
    return pieces


def list_params(form, start, stop, page):
    if form[2] == '%Y-%m-%d':
        stop += timedelta(days=1)
    params = dict(postDatetimeFrom=start.strftime(form[2]), postDatetimeTo=stop.strftime(form[2]))
    if form[3]:
        params.update(size=form[3], page=page)
    elif page > 1:
        params['page'] = page
    return params


def href_of(item):
    links = item.get('_links')
    if isinstance(links, dict) and isinstance(links.get('endpoint'), dict):
        return str(links['endpoint'].get('href') or '')
    for link in item.get('links') or []:
        if isinstance(link, dict) and 'download=' in str(link.get('href') or ''):
            return str(link['href'])
    return ''


def doc_id_of(item):
    doc_id = item.get('docId')
    href = href_of(item)
    if doc_id is None and 'download=' in href:
        doc_id = href.rsplit('download=', 1)[-1]
    return None if doc_id is None else str(doc_id)


def add_document(documents, item):
    """Adds one listed archive document to {docId: document}; True if it was not there yet."""
    doc_id = doc_id_of(item)
    if doc_id is None or doc_id in documents:
        return False
    documents[doc_id] = dict(doc_id=doc_id, name=str(item.get('friendlyName') or ''),
                             posted=str(item.get('postDatetime') or ''), href=href_of(item))
    return True


def posted_time(posted):
    try:
        return datetime.strptime(str(posted)[:19], '%Y-%m-%dT%H:%M:%S')
    except ValueError:
        return None


def ssl_context():
    context = ssl.create_default_context()
    try:
        import certifi
        context.load_verify_locations(cafile=certifi.where())
    except Exception:
        pass
    if os.path.isfile('/etc/ssl/cert.pem'):   # where macOS keeps its trusted certificates
        try:
            context.load_verify_locations(cafile='/etc/ssl/cert.pem')
        except (ssl.SSLError, OSError):
            pass
    return context


class Client:
    def __init__(self, username, password, key, base_url, token_url, min_interval, retry_wait):
        self.username, self.password, self.key = username, password, key
        self.base_url, self.token_url = base_url.rstrip('/'), token_url
        self.min_interval, self.retry_wait = min_interval, retry_wait
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
            urllib.request.HTTPSHandler(context=ssl_context()))
        self.token, self.token_time, self.last_call, self.calls = None, 0.0, 0.0, 0
        self.ledger, self.report_path, self.limit_known = None, REPORT, False

    def secrets(self):
        return self.password, self.key, self.token or ''

    def _pace(self):
        # ERCOT allows 30 requests a minute (developer.ercot.com, Known Limitations); stay near 20.
        wait = self.last_call + self.min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self.last_call = time.monotonic()
        self.calls += 1

    def send(self, method, url, headers=None, data=None, timeout=300):
        """One HTTP request: (status, content type, body). Network failures raise NetworkError."""
        request = urllib.request.Request(url, data=data, method=method)
        request.add_header('User-Agent', USER_AGENT)
        for name, value in (headers or {}).items():
            request.add_header(name, value)
        try:
            with self.opener.open(request, timeout=timeout) as response:
                return response.status, response.headers.get('Content-Type', ''), response.read()
        except urllib.error.HTTPError as error:
            try:
                body = error.read()
            except Exception:
                body = b''
            return error.code, (error.headers.get('Content-Type', '') if error.headers else ''), body
        except urllib.error.URLError as error:
            if isinstance(error.reason, ssl.SSLCertVerificationError):
                raise SystemExit(CERT_HELP)
            raise NetworkError(str(error.reason) if isinstance(error.reason, str) else type(error.reason).__name__)
        except ssl.SSLCertVerificationError:
            raise SystemExit(CERT_HELP)
        except (OSError, http.client.HTTPException) as error:
            raise NetworkError(type(error).__name__)

    def sign_in(self):
        # The subscription key is never sent here; the ID token lasts one hour and cannot be refreshed.
        form = urllib.parse.urlencode(dict(
            grant_type='password', username=self.username, password=self.password, response_type='id_token',
            scope=f'openid {CLIENT_ID} offline_access', client_id=CLIENT_ID)).encode()
        for attempt in range(3):
            self._pace()
            try:
                status, _, raw = self.send('POST', self.token_url,
                                           {'Content-Type': 'application/x-www-form-urlencoded'}, form, timeout=60)
                body = json.loads(raw.decode('utf-8', 'replace'))
                break
            except (NetworkError, ValueError) as error:
                if attempt == 2:
                    raise SystemExit(f"Sign-in failed: no usable answer from ERCOT's login service ({error}). "
                                     'Check the internet connection and try again.')
                time.sleep(self.retry_wait)
        token = (body.get('id_token') or body.get('access_token')) if isinstance(body, dict) else None
        if status != 200 or not token:
            reason = (body.get('error_description') or body.get('error')) if isinstance(body, dict) else None
            reason = str(reason or f'HTTP {status}').strip().splitlines()[0]
            raise SystemExit(f'Sign-in failed: {reason}\n'
                             'Check the email and password you use at apiexplorer.ercot.com.')
        self.token, self.token_time = token, time.monotonic()

    def headers(self, extra=None):
        return {**(extra or {}), 'Authorization': f'Bearer {self.token}', 'Ocp-Apim-Subscription-Key': self.key}

    def call(self, method, url, expect, params=None, payload=None, bad_tries=3, download_ids=None):
        """One API request; retries what can pass on a second try (400 now and then, 429, 5xx, timeouts).
        download_ids: a download of these documents. It is retried only when ERCOT surely sent no file
        (a refusal, 429, a web page); a reply that came, or may have come, is written to the ledger, and
        one that was cut off, failed on ERCOT's side or is not a zip raises ApiError(unclear=True)."""
        if not url.startswith('http'):
            url = f'{self.base_url}/{url}'
        if params:
            url += ('&' if '?' in url else '?') + urllib.parse.urlencode(params)
        data, extra = None, {}
        if payload is not None:
            data, extra = json.dumps(payload).encode(), {'Content-Type': 'application/json'}
        delay, tries, signed_again, last = self.retry_wait, dict(bad=0, other=0), False, ''
        while True:
            if self.token is None or time.monotonic() - self.token_time > 50 * 60:
                self.sign_in()
            self._pace()
            status, kind, body, why = None, '', b'', ''
            try:
                status, kind, body = self.send(method, url, self.headers(extra), data)
            except NetworkError as error:
                last = f'a network error ({error})'
                if download_ids:
                    self.ledger.add(download_ids, 'cut off')
                    raise ApiError(f'the download was cut off ({error})', None, '', unclear=True)
            if status == 200:
                if expect == 'zip' and body[:2] == b'PK':
                    if download_ids:
                        self.ledger.add(download_ids, 'received')
                    return body
                if expect == 'json' and body[:1] in (b'{', b'['):
                    try:
                        return json.loads(body.decode('utf-8'))
                    except ValueError:
                        pass
                last = 'a web page instead of data' if 'html' in kind.lower() or body[:1] == b'<' else \
                    'an unexpected reply'
                if download_ids and last == 'an unexpected reply':
                    self.ledger.add(download_ids, 'odd reply')
                    raise ApiError(f'ERCOT sent {last} ({len(body)} bytes)', 200, '', unclear=True)
            elif status is not None:
                why = reason_of(body, self.secrets())
                if status == 401:
                    if not signed_again:
                        self.token, signed_again = None, True
                        continue
                    raise SystemExit('ERCOT refused the request (401' + (f': {why}' if why else '') + '). Check '
                                     'that the key is the Primary key of the "Public API" subscription of the '
                                     'account you signed in with.')
                if status == 403:
                    raise SystemExit('ERCOT refused the request (403' + (f': {why}' if why else '') + '). It '
                                     'blocks access from outside the U.S.; run this on a U.S. network (not a VPN '
                                     'abroad), and check that the Public API subscription is active.')
                if status not in (400, 429) and status < 500:
                    raise ApiError(f'HTTP {status}' + (f' ({why})' if why else ''), status, why)
                last = f'HTTP {status}' + (f' ({why})' if why else '')
                if download_ids and status >= 500:
                    self.ledger.add(download_ids, f'HTTP {status}')
                    raise ApiError(f'ERCOT failed while sending the download ({last})', status, why, unclear=True)
            group = 'bad' if status == 400 else 'other'
            tries[group] += 1
            if tries[group] >= (bad_tries if group == 'bad' else 6):
                raise ApiError(f'{last} (gave up after {tries[group]} tries)', status, why)
            wait = max(delay, 3 * self.retry_wait) if status == 429 else delay   # at least 60 s by default
            print(f'  ERCOT sent {last}; waiting {wait:g} s and trying again', file=sys.stderr, flush=True)
            time.sleep(wait)
            delay = min(delay * 2, 300)

    def probe(self, path, params):
        """One GET request for the checks: (HTTP status, ERCOT's reason, JSON reply or None)."""
        url = f'{self.base_url}/{path}' + (f'?{urllib.parse.urlencode(params)}' if params else '')
        status, body = None, b''
        for attempt in range(3):
            if self.token is None or time.monotonic() - self.token_time > 50 * 60:
                self.sign_in()
            self._pace()
            try:
                status, _, body = self.send('GET', url, self.headers(), timeout=120)
            except NetworkError as error:
                return None, f'a network error ({error})', None
            if status == 401 and attempt == 0:
                self.token = None
                continue
            if status == 429 and attempt < 2:
                time.sleep(3 * self.retry_wait)
                continue
            break
        if status == 200 and body[:1] in (b'{', b'['):
            try:
                return status, '', json.loads(body.decode('utf-8'))
            except ValueError:
                pass
        why = reason_of(body, self.secrets()) if status != 200 else \
            ('a web page instead of data' if body[:1] == b'<' else 'an unexpected reply')
        return status, why, None

    def download_limit(self):
        """Files per bulk download for this report, from ERCOT's product description (1,000 if not given)."""
        try:
            limit = int(find_key(self.call('GET', REPORT, 'json', bad_tries=1), 'downloadLimit'))
            self.limit_known = limit > 0
            return limit if limit > 0 else 1000
        except (ApiError, TypeError, ValueError):
            return 1000

    def list_archive(self, windows):
        """Every archived document posted in the windows, asked for half a day at a time."""
        chunks = spans_of(windows, CHUNK)
        print(f"Asking ERCOT's archive which reports were posted around those times, half a day at a time "
              f'({len(chunks)} requests)...', flush=True)
        documents, form, checked, done, kept_to_times = {}, FORMS[0], False, 0, False
        while done < len(chunks):
            low, high = chunks[done]
            page, restart = 1, False
            while True:
                try:
                    body = self.call('GET', f'archive/{form[1]}', 'json', params=list_params(form, low, high, page),
                                     bad_tries=3 if checked else 1)
                except ApiError as error:
                    if checked or error.status != 400:
                        raise
                    form, checked = self.diagnose(error, low, high), True
                    if form is PAGED:
                        return self.list_pages(windows)
                    if form[4]:
                        chunks = chunks[:done] + spans_of(chunks[done:], form[4])
                        print(f'  That means {len(chunks) - done} requests, about '
                              f'{(len(chunks) - done) * self.min_interval / 60:.0f} minutes.', flush=True)
                        restart = True
                        break
                    continue
                checked = True
                items = body.get('archives') if isinstance(body, dict) else None
                items = items if isinstance(items, list) else []
                if not kept_to_times:
                    times = [t for t in (posted_time(item.get('postDatetime')) for item in items
                                         if isinstance(item, dict)) if t]
                    if times and not any(low - timedelta(days=1) <= t <= high + timedelta(days=1) for t in times):
                        print("  ERCOT's list did not keep to the times asked for (it listed documents posted "
                              f'{min(times):%b %d} to {max(times):%b %d}).', flush=True)
                        return self.list_pages(windows)
                    kept_to_times = bool(times)
                new = sum(add_document(documents, item) for item in items if isinstance(item, dict))
                pages = number(find_key(body.get('_meta') or {}, 'totalPages')) if isinstance(body, dict) else 0
                if new == 0 or page >= 100 or (form[3] and len(items) < form[3]) or (pages and page >= pages) \
                        or (not form[3] and not pages):
                    break
                page += 1
            if restart:
                continue
            done += 1
            if len(chunks) > 100 and done % 50 == 0:
                print(f'  listed {done} of {len(chunks)} time spans', flush=True)
        return list(documents.values())

    def list_pages(self, windows):
        """The archive list without times, read page by page; keeps what was posted in the windows."""
        earliest, latest = windows[0][0], windows[-1][1]
        print("Reading ERCOT's archive list without times instead, page by page...", flush=True)
        documents, seen, order, per_page = {}, set(), 0, 0
        for page in range(1, MAX_PAGES + 1):
            body = self.call('GET', f'archive/{REPORT}', 'json', params=dict(size=PAGED[3], page=page))
            items = body.get('archives') if isinstance(body, dict) else None
            items = [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []
            per_page = per_page or len(items)
            fresh = 0
            for item in items:
                key = doc_id_of(item) or json.dumps(item, sort_keys=True, default=str)
                if key in seen:
                    continue
                seen.add(key)
                fresh += 1
                when = posted_time(item.get('postDatetime'))
                if when is None or any(low <= when <= high for low, high in windows):
                    add_document(documents, item)
            times = [t for t in (posted_time(item.get('postDatetime')) for item in items) if t]
            if page % 25 == 0:
                newest = f', posted around {max(times):%b %d}' if times else ''
                print(f'  read {page} pages{newest}', flush=True)
            if not fresh or len(items) < per_page:
                break
            if not order and len(times) > 1 and times[0] != times[-1]:
                order = -1 if times[0] > times[-1] else 1
            if times and ((order <= 0 and max(times) < earliest) or (order > 0 and min(times) > latest)):
                break
        else:
            print(f'  Warning: stopped reading after {MAX_PAGES} pages.', file=sys.stderr)
        print(f'  read {page} pages', flush=True)
        return list(documents.values())

    def diagnose(self, error, low, high):
        """ERCOT refused the usual list request: print its reason and try other forms, each once."""
        print(f"  ERCOT refused the request for the archive list: {error.reason or 'HTTP 400, no reason given'}")
        print('  Trying other forms of the same request, once each. They only ask for the list; '
              'nothing is downloaded.', flush=True)
        working = None
        for number_, form in enumerate(FORMS, 1):
            stop = min(high, low + form[4]) if form[4] else high
            status, why, body = self.probe(f'archive/{form[1]}', list_params(form, low, stop, 1))
            items = body.get('archives') if isinstance(body, dict) else None
            if status == 200 and isinstance(items, list):
                print(f'   {number_}. {form[0]}: works ({len(items)} documents)', flush=True)
                working = working or form
            else:
                print(f'   {number_}. {form[0]}: HTTP {status}' + (f' ({why})' if why else ''), flush=True)
        def failed(status, why):
            return f'HTTP {status}' + (f' ({why})' if why else '')

        count = len(FORMS)
        status, why, body = self.probe(f'archive/{REPORT}', dict(size=PAGED[3], page=1))
        items = body.get('archives') if isinstance(body, dict) else None
        paged = status == 200 and isinstance(items, list) and len(items) > 0
        if paged:
            first = items[0] if isinstance(items[0], dict) else {}
            print(f"   {count + 1}. list without times: works ({len(items)} documents); first listed "
                  f"{first.get('friendlyName')} posted {first.get('postDatetime')}")
            print('      ' + scrub(json.dumps(body.get('_meta'), default=str)[:500], self.secrets()), flush=True)
        else:
            print(f'   {count + 1}. list without times: ' + failed(status, why or 'no documents'), flush=True)
        status, why, body = self.probe(f'archive/{REPORT}', {})
        items = body.get('archives') if isinstance(body, dict) else None
        print(f'   {count + 2}. nothing but the report name: '
              + (f'works ({len(items)} documents)' if isinstance(items, list) else failed(status, why)), flush=True)
        status, why, body = self.probe(f'bundle/{REPORT}', {})
        bundles = (body.get('bundles') or body.get('archives')) if isinstance(body, dict) else None
        if isinstance(bundles, list):
            names = '; '.join(f"{b.get('friendlyName')} posted {b.get('postDatetime')}"
                              for b in bundles[:3] if isinstance(b, dict))
            print(f'   {count + 3}. monthly bundles: works ({len(bundles)} listed)'
                  + (f': {scrub(names, self.secrets())}' if names else ''), flush=True)
        else:
            print(f'   {count + 3}. monthly bundles: ' + failed(status, why or 'none listed'), flush=True)
        status, why, body = self.probe(f'{REPORT}/spp_node_zone_hub', dict(
            deliveryDateFrom='2026-11-10', deliveryDateTo='2026-11-10', deliveryHourFrom=1, deliveryHourTo=1,
            deliveryIntervalFrom=1, deliveryIntervalTo=1, size=3))
        if isinstance(body, dict):
            print(f"   {count + 4}. price data for Nov 10, 12:00-12:15 AM: works "
                  f"({find_key(body.get('_meta') or {}, 'totalRecords')} rows)", flush=True)
        else:
            print(f'   {count + 4}. price data for Nov 10, 12:00-12:15 AM: ' + failed(status, why), flush=True)
        if working is None and paged:
            working = PAGED
        if working is None:
            raise SystemExit('Stopped: ERCOT accepted none of these list requests, so nothing was downloaded.\n'
                             + SEND_OUTPUT)
        print(f'  Going on with: {working[0]}.', flush=True)
        return working

    def bulk(self, documents, inbox):
        """One bulk download, first written to the inbox folder as it came. Returns ({docId: report zip},
        names of reply files that match no request (also written to the inbox), the written reply).
        A file is matched by a requested docId in its name, else by the 15-minute interval in its name
        or in the name of the CSV inside it; a bare CSV is put in a zip like the saved reports."""
        ids = [int(d['doc_id']) if d['doc_id'].isdigit() else d['doc_id'] for d in documents]
        asked = [d['doc_id'] for d in documents]
        try:
            body = self.call('POST', f'archive/{self.report_path}/download', 'zip', payload={'docIds': ids},
                             download_ids=asked)
        except ApiError as error:
            if error.status != 404 or self.report_path != REPORT:
                raise
            self.report_path = REPORT.upper()   # ERCOT's own examples write the report name in capitals
            body = self.call('POST', f'archive/{self.report_path}/download', 'zip', payload={'docIds': ids},
                             download_ids=asked)
        inbox.mkdir(parents=True, exist_ok=True)
        reply = inbox / f'reply_{datetime.now():%Y%m%d_%H%M%S}_{self.calls}.zip'
        reply.write_bytes(body)
        asked = set(asked)
        by_label = {}
        for d in documents:
            label = label_of(d['name']) or posted_label(d['posted'])
            if label:
                by_label.setdefault(label, d['doc_id'])
        received, unmatched = {}, []
        with zipfile.ZipFile(io.BytesIO(body)) as bundle:
            for member in bundle.namelist():
                if member.endswith('/'):
                    continue
                data = bundle.read(member)
                base = member.replace('\\', '/').rsplit('/', 1)[-1]
                if base.lower().endswith('.csv'):
                    data = as_report_zip(base, data)
                doc_id = next((n for n in re.findall(r'\d{6,}', base) if n in asked and n not in received), None)
                if doc_id is None:
                    label = label_of(csv_member(data) or '') or label_of(base)
                    doc_id = by_label.get(label) if label else None
                if doc_id is None or doc_id in received:
                    unmatched.append(member)
                    (inbox / 'unmatched').mkdir(exist_ok=True)
                    (inbox / 'unmatched' / f'{reply.stem}_{len(unmatched)}_{base}').write_bytes(data)
                    continue
                received[doc_id] = data
        return received, unmatched, reply

    def one(self, document):
        return self.call('GET', document['href'] or f'archive/{self.report_path}?download={document["doc_id"]}',
                         'zip', download_ids=[document['doc_id']])


def fetch(client, documents, failed, keep, inbox, careful=False):
    """Bulk-download the documents and keep each report as it arrives. A request ERCOT refused outright
    (it sent nothing) is halved; a document missing from a clean reply is fetched on its own. A download
    that may have delivered something is not repeated in the same run: the run stops.
    careful: the first small download; any surprise stops the run."""
    try:
        received, unmatched, reply = client.bulk(documents, inbox)
    except ApiError as error:
        if error.unclear:
            raise SystemExit(f'Stopped: {error}.\nReports saved so far are kept. Wait a few minutes and run the '
                             f'same command again; it never asks ERCOT for a report more than {MAX_REQUESTS} '
                             'times.\nIf it stops again, ' + SEND_OUTPUT[0].lower() + SEND_OUTPUT[1:])
        if careful:
            raise SystemExit(f'Stopped at the first small download: {error}.\nNothing else was downloaded. '
                             + SEND_OUTPUT)
        if len(documents) > 25:
            half = len(documents) // 2
            print(f'  ERCOT refused a bulk download of {len(documents)} ({error}); trying {half} at a time.',
                  file=sys.stderr, flush=True)
            fetch(client, documents[:half], failed, keep, inbox)
            fetch(client, documents[half:], failed, keep, inbox)
            return
        print(f'  ERCOT refused a bulk download ({error}); fetching {len(documents)} reports one by one.',
              file=sys.stderr, flush=True)
        received, unmatched, reply = {}, [], None
    except zipfile.BadZipFile as error:
        raise SystemExit(f"Stopped: ERCOT's reply is not a readable zip ({error}). It is kept in {inbox}.\n"
                         'Nothing was asked for again. ' + SEND_OUTPUT)
    if unmatched and not received:
        raise SystemExit("Stopped: ERCOT's reply holds files this script cannot match to the reports it "
                         'asked for: ' + ', '.join(unmatched[:5]) + (' ...' if len(unmatched) > 5 else '')
                         + f'\nThey are kept in {inbox}. It stopped so that no report is downloaded twice. '
                         + SEND_OUTPUT)
    if unmatched:
        print(f"  Note: {len(unmatched)} files in ERCOT's reply match no report asked for (kept in {inbox}): "
              + ', '.join(unmatched[:3]), file=sys.stderr, flush=True)
    for document in documents:
        if document['doc_id'] in received:
            keep(document, received[document['doc_id']])
    if reply is not None and not unmatched:
        reply.unlink()   # everything in it is saved
    for document in documents:
        doc_id = document['doc_id']
        if doc_id in received:
            continue
        if unmatched:
            failed.append(f"{doc_id} (not found in ERCOT's reply, which had files it could not match)")
        elif client.ledger.counts[doc_id] >= MAX_REQUESTS:
            failed.append(f'{doc_id} (already asked for {MAX_REQUESTS} times)')
        else:
            try:
                keep(document, client.one(document))
            except ApiError as error:
                failed.append(f'{doc_id} ({error})')


def saved_labels(folder):
    """Interval label -> document ID of every complete report already in the folder."""
    labels = {}
    if folder.is_dir():
        for path in folder.glob('*.zip'):
            label = label_of(csv_member(path.read_bytes()))
            if label:
                labels[label] = path.stem
    return labels


def posted_label(posted):
    """Estimate the interval of a report whose name has no date from when it was posted."""
    try:
        moment = datetime.strptime(posted[:16], '%Y-%m-%dT%H:%M') - timedelta(minutes=2)
    except ValueError:
        return None
    return label_for(moment - timedelta(minutes=moment.minute % 15))


def windows_for(spans):
    merged = []
    for start, stop in sorted((start - MARGIN_BEFORE, stop + MARGIN_AFTER) for start, stop in spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    return merged


def main():
    parser = argparse.ArgumentParser(
        description="Download the node price reports TexasGrid was missing from ERCOT's Public API archive.",
        epilog='Run with --dry-run first. Details are at the top of this file.')
    parser.add_argument('--dry-run', action='store_true', help='sign in and check what ERCOT has; download nothing')
    parser.add_argument('--save-to', metavar='FOLDER',
                        help=f'where to save the reports (default: {FOLDER_NAME} next to this script)')
    parser.add_argument('--from', dest='start', type=parse_time, metavar='TIME',
                        help='instead of the known gaps, fetch the data from this Central time (2026-12-15T18:00)')
    parser.add_argument('--to', dest='stop', type=parse_time, metavar='TIME', help='... to this Central time')
    parser.add_argument('--limit', type=int, help='download at most this many reports (for a first try)')
    parser.add_argument('--archive', help=argparse.SUPPRESS)   # the earlier name of --save-to
    parser.add_argument('--base-url', default=BASE_URL, help=argparse.SUPPRESS)
    parser.add_argument('--token-url', default=TOKEN_URL, help=argparse.SUPPRESS)
    parser.add_argument('--min-interval', type=float, default=3.0, help=argparse.SUPPRESS)
    parser.add_argument('--retry-wait', type=float, default=20.0, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if (args.start is None) != (args.stop is None):
        parser.error('give both --from and --to')
    if args.start is not None:
        if args.stop <= args.start or args.start.minute % 15 or args.stop.minute % 15:
            parser.error('--from and --to must be quarter hours, with --to after --from')
        spans = [(args.start, args.stop)]
    else:
        spans = [(parse_time(start), parse_time(stop)) for start, stop in GAPS]
    choice = args.save_to or args.archive
    folder = Path(choice).expanduser() if choice else Path(__file__).resolve().parent / FOLDER_NAME
    in_repo = folder.name == 'live' and folder.parent.name == 'raw'

    print(f'TexasGrid node report backfill ({VERSION})')
    have = saved_labels(folder)
    have_ids = set(have.values())
    targets = {}   # label -> span number
    for number_, (start, stop) in enumerate(spans):
        for end in ends(start, stop):
            targets[label_for(end)] = number_
    print(f'Saving to: {folder} ({len(have)} reports there now)')
    print(f'Looking for {len(targets)} reports (Central time):')
    for number_, (start, stop) in enumerate(spans):
        mine = [label for label, n in targets.items() if n == number_]
        print(f'  {start:%b %d %I:%M %p} to {stop:%b %d %I:%M %p}: {len(mine)} reports, '
              f'{sum(label in have for label in mine)} already saved')
    needed = [label for label in targets if label not in have]
    if not needed:
        print('All of them are already saved. Nothing to do.')
        return

    username = os.environ.get('ERCOT_API_USERNAME') or input('ERCOT API Explorer email: ').strip()
    password = os.environ.get('ERCOT_API_PASSWORD') or getpass.getpass('Password (not shown while you type): ')
    key = (os.environ.get('ERCOT_API_SUBSCRIPTION_KEY')
           or getpass.getpass('Primary key (not shown; paste with Cmd+V): ')).strip()
    if not (username and password and key):
        raise SystemExit('Email, password and key are all needed.')
    client = Client(username, password, key, args.base_url, args.token_url, args.min_interval, args.retry_wait)
    client.ledger = Ledger(folder)
    inbox = folder / INBOX_NAME
    client.sign_in()
    print('Signed in to ERCOT.', flush=True)

    listed = client.list_archive(windows_for(spans))
    csv_docs = [d for d in listed if 'xml' not in d['name'].lower()]
    print(f"ERCOT's archive lists {len(listed)} documents around those times "
          f'({len(listed) - len(csv_docs)} XML versions left out).')
    # One report per interval. ERCOT sometimes posts an interval again (a "retry" file); the latest wins,
    # as in the repo's export, where the highest document ID wins a repeated interval.
    latest, unnamed = {}, []
    for document in csv_docs:
        label = label_of(document['name'])
        if label is None:
            unnamed.append(document)
        elif label not in latest or (document['posted'], number(document['doc_id'])) > \
                (latest[label]['posted'], number(latest[label]['doc_id'])):
            latest[label] = document
    same = sum(have[label] == d['doc_id'] for label, d in latest.items() if label in have)
    if same:
        print(f"  ERCOT's document ID equals ours for {same} of the reports already saved.")
    wanted, guessed = [], set()
    for label in needed:
        document = latest.get(label)
        if document and document['doc_id'] not in have_ids:
            wanted.append(document)
    for document in unnamed:   # a report listed without its interval in the name: go by when it was posted
        label = posted_label(document['posted'])
        if label in targets and label not in have and label not in latest and label not in guessed \
                and document['doc_id'] not in have_ids:
            wanted.append(document)
            guessed.add(label)
    found = {label_of(d['name']) or posted_label(d['posted']) for d in wanted}
    for number_, (start, stop) in enumerate(spans):
        mine = [label for label in needed if targets[label] == number_]
        if mine:
            print(f'  {start:%b %d %I:%M %p} to {stop:%b %d %I:%M %p}: ERCOT has '
                  f'{sum(label in found for label in mine)} of the {len(mine)} reports still needed')
    absent = sorted((label for label in needed if label not in found), key=label_time)
    wanted.sort(key=lambda d: (d['posted'], d['doc_id']))
    held = [d for d in wanted if client.ledger.counts[d['doc_id']] >= MAX_REQUESTS]
    if held:
        wanted = [d for d in wanted if client.ledger.counts[d['doc_id']] < MAX_REQUESTS]
        print(f'  Held back: {len(held)} reports this script already asked ERCOT for {MAX_REQUESTS} times '
              f'(see {LEDGER_NAME}); they are not asked for again.')
    print(f'To download: {len(wanted)} reports.')
    if absent:
        print(f"  Not in ERCOT's archive: {len(absent)} reports, intervals starting {show(absent[0])} "
              f'to {show(absent[-1])}.')
    if args.limit is not None:
        wanted = wanted[:max(args.limit, 0)]
    if args.dry_run:
        limit = client.download_limit()
        print(f'Files per bulk download: {limit}'
              + ('' if client.limit_known else " (ERCOT's product description did not say; 1,000 will be used)"))
        print('Dry run: nothing downloaded.')
        if wanted and not absent:
            print('Everything needed is there. Run the same command without --dry-run to download it.')
        return
    if not wanted:
        print('Nothing to download.')
        return

    folder.mkdir(parents=True, exist_ok=True)
    batch = max(1, min(client.download_limit(), 1000))
    parts = [wanted[:FIRST_BATCH]] + [wanted[i:i + batch] for i in range(FIRST_BATCH, len(wanted), batch)]
    tally, broken, failed = dict(saved=0, skipped=0), [], []

    def keep(document, data):
        """Save one downloaded report at once; anything that is not a report goes to the inbox."""
        label = label_of(csv_member(data))
        if label is None:
            inbox.mkdir(parents=True, exist_ok=True)
            (inbox / f'{document["doc_id"]}.unexpected').write_bytes(data)
            broken.append(f'{document["doc_id"]} (not a complete report zip; kept in {INBOX_NAME})')
            return
        if label in have:
            tally['skipped'] += 1   # an interval already saved
            return
        temporary = folder / f'{document["doc_id"]}.zip.part'
        temporary.write_bytes(data)
        temporary.replace(folder / f'{document["doc_id"]}.zip')
        have[label] = document['doc_id']
        tally['saved'] += 1

    for number_, part in enumerate(parts):
        if not part:
            continue
        fetch(client, part, failed, keep, inbox, careful=number_ == 0)
        if number_ == 0:
            if tally['saved'] == 0:
                raise SystemExit('Stopped: the first small download gave no usable report. '
                                 + '; '.join((broken + failed)[:5]) + '\n' + SEND_OUTPUT)
            if len(parts) > 1:
                print(f'  First small download: {tally["saved"]} of {len(part)} reports saved. Now the rest.',
                      flush=True)
        print(f'  saved {tally["saved"]} so far', flush=True)
    saved = tally['saved']

    size = sum(path.stat().st_size for path in folder.glob('*.zip')) / 1e6
    print(f'Done: saved {saved} reports in {folder} ({size:.1f} MB in the folder). '
          f'{len(broken) + len(failed)} could not be downloaded. {client.calls} requests to ERCOT.')
    for item in (broken + failed)[:10]:
        print(f'  problem: {item}')
    if inbox.is_dir() and any(inbox.iterdir()):
        print(f"ERCOT's replies that had problems are kept in {inbox}.")
    left = sorted((label for label in targets if label not in have), key=label_time)
    if left:
        print(f'Still missing: {len(left)} reports, intervals starting {show(left[0])} to {show(left[-1])}. '
              'Running the same command again tries those once more.')
    else:
        print('Every report that was missing is now saved.')
    if in_repo:
        print('Next: python -m texasgrid.nodes   (adds them to data/processed/nodes)')
    else:
        print(f'Next: give the folder {folder.name} to whoever has the project data. They put the .zip files '
              'in data/raw/live and run: python -m texasgrid.nodes')
    if broken or failed:
        raise SystemExit(2)


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\nStopped. Reports saved so far are kept; run the same command again to continue.')
        raise SystemExit(130)
    except ApiError as error:
        raise SystemExit(f'Stopped: ERCOT kept failing ({error}).\n'
                         'Reports saved so far are kept. Wait a few minutes and run the same command again.\n'
                         'If it stops again, ' + SEND_OUTPUT[0].lower() + SEND_OUTPUT[1:])
