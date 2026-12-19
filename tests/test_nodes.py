"""Checks for the node-price archive, the live state built on it, and the replay check."""
import contextlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import zlib
import pandas as pd
import requests
from fastapi import HTTPException
from texasgrid import app, nodes, stream

HEADER = 'DeliveryDate,DeliveryHour,DeliveryInterval,SettlementPointName,SettlementPointType,SettlementPointPrice,DSTFlag'


def report(directory,name,rows):
    """Write one archived report in the layout of ERCOT's 15-minute settlement-point file."""
    lines = [HEADER]+[','.join(str(value) for value in row)+',N' for row in rows]
    data = BytesIO()
    with zipfile.ZipFile(data,'w') as archive:
        archive.writestr(name+'.csv','\n'.join(lines)+'\n')
    (Path(directory)/(name+'.zip')).write_bytes(data.getvalue())


def interval_rows(date,hour,interval,hub,prices):
    rows = [[date,hour,interval,'HB_HUBAVG','AH',hub],[date,hour,interval,'LZ_NORTH','LZ',hub+1]]
    return rows+[[date,hour,interval,name,kind,price] for name,kind,price in prices]


class NodeArchive(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        self.archive,self.partitions = root/'live',root/'nodes'
        self.archive.mkdir()
        self.patches = [patch.object(nodes,'ARCHIVE',self.archive),patch.object(nodes,'NODES',self.partitions)]
        for item in self.patches:
            item.start()
        nodes._cache.clear()
        # Two nodes tie for the highest price; a third sits below the hub average.
        first = [('B_NODE','RN',900.0),('A_NODE','RN',900.0),('C_NODE','PUN',-20.0),('D_NODE','LCCRN',31.0)]
        report(self.archive,'1001',interval_rows('12/01/2026',13,1,30.0,first))
        report(self.archive,'1002',interval_rows('12/01/2026',13,2,32.0,[('A_NODE','RN',40.0),('B_NODE','RN',45.0)]))
        report(self.archive,'1003',interval_rows('12/03/2026',9,1,25.0,[('A_NODE','RN',150.0),('B_NODE','RN',26.0)]))

    def tearDown(self):
        for item in self.patches:
            item.stop()
        nodes._cache.clear()
        self.directory.cleanup()

    def test_export_is_repeatable_and_keeps_one_row_per_key(self):
        first = nodes.export_partitions()
        self.assertEqual((first['new_reports'],first['days'],first['rows'],first['unreadable']),(3,2,14,0))
        before = {path.name:path.read_bytes() for path in self.partitions.glob('*.parquet')}
        self.assertEqual(sorted(before),['nodes_2026-12-01.parquet','nodes_2026-12-03.parquet'])
        second = nodes.export_partitions()
        self.assertEqual((second['new_reports'],second['rows']),(0,14))
        self.assertEqual(before,{path.name:path.read_bytes() for path in self.partitions.glob('*.parquet')})
        # A later report that repeats an interval revises its price without adding a row.
        report(self.archive,'1004',interval_rows('12/01/2026',13,2,32.0,[('A_NODE','RN',41.0),('B_NODE','RN',45.0)]))
        third = nodes.export_partitions()
        self.assertEqual((third['new_reports'],third['rows']),(1,14))
        day = pd.read_parquet(self.partitions/'nodes_2026-12-01.parquet')
        self.assertFalse(day.duplicated(nodes.KEY).any())
        revised = day.loc[day.settlement_point.eq('A_NODE')&day.timestamp.eq(pd.Timestamp('2026-12-01 18:15',tz='UTC'))]
        self.assertEqual(revised.price.tolist(),[41.0])
        self.assertEqual(revised.source_id.tolist(),['mis:1004'])

    def test_highest_document_id_wins_in_any_export_order(self):
        # Within one run: 999 is older than 1000 although it sorts later as text.
        report(self.archive,'999',interval_rows('12/05/2026',10,1,20.0,[('A_NODE','RN',50.0)]))
        report(self.archive,'1000',interval_rows('12/05/2026',10,1,21.0,[('A_NODE','RN',51.0)]))
        nodes.export_partitions()
        day = pd.read_parquet(self.partitions/'nodes_2026-12-05.parquet')
        self.assertEqual(sorted(set(day.source_id)),['mis:1000'])
        # Across runs: an older report archived afterwards must not replace the revision.
        report(self.archive,'998',interval_rows('12/05/2026',10,1,19.0,[('A_NODE','RN',49.0)]))
        result = nodes.export_partitions()
        day = pd.read_parquet(self.partitions/'nodes_2026-12-05.parquet')
        self.assertEqual((result['new_reports'],len(day)),(1,3))
        self.assertEqual(day.loc[day.settlement_point.eq('A_NODE'),'price'].tolist(),[51.0])

    def test_evening_interval_is_stored_under_its_central_day(self):
        # Delivery hour 24 on December 1 starts at 23:00 Central, which is December 2 in UTC.
        report(self.archive,'1007',interval_rows('12/01/2026',24,1,40.0,[('A_NODE','RN',45.0),('B_NODE','RN',35.0)]))
        nodes.export_partitions()
        self.assertFalse((self.partitions/'nodes_2026-12-02.parquet').exists())
        result = nodes.interval('2026-12-02T05:00:00Z')
        self.assertEqual((result['hub'],result['node_points']),(40.0,2))
        # The share within USD 5 is the middle histogram bar: -5 is inside it and +5 is not.
        counts = {item['label']:item['count'] for item in result['histogram']}
        self.assertEqual((counts['-5 to 5'],counts['5 to 10'],result['within_5_of_hub']),(1,1,.5))

    def test_lost_partition_is_restored_without_touching_the_others(self):
        nodes.export_partitions()
        kept = (self.partitions/'nodes_2026-12-01.parquet').read_bytes()
        (self.partitions/'nodes_2026-12-03.parquet').unlink()
        restored = nodes.export_partitions()
        # Only the report of the lost day is parsed again.
        self.assertEqual((restored['new_reports'],restored['reports'],restored['days'],restored['rows']),(1,3,2,14))
        self.assertTrue((self.partitions/'nodes_2026-12-03.parquet').exists())
        self.assertEqual((self.partitions/'nodes_2026-12-01.parquet').read_bytes(),kept)
        # Without its archived report a lost day cannot come back. The other day must survive.
        (self.partitions/'nodes_2026-12-03.parquet').unlink()
        (self.archive/'1003.zip').unlink()
        partial = nodes.export_partitions()
        self.assertEqual((partial['new_reports'],partial['reports'],partial['days'],partial['rows']),(0,2,1,10))
        self.assertEqual((self.partitions/'nodes_2026-12-01.parquet').read_bytes(),kept)
        self.assertEqual(len(nodes.overview()['intervals']),2)
        # The lock is free again after an export.
        with nodes.export_lock(wait=0):
            pass

    def test_rebuild_needs_every_exported_report_but_not_the_manifest(self):
        nodes.export_partitions()
        files = lambda:{path.name:path.read_bytes() for path in nodes.partitions()}
        before = files()
        # A manifest that cannot be read, for example after a merge conflict, does not stop a rebuild.
        (self.partitions/'manifest.json').write_text('<<<<<<< HEAD\n',encoding='utf-8')
        rebuilt = nodes.export_partitions(rebuild=True)
        self.assertEqual((rebuilt['new_reports'],rebuilt['days'],rebuilt['rows']),(3,2,14))
        self.assertEqual(files(),before)
        # A rebuild that would drop prices is refused and changes nothing.
        (self.archive/'1002.zip').unlink()
        with self.assertRaises(nodes.ArchiveIncomplete):
            nodes.export_partitions(rebuild=True)
        self.assertEqual(files(),before)
        self.assertEqual(nodes.manifest()['rows'],14)
        # Once the partitions and the manifest are removed by hand, a rebuild uses the reports that are left.
        for path in self.partitions.iterdir():
            path.unlink()
        (self.archive/'1003.zip').unlink()
        fresh = nodes.export_partitions(rebuild=True)
        self.assertEqual((fresh['reports'],fresh['days'],fresh['rows']),(1,1,6))
        self.assertEqual([path.name for path in nodes.partitions()],['nodes_2026-12-01.parquet'])

    def test_rebuild_is_refused_when_an_exported_report_cannot_be_read(self):
        nodes.export_partitions()
        files = lambda:{path.name:path.read_bytes() for path in self.partitions.iterdir() if path.name!='export.lock'}
        before = files()
        # The zip file is still there, but only its first part: the day file now holds the only copy of its prices.
        cut = self.archive/'1002.zip'
        cut.write_bytes(cut.read_bytes()[:60])
        self.assertEqual(nodes.export_partitions()['new_reports'],0)
        with self.assertRaises(nodes.ArchiveIncomplete) as caught:
            nodes.export_partitions(rebuild=True)
        self.assertIn('1002',str(caught.exception))
        self.assertEqual(files(),before)
        # An unreadable manifest does not hide a missing report: the day files still name it.
        (self.partitions/'manifest.json').write_text('<<<<<<< HEAD\n',encoding='utf-8')
        cut.unlink()
        before = files()
        with self.assertRaises(nodes.ArchiveIncomplete):
            nodes.export_partitions(rebuild=True)
        self.assertEqual(files(),before)
        # Neither does a day file that cannot be read: the other day files are asked on their own.
        (self.partitions/'nodes_2026-12-03.parquet').write_bytes(b'damaged')
        with self.assertRaises(nodes.ArchiveIncomplete):
            nodes.export_partitions(rebuild=True)

    def test_counts_follow_the_day_files_when_the_manifest_is_gone(self):
        nodes.export_partitions()
        (self.partitions/'manifest.json').unlink()
        (self.archive/'1003.zip').unlink()
        result = nodes.export_partitions()
        self.assertEqual((result['new_reports'],result['reports'],result['days'],result['rows']),(0,3,2,14))
        self.assertEqual(nodes.manifest()['days'],{'2026-12-01':10,'2026-12-03':4})
        self.assertEqual(nodes.overview()['rows'],14)

    def test_repeated_export_leaves_the_manifest_untouched(self):
        nodes.export_partitions()
        before = (self.partitions/'manifest.json').read_bytes()
        self.assertEqual(nodes.export_partitions()['new_reports'],0)
        self.assertEqual((self.partitions/'manifest.json').read_bytes(),before)

    def test_export_waits_for_another_exporter(self):
        self.partitions.mkdir()
        with nodes.export_lock():
            # A second holder, like another program, is refused until the first one is done.
            with self.assertRaises(TimeoutError):
                with nodes.export_lock(wait=.3):
                    pass
            # The export takes the same lock.
            with patch.object(nodes,'LOCK_WAIT',.2),self.assertRaises(TimeoutError):
                nodes.export_partitions()
        self.assertEqual(nodes.export_partitions()['new_reports'],3)

    def test_api_answers_bad_and_unknown_intervals(self):
        nodes.export_partitions()
        self.assertEqual(app.node_interval('2026-12-01T18:00:00Z')['hub'],30.0)
        # An unencoded plus sign reaches the server as a space and must not select another interval.
        for text,status in [('yesterday',422),('2026-12-01T18:00:00 00:00',422),('2026-12-02T18:00:00Z',404)]:
            with self.assertRaises(HTTPException) as caught:
                app.node_interval(text)
            self.assertEqual(caught.exception.status_code,status)
        (self.partitions/'nodes_2026-12-01.parquet').write_bytes(b'damaged')
        with self.assertRaises(HTTPException) as caught:
            app.node_interval('2026-12-01T18:00:00Z')
        self.assertEqual(caught.exception.status_code,500)

    def test_damaged_report_is_reported_and_does_not_block_the_export(self):
        (self.archive/'1000.zip').write_bytes(b'not a zip file')
        first = nodes.export_partitions()
        self.assertEqual((first['new_reports'],first['rows'],first['unreadable']),(3,14,1))
        self.assertEqual(nodes.manifest()['unreadable'],{'1000':'BadZipFile'})
        # Once the file is replaced by a readable copy, the next run exports it.
        report(self.archive,'1000',interval_rows('12/01/2026',12,4,29.0,[('A_NODE','RN',33.0)]))
        second = nodes.export_partitions()
        self.assertEqual((second['new_reports'],second['rows'],second['unreadable']),(1,17,0))

    def test_damage_inside_a_zip_is_reported_like_any_unreadable_report(self):
        data = BytesIO()
        with zipfile.ZipFile(data,'w',zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('1000.csv',HEADER+'\n'+'12/01/2026,12,4,HB_HUBAVG,AH,29.0,N\n'*40)
        # The zip directory is intact and the compressed data is not. The zip reader reports some of
        # these damages as zlib.error, which is not a BadZipFile. Take the first changed byte that does.
        damaged = None
        for position in range(38,90):
            candidate = bytearray(data.getvalue())
            candidate[position] ^= 0xFF
            try:
                zipfile.ZipFile(BytesIO(bytes(candidate))).read('1000.csv')
            except zlib.error:
                damaged = bytes(candidate)
                break
            except zipfile.BadZipFile:
                pass
        self.assertIsNotNone(damaged)
        self.assertFalse(stream.intact_zip(damaged))
        self.assertTrue(stream.intact_zip(data.getvalue()))
        (self.archive/'1000.zip').write_bytes(damaged)
        first = nodes.export_partitions()
        self.assertEqual((first['new_reports'],first['rows'],first['unreadable']),(3,14,1))
        self.assertEqual(nodes.manifest()['unreadable'],{'1000':'BadZipFile'})

    def test_overview_compares_nodes_with_the_hub_average(self):
        nodes.export_partitions()
        result = nodes.overview()
        self.assertTrue(result['available'])
        self.assertEqual(result['rows'],14)
        self.assertEqual([item['intervals'] for item in result['windows']],[2,1])
        self.assertEqual(result['windows'][1]['start_index'],2)
        first = result['intervals'][0]
        # Load zones are not nodes, and a price tie is reported under the first name.
        self.assertEqual((first['hub'],first['node_max'],first['node_max_point'],first['at_or_above_100']),(30.0,900.0,'A_NODE',2))
        self.assertEqual((result['largest_gap_index'],result['most_nodes_index'],result['latest_index']),(0,0,2))
        self.assertEqual(result['node_points'],4)

    def test_interval_reports_gaps_from_the_hub(self):
        nodes.export_partitions()
        result = nodes.interval('2026-12-01T18:00:00+00:00')
        self.assertEqual((result['hub'],result['node_points'],result['node_max'],result['node_min']),(30.0,4,900.0,-20.0))
        self.assertEqual(result['at_or_above'],{'100':2,'200':2,'500':2})
        self.assertEqual([row['settlement_point'] for row in result['highest']],['A_NODE','B_NODE','D_NODE','C_NODE'])
        self.assertEqual(result['highest'][0]['gap'],870.0)
        self.assertEqual(result['lowest'][0]['settlement_point'],'C_NODE')
        self.assertEqual(sum(item['count'] for item in result['histogram']),4)
        counts = {item['label']:item['count'] for item in result['histogram']}
        self.assertEqual((counts['below -50'],counts['-5 to 5'],counts['500 or more']),(0,1,2))
        self.assertEqual(result['within_5_of_hub'],.25)
        with self.assertRaises(KeyError):
            nodes.interval('2026-12-02T18:00:00+00:00')
        with self.assertRaises(KeyError):
            nodes.interval('2026-12-01T20:00:00+00:00')
        # A plus sign that a URL turned into a space, and other spellings, are refused instead of guessed.
        for text in ('2026-12-01T18:00:00 00:00','12/01/2026 18:00','2026-12-01 18:00 CST','today'):
            with self.assertRaises(ValueError):
                nodes.interval(text)
        self.assertEqual(nodes.interval('2026-12-01T12:00:00-06:00')['timestamp'],'2026-12-01T18:00:00+00:00')

    def test_hub_series_and_empty_archive(self):
        self.assertFalse(nodes.overview()['available'])
        self.assertTrue(nodes.hub_series().empty)
        nodes.export_partitions()
        series = nodes.hub_series()
        self.assertEqual(series.price.tolist(),[30.0,32.0,25.0])
        self.assertTrue(series.timestamp.is_monotonic_increasing)

    def test_capture_downloads_only_reports_that_are_not_archived(self):
        listing = dict(ListDocsByRptTypeRes=dict(DocumentList=[
            dict(Document=dict(DocID='1003',FriendlyName='SPPHLZNP6905_csv',PublishDate='2026-12-03T08:17:01-06:00')),
            dict(Document=dict(DocID='1005',FriendlyName='SPPHLZNP6905_csv',PublishDate='2026-12-03T08:32:01-06:00')),
            dict(Document=dict(DocID='1006',FriendlyName='SPPHLZNP6905_xml',PublishDate='2026-12-03T08:32:02-06:00'))]))
        report(self.directory.name,'1005',interval_rows('12/03/2026',9,2,27.0,[('A_NODE','RN',60.0)]))
        requested = []

        def get(url,params,headers,timeout):
            requested.append(params)
            if 'reportTypeId' in params:
                return Response(listing)
            return Response(content=(Path(self.directory.name)/(params['doclookupId']+'.zip')).read_bytes())

        with patch.object(nodes.requests,'get',get),contextlib.redirect_stderr(StringIO()) as progress:
            result = nodes.capture(pause=0)
        self.assertIn('Report 1 of 1',progress.getvalue())
        self.assertEqual(requested,[{'reportTypeId':12301},{'doclookupId':'1005'}])
        self.assertEqual((result['listed'],result['downloaded'],result['failed'],result['reports'],result['rows']),(2,1,0,4,17))
        self.assertTrue((self.archive/'1005.zip').exists())

    def listing(self,*names):
        return dict(ListDocsByRptTypeRes=dict(DocumentList=[dict(Document=dict(DocID=name,FriendlyName='SPPHLZNP6905_csv',
            PublishDate=f'2026-12-03T10:{index:02d}:01-06:00')) for index,name in enumerate(names)]))

    def test_capture_stores_only_complete_downloads_and_asks_again(self):
        report(self.directory.name,'1005',interval_rows('12/03/2026',9,2,27.0,[('A_NODE','RN',60.0)]))
        report(self.directory.name,'1006',interval_rows('12/03/2026',9,3,28.0,[('A_NODE','RN',61.0)]))
        complete = {name:(Path(self.directory.name)/(name+'.zip')).read_bytes() for name in ('1005','1006')}
        # A stored copy that is not a complete zip file is downloaded again.
        (self.archive/'1006.zip').write_bytes(b'PK stored but damaged')
        cut,requested = {'1005'},[]

        def get(url,params,headers,timeout):
            if 'reportTypeId' in params:
                return Response(self.listing('1005','1006'))
            name = params['doclookupId']
            requested.append(name)
            return Response(content=complete[name][:len(complete[name])//2] if name in cut else complete[name])

        with patch.object(nodes.requests,'get',get),contextlib.redirect_stderr(StringIO()) as progress:
            first = nodes.capture(pause=0)
            stored = sorted(path.name for path in self.archive.glob('100[56]*'))
            cut.clear()
            second = nodes.capture(pause=0)
        # The cut download is not stored under the report's name, counts as failed and is asked for again.
        self.assertEqual((first['downloaded'],first['failed'],first['reports'],first['unreadable']),(1,1,4,0))
        self.assertEqual(stored,['1006.zip'])
        self.assertIn('CAPTURE_ERROR 1005 ValueError',progress.getvalue())
        self.assertEqual(requested,['1005','1006','1005'])
        self.assertEqual((second['downloaded'],second['failed'],second['reports'],second['rows']),(1,0,5,20))
        self.assertEqual((self.archive/'1006.zip').read_bytes(),complete['1006'])

    def test_capture_stops_when_downloads_keep_failing(self):
        requested = []

        def get(url,params,headers,timeout):
            if 'reportTypeId' in params:
                return Response(self.listing('1011','1012','1013','1014','1015'))
            requested.append(params['doclookupId'])
            raise requests.ConnectionError('offline')

        with patch.object(nodes.requests,'get',get),contextlib.redirect_stderr(StringIO()) as progress:
            result = nodes.capture(pause=0,attempts=1)
        self.assertEqual(requested,['1011','1012','1013'])
        # The two reports that were not tried are still listed and not stored, so they count as failed.
        self.assertEqual((result['downloaded'],result['failed'],result['reports']),(0,5,3))
        self.assertIn('Stopped after 3 failed downloads in a row',progress.getvalue())
        # A list that cannot be read stops the capture before anything is downloaded.
        for reply,text in [(requests.ConnectionError('offline'),'could not be reached'),(Response(dict(error='busy')),'unexpected reply')]:
            with patch.object(nodes.requests,'get',side_effect=[reply]),self.assertRaises(nodes.ListingFailed) as caught:
                nodes.capture(pause=0,attempts=1)
            self.assertIn(text,str(caught.exception))

    def test_capture_command_reports_failures_through_its_exit_code(self):
        summary = dict(listed=5,downloaded=3,failed=2,new_reports=3,reports=6,days=2,rows=30,unreadable=1)

        def run(arguments,**replaced):
            with patch('sys.argv',['nodes']+arguments),patch.multiple(nodes,**replaced),\
                    contextlib.redirect_stdout(StringIO()) as output,contextlib.redirect_stderr(StringIO()) as messages:
                try:
                    nodes.main()
                    code = 0
                except SystemExit as stop:
                    code = stop.code
            return code,output.getvalue(),messages.getvalue()

        code,output,messages = run(['--capture'],capture=lambda:summary)
        self.assertEqual((code,json.loads(output)),(2,summary))
        self.assertIn('Not downloaded: 2 reports. Run the capture again.',messages)
        self.assertIn('1 report in the archive cannot be read',messages)
        code,output,messages = run(['--capture'],capture=lambda:dict(summary,failed=0,unreadable=0))
        self.assertEqual(code,0)
        self.assertIn('Done. Every listed report is in the archive.',messages)

        def no_list():
            raise nodes.ListingFailed('ERCOT could not be reached')

        def refuse(rebuild):
            raise nodes.ArchiveIncomplete('2 exported reports are missing')

        self.assertIn('nothing was downloaded',run(['--capture'],capture=no_list)[0])
        self.assertTrue(run(['--rebuild'],export_partitions=refuse)[0].startswith('Nothing was changed. 2 exported'))

    def test_live_state_reads_the_archive(self):
        nodes.export_partitions()
        with patch.object(stream,'STREAM_DB',Path(self.directory.name)/'stream.sqlite'):
            state = stream.latest_live()
        self.assertTrue(state['available'])
        self.assertEqual((state['latest_price'],state['observed_intervals'],len(state['recent'])),(25.0,3,1))
        self.assertEqual(state['latest_interval_start_utc'],'2026-12-03T14:00:00+00:00')
        self.assertEqual((state['latest_node']['node_max_point'],state['latest_node']['node_max']),('A_NODE',150.0))

    def test_live_state_merges_the_store_with_the_archive(self):
        nodes.export_partitions()
        stamps = pd.to_datetime(['2026-12-01 17:45','2026-12-03 14:00','2026-12-03 14:15'],utc=True)
        stored = pd.DataFrame(dict(timestamp=stamps,settlement_point='HB_HUBAVG',point_type='AH',price=[28.0,99.0,26.5]))
        with patch.object(stream,'STREAM_DB',Path(self.directory.name)/'stream.sqlite'):
            stream.consume(stored,'live','mis:store')
            state = stream.latest_live()
            # An unreadable archive leaves the stored rows in charge instead of failing the request.
            with patch.object(nodes,'hub_series',side_effect=OSError('unreadable')),contextlib.redirect_stdout(StringIO()):
                fallback = stream.latest_live()
            # The same holds when only the interval summary of the archive fails.
            with patch.object(nodes,'overview',side_effect=ValueError('manifest')),contextlib.redirect_stdout(StringIO()):
                partial = stream.latest_live()
        # Five distinct intervals. At 14:00 the archive price 25.0 replaces the stored 99.0.
        self.assertEqual((state['observed_intervals'],state['latest_price']),(5,26.5))
        self.assertEqual(state['latest_interval_start_utc'],'2026-12-03T14:15:00+00:00')
        self.assertEqual([item['price'] for item in state['recent']],[25.0,26.5])
        # The newest interval exists only in the store, so no node summary is attached to it.
        self.assertIsNone(state['latest_node'])
        self.assertEqual((fallback['observed_intervals'],fallback['latest_price'],fallback['latest_node']),(3,26.5,None))
        # The fallback is reported, not hidden.
        self.assertIsNone(state['archive_error'])
        self.assertTrue(fallback['archive_error'].startswith('OSError'))
        self.assertEqual((partial['observed_intervals'],partial['latest_price'],partial['latest_node']),(5,26.5,None))
        self.assertTrue(partial['archive_error'].startswith('ValueError'))


class Response:
    def __init__(self,payload=None,content=b''):
        self.payload,self.content = payload,content
    def raise_for_status(self):
        pass
    def json(self):
        return self.payload


class LivePoll(unittest.TestCase):
    def test_poll_reports_a_failed_export_and_skips_a_damaged_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root/'live'
            archive.mkdir()
            report(root,'2001',interval_rows('12/03/2026',9,1,25.0,[('A_NODE','RN',150.0)]))
            good = (root/'2001.zip').read_bytes()
            listing = dict(ListDocsByRptTypeRes=dict(DocumentList=[
                dict(Document=dict(DocID='2001',FriendlyName='SPPHLZNP6905_csv',PublishDate='2026-12-03T09:17:01-06:00')),
                dict(Document=dict(DocID='2002',FriendlyName='SPPHLZNP6905_csv',PublishDate='2026-12-03T09:32:01-06:00'))]))

            def get(url,params,headers,timeout):
                if 'reportTypeId' in params:
                    return Response(listing)
                return Response(content=good if params['doclookupId']=='2001' else b'PK but not a zip file')

            with patch.object(stream,'STREAM_DB',root/'stream.sqlite'),patch.object(stream,'ARCHIVE',archive),\
                    patch.object(stream,'RESULTS',root),patch.object(stream.requests,'get',get),\
                    patch.object(stream.time,'sleep',lambda seconds:None),\
                    patch.object(nodes,'export_partitions',side_effect=PermissionError('in use')):
                snapshot = stream.poll_once(4)
            self.assertEqual([item.get('error') for item in snapshot['reports']],[None,'BadZipFile'])
            self.assertEqual([item['new_or_revised_rows'] for item in snapshot['reports']],[3,0])
            # The readable report is kept. The damaged download is not stored, so the next poll asks for it again.
            self.assertEqual(sorted(path.name for path in archive.iterdir()),['2001.zip'])
            # The prices are stored, so the failed export is recorded without failing the fetch.
            self.assertEqual(snapshot['node_archive'],dict(error='PermissionError',detail='in use'))
            self.assertTrue((root/'latest_live_fetch.json').exists())

    def test_poll_never_removes_a_stored_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root/'live'
            archive.mkdir()
            # A complete report that the parser refuses: one node has no price.
            report(archive,'2003',[['12/03/2026',9,1,'HB_HUBAVG','AH',25.0],['12/03/2026',9,1,'A_NODE','RN','']])
            # A stored copy that is not a complete zip file.
            (archive/'2004.zip').write_bytes(b'PK stored but damaged')
            report(root,'2004',interval_rows('12/03/2026',9,2,26.0,[('A_NODE','RN',151.0)]))
            before = {path.name:path.read_bytes() for path in archive.iterdir()}
            listing = dict(ListDocsByRptTypeRes=dict(DocumentList=[
                dict(Document=dict(DocID='2003',FriendlyName='SPPHLZNP6905_csv',PublishDate='2026-12-03T09:17:01-06:00')),
                dict(Document=dict(DocID='2004',FriendlyName='SPPHLZNP6905_csv',PublishDate='2026-12-03T09:32:01-06:00'))]))
            replies,requested = [b'PK still damaged',(root/'2004.zip').read_bytes()],[]

            def get(url,params,headers,timeout):
                if 'reportTypeId' in params:
                    return Response(listing)
                requested.append(params['doclookupId'])
                return Response(content=replies.pop(0))

            with patch.object(stream,'STREAM_DB',root/'stream.sqlite'),patch.object(stream,'ARCHIVE',archive),\
                    patch.object(stream,'RESULTS',root),patch.object(stream.requests,'get',get),\
                    patch.object(stream.time,'sleep',lambda seconds:None),\
                    patch.object(nodes,'export_partitions',return_value=dict(new_reports=0)):
                first = stream.poll_once(4)
                kept = {path.name:path.read_bytes() for path in archive.iterdir()}
                second = stream.poll_once(4)
            self.assertEqual([item.get('error') for item in first['reports']],['ValueError','BadZipFile'])
            self.assertEqual(kept,before)
            # Only the damaged copy is asked for again, and a complete download replaces it.
            self.assertEqual(requested,['2004','2004'])
            self.assertEqual([item.get('error') for item in second['reports']],['ValueError',None])
            self.assertEqual((archive/'2004.zip').read_bytes(),(root/'2004.zip').read_bytes())
            self.assertEqual((archive/'2003.zip').read_bytes(),before['2003.zip'])

    def test_watch_survives_an_unexpected_reply(self):
        calls = []

        def poll(count):
            calls.append(count)
            raise KeyError('ListDocsByRptTypeRes') if len(calls)==1 else KeyboardInterrupt

        with patch.object(stream,'poll_once',poll),patch.object(stream.time,'sleep',lambda seconds:None),\
                patch('sys.argv',['stream','--watch']),contextlib.redirect_stdout(StringIO()),\
                self.assertRaises(KeyboardInterrupt):
            stream.main()
        self.assertEqual(len(calls),2)

    def test_refresh_names_the_side_that_failed(self):
        cases = [(requests.ConnectionError('offline'),502,'could not be reached'),(KeyError('DocumentList'),502,'unexpected reply'),
                 (TypeError('null list'),502,'unexpected reply'),(PermissionError('in use'),500,'could not be stored')]
        for error,status,text in cases:
            with patch.object(app,'poll_once',side_effect=error),self.assertRaises(HTTPException) as caught:
                app.refresh()
            self.assertEqual(caught.exception.status_code,status)
            self.assertIn(text,caught.exception.detail)
        # Every failure released the lock, so the next refresh is not answered with "already running".
        self.assertFalse(app.refresh_lock.locked())


class ReplayCheck(unittest.TestCase):
    def test_replay_check_starts_from_an_empty_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stamps = pd.date_range('2026-08-01 05:00',periods=4,freq='15min',tz='UTC')
            pd.DataFrame(dict(timestamp=stamps,settlement_point='HB_HUBAVG',point_type='AH',
                price=[10.,20.,30.,40.])).to_parquet(root/'prices_2026.parquet',index=False)
            other = pd.DataFrame(dict(timestamp=stamps[:1],settlement_point='HB_HUBAVG',point_type='AH',price=[55.]))
            with patch.object(stream,'STREAM_DB',root/'stream.sqlite'),patch.object(stream,'PROCESSED',root):
                stream.consume(other,'live','mis:1')
                stream.consume(other,'replay:2026-08-02','historical:2026-08-02')
                first = stream.replay_date('2026-08-01')
                second = stream.replay_date('2026-08-01')
                connection = stream.connect()
                modes = dict(connection.execute('SELECT mode,count(*) FROM observations GROUP BY mode').fetchall())
                connection.close()
            # Only the replay copy of that date is cleared; live rows and other dates stay.
            self.assertEqual(modes,{'live':1,'replay:2026-08-01':4,'replay:2026-08-02':1})
            self.assertEqual((first['cleared_rows'],second['cleared_rows']),(0,4))
            for result in (first,second):
                self.assertEqual(result['first_ingestion']['new_or_revised_rows'],4)
                self.assertEqual(result['retry']['new_or_revised_rows'],0)


class Page(unittest.TestCase):
    def test_browser_must_ask_for_the_page_on_every_visit(self):
        # A browser that reuses its stored copy would keep showing a page file that was replaced.
        self.assertEqual(app.home().headers['cache-control'],'no-cache')


if __name__=='__main__':
    unittest.main()
