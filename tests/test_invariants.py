"""Regression checks for time identity, forecast leakage, and physical dispatch."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from texasgrid.etl import normalize_prices
from texasgrid.analysis import price_features, PRICE_FEATURES
from texasgrid.markets import battery_dispatch, generalized_fevd
from texasgrid import stream


class Invariants(unittest.TestCase):
    def test_fall_back_retains_two_distinct_utc_hours(self):
        data = pd.DataFrame([
            ['11/05/2023',2,1,'N','HB_HUBAVG','AH',40],
            ['11/05/2023',2,1,'Y','HB_HUBAVG','AH',50]])
        result = normalize_prices(data)
        self.assertEqual(result.timestamp.iloc[1]-result.timestamp.iloc[0],pd.Timedelta(hours=1))
        self.assertEqual(result.timestamp.dt.hour.tolist(),[6,7])

    def test_price_type_is_preserved(self):
        data = pd.DataFrame([
            ['08/01/2026',1,1,'N','LZ_NORTH','LZ',40],
            ['08/01/2026',1,1,'N','LZ_NORTH','LZEW',41]])
        result = normalize_prices(data)
        self.assertEqual(result.point_type.tolist(),['LZ','LZEW'])

    def test_forecast_ignores_target_and_latest_unreleased_hour(self):
        stamps = pd.date_range('2026-08-01',periods=72,freq='h',tz='UTC')
        data = pd.DataFrame(dict(timestamp=stamps,price_mean=np.arange(72.),price_max=np.arange(72.)))
        original = price_features(data)
        changed = data.copy()
        changed.loc[changed.index>=49,['price_mean','price_max']] = 10000
        updated = price_features(changed)
        np.testing.assert_allclose(original.loc[stamps[50],PRICE_FEATURES].to_numpy(dtype=float),
                                   updated.loc[stamps[50],PRICE_FEATURES].to_numpy(dtype=float))

    def test_negative_prices_have_physical_operating_mode(self):
        result = battery_dispatch(np.full(8,-100.0),energy_mwh=2)
        self.assertTrue(result['milp_required'])
        self.assertGreaterEqual(result['profit'],0)
        self.assertLessEqual(result['charge_mwh']+result['discharge_mwh'],2+1e-6)

    def test_independent_processes_have_identity_connectedness(self):
        theta = generalized_fevd(np.array([np.eye(2)*.2]),np.eye(2))
        np.testing.assert_allclose(theta,np.eye(2),atol=1e-10)

    def test_identical_event_retry_has_no_second_write(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(stream,'STREAM_DB',Path(directory)/'test.sqlite'):
                data = pd.DataFrame(dict(timestamp=pd.to_datetime(['2026-08-01'],utc=True),
                    settlement_point=['HB_HUBAVG'],point_type=['AH'],price=[100.]))
                first=stream.consume(data,'test','event:1')
                second=stream.consume(data,'test','event:1')
                data.price=101
                revised=stream.consume(data,'test','event:2')
                self.assertEqual(first['new_or_revised_rows'],1)
                self.assertEqual(second['new_or_revised_rows'],0)
                self.assertEqual(revised['new_or_revised_rows'],1)


if __name__=='__main__':
    unittest.main()
