"""Repeat the numerical study in the project's isolated environment and compare outputs."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'tools'/'_qa'/'cleanroom'


def main():
    if not WORK.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unexpected verification path')
    (WORK/'data'/'raw').mkdir(parents=True,exist_ok=True)
    manifest=json.loads((ROOT/'data'/'source_manifest.json').read_text())
    shutil.copy2(ROOT/'data'/'source_manifest.json',WORK/'data'/'source_manifest.json')
    for source in manifest['sources']:
        original=ROOT/'data'/'raw'/source['filename']
        target=WORK/'data'/'raw'/source['filename']
        if not target.exists():os.link(original,target)
    environment=dict(os.environ,TEXASGRID_HOME=str(WORK),OMP_NUM_THREADS='4')
    for module in ['texasgrid.etl','texasgrid.analysis','texasgrid.markets']:
        subprocess.run([sys.executable,'-m',module],cwd=ROOT,env=environment,check=True)
    checked=[]
    for name in ['season_summary.csv','battery_capacity.csv','matched_comparisons.csv',
                 'matching_sensitivity.csv','forecast_metrics.csv','arbitrage_summary.csv','connectedness_summary.csv']:
        expected=pd.read_csv(ROOT/'results'/name)
        actual=pd.read_csv(WORK/'results'/name)
        if expected.shape!=actual.shape:raise AssertionError((name,expected.shape,actual.shape))
        columns=[c for c in expected.select_dtypes(include='number').columns if c not in ['fit_seconds']]
        np.testing.assert_allclose(expected[columns].to_numpy(),actual[columns].to_numpy(),rtol=1e-8,atol=1e-6,equal_nan=True)
        checked.append(dict(file=name,rows=len(actual)))
    expected=pd.read_parquet(ROOT/'results'/'test_predictions.parquet')
    actual=pd.read_parquet(WORK/'results'/'test_predictions.parquet')
    for column in ['Logistic price + calendar','Boosted price + calendar','Boosted calendar only']:
        np.testing.assert_allclose(expected[column],actual[column],rtol=1e-8,atol=1e-8)
    report=dict(environment='Project .venv, independently installed from requirements.txt',
        numerical_tables=checked,prediction_rows=len(actual),all_comparisons_passed=True,
        floating_tolerance={'tables_absolute':1e-6,'predictions_absolute':1e-8})
    (ROOT/'results'/'reproduction_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('REPRODUCTION_PASSED',json.dumps(report),flush=True)


if __name__=='__main__':main()
