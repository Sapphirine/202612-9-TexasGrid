"""Prespecified descriptive comparisons, temporal risk forecasts, and lake benchmarks."""
import json
import platform
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, precision_recall_curve, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .common import PROCESSED, RESULTS, write_json

SEED = 6893
PRICE_FEATURES = ['price_lag2', 'price_max_lag2', 'price_lag3', 'price_lag24',
                  'price_mean6', 'price_std6', 'price_ramp', 'hour_sin', 'hour_cos',
                  'dow_sin', 'dow_cos', 'month']
CALENDAR_FEATURES = ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month']


def price_features(hourly):
    """Predict a target hour using prices ending at least one hour before its start."""
    frame = hourly.set_index('timestamp').sort_index().asfreq('h')
    features = pd.DataFrame(index=frame.index)
    price = np.arcsinh(frame.price_mean / 100)
    features['price_lag2'] = price.shift(2)
    features['price_max_lag2'] = np.arcsinh(frame.price_max / 100).shift(2)
    features['price_lag3'] = price.shift(3)
    features['price_lag24'] = price.shift(24)
    features['price_mean6'] = price.rolling(6).mean().shift(2)
    features['price_std6'] = price.rolling(6).std().shift(2)
    features['price_ramp'] = price.diff().shift(2)
    local = features.index.tz_convert('America/Chicago')
    features['hour_sin'] = np.sin(2*np.pi*local.hour/24)
    features['hour_cos'] = np.cos(2*np.pi*local.hour/24)
    features['dow_sin'] = np.sin(2*np.pi*local.dayofweek/7)
    features['dow_cos'] = np.cos(2*np.pi*local.dayofweek/7)
    features['month'] = local.month
    features['year'] = local.year
    features['date'] = local.date
    features['label'] = frame.price_max.ge(200).where(frame.price_max.notna())
    return features


def descriptions(study):
    rows = []
    for year, group in study.groupby('year'):
        rows.append(dict(year=int(year), hours=len(group), mean_price=float(group.price_mean.mean()),
            p99_price=float(group.price_max.quantile(.99)), max_price=float(group.price_max.max()),
            mean_demand_mw=float(group.demand_mw.mean()), mean_net_load_mw=float(group.net_load_mw.mean()),
            mean_temperature_c=float(group.temperature_c.mean()),
            **{f'spike_{threshold}_hours':int(group[f'spike_{threshold}'].sum()) for threshold in [200,500,1000]},
            **{f'spike_{threshold}_rate':float(group[f'spike_{threshold}'].mean()) for threshold in [200,500,1000]}))
    pd.DataFrame(rows).to_csv(RESULTS/'season_summary.csv', index=False)
    study.groupby(['year','hour']).agg(price_mean=('price_mean','mean'), net_load_mw=('net_load_mw','mean'),
        battery_net_mw=('battery_net_mw','mean'), solar_mw=('solar_mw','mean')).reset_index().to_csv(RESULTS/'hourly_profiles.csv',index=False)
    study.groupby(['year','month']).agg(spike_500_rate=('spike_500','mean'), mean_price=('price_mean','mean')).reset_index().to_csv(RESULTS/'monthly_summary.csv',index=False)


def strata_frame(study, quantiles=5, temperature_bin=5, hour_block=3):
    frame = study.copy()
    training = frame.loc[frame.year.le(2025), 'net_load_mw']
    boundaries = np.unique(np.quantile(training, np.linspace(0,1,quantiles+1)))
    boundaries[0] = -np.inf
    boundaries[-1] = np.inf
    load_bin = pd.cut(frame.net_load_mw, boundaries, labels=False, include_lowest=True).astype(str)
    temp_bin = np.floor(frame.temperature_c/temperature_bin).astype(int).astype(str)
    time_bin = (frame.hour//hour_block).astype(str)
    frame['stratum'] = load_bin+'|'+temp_bin+'|'+time_bin+'|'+frame.month.astype(str)
    return frame


def matched_estimate(reference, comparison, label, bootstrap=300):
    ref = reference.groupby('stratum')[label].agg(['mean','size'])
    comp = comparison.groupby('stratum')[label].agg(['mean','size'])
    common = ref.index.intersection(comp.index)
    weight = ref.loc[common,'size'] / ref.loc[common,'size'].sum()
    ref_rate = float(ref.loc[common,'mean'].dot(weight))
    comp_rate = float(comp.loc[common,'mean'].dot(weight))
    def balance(column):
        ref_mean = reference.groupby('stratum')[column].mean().reindex(common).dot(weight)
        comp_mean = comparison.groupby('stratum')[column].mean().reindex(common).dot(weight)
        scale = np.sqrt((reference[column].var()+comparison[column].var())/2)
        return float((comp_mean-ref_mean)/scale)
    estimates = []
    rng = np.random.default_rng(SEED)
    groups = [dict(tuple(data.groupby('date'))) for data in [reference, comparison]]
    for repeat in range(bootstrap):
        samples = []
        for daily in groups:
            keys = list(daily)
            samples.append(pd.concat([daily[keys[i]] for i in rng.integers(0,len(keys),len(keys))],ignore_index=True))
        a = samples[0].groupby('stratum')[label].mean().reindex(common)
        c = samples[1].groupby('stratum')[label].mean().reindex(common)
        valid = a.notna() & c.notna()
        weights = weight.loc[valid] / weight.loc[valid].sum()
        estimates.append(float((c.loc[valid]-a.loc[valid]).dot(weights)))
    ci = np.quantile(estimates,[.025,.975]).tolist() if estimates else [None,None]
    return dict(reference_rate=ref_rate, comparison_rate=comp_rate, difference=comp_rate-ref_rate,
        ci_low=ci[0], ci_high=ci[1], common_strata=len(common),
        reference_coverage=float(reference.stratum.isin(common).mean()),
        comparison_coverage=float(comparison.stratum.isin(common).mean()),
        net_load_smd=balance('net_load_mw'), temperature_smd=balance('temperature_c'))


def matching(study):
    frame = strata_frame(study)
    reference = frame.loc[frame.year.eq(2023)]
    rows = []
    for year in [2024,2025,2026]:
        comparison = frame.loc[frame.year.eq(year)]
        for threshold in [200,500,1000]:
            result = matched_estimate(reference,comparison,f'spike_{threshold}')
            rows.append(dict(year=year, threshold=threshold, **result))
    pd.DataFrame(rows).to_csv(RESULTS/'matched_comparisons.csv',index=False)
    sensitivity = []
    for bins,temperature,hours in [(5,2.5,3),(5,5,3),(5,10,3),(10,5,3),(5,5,1),(5,5,6)]:
        variant = strata_frame(study,bins,temperature,hours)
        result = matched_estimate(variant.loc[variant.year.eq(2023)],variant.loc[variant.year.eq(2026)],'spike_500',bootstrap=0)
        sensitivity.append(dict(net_load_bins=bins,temperature_bin_c=temperature,hour_block=hours,**result))
    pd.DataFrame(sensitivity).to_csv(RESULTS/'matching_sensitivity.csv',index=False)


def score(y, probabilities, threshold):
    predictions = probabilities >= threshold
    return dict(n=len(y), positives=int(np.sum(y)), prevalence=float(np.mean(y)),
        brier=float(brier_score_loss(y, probabilities)),
        log_loss=float(log_loss(y,probabilities,labels=[0,1])),
        average_precision=float(average_precision_score(y,probabilities)),
        roc_auc=float(roc_auc_score(y,probabilities)) if len(np.unique(y))==2 else None,
        precision=float(precision_score(y,predictions,zero_division=0)),
        recall=float(recall_score(y,predictions,zero_division=0)), alerts=int(predictions.sum()),
        alert_threshold=float(threshold))


def fit_risk_models():
    hourly = pd.read_parquet(PROCESSED/'price_hourly.parquet')
    features = price_features(hourly)
    frame = features.loc[features.month.between(7,10)].dropna(subset=PRICE_FEATURES+['label']).copy()
    frame.label = frame.label.astype(int)
    train = frame.loc[frame.year.isin([2023,2024])]
    validation = frame.loc[frame.year.eq(2025)]
    test = frame.loc[frame.year.eq(2026)]
    models = {
        'Logistic price + calendar':(make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=SEED)), PRICE_FEATURES),
        'Boosted price + calendar':(HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=7,min_samples_leaf=50,l2_regularization=5,learning_rate=.05,random_state=SEED),PRICE_FEATURES),
        'Boosted calendar only':(HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=7,min_samples_leaf=50,l2_regularization=5,learning_rate=.05,random_state=SEED),CALENDAR_FEATURES)}
    rate = float(train.label.mean())
    outputs = []
    predictions = test[['year','date','label']].copy()
    val_scores = {}
    chosen_thresholds = {}
    fitted = {}
    for name,(model,columns) in models.items():
        started = time.perf_counter()
        model.fit(train[columns],train.label)
        fit_seconds = time.perf_counter()-started
        val_probability = model.predict_proba(validation[columns])[:,1]
        precision,recall,thresholds = precision_recall_curve(validation.label,val_probability)
        f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
        chosen_threshold = float(thresholds[np.argmax(f1)])
        chosen_thresholds[name] = chosen_threshold
        val_scores[name] = float(brier_score_loss(validation.label,val_probability))
        for split,data in [('validation_2025',validation),('test_2026',test)]:
            probability = model.predict_proba(data[columns])[:,1]
            outputs.append(dict(model=name,split=split,fit_seconds=fit_seconds,**score(data.label,probability,chosen_threshold)))
            if split=='test_2026':predictions[name] = probability
        fitted[name] = (model,columns)
    for split,data in [('validation_2025',validation),('test_2026',test)]:
        outputs.append(dict(model='Training prevalence',split=split,fit_seconds=0,**score(data.label,np.full(len(data),rate),.5)))
    recent_rate = float(validation.label.mean())
    outputs.append(dict(model='2025 prevalence',split='test_2026',fit_seconds=0,
        **score(test.label,np.full(len(test),recent_rate),.5)))
    selected = min(val_scores,key=val_scores.get)
    model,columns = fitted[selected]
    joblib.dump(dict(model=model,columns=columns,name=selected,threshold=chosen_thresholds[selected]),RESULTS/'risk_model.joblib')
    predictions['Training prevalence'] = rate
    predictions['2025 prevalence'] = recent_rate
    predictions.to_parquet(RESULTS/'test_predictions.parquet')
    pd.DataFrame(outputs).to_csv(RESULTS/'forecast_metrics.csv',index=False)
    # A paired moving unit is one local calendar day. The bootstrap keeps all 24 hours together.
    loss_delta = (predictions[selected]-predictions.label)**2 - (rate-predictions.label)**2
    daily = loss_delta.groupby(predictions.date).mean().to_numpy()
    rng = np.random.default_rng(SEED)
    samples = rng.choice(daily,(1000,len(daily)),replace=True).mean(axis=1)
    recent_delta = (predictions[selected]-predictions.label)**2 - (recent_rate-predictions.label)**2
    recent_daily = recent_delta.groupby(predictions.date).mean().to_numpy()
    recent_samples = np.random.default_rng(SEED).choice(recent_daily,(1000,len(recent_daily)),replace=True).mean(axis=1)
    metadata = dict(target='Any HB_HUBAVG 15-minute price >= 200 USD/MWh in target hour',
        information_cutoff='For target hour t, prices end no later than t-1h. This one-hour publication buffer excludes same-hour values.',
        splits={'training':'July-October 2023 and 2024','validation':'July-October 2025','held_out_test':'July-October 2026'},
        selected_model=selected,selection='Lowest uncalibrated validation Brier score among three candidates; no test-set model selection',
        threshold_rule='Validation-only maximum F1', alert_threshold=chosen_thresholds[selected],
        train_n=len(train),validation_n=len(validation),test_n=len(test), train_prevalence=rate,
        test_brier_delta_vs_prevalence=float(loss_delta.mean()),
        test_brier_delta_95ci=np.quantile(samples,[.025,.975]).tolist(),
        test_brier_delta_vs_2025_prevalence=float(recent_delta.mean()),
        test_brier_delta_vs_2025_prevalence_95ci=np.quantile(recent_samples,[.025,.975]).tolist(),
        seed=SEED,features=columns,
        deployment_limit='Historical final/corrected SPPs can differ from first-published feeds. The live service archives observations separately and exposes timestamps.')
    write_json(RESULTS/'forecast_protocol.json',metadata)
    print('RISK_MODEL',selected,flush=True)


def benchmark():
    import duckdb
    paths = sorted(PROCESSED.glob('prices_*.parquet'))
    connection = duckdb.connect()
    connection.execute("SET memory_limit='1GB'")
    connection.execute('SET threads=4')
    sql = "SELECT settlement_point,point_type,count(*) AS n,avg(price) AS mean_price,max(price) AS max_price FROM read_parquet(?) GROUP BY 1,2 ORDER BY 1,2"
    timings = []
    expected = None
    for repeat in range(3):
        # Alternate order to reduce the bias from a shared operating-system cache.
        order = ['DuckDB','pandas'] if repeat%2==0 else ['pandas','DuckDB']
        for engine in order:
            started = time.perf_counter()
            if engine=='DuckDB':
                result = connection.execute(sql,[[str(p) for p in paths]]).df().set_index(['settlement_point','point_type'])
            else:
                data = pd.concat([pd.read_parquet(p,columns=['settlement_point','point_type','price']) for p in paths],ignore_index=True)
                result = data.groupby(['settlement_point','point_type']).price.agg(n='size',mean_price='mean',max_price='max').sort_index()
            elapsed = time.perf_counter()-started
            if expected is None:expected=result
            np.testing.assert_allclose(result.to_numpy(),expected.to_numpy(),rtol=1e-9,atol=1e-9)
            timings.append(dict(engine=engine,repeat=repeat+1,seconds=elapsed,rows=int(result.n.sum())))
    pd.DataFrame(timings).to_csv(RESULTS/'query_benchmark.csv',index=False)
    write_json(RESULTS/'runtime_environment.json',dict(platform=platform.platform(),python=platform.python_version(),
        duckdb_memory_limit='1GB',duckdb_threads=4,timing_scope='Read four Parquet partitions and compute count, mean and maximum by settlement point; 3 alternating-order runs on one laptop'))


def main():
    study = pd.read_parquet(PROCESSED/'study_hourly.parquet')
    descriptions(study)
    matching(study)
    fit_risk_models()
    benchmark()
    print('ANALYSIS_COMPLETE',flush=True)


if __name__=='__main__':
    main()
