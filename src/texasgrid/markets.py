"""Constrained storage dispatch and generalized forecast-error connectedness."""
import time
import numpy as np
import pandas as pd
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix, hstack, vstack, csr_matrix
from statsmodels.tsa.api import VAR
from .common import PROCESSED, RESULTS, write_json


def battery_dispatch(prices, energy_mwh=2.0, round_trip_efficiency=.85, wear_usd_mwh=0):
    """A 1-MW price taker starts and ends empty. MILP enforces operating mode when needed."""
    prices = np.asarray(prices,dtype=float)
    n = len(prices)
    dt = .25
    eta = np.sqrt(round_trip_efficiency)
    # Variables are charging MW, discharging MW, and n+1 state-of-charge values.
    objective = np.r_[prices*dt,(-prices+wear_usd_mwh)*dt,np.zeros(n+1)]
    equality = lil_matrix((n,3*n+1))
    for i in range(n):
        equality[i,i] = -eta*dt
        equality[i,n+i] = dt/eta
        equality[i,2*n+i] = -1
        equality[i,2*n+i+1] = 1
    equality = equality.tocsr()
    lower = np.zeros(3*n+1)
    upper = np.r_[np.ones(2*n),np.full(n+1,energy_mwh)]
    upper[2*n] = upper[-1] = 0
    bounds = list(zip(lower,upper))
    result = linprog(objective,A_eq=equality,b_eq=np.zeros(n),bounds=bounds,method='highs')
    if not result.success:
        raise RuntimeError(result.message)
    used_milp = bool(np.any(np.minimum(result.x[:n],result.x[n:2*n])>1e-7))
    gap = 0.0
    if used_milp:
        mode = lil_matrix((2*n,4*n+1))
        for i in range(n):
            mode[i,i] = 1
            mode[i,3*n+1+i] = -1
            mode[n+i,n+i] = 1
            mode[n+i,3*n+1+i] = 1
        constraints = [LinearConstraint(hstack([equality,csr_matrix((n,n))]),0,0),
                       LinearConstraint(mode.tocsr(),-np.inf,np.r_[np.zeros(n),np.ones(n)])]
        result = milp(np.r_[objective,np.zeros(n)],integrality=np.r_[np.zeros(3*n+1),np.ones(n)],
            bounds=Bounds(np.r_[lower,np.zeros(n)],np.r_[upper,np.ones(n)]),constraints=constraints,
            options={'time_limit':15,'mip_rel_gap':1e-7})
        if not result.success:
            raise RuntimeError('Storage MILP did not reach its required tolerance: '+result.message)
        gap = float(result.mip_gap)
    charge = result.x[:n]
    discharge = result.x[n:2*n]
    state = result.x[2*n:3*n+1]
    if np.max(np.minimum(charge,discharge))>1e-6:
        raise AssertionError('Simultaneous charge/discharge')
    np.testing.assert_allclose(np.diff(state),eta*dt*charge-dt*discharge/eta,atol=1e-6)
    return dict(profit=float(-result.fun),charge_mwh=float(charge.sum()*dt),
                discharge_mwh=float(discharge.sum()*dt),milp_required=used_milp,mip_gap=gap)


def fixed_clock_dispatch(prices,hours,energy_mwh=2,round_trip_efficiency=.85):
    eta = np.sqrt(round_trip_efficiency)
    state = 0.0
    revenue = 0.0
    for price,hour in zip(prices,hours):
        if 11<=hour<15:
            charge = min(1,(energy_mwh-state)/(.25*eta))
            state += charge*.25*eta
            revenue -= charge*.25*price
        if 18<=hour<22:
            discharge = min(1,state*eta/.25)
            state -= discharge*.25/eta
            revenue += discharge*.25*price
    if abs(state)>1e-6:
        raise AssertionError('Fixed-clock policy did not end empty')
    return revenue


def arbitrage():
    rows = []
    started = time.perf_counter()
    for year in [2023,2024,2025,2026]:
        frame = pd.read_parquet(PROCESSED/f'prices_{year}.parquet')
        frame = frame.loc[frame.settlement_point.isin(['HB_HUBAVG','HB_HOUSTON','HB_WEST'])].copy()
        local = frame.timestamp.dt.tz_convert('America/Chicago')
        frame['date'] = local.dt.date
        frame['hour'] = local.dt.hour
        frame = frame.loc[local.dt.month.between(7,10)]
        for (hub,date),group in frame.groupby(['settlement_point','date']):
            group = group.sort_values('timestamp')
            if len(group)!=96:
                raise ValueError('Storage day must contain 96 settlement intervals')
            capacities = [2,4] if hub=='HB_HUBAVG' else [2]
            for capacity in capacities:
                optimum = battery_dispatch(group.price.to_numpy(),energy_mwh=capacity)
                rule = fixed_clock_dispatch(group.price.to_numpy(),group.hour.to_numpy(),energy_mwh=capacity)
                if optimum['profit']<rule-1e-5:
                    raise AssertionError('Oracle profit below feasible fixed-clock policy')
                rows.append(dict(year=year,hub=hub,date=str(date),energy_mwh=capacity,
                                 oracle_usd=optimum['profit'],fixed_clock_usd=float(rule),
                                 charge_mwh=optimum['charge_mwh'],discharge_mwh=optimum['discharge_mwh'],
                                 milp_required=optimum['milp_required'],mip_gap=optimum['mip_gap']))
        print('STORAGE_YEAR',year,flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS/'arbitrage_daily.csv',index=False)
    result.groupby(['year','hub','energy_mwh']).agg(days=('date','size'),
        oracle_usd_per_mw_day=('oracle_usd','mean'),fixed_clock_usd_per_mw_day=('fixed_clock_usd','mean'),
        oracle_total_usd=('oracle_usd','sum'),fixed_clock_total_usd=('fixed_clock_usd','sum'),
        milp_days=('milp_required','sum')).reset_index().to_csv(RESULTS/'arbitrage_summary.csv',index=False)
    write_json(RESULTS/'storage_assumptions.json',dict(power_mw=1,energy_mwh=[2,4],round_trip_efficiency=.85,
        interval_hours=.25,initial_soc_mwh=0,terminal_soc_mwh=0,wear_usd_mwh=0,
        objective='Energy-only settlement revenue after charging costs and efficiency losses',
        oracle='Perfect foresight for one local calendar day, solved with HiGHS LP and exact operating-mode MILP when the relaxation cycles',
        feasible_policy='Charge at 11:00-15:00 local and discharge at 18:00-22:00, respecting energy and power constraints',
        costs_excluded=['capital','fixed O&M','battery degradation','ancillary-service payments','network charges','market impact'],
        days_solved=len(result),milp_days=int(result.milp_required.sum()),max_mip_gap=float(result.mip_gap.max()),
        wall_seconds=round(time.perf_counter()-started,3)))


def generalized_fevd(coefficients,covariance,horizon=24):
    """Rows receive shocks from columns, with generalized rather than Cholesky shocks."""
    n = covariance.shape[0]
    p = len(coefficients)
    impulse = [np.eye(n)]
    for h in range(1,horizon):
        impulse.append(sum((coefficients[lag-1]@impulse[h-lag] for lag in range(1,min(h,p)+1)),np.zeros((n,n))))
    numerator = np.zeros((n,n))
    denominator = np.zeros(n)
    for matrix in impulse:
        product = matrix@covariance
        numerator += product**2/np.diag(covariance)[None,:]
        denominator += np.diag(product@matrix.T)
    theta = numerator/denominator[:,None]
    return theta/theta.sum(axis=1,keepdims=True)


def networks():
    import duckdb
    connection = duckdb.connect()
    connection.execute("SET TimeZone='UTC'")
    rows = connection.execute("""SELECT date_trunc('hour',CAST(timestamp AS TIMESTAMPTZ)) AS timestamp,
        settlement_point,avg(price) AS price FROM read_parquet(?)
        WHERE point_type IN ('SH','AH','HU','LZ') GROUP BY 1,2 ORDER BY 1,2""",
        [str(PROCESSED/'prices_*.parquet')]).df()
    rows.timestamp = pd.to_datetime(rows.timestamp,utc=True)
    panel = rows.pivot(index='timestamp',columns='settlement_point',values='price')
    local = panel.index.tz_convert('America/Chicago')
    panel = panel.loc[local.month.isin([7,8,9,10])]
    summaries = []
    graph = {}
    for year in [2023,2024,2025,2026]:
        season = panel.loc[panel.index.tz_convert('America/Chicago').year==year]
        if season.isna().any().any():
            raise ValueError('Incomplete network input panel')
        transformed = np.arcsinh(season/100).diff().dropna()
        fit = VAR(transformed.to_numpy()).fit(2,trend='c')
        theta = generalized_fevd(fit.coefs,np.asarray(fit.sigma_u))
        names = season.columns.tolist()
        pd.DataFrame(theta,index=names,columns=names).to_csv(RESULTS/f'connectedness_{year}.csv')
        total = float((theta.sum()-np.trace(theta))/len(names)*100)
        summaries.append(dict(year=year,nodes=len(names),hours=len(transformed),lag_order=2,
                              horizon_hours=24,total_connectedness_pct=total,stable=bool(fit.is_stable())))
        graph[str(year)] = dict(nodes=[dict(id=name,received=float((theta[i].sum()-theta[i,i])*100),
            transmitted=float((theta[:,i].sum()-theta[i,i])*100)) for i,name in enumerate(names)],
            edges=[dict(source=names[j],target=names[i],weight=float(theta[i,j]*100)) for i in range(len(names)) for j in range(len(names)) if i!=j],
            total_connectedness_pct=total)
    pd.DataFrame(summaries).to_csv(RESULTS/'connectedness_summary.csv',index=False)
    write_json(RESULTS/'network_graph.json',graph)
    print('NETWORK_COMPLETE',flush=True)


if __name__=='__main__':
    arbitrage()
    networks()
