"""Publication figures generated directly from the saved experiment tables."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from .common import RESULTS, FIGURES, PROCESSED

BLUE = '#176d91'
ORANGE = '#c76b33'
NAVY = '#142e40'
GREY = '#78909c'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.labelcolor':NAVY,'text.color':NAVY,'axes.titleweight':'semibold',
    'savefig.dpi':180,'figure.facecolor':'white','axes.grid':True,'grid.color':'#e5ebee','grid.alpha':.8,
    'axes.axisbelow':True})


def save(figure,name):
    figure.savefig(FIGURES/(name+'.png'),bbox_inches='tight')
    figure.savefig(FIGURES/(name+'.svg'),bbox_inches='tight')
    plt.close(figure)


def main():
    seasons = pd.read_csv(RESULTS/'season_summary.csv')
    capacity = pd.read_csv(RESULTS/'battery_capacity.csv')
    colors = [NAVY,GREY,BLUE,ORANGE]
    figure,axes = plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
    axes[0].bar(seasons.year.astype(str),seasons.spike_500_rate*100,color=colors,width=.55)
    axes[0].set(ylabel='Hours with price >= USD 500/MWh (%)',title='Seasonal price tails')
    for i,row in seasons.iterrows():
        axes[0].text(i,row.spike_500_rate*100+.05,f'{row.spike_500_rate*100:.2f}%',ha='center',fontsize=9)
    axes[1].bar(capacity.snapshot_year.astype(str),capacity.capacity_mw/1000,color=colors,width=.55)
    axes[1].set(ylabel='Battery nameplate capacity (GW)',title='September EIA inventory vintages')
    save(figure,'overview')

    matched = pd.read_csv(RESULTS/'matched_comparisons.csv')
    selected = matched.loc[matched.threshold.eq(500)].sort_values('year')
    figure,axis = plt.subplots(figsize=(7.7,3.2),layout='constrained')
    axis.axvline(0,color=GREY,lw=1)
    for y,row in enumerate(selected.itertuples()):
        axis.errorbar(row.difference*100,y,xerr=np.array([[row.difference-row.ci_low],[row.ci_high-row.difference]])*100,
            fmt='o',color=[GREY,BLUE,ORANGE][y],capsize=5,ms=7)
    axis.set(yticks=range(3),yticklabels=['2024 vs 2023','2025 vs 2023','2026 vs 2023'],
             xlabel='Matched difference in spike frequency (percentage points)',title='Price >= USD 500/MWh, 95% day-bootstrap intervals')
    axis.invert_yaxis()
    save(figure,'matching')

    arbitrage = pd.read_csv(RESULTS/'arbitrage_summary.csv')
    selected = arbitrage.loc[arbitrage.hub.eq('HB_HUBAVG')&arbitrage.energy_mwh.eq(2)]
    figure,axis = plt.subplots(figsize=(9.4,3.3),layout='constrained')
    x = np.arange(len(selected))
    a=axis.bar(x-.18,selected.oracle_usd_per_mw_day,.35,label='Perfect foresight, 2 MWh',color=BLUE)
    b=axis.bar(x+.18,selected.fixed_clock_usd_per_mw_day,.35,label='Fixed clock, 2 MWh',color=ORANGE)
    axis.bar_label(a,fmt='%.0f',padding=3,fontsize=9)
    axis.bar_label(b,fmt='%.0f',padding=3,fontsize=9)
    axis.set(xticks=x,xticklabels=selected.year.astype(str),ylabel='Energy margin (USD per MW-day)',ylim=(0,1400))
    axis.legend(frameon=False,loc='upper right')
    save(figure,'arbitrage')

    predictions = pd.read_parquet(RESULTS/'test_predictions.parquet')
    figure,axes = plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    names = [('Logistic price + calendar','Logistic',BLUE),('Boosted price + calendar','Boosted',ORANGE),
             ('Boosted calendar only','Calendar only',GREY)]
    for column,label,color in names:
        precision,recall,thresholds = precision_recall_curve(predictions.label,predictions[column])
        axes[0].plot(recall,precision,label=label,color=color,lw=1.8)
    axes[0].axhline(predictions.label.mean(),color=NAVY,ls='--',label='Test prevalence')
    axes[0].set(xlabel='Recall',ylabel='Precision',title='2026 held-out precision–recall',xlim=(0,1),ylim=(0,1))
    axes[0].legend(frameon=False,fontsize=8)
    protocol = json.loads((RESULTS/'forecast_protocol.json').read_text())
    bins = pd.qcut(predictions[protocol['selected_model']],10,duplicates='drop')
    grouped = predictions.groupby(bins,observed=True).agg(probability=(protocol['selected_model'],'mean'),rate=('label','mean'),n=('label','size'))
    axes[1].plot(grouped.probability,grouped.rate,'o-',color=BLUE,label='Logistic, 10 equal-count bins')
    upper = max(grouped.probability.max(),grouped.rate.max())*1.15
    axes[1].plot([0,upper],[0,upper],'--',color=GREY,label='Perfect calibration')
    axes[1].set(xlabel='Mean predicted probability',ylabel='Observed frequency',title='2026 calibration',xlim=(0,upper),ylim=(0,upper))
    axes[1].legend(frameon=False,fontsize=8)
    save(figure,'forecast')

    figure,axes = plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    for axis,year in zip(axes,[2023,2026]):
        matrix = pd.read_csv(RESULTS/f'connectedness_{year}.csv',index_col=0)
        image=axis.imshow(matrix,cmap='Blues',vmin=0,vmax=.16)
        labels=[x.replace('HB_','H:').replace('LZ_','Z:') for x in matrix.columns]
        axis.set_xticks(range(len(labels)),labels,rotation=90,fontsize=6)
        axis.set_yticks(range(len(labels)),labels,fontsize=6)
        axis.set(title=str(year),xlabel='Shock source',ylabel='Forecast-error receiver')
        axis.grid(False)
    figure.colorbar(image,ax=axes,shrink=.8,label='Generalized variance share')
    save(figure,'connectedness')

    profiles = pd.read_csv(RESULTS/'hourly_profiles.csv')
    figure,axes = plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
    for year,color in [(2023,GREY),(2025,BLUE),(2026,ORANGE)]:
        data=profiles.loc[profiles.year.eq(year)]
        axes[0].plot(data.hour,data.net_load_mw/1000,label=str(year),color=color)
        if year>=2025:axes[1].plot(data.hour,data.battery_net_mw/1000,label=str(year),color=color)
    axes[0].set(title='Mean residual demand',xlabel='Local hour',ylabel='Demand minus solar and wind (GW)')
    axes[1].axhline(0,color=GREY,lw=.8)
    axes[1].set(title='Reported battery dispatch',xlabel='Local hour',ylabel='Net battery generation (GW)')
    for axis in axes:axis.legend(frameon=False)
    save(figure,'profiles')

    timing = pd.read_csv(RESULTS/'query_benchmark.csv')
    median = timing.groupby('engine').seconds.median().reindex(['pandas','DuckDB'])
    figure,axis = plt.subplots(figsize=(6.5,2.9),layout='constrained')
    bars=axis.barh(median.index,median.values,color=[GREY,BLUE],height=.5)
    axis.bar_label(bars,fmt='%.3f s',padding=4)
    axis.set(xlabel='Median wall time, three alternating-order runs (s)',xlim=(0,median.max()*1.2),title='Group-by over 3.09 million Parquet rows')
    save(figure,'benchmark')
    print('FIGURES_READY',flush=True)


if __name__=='__main__':
    main()
