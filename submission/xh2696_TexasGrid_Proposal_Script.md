# TexasGrid proposal: speaker script (4 minutes)

About 533 words as written, about 561 with numbers said in full: about 4 minutes at a normal speaking pace. Time one rehearsal before presenting.

## Slide 1: Title (about 10 seconds)

Hi everyone. We are Kaiyi, Xiangpeng and Tianle. Our project, TexasGrid, studies electricity price spikes in Texas during three years of ERCOT's battery expansion.

## Slide 2: Goal (about 60 seconds)

Our goal is to measure how price spikes and battery margins changed as storage grew in ERCOT, the Texas grid.

Three numbers explain why. Battery capacity grew six times in three years. Summer hours with a price spike of 500 dollars or more fell from 128 to 3. And the best-case daily arbitrage margin per megawatt fell from 1,160 dollars to 120.

Why is it novel? We measure the battery fleet from each year's own EIA inventory, and we cover summer 2026, the first after the December 2025 market redesign.

Why is it challenging? The spikes fell before 70 percent of today's batteries were built, and solar output grew two and a half times over the same period. So we cannot simply say batteries caused the drop.

## Slide 3: Data (about 35 seconds)

We use six public sources, about 4.2 million rows so far, mostly ERCOT hub prices.

For the three Vs: variety is five file formats, velocity runs from 15 minutes to monthly, and volume is modest today but growing.

All inputs are existing public data. The new part is what we built: a joined hourly panel, a battery table, and a node price archive. That archive will add about 110 thousand rows a day.

## Slide 4: Methods (about 50 seconds)

We use four methods, and all four already run on one laptop, so the plan is feasible.

First, coarsened exact matching: we compare only hours with similar net load, temperature, hour and month. In matched hours, the spike rate falls from 4.8 percent to 0.1 percent.

Second, battery arbitrage, solved as a daily linear program.

Third, a one-hour warning for prices of 200 dollars or more. It uses logistic regression and gradient boosting, tested on 2026 data. Recall is only 19 percent, so we will improve this part.

Fourth, a price network built with VAR, a vector autoregression, which shows how connected prices are.

## Slide 5: System (about 40 seconds)

The system has two data paths, batch and live, that feed one dashboard.

The batch path turns the public sources into a Parquet lake, queried with DuckDB, and runs the experiments. The live path polls ERCOT's 15-minute report into a SQLite store and feeds the spike-risk model.

The dashboard has five views: historical evidence, event replay, live monitor, price network and evidence assistant.

All of this runs today. Next we implement nonstop node capture, node-level views in the dashboard, and a DuckDB versus pandas test on prices from 2011 to 2026.

## Slide 6: Schedule (about 50 seconds)

The prototype was running by November 8. Kaiyi owns data engineering, Xiangpeng owns analysis, and Tianle owns the system and demo.

By November 20, Kaiyi runs nonstop node-level capture, Xiangpeng finishes the matched tests within 2024 to 2026, and Tianle shows node-level prices on the live page.

By November 27, Kaiyi loads hub prices from 2011 to 2022, Xiangpeng compares forecast v2 with v1, and Tianle adds the DuckDB scaling test.

By December 4, Kaiyi has over 1.5 million node rows, Xiangpeng has final results tables, and Tianle has rehearsed the demo.

We give the talk and demo on December 11 and submit the final report, code and video on December 18. Thank you.

---

# Likely questions and short answers

**Is this really big data?**
Not yet in volume: 4.2 million rows on one machine today. The node price archive adds about 110 thousand rows a day, and we add hub prices back to 2011. We will measure how the system scales on that.

**Why not Spark or a cluster?**
The data fits on one machine today: DuckDB scans 3.09 million rows in 0.04 seconds. We will time DuckDB against pandas on prices from 2011 to 2026, and that test tells us if we need a larger engine.

**Did batteries cause the drop in price spikes?**
We do not claim that. The drop came between 2023 and 2024, before 70 percent of today's batteries were built. Solar also grew, and the market rules changed in December 2025. We measure what changed under matched conditions and test the other explanations.

**With so few spike hours, how do you trust the results?**
We report uncertainty with a day-block bootstrap and repeat the comparison at three price thresholds. The matched tests within 2024 to 2026 will come with 95 percent confidence intervals, and we will say so when an interval is wide.

**Why is recall only 19 percent?**
The alert rule is strict: 13 alerts in summer 2026, 6 of them correct. In a quick check that is not yet in our saved results, a looser rule chosen on 2025 data gave 45 alerts with 11 correct, so recall about 35 percent. Summer 2026 has only 31 hours at 200 dollars or more, so these numbers are uncertain.

**Will the demo be live?**
The prices will be live. The spike-risk model is validated only for July to October, so in December we show live prices and replay alerts from summer 2026.

**What does "best-case" margin mean?**
It assumes perfect foresight: the battery knows the day's prices in advance, so it is an upper bound. It covers energy arbitrage only: no ancillary-service revenue, and no capital, operating or wear costs.
