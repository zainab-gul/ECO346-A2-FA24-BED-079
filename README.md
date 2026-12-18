# EC0346 Assignment 2 — FA24-BED-079

**Focus country:** Italy (ITA). **Other countries:** Portugal (PRT), Cambodia (KHM), Mauritius (MUS), Uruguay (URY), plus Pakistan (PAK) as the common benchmark.

**Language:** Python. **Data:** read directly from `https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/` (`wdi_multi.csv`, `countries.csv`, `mpd2023.csv`); no local copies.

## Reproduce
```
pip install -r requirements.txt
python code/run_all.py
```
The script prints the sample sizes (137 countries in the cross-section, 141 in the panel; it stops if either is wrong), writes all SVG figures to `figures/` and saves every reported number to `code/results.json`.

---

## Question 1 — Ranking the world three ways

![Figure 1](figures/fig1_slopegraph.svg)

| Country | I1 | I2 | I3 |
|---|---|---|---|
| **Italy (focus)** | **29** | **28** | **35** |
| Portugal | 30 | 30 | 27 |
| Cambodia | 106 | 106 | 92 |
| Mauritius | 85 | 83 | 80 |
| Uruguay | 34 | 34 | 29 |
| Pakistan | 116 | 117 | 128 |

**Focus country (Italy) world ranks: I1 = 29, I2 = 28, I3 = 35.**

**Written answer.** Changing the indicators mattered more than changing the formula. Across the 137 countries, the average rank moves by 2.5 places from I1 to I2 but 4.4 from I1 to I3; for my six countries the figures are 0.7 and 7.5. The first five indicators are strongly correlated (about 0.7 to 0.9), so countries strong on one are strong on all and the geometric mean has little imbalance to punish. Women's labour force participation is almost uncorrelated with them, so adding it reshuffles the table: Italy drops from 29 to 35 (score 0.41), Pakistan from 116 to 128, while Cambodia climbs from 106 to 92 (score 0.77). Caveat: a league table hides how close countries are. Italy's I1 score (0.914) is only 0.010 above Portugal's, yet they sit one rank apart.

---

## Question 2 — How the indicators move together

![Figure 2a](figures/fig2a_heatmap.svg)

![Figure 2b](figures/fig2b_profiles.svg)

**Least correlated indicator: women's labour force participation (`lfp_female`)** — average absolute rank correlation with the other seven is 0.04, and its largest is 0.13 (with GDP per capita).

**Written answer.** (i) Women's labour force participation is the least correlated indicator; its correlations with every other indicator lie between −0.07 and 0.13. An index including it mixes a development dimension with a participation dimension that income does not predict, so it can reorder countries without any change in living standards. (ii) Cambodia departs from the pattern. Its tertiary enrolment (0.21) and GDP score (0.64) are low, as the cluster predicts, yet its women's participation score (0.77) is the highest of my six and well above the world median (0.54). Italy departs the other way, at 0.41. (iii) I chose parallel coordinates because they let me compare each country's whole profile and see where lines cross, such as Cambodia at participation. They make exact values and order-dependent shapes harder to read where lines overlap near 1.

---

## Question 3 — One country, four views (Italy)

![Figure 3](figures/fig3_italy_four_views.svg)

**Base year: 1950. Average annual growth of GDP per capita, 1950–2022: 2.60%** (100 × (ln 36,224 − ln 5,582) / 72).

**Written answer.** (i) Panel (b), the log axis, gives the truer picture: equal vertical distances are equal percentage changes, so it shows the 4.8% a year boom of 1950–73 slowing to about 2% by the 1990s, then flattening after the 2007 peak. The linear panel (a) makes the rise look steady and hides that slowdown. (ii) I chose 1950, the first year, so the index reads as cumulative growth: 2022 is about 650. A base of 2007 (the peak) would put 2022 near 100 and make the stagnation the headline; a base of 1973 would hide the boom. (iii) The centred moving average cannot be computed for 2021–22, and its last value (2020) is 34,774. The HP trend uses all data, so it reaches 2022 at 34,888 with growth of only 0.2–0.4% a year, because λ = 100 and end-point weighting treat the 2020–22 dip and rebound as largely cycle.

---

## Question 4 — Italy among the world's trajectories

![Figure 4a](figures/fig4a_all_countries.svg)

![Figure 4b](figures/fig4b_event_time.svg)

![Figure 4c](figures/fig4c_sigma.svg)

**Doubling year of Italy: 1963.** Standard deviation of ln GDP per capita across my six countries: **0.91 in 1950 and 0.91 in 2022** (sample standard deviation, n − 1; the population version, n, gives 0.83 and 0.83).

**Written answer.** (i) Over the whole period my six neither converged nor diverged: the standard deviation is 0.91 in both 1950 and 2022. It rose to 1.19 in 1998 and has fallen since, to 0.89 in 2020. The world as a whole diverged, from 0.94 to 1.27. (ii) Figure 4b shows timing and what happens after doubling. Italy doubled in 1963, Portugal in 1967 and Uruguay only in 2008, so 4a's calendar axis hides that countries reach the same milestone decades apart. Cambodia (1985) was still below its doubling-year level ten years later (index 93.5), while Portugal reached 260 after 25 years. (iii) Six countries are assigned, not sampled, and with n = 6 one country moves the standard deviation a lot: Uruguay's slow growth (1.5% a year) and Cambodia's catch-up drive much of the pattern. Falling dispersion among these six therefore cannot be read as convergence among countries in general, and the result would change with a different set.
