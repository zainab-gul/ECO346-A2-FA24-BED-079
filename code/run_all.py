"""
EC0346 Assignment 2 -- FA24-BED-079
Focus country: Italy (ITA). Others: Portugal (PRT), Cambodia (KHM), Mauritius (MUS),
Uruguay (URY) + Pakistan (PAK) as the common benchmark.

Run:  python code/run_all.py        (reads the three CSVs straight from GitHub; no local copies)
Writes SVG figures to ../figures and prints every number quoted in the README.
"""
import json, pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list, optimal_leaf_ordering
from scipy.spatial.distance import squareform
from statsmodels.tsa.filters.hp_filter import hpfilter

# ----------------------------------------------------------------- settings
BASE = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
FOCUS = "ITA"
OTHERS = ["PRT", "KHM", "MUS", "URY", "PAK"]
SIX = [FOCUS] + OTHERS
NAMES = {"ITA": "Italy", "PRT": "Portugal", "KHM": "Cambodia",
         "MUS": "Mauritius", "URY": "Uruguay", "PAK": "Pakistan"}
COL = {"ITA": "#D55E00", "PRT": "#0072B2", "KHM": "#CC79A7",
       "MUS": "#009E73", "URY": "#E69F00", "PAK": "#444444"}
BASE_YEAR = 1950            # Q3 index base year (my choice)
try:                                   # works as a script ...
    HERE = pathlib.Path(__file__).resolve().parent
except NameError:                      # ... and when pasted into a Colab / Jupyter cell
    HERE = pathlib.Path.cwd() / "code"
HERE.mkdir(exist_ok=True)
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
RES = {}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "path"})

def spread(ys, gap):
    """Nudge label positions so they are at least `gap` apart (keeps order)."""
    order = np.argsort(ys); y = np.array(ys, float)[order]
    for i in range(1, len(y)):
        if y[i] - y[i-1] < gap: y[i] = y[i-1] + gap
    shift = (np.array(ys, float)[order] - y).mean()
    y = y + shift
    out = np.empty_like(y); out[order] = y
    return out

# ----------------------------------------------------------------- data
wdi = pd.read_csv(BASE + "wdi_multi.csv")
ctry = pd.read_csv(BASE + "countries.csv")
mpd = pd.read_csv(BASE + "mpd2023.csv")

IND = ["gdppc_ppp", "life_exp", "u5mr", "ter_gross", "internet",
       "lfp_female", "fertility", "urban"]
win = wdi[(wdi.year >= 2019) & (wdi.year <= 2024)].sort_values("year")
cs = win.groupby("iso3")[IND].last().dropna()      # latest non-missing value per indicator
print("Cross-section countries:", len(cs)); assert len(cs) == 137
RES["n_cross_section"] = len(cs)

# =================================================================== Q1
def score(x, lo, hi): return ((x - lo) / (hi - lo)).clip(0, 1)
S = pd.DataFrame(index=cs.index)
S["gdppc_ppp"]  = score(np.log(cs.gdppc_ppp), np.log(100), np.log(75000))
S["life_exp"]   = score(cs.life_exp, 20, 85)
S["u5mr"]       = score(cs.u5mr, 200, 0)           # reversed: 200 -> 0, 0 -> 1
S["ter_gross"]  = score(cs.ter_gross, 0, 100)
S["internet"]   = score(cs.internet, 0, 100)
S["lfp_female"] = score(cs.lfp_female, 0, 100)
five = ["gdppc_ppp", "life_exp", "u5mr", "ter_gross", "internet"]
six = five + ["lfp_female"]
I = pd.DataFrame({"I1": S[five].mean(axis=1),
                  "I2": np.exp(np.log(S[five].where(S[five] > 0)).mean(axis=1)).where((S[five] > 0).all(axis=1), 0.0),
                  "I3": S[six].mean(axis=1)})
R = I.rank(ascending=False, method="min").astype(int)
print("\nWorld ranks of the six countries (1 = highest)\n", R.loc[SIX])
print("Index values\n", I.loc[SIX].round(3))
RES["ranks"] = {k: R.loc[k].to_dict() for k in SIX}
RES["index_values"] = {k: I.loc[k].round(4).to_dict() for k in SIX}
# how far do ranks move? (all 137 countries, for the write-up)
RES["mean_abs_rank_change_I1_to_I2_all"] = float((R.I1 - R.I2).abs().mean())
RES["mean_abs_rank_change_I1_to_I3_all"] = float((R.I1 - R.I3).abs().mean())
RES["mean_abs_rank_change_I1_to_I2_six"] = float((R.loc[SIX].I1 - R.loc[SIX].I2).abs().mean())
RES["mean_abs_rank_change_I1_to_I3_six"] = float((R.loc[SIX].I1 - R.loc[SIX].I3).abs().mean())
RES["max_abs_rank_change_I1_to_I2_all"] = int((R.I1 - R.I2).abs().max())
RES["max_abs_rank_change_I1_to_I3_all"] = int((R.I1 - R.I3).abs().max())
RES["spearman_I1_I2"] = float(I.I1.corr(I.I2, method="spearman"))
RES["spearman_I1_I3"] = float(I.I1.corr(I.I3, method="spearman"))

# Figure 1: slopegraph
fig, ax = plt.subplots(figsize=(8, 7))
xs = [0, 1, 2]
for k in SIX:
    r = R.loc[k, ["I1", "I2", "I3"]].values
    ax.plot(xs, r, "-o", color=COL[k], lw=3 if k == FOCUS else 1.8, ms=6, zorder=3)
for j, idx in enumerate(["I1", "I2", "I3"]):
    ys = [R.loc[k, idx] for k in SIX]
    ly = spread(ys, 4.2)
    for k, y0, y1 in zip(SIX, ys, ly):
        txt = f"{NAMES[k]}  {y0}"
        if j == 0:   ax.text(-0.05, y1, f"{txt}", ha="right", va="center", color=COL[k], fontsize=9, fontweight="bold" if k == FOCUS else None)
        elif j == 2: ax.text(2.05, y1, f"{y0}  {NAMES[k]}", ha="left", va="center", color=COL[k], fontsize=9, fontweight="bold" if k == FOCUS else None)
        else:        ax.text(1.0, y1 - 0.0, f"{NAMES[k]} {y0}", ha="center", va="bottom", color=COL[k], fontsize=7.5,
                             bbox=dict(fc="white", ec="none", pad=0.6, alpha=.85), zorder=4)
ax.set_xlim(-0.9, 2.9); ax.invert_yaxis()
ax.set_xticks(xs); ax.set_xticklabels(["I1\narithmetic, 5 scores", "I2\ngeometric, 5 scores", "I3\narithmetic, 6 scores"])
ax.set_ylabel("World rank among 137 countries (1 = highest)")
ax.spines["left"].set_visible(True); ax.tick_params(axis="x", length=0)
ax.set_title("Figure 1. World ranks under three indices", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig1_slopegraph.svg"); plt.close(fig)

# =================================================================== Q2
rho = cs.assign(gdppc_ppp=np.log(cs.gdppc_ppp)).corr(method="spearman")
dist = 1 - rho.abs()                                   # strong correlation (either sign) = close
Z = linkage(squareform(dist.values, checks=False), "average")
Z = optimal_leaf_ordering(Z, squareform(dist.values, checks=False))
order = [rho.index[i] for i in leaves_list(Z)]
rho_o = rho.loc[order, order]
print("\nSpearman matrix (ordered)\n", rho_o.round(2))
RES["spearman_order"] = order
RES["mean_abs_rho_by_indicator"] = {k: float(rho.loc[k].drop(k).abs().mean()) for k in IND}
RES["mean_rho_by_indicator"] = {k: float(rho.loc[k].drop(k).mean()) for k in IND}
RES["rho_lfp_female"] = rho.loc["lfp_female"].drop("lfp_female").round(2).to_dict()
RES["rho_pairs_highlight"] = {"gdp_life": float(rho.loc["gdppc_ppp","life_exp"]),
                              "gdp_u5mr": float(rho.loc["gdppc_ppp","u5mr"]),
                              "gdp_internet": float(rho.loc["gdppc_ppp","internet"]),
                              "fert_u5mr": float(rho.loc["fertility","u5mr"]),
                              "urban_gdp": float(rho.loc["urban","gdppc_ppp"])}

lab = {"gdppc_ppp": "ln GDP pc (PPP)", "life_exp": "Life expectancy", "u5mr": "Under-5 mortality",
       "ter_gross": "Tertiary enrolment", "internet": "Internet use", "lfp_female": "Women's LFP",
       "fertility": "Fertility", "urban": "Urban share"}
fig, ax = plt.subplots(figsize=(7.4, 6.4))
im = ax.imshow(rho_o.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(8)); ax.set_yticks(range(8))
ax.set_xticklabels([lab[i] for i in order], rotation=40, ha="right"); ax.set_yticklabels([lab[i] for i in order])
for i in range(8):
    for j in range(8):
        v = rho_o.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > .6 else "black")
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=.8); cb.set_label("Spearman rank correlation (0 = white)")
ax.set_title("Figure 2a. Rank correlations among eight indicators, 137 countries", loc="left", fontweight="bold", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig2a_heatmap.svg"); plt.close(fig)

# Figure 2b: parallel coordinates of the six goalpost scores
sl = {"gdppc_ppp": "GDP pc\n(log)", "life_exp": "Life\nexpectancy", "u5mr": "Under-5\nmortality\n(reversed)",
      "ter_gross": "Tertiary\nenrolment", "internet": "Internet\nuse", "lfp_female": "Women's\nLFP"}
fig, ax = plt.subplots(figsize=(9, 5.6))
med = S[six].median()
ax.plot(range(6), med.values, color="#999999", ls="--", lw=1.4, zorder=1)
for k in SIX:
    ax.plot(range(6), S.loc[k, six].values, "-o", color=COL[k], lw=3 if k == FOCUS else 1.8, ms=5, zorder=3)
ends = [S.loc[k, "lfp_female"] for k in SIX] + [med.values[-1]]
ly = spread(ends, 0.05)
for k, y in zip(SIX, ly[:-1]):
    ax.text(5.08, y, NAMES[k], va="center", color=COL[k], fontsize=9, fontweight="bold" if k == FOCUS else None)
ax.text(5.08, ly[-1], "World median", va="center", color="#777777", fontsize=8, style="italic")
ax.set_xlim(-0.2, 5.9); ax.set_ylim(0, 1.02)
ax.set_xticks(range(6)); ax.set_xticklabels([sl[i] for i in six])
ax.set_ylabel("Goalpost score (0-1)")
ax.grid(axis="x", color="#dddddd"); ax.set_axisbelow(True)
ax.set_title("Figure 2b. Profiles of the six countries on the six goalpost scores", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig2b_profiles.svg"); plt.close(fig)
RES["scores_six_countries"] = {k: S.loc[k, six].round(3).to_dict() for k in SIX}
RES["world_median_scores"] = med.round(3).to_dict()

# =================================================================== Q3 / Q4 panel
m = mpd[(mpd.year >= 1950) & (mpd.year <= 2022)]
cnt = m.groupby("countrycode").gdppc.apply(lambda s: s.notna().sum())
keep = [c for c in cnt[cnt == 73].index if c not in ("RUS", "SUN", "CSK", "YUG")]
print("\nPanel countries:", len(keep)); assert len(keep) == 141
RES["n_panel"] = len(keep)
P = m[m.countrycode.isin(keep)].pivot(index="year", columns="countrycode", values="gdppc")
yrs = P.index.values

# ---- Q3
y = P[FOCUS]
ly_ = np.log(y)
ma5 = ly_.rolling(5, center=True).mean()
cycle, trend = hpfilter(ly_, lamb=100)
idx = 100 * y / y.loc[BASE_YEAR]
g = 100 * (np.log(y.loc[2022]) - np.log(y.loc[1950])) / 72
print(f"\nItaly GDPpc 1950={y.loc[1950]:.0f}  2022={y.loc[2022]:.0f}  avg growth={g:.2f}%")
RES["q3"] = {"base_year": BASE_YEAR, "gdppc_1950": float(y.loc[1950]), "gdppc_2022": float(y.loc[2022]),
             "avg_growth_1950_2022": round(float(g), 2)}
# sub-period growth (helps the write-up)
def agr(a, b): return round(float(100 * (np.log(y.loc[b]) - np.log(y.loc[a])) / (b - a)), 2)
RES["q3"]["growth_subperiods"] = {"1950-1973": agr(1950, 1973), "1973-1990": agr(1973, 1990),
                                  "1990-2007": agr(1990, 2007), "2007-2022": agr(2007, 2022),
                                  "2000-2022": agr(2000, 2022)}
peak = int(y.idxmax()); RES["q3"]["peak_year"] = peak; RES["q3"]["peak_value"] = float(y.max())
last = pd.DataFrame({"gdppc": y, "ma5_level": np.exp(ma5), "hp_trend_level": np.exp(trend)}).loc[2016:2022]
print(last.round(0)); RES["q3"]["last_years"] = last.round(1).to_dict("index")
hp_g = {yr: round(float(100 * (trend.loc[yr] - trend.loc[yr - 1])), 2) for yr in range(2015, 2023)}
ma_g = {yr: (None if np.isnan(ma5.loc[yr]) or np.isnan(ma5.loc[yr-1]) else round(float(100 * (ma5.loc[yr] - ma5.loc[yr - 1])), 2)) for yr in range(2015, 2023)}
RES["q3"]["hp_trend_growth_pct"] = hp_g; RES["q3"]["ma5_growth_pct"] = ma_g
RES["q3"]["last_ma5_year"] = int(ma5.last_valid_index())
RES["q3"]["actual_growth_pct_2015_2022"] = {yr: round(float(100*(ly_.loc[yr]-ly_.loc[yr-1])), 2) for yr in range(2015, 2023)}
RES["q3"]["hp_cycle_2018_2022"] = {yr: round(float(cycle.loc[yr]), 4) for yr in range(2018, 2023)}

c0 = COL[FOCUS]
fig, axs = plt.subplots(2, 2, figsize=(11, 7.6))
a, b, c_, d = axs.ravel()
a.plot(yrs, y, color=c0, lw=2); a.set_title("(a) Level, linear axis"); a.set_ylabel("GDP per capita (2011 US$)")
a.set_ylim(0, None)
b.plot(yrs, y, color=c0, lw=2); b.set_yscale("log"); b.set_title("(b) Level, log axis")
b.set_yticks([5000, 10000, 20000, 40000]); b.set_yticklabels(["5,000", "10,000", "20,000", "40,000"]); b.minorticks_off()
c_.plot(yrs, idx, color=c0, lw=2); c_.axhline(100, color="#999999", lw=.8, ls=":")
c_.set_title(f"(c) Index, {BASE_YEAR} = 100"); c_.set_ylabel("Index")
d.plot(yrs, ly_, color="#bbbbbb", lw=1.6, label="ln GDP per capita")
d.plot(yrs, ma5, color="#0072B2", lw=2, label="Centered 5-yr moving average")
d.plot(yrs, trend, color="#222222", lw=2, ls="--", label="HP trend (λ = 100)")
d.set_title("(d) Log GDP per capita, moving average and HP trend"); d.set_ylabel("ln(GDP per capita)")
d.legend(frameon=False, fontsize=8, loc="upper left")
for x_ in (a, b, c_, d): x_.set_xlabel("Year")
fig.suptitle(f"Figure 3. {NAMES[FOCUS]}: GDP per capita, 1950-2022", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig3_italy_four_views.svg"); plt.close(fig)

# ---- Q4
L = np.log(P)
focus_others = SIX
fig, ax = plt.subplots(figsize=(9.5, 6.2))
for c in P.columns:
    if c not in SIX: ax.plot(yrs, P[c], color="#cfcfcf", lw=.7, zorder=1)
for k in SIX: ax.plot(yrs, P[k], color=COL[k], lw=3 if k == FOCUS else 2, zorder=3)
ly = spread(np.log([P.loc[2022, k] for k in SIX]), 0.15)
for k, yy in zip(SIX, ly):
    ax.text(2023.2, np.exp(yy), NAMES[k], color=COL[k], va="center", fontsize=9, fontweight="bold" if k == FOCUS else None)
ax.set_yscale("log"); ax.set_xlim(1950, 2034); ax.set_xticks(range(1950, 2021, 10)); ax.minorticks_off()
ax.set_yticks([500, 1000, 2000, 5000, 10000, 20000, 50000]); ax.set_yticklabels(["500", "1,000", "2,000", "5,000", "10,000", "20,000", "50,000"])
ax.set_ylabel("GDP per capita (2011 US$, log axis)")
ax.set_title("Figure 4a. 141 countries (grey) and the six (colour), 1950-2022", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig4a_all_countries.svg"); plt.close(fig)

# 4b doubling year
dbl = {}
for k in SIX:
    hit = P.index[P[k] >= 2 * P.loc[1950, k]]
    dbl[k] = int(hit[0]) if len(hit) else None
print("\nDoubling years:", dbl)
RES["q4"] = {"doubling_year": dbl}
fig, ax = plt.subplots(figsize=(9, 5.8))
ends = []
for k in SIX:
    t0 = dbl[k]
    if t0 is None: continue
    yrs_k = [yr for yr in range(t0 - 10, t0 + 26) if 1950 <= yr <= 2022]
    ik = 100 * P.loc[yrs_k, k] / P.loc[t0, k]
    ax.plot(np.array(yrs_k) - t0, ik.values, color=COL[k], lw=3 if k == FOCUS else 2, zorder=3)
    ends.append((k, yrs_k[-1] - t0, ik.values[-1])); 
    ax.plot([yrs_k[0] - t0], [ik.values[0]], "o", color=COL[k], ms=4)
ax.axvline(0, color="#999999", lw=.8, ls=":"); ax.axhline(100, color="#999999", lw=.8, ls=":")
ly = spread([np.log(e[2]) for e in ends], 0.075)
for (k, tx, vy), yy in zip(ends, ly):
    ax.text(tx + .5, np.exp(yy), f"{NAMES[k]} (t=0: {dbl[k]})", color=COL[k], va="center", fontsize=8.5, fontweight="bold" if k == FOCUS else None)
ax.set_yscale("log"); ax.set_xlim(-11, 36); ax.minorticks_off()
ax.set_yticks([50, 70, 100, 150, 200, 300]); ax.set_yticklabels(["50", "70", "100", "150", "200", "300"])
ax.set_xlabel("Years from doubling year (t = 0: GDP per capita first ≥ 2 x its 1950 value)")
ax.set_ylabel("GDP per capita, index (t = 0 → 100, log axis)")
ax.set_title("Figure 4b. Event time around each country's doubling year", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig4b_event_time.svg"); plt.close(fig)
RES["q4"]["event_window_end_t"] = {k: int(min(25, 2022 - dbl[k])) for k in SIX}
RES["q4"]["index_at_t_plus_10_and_end"] = {k: {"t+10": (round(float(100 * P.loc[dbl[k] + 10, k] / P.loc[dbl[k], k]), 1) if dbl[k] + 10 <= 2022 else None),
                                                 "end": round(float(100 * P.loc[min(2022, dbl[k] + 25), k] / P.loc[dbl[k], k]), 1)} for k in SIX}

# 4c sigma convergence (sample sd, ddof=1; population sd also reported)
sd6 = L[SIX].std(axis=1, ddof=1); sdW = L.std(axis=1, ddof=1)
sd6p = L[SIX].std(axis=1, ddof=0); sdWp = L.std(axis=1, ddof=0)
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.plot(yrs, sdW, color="#888888", lw=2.2); ax.plot(yrs, sd6, color=COL[FOCUS], lw=2.6)
ax.text(2022.6, sdW.loc[2022], "All 141 countries", color="#666666", va="center", fontsize=9)
ax.text(2022.6, sd6.loc[2022], "The six countries", color=COL[FOCUS], va="center", fontsize=9, fontweight="bold")
ax.set_xlim(1950, 2038); ax.set_xticks(range(1950, 2021, 10)); ax.set_ylim(0, None)
ax.set_ylabel("Standard deviation of ln GDP per capita"); ax.set_xlabel("Year")
ax.set_title("Figure 4c. Sigma convergence, 1950-2022", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig4c_sigma.svg"); plt.close(fig)
RES["q4"]["sd_six_sample"] = {"1950": round(float(sd6.loc[1950]), 2), "2022": round(float(sd6.loc[2022]), 2)}
RES["q4"]["sd_six_population"] = {"1950": round(float(sd6p.loc[1950]), 2), "2022": round(float(sd6p.loc[2022]), 2)}
RES["q4"]["sd_world_sample"] = {"1950": round(float(sdW.loc[1950]), 2), "2022": round(float(sdW.loc[2022]), 2)}
RES["q4"]["sd_six_min_max_year"] = {"max": int(sd6.idxmax()), "max_val": round(float(sd6.max()), 2), "min": int(sd6.idxmin()), "min_val": round(float(sd6.min()), 2)}
RES["q4"]["sd_world_min_max_year"] = {"max": int(sdW.idxmax()), "max_val": round(float(sdW.max()), 2), "min": int(sdW.idxmin()), "min_val": round(float(sdW.min()), 2)}
RES["q4"]["gdppc_1950_2022"] = {k: [float(P.loc[1950, k]), float(P.loc[2022, k])] for k in SIX}
RES["q4"]["avg_growth_1950_2022"] = {k: round(float(100 * (np.log(P.loc[2022, k]) - np.log(P.loc[1950, k])) / 72), 2) for k in SIX}
RES["q4"]["avg_growth_world_median"] = round(float(np.median(100 * (L.loc[2022] - L.loc[1950]) / 72)), 2)
rk50 = P.loc[1950].rank(ascending=False).astype(int); rk22 = P.loc[2022].rank(ascending=False).astype(int)
RES["q4"]["world_rank_gdppc_1950_2022"] = {k: [int(rk50[k]), int(rk22[k])] for k in SIX}
# dispersion of the six around their own doubling-year dates
RES["q4"]["doubling_year_world_median"] = int(np.median([int(P.index[P[c] >= 2 * P.loc[1950, c]][0]) for c in P.columns if (P[c] >= 2 * P.loc[1950, c]).any()]))
RES["q4"]["n_world_never_doubled"] = int(sum(not (P[c] >= 2 * P.loc[1950, c]).any() for c in P.columns))

print(json.dumps(RES, indent=1, default=str))
(HERE / "results.json").write_text(json.dumps(RES, indent=1, default=str))
