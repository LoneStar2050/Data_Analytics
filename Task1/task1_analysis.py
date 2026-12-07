"""
Cyclone sensor analysis - Task 1

Usage:
    python task1_analysis.py                 # expects data/data.xlsx
    python task1_analysis.py path/to/file.xlsx

Writes the four CSVs next to this file and all figures into plots/.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 30)
sns.set_style("whitegrid")
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9})

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)

SEED = 7
FREQ = "5min"
STEPS_PER_HOUR = 12

IN_T = "Cyclone_Inlet_Gas_Temp"
OUT_T = "Cyclone_Gas_Outlet_Temp"
MAT_T = "Cyclone_Material_Temp"
OUT_D = "Cyclone_Outlet_Gas_draft"
CONE_D = "Cyclone_cone_draft"
IN_D = "Cyclone_Inlet_Draft"
SENSORS = [IN_T, OUT_T, MAT_T, OUT_D, CONE_D, IN_D]
SHORT = {IN_T: "inlet_temp", OUT_T: "outlet_temp", MAT_T: "material_temp",
         OUT_D: "outlet_draft", CONE_D: "cone_draft", IN_D: "inlet_draft"}

# physically sensible limits, anything outside is a bad reading
# (temps in deg C, drafts in mmWC; the raw file has 1375 / 488 style spikes)
LIMITS = {IN_T: (0, 1200), OUT_T: (0, 1200), MAT_T: (1, 1200),
          OUT_D: (-450, 60), CONE_D: (-450, 60), IN_D: (-450, 60)}

MAX_FILL = 6             # interpolate holes up to 30 min, leave longer ones empty
RUN_TEMP = 700           # deg C, below this the kiln gas is not at process temp
RUN_DRAFT = -50          # mmWC, weaker suction than this means the ID fan is off/idling
MIN_SHUTDOWN = 6         # 30 min
MIN_RUN = 12             # a "restart" shorter than 1h is still the same stoppage


# ---------------------------------------------------------------- loading

def load_raw(path):
    path = Path(path)
    cache = path.with_suffix(".pkl")
    # read_excel takes ~1.5 min on this file so keep a pickle around
    if cache.exists() and cache.stat().st_mtime > path.stat().st_mtime:
        return pd.read_pickle(cache)
    raw = pd.read_excel(path, sheet_name=0)
    raw.to_pickle(cache)
    return raw


def clean(raw):
    df = raw.copy()
    df["time"] = pd.to_datetime(df["time"])
    df = df.drop_duplicates("time").set_index("time").sort_index()

    report = {"rows_raw": len(df)}

    # the DCS writes status text into the value column when a tag drops out
    # ("Not Connect", "I/O Timeout", "Unit Down" ...). Coerce those to NaN.
    as_num = df[SENSORS].apply(pd.to_numeric, errors="coerce")
    report["text_cells"] = int((as_num.isna() & df[SENSORS].notna()).sum().sum())
    df = as_num

    full = pd.date_range(df.index.min(), df.index.max(), freq=FREQ)
    report["missing_timestamps"] = len(full) - len(df)
    df = df.reindex(full)
    df.index.name = "time"

    n_bad = 0
    for col, (lo, hi) in LIMITS.items():
        bad = (df[col] < lo) | (df[col] > hi)
        n_bad += int(bad.sum())
        df.loc[bad, col] = np.nan
    report["out_of_range_cells"] = n_bad

    # frozen tags: the historian repeats the last good value when a transmitter
    # hangs. Six identical readings in a row never happen on a running unit
    # (the signals are noisy), but they are normal when the plant is cold, so
    # only blank them while the fan is pulling.
    fan_on = df[IN_D] < RUN_DRAFT
    n_frozen = 0
    for col in SENSORS:
        same = df[col].diff().eq(0)
        run_id = (~same).cumsum()
        run_len = same.groupby(run_id).transform("sum")
        frozen = same & (run_len >= 5) & fan_on
        n_frozen += int(frozen.sum())
        df.loc[frozen, col] = np.nan
    report["frozen_cells"] = n_frozen

    # single sample spikes: more than 6 robust sigmas away from a 1h rolling median
    # while both neighbours are fine. Only for the hot-running part, during
    # heat-up/cool-down big jumps are real.
    n_spk = 0
    for col in SENSORS:
        med = df[col].rolling(13, center=True, min_periods=5).median()
        resid = df[col] - med
        mad = resid.abs().rolling(289, center=True, min_periods=50).median()
        spike = resid.abs() > 6 * 1.4826 * mad.clip(lower=1.0)
        lonely = spike & ~spike.shift(1, fill_value=False) & ~spike.shift(-1, fill_value=False)
        n_spk += int(lonely.sum())
        df.loc[lonely, col] = np.nan
    report["isolated_spikes"] = n_spk

    was_nan = df[SENSORS].isna()
    df[SENSORS] = df[SENSORS].interpolate(method="time", limit=MAX_FILL, limit_area="inside")
    report["cells_interpolated"] = int((was_nan & df[SENSORS].notna()).sum().sum())
    report["cells_still_missing"] = int(df[SENSORS].isna().sum().sum())
    report["rows_final"] = len(df)
    df["imputed"] = was_nan.any(axis=1)
    return df, report


# ---------------------------------------------------------------- helpers

def runs(mask):
    """start/end/length for every run of True in a boolean series."""
    m = mask.fillna(False).astype(bool)
    grp = (m != m.shift()).cumsum()
    out = []
    for _, chunk in m.groupby(grp):
        if chunk.iloc[0]:
            out.append((chunk.index[0], chunk.index[-1], len(chunk)))
    return pd.DataFrame(out, columns=["start", "end", "n"])


def drop_short_runs(mask, min_len):
    m = mask.copy()
    r = runs(m)
    for s, e, n in r.itertuples(index=False):
        if n < min_len:
            m.loc[s:e] = False
    return m


def shade(ax, periods, color="tab:red", alpha=0.18, label=None):
    first = True
    for s, e in zip(periods["start"], periods["end"]):
        ax.axvspan(s, e, color=color, alpha=alpha, lw=0, label=label if first else None)
        first = False


# ---------------------------------------------------------------- 1. EDA

def eda(df):
    stats = df[SENSORS].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T
    stats["missing_pct"] = df[SENSORS].isna().mean() * 100
    stats.round(2).to_csv(HERE / "summary_statistics.csv")

    corr = df[SENSORS].corr()
    corr.round(3).to_csv(HERE / "correlation_matrix.csv")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr.rename(index=SHORT, columns=SHORT), annot=True, fmt=".2f",
                cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": .8})
    ax.set_title("Correlation between sensors (all data)")
    fig.savefig(PLOTS / "01_correlation_matrix.png")
    plt.close(fig)

    # one quiet week and one full year
    for name, sl, rs in [("02_one_week", slice("2018-01-08", "2018-01-14"), None),
                         ("03_one_year", slice("2018-01-01", "2018-12-31"), "1h")]:
        part = df.loc[sl, SENSORS]
        if rs:
            part = part.resample(rs).mean()
        fig, axes = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
        for c in (IN_T, OUT_T, MAT_T):
            axes[0].plot(part.index, part[c], lw=.7, label=SHORT[c])
        for c in (OUT_D, CONE_D, IN_D):
            axes[1].plot(part.index, part[c], lw=.7, label=SHORT[c])
        axes[0].set_ylabel("temperature")
        axes[1].set_ylabel("draft")
        axes[0].legend(ncol=3, loc="lower right")
        axes[1].legend(ncol=3, loc="upper right")
        axes[0].set_title(f"{part.index[0].date()} to {part.index[-1].date()}"
                          + (" (hourly mean)" if rs else " (5 min)"))
        fig.savefig(PLOTS / f"{name}.png")
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 5.5))
    for ax, c in zip(axes.ravel(), SENSORS):
        ax.hist(df[c].dropna(), bins=120, color="steelblue")
        ax.set_title(SHORT[c])
        ax.set_yscale("log")
    fig.suptitle("Sensor distributions (log count) - two modes = running vs stopped")
    fig.tight_layout()
    fig.savefig(PLOTS / "04_distributions.png")
    plt.close(fig)
    return stats, corr


# ---------------------------------------------------------------- 2. shutdowns

def detect_shutdowns(df):
    # 30 min rolling median so a single noisy sample doesn't open/close an event
    t = df[IN_T].rolling(7, center=True, min_periods=1).median()
    d = df[IN_D].rolling(7, center=True, min_periods=1).median()
    running = (t >= RUN_TEMP) & (d <= RUN_DRAFT)

    # rows where the sensors were dead for hours: carry the last known state
    unknown = t.isna() | d.isna()
    running = running.where(~unknown).ffill().fillna(False).astype(bool)

    running = drop_short_runs(running, MIN_RUN)          # ignore failed restarts
    down = drop_short_runs(~running, MIN_SHUTDOWN)       # ignore <30 min dips

    ev = runs(down)
    ev["end"] = ev["end"] + pd.Timedelta(FREQ)
    ev["duration_hours"] = (ev["n"] / STEPS_PER_HOUR).round(2)
    ev["min_inlet_temp"] = [df.loc[s:e, IN_T].min() for s, e in zip(ev.start, ev.end)]
    ev["cold"] = ev["min_inlet_temp"] < 200      # cooled right down vs. hot stop
    ev = ev.drop(columns="n")
    ev.insert(0, "event_id", range(1, len(ev) + 1))
    return down, ev


def plot_shutdown_year(df, ev, year):
    part = df.loc[str(year)]
    hourly = part[[IN_T, IN_D]].resample("1h").mean()
    e = ev[(ev.end >= part.index[0]) & (ev.start <= part.index[-1])]
    fig, axes = plt.subplots(2, 1, figsize=(13, 5.5), sharex=True)
    axes[0].plot(hourly.index, hourly[IN_T], lw=.7, color="k")
    axes[1].plot(hourly.index, hourly[IN_D], lw=.7, color="tab:blue")
    for ax in axes:
        shade(ax, e, label="shutdown")
    axes[0].axhline(RUN_TEMP, ls="--", lw=.6, color="grey")
    axes[1].axhline(RUN_DRAFT, ls="--", lw=.6, color="grey")
    axes[0].set_ylabel("inlet gas temp")
    axes[1].set_ylabel("inlet draft")
    hrs = part["shutdown"].sum() / STEPS_PER_HOUR
    axes[0].set_title(f"{year}: {len(e)} shutdowns, {hrs:,.0f} h down "
                      f"({hrs / (len(part) / STEPS_PER_HOUR):.0%} of the year)")
    axes[0].legend(loc="lower left")
    axes[1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.savefig(PLOTS / f"05_shutdowns_{year}.png")
    plt.close(fig)


# ---------------------------------------------------------------- 3. clustering

def build_features(df, smooth):
    """smooth=True  -> 1h rolling means, used for clustering (states should not
                       flip on every noisy sample)
       smooth=False -> instantaneous values, used for anomaly detection"""
    hr = STEPS_PER_HOUR
    base = df[SENSORS].rolling(hr, min_periods=6).mean() if smooth else df[SENSORS]
    step = hr if smooth else 3
    f = pd.DataFrame(index=df.index)
    for c in SENSORS:
        f[SHORT[c]] = base[c]
    f["dT_in_out"] = base[IN_T] - base[OUT_T]        # temperature lost across the cyclone
    f["dT_mat_gas"] = base[MAT_T] - base[OUT_T]
    f["dP_in_out"] = base[IN_D] - base[OUT_D]        # pressure drop inlet -> outlet
    f["dP_cone_out"] = base[CONE_D] - base[OUT_D]
    f["inlet_temp_std1h"] = df[IN_T].rolling(hr, min_periods=6).std()
    f["inlet_draft_std1h"] = df[IN_D].rolling(hr, min_periods=6).std()
    f["cone_draft_std1h"] = df[CONE_D].rolling(hr, min_periods=6).std()
    f["inlet_temp_chg"] = base[IN_T].diff(step)      # 1h trend (smooth) / 15 min jump (raw)
    f["inlet_draft_chg"] = base[IN_D].diff(step)
    return f


def pick_k(Xs, ks=range(3, 8)):
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(Xs), size=min(20000, len(Xs)), replace=False)
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=5, random_state=SEED).fit(Xs)
        sil = silhouette_score(Xs[idx], km.labels_[idx])
        rows.append((k, km.inertia_, sil))
    res = pd.DataFrame(rows, columns=["k", "inertia", "silhouette"])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(res.k, res.inertia, "o-")
    ax[0].set_title("inertia")
    ax[1].plot(res.k, res.silhouette, "o-", color="tab:green")
    ax[1].set_title("silhouette (20k sample)")
    for a in ax:
        a.set_xlabel("k")
    fig.savefig(PLOTS / "06_choose_k.png")
    plt.close(fig)
    return res


def name_states(cent):
    """Readable names from the centroids (original units).

    transitional: temperature/draft far noisier than the rest
    degraded:     outlet gas much colder than inlet gas
    the steady clusters left over are ordered by suction.
    """
    names = {}
    steady = []
    for k, row in cent.iterrows():
        if row["inlet_temp_std1h"] > 2 * cent["inlet_temp_std1h"].median():
            names[k] = "Startup/Unstable"
        elif row["dT_in_out"] > 80:
            names[k] = "Degraded (cold outlet)"
        else:
            steady.append(k)
    order = cent.loc[steady].sort_values("inlet_draft", ascending=False).index.tolist()
    if len(order) == 1:
        labels = ["Normal load"]
    elif len(order) == 2:
        labels = ["Normal load", "High load"]
    else:
        labels = ["Low load"] + ["Normal load %d" % i for i in range(1, len(order) - 1)] + ["High load"]
    names.update(dict(zip(order, labels)))
    return names


def smooth_labels(lab, window=7):
    # rolling majority vote (35 min) so a state does not flicker at the boundary
    onehot = pd.get_dummies(lab).astype(float)
    votes = onehot.rolling(window, center=True, min_periods=1).mean()
    return votes.idxmax(axis=1)


def cluster_states(df, feats, k=4):
    active = (~df["shutdown"]) & feats.notna().all(axis=1)
    X = feats[active]
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    scan = pick_k(Xs)
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)

    cent = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=feats.columns)
    names = name_states(cent)
    lab = pd.Series(km.labels_, index=X.index).map(names)

    state = pd.Series("Shutdown", index=df.index, dtype=object)
    state[~df["shutdown"]] = "Unlabelled"       # active rows with missing features
    # vote inside each continuous run only, never across a shutdown
    block = (active != active.shift()).cumsum()[active]
    state[active] = lab.groupby(block, group_keys=False).apply(smooth_labels)
    return state, scan, k


def summarise_states(df, feats, state):
    rows = []
    act = state[~state.isin(["Shutdown", "Unlabelled"])]
    for name, idx in act.groupby(act).groups.items():
        sub = df.loc[idx, SENSORS]
        f = feats.loc[idx]
        r = runs(state == name)
        row = {"state": name,
               "n_points": len(idx),
               "share_of_active_pct": 100 * len(idx) / len(act),
               "n_episodes": len(r),
               "median_episode_min": r.n.median() * 5,
               "mean_episode_min": r.n.mean() * 5,
               "p90_episode_min": r.n.quantile(.9) * 5,
               "max_episode_hours": r.n.max() / STEPS_PER_HOUR}
        for c in SENSORS:
            s = SHORT[c]
            row[f"{s}_mean"] = sub[c].mean()
            row[f"{s}_std"] = sub[c].std()
            row[f"{s}_p05"] = sub[c].quantile(.05)
            row[f"{s}_p50"] = sub[c].quantile(.5)
            row[f"{s}_p95"] = sub[c].quantile(.95)
        row["dT_in_out_mean"] = f["dT_in_out"].mean()
        row["dP_in_out_mean"] = f["dP_in_out"].mean()
        row["inlet_temp_std1h_mean"] = f["inlet_temp_std1h"].mean()
        row["inlet_draft_std1h_mean"] = f["inlet_draft_std1h"].mean()
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("n_points", ascending=False).reset_index(drop=True)

    med = out[[f"{SHORT[c]}_mean" for c in SENSORS]].median()

    def describe(r):
        bits = []
        t = r["inlet_temp_mean"] - med["inlet_temp_mean"]
        d = r["inlet_draft_mean"] - med["inlet_draft_mean"]
        bits.append("hot inlet" if t > 5 else "cooler inlet" if t < -5 else "typical inlet temp")
        bits.append("strong suction" if d < -15 else "weak suction" if d > 15 else "moderate draft")
        if r["dT_in_out_mean"] > 80:
            bits.append("outlet gas ~%.0f C colder than inlet" % r["dT_in_out_mean"])
        if r["inlet_temp_std1h_mean"] > 2 * out["inlet_temp_std1h_mean"].median():
            bits.append("temperature and draft swinging")
        return ", ".join(bits)

    out.insert(1, "description", out.apply(describe, axis=1))
    return out


STATE_COLORS = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2", "#9d755d", "#72b7b2"]


def plot_states(df, state, summary):
    names = summary.state.tolist()
    col = dict(zip(names, STATE_COLORS))

    sample = df[state.isin(names)].sample(15000, random_state=SEED)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for n in names:
        s = sample[state.loc[sample.index] == n]
        ax[0].scatter(s[IN_D], s[IN_T], s=3, alpha=.4, color=col[n], label=n)
        ax[1].scatter(s[IN_T], s[OUT_T], s=3, alpha=.4, color=col[n])
    ax[0].set_xlabel("inlet draft")
    ax[0].set_ylabel("inlet gas temp")
    ax[1].set_xlabel("inlet gas temp")
    ax[1].set_ylabel("outlet gas temp")
    ax[1].set_ylim(500, 1050)
    ax[0].legend(markerscale=4, fontsize=8)
    fig.suptitle("Operating states (15k random active points)")
    fig.savefig(PLOTS / "07_states_scatter.png")
    plt.close(fig)

    # two weeks with the state drawn as a colour band under the signals
    part = df.loc["2019-01-10":"2019-01-24"]
    fig, axes = plt.subplots(3, 1, figsize=(13, 6), sharex=True,
                             gridspec_kw={"height_ratios": [3, 3, .6]})
    axes[0].plot(part.index, part[IN_T], lw=.6, color="k")
    axes[0].set_ylabel("inlet gas temp")
    axes[1].plot(part.index, part[IN_D], lw=.6, color="tab:blue")
    axes[1].set_ylabel("inlet draft")
    st = state.loc[part.index]
    for n in names + ["Shutdown"]:
        r = runs(st == n)
        r["end"] = r["end"] + pd.Timedelta(FREQ)
        shade(axes[2], r, color=col.get(n, "lightgrey"), alpha=1, label=n)
    axes[2].set_yticks([])
    axes[2].legend(ncol=len(names) + 1, loc="upper center", bbox_to_anchor=(.5, -.6), fontsize=8)
    axes[0].set_title("State labels over two weeks")
    fig.savefig(PLOTS / "08_states_timeline.png")
    plt.close(fig)

    share = (state.value_counts(normalize=True) * 100).round(1)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    share.sort_values().plot.barh(ax=ax, color="slategrey")
    ax.set_xlabel("% of all 5-min samples")
    fig.savefig(PLOTS / "09_state_share.png")
    plt.close(fig)


# ---------------------------------------------------------------- 4. anomalies

def detect_anomalies(df, feats, state, contamination=0.01):
    """One Isolation Forest per state, so "unusual" is always relative to
    what the cyclone normally does in that state."""
    score = pd.Series(np.nan, index=df.index)
    flag = pd.Series(False, index=df.index)
    z = pd.DataFrame(np.nan, index=df.index, columns=feats.columns)

    for name in sorted(set(state) - {"Shutdown", "Unlabelled"}):
        idx = state.index[state == name]
        X = feats.loc[idx].dropna()
        idx = X.index
        if len(X) < 500:
            continue
        # robust z-score inside the state, used to say which variables are off
        med = X.median()
        mad = (X - med).abs().median() * 1.4826
        z.loc[idx] = (X - med) / mad.replace(0, np.nan)

        iso = IsolationForest(n_estimators=200, contamination=contamination,
                              random_state=SEED, n_jobs=-1)
        Xs = StandardScaler().fit_transform(X)
        iso.fit(Xs)
        score.loc[idx] = -iso.score_samples(Xs)
        flag.loc[idx] = iso.predict(Xs) == -1
    return flag, score, z


def anomaly_events(df, flag, score, z, state, down_events, gap=3, min_len=2):
    # glue flags that are <= 15 min apart, then drop one-sample events
    f = flag.copy()
    bridged = f.rolling(2 * gap + 1, center=True, min_periods=1).max().astype(bool)
    grp = (bridged != bridged.shift()).cumsum()
    rows = []
    sd_starts = down_events["start"].values
    for _, chunk in bridged.groupby(grp):
        if not chunk.iloc[0]:
            continue
        pts = f.loc[chunk.index]
        pts = pts[pts]
        if len(pts) < min_len:
            continue
        s, e = pts.index[0], pts.index[-1]
        zz = z.loc[s:e].loc[pts.index]
        med_z = zz.median()
        top = med_z.abs().sort_values(ascending=False).index[:3]
        direction = ["%s %s (%.1f sd)" % (v, "high" if med_z[v] > 0 else "low", abs(med_z[v]))
                     for v in top]
        nxt = sd_starts[sd_starts >= np.datetime64(s)]
        to_sd = (pd.Timestamp(nxt[0]) - e).total_seconds() / 3600 if len(nxt) else np.nan
        before = state.loc[:s].iloc[-2] if len(state.loc[:s]) > 1 else ""
        after_i = state.index.get_indexer([e])[0] + 1
        rows.append({
            "start": s, "end": e + pd.Timedelta(FREQ),
            "duration_min": int((e - s).total_seconds() / 60) + 5,
            "state": state.loc[s:e].mode().iloc[0],
            "state_before": before,
            "state_after": state.iloc[after_i] if after_i < len(state) else "",
            "n_flagged": len(pts),
            "peak_score": round(score.loc[s:e].max(), 3),
            "top_variables": ", ".join(top),
            "detail": "; ".join(direction),
            "hours_to_next_shutdown": round(to_sd, 2),
        })
    ev = pd.DataFrame(rows)
    ev.insert(0, "anomaly_id", range(1, len(ev) + 1))
    return ev


def plot_anomaly(df, state, ev_row, summary, tag):
    pad = pd.Timedelta(hours=6)
    s, e = ev_row.start, ev_row.end
    part = df.loc[s - pad:e + pad]
    col = dict(zip(summary.state, STATE_COLORS))
    fig, axes = plt.subplots(3, 1, figsize=(12, 6.2), sharex=True,
                             gridspec_kw={"height_ratios": [3, 3, .5]})
    for c in (IN_T, OUT_T, MAT_T):
        axes[0].plot(part.index, part[c], lw=.9, label=SHORT[c])
    for c in (OUT_D, CONE_D, IN_D):
        axes[1].plot(part.index, part[c], lw=.9, label=SHORT[c])
    for ax in axes[:2]:
        ax.axvspan(s, e, color="gold", alpha=.35, lw=0)
        ax.legend(ncol=3, fontsize=7, loc="lower left")
    axes[0].set_ylabel("temperature")
    axes[1].set_ylabel("draft")
    st = state.loc[part.index]
    for n in st.unique():
        r = runs(st == n)
        r["end"] = r["end"] + pd.Timedelta(FREQ)
        shade(axes[2], r, color=col.get(n, "lightgrey"), alpha=1, label=n)
    axes[2].set_yticks([])
    axes[2].legend(ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.7))
    axes[0].set_title(f"Anomaly #{ev_row.anomaly_id}  {s:%Y-%m-%d %H:%M} "
                      f"({ev_row.duration_min} min, state: {ev_row.state})\n{ev_row.detail}")
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M"))
    fig.savefig(PLOTS / f"10_anomaly_{tag}.png")
    plt.close(fig)


def pick_interesting(ev, n=5):
    """Longest/highest scoring events, but not five of the same kind."""
    cand = ev[ev.duration_min >= 20].copy()
    cand["rank"] = cand.peak_score.rank(pct=True) + cand.duration_min.rank(pct=True)
    cand = cand.sort_values("rank", ascending=False)
    chosen, seen = [], {}
    for _, r in cand.iterrows():
        key = (r.state, r.top_variables.split(",")[0])
        if seen.get(key, 0) >= 1:
            continue
        # keep them apart in time as well
        if any(abs((r.start - c.start).days) < 14 for c in chosen):
            continue
        seen[key] = 1
        chosen.append(r)
        if len(chosen) == n:
            break
    return pd.DataFrame(chosen)


# ---------------------------------------------------------------- 5. forecasting

HORIZON = 12
LAGS = [0, 1, 2, 3, 4, 5, 6, 8, 11, 17, 23]      # steps back from "now"


def forecast_frame(df):
    y = df[IN_T]
    X = pd.DataFrame(index=df.index)
    for l in LAGS:
        X[f"in_t_lag{l}"] = y.shift(l)
    X["in_t_mean1h"] = y.rolling(12).mean()
    X["in_t_std1h"] = y.rolling(12).std()
    X["in_t_slope30"] = y - y.shift(6)
    for c in (OUT_T, MAT_T, IN_D, OUT_D, CONE_D):
        X[SHORT[c]] = df[c]
        X[SHORT[c] + "_d30"] = df[c] - df[c].shift(6)
    X["shutdown_now"] = df["shutdown"].astype(int)
    Y = pd.concat({h: y.shift(-h) for h in range(1, HORIZON + 1)}, axis=1)
    ok = X.notna().all(axis=1) & Y.notna().all(axis=1)
    return X[ok], Y[ok]


def run_forecast(df):
    X, Y = forecast_frame(df)
    split = X.index[int(len(X) * 0.8)]
    Xtr, Ytr = X[X.index < split], Y[Y.index < split]
    # leave a 1h hole so no training target overlaps the test period
    Xte, Yte = X[X.index >= split + pd.Timedelta(hours=1)], Y[Y.index >= split + pd.Timedelta(hours=1)]

    # training on every 3rd origin is plenty, neighbouring rows are near copies
    Xtr_s, Ytr_s = Xtr.iloc[::3], Ytr.iloc[::3]

    preds = {"persistence": np.repeat(Xte[["in_t_lag0"]].values, HORIZON, axis=1)}

    sc = StandardScaler().fit(Xtr_s)
    ridge = Ridge(alpha=10.0).fit(sc.transform(Xtr_s), Ytr_s)
    preds["ridge"] = ridge.predict(sc.transform(Xte))

    gb = np.zeros((len(Xte), HORIZON))
    for h in range(1, HORIZON + 1):
        # model the change from the current value, easier target than the level
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08,
                                          max_leaf_nodes=31, random_state=SEED)
        m.fit(Xtr_s, Ytr_s[h] - Xtr_s["in_t_lag0"])
        gb[:, h - 1] = Xte["in_t_lag0"].values + m.predict(Xte)
    preds["gradient_boosting"] = gb

    truth = Yte.values
    sd_te = df["shutdown"].reindex(Xte.index).values
    # "transition" = the true value moves more than 50 deg within the hour
    moving = np.abs(truth[:, -1] - Xte["in_t_lag0"].values) > 50

    rows = []
    for name, p in preds.items():
        for label, mask in [("all", np.ones(len(Xte), bool)), ("active", ~sd_te),
                            ("shutdown", sd_te), ("transition(>50C/h)", moving)]:
            err = p[mask] - truth[mask]
            rows.append({"model": name, "subset": label, "n_origins": int(mask.sum()),
                         "RMSE": np.sqrt((err ** 2).mean()), "MAE": np.abs(err).mean(),
                         "RMSE_h1": np.sqrt((err[:, 0] ** 2).mean()),
                         "RMSE_h12": np.sqrt((err[:, -1] ** 2).mean())})
    metrics = pd.DataFrame(rows)

    per_h = pd.DataFrame({name: np.sqrt(((p[~sd_te] - truth[~sd_te]) ** 2).mean(axis=0))
                          for name, p in preds.items()}, index=range(1, HORIZON + 1))

    # forecasts.csv: one forecast per hour (non-overlapping windows), long format
    pick = np.arange(0, len(Xte), HORIZON)
    origins = Xte.index[pick]
    out = pd.DataFrame({
        "forecast_origin": np.repeat(origins, HORIZON),
        "horizon_step": np.tile(np.arange(1, HORIZON + 1), len(pick)),
    })
    out["timestamp"] = out.forecast_origin + pd.to_timedelta(out.horizon_step * 5, unit="min")
    out["actual"] = truth[pick].ravel()
    for name, p in preds.items():
        out[f"pred_{name}"] = p[pick].ravel()
    out["shutdown_at_origin"] = np.repeat(sd_te[pick], HORIZON)

    plot_forecast(out, per_h, metrics)
    return out, metrics, per_h, split


def plot_forecast(out, per_h, metrics):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    per_h.plot(ax=ax, marker="o", ms=3)
    ax.set_xlabel("steps ahead (x5 min)")
    ax.set_ylabel("RMSE, active periods")
    ax.set_title("Error grows with horizon")
    fig.savefig(PLOTS / "11_forecast_rmse_by_horizon.png")
    plt.close(fig)

    # a stretch of the test set that contains a stop, shows where each model fails
    t0 = out.loc[out.shutdown_at_origin, "timestamp"].min()
    if pd.isna(t0):
        t0 = out.timestamp.iloc[len(out) // 2]
    win = out[(out.timestamp > t0 - pd.Timedelta(hours=30)) & (out.timestamp < t0 + pd.Timedelta(hours=18))]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(win.timestamp, win.actual, color="k", lw=1.2, label="actual")
    ax.plot(win.timestamp, win.pred_persistence, lw=.8, label="persistence")
    ax.plot(win.timestamp, win.pred_gradient_boosting, lw=.8, label="gradient boosting")
    ax.set_ylabel("inlet gas temp")
    ax.set_title("1 h ahead forecasts issued every hour (test period)")
    ax.legend()
    fig.savefig(PLOTS / "12_forecast_example.png")
    plt.close(fig)

    m = metrics.pivot(index="subset", columns="model", values="RMSE")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    m.loc[["all", "active", "shutdown", "transition(>50C/h)"]].plot.bar(ax=ax, rot=0, logy=True)
    ax.set_ylabel("RMSE (log)")
    ax.set_xlabel("")
    fig.savefig(PLOTS / "13_forecast_rmse_by_regime.png")
    plt.close(fig)


# ---------------------------------------------------------------- 6. cross checks

def cross_checks(df, sd, ev):
    """Numbers that tie shutdowns, states and anomalies together (for the README)."""
    state = df["state"]
    active = ~state.isin(["Shutdown", "Unlabelled"])
    hours = state[active].value_counts() / STEPS_PER_HOUR
    per_state = pd.DataFrame({
        "active_hours": hours,
        "anomaly_events": ev.groupby("state").size(),
        "anomaly_minutes": ev.groupby("state").duration_min.sum(),
    }).dropna()
    per_state["events_per_1000h"] = 1000 * per_state.anomaly_events / per_state.active_hours
    per_state["pct_time_anomalous"] = 100 * per_state.anomaly_minutes / 60 / per_state.active_hours

    # what was the unit doing in the 2 h before each stop?
    rows = []
    for s, e in zip(sd.start, sd.end):
        before = state.loc[s - pd.Timedelta(hours=2):s - pd.Timedelta(minutes=5)]
        before = before[~before.isin(["Shutdown", "Unlabelled"])]
        hit = ((ev.end > s - pd.Timedelta(hours=2)) & (ev.start < s)).any()
        rows.append({"start": s, "state_before": before.mode().iloc[0] if len(before) else "n/a",
                     "anomaly_in_prior_2h": hit})
    pre = pd.DataFrame(rows)

    # chance level: share of all active 2h windows that contain an anomaly
    in_ev = pd.Series(False, index=df.index)
    for s, e in zip(ev.start, ev.end):
        in_ev.loc[s:e] = True
    base = in_ev[active].rolling(24).max().mean()

    per_year = df.loc[active, [IN_T, IN_D, OUT_D]].groupby(df.index[active].year).mean()
    return per_state, pre, base, per_year


# ---------------------------------------------------------------- main

def main(path):
    print("loading", path)
    raw = load_raw(path)
    df, rep = clean(raw)
    print("cleaning report:")
    for k, v in rep.items():
        print(f"  {k:22s} {v:>10,}")

    eda(df)

    down, sd = detect_shutdowns(df)
    df["shutdown"] = down
    sd.to_csv(HERE / "shutdown_periods.csv", index=False, date_format="%Y-%m-%d %H:%M")
    total_h = sd.duration_hours.sum()
    span_h = len(df) / STEPS_PER_HOUR
    print(f"\nshutdowns: {len(sd)} events, {total_h:,.0f} h = {total_h / 24:,.0f} days "
          f"({total_h / span_h:.1%} of {span_h / 24 / 365.25:.2f} years)")
    print(sd.groupby(sd.start.dt.year).duration_hours.agg(["count", "sum"]).round(0))
    for yr in (2018, 2019):
        plot_shutdown_year(df, sd, yr)

    feats = build_features(df, smooth=True)
    state, scan, k = cluster_states(df, feats, k=4)
    df["state"] = state
    print("\nk scan:\n", scan.round(3).to_string(index=False))
    print("using k =", k)
    by_year = (pd.crosstab(df.index.year, state, normalize="index") * 100).round(1)
    by_year.index.name = "year"
    by_year.to_csv(HERE / "state_share_by_year.csv")
    summary = summarise_states(df, feats, state)
    summary.round(2).to_csv(HERE / "clusters_summary.csv", index=False)
    print(summary[["state", "description", "share_of_active_pct", "n_episodes",
                   "median_episode_min", "inlet_temp_mean", "outlet_temp_mean", "inlet_draft_mean"]].round(1).to_string(index=False))
    plot_states(df, state, summary)

    inst = build_features(df, smooth=False)
    flag, score, z = detect_anomalies(df, inst, state)
    ev = anomaly_events(df, flag, score, z, state, sd)
    ev.to_csv(HERE / "anomalous_periods.csv", index=False, date_format="%Y-%m-%d %H:%M")
    print(f"\nanomalies: {int(flag.sum())} flagged points -> {len(ev)} events")
    print(ev.groupby("state").agg(events=("anomaly_id", "size"), median_min=("duration_min", "median"),
                                  within_2h_of_shutdown=("hours_to_next_shutdown", lambda s: (s <= 2).mean())).round(2))
    chosen = pick_interesting(ev)
    for i, (_, r) in enumerate(chosen.iterrows(), 1):
        plot_anomaly(df, state, r, summary, f"{i}_id{r.anomaly_id}")
    chosen.drop(columns="rank").to_csv(HERE / "selected_anomalies.csv", index=False, date_format="%Y-%m-%d %H:%M")
    print(chosen[["anomaly_id", "start", "duration_min", "state", "detail", "hours_to_next_shutdown"]].to_string(index=False))

    per_state, pre, base, per_year = cross_checks(df, sd, ev)
    per_state.round(2).to_csv(HERE / "anomaly_rate_by_state.csv")
    print("state in the 2h before a shutdown:\n", pre.state_before.value_counts())
    print(f"shutdowns with an anomaly in the previous 2h: {pre.anomaly_in_prior_2h.mean():.0%} "
          f"(any random active 2h window: {base:.0%})")
    print("yearly means while running:\n", per_year.round(1))
    print("stops that cooled below 200C: %d of %d, median length %.1f h vs %.1f h for hot stops"
          % (sd.cold.sum(), len(sd), sd[sd.cold].duration_hours.median(), sd[~sd.cold].duration_hours.median()))

    fc, metrics, per_h, split = run_forecast(df)
    fc.round(2).to_csv(HERE / "forecasts.csv", index=False, date_format="%Y-%m-%d %H:%M")
    metrics.round(3).to_csv(HERE / "forecast_metrics.csv", index=False)
    print(f"\nforecast test period starts {split}")
    print(metrics.round(2).to_string(index=False))

    df[SENSORS + ["imputed", "shutdown", "state"]].to_csv(HERE / "cleaned_labelled_data.csv.gz",
                                                          float_format="%.2f")
    print("\ndone, outputs in", HERE)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "data" / "data.xlsx")