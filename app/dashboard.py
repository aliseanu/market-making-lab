"""Interactive dashboard: choose a market and quoting parameters, compare both strategies.

Usage:
    streamlit run app/dashboard.py --server.address localhost
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from mmlab.analysis.hypothesis import paired_test
from mmlab.analysis.metrics import standard_error
from mmlab.dashboard import REAL, add_calibrated_market, adjust, many_hours, one_hour, quoted_half_spread
from mmlab.plots import INK_SECONDARY, SERIES
from mmlab.scenarios import load_simulation_config

ROOT = Path(__file__).resolve().parents[1]
NAIVE, AS = "naive", "avellaneda-stoikov"
NAMES = {NAIVE: "Naive (fixed spread)", AS: "Avellaneda-Stoikov"}
COLORS = alt.Scale(domain=list(NAMES.values()), range=SERIES[:2])
WHAT_TO_SEE = {
    "A": "Orders arrive at random. Both strategies earn the spread; compare how much the PnL swings on the way.",
    "B": "Some traders know where the price will be in 5 seconds. Raise their share and watch the value of a fill.",
    "C1": "Twice the volatility. The naive strategy carries its inventory through bigger moves.",
    "C2": "Prices can only move in steps of 4 ticks, so rounding decides much of the spread.",
    REAL: "Fitted to two real days: fills come mostly when the price moves through the quote, and at the 1.3 ticks used in "
          "the reports both strategies lose. **Careful:** wider quotes look better here than they are. This market has no "
          "price jumps; on the recorded days wide quotes lost money, too.",
}


@st.cache_data
def load_config() -> dict:
    calibration = json.loads((ROOT / "reports/calibration.json").read_text(encoding="utf-8"))
    return add_calibrated_market(load_simulation_config(ROOT / "configs/simulation.toml"), calibration)


run_one_hour = st.cache_data(one_hour, max_entries=50, show_spinner="Simulating one hour ...")
run_many_hours = st.cache_data(many_hours, max_entries=50, show_spinner="Simulating many hours ...")


def by_strategy(result: dict, part: str) -> pd.DataFrame:
    return pd.concat([r[part].assign(strategy=NAMES[name]) for name, r in result.items()])


def line_chart(data: pd.DataFrame, x: str, y: str, x_title: str, y_title: str, points: bool = False) -> alt.Chart:
    lines = alt.Chart(data).mark_line(strokeWidth=2, point=points).encode(
        x=alt.X(x, title=x_title), y=alt.Y(y, title=y_title),
        color=alt.Color("strategy", scale=COLORS, legend=alt.Legend(orient="top", title=None)),
        tooltip=["strategy", alt.Tooltip(x, format=".1f"), alt.Tooltip(y, format=".2f")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=INK_SECONDARY).encode(y="y")
    return (zero + lines).properties(height=260)


st.set_page_config(page_title="Market-Making Lab", layout="wide")
st.title("Market-Making Lab")
config = load_config()

# ---------------------------------------------------------------- controls
with st.sidebar:
    st.header("Market")
    key = st.selectbox("Market type", list(config["scenarios"]), format_func=lambda k: config["scenarios"][k]["label"])
    share = None
    if key == "B":
        share = st.slider("Informed orders (%)", 0, 100, 30, 5, help="Share of orders from traders who know the future price.") / 100
    seed = st.number_input("Seed", 0, 1_000_000, 1, help="Same seed = same price path for both strategies.")
    st.header("Strategies")
    gamma = st.select_slider("Risk aversion (gamma)", [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1], 0.01,
                             help="How strongly Avellaneda-Stoikov shifts its quotes to get rid of inventory.")
    use_formula = st.toggle("Half spread from the formula", True, key="use_formula")
    half_spread = None if use_formula else st.slider("Half spread (ticks)", 0.25, 4.0, 1.25, 0.25)
    cfg = adjust(config, key, gamma, half_spread, share)
    st.caption(f"Half spread used by both strategies: **{quoted_half_spread(cfg, key):.2f} ticks**, then rounded outwards to whole ticks.")

st.markdown(WHAT_TO_SEE[key])
hour_tab, many_tab, real_tab = st.tabs(["One hour", "Many hours", "Real data"])

# ---------------------------------------------------------------- one hour
with hour_tab:
    result = run_one_hour(cfg, key, int(seed))
    for column, (name, r) in zip(st.columns(2), result.items()):
        with column.container(border=True):
            st.subheader(NAMES[name])
            cells = st.columns(4)
            metrics = r["metrics"]
            cells[0].metric("PnL (ticks)", f"{metrics['pnl']:,.0f}")
            cells[1].metric("Max drawdown", f"{metrics['max_drawdown']:,.0f}")
            cells[2].metric("Fills", metrics["fills"])
            cells[3].metric("Fill value", f"{metrics['markout']:+.2f}", help="Average value of a fill 10 seconds later, in ticks.")

    series = by_strategy(result, "series").iloc[::10]      # every 10th second is enough for the screen
    left, right = st.columns(2)
    left.markdown("**PnL**")
    left.altair_chart(line_chart(series, "minute", "PnL", "minute", "PnL (ticks)"))
    right.markdown("**Inventory**")
    right.altair_chart(line_chart(series, "minute", "inventory", "minute", "units held"))

    left, right = st.columns(2)
    left.markdown("**What is a fill worth later?** Falling lines mean adverse selection.")
    left.altair_chart(line_chart(by_strategy(result, "markout"), "seconds", "markout", "seconds after the fill", "ticks per fill", points=True))
    right.markdown("**Price and fills**")
    shown = right.radio("Strategy", list(result), format_func=NAMES.get, horizontal=True, label_visibility="collapsed")
    start = right.slider("Five minutes starting at minute", 0, 55, 0, 5)
    window = lambda df: df[df["minute"].between(start, start + 5)]
    axis = alt.X("minute", scale=alt.Scale(domain=[start, start + 5]))
    price = alt.Chart(window(result[shown]["series"])).mark_line(color=INK_SECONDARY, strokeWidth=1, interpolate="step-after").encode(
        x=axis, y=alt.Y("mid", title="price (ticks)", scale=alt.Scale(zero=False)))
    dots = alt.Chart(window(result[shown]["fills"])).mark_point(filled=True, size=55, opacity=0.9).encode(
        x=axis, y="price", tooltip=["side", "price", alt.Tooltip("minute", format=".2f")],
        shape=alt.Shape("side", scale=alt.Scale(domain=["buy", "sell"], range=["triangle-up", "triangle-down"]),
                        legend=alt.Legend(orient="top", title="our fills")),
        color=alt.Color("side", scale=alt.Scale(domain=["buy", "sell"], range=[SERIES[2], "#8e44ad"])))
    right.altair_chart((price + dots).properties(height=280))

# ---------------------------------------------------------------- many hours
with many_tab:
    st.markdown("One hour is mostly luck. Here both strategies trade the **same** simulated hours, so their difference can be tested.")
    n = st.select_slider("Simulated hours", [20, 50, 100], 20)
    if st.toggle("Run", False, key="run_many", help="About 0.1 seconds per simulated hour; repeated settings are cached."):
        pnl = run_many_hours(cfg, key, range(int(seed), int(seed) + n))
        cells = st.columns(3)
        for cell, name in zip(cells, NAMES):
            cell.metric(f"{NAMES[name]}: mean PnL", f"{pnl[name].mean():,.0f} ± {standard_error(pnl[name].to_numpy()):,.0f}")
            cell.caption(f"sd between hours {pnl[name].std():,.0f}; losing hours {(pnl[name] < 0).mean():.0%}")
        test = paired_test(pnl[NAIVE].to_numpy(), pnl[AS].to_numpy())
        cells[2].metric("Difference (AS - naive)", f"{test.mean_diff:+,.0f} ± {test.se:,.0f}")
        cells[2].caption(f"paired t-test: p = {test.p_value:.2g}. Trying many settings and keeping the best p is not a test.")
        long = pnl.rename(columns=NAMES).melt(var_name="strategy", value_name="PnL", ignore_index=False).reset_index()
        st.altair_chart(alt.Chart(long).mark_tick(thickness=2, size=45, opacity=0.6).encode(
            x=alt.X("PnL", title="PnL per simulated hour (ticks)"), y=alt.Y("strategy", title=None, axis=alt.Axis(labelLimit=200)),
            color=alt.Color("strategy", scale=COLORS, legend=None), tooltip=["strategy", "seed", alt.Tooltip("PnL", format=".0f")],
        ).properties(height=190))

# ---------------------------------------------------------------- real data
with real_tab:
    st.markdown("Results of the backtest on recorded LINKUSDT data. These are fixed: the controls on the left do not change them.")
    st.image(str(ROOT / "reports/figures/sim_vs_reality.png"))
    st.markdown("**Why?** An order is filled mostly when the price moves through it.")
    st.image(str(ROOT / "reports/figures/fill_probability.png"), width=700)
    with st.expander("Final test on the untouched day"):
        st.markdown((ROOT / "reports/final_test.md").read_text(encoding="utf-8").replace("# Final test", "#### Final test"))

st.caption("Simulated markets, no fees. Educational project, not trading advice.")
