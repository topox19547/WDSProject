"""F1 Race Predictor — Rich Two-Sided Race Timeline Streamlit Prototype.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import html
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import config
from src.models.model_c.model import DEFAULT_DECAY_PER_SEASON
from src.web_service import (
    TRACK_STATUS_STYLES,
    LiveRaceBundle,
    build_driver_stints,
    check_model_c_cache_exact,
    compound_badge,
    constructor_color,
    find_cached_model_c_sessions,
    format_driver_short,
    format_race_name,
    get_lap_snapshot,
    get_model_c_bundle,
    list_races_in_df,
    load_model_a_year,
    load_model_b_year,
    load_model_c_master,
    load_static_bundle,
    predict_full_live_race,
    predict_pre_race,
)

# --- Page Config & Styling --------------------------------------------------

st.set_page_config(
    page_title="F1 Pit Wall — Live Race vs Model Prediction",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 3.75rem;
        padding-bottom: 2rem;
        max-width: 1480px;
    }
    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* Race Banner */
    .race-banner {
        background: linear-gradient(135deg, #141923 0%, #1B2232 100%);
        border: 1px solid #262F40;
        border-left: 5px solid #E10600;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 12px;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
    }
    .race-title {
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: 0.02em;
        color: #FFFFFF;
        margin: 0;
    }
    .race-sub {
        font-size: 0.82rem;
        color: #9CA3AF;
        margin-top: 2px;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: center;
    }
    .status-pill {
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        padding: 4px 10px;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        gap: 5px;
    }
    .meta-pill {
        font-size: 0.76rem;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 999px;
        background: #0F141E;
        border: 1px solid #2B3548;
        color: #D1D5DB;
    }

    /* Race Event Timeline Strip */
    .timeline-strip-wrap {
        background: #111622;
        border: 1px solid #232C3D;
        border-radius: 8px;
        padding: 8px 12px 10px 12px;
        margin-bottom: 10px;
    }
    .timeline-strip-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.74rem;
        color: #9CA3AF;
        margin-bottom: 6px;
    }
    .timeline-legend {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
    }
    .legend-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 2px;
        margin-right: 4px;
        vertical-align: middle;
    }
    .timeline-cells {
        display: flex;
        gap: 2px;
        height: 16px;
        align-items: stretch;
        width: 100%;
    }
    .tl-cell {
        flex: 1;
        border-radius: 2px;
        position: relative;
        opacity: 0.75;
    }
    .tl-cell.past {
        opacity: 0.95;
    }
    .tl-cell.future {
        opacity: 0.28;
    }
    .tl-cell.current {
        opacity: 1.0;
        outline: 2px solid #FFFFFF;
        transform: scaleY(1.25);
        z-index: 2;
        border-radius: 2px;
    }

    /* KPI Cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        margin-bottom: 14px;
    }
    @media (max-width: 900px) {
        .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .kpi-card {
        background: #141923;
        border: 1px solid #232C3D;
        border-radius: 9px;
        padding: 10px 14px;
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #9CA3AF;
        margin-bottom: 3px;
    }
    .kpi-val {
        font-size: 1.05rem;
        font-weight: 700;
        color: #F9FAFB;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #9CA3AF;
        margin-top: 2px;
    }

    /* Two-Sided Timing Towers */
    .tower-card {
        background: #121722;
        border: 1px solid #242E40;
        border-radius: 10px;
        overflow-x: auto;
        overflow-y: hidden;
        margin-bottom: 12px;
    }
    .tower-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        height: 44px;
        box-sizing: border-box;
        padding: 0 14px;
        background: #182030;
        border-bottom: 1px solid #273247;
        white-space: nowrap;
        gap: 8px;
    }
    .tower-title {
        font-size: 0.9rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #F9FAFB;
    }
    .tower-subtitle {
        font-size: 0.74rem;
        color: #9CA3AF;
    }
    .tower-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.81rem;
        font-variant-numeric: tabular-nums;
    }
    .tower-table th {
        text-align: left;
        height: 30px;
        box-sizing: border-box;
        padding: 0 8px;
        font-size: 0.69rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #8B949E;
        background: #101520;
        border-bottom: 1px solid #20293A;
        white-space: nowrap;
    }
    .tower-table th.num, .tower-table td.num {
        text-align: right;
    }
    .tower-table th.ctr, .tower-table td.ctr {
        text-align: center;
    }
    .tower-table td {
        height: 48px;
        box-sizing: border-box;
        padding: 4px 8px;
        border-bottom: 1px solid #1C2333;
        vertical-align: middle;
        color: #E5E7EB;
        white-space: nowrap;
        line-height: 1.2;
    }
    .tower-table tr:last-child td {
        border-bottom: none;
    }
    .tower-table tr.hl-row td {
        background: rgba(225, 6, 0, 0.16) !important;
        border-top: 1px solid rgba(225, 6, 0, 0.45);
        border-bottom: 1px solid rgba(225, 6, 0, 0.45);
    }
    .tower-table tr.podium-row td {
        background: rgba(255, 255, 255, 0.02);
    }
    .tower-table tr.retired-row td {
        opacity: 0.55;
        background: rgba(0, 0, 0, 0.22);
    }
    .pos-badge {
        display: inline-block;
        min-width: 24px;
        text-align: center;
        font-weight: 800;
        font-size: 0.78rem;
        padding: 2px 5px;
        border-radius: 5px;
        background: #1D2536;
        color: #F3F4F6;
    }
    .pos-p1 { background: #D4AF37; color: #111111; }
    .pos-p2 { background: #C0C7D1; color: #111111; }
    .pos-p3 { background: #CD7F32; color: #111111; }

    .driver-cell {
        display: flex;
        align-items: center;
        gap: 8px;
        white-space: nowrap;
    }
    .team-bar {
        width: 4px;
        height: 22px;
        border-radius: 2px;
        flex-shrink: 0;
    }
    .driver-name {
        font-weight: 700;
        color: #F9FAFB;
        line-height: 1.15;
    }
    .team-sub {
        font-size: 0.68rem;
        color: #8B949E;
        line-height: 1.1;
    }
    .tyre-pill {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-width: 22px;
        height: 20px;
        padding: 0 5px;
        border-radius: 999px;
        font-weight: 800;
        font-size: 0.7rem;
        margin-right: 4px;
    }
    .pit-tag {
        display: inline-block;
        font-size: 0.64rem;
        font-weight: 800;
        padding: 1px 5px;
        border-radius: 4px;
        margin-left: 4px;
        vertical-align: middle;
    }
    .pit-in { background: #E10600; color: #FFFFFF; }
    .pit-out { background: #0EA5E9; color: #FFFFFF; }
    .pit-uc { background: rgba(168, 85, 247, 0.22); color: #D8B4FE; border: 1px solid rgba(168, 85, 247, 0.45); }
    .comp-ok { color: #34D399; font-size: 0.65rem; font-weight: 700; }
    .comp-req { color: #FBBF24; font-size: 0.65rem; font-weight: 700; }
    .pit-sub { font-size: 0.67rem; color: #9CA3AF; line-height: 1.15; margin-top: 1px; }
    .pit-act-hit { color: #34D399; font-weight: 700; }
    .pit-act-miss { color: #94A3B8; }

    .delta-up { color: #34D399; font-weight: 700; font-size: 0.75rem; }
    .delta-down { color: #F87171; font-weight: 700; font-size: 0.75rem; }
    .delta-flat { color: #6B7280; font-weight: 600; font-size: 0.75rem; }

    .prob-wrap {
        display: flex;
        align-items: center;
        justify-content: flex-end;
        gap: 6px;
    }
    .prob-bar-bg {
        width: 54px;
        height: 7px;
        background: #1F2937;
        border-radius: 999px;
        overflow: hidden;
        flex-shrink: 0;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 999px;
    }
    .prob-txt {
        min-width: 38px;
        text-align: right;
        font-weight: 600;
        font-size: 0.76rem;
    }
    .actual-tag {
        display: inline-block;
        font-size: 0.68rem;
        font-weight: 700;
        padding: 1px 5px;
        border-radius: 4px;
        background: #1E293B;
        color: #CBD5E1;
    }
    .actual-exact {
        background: rgba(16, 185, 129, 0.22);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .actual-close {
        background: rgba(59, 130, 246, 0.20);
        color: #93C5FD;
    }
</style>
"""
def _render_html(markup: str) -> None:
    """Render raw HTML without blank lines or leading indentation triggering Markdown code blocks."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


_render_html(CUSTOM_CSS)


# --- Streamlit Cached Loaders -----------------------------------------------

@st.cache_data(show_spinner="Loading master lap dataset...")
def cached_model_c_master() -> pd.DataFrame:
    return load_model_c_master()


@st.cache_data(show_spinner="Loading season lap dataset...")
def cached_model_b_year(year: int) -> pd.DataFrame:
    return load_model_b_year(year)


@st.cache_data(show_spinner="Loading pre-race season dataset...")
def cached_model_a_year(year: int, version: str) -> pd.DataFrame:
    return load_model_a_year(year, version)


@st.cache_resource(show_spinner="Loading model bundle (training automatically on first run if needed)...")
def cached_static_bundle(model_version: str) -> dict[str, Any]:
    return load_static_bundle(model_version)


@st.cache_resource(max_entries=3, show_spinner=False)
def cached_model_c_fit(
    session_key: str,
    decay_per_season: float,
    save_to_disk: bool,
) -> tuple[dict[str, Any], bool, str]:
    """Load cached Model C cutoff bundle or fit on demand (kept in RAM up to 3 races)."""
    df_master = cached_model_c_master()
    bundle, cache_hit, cache_path, _ = get_model_c_bundle(
        df_master=df_master,
        session_key=session_key,
        decay_per_season=decay_per_season,
        save_to_disk=save_to_disk,
    )
    return bundle, cache_hit, str(cache_path)


@st.cache_data(max_entries=8, show_spinner="Running lap-by-lap race predictions...")
def cached_live_race_predictions(
    model_version: str,
    year: int,
    session_key: str,
    decay_per_season: float = DEFAULT_DECAY_PER_SEASON,
    save_to_disk: bool = True,
) -> LiveRaceBundle:
    if model_version == "b":
        df_year = cached_model_b_year(year)
        race_laps_df = df_year.loc[df_year["session_key"] == session_key].copy()
        bundle = cached_static_bundle("b")
        return predict_full_live_race(race_laps_df, bundle, model_version="b")

    df_master = cached_model_c_master()
    race_laps_df = df_master.loc[df_master["session_key"] == session_key].copy()
    bundle, cache_hit, cache_path = cached_model_c_fit(
        session_key=session_key,
        decay_per_season=decay_per_season,
        save_to_disk=save_to_disk,
    )
    race_bundle = predict_full_live_race(race_laps_df, bundle, model_version="c")
    race_bundle.metadata["cache_hit"] = cache_hit
    race_bundle.metadata["cache_path"] = cache_path
    return race_bundle


# --- HTML Builders for Two-Sided Timing Towers ------------------------------

def _pos_badge_html(pos: int) -> str:
    cls = "pos-badge"
    if pos == 1:
        cls += " pos-p1"
    elif pos == 2:
        cls += " pos-p2"
    elif pos == 3:
        cls += " pos-p3"
    return f'<span class="{cls}">P{pos}</span>'


def _delta_html(delta: int) -> str:
    """Positive delta = gained positions (better finishing pos than reference)."""
    if delta > 0:
        return f'<span class="delta-up">▲ {delta}</span>'
    if delta < 0:
        return f'<span class="delta-down">▼ {abs(delta)}</span>'
    return '<span class="delta-flat">—</span>'


def _format_gap(row: pd.Series) -> str:
    pos = int(row["lap_position"])
    if pos == 1:
        return "LEADER"
    laps_down = int(row["laps_down"]) if pd.notna(row.get("laps_down")) else 0
    if laps_down > 0:
        return f"+{laps_down}L"
    gap = row.get("gap_to_leader", np.nan)
    if pd.notna(gap) and np.isfinite(gap):
        return f"+{float(gap):.1f}s"
    return "—"


def _prob_bar_html(prob: float, color: str) -> str:
    pct = max(0.0, min(100.0, float(prob) * 100.0))
    return (
        f'<div class="prob-wrap">'
        f'  <div class="prob-bar-bg"><div class="prob-bar-fill" style="width:{pct:.1f}%;background:{color};"></div></div>'
        f'  <span class="prob-txt">{pct:.1f}%</span>'
        f'</div>'
    )


def build_event_timeline_html(timeline_df: pd.DataFrame, current_lap: int) -> str:
    status_colors = {
        "GREEN": "#198754",
        "YELLOW": "#D9A404",
        "VSC": "#F59E0B",
        "SC": "#F97316",
        "RED": "#DC2626",
    }
    cells: list[str] = []
    for _, row in timeline_df.iterrows():
        lap = int(row["lap_number"])
        st_code = str(row["track_status"])
        rain = int(row["rainfall"]) > 0
        color = "#38BDF8" if (rain and st_code == "GREEN") else status_colors.get(st_code, "#198754")
        cls = "tl-cell current" if lap == current_lap else ("tl-cell past" if lap < current_lap else "tl-cell future")
        title = f"Lap {lap} · {st_code}" + (" · Rain" if rain else "") + (f" · {int(row['n_pits'])} pit(s)" if int(row["n_pits"]) > 0 else "")
        cells.append(f'<div class="{cls}" style="background:{color};" title="{html.escape(title)}"></div>')

    return f"""
    <div class="timeline-strip-wrap">
        <div class="timeline-strip-header">
            <span><strong>RACE TIMELINE</strong> · Lap 1 → {int(timeline_df['lap_number'].max())}</span>
            <div class="timeline-legend">
                <span><span class="legend-dot" style="background:#198754;"></span>Green</span>
                <span><span class="legend-dot" style="background:#38BDF8;"></span>Wet</span>
                <span><span class="legend-dot" style="background:#F59E0B;"></span>VSC</span>
                <span><span class="legend-dot" style="background:#F97316;"></span>SC</span>
                <span><span class="legend-dot" style="background:#DC2626;"></span>Red</span>
            </div>
        </div>
        <div class="timeline-cells">{''.join(cells)}</div>
    </div>
    """


def build_actual_tower_html(
    active_df: pd.DataFrame,
    retired_df: pd.DataFrame,
    lap_num: int,
    total_laps: int,
    highlight_driver: str | None,
    is_classified: bool,
) -> str:
    rows_html: list[str] = []

    for _, row in active_df.iterrows():
        drv = str(row["driver_id"])
        team = str(row["constructor_id"])
        live_pos = int(row["lap_position"])
        grid_pos = int(row["grid_position"])
        grid_delta = grid_pos - live_pos
        code, t_bg, t_fg = compound_badge(str(row["compound"]))
        tyre_age = int(row["tyre_age"])
        stops = int(row["stops_completed"])
        pit_in = int(row.get("is_pit_in_lap", 0)) == 1
        pit_out = int(row.get("is_pit_out_lap", 0)) == 1
        undercut = int(row.get("rival_undercut_threat", 0)) == 1
        is_wet = int(row.get("is_wet_tyre", 0)) == 1
        mand_ok = int(row.get("mandatory_compound_satisfied", 0)) == 1
        proj_rejoin = row.get("projected_pit_rejoin_pos", np.nan)

        badges = ""
        if pit_in:
            badges += '<span class="pit-tag pit-in">BOX</span>'
        elif pit_out:
            badges += '<span class="pit-tag pit-out">OUT</span>'
        if undercut:
            badges += '<span class="pit-tag pit-uc" title="Rival behind recently pitted — undercut threat">UC</span>'

        comp_rule = ""
        if not is_wet:
            comp_rule = (
                '<div class="comp-ok" title="Mandatory 2 dry compounds satisfied">2C ✓</div>'
                if mand_ok
                else '<div class="comp-req" title="Still needs a second dry compound">1C !</div>'
            )

        rejoin_sub = (
            f'<div class="pit-sub" title="Projected position if pitting now">→ P{int(round(float(proj_rejoin)))}</div>'
            if pd.notna(proj_rejoin) and np.isfinite(proj_rejoin)
            else ""
        )

        row_classes: list[str] = []
        if highlight_driver and drv == highlight_driver:
            row_classes.append("hl-row")
        elif live_pos <= 3:
            row_classes.append("podium-row")

        final_td = ""
        if is_classified:
            fpos = int(row["final_position"]) if pd.notna(row["final_position"]) else None
            final_td = f'<td class="ctr"><span class="actual-tag">P{fpos}</span></td>' if fpos else '<td class="ctr">—</td>'

        rows_html.append(
            f'<tr class="{" ".join(row_classes)}">'
            f'  <td>{_pos_badge_html(live_pos)}</td>'
            f'  <td>'
            f'    <div class="driver-cell">'
            f'      <span class="team-bar" style="background:{constructor_color(team)};"></span>'
            f'      <div>'
            f'        <div class="driver-name">{html.escape(format_driver_short(drv))}{badges}</div>'
            f'        <div class="team-sub">{html.escape(team.title())} · G{grid_pos} ({_delta_html(grid_delta)})</div>'
            f'      </div>'
            f'    </div>'
            f'  </td>'
            f'  <td class="num">{html.escape(_format_gap(row))}</td>'
            f'  <td class="ctr">'
            f'    <div><span class="tyre-pill" style="background:{t_bg};color:{t_fg};">{html.escape(code)}</span>'
            f'    <span style="color:#CBD5E1;font-size:0.75rem;">{tyre_age}L</span></div>'
            f'    {comp_rule}'
            f'  </td>'
            f'  <td class="ctr">'
            f'    <div style="font-weight:700;">{stops}</div>'
            f'    {rejoin_sub}'
            f'  </td>'
            f'  {final_td}'
            f'</tr>'
        )

    for _, row in retired_df.iterrows():
        drv = str(row["driver_id"])
        team = str(row["constructor_id"])
        out_lap = int(row["lap_number"])
        hl = " retired-row hl-row" if (highlight_driver and drv == highlight_driver) else " retired-row"
        final_td = ""
        if is_classified:
            fpos = int(row["final_position"]) if pd.notna(row["final_position"]) else None
            final_td = f'<td class="ctr"><span class="actual-tag">P{fpos}</span></td>' if fpos else '<td class="ctr">DNF</td>'
        rows_html.append(
            f'<tr class="{hl.strip()}">'
            f'  <td><span class="pos-badge">OUT</span></td>'
            f'  <td>'
            f'    <div class="driver-cell">'
            f'      <span class="team-bar" style="background:{constructor_color(team)};"></span>'
            f'      <div>'
            f'        <div class="driver-name">{html.escape(format_driver_short(drv))}</div>'
            f'        <div class="team-sub">{html.escape(team.title())}</div>'
            f'      </div>'
            f'    </div>'
            f'  </td>'
            f'  <td class="num">OUT L{out_lap}</td>'
            f'  <td class="ctr">—</td>'
            f'  <td class="ctr">{int(row["stops_completed"])}</td>'
            f'  {final_td}'
            f'</tr>'
        )

    final_th = '<th class="ctr">Final</th>' if is_classified else ""
    return f"""
    <div class="tower-card">
        <div class="tower-header">
            <span class="tower-title">🏁 Actual Live Race State</span>
            <span class="tower-subtitle">Lap {lap_num} / {total_laps} · {len(active_df)} running</span>
        </div>
        <table class="tower-table">
            <thead>
                <tr>
                    <th>Pos</th>
                    <th>Driver</th>
                    <th class="num">Gap</th>
                    <th class="ctr">Tyre / 2C</th>
                    <th class="ctr" title="Stops completed & projected rejoin pos if pitting now">Stops / Rejoin</th>
                    {final_th}
                </tr>
            </thead>
            <tbody>
                {''.join(rows_html)}
            </tbody>
        </table>
    </div>
    """


def build_prediction_tower_html(
    active_df: pd.DataFrame,
    retired_df: pd.DataFrame,
    lap_num: int,
    model_label: str,
    highlight_driver: str | None,
    is_classified: bool,
) -> str:
    pred_order = active_df.sort_values("pred_pos").reset_index(drop=True)
    rows_html: list[str] = []

    for _, row in pred_order.iterrows():
        drv = str(row["driver_id"])
        team = str(row["constructor_id"])
        pred_pos = int(row["pred_pos"])
        live_pos = int(row["lap_position"])
        move_vs_live = live_pos - pred_pos  # positive = predicted to gain places
        win_prob = float(row["win_prob"])
        pod_prob = float(row["pod_prob"])
        p_more = float(row["p_more_pit"])
        est_pit = float(row["est_pit_in"])

        # Head 1 pit probability & timing cell (compact 2-line layout to match Left tower row height)
        if p_more >= 0.25 and np.isfinite(est_pit):
            pred_lap = int(round(lap_num + est_pit))
            line1 = f'<span style="color:#E5E7EB;font-size:0.74rem;font-weight:600;">~L{pred_lap}</span> <span style="color:#9CA3AF;font-size:0.7rem;">({p_more:.0%})</span>'
        else:
            line1 = '<span style="color:#6B7280;font-size:0.74rem;">No stop</span>'

        act_pit_sub = ""
        if is_classified:
            has_fut = int(row.get("has_future_pit", 0)) == 1
            act_in = row.get("laps_until_next_pit", np.nan)
            if has_fut and pd.notna(act_in) and np.isfinite(act_in):
                act_lap = int(round(lap_num + float(act_in)))
                hit_cls = "pit-act-hit" if (p_more >= 0.25 and abs(float(act_in) - est_pit) <= 4.0) else "pit-act-miss"
                act_pit_sub = f'<div class="pit-sub {hit_cls}">Act L{act_lap}</div>'
            else:
                hit_cls = "pit-act-hit" if p_more < 0.25 else "pit-act-miss"
                act_pit_sub = f'<div class="pit-sub {hit_cls}">Act None</div>'

        pit_cell = f'<div>{line1}</div>{act_pit_sub}'

        row_classes: list[str] = []
        if highlight_driver and drv == highlight_driver:
            row_classes.append("hl-row")
        elif pred_pos <= 3:
            row_classes.append("podium-row")

        actual_td = ""
        if is_classified:
            fpos = int(row["final_position"]) if pd.notna(row["final_position"]) else None
            if fpos is not None:
                err = abs(pred_pos - fpos)
                cls = "actual-tag actual-exact" if err == 0 else ("actual-tag actual-close" if err <= 1 else "actual-tag")
                tag = f"✓ P{fpos}" if err == 0 else f"P{fpos}"
                actual_td = f'<td class="ctr"><span class="{cls}">{tag}</span></td>'
            else:
                actual_td = '<td class="ctr">—</td>'

        rows_html.append(
            f'<tr class="{" ".join(row_classes)}">'
            f'  <td>{_pos_badge_html(pred_pos)}</td>'
            f'  <td>'
            f'    <div class="driver-cell">'
            f'      <span class="team-bar" style="background:{constructor_color(team)};"></span>'
            f'      <div>'
            f'        <div class="driver-name">{html.escape(format_driver_short(drv))}</div>'
            f'        <div class="team-sub">Live P{live_pos}</div>'
            f'      </div>'
            f'    </div>'
            f'  </td>'
            f'  <td class="ctr">{_delta_html(move_vs_live)}</td>'
            f'  <td class="num">{_prob_bar_html(win_prob, "#E10600")}</td>'
            f'  <td class="num">{_prob_bar_html(pod_prob, "#3B82F6")}</td>'
            f'  <td class="ctr">{pit_cell}</td>'
            f'  {actual_td}'
            f'</tr>'
        )

    n_act = len(pred_order)
    for idx, (_, row) in enumerate(retired_df.iterrows(), start=1):
        drv = str(row["driver_id"])
        team = str(row["constructor_id"])
        hl = " retired-row hl-row" if (highlight_driver and drv == highlight_driver) else " retired-row"
        actual_td = ""
        if is_classified:
            fpos = int(row["final_position"]) if pd.notna(row["final_position"]) else None
            actual_td = f'<td class="ctr"><span class="actual-tag">P{fpos}</span></td>' if fpos else '<td class="ctr">DNF</td>'
        rows_html.append(
            f'<tr class="{hl.strip()}">'
            f'  <td><span class="pos-badge">P{n_act + idx}</span></td>'
            f'  <td>'
            f'    <div class="driver-cell">'
            f'      <span class="team-bar" style="background:{constructor_color(team)};"></span>'
            f'      <div>'
            f'        <div class="driver-name">{html.escape(format_driver_short(drv))}</div>'
            f'        <div class="team-sub">Retired L{int(row["lap_number"])}</div>'
            f'      </div>'
            f'    </div>'
            f'  </td>'
            f'  <td class="ctr">—</td>'
            f'  <td class="num">0.0%</td>'
            f'  <td class="num">0.0%</td>'
            f'  <td class="ctr">—</td>'
            f'  {actual_td}'
            f'</tr>'
        )

    actual_th = '<th class="ctr">Actual</th>' if is_classified else ""
    return f"""
    <div class="tower-card">
        <div class="tower-header">
            <span class="tower-title">🤖 {html.escape(model_label)} Forecast</span>
            <span class="tower-subtitle">Predicted Finish & Pit Window from Lap {lap_num}</span>
        </div>
        <table class="tower-table">
            <thead>
                <tr>
                    <th>Pred</th>
                    <th>Driver</th>
                    <th class="ctr">vs Live</th>
                    <th class="num">P(Win)</th>
                    <th class="num">P(Podium)</th>
                    <th class="ctr">Pit Forecast</th>
                    {actual_th}
                </tr>
            </thead>
            <tbody>
                {''.join(rows_html)}
            </tbody>
        </table>
    </div>
    """


# --- Plotly Synchronized Timeline Charts ------------------------------------

def _add_neutralization_bands(fig: go.Figure, timeline_df: pd.DataFrame) -> None:
    """Shade SC, VSC, and RED flag lap ranges on a Plotly timeline chart."""
    color_map = {
        "SC": "rgba(249, 115, 22, 0.14)",
        "VSC": "rgba(245, 158, 11, 0.12)",
        "RED": "rgba(220, 38, 38, 0.18)",
    }
    in_band = None
    start_lap = None
    laps = timeline_df["lap_number"].tolist()
    statuses = timeline_df["track_status"].tolist()
    for lap, st_code in zip(laps, statuses):
        if st_code in color_map:
            if in_band != st_code:
                if in_band is not None and start_lap is not None:
                    fig.add_vrect(x0=start_lap - 0.5, x1=lap - 0.5, fillcolor=color_map[in_band], line_width=0)
                in_band = st_code
                start_lap = lap
        else:
            if in_band is not None and start_lap is not None:
                fig.add_vrect(x0=start_lap - 0.5, x1=lap - 0.5, fillcolor=color_map[in_band], line_width=0)
                in_band = None
                start_lap = None
    if in_band is not None and start_lap is not None:
        fig.add_vrect(x0=start_lap - 0.5, x1=laps[-1] + 0.5, fillcolor=color_map[in_band], line_width=0)


def build_probability_chart(
    race_bundle: LiveRaceBundle,
    current_lap: int,
    metric: str,
    selected_drivers: list[str],
    highlight_driver: str | None,
) -> go.Figure:
    col = "win_prob" if metric == "Win Probability" else "pod_prob"
    df = race_bundle.laps_df
    fig = go.Figure()
    _add_neutralization_bands(fig, race_bundle.timeline_df)

    # Disambiguate teammates sharing a constructor color via line dash
    used_colors: dict[str, int] = {}
    for drv in selected_drivers:
        sub = df.loc[df["driver_id"] == drv].sort_values("lap_number")
        if sub.empty:
            continue
        team = str(sub["constructor_id"].iloc[0])
        base_color = constructor_color(team)
        count = used_colors.get(base_color, 0)
        used_colors[base_color] = count + 1
        dash = "solid" if count == 0 else "dot"
        is_hl = highlight_driver == drv
        width = 3.5 if is_hl else 2.2
        opacity = 1.0 if (not highlight_driver or is_hl) else 0.45

        fig.add_trace(
            go.Scatter(
                x=sub["lap_number"],
                y=sub[col] * 100.0,
                mode="lines",
                name=format_driver_short(drv),
                line=dict(color=base_color, width=width, dash=dash),
                opacity=opacity,
                hovertemplate=f"<b>{format_driver_short(drv)}</b><br>Lap %{{x}}<br>{metric}: %{{y:.1f}}%<extra></extra>",
            )
        )

    fig.add_vline(
        x=current_lap,
        line_width=2,
        line_dash="dash",
        line_color="#FFFFFF",
        annotation_text=f"Lap {current_lap}",
        annotation_position="top",
        annotation_font_color="#FFFFFF",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#121722",
        plot_bgcolor="#0E131D",
        height=340,
        margin=dict(l=45, r=20, t=32, b=36),
        xaxis=dict(title="Lap", range=[1, race_bundle.max_lap], gridcolor="#1E2636"),
        yaxis=dict(title=f"{metric} (%)", range=[0, 102], gridcolor="#1E2636"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
    )
    return fig


def build_position_trajectory_chart(
    race_bundle: LiveRaceBundle,
    current_lap: int,
    selected_drivers: list[str],
) -> go.Figure:
    df = race_bundle.laps_df
    fig = go.Figure()
    _add_neutralization_bands(fig, race_bundle.timeline_df)

    used_colors: dict[str, int] = {}
    for drv in selected_drivers:
        sub = df.loc[df["driver_id"] == drv].sort_values("lap_number")
        if sub.empty:
            continue
        team = str(sub["constructor_id"].iloc[0])
        color = constructor_color(team)
        count = used_colors.get(color, 0)
        used_colors[color] = count + 1
        short = format_driver_short(drv)

        # Actual live track position (solid)
        fig.add_trace(
            go.Scatter(
                x=sub["lap_number"],
                y=sub["lap_position"],
                mode="lines",
                name=f"{short} (Live)",
                legendgroup=drv,
                line=dict(color=color, width=2.4),
                hovertemplate=f"<b>{short} Live</b><br>Lap %{{x}}: P%{{y}}<extra></extra>",
            )
        )
        # Predicted finishing position (dashed)
        fig.add_trace(
            go.Scatter(
                x=sub["lap_number"],
                y=sub["pred_pos"],
                mode="lines",
                name=f"{short} (Pred)",
                legendgroup=drv,
                line=dict(color=color, width=1.8, dash="dash"),
                opacity=0.85,
                hovertemplate=f"<b>{short} Predicted</b><br>Lap %{{x}}: P%{{y}}<extra></extra>",
            )
        )
        # Pit-in markers
        pits = sub.loc[sub["is_pit_in_lap"] == 1]
        if not pits.empty:
            fig.add_trace(
                go.Scatter(
                    x=pits["lap_number"],
                    y=pits["lap_position"],
                    mode="markers",
                    name=f"{short} Pit",
                    legendgroup=drv,
                    showlegend=False,
                    marker=dict(symbol="star", size=9, color="#FFD100", line=dict(color="#111111", width=1)),
                    hovertemplate=f"<b>{short} PIT</b><br>Lap %{{x}} (P%{{y}})<extra></extra>",
                )
            )

        # Actual finish marker on right edge
        if race_bundle.is_classified and pd.notna(sub["final_position"].iloc[0]):
            fpos = int(sub["final_position"].iloc[0])
            fig.add_trace(
                go.Scatter(
                    x=[race_bundle.max_lap],
                    y=[fpos],
                    mode="markers",
                    showlegend=False,
                    legendgroup=drv,
                    marker=dict(symbol="diamond", size=9, color=color, line=dict(color="#FFFFFF", width=1.2)),
                    hovertemplate=f"<b>{short} Final Finish</b>: P{fpos}<extra></extra>",
                )
            )

    fig.add_vline(
        x=current_lap,
        line_width=2,
        line_dash="dash",
        line_color="#FFFFFF",
        annotation_text=f"Lap {current_lap}",
        annotation_position="top",
        annotation_font_color="#FFFFFF",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#121722",
        plot_bgcolor="#0E131D",
        height=360,
        margin=dict(l=45, r=20, t=32, b=36),
        xaxis=dict(title="Lap", range=[1, race_bundle.max_lap + 0.5], gridcolor="#1E2636"),
        yaxis=dict(title="Position (P1 at top)", autorange="reversed", dtick=2, gridcolor="#1E2636"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
    )
    return fig


def build_pit_strategy_chart(
    race_bundle: LiveRaceBundle,
    active_df: pd.DataFrame,
    current_lap: int,
    highlight_driver: str | None,
) -> go.Figure:
    """F1 tyre stint Gantt chart across the full race with Lap t predicted next pit markers."""
    stints_df = build_driver_stints(race_bundle)
    fig = go.Figure()
    if stints_df.empty:
        return fig

    _add_neutralization_bands(fig, race_bundle.timeline_df)

    # Order drivers top-to-bottom by final position (if classified) or current live position
    if race_bundle.is_classified and stints_df["final_position"].notna().any():
        order_df = (
            stints_df[["driver_id", "final_position"]]
            .drop_duplicates()
            .sort_values("final_position", na_position="last")
        )
        driver_order = order_df["driver_id"].tolist()
    else:
        driver_order = active_df.sort_values("lap_position")["driver_id"].tolist()
        for drv in stints_df["driver_id"].unique():
            if drv not in driver_order:
                driver_order.append(drv)

    driver_labels = {d: format_driver_short(d) for d in driver_order}
    seen_compounds: set[str] = set()

    for _, row in stints_df.iterrows():
        drv = str(row["driver_id"])
        comp = str(row["compound"]).upper()
        code, bg, fg = compound_badge(comp)
        start_lap = int(row["start_lap"])
        stint_laps = int(row["stint_laps"])
        end_lap = int(row["end_lap"])
        is_hl = highlight_driver == drv
        opacity = 1.0 if (not highlight_driver or is_hl) else 0.45

        show_legend = comp not in seen_compounds
        seen_compounds.add(comp)

        fig.add_trace(
            go.Bar(
                y=[driver_labels[drv]],
                x=[stint_laps],
                base=[start_lap - 0.5],
                orientation="h",
                name=comp.title(),
                legendgroup=comp,
                showlegend=show_legend,
                marker=dict(
                    color=bg,
                    opacity=opacity,
                    line=dict(color="#FFFFFF" if is_hl else "#0B0E14", width=1.6 if is_hl else 1.0),
                ),
                text=[f"{code} ({stint_laps})" if stint_laps >= 4 else code],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color=fg, size=10, family="sans-serif"),
                hovertemplate=(
                    f"<b>{html.escape(driver_labels[drv])}</b><br>"
                    f"Stint {int(row['stint_idx'])}: {comp.title()}<br>"
                    f"Laps {start_lap}–{end_lap} ({stint_laps} laps)<extra></extra>"
                ),
            )
        )

    # Overlay model's predicted next pit lap from current_lap for drivers likely to pit again
    pred_x: list[float] = []
    pred_y: list[str] = []
    pred_hover: list[str] = []
    for _, row in active_df.iterrows():
        drv = str(row["driver_id"])
        p_more = float(row["p_more_pit"])
        est_in = float(row["est_pit_in"])
        if drv in driver_labels and p_more >= 0.35 and np.isfinite(est_in):
            pred_lap = min(float(race_bundle.total_laps), current_lap + est_in)
            pred_x.append(pred_lap)
            pred_y.append(driver_labels[drv])
            pred_hover.append(
                f"<b>{driver_labels[drv]} — Predicted Next Pit</b><br>"
                f"Est. Lap ~{pred_lap:.1f} (in {est_in:.1f}L)<br>"
                f"P(More Pit): {p_more:.0%}"
            )

    if pred_x:
        fig.add_trace(
            go.Scatter(
                x=pred_x,
                y=pred_y,
                mode="markers",
                name=f"Pred. Next Pit (from L{current_lap})",
                marker=dict(
                    symbol="diamond",
                    size=10,
                    color="#22D3EE",
                    line=dict(color="#0B0E14", width=1.5),
                ),
                hovertemplate="%{text}<extra></extra>",
                text=pred_hover,
            )
        )

    fig.add_vline(
        x=current_lap,
        line_width=2,
        line_dash="dash",
        line_color="#FFFFFF",
        annotation_text=f"Lap {current_lap}",
        annotation_position="top",
        annotation_font_color="#FFFFFF",
    )

    chart_height = max(420, 24 * len(driver_order) + 90)
    fig.update_layout(
        template="plotly_dark",
        barmode="overlay",
        paper_bgcolor="#121722",
        plot_bgcolor="#0E131D",
        height=chart_height,
        margin=dict(l=110, r=20, t=38, b=36),
        xaxis=dict(title="Lap", range=[0.5, race_bundle.max_lap + 1], gridcolor="#1E2636"),
        yaxis=dict(
            categoryorder="array",
            categoryarray=list(reversed([driver_labels[d] for d in driver_order])),
            gridcolor="#1E2636",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def build_pit_radar_html(
    active_df: pd.DataFrame,
    lap_num: int,
    pit_loss_sec: float,
    highlight_driver: str | None,
    is_classified: bool,
) -> str:
    """Compact pit-stop telemetry & Head 1 pit window radar table for the current lap."""
    radar_df = active_df.sort_values(
        ["p_more_pit", "est_pit_in"], ascending=[False, True]
    ).reset_index(drop=True)
    pitting_in = [format_driver_short(str(d)) for d in active_df.loc[active_df["is_pit_in_lap"] == 1, "driver_id"]]
    pitting_out = [format_driver_short(str(d)) for d in active_df.loc[active_df["is_pit_out_lap"] == 1, "driver_id"]]

    loss_txt = f"~{pit_loss_sec:.1f}s" if pd.notna(pit_loss_sec) and np.isfinite(pit_loss_sec) else "N/A"
    in_txt = ", ".join(pitting_in) if pitting_in else "None"
    out_txt = ", ".join(pitting_out) if pitting_out else "None"

    rows_html: list[str] = []
    for _, row in radar_df.iterrows():
        drv = str(row["driver_id"])
        team = str(row["constructor_id"])
        live_pos = int(row["lap_position"])
        code, t_bg, t_fg = compound_badge(str(row["compound"]))
        tyre_age = int(row["tyre_age"])
        stops = int(row["stops_completed"])
        is_wet = int(row.get("is_wet_tyre", 0)) == 1
        mand_ok = int(row.get("mandatory_compound_satisfied", 0)) == 1
        undercut = int(row.get("rival_undercut_threat", 0)) == 1
        proj_rejoin = row.get("projected_pit_rejoin_pos", np.nan)
        p_more = float(row["p_more_pit"])
        est_in = float(row["est_pit_in"])

        comp_str = "Wet" if is_wet else ('<span class="comp-ok">2C ✓</span>' if mand_ok else '<span class="comp-req">1C !</span>')
        rejoin_str = f"P{int(round(float(proj_rejoin)))}" if pd.notna(proj_rejoin) and np.isfinite(proj_rejoin) else "—"
        uc_str = '<span class="pit-tag pit-uc">THREAT</span>' if undercut else '<span style="color:#6B7280;">—</span>'
        pred_pit_str = (
            f"~L{int(round(lap_num + est_in))} ({est_in:.1f}L)"
            if (p_more >= 0.25 and np.isfinite(est_in))
            else "No stop"
        )

        act_td = ""
        if is_classified:
            has_fut = int(row.get("has_future_pit", 0)) == 1
            act_in = row.get("laps_until_next_pit", np.nan)
            if has_fut and pd.notna(act_in) and np.isfinite(act_in):
                act_lap = int(round(lap_num + float(act_in)))
                act_td = f'<td class="ctr">L{act_lap} ({float(act_in):.0f}L)</td>'
            else:
                act_td = '<td class="ctr" style="color:#6B7280;">No stop</td>'

        cls = "hl-row" if (highlight_driver and drv == highlight_driver) else ""
        rows_html.append(
            f'<tr class="{cls}">'
            f'  <td>{_pos_badge_html(live_pos)}</td>'
            f'  <td><div class="driver-cell"><span class="team-bar" style="background:{constructor_color(team)};"></span>'
            f'      <span class="driver-name">{html.escape(format_driver_short(drv))}</span></div></td>'
            f'  <td class="ctr"><span class="tyre-pill" style="background:{t_bg};color:{t_fg};">{html.escape(code)}</span> {tyre_age}L</td>'
            f'  <td class="ctr">{stops}</td>'
            f'  <td class="ctr">{comp_str}</td>'
            f'  <td class="ctr">{rejoin_str}</td>'
            f'  <td class="ctr">{uc_str}</td>'
            f'  <td class="num">{_prob_bar_html(p_more, "#06B6D4")}</td>'
            f'  <td class="ctr">{pred_pit_str}</td>'
            f'  {act_td}'
            f'</tr>'
        )

    act_th = '<th class="ctr">Actual Next Pit</th>' if is_classified else ""
    return f"""
    <div class="tower-card" style="margin-top:10px;">
        <div class="tower-header">
            <span class="tower-title">🔧 Pit Window Radar · Lap {lap_num}</span>
            <span class="tower-subtitle">Est. Pit Loss: {loss_txt} · Boxing: {html.escape(in_txt)} · Out-Lap: {html.escape(out_txt)}</span>
        </div>
        <table class="tower-table">
            <thead>
                <tr>
                    <th>Live</th>
                    <th>Driver</th>
                    <th class="ctr">Tyre</th>
                    <th class="ctr">Stops</th>
                    <th class="ctr">Rule</th>
                    <th class="ctr">Rejoin</th>
                    <th class="ctr">Undercut</th>
                    <th class="num">P(More Pit)</th>
                    <th class="ctr">Pred Next Pit</th>
                    {act_th}
                </tr>
            </thead>
            <tbody>{''.join(rows_html)}</tbody>
        </table>
    </div>
    """


def build_accuracy_chart(race_bundle: LiveRaceBundle, current_lap: int) -> go.Figure:
    tl = race_bundle.timeline_df
    fig = go.Figure()
    _add_neutralization_bands(fig, tl)

    fig.add_trace(
        go.Scatter(
            x=tl["lap_number"],
            y=tl["mae_model"],
            mode="lines",
            name="Model MAE (lower is better)",
            line=dict(color="#E10600", width=2.8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=tl["lap_number"],
            y=tl["mae_live"],
            mode="lines",
            name="Live Order Baseline MAE",
            line=dict(color="#94A3B8", width=2.0, dash="dot"),
        )
    )
    fig.add_vline(
        x=current_lap,
        line_width=2,
        line_dash="dash",
        line_color="#FFFFFF",
        annotation_text=f"Lap {current_lap}",
        annotation_position="top",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#121722",
        plot_bgcolor="#0E131D",
        height=320,
        margin=dict(l=45, r=20, t=32, b=36),
        xaxis=dict(title="Lap", range=[1, race_bundle.max_lap], gridcolor="#1E2636"),
        yaxis=dict(title="Position MAE (places)", gridcolor="#1E2636"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
    )
    return fig


# --- Pre-Race Two-Sided View (Model A / A+) ---------------------------------

def render_pre_race_view(
    model_version: str,
    model_label: str,
    year: int,
    race_meta: dict[str, Any],
) -> None:
    df_year = cached_model_a_year(year, model_version)
    race_df = df_year.loc[df_year["session_key"] == race_meta["session_key"]].reset_index(drop=True)
    if race_df.empty:
        st.warning("No pre-race data found for this race.")
        return

    bundle = cached_static_bundle(model_version)
    pred_df = predict_pre_race(race_df, bundle, model_version)

    drivers = sorted(pred_df["driver_id"].unique().tolist())
    hl_driver = st.sidebar.selectbox(
        "Highlight Driver",
        options=["(None)"] + drivers,
        format_func=lambda x: x if x == "(None)" else format_driver_short(x),
    )
    highlight = None if hl_driver == "(None)" else hl_driver

    is_classified = bool(pred_df["final_position"].notna().any())
    grid_order = pred_df.sort_values("grid_position").reset_index(drop=True)
    pred_order = pred_df.sort_values("pred_pos").reset_index(drop=True)
    top_win = pred_df.sort_values("win_prob", ascending=False).iloc[0]

    # Banner
    split_tag = "TRAINING DATA" if config.is_train_year(year) else "OUT-OF-SAMPLE EVAL"
    _render_html(
        f"""
        <div class="race-banner">
            <div>
                <div class="race-title">{html.escape(race_meta['display_name'])} · {year}</div>
                <div class="race-sub">{html.escape(race_meta['session_key'])} · Pre-Race Forecast ({html.escape(model_label)})</div>
            </div>
            <div class="pill-row">
                <span class="meta-pill">{split_tag}</span>
                <span class="meta-pill">PRE-RACE GRID</span>
                <span class="meta-pill">{len(pred_df)} Drivers</span>
            </div>
        </div>
        """
    )

    # KPIs
    actual_winner_txt = "Unclassified"
    metrics_txt = "N/A"
    if is_classified:
        act_order = pred_df.sort_values("final_position").reset_index(drop=True)
        actual_winner_txt = format_driver_short(str(act_order.iloc[0]["driver_id"]))
        rho = float(spearmanr(pred_df["pred_pos"], pred_df["final_position"]).statistic)
        mae = float(mean_absolute_error(pred_df["final_position"], pred_df["pred_pos"]))
        pod_ov = len(set(pred_order.head(3)["driver_id"]) & set(act_order.head(3)["driver_id"]))
        metrics_txt = f"ρ = {rho:.3f} · MAE = {mae:.2f} · Pod {pod_ov}/3"

    _render_html(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Pole Position</div>
                <div class="kpi-val">{html.escape(format_driver_short(str(grid_order.iloc[0]['driver_id'])))}</div>
                <div class="kpi-sub">{html.escape(str(grid_order.iloc[0]['constructor_id']).title())}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Predicted Winner</div>
                <div class="kpi-val">{html.escape(format_driver_short(str(pred_order.iloc[0]['driver_id'])))}</div>
                <div class="kpi-sub">Highest P(Win): {html.escape(format_driver_short(str(top_win['driver_id'])))} ({top_win['win_prob']:.1%})</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Actual Winner</div>
                <div class="kpi-val">{html.escape(actual_winner_txt)}</div>
                <div class="kpi-sub">Post-race classification</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Pre-Race Accuracy</div>
                <div class="kpi-val">{html.escape(metrics_txt)}</div>
                <div class="kpi-sub">Ranker vs Actual Result</div>
            </div>
        </div>
        """
    )

    # Two-sided layout: Actual Result / Starting Grid (left) vs Model Prediction (right)
    left_col, right_col = st.columns(2, gap="medium")

    left_rows: list[str] = []
    left_source = pred_df.sort_values("final_position" if is_classified else "grid_position").reset_index(drop=True)
    left_title = "🏁 Actual Race Classification" if is_classified else "🚦 Starting Grid"
    for _, row in left_source.iterrows():
        drv = str(row["driver_id"])
        team = str(row["constructor_id"])
        pos = int(row["final_position"]) if (is_classified and pd.notna(row["final_position"])) else int(row["grid_position"])
        gpos = int(row["grid_position"])
        cls = "hl-row" if (highlight and drv == highlight) else ("podium-row" if pos <= 3 else "")
        left_rows.append(
            f'<tr class="{cls}">'
            f'  <td>{_pos_badge_html(pos)}</td>'
            f'  <td><div class="driver-cell"><span class="team-bar" style="background:{constructor_color(team)};"></span>'
            f'      <div><div class="driver-name">{html.escape(format_driver_short(drv))}</div>'
            f'      <div class="team-sub">{html.escape(team.title())}</div></div></div></td>'
            f'  <td class="ctr">G{gpos}</td>'
            f'  <td class="ctr">{_delta_html(gpos - pos) if is_classified else "—"}</td>'
            f'  <td class="num">{html.escape(str(row["status"])) if is_classified else "Pre-race"}</td>'
            f'</tr>'
        )

    right_rows: list[str] = []
    for _, row in pred_order.iterrows():
        drv = str(row["driver_id"])
        team = str(row["constructor_id"])
        ppos = int(row["pred_pos"])
        gpos = int(row["grid_position"])
        cls = "hl-row" if (highlight and drv == highlight) else ("podium-row" if ppos <= 3 else "")
        act_td = ""
        if is_classified and pd.notna(row["final_position"]):
            fpos = int(row["final_position"])
            err = abs(ppos - fpos)
            acls = "actual-tag actual-exact" if err == 0 else ("actual-tag actual-close" if err <= 1 else "actual-tag")
            act_td = f'<td class="ctr"><span class="{acls}">{"✓ " if err == 0 else ""}P{fpos}</span></td>'
        right_rows.append(
            f'<tr class="{cls}">'
            f'  <td>{_pos_badge_html(ppos)}</td>'
            f'  <td><div class="driver-cell"><span class="team-bar" style="background:{constructor_color(team)};"></span>'
            f'      <div><div class="driver-name">{html.escape(format_driver_short(drv))}</div>'
            f'      <div class="team-sub">Grid P{gpos}</div></div></div></td>'
            f'  <td class="ctr">{_delta_html(gpos - ppos)}</td>'
            f'  <td class="num">{_prob_bar_html(float(row["win_prob"]), "#E10600")}</td>'
            f'  <td class="num">{_prob_bar_html(float(row["pod_prob"]), "#3B82F6")}</td>'
            f'  {act_td}'
            f'</tr>'
        )

    with left_col:
        _render_html(
            f"""
            <div class="tower-card">
                <div class="tower-header">
                    <span class="tower-title">{left_title}</span>
                    <span class="tower-subtitle">{year} · {html.escape(race_meta['display_name'])}</span>
                </div>
                <table class="tower-table">
                    <thead><tr><th>Pos</th><th>Driver</th><th class="ctr">Grid</th><th class="ctr">Δ Grid</th><th class="num">Status</th></tr></thead>
                    <tbody>{''.join(left_rows)}</tbody>
                </table>
            </div>
            """
        )

    with right_col:
        act_th = '<th class="ctr">Actual</th>' if is_classified else ""
        _render_html(
            f"""
            <div class="tower-card">
                <div class="tower-header">
                    <span class="tower-title">🤖 {html.escape(model_label)} Forecast</span>
                    <span class="tower-subtitle">Pre-race win & podium probabilities</span>
                </div>
                <table class="tower-table">
                    <thead><tr><th>Pred</th><th>Driver</th><th class="ctr">vs Grid</th><th class="num">P(Win)</th><th class="num">P(Podium)</th>{act_th}</tr></thead>
                    <tbody>{''.join(right_rows)}</tbody>
                </table>
            </div>
            """
        )


# --- Main App ---------------------------------------------------------------

def main() -> None:
    st.sidebar.markdown("## F1nishLine")
    st.sidebar.caption("Two-sided live race telemetry vs ML forecasts")

    model_options = {
        "Model B · Live Lap-by-Lap (Instant)": "b",
        "Model C · Expanding-Window Live": "c",
        "Model A+ · Pre-Race Enriched": "a+",
        "Model A · Pre-Race Baseline": "a",
    }
    model_label = st.sidebar.selectbox("Model", list(model_options.keys()), index=0)
    model_version = model_options[model_label]

    # Discover available seasons from master dataset (fast, ~90ms cached)
    df_master = cached_model_c_master()
    all_years = sorted(df_master["year"].unique().tolist(), reverse=True)
    # Model C is restricted to post-training seasons (2025+)
    available_years = (
        [y for y in all_years if y > config.TRAIN_LAST_YEAR]
        if model_version == "c"
        else all_years
    )
    if not available_years:
        st.error(f"No seasons after {config.TRAIN_LAST_YEAR} found for Model C.")
        return

    def _season_format(y: int) -> str:
        if config.is_train_year(y):
            return f"{y} (Training data)"
        return f"{y} (Test data)"

    saved_year = st.session_state.get("selected_season_year")
    if saved_year in available_years:
        st.session_state["season_selector"] = saved_year
    else:
        st.session_state["selected_season_year"] = available_years[0]
        st.session_state["season_selector"] = available_years[0]

    def _on_season_change() -> None:
        st.session_state["selected_season_year"] = st.session_state["season_selector"]

    year = st.sidebar.selectbox(
        "Season",
        available_years,
        key="season_selector",
        format_func=_season_format,
        on_change=_on_season_change,
        help=(
            f"Models A, A+, and B are trained on fixed {config.TRAIN_FIRST_YEAR}–{config.TRAIN_LAST_YEAR} data "
            f"(in-sample for those seasons). Model C trains on {config.TRAIN_FIRST_YEAR}–{config.TRAIN_LAST_YEAR} "
            f"plus earlier {config.TRAIN_LAST_YEAR + 1}+ races strictly before each selected GP, and is enabled "
            f"for {config.TRAIN_LAST_YEAR + 1}+ seasons."
        ),
    )
    st.session_state["selected_season_year"] = year

    if model_version == "c":
        st.sidebar.caption(
            f"ℹ️ Model C is enabled for {config.TRAIN_LAST_YEAR + 1}+ races only "
            f"(use Model B for {config.TRAIN_FIRST_YEAR}–{config.TRAIN_LAST_YEAR})."
        )
    elif config.is_train_year(year):
        st.sidebar.caption(
            f"ℹ️ {year} is part of the {config.TRAIN_FIRST_YEAR}–{config.TRAIN_LAST_YEAR} training data for this model."
        )

    # Race list for the selected season
    if model_version == "b":
        df_season = cached_model_b_year(year)
        races = list_races_in_df(df_season)
    elif model_version == "c":
        df_season = df_master.loc[df_master["year"] == year]
        races = list_races_in_df(df_season)
    else:
        df_season = cached_model_a_year(year, model_version)
        races = list_races_in_df(df_season)

    if not races:
        st.error(f"No races found for {year} under {model_label}.")
        return

    cached_c_sessions = find_cached_model_c_sessions(df_master) if model_version == "c" else set()
    race_by_key = {r["session_key"]: r for r in races}
    race_keys = [r["session_key"] for r in races]

    def _race_format(sk: str) -> str:
        r = race_by_key[sk]
        if model_version == "c" and sk in cached_c_sessions:
            return f"⚡ {r['display_name']} (cached)"
        return r["display_name"]

    # Preserve selected race across reruns (including when Model C finishes fitting and its label changes to cached)
    saved_key = st.session_state.get("selected_race_key")
    if saved_key in race_by_key:
        st.session_state["gp_selector"] = saved_key
    else:
        default_key = race_keys[0]
        if model_version == "c":
            for rk in race_keys:
                if rk in cached_c_sessions:
                    default_key = rk
                    break
        st.session_state["selected_race_key"] = default_key
        st.session_state["gp_selector"] = default_key

    def _on_race_change() -> None:
        st.session_state["selected_race_key"] = st.session_state["gp_selector"]

    session_key = st.sidebar.selectbox(
        "Grand Prix",
        options=race_keys,
        key="gp_selector",
        format_func=_race_format,
        on_change=_on_race_change,
    )
    st.session_state["selected_race_key"] = session_key
    race_meta = race_by_key[session_key]

    st.sidebar.divider()

    # Reset lap / playback state whenever race or model changes
    race_state_key = f"{model_version}:{session_key}"
    if st.session_state.get("active_race_key") != race_state_key:
        st.session_state["active_race_key"] = race_state_key
        st.session_state["current_lap"] = 1
        st.session_state["is_playing"] = False

    # Pre-race models branch
    if model_version in ("a", "a+"):
        render_pre_race_view(model_version, model_label.split(" · ")[0], year, race_meta)
        return

    # Model C: guard uncached races behind an explicit Train button
    decay = DEFAULT_DECAY_PER_SEASON
    save_c_disk = True
    if model_version == "c":
        with st.sidebar.expander("Model C Settings", expanded=False):
            decay = st.slider(
                "Season Decay Rate",
                min_value=0.0,
                max_value=0.8,
                value=float(DEFAULT_DECAY_PER_SEASON),
                step=0.05,
                help="Exponential decay per season for historical race weighting.",
            )
            save_c_disk = st.checkbox(
                "Save fitted bundle to disk cache",
                value=True,
                help="Writes to models/model_c_cache/ (no file limit). Uncheck to keep in RAM only.",
            )

        try:
            is_disk_cached, expected_path = check_model_c_cache_exact(
                df_master,
                session_key,
                decay_per_season=decay,
            )
        except ValueError as exc:
            st.warning(str(exc))
            return

        ready_set: set[str] = st.session_state.setdefault("model_c_ready_keys", set())
        c_run_id = f"{session_key}:{decay:.2f}"
        if not is_disk_cached and c_run_id not in ready_set:
            _render_html(
                f"""
                <div class="race-banner">
                    <div>
                        <div class="race-title">{html.escape(race_meta['display_name'])} · {year}</div>
                        <div class="race-sub">Model C Expanding-Window Cutoff · Not yet cached on disk</div>
                    </div>
                    <div class="pill-row">
                        <span class="meta-pill">17 LightGBM models · ~30–60s fit</span>
                    </div>
                </div>
                """
            )
            st.info(
                "Model C trains strictly on races prior to this Grand Prix (zero future leakage). "
                "This race isn't in `models/model_c_cache/` yet — click below to fit it once "
                "(kept in memory for instant lap scrubbing), or pick a **⚡ cached** race in the sidebar."
            )
            if st.button("🚀 Fit Model C for this race", type="primary"):
                with st.spinner("Training Model C (Head 1 pit timing + Head 2 ranker/win/podium)..."):
                    cached_model_c_fit(session_key, decay, save_c_disk)
                ready_set.add(c_run_id)
                st.rerun()
            return

    # Load full-race predictions in one vectorized call (~150ms)
    race_bundle = cached_live_race_predictions(
        model_version=model_version,
        year=year,
        session_key=session_key,
        decay_per_season=decay,
        save_to_disk=save_c_disk,
    )

    # Sidebar driver highlighter + playback speed
    all_drivers = (
        race_bundle.laps_df.sort_values(["lap_number", "lap_position"])
        .groupby("driver_id", as_index=False)
        .first()
        .sort_values("lap_position")["driver_id"]
        .tolist()
    )
    hl_choice = st.sidebar.selectbox(
        "Highlight Driver (Both Sides)",
        options=["(None)"] + all_drivers,
        format_func=lambda d: d if d == "(None)" else format_driver_short(d),
    )
    highlight_driver = None if hl_choice == "(None)" else hl_choice

    play_interval = st.sidebar.select_slider(
        "Playback Speed",
        options=[0.4, 0.8, 1.2, 2.0],
        value=0.8,
        format_func=lambda s: f"{s:.1f}s / lap",
    )

    if model_version == "c" and race_bundle.metadata:
        meta = race_bundle.metadata
        st.sidebar.caption(
            f"Cutoff: {meta.get('n_train_races', '?')} prior races "
            f"({meta.get('first_train_session', '?')} → {meta.get('last_train_session', '?')})"
        )

    # Clamp current lap
    st.session_state["current_lap"] = max(1, min(int(st.session_state.get("current_lap", 1)), race_bundle.max_lap))
    run_every = play_interval if st.session_state.get("is_playing", False) else None

    @st.fragment(run_every=run_every)
    def render_live_timeline_fragment() -> None:
        # Advance lap automatically while playing
        if st.session_state.get("is_playing", False):
            nxt = int(st.session_state["current_lap"]) + 1
            if nxt > race_bundle.max_lap:
                st.session_state["is_playing"] = False
                st.rerun()
            else:
                st.session_state["current_lap"] = nxt

        lap_num = int(st.session_state["current_lap"])
        tl_row = race_bundle.timeline_df.loc[race_bundle.timeline_df["lap_number"] == lap_num].iloc[0]
        active_df, retired_df = get_lap_snapshot(race_bundle, lap_num)

        # --- Race Banner ---
        st_label, st_bg, st_fg = TRACK_STATUS_STYLES.get(
            str(tl_row["track_status"]),
            (str(tl_row["track_status"]), "#374151", "#FFFFFF"),
        )
        rain_str = "🌧️ WET" if int(tl_row["rainfall"]) > 0 else "☀️ DRY"
        temp_str = (
            f"Track {tl_row['track_temp']:.0f}°C · Air {tl_row['air_temp']:.0f}°C"
            if pd.notna(tl_row["track_temp"]) and pd.notna(tl_row["air_temp"])
            else "Temp N/A"
        )
        pit_loss_val = tl_row.get("pit_loss_sec", np.nan)
        pit_loss_pill = (
            f'<span class="meta-pill">⏱️ Pit Loss ~{float(pit_loss_val):.1f}s</span>'
            if pd.notna(pit_loss_val) and np.isfinite(pit_loss_val)
            else ""
        )
        n_pits_now = int(tl_row.get("n_pits", 0))
        pit_now_pill = (
            f'<span class="status-pill" style="background:#E10600;color:#FFFFFF;">🔧 {n_pits_now} BOXING</span>'
            if n_pits_now > 0
            else ""
        )
        progress_pct = (lap_num / max(race_bundle.total_laps, 1)) * 100.0
        short_model = "Model B" if model_version == "b" else "Model C"

        _render_html(
            f"""
            <div class="race-banner">
                <div>
                    <div class="race-title">{html.escape(race_meta['display_name'])} · {year}</div>
                    <div class="race-sub">{html.escape(session_key)} · {short_model} · Lap {lap_num}/{race_bundle.total_laps} ({progress_pct:.0f}%)</div>
                </div>
                <div class="pill-row">
                    <span class="status-pill" style="background:{st_bg};color:{st_fg};">{html.escape(st_label)}</span>
                    {pit_now_pill}
                    {pit_loss_pill}
                    <span class="meta-pill">{rain_str}</span>
                    <span class="meta-pill">{html.escape(temp_str)}</span>
                    <span class="meta-pill">{int(tl_row['n_active'])} Running</span>
                </div>
            </div>
            """
        )

        # --- Event Timeline Bar ---
        _render_html(build_event_timeline_html(race_bundle.timeline_df, lap_num))

        # --- Playback Controls & Lap Slider ---
        def _set_lap(target_lap: int) -> None:
            clamped = max(1, min(race_bundle.max_lap, int(target_lap)))
            st.session_state["current_lap"] = clamped
            st.session_state["lap_slider_widget"] = clamped
            st.session_state["is_playing"] = False

        def _on_slider_change() -> None:
            st.session_state["current_lap"] = int(st.session_state["lap_slider_widget"])
            st.session_state["is_playing"] = False

        st.session_state["lap_slider_widget"] = lap_num

        c_start, c_prev, c_play, c_next, c_end, c_slider = st.columns([0.65, 0.7, 0.95, 0.7, 0.65, 6.35])
        with c_start:
            st.button(
                "⏮",
                width="stretch",
                help="Lap 1",
                on_click=_set_lap,
                args=(1,),
            )
        with c_prev:
            st.button(
                "◀ -1",
                width="stretch",
                disabled=lap_num <= 1,
                on_click=_set_lap,
                args=(lap_num - 1,),
            )
        with c_play:
            is_playing = bool(st.session_state.get("is_playing", False))
            if st.button(
                "⏸ Pause" if is_playing else "▶ Play",
                width="stretch",
                type="primary" if is_playing else "secondary",
            ):
                if not is_playing and lap_num >= race_bundle.max_lap:
                    st.session_state["current_lap"] = 1
                    st.session_state["lap_slider_widget"] = 1
                st.session_state["is_playing"] = not is_playing
                st.rerun()
        with c_next:
            st.button(
                "+1 ▶",
                width="stretch",
                disabled=lap_num >= race_bundle.max_lap,
                on_click=_set_lap,
                args=(lap_num + 1,),
            )
        with c_end:
            st.button(
                "⏭",
                width="stretch",
                help="Final lap",
                on_click=_set_lap,
                args=(race_bundle.max_lap,),
            )
        with c_slider:
            st.slider(
                "Lap",
                min_value=1,
                max_value=race_bundle.max_lap,
                key="lap_slider_widget",
                label_visibility="collapsed",
                on_change=_on_slider_change,
            )

        # --- KPI Summary Strip ---
        live_leader = active_df.iloc[0]
        pred_order = active_df.sort_values("pred_pos").reset_index(drop=True)
        top_win = active_df.sort_values("win_prob", ascending=False).iloc[0]

        if race_bundle.is_classified:
            act_winner_row = race_bundle.driver_last_lap.sort_values("final_position").iloc[0]
            actual_winner_val = format_driver_short(str(act_winner_row["driver_id"]))
            actual_winner_sub = f"{str(act_winner_row['constructor_id']).title()} · Grid P{int(act_winner_row['grid_position'])}"
            rho_m = tl_row["rho_model"]
            mae_m = tl_row["mae_model"]
            mae_l = tl_row["mae_live"]
            pod_ov = int(tl_row["pod_overlap"]) if pd.notna(tl_row["pod_overlap"]) else 0
            acc_val = f"MAE {mae_m:.2f} (Live {mae_l:.2f})" if pd.notna(mae_m) else "N/A"
            acc_sub = f"Spearman ρ = {rho_m:.3f} · Podium {pod_ov}/3" if pd.notna(rho_m) else ""
        else:
            actual_winner_val = "Unclassified"
            actual_winner_sub = "Race not yet finished"
            acc_val = "Live Forecast"
            acc_sub = "No final result yet"

        _render_html(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Live Leader (Lap {lap_num})</div>
                    <div class="kpi-val">{html.escape(format_driver_short(str(live_leader['driver_id'])))}</div>
                    <div class="kpi-sub">{html.escape(str(live_leader['compound']).title())} ({int(live_leader['tyre_age'])}L) · {int(live_leader['stops_completed'])} stop(s)</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">{short_model} Predicted Winner</div>
                    <div class="kpi-val">{html.escape(format_driver_short(str(pred_order.iloc[0]['driver_id'])))}</div>
                    <div class="kpi-sub">Top P(Win): {html.escape(format_driver_short(str(top_win['driver_id'])))} ({top_win['win_prob']:.1%})</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Actual Winner</div>
                    <div class="kpi-val">{html.escape(actual_winner_val)}</div>
                    <div class="kpi-sub">{html.escape(actual_winner_sub)}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Accuracy at Lap {lap_num}</div>
                    <div class="kpi-val">{html.escape(acc_val)}</div>
                    <div class="kpi-sub">{html.escape(acc_sub)}</div>
                </div>
            </div>
            """
        )

        # --- TWO-SIDED TIMING TOWERS ---
        col_left, col_right = st.columns(2, gap="medium")
        with col_left:
            _render_html(
                build_actual_tower_html(
                    active_df=active_df,
                    retired_df=retired_df,
                    lap_num=lap_num,
                    total_laps=race_bundle.total_laps,
                    highlight_driver=highlight_driver,
                    is_classified=race_bundle.is_classified,
                )
            )
        with col_right:
            _render_html(
                build_prediction_tower_html(
                    active_df=active_df,
                    retired_df=retired_df,
                    lap_num=lap_num,
                    model_label=short_model,
                    highlight_driver=highlight_driver,
                    is_classified=race_bundle.is_classified,
                )
            )

        # --- SYNCHRONIZED FULL-RACE TIMELINE CHARTS ---
        st.markdown("#### 📈 Full-Race Timelines & Pit Strategy (Synced to Current Lap)")
        default_contenders = (
            race_bundle.laps_df.groupby("driver_id")["win_prob"]
            .max()
            .sort_values(ascending=False)
            .head(5)
            .index.tolist()
        )
        if highlight_driver and highlight_driver not in default_contenders:
            default_contenders = [highlight_driver] + default_contenders[:4]

        tab_prob, tab_pit, tab_pos, tab_acc = st.tabs(
            [
                "Win & Podium Probabilities",
                "🔧 Pit Strategy & Stints",
                "Live vs Predicted Position",
                "Accuracy Over Race",
            ]
        )

        with tab_prob:
            c1, c2 = st.columns([1.4, 3.6])
            with c1:
                prob_metric = st.segmented_control(
                    "Metric",
                    options=["Win Probability", "Podium Probability"],
                    default="Win Probability",
                    label_visibility="collapsed",
                ) or "Win Probability"
            with c2:
                prob_drivers = st.multiselect(
                    "Drivers",
                    options=all_drivers,
                    default=default_contenders,
                    format_func=format_driver_short,
                    label_visibility="collapsed",
                    key=f"prob_drvs_{session_key}",
                )
            fig_prob = build_probability_chart(
                race_bundle=race_bundle,
                current_lap=lap_num,
                metric=prob_metric,
                selected_drivers=prob_drivers or default_contenders,
                highlight_driver=highlight_driver,
            )
            st.plotly_chart(fig_prob, width="stretch", config={"displayModeBar": False})

        with tab_pit:
            st.caption(
                "Horizontal bars show actual tyre stints across the race; cyan ◆ markers show each active driver's "
                f"predicted next pit lap from **Lap {lap_num}** (for drivers with P(More Pit) ≥ 35%)."
            )
            fig_pit = build_pit_strategy_chart(
                race_bundle=race_bundle,
                active_df=active_df,
                current_lap=lap_num,
                highlight_driver=highlight_driver,
            )
            st.plotly_chart(fig_pit, width="stretch", config={"displayModeBar": False})
            _render_html(
                build_pit_radar_html(
                    active_df=active_df,
                    lap_num=lap_num,
                    pit_loss_sec=float(pit_loss_val) if pd.notna(pit_loss_val) else np.nan,
                    highlight_driver=highlight_driver,
                    is_classified=race_bundle.is_classified,
                )
            )

        with tab_pos:
            pos_default = [highlight_driver] if highlight_driver else default_contenders[:3]
            pos_drivers = st.multiselect(
                "Compare drivers (solid = live position, dashed = predicted finish, ★ = pit stop)",
                options=all_drivers,
                default=pos_default,
                format_func=format_driver_short,
                key=f"pos_drvs_{session_key}",
            )
            fig_pos = build_position_trajectory_chart(
                race_bundle=race_bundle,
                current_lap=lap_num,
                selected_drivers=pos_drivers or pos_default,
            )
            st.plotly_chart(fig_pos, width="stretch", config={"displayModeBar": False})

        with tab_acc:
            if not race_bundle.is_classified:
                st.info("Accuracy curve will appear once this race has a final classification.")
            else:
                fig_acc = build_accuracy_chart(race_bundle, current_lap=lap_num)
                st.plotly_chart(fig_acc, width="stretch", config={"displayModeBar": False})

    render_live_timeline_fragment()


if __name__ == "__main__":
    main()
