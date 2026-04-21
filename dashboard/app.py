from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

from db.repository import (
    get_alerts_today,
    get_buzz_history,
    get_latest_buzz_scores,
    get_latest_signals,
    get_latest_signals_per_ticker,
    get_recent_mentions,
)

st.set_page_config(
    page_title="SenTrade",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp { background-color: #0f1117; }
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1e2130, #252a3a);
    border: 1px solid #2e3347; border-radius: 12px; padding: 16px 20px;
}
div[data-testid="metric-container"] label {
    color: #8b9ab0 !important; font-size: 0.78rem !important;
    text-transform: uppercase; letter-spacing: 0.08em;
}
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color: #e2e8f0 !important; font-size: 1.6rem !important; font-weight: 700;
}
.badge-buy    { background:#16a34a22; color:#4ade80; border:1px solid #16a34a; border-radius:6px; padding:3px 10px; font-weight:700; font-size:0.8rem; }
.badge-sell   { background:#dc262622; color:#f87171; border:1px solid #dc2626; border-radius:6px; padding:3px 10px; font-weight:700; font-size:0.8rem; }
.badge-watch  { background:#d9770622; color:#fb923c; border:1px solid #d97706; border-radius:6px; padding:3px 10px; font-weight:700; font-size:0.8rem; }
.badge-hold   { background:#33415522; color:#94a3b8; border:1px solid #334155; border-radius:6px; padding:3px 10px; font-weight:700; font-size:0.8rem; }
.badge-high   { background:#7c3aed22; color:#c4b5fd; border:1px solid #7c3aed; border-radius:6px; padding:2px 8px; font-size:0.72rem; }
.badge-medium { background:#0369a122; color:#7dd3fc; border:1px solid #0369a1; border-radius:6px; padding:2px 8px; font-size:0.72rem; }
.badge-low    { background:#33415522; color:#94a3b8; border:1px solid #334155; border-radius:6px; padding:2px 8px; font-size:0.72rem; }
.section-header {
    font-size: 1.05rem; font-weight: 700; color: #e2e8f0;
    letter-spacing: 0.04em; text-transform: uppercase;
    padding: 6px 0 10px 0; border-bottom: 1px solid #2e3347; margin-bottom: 16px;
}
.mention-card {
    background: #1a1f2e; border: 1px solid #2e3347;
    border-radius: 10px; padding: 12px 16px; margin-bottom: 10px;
}
hr { border-color: #2e3347 !important; }
section[data-testid="stSidebar"] { background-color: #0d1018; }
section[data-testid="stSidebar"] .stMarkdown { color: #94a3b8; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=3600)
def load_config():
    path = Path(__file__).parent.parent / "config" / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def sentiment_label(score):
    if score is None:
        return "—"
    if score > 0.2:
        return "🟢 Positive"
    if score < -0.2:
        return "🔴 Negative"
    return "🟡 Neutral"


def signal_badge(signal):
    cls = {"BUY": "badge-buy", "SELL": "badge-sell",
           "WATCH": "badge-watch", "HOLD": "badge-hold"}.get(signal, "badge-hold")
    icon = {"BUY": "▲", "SELL": "▼", "WATCH": "◉", "HOLD": "—"}.get(signal, "—")
    return f'<span class="{cls}">{icon} {signal}</span>'


def confidence_badge(conf):
    cls = {"HIGH": "badge-high", "MEDIUM": "badge-medium",
           "LOW": "badge-low"}.get(conf, "badge-low")
    return f'<span class="{cls}">{conf}</span>'


def delta_str(delta):
    if delta is None:
        return "—"
    sign = "+" if delta >= 0 else ""
    color = "#4ade80" if delta > 0 else ("#f87171" if delta < 0 else "#94a3b8")
    return f'<span style="color:{color};font-weight:700">{sign}{round(delta, 3)}</span>'


def run_dashboard():
    st.markdown('<meta http-equiv="refresh" content="300">', unsafe_allow_html=True)

    config = load_config()
    indian = config["watchlist"].get("indian", [])
    us = config["watchlist"].get("us", [])

    buzz_scores = get_latest_buzz_scores(limit=25)
    get_alerts_today()
    mentions = get_recent_mentions(limit=50)
    latest_sigs = get_latest_signals_per_ticker()
    all_sigs = get_latest_signals(limit=200)

    buy_count = sum(1 for s in latest_sigs if s["signal"] == "BUY")
    sell_count = sum(1 for s in latest_sigs if s["signal"] == "SELL")
    watch_count = sum(1 for s in latest_sigs if s["signal"] == "WATCH")
    total_articles = sum(b.get("mention_count", 0) for b in buzz_scores)

    # Header
    st.markdown("""
        <div style="display:flex;align-items:center;gap:14px;padding:8px 0 4px 0">
            <span style="font-size:2.2rem">📡</span>
            <div>
                <div style="font-size:1.9rem;font-weight:800;color:#e2e8f0;letter-spacing:-0.5px">SenTrade</div>
                <div style="font-size:0.82rem;color:#64748b">Real-time Stock Sentiment & Signal Engine · Powered by FinBERT</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # Metric cards
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.metric("Tickers Tracked", len(indian) + len(us))
    with c2:
        st.metric("Articles Parsed", total_articles)
    with c3:
        st.metric("BUY Signals", buy_count)
    with c4:
        st.metric("SELL Signals", sell_count)
    with c5:
        st.metric("WATCH Signals", watch_count)
    with c6:
        st.metric("Last Updated", datetime.now().strftime("%I:%M %p"))

    st.markdown("<hr>", unsafe_allow_html=True)

    # Signal table
    st.markdown('<div class="section-header">🚨 Signal Engine — Live Signals</div>', unsafe_allow_html=True)
    if latest_sigs:
        rows_html = ""
        for s in latest_sigs:
            dv = round(s["delta"], 3) if s["delta"] is not None else None
            rows_html += f"""
            <tr style="border-bottom:1px solid #2e3347">
              <td style="padding:10px 14px;color:#e2e8f0;font-weight:700">{s['ticker']}</td>
              <td style="padding:10px 14px">{signal_badge(s['signal'])}</td>
              <td style="padding:10px 14px">{confidence_badge(s['confidence'])}</td>
              <td style="padding:10px 14px;color:#94a3b8">{round(s['sentiment_now'],3) if s['sentiment_now'] else '—'}</td>
              <td style="padding:10px 14px">{delta_str(dv)}</td>
              <td style="padding:10px 14px;color:#94a3b8">{s['articles_count']}</td>
              <td style="padding:10px 14px;color:#4b5563;font-size:0.8rem">{str(s['timestamp'])[:16]}</td>
            </tr>"""

        st.markdown(f"""
        <div style="overflow-x:auto;border-radius:12px;border:1px solid #2e3347">
        <table style="width:100%;border-collapse:collapse;background:#1a1f2e">
          <thead>
            <tr style="background:#252a3a;border-bottom:2px solid #2e3347">
              <th style="padding:10px 14px;text-align:left;color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em">Ticker</th>
              <th style="padding:10px 14px;text-align:left;color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em">Signal</th>
              <th style="padding:10px 14px;text-align:left;color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em">Confidence</th>
              <th style="padding:10px 14px;text-align:left;color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em">Sentiment</th>
              <th style="padding:10px 14px;text-align:left;color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em">Delta (2h)</th>
              <th style="padding:10px 14px;text-align:left;color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em">Articles</th>
              <th style="padding:10px 14px;text-align:left;color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em">Updated</th>
            </tr>
          </thead>
          <tbody>{rows_html}</tbody>
        </table>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("No signals yet — waiting for first pipeline run.")

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)

    # Buzz chart + sentiment pie
    left_col, right_col = st.columns([3, 2])

    with left_col:
        st.markdown('<div class="section-header">📊 Top 10 Buzz Scores</div>', unsafe_allow_html=True)
        if buzz_scores:
            df = pd.DataFrame(buzz_scores[:10])
            df["sentiment_label"] = df["avg_sentiment"].apply(
                lambda x: "Positive" if x > 0.2 else ("Negative" if x < -0.2 else "Neutral")
            )
            color_map = {"Positive": "#4ade80", "Negative": "#f87171", "Neutral": "#64748b"}
            fig = px.bar(
                df, x="buzz_score", y="ticker", orientation="h",
                color="sentiment_label", color_discrete_map=color_map,
                custom_data=["mention_count", "avg_sentiment", "price_change_pct"],
                height=380,
            )
            fig.update_traces(
                hovertemplate="<b>%{y}</b><br>Buzz: %{x:.3f}<br>Mentions: %{customdata[0]}<br>"
                              "Sentiment: %{customdata[1]:.3f}<br>Price Δ: %{customdata[2]}%<extra></extra>"
            )
            fig.update_layout(
                showlegend=True, legend_title="Sentiment",
                plot_bgcolor="#1a1f2e", paper_bgcolor="rgba(0,0,0,0)",
                yaxis=dict(autorange="reversed", color="#94a3b8"),
                xaxis=dict(color="#94a3b8", gridcolor="#2e3347"),
                font=dict(color="#94a3b8"),
                margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No buzz data yet.")

    with right_col:
        st.markdown('<div class="section-header">🎯 Sentiment Distribution</div>', unsafe_allow_html=True)
        if buzz_scores:
            pos = sum(1 for b in buzz_scores if b["avg_sentiment"] > 0.2)
            neg = sum(1 for b in buzz_scores if b["avg_sentiment"] < -0.2)
            neu = len(buzz_scores) - pos - neg
            fig_pie = go.Figure(go.Pie(
                labels=["Positive", "Neutral", "Negative"],
                values=[pos, neu, neg], hole=0.6,
                marker=dict(colors=["#4ade80", "#64748b", "#f87171"],
                            line=dict(color="#0f1117", width=3)),
                textfont=dict(color="#e2e8f0", size=13),
                hovertemplate="%{label}: %{value} stocks<extra></extra>",
            ))
            fig_pie.add_annotation(
                text=f"<b>{len(buzz_scores)}</b><br><span style='font-size:10px'>tickers</span>",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=18, color="#e2e8f0"),
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                showlegend=True,
                legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
                margin=dict(l=0, r=0, t=10, b=0), height=380,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

            top = buzz_scores[0]
            st.markdown(f"""
            <div style="background:#1a1f2e;border:1px solid #2e3347;border-radius:10px;padding:14px 16px;margin-top:4px">
              <div style="color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em">Top Buzzing Stock</div>
              <div style="color:#e2e8f0;font-size:1.5rem;font-weight:800;margin-top:4px">{top['ticker']}</div>
              <div style="color:#94a3b8;font-size:0.82rem;margin-top:2px">
                Buzz: <b style="color:#6366f1">{round(top['buzz_score'],3)}</b> &nbsp;·&nbsp;
                Mentions: <b style="color:#94a3b8">{top['mention_count']}</b> &nbsp;·&nbsp;
                {sentiment_label(top['avg_sentiment'])}
              </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # Buzz history + signal log
    hist_col, sig_col = st.columns([3, 2])

    with hist_col:
        st.markdown('<div class="section-header">📈 Buzz Score History</div>', unsafe_allow_html=True)
        if buzz_scores:
            selected = st.selectbox("Select ticker", [r["ticker"] for r in buzz_scores])
            history = get_buzz_history(selected, hours=24)
            if history:
                df_h = pd.DataFrame(history)
                df_h["timestamp"] = pd.to_datetime(df_h["timestamp"])
                fig_line = go.Figure()
                fig_line.add_trace(go.Scatter(
                    x=df_h["timestamp"], y=df_h["buzz_score"],
                    mode="lines+markers", name=selected,
                    line=dict(color="#6366f1", width=2),
                    marker=dict(size=6, color="#818cf8"),
                    fill="tozeroy", fillcolor="rgba(99,102,241,0.08)",
                    hovertemplate="<b>%{x}</b><br>Buzz: %{y:.4f}<extra></extra>",
                ))
                fig_line.add_hline(y=0, line_dash="dash", line_color="#334155", line_width=1)
                fig_line.update_layout(
                    xaxis_title="Time", yaxis_title="Buzz Score",
                    plot_bgcolor="#1a1f2e", paper_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(color="#94a3b8", gridcolor="#2e3347"),
                    yaxis=dict(color="#94a3b8", gridcolor="#2e3347"),
                    font=dict(color="#94a3b8"), height=300,
                    margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
                )
                st.plotly_chart(fig_line, use_container_width=True)
            else:
                st.info(f"No history yet for {selected}.")

    with sig_col:
        st.markdown('<div class="section-header">⚡ Recent Signal Log</div>', unsafe_allow_html=True)
        shown = [s for s in all_sigs if s["signal"] in ("BUY", "SELL", "WATCH")][:15] or all_sigs[:15]
        for s in shown:
            dv = round(s["delta"], 3) if s["delta"] is not None else None
            d_str = (("+" if (dv or 0) >= 0 else "") + str(dv)) if dv is not None else "—"
            d_color = "#4ade80" if (dv or 0) > 0 else ("#f87171" if (dv or 0) < 0 else "#94a3b8")
            sig_color = {"BUY": "#4ade80", "SELL": "#f87171", "WATCH": "#fb923c", "HOLD": "#475569"}.get(s["signal"], "#475569")
            st.markdown(f"""
            <div style="display:flex;align-items:center;justify-content:space-between;
                        background:#1a1f2e;border:1px solid #2e3347;border-radius:8px;
                        padding:8px 12px;margin-bottom:6px">
              <div>
                <span style="color:#e2e8f0;font-weight:700;font-size:0.9rem">{s['ticker']}</span>
                <span style="color:#4b5563;font-size:0.75rem;margin-left:8px">{str(s['timestamp'])[:16]}</span>
              </div>
              <div style="display:flex;gap:8px;align-items:center">
                <span style="color:{d_color};font-size:0.82rem;font-weight:600">{d_str}</span>
                <span style="color:{sig_color};font-weight:800;font-size:0.82rem;
                             background:{sig_color}22;border:1px solid {sig_color}44;
                             border-radius:5px;padding:2px 8px">{s['signal']}</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # Price table
    st.markdown('<div class="section-header">💰 Live Price Snapshot</div>', unsafe_allow_html=True)
    price_data = [b for b in buzz_scores if b.get("price") is not None]
    if price_data:
        rows_html = ""
        for b in price_data:
            chg = b.get("price_change_pct")
            chg_color = "#4ade80" if (chg or 0) >= 0 else "#f87171"
            chg_str = (
                f'<span style="color:{chg_color};font-weight:600">{("+" if (chg or 0) >= 0 else "")}{chg}%</span>'
                if chg is not None else "—"
            )
            rows_html += f"""
            <tr style="border-bottom:1px solid #2e3347">
              <td style="padding:9px 14px;color:#e2e8f0;font-weight:700">{b['ticker']}</td>
              <td style="padding:9px 14px;color:#94a3b8">{b['price']}</td>
              <td style="padding:9px 14px">{chg_str}</td>
              <td style="padding:9px 14px;color:#94a3b8">{b['mention_count']}</td>
              <td style="padding:9px 14px;color:#94a3b8">{sentiment_label(b['avg_sentiment'])}</td>
              <td style="padding:9px 14px;color:#6366f1;font-weight:600">{round(b['buzz_score'],3)}</td>
            </tr>"""

        st.markdown(f"""
        <div style="overflow-x:auto;border-radius:12px;border:1px solid #2e3347">
        <table style="width:100%;border-collapse:collapse;background:#1a1f2e">
          <thead>
            <tr style="background:#252a3a;border-bottom:2px solid #2e3347">
              <th style="padding:10px 14px;text-align:left;color:#64748b;font-size:0.75rem;text-transform:uppercase">Ticker</th>
              <th style="padding:10px 14px;text-align:left;color:#64748b;font-size:0.75rem;text-transform:uppercase">Price</th>
              <th style="padding:10px 14px;text-align:left;color:#64748b;font-size:0.75rem;text-transform:uppercase">Day %</th>
              <th style="padding:10px 14px;text-align:left;color:#64748b;font-size:0.75rem;text-transform:uppercase">Mentions</th>
              <th style="padding:10px 14px;text-align:left;color:#64748b;font-size:0.75rem;text-transform:uppercase">Sentiment</th>
              <th style="padding:10px 14px;text-align:left;color:#64748b;font-size:0.75rem;text-transform:uppercase">Buzz</th>
            </tr>
          </thead>
          <tbody>{rows_html}</tbody>
        </table>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Price data not yet available.")

    st.markdown("<hr>", unsafe_allow_html=True)

    # Mentions feed
    st.markdown('<div class="section-header">📰 Live News Mentions Feed</div>', unsafe_allow_html=True)
    for m in mentions[:20]:
        score = m.get("sentiment", 0) or 0
        bar_color = "#4ade80" if score > 0.2 else ("#f87171" if score < -0.2 else "#64748b")
        bar_w = min(int(abs(score) * 100), 100)
        snippet = (m.get("text_snippet") or "")[:180]
        st.markdown(f"""
        <div class="mention-card">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
            <div style="display:flex;align-items:center;gap:10px">
              <span style="color:#e2e8f0;font-weight:800;font-size:0.95rem">{m['ticker']}</span>
              <span style="background:#252a3a;color:#64748b;border-radius:5px;padding:2px 8px;font-size:0.72rem">{m.get('source','')}</span>
            </div>
            <span style="color:#4b5563;font-size:0.72rem">{str(m.get('timestamp',''))[:16]}</span>
          </div>
          <div style="color:#94a3b8;font-size:0.82rem;line-height:1.5;margin-bottom:8px">{snippet}…</div>
          <div style="display:flex;align-items:center;gap:8px">
            <div style="background:#2e3347;border-radius:3px;height:4px;width:120px;overflow:hidden">
              <div style="background:{bar_color};width:{bar_w}%;height:100%;border-radius:3px"></div>
            </div>
            <span style="color:{bar_color};font-size:0.75rem;font-weight:600">{sentiment_label(score)}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;padding:16px 0 8px 0">
          <div style="font-size:1.4rem;font-weight:800;color:#e2e8f0">📡 SenTrade</div>
          <div style="font-size:0.72rem;color:#4b5563;margin-top:2px">Signal Engine</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")

        st.markdown('<div style="color:#64748b;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:8px">Signal Summary</div>', unsafe_allow_html=True)
        hold_count = len(latest_sigs) - buy_count - sell_count - watch_count
        for label, count, color in [("BUY", buy_count, "#4ade80"), ("SELL", sell_count, "#f87171"),
                                     ("WATCH", watch_count, "#fb923c"), ("HOLD", hold_count, "#475569")]:
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;padding:5px 0">
              <span style="color:{color};font-weight:700;font-size:0.85rem">{label}</span>
              <span style="color:#94a3b8;font-size:0.85rem">{count}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        for market, tickers, flag in [("Indian Stocks", indian, "🇮🇳"), ("US Stocks", us, "🇺🇸")]:
            st.markdown(f'<div style="color:#64748b;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:8px">{flag} {market}</div>', unsafe_allow_html=True)
            for t in tickers:
                sig = next((s for s in latest_sigs if s["ticker"] == t), None)
                sig_color = {"BUY": "#4ade80", "SELL": "#f87171", "WATCH": "#fb923c"}.get(sig["signal"] if sig else "", "#334155")
                dot = f'<span style="color:{sig_color};font-size:0.7rem">●</span>' if sig else ""
                st.markdown(f'<div style="color:#94a3b8;font-size:0.82rem;padding:3px 0">{dot} {t}</div>', unsafe_allow_html=True)
            st.markdown("---")

        st.markdown(f'<div style="color:#334155;font-size:0.72rem;text-align:center">Updated {datetime.now().strftime("%I:%M %p")}<br>Refreshes every 5 min</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    run_dashboard()
