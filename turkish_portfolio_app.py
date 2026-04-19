# ============================================================
# Turkish Stock Portfolio Simulator
# Interactive Decision-Support Dashboard
# Optimizer: scipy only — no PyPortfolioOpt / cvxpy needed
# ============================================================

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import plotly.graph_objects as go
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
TICKERS = ["THYAO.IS", "GARAN.IS", "ASELS.IS"]
TICKER_LABELS = {
    "THYAO.IS": "Turkish Airlines",
    "GARAN.IS": "Garanti Bank",
    "ASELS.IS": "Aselsan"
}
BENCHMARK      = "XU100.IS"
RISK_FREE_RATE = 0.40   # Annual risk-free rate (approx. Turkish 1-yr T-bill)
PERIOD         = "1y"
NUM_RANDOM     = 3000

# ─────────────────────────────────────────────
# PAGE CONFIG & STYLING
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Portföy Simülatörü | Turkish Stocks",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=DM+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

.stApp { background: #0d0f14; color: #e8e8ec; }

[data-testid="stSidebar"] {
    background: #13161f !important;
    border-right: 1px solid #1e2130;
}

.metric-card {
    background: linear-gradient(135deg, #161924 0%, #1a1e2e 100%);
    border: 1px solid #252a3d;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
}
.metric-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #6b7299;
    margin-bottom: 6px;
    font-family: 'IBM Plex Mono', monospace;
}
.metric-value {
    font-size: 26px;
    font-weight: 700;
    color: #e8e8ec;
    font-family: 'IBM Plex Mono', monospace;
}
.metric-value.positive { color: #34d988; }
.metric-value.negative { color: #f05b5b; }
.metric-value.neutral  { color: #7b9cfc; }

.section-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #4a6cf7;
    border-left: 3px solid #4a6cf7;
    padding-left: 12px;
    margin: 32px 0 16px 0;
}

.warn-box {
    background: rgba(240,91,91,0.08);
    border: 1px solid rgba(240,91,91,0.3);
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
    font-size: 14px;
    color: #f7a0a0;
}
.info-box {
    background: rgba(52,217,136,0.06);
    border: 1px solid rgba(52,217,136,0.25);
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
    font-size: 14px;
    color: #80e8b8;
}
.neutral-box {
    background: rgba(74,108,247,0.07);
    border: 1px solid rgba(74,108,247,0.25);
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
    font-size: 14px;
    color: #9ab3fc;
}
hr { border-color: #1e2130 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_data():
    all_tickers = TICKERS + [BENCHMARK]
    raw = yf.download(all_tickers, period=PERIOD, auto_adjust=True, progress=False)["Close"]
    raw = raw.dropna()
    asset_prices = raw[TICKERS]
    bench_prices = raw[BENCHMARK]
    asset_ret = asset_prices.pct_change().dropna()
    bench_ret = bench_prices.pct_change().dropna()
    idx = asset_ret.index.intersection(bench_ret.index)
    return asset_ret.loc[idx], bench_ret.loc[idx]


# ─────────────────────────────────────────────
# FINANCIAL MODEL — CAPM
# ─────────────────────────────────────────────
@st.cache_data(ttl=3600)
def compute_capm(asset_ret, bench_ret):
    var_m = float(bench_ret.var() * 252)
    E_Rm  = float(bench_ret.mean() * 252)
    betas, capm_ret = {}, {}
    for t in TICKERS:
        cov_im      = float(np.cov(asset_ret[t], bench_ret)[0, 1] * 252)
        beta        = cov_im / var_m
        betas[t]    = beta
        capm_ret[t] = RISK_FREE_RATE + beta * (E_Rm - RISK_FREE_RATE)
    cov_matrix = asset_ret.cov() * 252
    return betas, capm_ret, cov_matrix, E_Rm


def portfolio_metrics(weights, capm_ret, cov_matrix):
    w   = np.array(weights)
    ret = float(np.dot(w, [capm_ret[t] for t in TICKERS]))
    vol = float(np.sqrt(w @ cov_matrix.values @ w))
    sharpe = (ret - RISK_FREE_RATE) / vol if vol > 0 else 0.0
    return ret, vol, sharpe


# ─────────────────────────────────────────────
# OPTIMIZER — pure scipy, zero extra dependencies
# ─────────────────────────────────────────────
@st.cache_data(ttl=3600)
def compute_optimizer(_capm_ret, _cov_matrix):
    n = len(TICKERS)

    def neg_sharpe(w):
        r, v, _ = portfolio_metrics(w, _capm_ret, _cov_matrix)
        return -(r - RISK_FREE_RATE) / v if v > 0 else 0.0

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds      = [(0.0, 1.0)] * n
    best = None

    np.random.seed(42)
    for _ in range(30):
        w0  = np.random.dirichlet(np.ones(n))
        res = minimize(neg_sharpe, w0, method="SLSQP",
                       bounds=bounds, constraints=constraints,
                       options={"ftol": 1e-12, "maxiter": 1000})
        if res.success and (best is None or res.fun < best.fun):
            best = res

    if best is None:
        return None, None, None, None

    w_opt = np.clip(best.x, 0, 1)
    w_opt /= w_opt.sum()
    r, v, s = portfolio_metrics(w_opt.tolist(), _capm_ret, _cov_matrix)
    return w_opt.tolist(), r, v, s


# ─────────────────────────────────────────────
# RANDOM PORTFOLIOS
# ─────────────────────────────────────────────
@st.cache_data(ttl=3600)
def generate_random_portfolios(_capm_ret, _cov_matrix):
    results = {"ret": [], "vol": [], "sharpe": []}
    np.random.seed(0)
    for _ in range(NUM_RANDOM):
        w = np.random.dirichlet(np.ones(len(TICKERS)))
        r, v, s = portfolio_metrics(w, _capm_ret, _cov_matrix)
        results["ret"].append(r)
        results["vol"].append(v)
        results["sharpe"].append(s)
    return results


# ─────────────────────────────────────────────
# RISK & DIVERSIFICATION
# ─────────────────────────────────────────────
def compute_hhi(weights):
    return float(np.sum(np.array(weights) ** 2))


def concentration_warnings(weights):
    warns = []
    top2  = sorted(weights, reverse=True)[:2]
    for i, t in enumerate(TICKERS):
        if weights[i] > 0.30:
            warns.append(f"⚠️  {t.replace('.IS','')} weight ({weights[i]:.0%}) exceeds 30% single-asset threshold.")
    if sum(top2) > 0.60:
        warns.append(f"⚠️  Top-2 combined weight ({sum(top2):.0%}) exceeds 60% — heavily concentrated.")
    return warns


def interpret_portfolio(weights, vol, sharpe, hhi, opt_sharpe):
    lines = []
    max_ticker = TICKERS[int(np.argmax(weights))]
    eff_n = 1 / hhi if hhi > 0 else len(TICKERS)

    if opt_sharpe and sharpe < opt_sharpe * 0.80:
        lines.append(f"📉 Your Sharpe ratio ({sharpe:.2f}) is well below the optimizer reference ({opt_sharpe:.2f}). Rebalancing may improve efficiency.")
    elif opt_sharpe and sharpe >= opt_sharpe * 0.95:
        lines.append(f"✅ Your portfolio efficiency (Sharpe {sharpe:.2f}) is very close to the optimizer reference — well done.")
    else:
        lines.append(f"📊 Your portfolio (Sharpe {sharpe:.2f}) is moderately efficient relative to the optimizer.")

    if max(weights) > 0.50:
        lines.append(f"🔴 Heavy concentration in {max_ticker.replace('.IS','')} — significant idiosyncratic risk.")
    elif max(weights) > 0.30:
        lines.append(f"🟡 Moderate concentration in {max_ticker.replace('.IS','')} — consider spreading weight.")
    else:
        lines.append("🟢 No single asset dominates — concentration is within acceptable bounds.")

    if eff_n < 1.5:
        lines.append("🔴 Effective number of assets < 1.5 — portfolio behaves like a single-stock position.")
    elif eff_n < 2.2:
        lines.append(f"🟡 Effective number of assets ≈ {eff_n:.1f} — limited diversification benefit.")
    else:
        lines.append(f"🟢 Effective number of assets ≈ {eff_n:.1f} — reasonable diversification across the three assets.")

    return lines


# ─────────────────────────────────────────────
# CHART
# ─────────────────────────────────────────────
def build_chart(random_data, user_ret, user_vol, opt_ret, opt_vol, user_sharpe, opt_sharpe):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=random_data["vol"], y=random_data["ret"],
        mode="markers",
        marker=dict(size=4, color=random_data["sharpe"], colorscale="Viridis",
                    opacity=0.55, showscale=True,
                    colorbar=dict(title="Sharpe", thickness=12, len=0.6,
                                  tickfont=dict(color="#8898b8"))),
        name="Random Portfolios",
        hovertemplate="Vol: %{x:.2%}<br>Ret: %{y:.2%}<extra></extra>",
    ))

    if opt_ret is not None:
        fig.add_trace(go.Scatter(
            x=[opt_vol], y=[opt_ret],
            mode="markers+text",
            marker=dict(size=18, color="#f5a623", symbol="star",
                        line=dict(color="#fff", width=1.5)),
            text=["Optimizer"], textposition="top right",
            textfont=dict(color="#f5a623", size=12, family="IBM Plex Mono"),
            name=f"Optimizer (Sharpe {opt_sharpe:.2f})",
            hovertemplate=f"Optimizer<br>Vol:{opt_vol:.2%}<br>Ret:{opt_ret:.2%}<br>Sharpe:{opt_sharpe:.2f}<extra></extra>",
        ))

    fig.add_trace(go.Scatter(
        x=[user_vol], y=[user_ret],
        mode="markers+text",
        marker=dict(size=18, color="#4a6cf7", symbol="diamond",
                    line=dict(color="#fff", width=1.5)),
        text=["Your Portfolio"], textposition="top left",
        textfont=dict(color="#7b9cfc", size=12, family="IBM Plex Mono"),
        name=f"Your Portfolio (Sharpe {user_sharpe:.2f})",
        hovertemplate=f"Your Portfolio<br>Vol:{user_vol:.2%}<br>Ret:{user_ret:.2%}<br>Sharpe:{user_sharpe:.2f}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text="Risk–Return Space",
                   font=dict(family="IBM Plex Mono", size=14, color="#8898b8"), x=0.01),
        xaxis=dict(title="Annualised Volatility", tickformat=".0%",
                   gridcolor="#1a1e2e", linecolor="#252a3d", color="#8898b8"),
        yaxis=dict(title="Annualised Expected Return (CAPM)", tickformat=".0%",
                   gridcolor="#1a1e2e", linecolor="#252a3d", color="#8898b8"),
        paper_bgcolor="#0d0f14", plot_bgcolor="#0d0f14",
        legend=dict(bgcolor="#13161f", bordercolor="#252a3d", borderwidth=1,
                    font=dict(color="#8898b8", size=11)),
        height=500, margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


# ─────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────
def metric_html(label, value, cls="neutral"):
    return f"""<div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value {cls}">{value}</div>
    </div>"""


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():

    st.markdown("""
    <div style="padding: 8px 0 32px 0;">
        <div style="font-family:'IBM Plex Mono',monospace; font-size:11px; letter-spacing:3px;
                    text-transform:uppercase; color:#4a6cf7; margin-bottom:8px;">
            TÜRK HİSSE SENETLERİ
        </div>
        <h1 style="font-family:'DM Sans',sans-serif; font-size:36px; font-weight:700;
                   color:#e8e8ec; margin:0 0 10px 0; line-height:1.1;">
            Portfolio Simulator
        </h1>
        <p style="color:#6b7299; font-size:15px; max-width:600px; margin:0;">
            Adjust asset weights using the sliders on the left. The dashboard instantly
            updates expected return, risk, and Sharpe ratio — compare your choices against
            the mean-variance optimizer reference.
        </p>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("Fetching market data from Yahoo Finance…"):
        try:
            asset_ret, bench_ret = load_data()
        except Exception as e:
            st.error(f"Data download failed: {e}")
            st.stop()

    betas, capm_ret, cov_matrix, E_Rm = compute_capm(asset_ret, bench_ret)

    # ── Sidebar ───────────────────────────────
    with st.sidebar:
        st.markdown("""
        <div style="font-family:'IBM Plex Mono',monospace; font-size:11px; letter-spacing:2px;
                    color:#4a6cf7; text-transform:uppercase; margin-bottom:20px; padding-top:8px;">
            ⚙ Portfolio Weights
        </div>
        """, unsafe_allow_html=True)

        raw_weights = {}
        for t in TICKERS:
            raw_weights[t] = st.slider(
                f"{t.replace('.IS','')}  ·  {TICKER_LABELS[t]}",
                0, 100, 33, step=1, key=t
            )

        total_raw = sum(raw_weights.values())
        st.markdown("---")

        if total_raw == 0:
            st.warning("All weights are zero. Using equal weights.")
            weights = {t: 1/len(TICKERS) for t in TICKERS}
        else:
            weights = {t: raw_weights[t] / total_raw for t in TICKERS}

        st.markdown("""<div style="font-family:'IBM Plex Mono',monospace; font-size:11px;
                    letter-spacing:2px; color:#4a6cf7; text-transform:uppercase;
                    margin-bottom:10px;">Normalised Weights</div>""", unsafe_allow_html=True)

        for t in TICKERS:
            bar_w = int(weights[t] * 100)
            st.markdown(f"""
            <div style="margin-bottom:10px;">
                <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                    <span style="color:#c8cce8; font-size:13px;">{t.replace('.IS','')}</span>
                    <span style="font-family:'IBM Plex Mono',monospace; color:#7b9cfc; font-size:13px;">
                        {weights[t]:.1%}
                    </span>
                </div>
                <div style="background:#1e2130; border-radius:4px; height:5px;">
                    <div style="background:#4a6cf7; width:{bar_w}%; height:5px; border-radius:4px;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown(f"""
        <div style="font-size:12px; color:#6b7299; line-height:1.7;">
            <b style="color:#8898b8;">Risk-Free Rate</b><br>{RISK_FREE_RATE:.0%} annual<br><br>
            <b style="color:#8898b8;">Benchmark</b><br>BIST 100 (XU100.IS)<br><br>
            <b style="color:#8898b8;">Data</b><br>Last 1 year, daily<br><br>
            <b style="color:#8898b8;">Expected Returns</b><br>CAPM (not historical mean)
        </div>
        """, unsafe_allow_html=True)

    # ── Compute ───────────────────────────────
    weight_list = [weights[t] for t in TICKERS]
    user_ret_val, user_vol, user_sharpe = portfolio_metrics(weight_list, capm_ret, cov_matrix)
    hhi   = compute_hhi(weight_list)
    eff_n = 1 / hhi if hhi > 0 else len(TICKERS)
    opt_weights, opt_ret, opt_vol, opt_sharpe = compute_optimizer(capm_ret, cov_matrix)

    # ── Portfolio Metrics ─────────────────────
    st.markdown('<div class="section-header">Portfolio Metrics</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        cls = "positive" if user_ret_val > 0 else "negative"
        st.markdown(metric_html("Expected Return", f"{user_ret_val:.2%}", cls), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_html("Volatility", f"{user_vol:.2%}", "neutral"), unsafe_allow_html=True)
    with c3:
        cls = "positive" if user_sharpe > 1 else ("neutral" if user_sharpe > 0 else "negative")
        st.markdown(metric_html("Sharpe Ratio", f"{user_sharpe:.2f}", cls), unsafe_allow_html=True)
    with c4:
        cls = "positive" if total_raw > 0 else "negative"
        st.markdown(metric_html("Raw Weight Sum", f"{total_raw}%", cls), unsafe_allow_html=True)

    # ── CAPM Diagnostics ──────────────────────
    st.markdown('<div class="section-header">CAPM Asset Diagnostics</div>', unsafe_allow_html=True)
    for i, (t, col) in enumerate(zip(TICKERS, st.columns(len(TICKERS)))):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{t.replace('.IS','')} · {TICKER_LABELS[t]}</div>
                <div style="margin-top:12px;">
                    <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                        <span style="color:#6b7299; font-size:12px; font-family:'IBM Plex Mono',monospace;">BETA</span>
                        <span style="color:#e8e8ec; font-size:14px; font-family:'IBM Plex Mono',monospace;">{betas[t]:.3f}</span>
                    </div>
                    <div style="display:flex; justify-content:space-between;">
                        <span style="color:#6b7299; font-size:12px; font-family:'IBM Plex Mono',monospace;">CAPM E(R)</span>
                        <span style="color:#34d988; font-size:14px; font-family:'IBM Plex Mono',monospace;">{capm_ret[t]:.2%}</span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style="font-size:12px; color:#6b7299; margin-top:8px;">
        Market E(Rₘ) = <span style="color:#c8cce8;">{E_Rm:.2%}</span> &nbsp;·&nbsp;
        Risk-Free Rate = <span style="color:#c8cce8;">{RISK_FREE_RATE:.2%}</span> &nbsp;·&nbsp;
        Market Premium = <span style="color:#c8cce8;">{(E_Rm - RISK_FREE_RATE):.2%}</span>
    </div>
    """, unsafe_allow_html=True)

    # ── Chart ─────────────────────────────────
    st.markdown('<div class="section-header">Risk–Return Chart</div>', unsafe_allow_html=True)
    with st.spinner("Generating portfolio cloud…"):
        random_data = generate_random_portfolios(capm_ret, cov_matrix)
    st.plotly_chart(
        build_chart(random_data, user_ret_val, user_vol, opt_ret, opt_vol, user_sharpe, opt_sharpe),
        use_container_width=True
    )

    # ── Optimizer Reference ───────────────────
    st.markdown('<div class="section-header">Optimizer Reference (Max-Sharpe via scipy)</div>', unsafe_allow_html=True)
    if opt_weights is not None:
        oc1, oc2, oc3 = st.columns(3)
        with oc1:
            st.markdown(metric_html("Opt. Return", f"{opt_ret:.2%}", "positive"), unsafe_allow_html=True)
        with oc2:
            st.markdown(metric_html("Opt. Volatility", f"{opt_vol:.2%}", "neutral"), unsafe_allow_html=True)
        with oc3:
            st.markdown(metric_html("Opt. Sharpe", f"{opt_sharpe:.2f}", "positive"), unsafe_allow_html=True)
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        opt_row = " &nbsp;|&nbsp; ".join(
            f"<span style='color:#8898b8;'>{t.replace('.IS','')}</span> "
            f"<span style='color:#f5a623; font-family:IBM Plex Mono,monospace;'>{v:.1%}</span>"
            for t, v in zip(TICKERS, opt_weights)
        )
        st.markdown(f'<div class="neutral-box"><strong>Optimizer Weights →</strong> {opt_row}</div>',
                    unsafe_allow_html=True)
    else:
        st.warning("Optimizer did not converge. Try refreshing.")

    # ── Risk & Diversification ────────────────
    st.markdown('<div class="section-header">Risk & Diversification Analysis</div>', unsafe_allow_html=True)
    warns = concentration_warnings(weight_list)
    has_conc = len(warns) > 0

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Concentration Warnings**")
        if warns:
            for w in warns:
                st.markdown(f'<div class="warn-box">{w}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="info-box">✅ No concentration warnings — weights are well-distributed.</div>',
                        unsafe_allow_html=True)

    with col_right:
        st.markdown("**Diversification Metrics**")
        if eff_n >= 2.5 and not has_conc:
            div_label, div_cls = "🟢 Excellent", "info-box"
        elif eff_n >= 1.8 or has_conc:
            div_label, div_cls = "🟡 Moderate", "warn-box"
        else:
            div_label, div_cls = "🔴 Poor", "warn-box"

        st.markdown(f"""
        <div class="{div_cls}">
            <div style="margin-bottom:6px;"><strong>HHI (Herfindahl–Hirschman Index)</strong><br>
            <span style="font-family:'IBM Plex Mono',monospace;">{hhi:.4f}</span>
            <span style="font-size:12px; margin-left:8px;">(equal split = {1/len(TICKERS):.4f})</span></div>
            <div style="margin-bottom:6px;"><strong>Effective # of Assets</strong><br>
            <span style="font-family:'IBM Plex Mono',monospace;">{eff_n:.2f}</span> / {len(TICKERS)}</div>
            <div><strong>Diversification Quality</strong><br>{div_label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("**Risk Dimensions**")
    vol_label  = "🟢 Low"  if user_vol < 0.20 else ("🟡 Medium" if user_vol < 0.35 else "🔴 High")
    conc_label = "🔴 High" if len(warns) >= 2 else ("🟡 Medium" if len(warns) == 1 else "🟢 Low")

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        st.markdown(f'<div class="neutral-box"><strong>Volatility Risk</strong><br>{vol_label}<br>'
                    f'<span style="font-family:IBM Plex Mono,monospace;">{user_vol:.2%} annual</span></div>',
                    unsafe_allow_html=True)
    with rc2:
        st.markdown(f'<div class="neutral-box"><strong>Concentration Risk</strong><br>{conc_label}<br>'
                    f'<span style="font-size:12px;">{len(warns)} active warning(s)</span></div>',
                    unsafe_allow_html=True)
    with rc3:
        st.markdown(f'<div class="neutral-box"><strong>Diversification Quality</strong><br>{div_label}<br>'
                    f'<span style="font-size:12px;">HHI = {hhi:.4f}</span></div>',
                    unsafe_allow_html=True)

    # ── Interpretation ────────────────────────
    st.markdown('<div class="section-header">Portfolio Interpretation</div>', unsafe_allow_html=True)
    for line in interpret_portfolio(weight_list, user_vol, user_sharpe, hhi, opt_sharpe):
        cls = "info-box"    if line.startswith(("✅", "🟢")) else \
              "warn-box"    if line.startswith(("🔴", "📉")) else \
              "neutral-box"
        st.markdown(f'<div class="{cls}">{line}</div>', unsafe_allow_html=True)

    # ── Footer ────────────────────────────────
    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; font-size:11px; color:#3a3f5c; padding:12px 0 4px 0;
                font-family:'IBM Plex Mono',monospace; letter-spacing:1px;">
        TURKISH PORTFOLIO SIMULATOR · CAPM-BASED · FOR EDUCATIONAL USE ONLY<br>
        Data: Yahoo Finance · Optimizer: scipy SLSQP · Not financial advice.
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
