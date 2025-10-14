import os
import sys
import pandas as pd
import streamlit as st

# ------------------------------------------------------------
#                 BASIC PAGE CONFIG + PATHS
# ------------------------------------------------------------
BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

st.set_page_config(page_title="InsightX-Lite Console", layout="wide")

RAW = os.path.join(BASE, "data", "raw", "applications.csv")
FEAT = os.path.join(BASE, "data", "processed", "features.parquet")


# ------------------------------------------------------------
#                 BRAND HEADER (LOGO + TITLE)
# ------------------------------------------------------------
def render_brand_header():
    COLS = [0.18, 1.0, 0.25]  # left (logo), middle (title), right (badge)
    TITLE_SIZE = 32
    SUBTITLE_SIZE = 14
    BADGE_TEXT = "Synthetic demo data"

    logo_path = os.path.join(BASE, "app", "assets", "lcx.png")
    if not os.path.exists(logo_path):
        logo_path = os.path.join(BASE, "app", "lcx.png")

    st.markdown(
        """
        <style>
            .brand-title h1 { font-weight:800; letter-spacing:.3px; margin:0; padding:0; }
            .brand-subtitle { opacity:.75; margin-top:6px; margin-bottom:0; }
            .brand-badge { font-size:13px; background:rgba(255,255,255,.08);
                           padding:8px 14px; border-radius:999px; display:inline-block; }
            .brand-divider { opacity:.12; border:0; height:1px;
                             background:linear-gradient(90deg,rgba(255,255,255,0),
                             rgba(255,255,255,.25),rgba(255,255,255,0));
                             margin:12px 0 8px 0; }
            div[data-testid="stMetric"] {
                background: rgba(255,255,255,0.03);
                padding: 14px;
                border-radius: 14px;
            }
            .chip { display:inline-block; padding:4px 10px; border-radius:999px;
                    background:rgba(255,255,255,.07); margin-right:6px; margin-top:6px;
                    font-size:12px; }
            .footer { opacity:.6; text-align:center; padding:12px 0 20px 0; font-size:12px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(COLS, vertical_alignment="center")
    with c1:
        st.image(logo_path, use_container_width=True, output_format="PNG")
    with c2:
        st.markdown(
            f"""
            <div class="brand-title" style="text-align:center;">
                <h1 style="font-size:{TITLE_SIZE}px;">InsightX-Lite Console</h1>
                <div class="brand-subtitle" style="font-size:{SUBTITLE_SIZE}px;">
                    Educational demo — synthetic data only
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"<div style='text-align:right;'><span class='brand-badge'>{BADGE_TEXT}</span></div>",
            unsafe_allow_html=True,
        )
    st.markdown("<hr class='brand-divider'>", unsafe_allow_html=True)


# header
render_brand_header()

# ------------------------------------------------------------
#                 GUARD RAILS
# ------------------------------------------------------------
if not (os.path.exists(RAW) and os.path.exists(FEAT)):
    st.info(
        "👉 Run these first in a terminal:\n\n"
        "1) `python scripts/generate_synthetic.py`\n"
        "2) `python src/features.py`\n"
        "3) `python src/train.py`\n"
    )
    st.stop()

# ------------------------------------------------------------
#                 LOAD DATA + SCORES
# ------------------------------------------------------------
from src.predict import score as score_fn  # noqa: E402

apps_df = pd.read_csv(RAW)
scores = (
    score_fn()
)  # → application_id, is_fraud, rule_score, ml_score, final_risk, risk_band
df = apps_df.merge(scores, on="application_id", how="left")

# unify label columns if merge created x/y variants
if "is_fraud" not in df.columns:
    if "is_fraud_y" in df.columns:
        df["is_fraud"] = df["is_fraud_y"]
    elif "is_fraud_x" in df.columns:
        df["is_fraud"] = df["is_fraud_x"]
for col in ["is_fraud_x", "is_fraud_y"]:
    if col in df.columns:
        df.drop(columns=[col], inplace=True)

# ensure numeric types safely
for c in [
    "final_risk",
    "ml_score",
    "rule_score",
    "credit_score",
    "income",
    "requested_amount",
    "expenses",
]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# ------------------------------------------------------------
#        DEMO MODE (OPTIONAL): RE-BALANCE RISK BANDS
# ------------------------------------------------------------
st.markdown("#### Presentation Controls")
col_demo_a, col_demo_b = st.columns([1, 2])
with col_demo_a:
    demo_mode = st.checkbox(
        "Demo mode: rebalance risk bands",
        value=False,
        help="For demos only. Re-bins final_risk so at least a chosen % is High — "
        "without changing your model or files.",
    )
with col_demo_b:
    ensure_high_pct = st.slider(
        "Ensure at least this % of applications are High (demo mode)",
        0.0,
        5.0,
        1.0,
        0.5,
        help="Only used when Demo mode is ON. Choose 0–5%.",
    )

# Choose which band column to use downstream
band_col = "risk_band"
if demo_mode and "final_risk" in df.columns:
    # Compute thresholds to guarantee >= ensure_high_pct% High
    q_high = df["final_risk"].quantile(1 - (ensure_high_pct / 100.0))
    # Keep sensible medium threshold: midpoint between global median and q_high,
    # or default to 40 if numbers are odd.
    med_default = 40.0
    q_med = float(
        pd.Series([df["final_risk"].median(), (q_high + med_default) / 2]).median()
    )
    q_med = max(min(q_med, q_high - 0.01), 0.0)

    # Create a temporary demo band
    tmp = pd.cut(
        df["final_risk"],
        bins=[-1, q_med, q_high, 1000],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
        right=True,
    ).astype(str)
    df["risk_band_demo"] = tmp
    band_col = "risk_band_demo"

# ------------------------------------------------------------
#                 KPI METRICS
# ------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Applications", f"{len(df):,}")
k2.metric("High Risk", f"{(df[band_col]=='High').mean()*100:.1f}%")
k3.metric("Medium Risk", f"{(df[band_col]=='Medium').mean()*100:.1f}%")
k4.metric("Baseline Fraud Rate (label)", f"{df['is_fraud'].mean()*100:.1f}%")

st.divider()

# ------------------------------------------------------------
#                 FILTERS
# ------------------------------------------------------------
st.subheader("Filters")

fc1, fc2, fc3 = st.columns([1, 1, 1])
with fc1:
    band = st.multiselect(
        "Risk band", ["High", "Medium", "Low"], default=["High", "Medium", "Low"]
    )
with fc2:
    purposes = sorted(df["purpose"].dropna().unique().tolist())
    sel_purpose = st.multiselect(
        "Purpose", purposes, default=(purposes[:3] if purposes else [])
    )
with fc3:
    insts = sorted(df["study_institution"].dropna().unique().tolist())
    sel_inst = st.multiselect(
        "Institution", insts, default=(insts[:5] if insts else [])
    )

# Search + live match counter (right)
sc1, sc2 = st.columns([0.7, 0.3])
with sc1:
    q = st.text_input("Search (name / email / application_id)")
with sc2:
    match_counter = st.empty()  # placeholder, filled after filters

# Risk threshold slider
risk_min = st.slider("Minimum Final Risk", 0.0, 100.0, 0.0, 0.5)

# Apply filters
view = df.copy()
if band:
    view = view[view[band_col].isin(band)]
if sel_purpose:
    view = view[view["purpose"].isin(sel_purpose)]
if sel_inst:
    view = view[view["study_institution"].isin(sel_inst)]
if q:
    ql = q.lower()
    view = view[
        view["application_id"].astype(str).str.lower().str.contains(ql, na=False)
        | view["name"].astype(str).str.lower().str.contains(ql, na=False)
        | view["email"].astype(str).str.lower().str.contains(ql, na=False)
    ]

if "final_risk" in view.columns:
    vr = pd.to_numeric(view["final_risk"], errors="coerce")
    view = view[vr >= risk_min]
    view = view.sort_values("final_risk", ascending=False)

# update match counter
match_counter.caption(f"**{len(view):,} matches** (of {len(df):,})")

# small chip-style summary of active filters
chip_html = []
if band and set(band) != {"High", "Medium", "Low"}:
    chip_html.append(f"<span class='chip'>Bands: {', '.join(band)}</span>")
if sel_purpose:
    chip_html.append(
        f"<span class='chip'>Purpose: {', '.join(sel_purpose[:3])}{'…' if len(sel_purpose)>3 else ''}</span>"
    )
if sel_inst:
    chip_html.append(
        f"<span class='chip'>Institution: {', '.join(sel_inst[:3])}{'…' if len(sel_inst)>3 else ''}</span>"
    )
if q:
    chip_html.append(f"<span class='chip'>Search: {q}</span>")
if risk_min and risk_min > 0:
    chip_html.append(f"<span class='chip'>Final risk ≥ {risk_min:.1f}</span>")
if chip_html:
    st.markdown("".join(chip_html), unsafe_allow_html=True)

# ------------------------------------------------------------
#                 MINI CHARTS
# ------------------------------------------------------------
mc1, mc2 = st.columns([1, 1])

with mc1:
    st.markdown("**Risk Band Mix (current filters)**")
    if not view.empty:
        band_counts = (
            view[band_col]
            .value_counts()
            .reindex(["High", "Medium", "Low"])
            .fillna(0)
            .astype(int)
        )
    else:
        band_counts = pd.Series([0, 0, 0], index=["High", "Medium", "Low"])
    st.bar_chart(band_counts, width="stretch")

with mc2:
    st.markdown("**Final Risk Distribution (all applications)**")
    labels = ["0–20", "20–40", "40–60", "60–80", "80–100"]
    if not df.empty and "final_risk" in df.columns:
        binned = pd.cut(
            df["final_risk"],
            bins=[0, 20, 40, 60, 80, 100],
            labels=labels,
            include_lowest=True,
            right=True,
        )
        hist = binned.value_counts().reindex(labels).fillna(0).astype(int)
    else:
        hist = pd.Series([0, 0, 0, 0, 0], index=labels)
    st.bar_chart(hist, width="stretch")

# ------------------------------------------------------------
#                 SUMMARY BY INSTITUTION
# ------------------------------------------------------------
st.subheader("Summary by Institution")

if view.empty:
    st.info("No rows in the current view to summarize.")
else:
    grp = view.groupby("study_institution", dropna=False)
    tbl = (
        pd.DataFrame(
            {
                "Apps": grp.size(),
                "High Risk %": (
                    grp.apply(lambda g: (g[band_col] == "High").mean()) * 100
                ).round(1),
                "Label Fraud %": (grp["is_fraud"].mean() * 100).round(1),
            }
        )
        .reset_index()
        .rename(columns={"study_institution": "study_institution"})
    )
    st.dataframe(tbl, width="stretch")

st.divider()

# ------------------------------------------------------------
#        REVIEW CONSOLE TITLE (BEFORE QUEUE/CASE TABS)
# ------------------------------------------------------------
st.subheader("Applicant Risk Review Console")
st.caption("Explore flagged applications and investigate individual cases below.")

# ------------------------------------------------------------
#                 QUEUE & CASE TABS
# ------------------------------------------------------------
tab_queue, tab_case = st.tabs(["Queue", "Case"])

with tab_queue:
    st.markdown("### Queue")

    # Column toggles for the table
    default_cols = [
        "application_id",
        "name",
        "requested_amount",
        "income",
        "credit_score",
        "rule_score",
        "ml_score",
        "final_risk",
        band_col,
    ]
    all_cols = [c for c in default_cols if c in view.columns]
    sel_cols = st.multiselect("Columns to display", all_cols, default=all_cols)

    # Download current view
    if not view.empty:
        csv_bytes = view.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download current view (CSV)",
            data=csv_bytes,
            file_name="insightx_view.csv",
            mime="text/csv",
        )

    if view.empty:
        st.warning(
            "No applications match the current filters/search criteria. "
            "Try clearing the search, lowering the risk threshold, or expanding bands."
        )
    else:
        fmt = view.copy()
        if "requested_amount" in fmt:
            fmt["requested_amount"] = (
                pd.to_numeric(fmt["requested_amount"], errors="coerce")
                .fillna(0)
                .astype(int)
                .map(lambda x: f"{x:,}")
            )
        if "income" in fmt:
            fmt["income"] = (
                pd.to_numeric(fmt["income"], errors="coerce")
                .fillna(0)
                .astype(int)
                .map(lambda x: f"{x:,}")
            )
        if "final_risk" in fmt:
            fmt["final_risk"] = (
                pd.to_numeric(fmt["final_risk"], errors="coerce")
                .fillna(0)
                .map(lambda x: f"{x:0.2f}")
            )
        if "ml_score" in fmt:
            fmt["ml_score"] = (
                pd.to_numeric(fmt["ml_score"], errors="coerce")
                .fillna(0)
                .map(lambda x: f"{x:0.2f}")
            )
        if "rule_score" in fmt:
            fmt["rule_score"] = (
                pd.to_numeric(fmt["rule_score"], errors="coerce")
                .fillna(0)
                .astype(int)
                .map(str)
            )

        st.dataframe(fmt[sel_cols].head(300), width="stretch")

with tab_case:
    st.markdown("### Case")
    if view.empty:
        st.info("No cases available under the current filters/search.")
    else:
        app_ids = view["application_id"].astype(str).head(300)
        sel = st.selectbox("Select application_id", app_ids)
        case = view[view["application_id"].astype(str) == sel].iloc[0]

        left, right = st.columns([1, 1])

        with left:
            st.write("**Applicant**")
            st.json(
                {
                    "name": case.get("name", ""),
                    "email": case.get("email", ""),
                    "phone": (
                        str(int(case["phone"])) if pd.notna(case.get("phone")) else ""
                    ),
                    "address": case.get("address", ""),
                    "device_id": case.get("device_id", ""),
                    "bank_account": case.get("bank_account", ""),
                    "ip": case.get("ip", ""),
                    "employer": case.get("employer", ""),
                }
            )

            st.write("**Loan**")

            def to_int(val):
                try:
                    return int(float(str(val).replace(",", "")))
                except Exception:
                    return 0

            st.json(
                {
                    "requested_amount": to_int(case.get("requested_amount", 0)),
                    "purpose": case.get("purpose", ""),
                    "income": to_int(case.get("income", 0)),
                    "expenses": to_int(case.get("expenses", 0)),
                    "credit_score": to_int(case.get("credit_score", 0)),
                    "prior_defaults": to_int(case.get("prior_defaults", 0)),
                }
            )

        with right:
            st.write("**Risk Scores**")
            st.dataframe(
                pd.DataFrame(
                    {
                        "rule_score": [case.get("rule_score", "")],
                        "ml_score": [case.get("ml_score", "")],
                        "final_risk": [case.get("final_risk", "")],
                        "risk_band": [case.get(band_col, "")],
                    }
                ),
                width="stretch",
            )

# ------------------------------------------------------------
#                 FOOTER
# ------------------------------------------------------------
st.markdown(
    "<div class='footer'>Demo • Synthetic data • v1.0</div>",
    unsafe_allow_html=True,
)
