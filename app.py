import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="Premier League Quantitative Pricing Model",
    page_icon="⚽",
    layout="wide"
)

@st.cache_data
def load_data():
    df = pd.read_csv("data/predictions_master.csv")
    return df

df = load_data()

# --- HEADER ---
st.title("⚽ Premier League Quantitative Odds & Calibration Tracker")
st.markdown(
    "Pre-match 1X2 pricing generated via leakage-free rolling xG/Poisson modeling, "
    "opponent-adjusted strength ratings, and entropy-scaled bookmaker margin."
)

tab1, tab2, tab3 = st.tabs([
    "📊 Current Matchweek Odds",
    "🗂️ Evaluated Archive & Benchmarks",
    "⚙️ Methodology & Risk Notes"
])

# ==========================================
# TAB 1: CURRENT MATCHWEEK ODDS
# ==========================================
with tab1:
    upcoming = df[df["status"] == "upcoming"].copy()

    if upcoming.empty:
        st.info("No upcoming fixtures loaded right now. Check the Evaluated Archive tab for completed matchweeks.")
    else:
        latest_week = int(upcoming["week"].max())
        week_df = upcoming[upcoming["week"] == latest_week].copy()

        for col in ["true_p_H", "true_p_D", "true_p_A"]:
            week_df[col] = week_df[col] * 100.0

        st.subheader(f"Matchweek {latest_week} — Official Model Pricing Sheet")
        col1, col2, col3 = st.columns(3)
        col1.metric("Fixtures Priced", len(week_df))
        col2.metric("Avg. Book Overround", f"{week_df['margin_pct'].mean():.2f}%")
        col3.metric("Avg. Expected Total Goals", f"{(week_df['lambda_h'] + week_df['lambda_a']).mean():.2f}")

        display_cols = [
            "date", "home_team", "away_team",
            "lambda_h", "lambda_a",
            "true_p_H", "true_p_D", "true_p_A",
            "fair_odds_H", "fair_odds_D", "fair_odds_A",
            "vig_odds_H", "vig_odds_D", "vig_odds_A", "margin_pct"
        ]

        st.dataframe(
            week_df[display_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "date": st.column_config.TextColumn("Date"),
                "home_team": st.column_config.TextColumn("Home"),
                "away_team": st.column_config.TextColumn("Away"),
                "lambda_h": st.column_config.NumberColumn("Home xG Proj", format="%.2f"),
                "lambda_a": st.column_config.NumberColumn("Away xG Proj", format="%.2f"),
                "true_p_H": st.column_config.NumberColumn("True 1 (%)", format="%.1f%%"),
                "true_p_D": st.column_config.NumberColumn("True X (%)", format="%.1f%%"),
                "true_p_A": st.column_config.NumberColumn("True 2 (%)", format="%.1f%%"),
                "fair_odds_H": st.column_config.NumberColumn("Fair 1", format="%.2f"),
                "fair_odds_D": st.column_config.NumberColumn("Fair X", format="%.2f"),
                "fair_odds_A": st.column_config.NumberColumn("Fair 2", format="%.2f"),
                "vig_odds_H": st.column_config.NumberColumn("Book 1", format="%.2f"),
                "vig_odds_D": st.column_config.NumberColumn("Book X", format="%.2f"),
                "vig_odds_A": st.column_config.NumberColumn("Book 2", format="%.2f"),
                "margin_pct": st.column_config.NumberColumn("Vig %", format="%.2f%%"),
            }
        )

# ==========================================
# TAB 2: EVALUATED ARCHIVE & BENCHMARKS
# ==========================================
with tab2:
    archive = df[df["status"] == "completed"].copy()

    if archive.empty:
        st.info("Completed matchweeks will appear here once graded.")
    else:
        st.subheader("Out-of-Sample Calibration vs. Sharp Market Closing Lines (Bet365)")

        m1, m2, m3, m4 = st.columns(4)
        model_ll = archive["model_log_loss"].mean()
        b365_ll = archive["b365_log_loss"].mean()
        model_br = archive["model_brier"].mean()
        b365_br = archive["b365_brier"].mean()

        m1.metric("Model Multi-Class Log-Loss", f"{model_ll:.4f}", delta=f"{model_ll - b365_ll:+.4f} vs B365", delta_color="inverse")
        m2.metric("Bet365 Closing Log-Loss", f"{b365_ll:.4f}")
        m3.metric("Model Brier Score", f"{model_br:.4f}", delta=f"{model_br - b365_br:+.4f} vs B365", delta_color="inverse")
        m4.metric("Matches Evaluated", len(archive))

        weeks = sorted(archive["week"].unique(), reverse=True)
        selected_weeks = st.multiselect("Filter by Matchweek", options=weeks, default=weeks)
        filtered = archive[archive["week"].isin(selected_weeks)].copy()

        filtered["score"] = (
            filtered["home_goals"].fillna(0).astype(int).astype(str)
            + " - "
            + filtered["away_goals"].fillna(0).astype(int).astype(str)
        )
        for col in ["true_p_H", "true_p_D", "true_p_A"]:
            filtered[col] = filtered[col] * 100.0

        archive_cols = [
            "week", "date", "home_team", "away_team", "score", "result",
            "true_p_H", "true_p_D", "true_p_A",
            "vig_odds_H", "vig_odds_D", "vig_odds_A",
            "B365CH", "B365CD", "B365CA",
            "model_log_loss", "loss_diff"
        ]

        st.dataframe(
            filtered[archive_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "week": st.column_config.NumberColumn("MW", format="%d"),
                "date": st.column_config.TextColumn("Date"),
                "home_team": st.column_config.TextColumn("Home"),
                "away_team": st.column_config.TextColumn("Away"),
                "score": st.column_config.TextColumn("Score"),
                "result": st.column_config.TextColumn("Res"),
                "true_p_H": st.column_config.NumberColumn("P(H)", format="%.1f%%"),
                "true_p_D": st.column_config.NumberColumn("P(D)", format="%.1f%%"),
                "true_p_A": st.column_config.NumberColumn("P(A)", format="%.1f%%"),
                "vig_odds_H": st.column_config.NumberColumn("Model 1", format="%.2f"),
                "vig_odds_D": st.column_config.NumberColumn("Model X", format="%.2f"),
                "vig_odds_A": st.column_config.NumberColumn("Model 2", format="%.2f"),
                "B365CH": st.column_config.NumberColumn("B365 Close 1", format="%.2f"),
                "B365CD": st.column_config.NumberColumn("B365 Close X", format="%.2f"),
                "B365CA": st.column_config.NumberColumn("B365 Close 2", format="%.2f"),
                "model_log_loss": st.column_config.NumberColumn("Log-Loss", format="%.3f"),
                "loss_diff": st.column_config.NumberColumn("Loss Diff vs B365", format="%+.3f"),
            }
        )

# ==========================================
# TAB 3: METHODOLOGY & RISK NOTES
# ==========================================
with tab3:
    st.subheader("Pipeline Architecture")
    st.markdown("""
    * **Strict Temporal Integrity:** All features are computed in a team-centric long dataframe using `.shift(1)` prior to rolling EWMA aggregation, ensuring zero target leakage across matchweeks.
    * **Feature Engineering:** Combines exponentially weighted moving averages (overall & venue-split xG, shots on target, corners, half-time goals), schedule congestion (`rest_days`, `matches_last_14d`), and iterative opponent-adjusted xG attack/defense ratings.
    * **Scoreline Distribution Pricing:** Regularized Poisson regression estimates expected home and away goals ($\\lambda_H, \\lambda_A$), projecting a $9 \\times 9$ scoreline probability matrix to derive coherent 1X2 probabilities.
    * **Dynamic Margin Application:** Bookmaker overround scales dynamically via normalized Shannon entropy ($4.0\\%$ to $6.5\\%$), widening margins on high-variance matchups.
    """)

st.divider()
st.caption(
    "Disclaimer: Non-commercial data science portfolio project for analytical and educational demonstration only. "
    "No wagering services or betting advice are provided."
)
