"""
FairCheck AI – Detecting Bias in Automated Decisions
Hackathon prototype: Streamlit + Pandas + Plotly
"""

from __future__ import annotations

from pathlib import Path

import io
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from io import StringIO
from datetime import datetime

# ---------------------------------------------------------------------------
# Upload parsing
# ---------------------------------------------------------------------------
def load_data_from_file(uploaded_file) -> pd.DataFrame:
    """
    Load a supported file from Streamlit's uploader into a pandas DataFrame.
    """
    if uploaded_file is None:
        return pd.DataFrame()

    name = str(getattr(uploaded_file, "name", "")).lower().strip()
    df = None

    if name.endswith(".csv"):
        """
        Load a CSV from Streamlit's file uploader or return empty DataFrame on error.
        """
        try:
            df = pd.read_csv(io.BytesIO(uploaded_file.read()))
        except Exception:
            df = pd.DataFrame()

    elif name.endswith(".pdf"):
        try:
            import pdfplumber

            with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
                for page in pdf.pages:
                    tables = page.extract_tables() or []
                    if tables:
                        table = tables[0]
                        if not table or len(table) < 2:
                            break
                        headers = table[0]
                        rows = table[1:]
                        df = pd.DataFrame(rows, columns=headers)
                        break

            if df is None:
                st.error("No structured data found in PDF. Make sure the PDF contains actual tables.")
                st.stop()
        except Exception:
            st.error("Failed to process this file. Please upload a valid table format.")
            st.stop()

    elif name.endswith(".docx"):
        try:
            from docx import Document

            doc = Document(io.BytesIO(uploaded_file.read()))
            if not doc.tables:
                st.error("No tables found in DOCX file.")
                st.stop()

            table = doc.tables[0]
            rows = []
            for r in table.rows:
                rows.append([c.text.strip() for c in r.cells])

            if not rows or len(rows) < 2:
                st.error("No tables found in DOCX file.")
                st.stop()

            headers = rows[0]
            data = rows[1:]
            df = pd.DataFrame(data, columns=headers)
        except Exception:
            st.error("Failed to process this file. Please upload a valid table format.")
            st.stop()

    elif name.endswith((".png", ".jpg", ".jpeg")):
        try:
            import re
            import pytesseract
            from PIL import Image

            image = Image.open(io.BytesIO(uploaded_file.read()))
            raw = pytesseract.image_to_string(image)
            lines = [ln.strip() for ln in (raw or "").splitlines()]
            lines = [ln for ln in lines if ln]

            if len(lines) < 2:
                st.error("Could not extract structured data from image. Ensure the image contains a clearly formatted table.")
                st.stop()

            parsed = [re.split(r"\t+|\s{2,}", ln) for ln in lines]
            parsed = [[c.strip() for c in row if c.strip() != ""] for row in parsed]

            headers = parsed[0]
            data = parsed[1:]

            if len(headers) < 2:
                st.error("Could not extract structured data from image. Ensure the image contains a clearly formatted table.")
                st.stop()

            expected = len(headers)
            if any(len(r) != expected for r in data):
                st.error("Could not extract structured data from image. Ensure the image contains a clearly formatted table.")
                st.stop()

            df = pd.DataFrame(data, columns=headers)
        except Exception:
            st.error("Failed to process this file. Please upload a valid table format.")
            st.stop()

    else:
        st.error("Unsupported file format.")
        st.stop()

    if df is None or df.empty or (len(df.columns) < 2):
        st.error("Could not extract structured tabular data from this file.")
        st.stop()

    return df

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = BASE_DIR / "sample_data.csv"

def load_data(uploaded_file) -> pd.DataFrame:
    """
    Load a CSV from Streamlit's file uploader or return empty DataFrame on error.
    """
    if uploaded_file is None:
        return pd.DataFrame()
    try:
        df = pd.read_csv(uploaded_file)
        return df
    except Exception:
        return pd.DataFrame()


def load_sample_data() -> pd.DataFrame:
    """Load bundled sample_data.csv for instant demo."""
    if not SAMPLE_CSV.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(SAMPLE_CSV)
    except Exception:
        return pd.DataFrame()


def detect_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """
    Auto-detect group and outcome columns using STRICT full-name matching only
    (lowercased column name must equal a keyword — no substring matching).
    Returns original column names from df; either may be None if not found.
    """
    if df is None or df.empty:
        return None, None

    outcome_keywords = ["selected", "approved", "hired", "target", "label", "outcome"]
    group_keywords = ["gender", "sex", "age", "race", "group"]

    outcome_col = None
    group_col = None

    # Strict exact match on normalized names; preserve df column order (first wins)
    for orig in df.columns:
        col = str(orig).strip().lower()
        if col in outcome_keywords:
            outcome_col = orig
            break

    for orig in df.columns:
        col = str(orig).strip().lower()
        if col in group_keywords:
            group_col = orig
            break

    return group_col, outcome_col


def validate_outcome_numeric_binary(df: pd.DataFrame, outcome_col: str) -> str | None:
    """
    Require numeric dtype and values in {0, 1} only (missing values allowed; they are dropped later).
    Returns an error message string if invalid, else None.
    """
    if outcome_col not in df.columns:
        return "Outcome column is not in the dataset."
    s = df[outcome_col]
    if not pd.api.types.is_numeric_dtype(s):
        return "Outcome column must be numeric with values 0 and 1 only."
    num = pd.to_numeric(s, errors="coerce")
    rest = num.dropna()
    if rest.empty:
        return "Outcome column has no valid numeric values."
    ok = ((rest == 0) | (rest == 1))
    if not bool(ok.all()):
        return "Outcome column must contain only 0 and 1."
    return None


def calculate_bias(df: pd.DataFrame, group_col: str, outcome_col: str) -> dict:
    """
    Compute selection rate per group, disparate impact (80% rule style), and fairness score.

    Selection rate = positives / group size (positives = outcome 1).
    Disparate impact = min(rate) / max(rate) across groups (only if max > 0).
    Fairness score = disparate impact as 0–100 (higher is fairer).
    """
    empty = {
        "selection_rates": pd.DataFrame(),
        "disparate_impact": None,
        "fairness_score": None,
        "is_fair": True,
        "error": None,
        "counts": pd.DataFrame(),
    }

    if df is None or df.empty or not group_col or not outcome_col:
        empty["error"] = "Missing data or columns."
        return empty

    if group_col not in df.columns or outcome_col not in df.columns:
        empty["error"] = "Chosen columns are not in the dataset."
        return empty

    work = df[[group_col, outcome_col]].copy()
    work = work.dropna(subset=[group_col])
    # Outcome validated upstream as numeric 0/1
    work["_y"] = pd.to_numeric(work[outcome_col], errors="coerce")
    work = work.dropna(subset=["_y"])

    if work.empty:
        empty["error"] = "No valid rows after removing missing or invalid outcomes."
        return empty

    # Aggregate per group
    grp = work.groupby(group_col, dropna=False)["_y"]
    counts = grp.agg(["count", "sum"])
    counts.columns = ["total", "selected"]
    counts["selection_rate"] = counts["selected"] / counts["total"].replace(0, float("nan"))

    rates = counts["selection_rate"].dropna()
    if rates.empty or len(rates) < 1:
        empty["error"] = "Could not compute selection rates."
        return empty

    r_min = float(rates.min())
    r_max = float(rates.max())

    if r_max <= 0:
        disparate = None
        is_fair = True
    elif r_min < 0 or r_max > 1:
        empty["error"] = "Outcome values could not be interpreted as binary 0/1."
        return empty
    else:
        disparate = r_min / r_max if r_max > 0 else None
        # 80% rule: below 0.8 suggests disparate impact concern
        is_fair = disparate is not None and disparate >= 0.8

    fairness_score = disparate * 100.0 if disparate is not None else None

    return {
        "selection_rates": counts.reset_index().rename(columns={group_col: "group"}),
        "disparate_impact": disparate,
        "fairness_score": fairness_score,
        "is_fair": is_fair,
        "error": None,
        "counts": counts,
    }


def fairness_band(di: float | None) -> tuple[str, str]:
    """
    Convert DI into a simple band for hackathon demos.
    Returns (band, color) where band is one of: biased / warning / fair / unknown.
    """
    if di is None or pd.isna(di):
        return "unknown", "#94a3b8"  # slate
    if di < 0.8:
        return "biased", "#ef4444"  # red
    if di < 0.9:
        return "warning", "#f59e0b"  # amber
    return "fair", "#22c55e"  # green


def render_di_indicator(di: float | None):
    """
    Visual indicator for DI using a progress bar + colored label.
    st.progress itself isn't color-customizable, so we pair it with a colored tag.
    """
    band, color = fairness_band(di)
    value = 0.0 if di is None or pd.isna(di) else float(max(0.0, min(1.0, di)))

    st.progress(value)
    label = {
        "biased": "Biased (DI < 0.8)",
        "warning": "Warning (0.8–0.9)",
        "fair": "Fair (> 0.9)",
        "unknown": "Unknown",
    }[band]
    st.markdown(
        f"""
        <div style="display:inline-block;padding:6px 10px;border-radius:999px;
                    background:{color}20;border:1px solid {color}55;color:{color};
                    font-weight:600;">
            {label}
        </div>
        """,
        unsafe_allow_html=True,
    )


def selection_rate_insights(selection_df: pd.DataFrame) -> dict:
    """
    Produce simple explainability strings from the selection-rate table.
    Expects columns: group, total, selected, selection_rate
    """
    if selection_df is None or selection_df.empty or "selection_rate" not in selection_df.columns:
        return {"error": "No selection-rate data available."}

    df = selection_df.copy()
    # Ensure consistent column names
    if "group" not in df.columns:
        # fallback: assume first non-metric column is the group label
        name_cols = [c for c in df.columns if c not in ("total", "selected", "selection_rate")]
        if name_cols:
            df = df.rename(columns={name_cols[0]: "group"})

    df["selection_rate"] = pd.to_numeric(df["selection_rate"], errors="coerce")
    df = df.dropna(subset=["selection_rate"])
    if df.empty:
        return {"error": "Could not compute selection-rate insights."}

    best = df.loc[df["selection_rate"].idxmax()]
    worst = df.loc[df["selection_rate"].idxmin()]
    abs_diff = float(best["selection_rate"] - worst["selection_rate"])

    # Friendly, demo-ready sentence
    under = str(worst["group"])
    over = str(best["group"])
    sentence = f"{under} are under-selected compared to {over}."

    # Format rates as readable strings (e.g., Male: 75%)
    rates_list = [
        f"{str(row['group'])}: {float(row['selection_rate']):.0%}"
        for _, row in df.sort_values("selection_rate", ascending=False).iterrows()
    ]

    return {
        "rates_list": rates_list,
        "abs_diff": abs_diff,
        "best_group": over,
        "worst_group": under,
        "sentence": sentence,
    }


def simulate_fair_data(df: pd.DataFrame, group_col: str, outcome_col: str) -> pd.DataFrame:
    """
    Simple 'before vs after' simulation for demos (beginner-friendly).

    Requirements:
    - Do NOT modify the original dataframe (work on a copy).
    - Find the group with the LOWEST selection rate.
    - Randomly flip some 0 -> 1 within that group only (do not touch other groups).
    - Aim to move that group's selection rate closer to ~50–60%.
    """
    work = df.copy(deep=True)
    if work.empty or group_col not in work.columns or outcome_col not in work.columns:
        return work

    # Compute current per-group selection rates (numeric 0/1 validated upstream)
    tmp = work[[group_col, outcome_col]].copy()
    tmp["_y"] = pd.to_numeric(tmp[outcome_col], errors="coerce")
    tmp = tmp.dropna(subset=[group_col, "_y"])
    if tmp.empty:
        return work

    rates = tmp.groupby(group_col)["_y"].mean()
    if rates.empty:
        return work

    # Find lowest-rate group and try to lift it toward ~55%
    lowest_group = rates.idxmin()
    target_rate = 0.55

    group_mask = (tmp[group_col] == lowest_group)
    group_total = int(group_mask.sum())
    if group_total <= 0:
        return work

    current_selected = int(tmp.loc[group_mask, "_y"].sum())
    desired_selected = int(round(target_rate * group_total))
    flips_needed = max(0, desired_selected - current_selected)
    if flips_needed <= 0:
        return work

    # Candidate rows (within the lowest group) where outcome == 0
    candidates = work[(work[group_col] == lowest_group) & (work[outcome_col] == 0)]
    if candidates.empty:
        return work

    flips = min(flips_needed, len(candidates))
    to_flip_idx = candidates.sample(n=flips, random_state=42).index
    work.loc[to_flip_idx, outcome_col] = 1
    return work


def plot_results(selection_df: pd.DataFrame, group_label: str = "Group") -> go.Figure:
    """
    Bar chart: selection rate by group (Plotly, dark-friendly colors).
    """
    fig = go.Figure()
    if selection_df is None or selection_df.empty or "selection_rate" not in selection_df.columns:
        fig.add_annotation(
            text="No data to plot",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color="#aaa", size=16),
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            height=400,
        )
        return fig

    # Find group column name (first column that isn't total/selected/selection_rate)
    name_cols = [c for c in selection_df.columns if c not in ("total", "selected", "selection_rate")]
    xcol = name_cols[0] if name_cols else selection_df.columns[0]

    fig.add_bar(
        x=selection_df[xcol].astype(str),
        y=selection_df["selection_rate"],
        marker_color="#3b82f6",
        text=[f"{v:.1%}" for v in selection_df["selection_rate"]],
        textposition="outside",
        hovertemplate="%{x}<br>Selection rate: %{y:.2%}<extra></extra>",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font=dict(color="#e6e6e6"),
        xaxis_title=group_label,
        yaxis_title="Selection rate",
        yaxis_tickformat=".0%",
        height=420,
        margin=dict(t=40, b=60),
    )
    fig.update_yaxes(range=[0, min(1.15, float(selection_df["selection_rate"].max()) * 1.25 + 0.05)])
    return fig


def inject_dark_css():
    """Minimal dark theme tweaks for Streamlit."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1rem; max-width: 1100px; }
        div[data-testid="stMetricValue"] { font-size: 1.6rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="FairCheck AI Dashboard",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_dark_css()

    st.title("FairCheck AI Dashboard")
    st.caption("Detecting bias in automated decisions — selection rates & disparate impact (80% rule)")

    st.markdown(
        """
        This dashboard compares **selection rates** across groups and computes **Disparate Impact** (min rate ÷ max rate).  
        Values below **0.8** are flagged as potentially unfair (80% rule style).
        """
    )
    st.info(
        "Bias occurs when one group has significantly different selection rates compared to others."
    )

    # Demo mode: switch between bundled biased sample and a simulated fair variant.
    demo_choice = st.selectbox(
        "Select Demo Dataset",
        options=["Sample (biased)", "Simulated Fair"],
        index=0,
        help="Quickly switch datasets for live demos.",
    )

    # Session: use sample until user uploads
    if "use_sample" not in st.session_state:
        st.session_state["use_sample"] = True

    uploaded = st.file_uploader(
        "Upload a CSV file",
        type=["csv", "pdf", "docx", "png", "jpg", "jpeg"],
        help="Columns should include a group and a binary outcome.",
    )
    st.caption("Supported formats: CSV, PDF (tables), DOCX (tables), Images (simple tables via OCR)")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Load sample dataset (demo)", type="secondary"):
            st.session_state["use_sample"] = True
            st.rerun()
    with col_b:
        if uploaded is not None:
            st.session_state["use_sample"] = False

    # Load dataframe
    if uploaded is not None:
        df = load_data_from_file(uploaded)
        st.subheader("Dataset Preview")
        st.dataframe(df.head())
        st.session_state["use_sample"] = False
    elif st.session_state.get("use_sample", True):
        df = load_sample_data()
        if not df.empty:
            st.info("Showing **sample_data.csv** — upload your own CSV to analyze other data.")
    else:
        df = load_data(None)

    # Empty data: distinguish failed upload vs nothing selected yet
    if df is None or df.empty:
        if uploaded is not None:
            st.error("Could not read that CSV. Check the file format and try again.")
        else:
            st.warning("No data loaded. Upload a CSV or use the sample dataset button.")
        st.stop()

    st.subheader("Dataset preview")
    st.dataframe(df.head(15), use_container_width=True)

    auto_group, auto_outcome = detect_columns(df)
    all_cols = list(df.columns)

    if auto_group is None or auto_outcome is None:
        st.warning("Auto-detection failed. Please select columns manually.")

    # Default indices: use strict auto-detect when both match; otherwise first columns
    if auto_group in all_cols:
        idx_group = all_cols.index(auto_group)
    else:
        idx_group = 0
    if auto_outcome in all_cols:
        idx_outcome = all_cols.index(auto_outcome)
    elif len(all_cols) > 1:
        idx_outcome = 1 if idx_group == 0 else 0
    else:
        idx_outcome = 0

    c1, c2 = st.columns(2)
    with c1:
        group_col = st.selectbox(
            "Group (protected attribute) column",
            options=all_cols,
            index=idx_group,
            help="Matched by exact column name (e.g. gender). Choose manually if auto-detect failed.",
        )
    with c2:
        outcome_col = st.selectbox(
            "Outcome column (e.g. selected / hired)",
            options=all_cols,
            index=idx_outcome,
            help="Must be numeric 0/1 only. Matched by exact name (e.g. selected).",
        )

    # Invalid: same column for both roles (would skew rates)
    if group_col == outcome_col:
        st.error("Group and outcome columns must be different. Pick two separate columns.")
        st.stop()

    outcome_err = validate_outcome_numeric_binary(df, outcome_col)
    if outcome_err:
        st.error(outcome_err)
        st.stop()

    # Apply demo-mode transformation (only when NOT using an uploaded file)
    # This keeps the main logic untouched for real user datasets.
    if uploaded is None and demo_choice == "Simulated Fair":
        df = simulate_fair_data(df, group_col, outcome_col)

    results = calculate_bias(df, group_col, outcome_col)

    if results["error"]:
        st.error(results["error"])
        st.stop()

    di = results["disparate_impact"]
    fair = results["is_fair"]
    score = results["fairness_score"]

    st.subheader("⚠️ Bias Alert")
    # Smart insight message (requested wording)
    if di is not None and di < 0.8:
        st.error("⚠️ Bias detected: One group is significantly disadvantaged.")
    else:
        st.success("✅ No major bias detected.")

    st.subheader("📊 Metrics")
    m1, m2, m3 = st.columns([1.2, 1.2, 1.6])
    with m1:
        st.metric(
            "Disparate Impact",
            f"{di:.3f}" if di is not None else "—",
            help="min(selection rate) ÷ max(selection rate) across groups.",
        )
    with m2:
        st.metric(
            "Fairness Score",
            f"{score:.1f}" if score is not None else "—",
            help="Same as DI × 100 (0–100; higher is fairer).",
        )
    with m3:
        st.caption("Fairness Score visualization")
        render_di_indicator(di)

    st.subheader("📈 Group Comparison")
    fig = plot_results(results["selection_rates"], group_label=group_col)
    st.plotly_chart(fig, use_container_width=True, key="group_comparison_chart")

    st.subheader("🧠 Insights")
    insights = selection_rate_insights(results["selection_rates"])
    if insights.get("error"):
        st.warning(insights["error"])
    else:
        st.markdown("**Selection rate per group**")
        st.write(", ".join(insights["rates_list"]))
        st.markdown(f"**Absolute difference (best − worst):** {insights['abs_diff']:.1%}")
        st.info(insights["sentence"])

    st.markdown("**Suggested Actions:**")
    st.write("- Balance dataset")
    st.write("- Reweight underrepresented group")
    st.write("- Review training data")

    st.subheader("Before vs After Simulation")
    st.caption("Demo tool: boost the lowest-selected group by flipping some 0 → 1 (original data is unchanged).")

    # Requirement: button-triggered simulation using a COPY
    if st.button("Simulate Fair Data", type="primary"):
        st.session_state["df_simulated"] = simulate_fair_data(df, group_col, outcome_col)

    df_simulated = st.session_state.get("df_simulated")
    if isinstance(df_simulated, pd.DataFrame) and not df_simulated.empty:
        before = calculate_bias(df, group_col, outcome_col)
        after = calculate_bias(df_simulated, group_col, outcome_col)

        old_di = before.get("disparate_impact")
        new_di = after.get("disparate_impact")

        st.markdown("**Before vs After**")
        c_before, c_after = st.columns(2)
        with c_before:
            st.markdown("**Before**")
            st.metric("DI", f"{old_di:.3f}" if old_di is not None else "—")
        with c_after:
            st.markdown("**After**")
            st.metric("DI", f"{new_di:.3f}" if new_di is not None else "—")

        if (old_di is not None) and (new_di is not None) and (new_di > old_di):
            st.success("Fairness improved after simulation")

        cc1, cc2 = st.columns(2)
        with cc1:
            st.plotly_chart(
                plot_results(before.get("selection_rates"), group_label=group_col),
                use_container_width=True,
                key="before_chart",
            )
        with cc2:
            st.plotly_chart(
                plot_results(after.get("selection_rates"), group_label=group_col),
                use_container_width=True,
                key="after_chart",
            )

    st.subheader("Download Report")
    status = "Fair" if (di is not None and di >= 0.8) else "Biased"
    bias_flag = "Yes" if (di is not None and di < 0.8) else "No"
    timestamp = datetime.now().isoformat(timespec="seconds")
    dataset_name = "Uploaded CSV" if uploaded is not None else demo_choice

    # Simple, readable selection-rate summary text for export
    selection_rates_df = results.get("selection_rates", pd.DataFrame())
    if isinstance(selection_rates_df, pd.DataFrame) and (not selection_rates_df.empty) and ("selection_rate" in selection_rates_df.columns):
        # Prefer the standardized 'group' column produced by calculate_bias
        group_field = "group" if "group" in selection_rates_df.columns else selection_rates_df.columns[0]
        selection_rate_per_group = ", ".join(
            f"{str(row[group_field])}: {float(row['selection_rate']):.2f}"
            for _, row in selection_rates_df.iterrows()
        )
        difference_between_groups = float(selection_rates_df["selection_rate"].max() - selection_rates_df["selection_rate"].min())
    else:
        selection_rate_per_group = ""
        difference_between_groups = None

    if bias_flag == "Yes":
        recommendation = "Review decision rules and rebalance training data for the disadvantaged group."
    else:
        recommendation = "Continue monitoring fairness as data and policies change."

    report_df = pd.DataFrame(
        [
            {
                "timestamp": timestamp,
                "dataset_name": dataset_name,
                "group_column": str(group_col),
                "outcome_column": str(outcome_col),
                "disparate_impact": None if di is None else float(di),
                "fairness_status": status,
                "selection_rate_per_group": selection_rate_per_group,
                "difference_between_groups": difference_between_groups,
                "bias_flag": bias_flag,
                "recommendation": recommendation,
            }
        ]
    )
    csv_bytes = report_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download summary CSV",
        data=csv_bytes,
        file_name="faircheck_report.csv",
        mime="text/csv",
    )

    with st.expander("Technical details"):
        st.write("**Selection rates**")
        st.dataframe(results["selection_rates"], use_container_width=True)
        st.markdown(
            """
            - **Selection rate** = (number of positive outcomes) / (group size).  
            - **Disparate impact** = minimum selection rate ÷ maximum selection rate.  
            - If **DI < 0.8**, we show **Bias Detected** (hackathon-style threshold).
            """
        )


if __name__ == "__main__":
    main()
