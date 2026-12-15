"""Separate, loopback-only Streamlit app for aggregate PeakSig usage metrics."""

from collections import Counter, defaultdict
from pathlib import Path
from sqlite3 import Error as SQLiteError

import pandas as pd
import streamlit as st

from peaksig.usage_metrics import WORKFLOWS, percentile_range, read_weekly_usage, usage_db_path


def main() -> None:
    st.set_page_config(
        page_title="PeakSig internal usage",
        page_icon=Path(__file__).resolve().parent / "assets" / "branding" / "peaksig-logo-mark.svg",
        layout="wide",
    )
    if st.get_option("server.address") not in {"127.0.0.1", "::1"}:
        st.error("This internal dashboard must be bound to a loopback address.")
        st.stop()

    st.title("PeakSig internal usage")
    st.caption(
        "Weeks start on Monday (UTC). Only weeks with recorded runs are shown. "
        "Counts are analysis attempts, not users or visits."
    )
    try:
        if usage_db_path() is None:
            st.info("Set PEAKSIG_USAGE_DB to the same private database used by the PeakSig service.")
            return
        rows = [row for row in read_weekly_usage() if row[1] in WORKFLOWS]
    except (OSError, ValueError, SQLiteError):
        st.error("Usage data could not be read. Check the dashboard's database configuration and permissions.")
        return
    if not rows:
        st.info("No analysis runs have been recorded yet.")
        return

    success_buckets = defaultdict(Counter)
    failures = Counter()
    for week, workflow, succeeded, bucket, count in rows:
        if succeeded:
            success_buckets[week, workflow][bucket] += count
        else:
            failures[week, workflow] += count

    weeks = sorted({row[0] for row in rows}, reverse=True)
    summary = []
    for week in weeks:
        for workflow, (label, _) in WORKFLOWS.items():
            bins = success_buckets[week, workflow]
            completed = sum(bins.values())
            failed = failures[week, workflow]
            total = completed + failed
            summary.append({
                "Week of": week,
                "Workflow": label,
                "Runs": total,
                "Completed": completed,
                "Failed": failed,
                "Failure rate (%)": round(100 * failed / total, 1) if total else None,
                "Median runtime": percentile_range(bins, 0.5),
                "95th percentile runtime": percentile_range(bins, 0.95),
            })

    frame = pd.DataFrame(summary)
    st.subheader("Weekly runs")
    st.bar_chart(frame, x="Week of", y="Runs", color="Workflow", stack=True)
    st.subheader("Weekly failure rates")
    st.line_chart(frame[frame["Runs"] > 0], x="Week of", y="Failure rate (%)", color="Workflow")

    st.subheader("Weekly run times and outcomes")
    selected_week = st.selectbox("Week of (UTC)", weeks)
    details = frame[frame["Week of"] == selected_week].drop(columns="Week of")
    st.dataframe(
        details,
        hide_index=True,
        column_config={"Failure rate (%)": st.column_config.NumberColumn(format="%.1f")},
    )
    st.caption(
        "Run times are ranges estimated from a histogram of successful runs, not exact per-run values. "
        "A dash means no successful runs for that workflow and week."
    )
    with st.expander("What counts as a run?"):
        for label, action in WORKFLOWS.values():
            st.markdown(f"- **{label}:** {action}")
        st.write(
            "Examples count when they run a measured action. Validation rejections, navigation, "
            "downloads, and follow-up views and analyses are excluded. Interrupted runs without "
            "a recorded outcome are not counted."
        )


main()
