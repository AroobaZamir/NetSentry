"""NetSentry dashboard. Run with: streamlit run app/dashboard.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from netsentry import predict  # noqa: E402

st.set_page_config(page_title="NetSentry", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Preparing models. The first start takes a while...")
def get_models():
    return predict.load_models()


st.title("🛡️ NetSentry")
st.write("Machine learning intrusion detection for network flow records.")
st.warning(
    "Research demo, not a security product. On the UNSW-NB15 test set it "
    "caught 96.94% of attacks but also flagged 17.60% of normal records."
)

try:
    models, sample = get_models()
except Exception as error:
    st.error(f"Could not prepare the models: {error}")
    st.stop()

source = st.radio("Data", ["Sample rows", "Upload a CSV"], horizontal=True)

if source == "Sample rows":
    frame = sample
    st.caption("200 random rows from the UNSW-NB15 test set.")
else:
    st.download_button(
        "Download an example CSV", sample.to_csv(index=False),
        "netsentry_example.csv", "text/csv")
    uploaded = st.file_uploader("CSV with UNSW-NB15 feature columns", type="csv")
    if uploaded is None:
        st.stop()
    try:
        frame = pd.read_csv(uploaded, encoding="utf-8-sig")
    except (ValueError, UnicodeDecodeError):
        st.error("This file could not be read as a CSV.")
        st.stop()

try:
    results = predict.predict(frame, models)
except ValueError as error:
    st.error(str(error))
    st.stop()

alerts = results[results["verdict"] == "Attack"]
first, second, third = st.columns(3)
first.metric("Records", len(results))
second.metric("Alerts", len(alerts))
third.metric("Alert share", f"{len(alerts) / len(results):.1%}")

if not alerts.empty:
    st.subheader("Suggested attack types")
    st.bar_chart(alerts["suggested_type"].value_counts())
    st.caption("Types marked Poor are often wrong. Treat them as hints only.")

st.subheader("Results")
only_alerts = st.checkbox("Show alerts only")
st.dataframe(alerts if only_alerts else results, hide_index=True)
st.download_button(
    "Download results", results.to_csv(index=False),
    "netsentry_results.csv", "text/csv")

st.divider()
st.caption(
    f"Alert threshold: {models['threshold']:.4f}. Data: UNSW-NB15 "
    "(Moustafa and Slay, MilCIS 2015), for academic use."
)
