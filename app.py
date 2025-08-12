# app.py — Streamlit UI for Credit Risk Scoring (stateful)
# Run:  streamlit run app.py

import io
import time
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Risk Scoring", page_icon="📈", layout="wide")

@st.cache_resource(show_spinner=False)
def load_bundle(path: str):
    # Loads the joblib bundle { pipeline, … } and caches by path
    return joblib.load(path)

def predict_df(bundle, df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    pipe = bundle["pipeline"]
    proba = pipe.predict_proba(df)[:, 1]
    pred = (proba >= threshold).astype(int)
    out = df.copy()
    out["default_prob"] = proba
    out["default_pred"] = pred
    return out

# ---------- Sidebar: model loading ----------
with st.sidebar:
    st.header("Model")
    model_path = st.text_input("Model path", value=st.session_state.get("model_path", "model.joblib"))
    load_clicked = st.button("Load model", type="primary", use_container_width=True)

    if load_clicked:
        try:
            t0 = time.time()
            st.session_state.bundle = load_bundle(model_path)
            st.session_state.model_path = model_path
            st.success(f"Loaded in {time.time()-t0:.2f}s")
        except Exception as e:
            st.error(f"Failed to load model: {e}")

    st.markdown("---")
    st.write("Tips:")
    st.code("python risk_mvp.py --train data.csv --model model.joblib", language="bash")
    st.code("python risk_mvp.py --make-new data.csv --out new_applications.csv", language="bash")

# ---------- Header ----------
st.title("📈 Credit Risk Scoring — Demo")
st.caption("Load a trained model, upload applications CSV (no `default`), and download predictions.")

# ---------- Main controls ----------
c1, c2 = st.columns([2, 1], gap="large")
with c1:
    uploaded = st.file_uploader("Upload CSV (same columns as training; exclude `default`)", type=["csv"])
with c2:
    threshold = st.slider("Decision threshold", 0.0, 1.0, 0.50, 0.01,
                          help="Used for classification (1 if prob ≥ threshold).")

run_ok = st.button("Run prediction", type="primary", use_container_width=True)

# ---------- Prediction flow ----------
if run_ok:
    if "bundle" not in st.session_state:
        st.warning("Load a model first (left sidebar).")
    elif not uploaded:
        st.warning("Upload a CSV first.")
    else:
        try:
            df = pd.read_csv(uploaded)
            if "default" in df.columns:
                st.warning("Uploaded CSV contains `default`. Please remove the target column for inference.")
            else:
                with st.spinner("Scoring…"):
                    out = predict_df(st.session_state.bundle, df, threshold)
                st.success(f"Predicted {len(out)} rows.")

                st.subheader("Preview")
                st.dataframe(out.head(20), use_container_width=True)

                # Download predictions
                csv_bytes = out.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download predictions CSV",
                    data=csv_bytes,
                    file_name="preds.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

                # Quick summary metric
                risky_rate = (out["default_pred"] == 1).mean()
                st.metric("Risky (pred=1) rate", f"{100*risky_rate:.1f}%")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ---------- Model metadata / features ----------
with st.expander("Show model details"):
    if "bundle" not in st.session_state:
        st.info("Load a model to view details.")
    else:
        b = st.session_state.bundle
        meta_cols = ["version", "model_type", "roc_auc", "pr_auc"]
        meta = {k: b.get(k) for k in meta_cols if k in b}
        if meta:
            st.write("**Metadata**")
            st.json(meta)
        # Feature names
        try:
            feats = b["pipeline"].named_steps["pre"].get_feature_names_out()
            st.write("**Features**")
            st.dataframe(pd.DataFrame({"feature": feats}))
        except Exception as e:
            st.write(f"(Could not extract feature names: {e})")

st.markdown("---")
st.caption("Built with Streamlit • Model trained by risk_mvp.py")
