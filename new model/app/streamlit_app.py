"""
F1 2026 Race Predictor — Streamlit Dashboard
Auto-loads latest prediction. No user input required.
Run: streamlit run app/streamlit_app.py
"""

import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

import config


def load_latest_prediction() -> dict | None:
    """Auto-detect and load latest prediction JSON."""
    pred_dir = Path(config.PREDICTIONS_DIR)
    if not pred_dir.exists():
        return None
    files = list(pred_dir.glob("round_*_prediction.json"))
    if not files:
        return None
    latest = max(files, key=lambda p: p.stat().st_mtime)
    with open(latest) as f:
        return json.load(f)


def load_training_log() -> list:
    """Load training log for accuracy history."""
    log_path = Path(config.MODELS_DIR) / "training_log.json"
    if not log_path.exists():
        return []
    with open(log_path) as f:
        return json.load(f)


def load_model_feature_importance() -> dict | None:
    """Load feature importance from model if available."""
    import joblib
    model_path = Path(config.MODELS_DIR) / "best_model.pkl"
    if not model_path.exists():
        return None
    model = joblib.load(model_path)
    if hasattr(model, "feature_importances_"):
        return model.feature_importances_
    if hasattr(model, "m1") and hasattr(model.m1, "feature_importances_"):
        return model.m1.feature_importances_
    if hasattr(model, "estimators_"):
        est = model.estimators_[0]
        if hasattr(est, "feature_importances_"):
            return est.feature_importances_
    return None


def get_feature_names() -> list:
    """Get feature names from saved model metadata."""
    fn_path = Path(config.MODELS_DIR) / "feature_names.json"
    if fn_path.exists():
        with open(fn_path) as f:
            return json.load(f)
    fp = Path(config.PROCESSED_DATA_DIR) / "features_master.csv"
    if not fp.exists():
        return []
    import pandas as pd
    df = pd.read_csv(fp, nrows=1)
    exclude = ["year", "round", "driver_id", "constructor_id", "circuit_id", config.TARGET_COLUMN]
    return [c for c in df.columns if c not in exclude and c != "final_position"]


def main():
    st.set_page_config(page_title="F1 2026 Race Predictor", layout="wide")
    st.title("F1 2026 Race Predictor")

    pred = load_latest_prediction()
    log_data = load_training_log()

    if pred:
        round_num = pred.get("round", "?")
        circuit = pred.get("circuit", "Unknown")
        sessions = pred.get("sessions_used", [])
        model_type = pred.get("model_type", "Unknown")
        completed = 0
        for e in reversed(log_data):
            if "completed_2026_races" in e:
                completed = e["completed_2026_races"]
                break

        st.header(f"Round {round_num} — {circuit}")
        st.caption(f"Sessions used: {', '.join(sessions) or 'None'} | Model: {model_type} | 2026 races trained on: {completed}")

        tab1, tab2, tab3, tab4 = st.tabs(["Prediction", "Feature Importance", "Last Race Accuracy", "Season Tracker"])

        with tab1:
            st.subheader("Predicted Finishing Order")
            pred_list = pred.get("prediction", [])
            for p in pred_list:
                col1, col2, col3 = st.columns([1, 4, 3])
                with col1:
                    st.metric("Pos", f"P{p['rank']}")
                with col2:
                    st.write(p.get("driver", "?"))
                with col3:
                    st.write(p.get("team", "?"))
                # Confidence bar (inverse of predicted position spread)
                margin = p.get("predicted_position", p["rank"])
                st.progress(min(1.0, max(0, 1 - (margin - 1) / 22)))  # Rough confidence

        with tab2:
            st.subheader("Top 20 Feature Importance")
            imp = load_model_feature_importance()
            names = get_feature_names()
            if imp is not None and names and len(imp) == len(names):
                import pandas as pd
                df_imp = pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False).head(20)
                st.bar_chart(df_imp.set_index("feature")["importance"])
            else:
                st.info("Feature importance not available")

        with tab3:
            st.subheader("Last Race: Predicted vs Actual")
            if log_data:
                last = log_data[-1]
                if "podium_accuracy" in last:
                    st.metric("Podium Accuracy", f"{last.get('podium_accuracy', 0)*100:.1f}%")
                    st.metric("Mean Position Error", f"{last.get('mean_position_error', 0):.2f}")
                st.json(last)
            else:
                st.info("No evaluation data yet")

        with tab4:
            st.subheader("Season Accuracy Trend")
            if log_data:
                rounds = [e.get("round") for e in log_data if "round" in e]
                accs = [e.get("podium_accuracy", e.get("top3_accuracy", 0)) * 100 for e in log_data if "podium_accuracy" in e or "top3_accuracy" in e]
                if rounds and accs:
                    import pandas as pd
                    df = pd.DataFrame({"Round": rounds, "Top-3 Accuracy %": accs})
                    st.line_chart(df.set_index("Round"))
                else:
                    st.info("Accuracy data not yet available")
            else:
                st.info("Run pipeline after a race to see accuracy trend")
    else:
        st.warning("No prediction found. Run: python main.py")

    st.sidebar.markdown("### F1 2026 Predictor")
    st.sidebar.markdown("Fully automated. No input required.")
    st.sidebar.markdown("---")
    st.sidebar.markdown("Run `python main.py` to fetch data and generate predictions.")


if __name__ == "__main__":
    main()
