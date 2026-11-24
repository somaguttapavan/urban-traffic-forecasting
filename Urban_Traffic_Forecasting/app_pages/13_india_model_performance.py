"""India next-day model performance — measured on a real held-out test set."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend import components, data_access

st.title("India model performance")
st.caption(
    "Separate India MLP · next recorded day · chronological 70/10/20 split by "
    "date · metrics read from results/india_evaluation/metrics.json"
)

view = data_access.india_performance_view()
metrics = view["metrics"]
comparison = view["comparison"]
model = view["model"]
summary = metrics["comparison"]["summary"]
model_name = metrics["model"]
best_baseline = metrics["comparison"]["best_baseline_by_mae"]

components.dashboard_header(
    "Measured test-set performance",
    f"{metrics['n_test']:,} held-out area-day records · {metrics['n_areas']} areas · "
    f"speed scale as supplied in the CSV",
    [
        {"label": f"{model_name} MAE", "value": f"{summary[model_name]['mae']:.4f}"},
        {"label": f"{model_name} RMSE", "value": f"{summary[model_name]['rmse']:.4f}"},
        {"label": f"{model_name} R²", "value": f"{summary[model_name]['r2']:.4f}"},
        {"label": "Best baseline (MAE)", "value": best_baseline},
        {"label": "Test records", "value": f"{metrics['n_test']:,}"},
    ],
)

if metrics["comparison"]["model_beats_best_baseline_on_mae"]:
    st.success(
        f"On this held-out test set the trained model beats the best simple "
        f"baseline ({best_baseline}) on MAE: "
        f"{summary[model_name]['mae']:.4f} vs {summary[best_baseline]['mae']:.4f}.",
        icon=":material/trending_up:",
    )
else:
    st.warning(
        f"Honest result: the {best_baseline} baseline has a lower MAE "
        f"({summary[best_baseline]['mae']:.4f}) than the trained model "
        f"({summary[model_name]['mae']:.4f}). This is reported unchanged.",
        icon=":material/info:",
    )

st.info(
    f"Lag-1 correlation of the real daily series is "
    f"{metrics['autocorrelation']['global_lag1']:.3f} and lag-7 is "
    f"{metrics['autocorrelation']['global_lag7']:.3f}. "
    f"{metrics['autocorrelation']['note']}",
    icon=":material/info:",
)

with st.container(border=True):
    components.section("Model comparison", "All competitors on the same held-out test records")
    st.dataframe(
        comparison.round({"mae": 4, "rmse": 4, "mape": 2, "r2": 4}),
        hide_index=True,
        width="stretch",
        alt="Real India model comparison metrics",
    )
    st.bar_chart(
        comparison.set_index("model")[["mae", "rmse"]],
        alt="MAE and RMSE by India forecast model",
        height=320,
    )

with st.container(border=True):
    components.section("Training and validation", "Real per-epoch history from the training run")
    history = view["training_history"]
    training_frame = pd.DataFrame(
        {"train_loss": history["train_loss"], "val_mae": history["val_mae"]}
    )
    training_frame.index.name = "epoch"
    st.line_chart(training_frame, alt="India MLP training loss and validation MAE", height=320)
    st.caption(
        f"Best validation epoch {metrics['training']['best_epoch']} of "
        f"{metrics['training']['epochs']} · learning rate {metrics['training']['learning_rate']} · "
        f"seed {metrics['training']['seed']} · target standardized: "
        f"{metrics['training']['target_standardized']}"
    )

with st.container(border=True):
    components.section("Per-area test error", "Measured MAE for the model and the best baseline")
    per_area = pd.DataFrame(view["per_area"]).T.reset_index().rename(columns={"index": "area"})
    st.dataframe(
        per_area.round({"model_mae": 4, "baseline_mae": 4}),
        hide_index=True,
        width="stretch",
        alt="Per-area India forecast test error",
    )

with st.container(border=True):
    components.section("Held-out predictions", "First 200 of the real test-set predictions")
    predictions = view["test_predictions"]
    st.dataframe(
        predictions.head(200).round(3),
        hide_index=True,
        width="stretch",
        height=340,
        alt="Actual and predicted speeds on the India test set",
    )
    st.caption(
        "Full data: results/india_evaluation/test_predictions.csv. "
        "Metrics: results/india_evaluation/metrics.json."
    )

with st.expander("Trained model details"):
    st.json(model)
    st.caption(
        "The India model has its own checkpoint and config. It is not the METR-LA "
        "LSTM and no India value was used to train or evaluate that model."
    )
