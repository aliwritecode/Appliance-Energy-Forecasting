"""Zero-shot Chronos (Amazon) 24-hour forecast."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..config import CHRONOS_CONTEXT, CHRONOS_MODEL_ID, HORIZON


def forecast_chronos(
    y_train: pd.Series,
    index: pd.Index,
    model_id: str = CHRONOS_MODEL_ID,
    context_length: int = CHRONOS_CONTEXT,
    prediction_length: int = HORIZON,
) -> pd.Series:
    """
    Target-only foundation-model forecast.

    Chronos-Bolt is used zero-shot: no covariates and no fine-tuning.
    The last `context_length` training hours are passed as context.
    The point forecast is the median (0.5 quantile) of the predicted
    quantile grid.
    """
    from chronos import BaseChronosPipeline

    device = "cpu"
    print(f"Loading Chronos model '{model_id}' on {device}...")
    torch.set_num_threads(1)
    pipeline = BaseChronosPipeline.from_pretrained(
        model_id,
        device_map=device,
        dtype=torch.float32,
    )
    print("Chronos weights loaded. Running 24-hour zero-shot forecast...")

    context = y_train.astype(float).iloc[-context_length:].to_numpy()
    context_tensor = torch.tensor(context, dtype=torch.float32)

    quantiles, mean = pipeline.predict_quantiles(
        inputs=context_tensor,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
    )
    # quantiles: (batch, horizon, n_quantiles); mean: (batch, horizon)
    point = mean[0].cpu().numpy()
    if len(point) != len(index):
        point = point[: len(index)]

    print(
        "Chronos is a pretrained time-series foundation model. "
        "This run is zero-shot (no fine-tuning, target series only)."
    )
    return pd.Series(np.asarray(point, dtype=float), index=index, name="chronos")
