"""
Zero-shot forecasting demo using a pretrained time-series foundation model.

This example uses Amazon Chronos through the chronos-forecasting package.
Zero-shot means the model is not trained or fine-tuned on this specific dataset.
"""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from chronos import ChronosPipeline


MODEL_ID = "amazon/chronos-t5-small"


def create_sample_sales_data() -> pd.DataFrame:
    """Create a monthly sales time series with trend and mild seasonality."""
    data = {
        "month": pd.date_range(start="2023-01-01", periods=30, freq="MS"),
        "sales": [
            120, 132, 128, 145, 152, 168,
            175, 171, 185, 198, 210, 230,
            218, 235, 242, 260, 272, 290,
            298, 292, 315, 328, 345, 365,
            350, 372, 385, 405, 420, 445,
        ],
    }

    return pd.DataFrame(data)


def zero_shot_forecast(
    df: pd.DataFrame,
    target_column: str = "sales",
    horizon: int = 6,
    model_id: str = MODEL_ID,
    device: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generate a zero-shot forecast using a pretrained time-series model.

    Parameters
    ----------
    df:
        Historical time series data.
    target_column:
        Name of the numeric column to forecast.
    horizon:
        Number of future periods to predict.
    model_id:
        Hugging Face model ID.
    device:
        Optional device override: "cuda" or "cpu".
    """
    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    forecaster = ChronosPipeline.from_pretrained(
        model_id,
        device_map=selected_device,
        torch_dtype=torch.float32,
    )

    context = torch.tensor(df[target_column].values, dtype=torch.float32)

    samples = forecaster.predict(
        context=context,
        prediction_length=horizon,
    )

    forecast_values = np.median(samples[0].numpy(), axis=0).tolist()

    future_months = pd.date_range(
        start=df["month"].iloc[-1] + pd.offsets.MonthBegin(1),
        periods=horizon,
        freq="MS",
    )

    return pd.DataFrame(
        {
            "month": future_months,
            "forecast": forecast_values,
        }
    )


def plot_forecast(
    historical_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    output_path: str = "zero_shot_forecast.png",
) -> None:
    """Plot historical values and forecasted values."""
    plt.figure(figsize=(10, 5))

    plt.plot(
        historical_df["month"],
        historical_df["sales"],
        marker="o",
        label="Historical sales",
    )

    plt.plot(
        forecast_df["month"],
        forecast_df["forecast"],
        marker="o",
        label="Zero-shot forecast",
    )

    plt.title("Zero-shot Sales Forecast")
    plt.xlabel("Month")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)


def main() -> None:
    """Run the forecasting demo."""
    sales_df = create_sample_sales_data()
    forecast_df = zero_shot_forecast(sales_df, horizon=6)

    print("Historical sales:")
    print(sales_df.tail())

    print("\nZero-shot forecast:")
    print(forecast_df)

    plot_forecast(sales_df, forecast_df)
    print("\nForecast chart saved to zero_shot_forecast.png")


if __name__ == "__main__":
    main()