# Zero-shot Forecasting Demo

This project demonstrates a zero-shot time series forecasting workflow using a pretrained forecasting foundation model.

## What it does

- Creates sample monthly sales data.
- Runs a zero-shot forecast using Amazon Chronos through the `chronos-forecasting` package.
- Generates a forecast chart.
- Saves the output as `zero_shot_forecast.png`.

## Requirements

- Python 3.9+
- Internet access on first run to download the `amazon/chronos-t5-small` model weights from Hugging Face

## How to run

```powershell
pip install -r requirements.txt
python forecasting_demo.py
```
