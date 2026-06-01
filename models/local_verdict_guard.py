import argparse
import json
import pickle
from pathlib import Path
from typing import Literal

import pandas as pd
import requests
from pydantic import BaseModel

from train_micro_model import feature_matrix


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATRIX = PROJECT_ROOT / "data_pipelines" / "processed_micro_matrix.csv"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "micro_model.pkl"


class SystemVerdictContract(BaseModel):
    ticker: str
    action: Literal["BUY", "HOLD"]
    micro_probability: float
    verdict_rationale: str


def load_model_bundle(model_path: Path) -> dict:
    with model_path.open("rb") as handle:
        return pickle.load(handle)


def ticker_history(matrix_path: Path, ticker: str) -> pd.DataFrame:
    matrix = pd.read_csv(matrix_path, parse_dates=["date"]).sort_values(["symbol", "date"])
    rows = matrix[matrix["symbol"].str.upper() == ticker.upper()]
    if rows.empty:
        raise ValueError(f"No rows found for ticker {ticker}.")
    return rows


def micro_probability_for_history(model_path: Path, rows: pd.DataFrame) -> tuple[float, float]:
    bundle = load_model_bundle(model_path)
    features = feature_matrix(rows, bundle["feature_columns"]).tail(1)
    model = bundle["model"]
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(features)[0, 1])
    else:
        probability = float(model.predict(features)[0])
    return probability, float(bundle.get("threshold", 0.5))


def csv_news_context(row: pd.DataFrame) -> str:
    latest = row.iloc[0]
    if int(latest.get("news_is_real", 0)) != 1:
        return "No real news article was attached to the latest CSV row."

    return (
        f"Provider: {latest.get('news_provider', '')}\n"
        f"Source: {latest.get('news_source', '')}\n"
        f"Published at: {latest.get('news_published_at', '')}\n"
        f"48h window: {latest.get('news_window_start', '')} to {latest.get('news_window_end', '')}\n"
        f"Snippet: {latest.get('news_snippet', '')}"
    )


def ollama_json_verdict(
    ticker: str,
    probability: float,
    model_threshold: float,
    macro_report: str,
    news_context: str,
) -> str:
    prompt = f"""
Return only JSON matching this schema:
{{
  "ticker": "string",
  "action": "BUY or HOLD",
  "micro_probability": 0.0,
  "verdict_rationale": "string"
}}

Ticker: {ticker}
Micro model upward probability: {probability:.6f}
Tuned model decision threshold: {model_threshold:.6f}
Latest CSV news context:
{news_context}

Macro report:
{macro_report}

Use BUY only when the micro probability is at least the tuned model decision threshold and neither the macro text nor latest news context is clearly negative.
"""
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.1:8b",
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.0},
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["response"]


def fallback_verdict(
    ticker: str,
    probability: float,
    model_threshold: float,
    macro_report: str,
    news_context: str,
) -> str:
    negative_words = {"risk", "weak", "decline", "pressure", "lawsuit", "default", "loss"}
    context = f"{macro_report} {news_context}".lower()
    action = (
        "BUY"
        if probability >= model_threshold and not any(word in context for word in negative_words)
        else "HOLD"
    )
    return json.dumps(
        {
            "ticker": ticker.upper(),
            "action": action,
            "micro_probability": probability,
            "verdict_rationale": "Fallback deterministic verdict; Ollama was not available.",
        }
    )


def build_verdict(
    ticker: str,
    probability: float,
    model_threshold: float,
    macro_report: str,
    news_context: str,
) -> SystemVerdictContract:
    try:
        raw = ollama_json_verdict(ticker, probability, model_threshold, macro_report, news_context)
    except requests.RequestException as exc:
        print(f"Ollama unavailable ({exc}); using deterministic fallback verdict.")
        raw = fallback_verdict(ticker, probability, model_threshold, macro_report, news_context)
    return SystemVerdictContract.model_validate_json(raw)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local Pydantic orchestration guard.")
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--macro-report", required=True)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = ticker_history(args.matrix, args.ticker)
    row = rows.tail(1)
    probability, model_threshold = micro_probability_for_history(args.model, rows)
    verdict = build_verdict(
        args.ticker,
        probability,
        model_threshold,
        args.macro_report,
        csv_news_context(row),
    )
    print(verdict.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
