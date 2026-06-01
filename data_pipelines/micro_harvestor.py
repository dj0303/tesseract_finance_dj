import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data_pipelines" / "processed_micro_matrix.csv"
NEWS_CACHE_PATH = PROJECT_ROOT / "data_pipelines" / "news_cache.json"

VAULT_CANDIDATES = (
    PROJECT_ROOT / "data_pipelines" / "vault" / "dj0303.env",
)

TICKER_UNIVERSE = {
    "RELIANCE": {
        "key": "NSE_EQ|INE002A01018",
        "isin": "INE002A01018",
        "sector": "Energy",
        "company_name": "Reliance Industries",
        "alpha_vantage_ticker": "RELIANCE.BSE",
    },
    "TCS": {
        "key": "NSE_EQ|INE467B01029",
        "isin": "INE467B01029",
        "sector": "Technology",
        "company_name": "Tata Consultancy Services",
        "alpha_vantage_ticker": "TCS.BSE",
    },
    "INFY": {
        "key": "NSE_EQ|INE009A01021",
        "isin": "INE009A01021",
        "sector": "Technology",
        "company_name": "Infosys",
        "alpha_vantage_ticker": "INFY.BSE",
    },
    "HDFCBANK": {
        "key": "NSE_EQ|INE040A01034",
        "isin": "INE040A01034",
        "sector": "Banking",
        "company_name": "HDFC Bank",
        "alpha_vantage_ticker": "HDB",
    },
    "ICICIBANK": {
        "key": "NSE_EQ|INE090A01021",
        "isin": "INE090A01021",
        "sector": "Banking",
        "company_name": "ICICI Bank",
        "alpha_vantage_ticker": "IBN",
    },
    "HAL": {
        "key": "NSE_EQ|INE066F01020",
        "isin": "INE066F01020",
        "sector": "Defense",
        "company_name": "Hindustan Aeronautics",
        "alpha_vantage_ticker": "HAL.BSE",
    },
    "ZOMATO": {
        "key": "NSE_EQ|INE758T01030",
        "isin": "INE758T01030",
        "sector": "Platforms",
        "company_name": "Zomato",
        "alpha_vantage_ticker": "ZOMATO.BSE",
    },
    "PROTEAN": {
        "key": "NSE_EQ|INE004A01022",
        "isin": "INE004A01022",
        "sector": "Platforms",
        "company_name": "Protean eGov Technologies",
        "alpha_vantage_ticker": "PROTEAN.BSE",
    },
}

FALLBACK_RATIOS = {"pe_ratio": 25.0, "roe": 8.0, "roce": 10.0}
NEWS_QUERY_VERSION = "multi-news-v1"

NEWS_PROVIDER_ENV_KEYS = {
    "gnews": ("gnews_api_key", "GNEWS_API_KEY"),
    "newsapi": ("newsapi_key", "news_api_key", "NEWSAPI_KEY", "NEWS_API_KEY"),
    "marketaux": (
        "marketaux_api_key",
        "marketaux_api_token",
        "MARKETAUX_API_KEY",
        "MARKETAUX_API_TOKEN",
    ),
    "alphavantage": (
        "alpha_vantage_api_key",
        "alphavantage_api_key",
        "ALPHA_VANTAGE_API_KEY",
        "ALPHAVANTAGE_API_KEY",
    ),
    "serper": ("SERPER_API_KEY",),
}

NEWS_PROVIDER_ORDER = ("gnews", "newsapi", "marketaux", "alphavantage", "serper")


def load_environment_vault() -> None:
    """Load local secrets without printing them."""
    for vault_path in VAULT_CANDIDATES:
        if not vault_path.exists():
            continue

        with vault_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def headers() -> dict[str, str]:
    access_token = os.environ.get("upstox_access_token", "")
    return {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token}",
    }


def parse_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(str(value).replace("%", "").replace(",", "").strip())
    except (TypeError, ValueError):
        return default


def harvest_upstox_v3_ohlcv(
    symbol: str,
    instrument_key: str,
    start_date: str,
    end_date: str,
    offline: bool,
) -> pd.DataFrame:
    if offline or not os.environ.get("upstox_access_token"):
        return generate_offline_fallback_candles(symbol, start_date, end_date)

    encoded_key = quote(instrument_key, safe="")
    url = (
        "https://api.upstox.com/v3/historical-candle/"
        f"{encoded_key}/days/1/{end_date}/{start_date}"
    )

    try:
        response = requests.get(url, headers=headers(), timeout=20)
        response.raise_for_status()
        candles = response.json().get("data", {}).get("candles", [])
        if not candles:
            return generate_offline_fallback_candles(symbol, start_date, end_date)

        frame = pd.DataFrame(
            candles,
            columns=["date", "open", "high", "low", "close", "volume", "open_interest"],
        )
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.tz_localize(None)
        numeric_cols = ["open", "high", "low", "close", "volume", "open_interest"]
        frame[numeric_cols] = frame[numeric_cols].apply(pd.to_numeric, errors="coerce")
        return frame.dropna(subset=["date", "close"]).sort_values("date")
    except requests.RequestException as exc:
        print(f"{symbol}: Upstox candle fetch failed ({exc}); using offline fallback.")
        return generate_offline_fallback_candles(symbol, start_date, end_date)


def harvest_upstox_key_ratios(isin: str, offline: bool) -> dict[str, float]:
    if offline or not os.environ.get("upstox_access_token"):
        return FALLBACK_RATIOS.copy()

    url = f"https://api.upstox.com/v2/fundamentals/{isin}/key-ratios"
    try:
        response = requests.get(url, headers=headers(), timeout=15)
        response.raise_for_status()
        rows = response.json().get("data", [])
        ratio_by_name = {
            str(item.get("name", "")).strip().upper(): parse_float(item.get("company_value"))
            for item in rows
            if isinstance(item, dict)
        }
        return {
            "pe_ratio": ratio_by_name.get("P/E", FALLBACK_RATIOS["pe_ratio"]),
            "roe": ratio_by_name.get("ROE", FALLBACK_RATIOS["roe"]),
            "roce": ratio_by_name.get("ROCE", FALLBACK_RATIOS["roce"]),
        }
    except requests.RequestException as exc:
        print(f"{isin}: Upstox key-ratio fetch failed ({exc}); using fallback ratios.")
        return FALLBACK_RATIOS.copy()


def generate_offline_fallback_candles(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    dates = pd.date_range(start=start_date, end=end_date, freq="B")
    seed = int(hashlib.sha256(symbol.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    base_price = 400 + (seed % 2200)
    shocks = rng.normal(0.0009, 0.025, len(dates))
    close = base_price * np.cumprod(1 + shocks)
    open_ = close * (1 + rng.normal(0.0, 0.004, len(dates)))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.018, len(dates)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.018, len(dates)))

    return pd.DataFrame(
        {
            "date": dates,
            "open": open_.round(2),
            "high": high.round(2),
            "low": low.round(2),
            "close": close.round(2),
            "volume": rng.integers(200_000, 3_000_000, len(dates)),
            "open_interest": 0,
        }
    )


def fetch_one_symbol(
    symbol: str,
    metadata: dict[str, str],
    start_date: str,
    end_date: str,
    offline: bool,
) -> pd.DataFrame:
    daily = harvest_upstox_v3_ohlcv(symbol, metadata["key"], start_date, end_date, offline)
    ratios = harvest_upstox_key_ratios(metadata["isin"], offline)
    daily = daily.assign(
        symbol=symbol,
        sector=metadata["sector"],
        company_name=metadata["company_name"],
        alpha_vantage_ticker=metadata["alpha_vantage_ticker"],
        instrument_key=metadata["key"],
        isin=metadata["isin"],
        pe_ratio=ratios["pe_ratio"],
        roe=ratios["roe"],
        roce=ratios["roce"],
    )
    return daily


def downsample_to_weekly(daily_panel: pd.DataFrame) -> pd.DataFrame:
    aggregation_rules = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "open_interest": "last",
        "sector": "last",
        "company_name": "last",
        "alpha_vantage_ticker": "last",
        "instrument_key": "last",
        "isin": "last",
        "pe_ratio": "last",
        "roe": "last",
        "roce": "last",
    }

    weekly_frames = []
    for symbol, symbol_frame in daily_panel.groupby("symbol", sort=False):
        indexed = symbol_frame.sort_values("date").set_index("date")
        weekly = indexed.resample("W-FRI").agg(aggregation_rules).dropna(subset=["close"])
        weekly["symbol"] = symbol
        weekly_frames.append(weekly.reset_index())

    return pd.concat(weekly_frames, ignore_index=True)


def engineer_features(weekly_panel: pd.DataFrame) -> pd.DataFrame:
    panel = weekly_panel.sort_values(["symbol", "date"]).copy()
    grouped = panel.groupby("symbol", sort=False)

    panel["price_sma_10"] = grouped["close"].transform(
        lambda values: values.rolling(window=10, min_periods=3).mean()
    )
    panel["dynamic_pe_multiple"] = panel["pe_ratio"] * (panel["close"] / panel["price_sma_10"])
    panel["velocity_1period"] = grouped["close"].pct_change(1)

    volume_mean = grouped["volume"].transform(lambda values: values.rolling(6, min_periods=3).mean())
    volume_std = grouped["volume"].transform(lambda values: values.rolling(6, min_periods=3).std())
    panel["volume_z_score"] = (panel["volume"] - volume_mean) / volume_std.replace(0, np.nan)

    panel["flag"] = np.where(panel["velocity_1period"].abs() >= 0.10, 1, 0)
    return panel.replace([np.inf, -np.inf], np.nan).fillna(0)


def load_news_cache() -> dict[str, dict[str, Any]]:
    if not NEWS_CACHE_PATH.exists():
        return {}
    try:
        with NEWS_CACHE_PATH.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return {}


def save_news_cache(cache: dict[str, dict[str, Any]]) -> None:
    NEWS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NEWS_CACHE_PATH.open("w", encoding="utf-8") as handle:
        json.dump(cache, handle, indent=2, sort_keys=True)


def load_existing_real_news() -> dict[tuple[str, str], dict[str, Any]]:
    if not OUTPUT_PATH.exists():
        return {}

    try:
        existing = pd.read_csv(OUTPUT_PATH, dtype={"symbol": str, "date": str})
    except (OSError, pd.errors.ParserError):
        return {}

    required = {"symbol", "date", "news_is_real", "news_snippet"}
    if not required.issubset(existing.columns):
        return {}

    preserved = {}
    real_rows = existing[existing["news_is_real"].fillna(0).astype(int).eq(1)]
    for _, row in real_rows.iterrows():
        article_count = parse_float(row.get("news_article_count", 0), 0.0)
        key = (str(row["symbol"]), str(pd.to_datetime(row["date"]).date()))
        preserved[key] = {
            "snippet": "" if pd.isna(row.get("news_snippet", "")) else str(row.get("news_snippet", "")),
            "provider": "" if pd.isna(row.get("news_provider", "")) else str(row.get("news_provider", "")),
            "source": "" if pd.isna(row.get("news_source", "")) else str(row.get("news_source", "")),
            "url": "" if pd.isna(row.get("news_url", "")) else str(row.get("news_url", "")),
            "published_at": "" if pd.isna(row.get("news_published_at", "")) else str(row.get("news_published_at", "")),
            "window_start": "" if pd.isna(row.get("news_window_start", "")) else str(row.get("news_window_start", "")),
            "window_end": "" if pd.isna(row.get("news_window_end", "")) else str(row.get("news_window_end", "")),
            "article_count": int(article_count),
            "status": "preserved",
            "providers_attempted": "" if pd.isna(row.get("news_provider", "")) else str(row.get("news_provider", "")),
            "provider_statuses": f"{'' if pd.isna(row.get('news_provider', '')) else row.get('news_provider', '')}:preserved",
        }
    return preserved


def env_value(keys: tuple[str, ...]) -> str:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return value
    return ""


def empty_news_result(provider: str, status: str = "no_articles") -> dict[str, Any]:
    return {
        "snippet": "",
        "source": "",
        "url": "",
        "published_at": "",
        "article_count": 0,
        "provider": provider,
        "status": status,
    }


def configured_news_providers(provider_names: list[str] | None = None) -> list[str]:
    configured = []
    provider_order = provider_names or list(NEWS_PROVIDER_ORDER)
    for provider in provider_order:
        if provider not in NEWS_PROVIDER_ENV_KEYS:
            continue
        if env_value(NEWS_PROVIDER_ENV_KEYS[provider]):
            configured.append(provider)
    return configured


def article_result(
    provider: str,
    articles: list[dict[str, Any]],
    title_key: str = "title",
    description_key: str = "description",
    source_getter=None,
    url_key: str = "url",
    published_key: str = "publishedAt",
) -> dict[str, Any]:
    snippets = []
    first_article = articles[0] if articles else {}
    for article in articles[:3]:
        title = article.get(title_key) or ""
        description = article.get(description_key) or ""
        combined = ". ".join(part for part in [title, description] if part)
        if combined:
            snippets.append(combined)

    if not snippets:
        return empty_news_result(provider)

    source = source_getter(first_article) if source_getter else ""
    if isinstance(source, dict):
        source = source.get("name") or source.get("domain") or json.dumps(source, sort_keys=True)
    elif source is None:
        source = ""
    else:
        source = str(source)
    return {
        "snippet": " ".join(snippets),
        "source": source,
        "url": first_article.get(url_key, ""),
        "published_at": first_article.get(published_key, ""),
        "article_count": len(articles),
        "provider": provider,
        "status": "ok",
    }


def fetch_gnews_articles(company_name: str, symbol: str, event_date: pd.Timestamp) -> dict[str, Any]:
    api_key = env_value(NEWS_PROVIDER_ENV_KEYS["gnews"])
    if not api_key:
        return empty_news_result("gnews", "not_configured")

    after = event_date - timedelta(days=1)
    before = event_date + timedelta(days=1)
    base_params = {
        "from": after.strftime("%Y-%m-%dT00:00:00Z"),
        "to": before.strftime("%Y-%m-%dT23:59:59Z"),
        "lang": "en",
        "max": 3,
        "in": "title,description,content",
        "apikey": api_key,
    }

    articles = []
    for query in (f'"{company_name}"', f'"{company_name}" OR {symbol}'):
        try:
            response = requests.get(
                "https://gnews.io/api/v4/search",
                params={**base_params, "q": query},
                timeout=20,
            )
            if response.status_code == 429:
                return empty_news_result("gnews", "rate_limited")
            response.raise_for_status()
            articles = response.json().get("articles", [])
            if articles:
                break
        except requests.RequestException:
            return empty_news_result("gnews", "error")

    return article_result(
        "gnews",
        articles,
        source_getter=lambda article: (article.get("source") or {}).get("name", ""),
        published_key="publishedAt",
    )


def fetch_newsapi_articles(company_name: str, symbol: str, event_date: pd.Timestamp) -> dict[str, Any]:
    api_key = env_value(NEWS_PROVIDER_ENV_KEYS["newsapi"])
    if not api_key:
        return empty_news_result("newsapi", "not_configured")

    after = event_date - timedelta(days=1)
    before = event_date + timedelta(days=1)
    params = {
        "q": f'"{company_name}" OR {symbol}',
        "searchIn": "title,description",
        "from": after.strftime("%Y-%m-%dT00:00:00Z"),
        "to": before.strftime("%Y-%m-%dT23:59:59Z"),
        "language": "en",
        "sortBy": "relevancy",
        "pageSize": 3,
        "apiKey": api_key,
    }

    try:
        response = requests.get("https://newsapi.org/v2/everything", params=params, timeout=20)
        if response.status_code == 429:
            return empty_news_result("newsapi", "rate_limited")
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") == "error":
            code = str(payload.get("code", ""))
            status = "rate_limited" if "rate" in code.lower() else "error"
            return empty_news_result("newsapi", status)
        articles = payload.get("articles", [])
    except requests.RequestException:
        return empty_news_result("newsapi", "error")

    return article_result(
        "newsapi",
        articles,
        source_getter=lambda article: (article.get("source") or {}).get("name", ""),
        published_key="publishedAt",
    )


def fetch_marketaux_articles(company_name: str, symbol: str, event_date: pd.Timestamp) -> dict[str, Any]:
    api_key = env_value(NEWS_PROVIDER_ENV_KEYS["marketaux"])
    if not api_key:
        return empty_news_result("marketaux", "not_configured")

    after = event_date - timedelta(days=1)
    before = event_date + timedelta(days=1)
    params = {
        "api_token": api_key,
        "search": company_name,
        "published_after": after.strftime("%Y-%m-%dT00:00:00"),
        "published_before": before.strftime("%Y-%m-%dT23:59:59"),
        "language": "en",
        "limit": 3,
    }

    try:
        response = requests.get("https://api.marketaux.com/v1/news/all", params=params, timeout=20)
        if response.status_code == 429:
            return empty_news_result("marketaux", "rate_limited")
        response.raise_for_status()
        articles = response.json().get("data", [])
    except requests.RequestException:
        return empty_news_result("marketaux", "error")

    return article_result(
        "marketaux",
        articles,
        description_key="description",
        source_getter=lambda article: article.get("source", ""),
        url_key="url",
        published_key="published_at",
    )


def fetch_alphavantage_articles(
    company_name: str,
    symbol: str,
    alpha_vantage_ticker: str,
    event_date: pd.Timestamp,
) -> dict[str, Any]:
    api_key = env_value(NEWS_PROVIDER_ENV_KEYS["alphavantage"])
    if not api_key:
        return empty_news_result("alphavantage", "not_configured")

    after = event_date - timedelta(days=1)
    before = event_date + timedelta(days=1)
    params = {
        "function": "NEWS_SENTIMENT",
        "tickers": alpha_vantage_ticker or symbol,
        "time_from": after.strftime("%Y%m%dT0000"),
        "time_to": before.strftime("%Y%m%dT2359"),
        "sort": "RELEVANCE",
        "limit": 3,
        "apikey": api_key,
    }

    try:
        response = requests.get("https://www.alphavantage.co/query", params=params, timeout=20)
        if response.status_code == 429:
            return empty_news_result("alphavantage", "rate_limited")
        response.raise_for_status()
        payload = response.json()
        throttle_text = " ".join(str(payload.get(key, "")) for key in ("Note", "Information"))
        if "frequency" in throttle_text.lower() or "rate limit" in throttle_text.lower():
            return empty_news_result("alphavantage", "rate_limited")
        feed = payload.get("feed", [])
        needles = [company_name.lower(), symbol.lower()]
        articles = [
            item
            for item in feed
            if any(
                needle in f"{item.get('title', '')} {item.get('summary', '')}".lower()
                for needle in needles
            )
        ][:3]
    except requests.RequestException:
        return empty_news_result("alphavantage", "error")

    return article_result(
        "alphavantage",
        articles,
        description_key="summary",
        source_getter=lambda article: article.get("source", ""),
        url_key="url",
        published_key="time_published",
    )


def fetch_serper_articles(symbol: str, event_date: pd.Timestamp) -> dict[str, Any]:
    serper_key = env_value(NEWS_PROVIDER_ENV_KEYS["serper"])
    if not serper_key:
        return empty_news_result("serper", "not_configured")

    after = (event_date - timedelta(days=1)).strftime("%Y-%m-%d")
    before = (event_date + timedelta(days=1)).strftime("%Y-%m-%d")
    query = f"{symbol} stock corporate news after:{after} before:{before}"
    payload = {
        "q": query,
        "num": 3,
        "tbs": (
            "cdr:1,"
            f"cd_min:{(event_date - timedelta(days=1)).strftime('%m/%d/%Y')},"
            f"cd_max:{(event_date + timedelta(days=1)).strftime('%m/%d/%Y')}"
        ),
    }
    try:
        response = requests.post(
            "https://google.serper.dev/news",
            headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=15,
        )
        if response.status_code == 429:
            return empty_news_result("serper", "rate_limited")
        response.raise_for_status()
        news = response.json().get("news", [])
        snippets = [
            ". ".join(part for part in [item.get("title") or "", item.get("snippet") or ""] if part)
            for item in news[:3]
        ]
        first_item = news[0] if news else {}
        return {
            "snippet": " ".join(snippet for snippet in snippets if snippet),
            "source": first_item.get("source", ""),
            "url": first_item.get("link", ""),
            "published_at": first_item.get("date", ""),
            "article_count": len(news),
            "provider": "serper",
            "status": "ok" if news else "no_articles",
        }
    except requests.RequestException:
        return empty_news_result("serper", "error")


def fetch_historical_news_snippets(
    symbol: str,
    company_name: str,
    alpha_vantage_ticker: str,
    event_date: pd.Timestamp,
    providers: list[str],
    blocked_providers: set[str],
    cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    attempted = []
    statuses = []
    final_result = empty_news_result("", "not_configured")

    for provider in providers:
        if provider in blocked_providers:
            continue

        attempted.append(provider)
        cache_key = f"{NEWS_QUERY_VERSION}:{provider}:{symbol}:{event_date.strftime('%Y-%m-%d')}"
        if cache_key in cache:
            result = cache[cache_key]
        elif provider == "gnews":
            result = fetch_gnews_articles(company_name, symbol, event_date)
        elif provider == "newsapi":
            result = fetch_newsapi_articles(company_name, symbol, event_date)
        elif provider == "marketaux":
            result = fetch_marketaux_articles(company_name, symbol, event_date)
        elif provider == "alphavantage":
            result = fetch_alphavantage_articles(
                company_name,
                symbol,
                alpha_vantage_ticker,
                event_date,
            )
        elif provider == "serper":
            result = fetch_serper_articles(symbol, event_date)
        else:
            result = empty_news_result(provider, "not_configured")

        result["provider"] = provider
        result["window_start"] = (event_date - timedelta(days=1)).strftime("%Y-%m-%d")
        result["window_end"] = (event_date + timedelta(days=1)).strftime("%Y-%m-%d")
        cache[cache_key] = result
        statuses.append(f"{provider}:{result.get('status', 'unknown')}")

        if result.get("status") == "rate_limited":
            blocked_providers.add(provider)
            print(f"{provider} rate-limited; shifting subsequent news lookups to the next provider.")

        if result.get("snippet"):
            final_result = result
            break

        final_result = result

    final_result["providers_attempted"] = ",".join(attempted)
    final_result["provider_statuses"] = ",".join(statuses)
    final_result["window_start"] = (event_date - timedelta(days=1)).strftime("%Y-%m-%d")
    final_result["window_end"] = (event_date + timedelta(days=1)).strftime("%Y-%m-%d")
    return final_result


def build_text_embeddings(texts: list[str], prefer_sentence_transformer: bool = True) -> np.ndarray:
    if not texts:
        return np.empty((0, 384))

    if prefer_sentence_transformer:
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer("all-MiniLM-L6-v2")
            return np.asarray(model.encode(texts, show_progress_bar=False), dtype=float)
        except Exception as exc:
            print(f"Sentence-Transformer unavailable ({exc}); using deterministic 384-d hash vectors.")

    from sklearn.feature_extraction.text import HashingVectorizer

    vectorizer = HashingVectorizer(n_features=384, alternate_sign=False, norm="l2")
    return vectorizer.transform(texts).toarray()


def attach_text_pca_features(
    panel: pd.DataFrame,
    skip_news: bool,
    provider_names: list[str] | None,
) -> pd.DataFrame:
    output = panel.copy()
    output["news_snippet"] = ""
    output["news_provider"] = ""
    output["news_providers_attempted"] = ""
    output["news_provider_statuses"] = ""
    output["news_source"] = ""
    output["news_url"] = ""
    output["news_published_at"] = ""
    output["news_window_start"] = ""
    output["news_window_end"] = ""
    output["news_article_count"] = 0
    output["news_is_real"] = 0
    output["text_pca_0"] = 0.0
    output["text_pca_1"] = 0.0
    output["text_pca_2"] = 0.0

    anomaly_index = output.index[output["flag"].eq(1)].tolist()
    if not anomaly_index:
        return output

    providers = [] if skip_news else configured_news_providers(provider_names)
    blocked_providers: set[str] = set()
    cache = load_news_cache()
    preserved_news = load_existing_real_news()
    snippets = []
    snippet_indices = []
    for row_index in anomaly_index:
        row = output.loc[row_index]
        preserve_key = (str(row["symbol"]), str(pd.to_datetime(row["date"]).date()))
        result = preserved_news.get(preserve_key)
        if not result:
            result = fetch_historical_news_snippets(
                row["symbol"],
                row["company_name"],
                row["alpha_vantage_ticker"],
                row["date"],
                providers,
                blocked_providers,
                cache,
            )
        snippet = result["snippet"]

        output.at[row_index, "news_provider"] = result.get("provider", "")
        output.at[row_index, "news_providers_attempted"] = result.get("providers_attempted", "")
        output.at[row_index, "news_provider_statuses"] = result.get("provider_statuses", "")
        output.at[row_index, "news_source"] = result.get("source", "")
        output.at[row_index, "news_url"] = result.get("url", "")
        output.at[row_index, "news_published_at"] = result.get("published_at", "")
        output.at[row_index, "news_window_start"] = result.get("window_start", "")
        output.at[row_index, "news_window_end"] = result.get("window_end", "")
        output.at[row_index, "news_article_count"] = int(result.get("article_count", 0))

        if snippet:
            output.at[row_index, "news_is_real"] = 1
            snippets.append(snippet)
            snippet_indices.append(row_index)
        elif not providers:
            snippet = f"{row['symbol']} anomaly week ending {row['date'].date()}."
            snippets.append(snippet)
            snippet_indices.append(row_index)

        output.at[row_index, "news_snippet"] = snippet

    save_news_cache(cache)

    embeddings = build_text_embeddings(snippets, prefer_sentence_transformer=bool(providers))
    if len(embeddings) == 0:
        return output

    n_components = min(3, embeddings.shape[0], embeddings.shape[1])
    if n_components > 0:
        from sklearn.decomposition import PCA

        reduced = PCA(n_components=n_components, random_state=42).fit_transform(embeddings)
        for component in range(n_components):
            output.loc[snippet_indices, f"text_pca_{component}"] = reduced[:, component]

    return output


def build_micro_matrix(
    start_date: str,
    end_date: str,
    offline: bool,
    skip_news: bool,
    max_workers: int,
    provider_names: list[str] | None,
) -> pd.DataFrame:
    daily_frames = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(fetch_one_symbol, symbol, metadata, start_date, end_date, offline): symbol
            for symbol, metadata in TICKER_UNIVERSE.items()
        }
        for future in as_completed(futures):
            symbol = futures[future]
            frame = future.result()
            print(f"{symbol}: collected {len(frame)} daily rows.")
            daily_frames.append(frame)

    daily_panel = pd.concat(daily_frames, ignore_index=True)
    weekly_panel = downsample_to_weekly(daily_panel)
    featured_panel = engineer_features(weekly_panel)
    return attach_text_pca_features(
        featured_panel,
        skip_news=skip_news,
        provider_names=provider_names,
    )


def parse_provider_names(raw: str) -> list[str] | None:
    if not raw:
        return None
    providers = [provider.strip().lower() for provider in raw.split(",") if provider.strip()]
    unknown = [provider for provider in providers if provider not in NEWS_PROVIDER_ENV_KEYS]
    if unknown:
        raise ValueError(f"Unknown news provider(s): {', '.join(unknown)}")
    return providers


def parse_args() -> argparse.Namespace:
    default_end = date.today()
    default_start = default_end - timedelta(days=365 * 3)

    parser = argparse.ArgumentParser(description="Build the microeconomic feature matrix.")
    parser.add_argument("--start-date", default=default_start.strftime("%Y-%m-%d"))
    parser.add_argument("--end-date", default=default_end.strftime("%Y-%m-%d"))
    parser.add_argument("--offline", action="store_true", help="Use deterministic local fallback data.")
    parser.add_argument("--skip-news", action="store_true", help="Skip news API calls and use placeholders.")
    parser.add_argument(
        "--news-providers",
        default="",
        help="Comma-separated provider override, e.g. newsapi,marketaux,alphavantage.",
    )
    parser.add_argument("--max-workers", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    load_environment_vault()
    args = parse_args()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    matrix = build_micro_matrix(
        start_date=args.start_date,
        end_date=args.end_date,
        offline=args.offline,
        skip_news=args.skip_news,
        max_workers=args.max_workers,
        provider_names=parse_provider_names(args.news_providers),
    )
    matrix.sort_values(["symbol", "date"]).to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(matrix)} weekly rows to {OUTPUT_PATH}")
    print(f"Flagged anomaly rows: {int(matrix['flag'].sum())}")


if __name__ == "__main__":
    main()
