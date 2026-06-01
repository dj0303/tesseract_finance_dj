# Multi-Provider News Failover

## What Changed

`data_pipelines/micro_harvestor.py` now supports a news provider chain instead of relying only on GNews.

Provider order:

```text
gnews -> newsapi -> marketaux -> alphavantage -> serper
```

Only providers with keys present in `data_pipelines/vault/dj0303.env` are used.

## Supported Environment Keys

```env
gnews_api_key=...
newsapi_key=...
news_api_key=...
marketaux_api_key=...
alpha_vantage_api_key=...
SERPER_API_KEY=...
```

Uppercase alternatives are also supported for the new providers:

```env
GNEWS_API_KEY=...
NEWSAPI_KEY=...
NEWS_API_KEY=...
MARKETAUX_API_KEY=...
MARKETAUX_API_TOKEN=...
ALPHA_VANTAGE_API_KEY=...
ALPHAVANTAGE_API_KEY=...
```

## Failover Rule

For each anomaly row, the harvester tries the configured providers in order.

If a provider returns HTTP `429 Too Many Requests`, that provider is marked as rate-limited for the rest of the run and the harvester shifts subsequent lookups to the next configured provider.

If a provider returns no articles inside the allowed window, the harvester also tries the next configured provider for that same row.

No provider error prints API keys or full request URLs.

## Leakage Guard

The 48-hour lookup rule remains intact.

For an anomaly row dated `event_date`, every provider is restricted to:

```text
event_date - 1 day
event_date + 1 day
```

This means the model never receives news published after that controlled historical window.

## Provider Endpoints

GNews:

```text
GET https://gnews.io/api/v4/search
```

NewsAPI:

```text
GET https://newsapi.org/v2/everything
```

Marketaux:

```text
GET https://api.marketaux.com/v1/news/all
```

Alpha Vantage:

```text
GET https://www.alphavantage.co/query?function=NEWS_SENTIMENT
```

Serper remains supported as an optional legacy fallback if `SERPER_API_KEY` exists.

## CSV Columns

The CSV now includes provider trace fields:

```text
news_provider
news_providers_attempted
news_provider_statuses
news_source
news_url
news_published_at
news_window_start
news_window_end
news_article_count
news_is_real
news_snippet
```

Example status field:

```text
gnews:rate_limited,newsapi:no_articles,marketaux:ok
```

`news_is_real = 1` only when a provider returns an actual article snippet. If every provider fails or returns no articles, the text fields remain empty and the PCA columns remain zero for that row.

## Current Local Key Detection

At the time of this update, the local `dj0303.env` visible to the script exposed only:

```text
gnews_api_key
```

Add the other provider keys using one of the supported names above, then rerun the harvester.

## Latest Local Run With Non-GNews Providers

Command used:

```powershell
.\.venv\Scripts\python.exe data_pipelines\micro_harvestor.py --news-providers newsapi,marketaux,alphavantage
```

This preserved the existing GNews snippets and used only the non-GNews providers for missing anomaly rows.

CSV output:

```text
rows: 1168
columns: 35
flagged anomaly rows: 33
rows with real news: 30
provider counts for real news:
  marketaux: 27
  gnews: 3 preserved
```

Provider statuses observed:

```text
newsapi:error,marketaux:ok -> 27 rows
gnews:preserved -> 3 rows
newsapi:error,marketaux:no_articles,alphavantage:no_articles -> 3 rows
```

The retrained model output after this enrichment:

```text
models/micro_model.pkl
train_rows: 888
validation_rows: 248
validation_accuracy: 0.6371
mean_validation_probability: 0.3843
```

## Commands

Rebuild the CSV with multi-provider news lookup:

```powershell
.\.venv\Scripts\python.exe data_pipelines\micro_harvestor.py
```

Retrain after rebuilding:

```powershell
.\.venv\Scripts\python.exe models\train_micro_model.py
```
