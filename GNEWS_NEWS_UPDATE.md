# GNews News API Update

## What Changed

The news lookup in `data_pipelines/micro_harvestor.py` now supports GNews as the primary news provider.

The script reads this key from `data_pipelines/vault/dj0303.env`:

```env
gnews_api_key=your_gnews_key
```

Uppercase `GNEWS_API_KEY` is also supported.

## API Used

Provider:

```text
GNews
```

Endpoint:

```text
GET https://gnews.io/api/v4/search
```

Important request parameters:

```text
q       = "<company name>"
from    = event_date - 1 day, at 00:00:00 UTC
to      = event_date + 1 day, at 23:59:59 UTC
lang    = en
max     = 3
in      = title,description,content
apikey  = gnews_api_key
```

If the exact company-name search returns no article, the script retries inside the same 48-hour window with:

```text
q = "<company name>" OR <ticker>
```

This preserves the original 48-hour historical lookup rule. The lookup never searches beyond one day before and one day after the anomaly week ending date.

## CSV Columns Added

The harvester now writes real-news metadata into `data_pipelines/processed_micro_matrix.csv`:

```text
news_provider
news_source
news_url
news_published_at
news_window_start
news_window_end
news_article_count
news_is_real
```

`news_is_real` is `1` only when GNews returns at least one real article. If GNews returns no result for a flagged anomaly row, the snippet stays empty and the text PCA values stay zero for that row. The code no longer invents fake placeholder news when a real provider is configured.

## Cache

News responses are cached in:

```text
data_pipelines/news_cache.json
```

The cache prevents repeated API calls for the same provider, symbol, and anomaly date when rerunning the pipeline.

## Ollama Verdict Change

`models/local_verdict_guard.py` now reads the latest ticker row from the CSV and passes the attached news context into Ollama along with:

```text
micro_probability
macro_report
```

The supervised model still produces the numerical probability from the selected features, including the PCA text columns. Ollama does not replace the supervised model; it acts as a JSON-constrained reasoning layer that combines the model probability, the latest CSV news context, and the macro report.

## Commands

Fetch live Upstox data plus real GNews data:

```powershell
.\.venv\Scripts\python.exe data_pipelines\micro_harvestor.py
```

If the Upstox access token is expired but you still want to verify real GNews lookup:

```powershell
.\.venv\Scripts\python.exe data_pipelines\micro_harvestor.py --offline
```

Retrain after rebuilding the CSV:

```powershell
.\.venv\Scripts\python.exe models\train_micro_model.py
```

Run the final verdict guard:

```powershell
.\.venv\Scripts\python.exe models\local_verdict_guard.py --ticker RELIANCE --macro-report "Macro backdrop is stable with improving risk appetite."
```

## Latest Local Run

The pipeline was rerun with `gnews_api_key` present and `--skip-news` disabled.

CSV output:

```text
data_pipelines/processed_micro_matrix.csv
rows: 1168
columns: 32
flagged anomaly rows: 33
GNews rows attempted: 33
rows with real GNews articles: 3
total GNews articles attached: 7
text PCA NaN count: 0
```

The GNews account returned a rate-limit response before all anomaly rows could receive articles. Successful lookups were cached before the limit was reached.

Model output after retraining:

```text
models/micro_model.pkl
train_rows: 888
validation_rows: 248
validation_accuracy: 0.6411
mean_validation_probability: 0.3835
```
