# Multimodal Event-Driven Microeconomic Engine

This project builds a weekly NSE microeconomic feature matrix, trains a supervised classifier, and optionally runs a local Pydantic/Ollama verdict guard.

## 1. Environment

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Store secrets in `data_pipelines/vault/dj0303.env`:

```env
upstox_api_key=your_key
upstox_api_secret=your_secret
ruri=your_redirect_url
upstox_access_token=your_fresh_access_token
gnews_api_key=your_gnews_key
newsapi_key=your_newsapi_key
marketaux_api_key=your_marketaux_key
alpha_vantage_api_key=your_alpha_vantage_key
```

## 2. Build The Feature Matrix

Use live Upstox data when the access token is fresh:

```powershell
python data_pipelines\micro_harvestor.py
```

Use deterministic offline data when the token is expired:

```powershell
python data_pipelines\micro_harvestor.py --offline --skip-news
```

Output:

```text
data_pipelines/processed_micro_matrix.csv
```

The harvester:

- fetches 3 trailing years of Upstox V3 daily candles in parallel
- fetches Upstox key ratios by ISIN
- resamples daily bars to `W-FRI`
- calculates grouped rolling features per symbol
- flags 10 percent weekly velocity anomalies
- uses date-bounded news search through configured providers, with failover on rate limits
- compresses local `all-MiniLM-L6-v2` text embeddings into `text_pca_0..2`

## 3. Train The Model

```powershell
python models\train_micro_model.py
```

Output:

```text
models/micro_model.pkl
```

The trainer creates the 4-week forward target, drops the last 4 rows for every symbol, uses a chronological split at `2025-10-01`, and trains the regularized classifier.

## 4. Run The Local Verdict Guard

Start Ollama separately with Llama 3.1 8B available:

```powershell
ollama pull llama3.1:8b
ollama serve
```

Then run:

```powershell
python models\local_verdict_guard.py --ticker RELIANCE --macro-report "Macro backdrop is stable with improving risk appetite."
```

If Ollama is unavailable, the guard returns a deterministic fallback verdict and still validates it through Pydantic.
