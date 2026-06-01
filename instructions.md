# Blueprint: Multimodal Event-Driven Microeconomic Engine
**Author:** Dayaan Jain  
**Version:** 1.0  
**Date:** May 2026  

---

## Part 1: Core Engineering Constraints (Read Before Programming)
* **The Data Leakage Block:** When running automated text-search scrapers for anomaly flags, you must pass strict date boundaries (`after` and `before`) to your search query API. Never let a search query fetch news published after that specific historical week.
* **The Feature Smearing Guard:** When calculating rolling windows (such as your 10-period SMA or volume Z-scores), you must group the dataset by `symbol` first. If you calculate rolling metrics across the raw file without grouping, the tail-end rows of one stock will bleed into the starting rows of the next stock.
* **The Target Trimming Rule:** Because your supervised machine learning model looks forward 4 periods (20 trading days) to calculate its performance target, the most recent 4 rows for every stock will contain empty values. You must drop these trailing rows before training, or your gradient booster will fail to compile.

---

## Part 2: Step-by-Step Implementation Workflow

### Phase 1: High-Frequency Panel Data Ingestion
* **Step 1:** Establish your local project folder structures and initialize your environment variable files: 
    ```bash
    mkdir -p data_pipelines/ models/ data_pipelines/vault/ && touch data_pipelines/vault/dj0303.env
    ```
* **Step 2:** Store your live, authenticated Upstox access token inside `data_pipelines/vault/dj0303.env` under the key `upstox_access_token`.
* **Step 3:** Program a loop script that reads your centralized `TICKER_UNIVERSE` tracking dictionary. For each company, execute parallel HTTP GET queries targeting the **Upstox V3 Historical Candle Endpoint** to fetch a continuous 3-year trailing timeline of daily price bars (OHLCV).
* **Step 4:** Within the same loop, trigger secondary requests to the **Upstox V3 Fundamentals API** to scrape the live, real-time key accounting metrics (`pe_ratio`, `return_on_equity`, `return_on_capital_employed`).

### Phase 2: The 5-Day Gap Downsampling Engine
* **Step 5:** Use Pandas to convert your date column into an active datetime index matrix.
* **Step 6:** Execute a strict resampling command using business-weekly intervals (`.resample('W-FRI')`). Apply explicit mathematical aggregation criteria to preserve crucial historical data point boundaries:
    ```python
    aggregation_rules = {
        "open": "first", 
        "high": "max", 
        "low": "min", 
        "close": "last", 
        "volume": "sum"
    }
    ```
* **Step 7:** Copy your extracted fundamental corporate ratios uniformly across the newly downsampled weekly rows for each stock.

### Phase 3: Dynamic Valuation & Feature Engineering
* **Step 8:** Calculate a rolling 10-period Simple Moving Average (`price_sma_10`) across your 5-day closing prices (this represents a 50-day rolling baseline in weekly form).
* **Step 9:** Construct your **Dynamic Valuation Multiple** feature using vectorized algebra:
    $$\text{dynamic\_pe\_multiple} = \text{static\_api\_pe\_ratio} \times \left( \frac{\text{Today's Close Price}}{\text{price\_sma\_10}} \right)$$
* **Step 10:** Calculate a 1-period momentum velocity indicator (`velocity_1period = close.pct_change(1)`) to measure the net percentage gain or loss over the 5-day block.
* **Step 11:** Calculate a trailing 6-period rolling volume Z-score to isolate sudden institutional buying spikes.

### Phase 4: Time-Bounded Anomaly Flags & Text Harvesting
* **Step 12:** Use a conditional NumPy mask to automatically flag rows where the absolute price velocity over the 5-day period shifted by 10% or more:
    ```python
    df["flag"] = np.where(abs(df["velocity_1period"]) >= 0.10, 1, 0)
    ```
* **Step 13:** For every row where the flag hits `1`, extract the specific stock `symbol` and the exact `date` string. 
* **Step 14:** Dispatch a secure web-search hook (using Serper or Google News API) restricted strictly to a 48-hour window around that historical date. Fetch the top corporate news snippets or analyst notes from that week.
* **Step 15:** Pass the harvested text snippet through a local **Sentence-Transformer model** (`all-MiniLM-L6-v2`) to turn the raw sentence into a dense 384-dimension text vector.
* **Step 16:** Apply a local **PCA (Principal Component Analysis)** layer to compress those 384 numbers down into **3 highly concentrated columns** (`text_pca_0`, `text_pca_1`, `text_pca_2`). 
* **Step 17:** Save this perfectly balanced table to `data_pipelines/processed_micro_matrix.csv`.

### Phase 5: Supervised Learning Split & Training
* **Step 18:** Create an independent execution script named `models/train_micro_model.py`.
* **Step 19:** Program your supervised training target indicator. Shift prices backward by 4 rows (`.groupby('symbol')['close'].shift(-4)`) to determine whether the stock went on to gain **more than 2% over the next 5-day blocks (1 calendar month)**. Assign a binary classification label: `1` if it succeeded, `0` if it failed.
* **Step 20:** Filter out the trailing 4 rows of your dataset where future answers haven't occurred yet using `.dropna(subset=['target'])`.
* **Step 21:** Divide your rows into training and validation sets using a strict **Chronological Time-Series Split** (e.g., Train on all data prior to `2025-10-01`, Validate on all rows after). *Never shuffle your rows randomly.*
* **Step 22:** Initialize your **XGBoost Classifier** with strict regularization parameters to prevent overfitting on noisy market data:
    ```python
    model = xgb.XGBClassifier(
        max_depth=4, 
        learning_rate=0.02, 
        n_estimators=350, 
        subsample=0.7,
        eval_metric="logloss"
    )
    ```
* **Step 23:** Execute your training loop and serialize the final mathematical weights to disk: `models/micro_model.pkl`.

### Phase 6: The Local Pydantic Orchestration Guard
* **Step 24:** Load your optimized `models/micro_model.pkl` file into memory. Pass the target stock's current 5-day features into it to extract a clean, mathematical upward probability score.
* **Step 25:** Initialize your local **Llama 3.1 8B engine via Ollama**. Pass the parameter `format='json'` along with `temperature=0.0` to eliminate creative text variance entirely.
* **Step 26:** Define a rigid data structure schema using a **Pydantic Validation Guard**:
    ```python
    from pydantic import BaseModel
    from typing import Literal

    class SystemVerdictContract(BaseModel):
        ticker: str
        action: Literal["BUY", "HOLD"]
        micro_probability: float
        verdict_rationale: str
    ```
* **Step 27:** Direct your local LLM to read your model's probability score alongside your partner's macro text report. It parses both and fills out the JSON fields.
* **Step 28:** Pass the LLM's raw string output through `.model_validate_json()`. Pydantic automatically cross-checks your data types, corrects minor string variations, and exports a secure Python dictionary straight to your local database ledger.
