# Pokémon TCG Market Intelligence & Mispricing Model

A Databricks and PySpark project that builds a reproducible market-intelligence dataset for Pokémon trading cards and surfaces potential pricing opportunities. It ingests card metadata and marketplace pricing, normalizes it into Delta tables, engineers market features, and compares rule-based signals with a baseline machine-learning model.

## Skills demonstrated

- **Data engineering:** multi-source REST API ingestion, pagination, rate-limit handling, Bronze/Silver/Gold modeling, schema normalization, and data-quality controls.
- **Lakehouse engineering:** Databricks, PySpark, Spark SQL, Delta Lake, Unity Catalog, Databricks Asset Bundles, and secret management.
- **Machine learning:** PySpark ML pipelines, categorical encoding, feature engineering, Random Forest regression, residual analysis, and model evaluation.
- **Advanced analytics:** entity resolution, peer-group benchmarking, market-price analysis, explainable scoring, confidence weighting, and opportunity ranking.
- **Engineering practices:** Python, pytest, Ruff, uv, Databricks Connect, CLI-based development, lineage, and auditable outputs.

> **Project status:** The analytical notebook workflow is implemented. The repository also retains some Databricks Asset Bundle sample resources that are not part of the Pokémon pipeline; see [Current limitations](#current-limitations-and-next-steps).

## Why this project exists

Collectible-card pricing is fragmented across card metadata, marketplace listings, card conditions, and variants. This project creates a single analytical layer that helps answer questions such as:

- Which cards may be priced below their peer group, historical range, or model-implied value?
- Where do different market sources agree or diverge?
- How do card attributes—set, age, rarity, artist, and popular Pokémon—relate to price?
- Which candidates deserve manual research before a buy/sell decision?

The outputs are decision-support signals, not financial advice or a claim of guaranteed returns.

## Architecture

```mermaid
flowchart TD
  A["Pokémon TCG API<br/>metadata + TCGplayer/Cardmarket prices"] --> B["Bronze Delta<br/>raw JSON history"]
  C["JustTCG API<br/>targeted cards + variants"] --> B
  B --> D["Silver Delta<br/>structured cards, prices, rejects"]
  D --> E["EDA + entity resolution<br/>source-match candidates"]
  E --> F["Gold features<br/>market, peer, and metadata features"]
  F --> G["Rule-based mispricing scores"]
  F --> H["Random Forest price baseline"]
  G --> I["Combined opportunity signals"]
  H --> I
```

## Key capabilities

- Full-card ingestion from the **Pokémon TCG API** with pagination and per-run lineage.
- Targeted **JustTCG** ingestion with rate-limit handling and API-usage safeguards.
- Bronze/Silver/Gold data modeling with Delta Lake tables in Databricks.
- Normalization of nested TCGplayer, Cardmarket, and JustTCG variant pricing.
- Entity-resolution analysis to connect records from different source systems.
- Feature engineering for:
  - card and set age;
  - rarity, artist, set, and target-Pokémon peer groups;
  - price spreads and market-to-mid-price ratios;
  - Cardmarket trend versus 30-day average;
  - JustTCG momentum, volatility, and 1-year range signals;
  - source coverage and match confidence.
- Two complementary valuation approaches:
  - transparent rule-based under/overvaluation scoring;
  - a PySpark ML Random Forest regression baseline that predicts log price.
- Final combined labels such as **High-conviction undervalued candidate**, **Possible overvalued candidate**, and **Signal disagreement**.

## Tech stack

| Area | Tools |
| --- | --- |
| Platform | Databricks, Unity Catalog / workspace catalog |
| Processing | Python, PySpark, Spark SQL |
| Storage | Delta Lake |
| Data sources | Pokémon TCG API, JustTCG API; TCGplayer and Cardmarket data supplied in Pokémon TCG API records |
| ML | PySpark MLlib: Pipeline, StringIndexer, OneHotEncoder, VectorAssembler, RandomForestRegressor |
| Local development | Databricks Connect, Databricks CLI, VS Code |
| Quality tooling | pytest, Ruff, uv |
| Secrets | Databricks secret scopes via `dbutils.secrets` |

## Data sources

| Source | Purpose | Access pattern in this project |
| --- | --- | --- |
| [Pokémon TCG API](https://pokemontcg.io/) | Card identity, set metadata, artist, rarity, images, TCGplayer and Cardmarket pricing fields | Full paginated card pull |
| [JustTCG API](https://justtcg.com/) | Supplemental card and variant pricing, price changes, historical ranges, and volatility fields | Targeted queries for high-interest Pokémon and optional chase forms |

API keys are not stored in the repository. The notebooks retrieve them from the Databricks secret scope `pokemon-market`.

## Data model

### Bronze: immutable raw ingestion history

Raw API responses are retained as JSON alongside lineage fields such as source system, endpoint, request URL, run ID, and ingestion timestamp.

| Table | Contents |
| --- | --- |
| `workspace.pokemon_market.bronze_pokemontcg_cards_raw_v2` | Raw full Pokémon TCG API card responses |
| `workspace.pokemon_market.bronze_justtcg_target_pokemon_raw_v2` | Raw targeted JustTCG responses |

### Silver: cleaned analytical tables

| Table | Contents |
| --- | --- |
| `silver_pokemontcg_cards` | Normalized Pokémon card and set metadata |
| `silver_pokemontcg_tcgplayer_prices` | Expanded TCGplayer price variants |
| `silver_pokemontcg_cardmarket_prices` | Expanded Cardmarket prices and trend fields |
| `silver_justtcg_cards` | Normalized JustTCG card-level data |
| `silver_justtcg_variants_prices` | Expanded JustTCG variants, conditions, and price-history fields |
| `silver_pokemontcg_errors`, `silver_justtcg_errors` | Rejected or malformed records for review |

All tables above reside in the `workspace.pokemon_market` schema in the current notebooks.

### Gold: features, models, and signals

| Table | Contents |
| --- | --- |
| `gold_card_market_features_v1` | Card-level market, metadata, peer, and source-coverage features |
| `gold_card_mispricing_scores_v1` | Rule-based under/overvaluation scores, uncertainty, labels, and reason codes |
| `gold_card_price_predictions_v1` | Random Forest predicted prices, residuals, evaluation metrics, and model signals |
| `gold_combined_mispricing_signals_v1` | Reconciled rule + model scores, confidence labels, and explanation fields |

## Notebook workflow

Run the notebooks in this order in a Databricks workspace.

1. `notebooks/ingest/01_ingest_pokemontcg_full.py`  
   Pulls Pokémon TCG cards, including nested TCGplayer and Cardmarket fields, and appends raw JSON to Bronze.

2. `notebooks/ingest/02_ingest_pokemonjusttcg_full.py`  
   Pulls a focused JustTCG universe for 16 target Pokémon. Optional chase-form queries are deliberately capped to protect the API quota.

3. `notebooks/cleanse/03_cleanse_pokemontcg_full.py`  
   Parses Pokémon TCG Bronze payloads and writes structured card, TCGplayer-price, Cardmarket-price, and error tables.

4. `notebooks/cleanse/04_cleanse_pokemonjusttcg_full.py`  
   Parses JustTCG records, expands variants into a separate price table, filters invalid/non-Pokémon records, and writes error rows.

5. `notebooks/eda/05_eda_data_quality.py` through `09_eda_card_price_analysis.py`  
   Profile data quality, inventory, sets, prices, and cross-source matching.  
   `06_eda_entity_resolution.py` creates candidate matches and confidence information used by the Gold feature build.

6. `notebooks/gold/10_build_gold_card_market_features_v1.py`  
   Produces the unified feature table. It can run without a resolved source map, but JustTCG-derived features will be absent until matching is available.

7. `notebooks/gold/11_model_rule_based_mispricing_v1.py`  
   Generates explainable, rule-based mispricing and uncertainty scores.

8. `notebooks/gold/12_model_price_prediction_baseline_v1.py`  
   Trains a Random Forest baseline on log TCGplayer representative price and writes card-level predictions and residual-based signals.

9. `notebooks/gold/13_compare_rule_based_vs_model_scores.py`  
   Combines the rule and model outputs into the final opportunity table.

## Quick start

### Prerequisites

- A Databricks workspace with Spark and permission to create/read Delta tables.
- Python 3.10–3.12 for local tooling.
- [uv](https://docs.astral.sh/uv/) and the [Databricks CLI](https://docs.databricks.com/dev-tools/cli/).
- API keys for Pokémon TCG and JustTCG.

### 1. Clone and install local development dependencies

```bash
git clone https://github.com/omi-swiss/db-pokemon-prediction-model.git
cd db-pokemon-prediction-model
uv sync --dev
```

### 2. Configure Databricks authentication

```bash
databricks configure
```

For VS Code development, configure Databricks Connect to the same workspace before running notebooks that create a Spark session.

### 3. Create the working schema and secret scope

In your Databricks workspace, create the schema used by the notebooks if it does not already exist:

```sql
CREATE SCHEMA IF NOT EXISTS workspace.pokemon_market;
```

Create the `pokemon-market` secret scope and add:

| Secret key | Used by |
| --- | --- |
| `pokemontcg-api-key` | Pokémon TCG ingestion |
| `justtcg-api-key` | JustTCG ingestion |
| `psa-api-token` | Reserved for future PSA enrichment; not part of the current core workflow |

Do not hardcode credentials in notebooks, configuration files, or commits.

### 4. Run the notebook workflow

Import/open the `notebooks/` directory in Databricks and run the notebooks in the sequence above. Start with a small, controlled API pull if you are validating a new environment.

### 5. Inspect the final signals

```sql
SELECT
  card_name,
  set_name,
  rarity,
  tcgplayer_max_representative_price,
  predicted_price,
  combined_opportunity_label,
  combined_undervaluation_score,
  uncertainty_score,
  combined_reason_codes
FROM workspace.pokemon_market.gold_combined_mispricing_signals_v1
ORDER BY combined_undervaluation_score DESC
LIMIT 50;
```

## Modeling approach

### Rule-based scoring

The rule-based notebook creates separate under- and overvaluation scores from market discrepancies, peer comparisons, momentum, and coverage-quality signals. It also produces uncertainty and reason-code fields so output candidates can be reviewed instead of treated as opaque recommendations.

### Random Forest baseline

The model notebook trains a `RandomForestRegressor` on log-transformed TCGplayer representative price. It uses categorical metadata—including set, series, rarity, artist, and target Pokémon—alongside engineered numeric features. The notebook records RMSE, MAE, and R² on the log-price scale in the output table.

A negative residual means the observed price is below the model prediction; a positive residual means it is above. Residuals are converted into model under/overvaluation labels.

### Final ranking

The combined notebook weights the rule-based and model scores, applies an uncertainty penalty, flags agreement/disagreement between approaches, and writes explanation fields that make every candidate auditable.

## Project structure

```text
.
├── notebooks/
│   ├── ingest/       # API pulls to Bronze
│   ├── cleanse/      # Bronze-to-Silver parsing and validation
│   ├── eda/          # quality, inventory, price, and entity-resolution analysis
│   ├── gold/         # feature engineering, scoring, ML, and final signals
│   └── tests/        # API and connection smoke-test notebooks
├── resources/        # Databricks Asset Bundle resource definitions
├── src/              # bundle-generated Python sample scaffolding
├── databricks.yml    # Asset Bundle targets and workspace configuration
└── pyproject.toml    # local development dependencies and tooling
```

## Current limitations and next steps

- The JustTCG pull is intentionally targeted rather than a complete market crawl because of API rate and daily-usage constraints.
- Entity resolution is an analytical matching step; lower-confidence joins should be reviewed before relying on cross-source signals.
- The price model is a baseline, not a production backtest. A next iteration should add time-based train/test splits, feature importance reporting, experiment tracking, and model registry controls.
- The repository contains Databricks bundle sample files (for example, sample taxi transformations and a sample job). They should be replaced or removed when the notebook workflow is productionized into a scheduled job/pipeline.
- A production deployment should parameterize catalog/schema names, schedule ingestion, capture run metrics, and add automated data-quality and unit tests.
- API terms, limits, and source coverage can affect results; raw Bronze lineage is retained to support investigation.

## Development commands

```bash
# Install dependencies
uv sync --dev

# Run local tests when test modules are added
uv run pytest

# Lint Python code
uv run ruff check .
```

## License

No license has been added to this repository. Add one before inviting external reuse or contributions.
