# Databricks notebook source
# Databricks notebook source
# MAGIC %md
# MAGIC # 11 - EDA Card Price Analysis
# MAGIC
# MAGIC Goal:
# MAGIC - Analyze card and variant prices across Pokémon TCG and JustTCG.
# MAGIC - Identify most expensive cards.
# MAGIC - Analyze price distributions, spreads, volatility, and recent movers.
# MAGIC - Focus on card-price behavior before building Gold-level feature tables.
# MAGIC
# MAGIC Notes:
# MAGIC - Pokémon TCG is broad/full universe.
# MAGIC - JustTCG is targeted/high-value universe.
# MAGIC - JustTCG has condition/printing/language-level variant prices.
# MAGIC - This notebook does not create Gold tables yet.

# COMMAND ----------


from pyspark.sql import functions as F
from pyspark.sql.window import Window

# COMMAND ----------


POKEMONTCG_CARDS_TABLE = "workspace.pokemon_market.silver_pokemontcg_cards"
POKEMONTCG_TCGPLAYER_PRICES_TABLE = "workspace.pokemon_market.silver_pokemontcg_tcgplayer_prices"
POKEMONTCG_CARDMARKET_PRICES_TABLE = "workspace.pokemon_market.silver_pokemontcg_cardmarket_prices"

JUSTTCG_CARDS_TABLE = "workspace.pokemon_market.silver_justtcg_cards"
JUSTTCG_VARIANTS_TABLE = "workspace.pokemon_market.silver_justtcg_variants_prices"

ptcg_cards = spark.table(POKEMONTCG_CARDS_TABLE)
ptcg_tcg_prices = spark.table(POKEMONTCG_TCGPLAYER_PRICES_TABLE)
ptcg_cardmarket_prices = spark.table(POKEMONTCG_CARDMARKET_PRICES_TABLE)

jtcg_cards = spark.table(JUSTTCG_CARDS_TABLE)
jtcg_variants = spark.table(JUSTTCG_VARIANTS_TABLE)

print("Pokémon TCG cards:", ptcg_cards.count())
print("Pokémon TCG TCGplayer price rows:", ptcg_tcg_prices.count())
print("Pokémon TCG Cardmarket price rows:", ptcg_cardmarket_prices.count())
print("JustTCG cards/products:", jtcg_cards.count())
print("JustTCG variant price rows:", jtcg_variants.count())

# COMMAND ----------

# target cards

TARGET_POKEMON = [
    "charizard",
    "rayquaza",
    "mew",
    "mewtwo",
    "gengar",
    "lugia",
    "umbreon",
    "espeon",
    "pikachu",
    "tyranitar",
    "giratina",
    "greninja",
    "groudon",
    "kyogre",
    "dialga",
    "palkia",
]

# COMMAND ----------

# Helper: assign target Pokémon

# Assigns a target Pokémon label based on card name.
# This simple version assigns the first Pokémon match in TARGET_POKEMON.
# Cards like "Mewtwo & Mew" may only get assigned to the first match based on list order.

ptcg_target_expr = F.coalesce(
    *[
        F.when(F.lower(F.col("card_name")).contains(p), F.lit(p.title()))
        for p in TARGET_POKEMON
    ]
)

jtcg_target_expr = F.coalesce(
    *[
        F.when(F.lower(F.col("name")).contains(p), F.lit(p.title()))
        for p in TARGET_POKEMON
    ]
)

# COMMAND ----------

# Build clean Pokémon TCG TCGplayer price table

# TCGplayer prices can have multiple price columns.
# We create one representative price per price row.
# Priority:
# 1. market
# 2. mid
# 3. low
# 4. high

ptcg_tcg_prices_clean = (
    ptcg_tcg_prices
    .withColumn(
        "representative_price",
        F.coalesce(
            F.col("price_market"),
            F.col("price_mid"),
            F.col("price_low"),
            F.col("price_high")
        )
    )
    .filter(F.col("representative_price").isNotNull())
)

display(
    ptcg_tcg_prices_clean
    .orderBy(F.desc("representative_price"))
    .limit(20)
)

# COMMAND ----------

# Build Pokémon TCG representative card price

# Convert Pokémon TCG variant-level price rows into one row per card.
# For V1, use max representative price per card.
# Later we can improve this with a preferred price hierarchy.

w_ptcg_card_price = Window.partitionBy("card_id").orderBy(F.desc("representative_price"))

ptcg_card_prices = (
    ptcg_tcg_prices_clean
    .withColumn("rn", F.row_number().over(w_ptcg_card_price))
    .filter(F.col("rn") == 1)
    .drop("rn")
    .select(
        "card_id",
        "card_name",
        "set_id",
        "set_name",
        "price_variant",
        "representative_price",
        "price_low",
        "price_mid",
        "price_high",
        "price_market",
        "price_source",
        "currency",
        "price_updated_at"
    )
)

print("Pokémon TCG representative card price rows:", ptcg_card_prices.count())

display(
    ptcg_card_prices
    .orderBy(F.desc("representative_price"))
    .limit(20)
)

# COMMAND ----------

# Build clean JustTCG non-sealed variant price table

# Exclude sealed products for card price analysis.
# Sealed products are currently considered unreliable/incomplete for V1.

jtcg_card_variants = (
    jtcg_variants.alias("v")
    .join(
        jtcg_cards
        .select("justtcg_id", "is_likely_sealed")
        .alias("c"),
        on="justtcg_id",
        how="left"
    )
    .filter(F.col("c.is_likely_sealed") == False)
    .filter(F.col("v.price").isNotNull())
)

print("JustTCG non-sealed variant price rows:", jtcg_card_variants.count())

display(
    jtcg_card_variants
    .orderBy(F.desc("price"))
    .limit(20)
)

# COMMAND ----------

# Build JustTCG representative card price

# Convert JustTCG variant-level prices into one row per card.
# For V1, use max variant price per card.
# Later we can improve this with a preferred hierarchy:
# Near Mint English > Lightly Played English > etc.

w_jtcg_card_price = Window.partitionBy("justtcg_id").orderBy(F.desc("price"))

jtcg_card_prices = (
    jtcg_card_variants
    .withColumn("rn", F.row_number().over(w_jtcg_card_price))
    .filter(F.col("rn") == 1)
    .drop("rn")
    .select(
        "justtcg_id",
        "name",
        "set_id",
        "set_name",
        "card_number",
        "rarity",
        "condition",
        "printing",
        "language",
        F.col("price").alias("representative_price"),
        "price_change_7d",
        "price_change_30d",
        "price_change_90d",
        "avg_price_30d",
        "min_price_30d",
        "max_price_30d",
        "min_price_1y",
        "max_price_1y",
        "min_price_all_time",
        "max_price_all_time",
        "price_source",
        "currency",
        "price_last_updated_at"
    )
)

print("JustTCG representative card price rows:", jtcg_card_prices.count())

display(
    jtcg_card_prices
    .orderBy(F.desc("representative_price"))
    .limit(20)
)

# COMMAND ----------

# Top 100 Pokémon TCG cards by representative TCGplayer price
ptcg_top_100_cards = (
    ptcg_card_prices.alias("p")
    .join(
        ptcg_cards.select(
            "card_id",
            "card_number",
            "rarity",
            "artist",
            "set_series",
            "set_release_date",
            "image_small_url"
        ).alias("c"),
        on="card_id",
        how="left"
    )
    .select(
        "card_id",
        "card_name",
        "card_number",
        "set_id",
        "set_name",
        "set_series",
        "set_release_date",
        "rarity",
        "artist",
        "price_variant",
        "representative_price",
        "price_low",
        "price_mid",
        "price_high",
        "price_market",
        "currency",
        "image_small_url"
    )
    .orderBy(F.desc("representative_price"))
    .limit(100)
)

display(ptcg_top_100_cards)

# COMMAND ----------

# COMMAND ----------

jtcg_top_100_cards = (
    jtcg_card_prices
    .select(
        "justtcg_id",
        "name",
        "set_id",
        "set_name",
        "card_number",
        "rarity",
        "condition",
        "printing",
        "language",
        "representative_price",
        "price_change_7d",
        "price_change_30d",
        "price_change_90d",
        "currency"
    )
    .orderBy(F.desc("representative_price"))
    .limit(100)
)

display(jtcg_top_100_cards)

# COMMAND ----------

# Price distribution for Pokémon TCG representative prices

display(
    ptcg_card_prices
    .select(
        F.count("*").alias("priced_cards"),
        F.avg("representative_price").alias("avg_price"),
        F.expr("percentile_approx(representative_price, 0.5)").alias("median_price"),
        F.expr("percentile_approx(representative_price, 0.75)").alias("p75_price"),
        F.expr("percentile_approx(representative_price, 0.90)").alias("p90_price"),
        F.expr("percentile_approx(representative_price, 0.95)").alias("p95_price"),
        F.expr("percentile_approx(representative_price, 0.99)").alias("p99_price"),
        F.min("representative_price").alias("min_price"),
        F.max("representative_price").alias("max_price"),
        F.stddev("representative_price").alias("stddev_price"),
        F.variance("representative_price").alias("variance_price")
    )
)

# COMMAND ----------

# Price distribution for JustTCG representative prices

display(
    jtcg_card_prices
    .select(
        F.count("*").alias("priced_cards"),
        F.avg("representative_price").alias("avg_price"),
        F.expr("percentile_approx(representative_price, 0.5)").alias("median_price"),
        F.expr("percentile_approx(representative_price, 0.75)").alias("p75_price"),
        F.expr("percentile_approx(representative_price, 0.90)").alias("p90_price"),
        F.expr("percentile_approx(representative_price, 0.95)").alias("p95_price"),
        F.expr("percentile_approx(representative_price, 0.99)").alias("p99_price"),
        F.min("representative_price").alias("min_price"),
        F.max("representative_price").alias("max_price"),
        F.stddev("representative_price").alias("stddev_price"),
        F.variance("representative_price").alias("variance_price")
    )
)

# COMMAND ----------

#JustTCG price distribution by condition

display(
    jtcg_card_variants
    .groupBy("condition")
    .agg(
        F.count("*").alias("variant_rows"),
        F.countDistinct("justtcg_id").alias("distinct_cards"),
        F.avg("price").alias("avg_price"),
        F.expr("percentile_approx(price, 0.5)").alias("median_price"),
        F.min("price").alias("min_price"),
        F.max("price").alias("max_price"),
        F.stddev("price").alias("stddev_price")
    )
    .orderBy(F.desc("avg_price"))
)

# COMMAND ----------

# JustTCG price distribution by printing

display(
    jtcg_card_variants
    .groupBy("printing")
    .agg(
        F.count("*").alias("variant_rows"),
        F.countDistinct("justtcg_id").alias("distinct_cards"),
        F.avg("price").alias("avg_price"),
        F.expr("percentile_approx(price, 0.5)").alias("median_price"),
        F.min("price").alias("min_price"),
        F.max("price").alias("max_price"),
        F.stddev("price").alias("stddev_price")
    )
    .orderBy(F.desc("avg_price"))
)

# COMMAND ----------

# Pokémon TCG value by target Pokémon

ptcg_target_prices = (
    ptcg_card_prices
    .withColumn("target_pokemon", ptcg_target_expr)
    .filter(F.col("target_pokemon").isNotNull())
)

ptcg_value_by_target_pokemon = (
    ptcg_target_prices
    .groupBy("target_pokemon")
    .agg(
        F.countDistinct("card_id").alias("distinct_priced_cards"),
        F.sum("representative_price").alias("total_representative_value"),
        F.avg("representative_price").alias("avg_representative_price"),
        F.expr("percentile_approx(representative_price, 0.5)").alias("median_representative_price"),
        F.max("representative_price").alias("max_representative_price"),
        F.stddev("representative_price").alias("stddev_representative_price")
    )
    .orderBy(F.desc("total_representative_value"))
)

display(ptcg_value_by_target_pokemon)

# COMMAND ----------

# COMMAND ----------

jtcg_target_prices = (
    jtcg_card_prices
    .withColumn("target_pokemon", jtcg_target_expr)
    .filter(F.col("target_pokemon").isNotNull())
)

jtcg_value_by_target_pokemon = (
    jtcg_target_prices
    .groupBy("target_pokemon")
    .agg(
        F.countDistinct("justtcg_id").alias("distinct_priced_cards"),
        F.sum("representative_price").alias("total_representative_value"),
        F.avg("representative_price").alias("avg_representative_price"),
        F.expr("percentile_approx(representative_price, 0.5)").alias("median_representative_price"),
        F.max("representative_price").alias("max_representative_price"),
        F.stddev("representative_price").alias("stddev_representative_price")
    )
    .orderBy(F.desc("total_representative_value"))
)

display(jtcg_value_by_target_pokemon)

# COMMAND ----------

# JustTCG total variant value by target Pokémon

# This sums every variant, so it counts condition/printing/language separately.

jtcg_target_variant_prices = (
    jtcg_card_variants
    .withColumn("target_pokemon", jtcg_target_expr)
    .filter(F.col("target_pokemon").isNotNull())
)

jtcg_variant_value_by_target_pokemon = (
    jtcg_target_variant_prices
    .groupBy("target_pokemon")
    .agg(
        F.countDistinct("justtcg_id").alias("distinct_cards"),
        F.countDistinct("variant_id").alias("variant_count"),
        F.sum("price").alias("total_variant_value"),
        F.avg("price").alias("avg_variant_price"),
        F.expr("percentile_approx(price, 0.5)").alias("median_variant_price"),
        F.max("price").alias("max_variant_price")
    )
    .orderBy(F.desc("total_variant_value"))
)

display(jtcg_variant_value_by_target_pokemon)

# COMMAND ----------

# Pokémon TCG value by target Pokémon and rarity

display(
    ptcg_target_prices
    .join(
        ptcg_cards.select("card_id", "rarity").alias("c"),
        on="card_id",
        how="left"
    )
    .groupBy("target_pokemon", "rarity")
    .agg(
        F.countDistinct("card_id").alias("distinct_cards"),
        F.sum("representative_price").alias("total_representative_value"),
        F.avg("representative_price").alias("avg_representative_price"),
        F.expr("percentile_approx(representative_price, 0.5)").alias("median_representative_price"),
        F.max("representative_price").alias("max_representative_price")
    )
    .orderBy(F.desc("total_representative_value"))
)

# COMMAND ----------

# JustTCG biggest positive movers

display(
    jtcg_card_prices
    .select(
        "justtcg_id",
        "name",
        "set_name",
        "card_number",
        "rarity",
        "condition",
        "printing",
        "language",
        "representative_price",
        "price_change_7d",
        "price_change_30d",
        "price_change_90d"
    )
    .orderBy(F.desc("price_change_30d"))
    .limit(100)
)

# COMMAND ----------

# JustTCG biggest negative movers

display(
    jtcg_card_prices
    .select(
        "justtcg_id",
        "name",
        "set_name",
        "card_number",
        "rarity",
        "condition",
        "printing",
        "language",
        "representative_price",
        "price_change_7d",
        "price_change_30d",
        "price_change_90d"
    )
    .orderBy(F.asc("price_change_30d"))
    .limit(100)
)

# COMMAND ----------

# JustTCG 90-day biggest movers

display(
    jtcg_card_prices
    .select(
        "justtcg_id",
        "name",
        "set_name",
        "card_number",
        "rarity",
        "condition",
        "printing",
        "language",
        "representative_price",
        "price_change_7d",
        "price_change_30d",
        "price_change_90d"
    )
    .orderBy(F.desc("price_change_90d"))
    .limit(100)
)

# COMMAND ----------

# Pokémon TCG largest low/mid/high spreads

ptcg_price_spreads = (
    ptcg_tcg_prices_clean
    .withColumn("spread_high_low", F.col("price_high") - F.col("price_low"))
    .withColumn("spread_market_low", F.col("price_market") - F.col("price_low"))
    .withColumn("spread_high_market", F.col("price_high") - F.col("price_market"))
    .withColumn(
        "spread_pct_high_low_vs_market",
        F.when(
            F.col("price_market") > 0,
            (F.col("price_high") - F.col("price_low")) / F.col("price_market")
        )
    )
)

display(
    ptcg_price_spreads
    .filter(F.col("spread_high_low").isNotNull())
    .select(
        "card_id",
        "card_name",
        "set_name",
        "price_variant",
        "price_low",
        "price_mid",
        "price_high",
        "price_market",
        "spread_high_low",
        "spread_market_low",
        "spread_high_market",
        "spread_pct_high_low_vs_market"
    )
    .orderBy(F.desc("spread_high_low"))
    .limit(100)
)

# COMMAND ----------

# JustTCG volatility analysis

# Higher coefficient of variation can suggest unstable pricing.
# This is useful for detecting volatile cards.

display(
    jtcg_card_variants
    .select(
        "justtcg_id",
        "variant_id",
        "name",
        "set_name",
        "card_number",
        "rarity",
        "condition",
        "printing",
        "language",
        "price",
        "stddev_pop_price_30d",
        "cov_price_30d",
        "stddev_pop_price_90d",
        "cov_price_90d",
        "trend_slope_30d",
        "trend_slope_90d"
    )
    .filter(F.col("cov_price_90d").isNotNull())
    .orderBy(F.desc("cov_price_90d"))
    .limit(100)
)

# COMMAND ----------

# JustTCG momentum score

# Simple momentum score.
# This is not final modeling, just EDA.
# It combines 7d, 30d, 90d movement and trend slopes.

jtcg_momentum = (
    jtcg_card_prices
    .withColumn(
        "momentum_score",
        F.coalesce(F.col("price_change_7d"), F.lit(0)) * F.lit(0.2)
        + F.coalesce(F.col("price_change_30d"), F.lit(0)) * F.lit(0.4)
        + F.coalesce(F.col("price_change_90d"), F.lit(0)) * F.lit(0.4)
    )
)

display(
    jtcg_momentum
    .select(
        "justtcg_id",
        "name",
        "set_name",
        "card_number",
        "rarity",
        "condition",
        "printing",
        "language",
        "representative_price",
        "price_change_7d",
        "price_change_30d",
        "price_change_90d",
        "momentum_score"
    )
    .orderBy(F.desc("momentum_score"))
    .limit(100)
)

# COMMAND ----------

# COMMAND ----------

# Potential undervalued card:
# - current price is at least $5
# - current price is near 1-year low
# - 1-year high is materially higher
#
# This is only a candidate signal.

MIN_CURRENT_PRICE = 5

jtcg_near_lows = (
    jtcg_card_prices
    .withColumn(
        "price_to_1y_low",
        F.when(
            F.col("min_price_1y") > 0,
            F.col("representative_price") / F.col("min_price_1y")
        )
    )
    .withColumn(
        "upside_to_1y_high",
        F.when(
            F.col("representative_price") > 0,
            F.col("max_price_1y") / F.col("representative_price")
        )
    )
    .filter(F.col("representative_price") >= MIN_CURRENT_PRICE)
    .filter(F.col("price_to_1y_low").isNotNull())
    .filter(F.col("upside_to_1y_high").isNotNull())
    .filter(F.col("price_to_1y_low") <= 1.15)
    .filter(F.col("upside_to_1y_high") >= 1.5)
)

display(
    jtcg_near_lows
    .select(
        "justtcg_id",
        "name",
        "set_name",
        "card_number",
        "rarity",
        "condition",
        "printing",
        "language",
        "representative_price",
        "min_price_1y",
        "max_price_1y",
        "price_to_1y_low",
        "upside_to_1y_high",
        "price_change_90d"
    )
    .orderBy(F.desc("upside_to_1y_high"))
    .limit(100)
)

# COMMAND ----------

# COMMAND ----------

# Compare prices by condition for a specific Pokémon.
# Change TARGET_POKEMON_NAME to inspect a different Pokémon.

TARGET_POKEMON_NAME = "Charizard"

specific_pokemon_variants = (
    jtcg_card_variants
    .filter(F.lower(F.col("name")).contains(TARGET_POKEMON_NAME.lower()))
    .filter(F.col("price").isNotNull())
)

condition_premium_specific_pokemon = (
    specific_pokemon_variants
    .groupBy("condition")
    .agg(
        F.count("*").alias("variant_rows"),
        F.countDistinct("justtcg_id").alias("distinct_cards"),
        F.avg("price").alias("avg_price"),
        F.expr("percentile_approx(price, 0.5)").alias("median_price"),
        F.min("price").alias("min_price"),
        F.max("price").alias("max_price"),
        F.stddev("price").alias("stddev_price")
    )
    .orderBy(F.desc("median_price"))
)

display(condition_premium_specific_pokemon)

# COMMAND ----------

# COMMAND ----------

display(
    specific_pokemon_variants
    .select(
        "justtcg_id",
        "variant_id",
        "name",
        "set_name",
        "card_number",
        "rarity",
        "condition",
        "printing",
        "language",
        "price",
        "price_change_30d",
        "price_change_90d"
    )
    .orderBy("condition", F.desc("price"))
)

# COMMAND ----------

# COMMAND ----------

# Compare average prices by printing.
# This helps quantify premiums for holofoil, reverse holofoil, 1st edition, etc.

printing_premium = (
    jtcg_card_variants
    .groupBy("printing")
    .agg(
        F.count("*").alias("variant_rows"),
        F.countDistinct("justtcg_id").alias("distinct_cards"),
        F.avg("price").alias("avg_price"),
        F.expr("percentile_approx(price, 0.5)").alias("median_price"),
        F.max("price").alias("max_price")
    )
    .orderBy(F.desc("median_price"))
)

display(printing_premium)

# COMMAND ----------

# COMMAND ----------

source_summary_rows = [
    {
        "source": "pokemontcg_tcgplayer",
        "grain": "card_id + price_variant",
        "price_rows": float(ptcg_tcg_prices_clean.count()),
        "distinct_cards": float(ptcg_tcg_prices_clean.select("card_id").distinct().count()),
    },
    {
        "source": "pokemontcg_tcgplayer_representative",
        "grain": "card_id",
        "price_rows": float(ptcg_card_prices.count()),
        "distinct_cards": float(ptcg_card_prices.select("card_id").distinct().count()),
    },
    {
        "source": "pokemontcg_cardmarket",
        "grain": "card_id",
        "price_rows": float(ptcg_cardmarket_prices.count()),
        "distinct_cards": float(ptcg_cardmarket_prices.select("card_id").distinct().count()),
    },
    {
        "source": "justtcg_variants",
        "grain": "justtcg_id + variant_id",
        "price_rows": float(jtcg_card_variants.count()),
        "distinct_cards": float(jtcg_card_variants.select("justtcg_id").distinct().count()),
    },
    {
        "source": "justtcg_representative",
        "grain": "justtcg_id",
        "price_rows": float(jtcg_card_prices.count()),
        "distinct_cards": float(jtcg_card_prices.select("justtcg_id").distinct().count()),
    },
]

source_summary_df = spark.createDataFrame(source_summary_rows)

display(source_summary_df)