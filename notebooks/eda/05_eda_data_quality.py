# Databricks notebook source
# Databricks notebook source
# MAGIC %md
# MAGIC # 07 - EDA Data Quality
# MAGIC
# MAGIC Goal:
# MAGIC - Check if our Silver tables are healthy
# MAGIC - Check row counts, duplicates, nulls, errors, price issues, and source coverage
# MAGIC - Do not create Gold/modeling tables yet
# MAGIC
# MAGIC This notebook reads from:
# MAGIC - Pokémon TCG Silver tables
# MAGIC - JustTCG Silver tables
# MAGIC - Error tables

# COMMAND ----------

#import libraries
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# COMMAND ----------

# COMMAND ----------

POKEMONTCG_CARDS_TABLE = "workspace.pokemon_market.silver_pokemontcg_cards"
POKEMONTCG_TCGPLAYER_PRICES_TABLE = "workspace.pokemon_market.silver_pokemontcg_tcgplayer_prices"
POKEMONTCG_CARDMARKET_PRICES_TABLE = "workspace.pokemon_market.silver_pokemontcg_cardmarket_prices"
POKEMONTCG_ERRORS_TABLE = "workspace.pokemon_market.silver_pokemontcg_errors"

JUSTTCG_CARDS_TABLE = "workspace.pokemon_market.silver_justtcg_cards"
JUSTTCG_VARIANTS_TABLE = "workspace.pokemon_market.silver_justtcg_variants_prices"
JUSTTCG_ERRORS_TABLE = "workspace.pokemon_market.silver_justtcg_errors"

# COMMAND ----------

#Load Tables
ptcg_cards = spark.table(POKEMONTCG_CARDS_TABLE)
ptcg_tcg_prices = spark.table(POKEMONTCG_TCGPLAYER_PRICES_TABLE)
ptcg_cardmarket_prices = spark.table(POKEMONTCG_CARDMARKET_PRICES_TABLE)
ptcg_errors = spark.table(POKEMONTCG_ERRORS_TABLE)

jtcg_cards = spark.table(JUSTTCG_CARDS_TABLE)
jtcg_variants = spark.table(JUSTTCG_VARIANTS_TABLE)
jtcg_errors = spark.table(JUSTTCG_ERRORS_TABLE)

# COMMAND ----------

#Basic table counts

table_counts = [
    ("silver_pokemontcg_cards", ptcg_cards.count()),
    ("silver_pokemontcg_tcgplayer_prices", ptcg_tcg_prices.count()),
    ("silver_pokemontcg_cardmarket_prices", ptcg_cardmarket_prices.count()),
    ("silver_pokemontcg_errors", ptcg_errors.count()),
    ("silver_justtcg_cards", jtcg_cards.count()),
    ("silver_justtcg_variants_prices", jtcg_variants.count()),
    ("silver_justtcg_errors", jtcg_errors.count()),
]

counts_df = spark.createDataFrame(table_counts, ["table_name", "row_count"])

display(counts_df)

# COMMAND ----------

#Inspecting schemas

print("Pokémon TCG Cards")
ptcg_cards.printSchema()

print("Pokémon TCG TCGplayer Prices")
ptcg_tcg_prices.printSchema()

print("Pokémon TCG Cardmarket Prices")
ptcg_cardmarket_prices.printSchema()

print("JustTCG Cards")
jtcg_cards.printSchema()

print("JustTCG Variants")
jtcg_variants.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pokemon TCG Quality Checks

# COMMAND ----------

# MAGIC %md
# MAGIC #####Pokemon TCG card uniqueness

# COMMAND ----------

# one row per card_id

display(
    ptcg_cards
    .agg(
        F.count("*").alias("rows"),
        F.countDistinct("card_id").alias("distinct_card_ids"),
        (F.count("*") - F.countDistinct("card_id")).alias("duplicate_card_id_rows")
    )
)

# COMMAND ----------


display(
    ptcg_cards
    .groupBy("card_id")
    .count()
    .filter(F.col("count") > 1)
    .orderBy(F.desc("count"))
    .limit(50)
)

# COMMAND ----------

# MAGIC %md
# MAGIC #####Pokemon TCG card null check

# COMMAND ----------

# COMMAND ----------

ptcg_card_null_checks = (
    ptcg_cards
    .select(
        F.count("*").alias("rows"),

        F.count("card_id").alias("card_id_non_null"),
        F.count("card_name").alias("card_name_non_null"),
        F.count("card_number").alias("card_number_non_null"),
        F.count("artist").alias("artist_non_null"),
        F.count("rarity").alias("rarity_non_null"),
        F.count("set_id").alias("set_id_non_null"),
        F.count("set_name").alias("set_name_non_null"),
        F.count("set_series").alias("set_series_non_null"),
        F.count("set_release_date").alias("set_release_date_non_null"),
        F.count("tcgplayer_url").alias("tcgplayer_url_non_null"),
        F.count("cardmarket_url").alias("cardmarket_url_non_null"),
    )
)

display(ptcg_card_null_checks)

# COMMAND ----------

# MAGIC %md
# MAGIC #####Pokémon TCG critical null rows
# MAGIC Critical fields for the card table: 
# MAGIC -     card_id
# MAGIC -     card_name
# MAGIC -     card_number
# MAGIC -     set_id

# COMMAND ----------

ptcg_card_critical_nulls = (
    ptcg_cards
    .filter(
        F.col("card_id").isNull() |
        F.col("card_name").isNull() |
        F.col("card_number").isNull() |
        F.col("set_id").isNull()
    )
)

print("Pokémon TCG critical null rows:", ptcg_card_critical_nulls.count())

display(ptcg_card_critical_nulls.limit(50))

# COMMAND ----------

# MAGIC %md
# MAGIC #####Pokemon TCG player price uniqueness

# COMMAND ----------

display(
    ptcg_tcg_prices
    .agg(
        F.count("*").alias("rows"),
        F.countDistinct("card_id", "price_variant").alias("distinct_card_variant_keys"),
        (F.count("*") - F.countDistinct("card_id", "price_variant")).alias("duplicate_key_rows")
    )
)

# COMMAND ----------

display(
    ptcg_tcg_prices
    .groupBy("card_id", "price_variant")
    .count()
    .filter(F.col("count") > 1)
    .orderBy(F.desc("count"))
    .limit(50)
)

# COMMAND ----------

# MAGIC %md
# MAGIC #####Pokemon TCG price null checks

# COMMAND ----------

display(
    ptcg_tcg_prices
    .select(
        F.count("*").alias("rows"),
        F.count("card_id").alias("card_id_non_null"),
        F.count("price_variant").alias("price_variant_non_null"),
        F.count("price_low").alias("price_low_non_null"),
        F.count("price_mid").alias("price_mid_non_null"),
        F.count("price_high").alias("price_high_non_null"),
        F.count("price_market").alias("price_market_non_null"),
        F.count("price_direct_low").alias("price_direct_low_non_null"),
        F.count("price_updated_at").alias("price_updated_at_non_null")
    )
)

# COMMAND ----------


#Pokémon TCG rows where all price fields are null
ptcg_tcg_all_price_nulls = (
    ptcg_tcg_prices
    .filter(
        F.col("price_low").isNull() &
        F.col("price_mid").isNull() &
        F.col("price_high").isNull() &
        F.col("price_market").isNull() &
        F.col("price_direct_low").isNull()
    )
)

print("TCGplayer rows with all price fields null:", ptcg_tcg_all_price_nulls.count())

display(ptcg_tcg_all_price_nulls.limit(50))

# COMMAND ----------

# Pokémon TCG bad price checks

ptcg_bad_prices = (
    ptcg_tcg_prices
    .filter(
        (F.col("price_low") < 0) |
        (F.col("price_mid") < 0) |
        (F.col("price_high") < 0) |
        (F.col("price_market") < 0) |
        (F.col("price_direct_low") < 0)
    )
)

print("Pokémon TCG bad negative price rows:", ptcg_bad_prices.count())

display(ptcg_bad_prices.limit(50))

# COMMAND ----------

# MAGIC %md
# MAGIC #####Pokémon TCG price variant distribution

# COMMAND ----------

display(
    ptcg_tcg_prices
    .groupBy("price_variant")
    .count()
    .orderBy(F.desc("count"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC #####Pokémon TCG Cardmarket coverage

# COMMAND ----------


display(
    ptcg_cardmarket_prices
    .select(
        F.count("*").alias("rows"),
        F.countDistinct("card_id").alias("distinct_cards"),
        F.count("average_sell_price").alias("average_sell_price_non_null"),
        F.count("low_price").alias("low_price_non_null"),
        F.count("trend_price").alias("trend_price_non_null"),
        F.count("avg_7d").alias("avg_7d_non_null"),
        F.count("avg_30d").alias("avg_30d_non_null")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## JustTCG Quality Checks

# COMMAND ----------

# MAGIC %md
# MAGIC ##### JustTCG card/product uniqueness

# COMMAND ----------

display(
    jtcg_cards
    .agg(
        F.count("*").alias("rows"),
        F.countDistinct("justtcg_id").alias("distinct_justtcg_ids"),
        (F.count("*") - F.countDistinct("justtcg_id")).alias("duplicate_justtcg_id_rows")
    )
)

# COMMAND ----------

display(
    jtcg_cards
    .groupBy("justtcg_id")
    .count()
    .filter(F.col("count") > 1)
    .orderBy(F.desc("count"))
    .limit(50)
)

# COMMAND ----------

# Ensure only pokemon cards

display(
    jtcg_cards
    .groupBy("game")
    .count()
    .orderBy(F.desc("count"))
)

# COMMAND ----------

#  sealed vs non-sealed products

display(
    jtcg_cards
    .groupBy("is_likely_sealed")
    .count()
)

# COMMAND ----------

# standard null checks

display(
    jtcg_cards
    .select(
        F.count("*").alias("rows"),
        F.count("justtcg_id").alias("justtcg_id_non_null"),
        F.count("name").alias("name_non_null"),
        F.count("game").alias("game_non_null"),
        F.count("set_id").alias("set_id_non_null"),
        F.count("set_name").alias("set_name_non_null"),
        F.count("card_number").alias("card_number_non_null"),
        F.count("rarity").alias("rarity_non_null"),
        F.count("tcgplayer_id").alias("tcgplayer_id_non_null"),
        F.count("variant_count").alias("variant_count_non_null"),
        F.count("query_text").alias("query_text_non_null")
    )
)

# COMMAND ----------

# Check for critical nulls

jtcg_critical_nulls = (
    jtcg_cards
    .filter(
        F.col("justtcg_id").isNull() |
        F.col("name").isNull() |
        F.col("game").isNull()
    )
)

print("JustTCG critical null rows:", jtcg_critical_nulls.count())

display(jtcg_critical_nulls.limit(50))

# COMMAND ----------

# Asses variant uniqueness

display(
    jtcg_variants
    .agg(
        F.count("*").alias("rows"),
        F.countDistinct("justtcg_id", "variant_id").alias("distinct_card_variant_keys"),
        (F.count("*") - F.countDistinct("justtcg_id", "variant_id")).alias("duplicate_key_rows")
    )
)

# COMMAND ----------

# COMMAND ----------

display(
    jtcg_variants
    .groupBy("justtcg_id", "variant_id")
    .count()
    .filter(F.col("count") > 1)
    .orderBy(F.desc("count"))
    .limit(50)
)

# COMMAND ----------

# rows with missing prices

jtcg_missing_price = jtcg_variants.filter(F.col("price").isNull())

print("JustTCG variant rows missing price:", jtcg_missing_price.count())

display(jtcg_missing_price.limit(50))

# COMMAND ----------

#Language distribution

display(
    jtcg_variants
    .groupBy("language")
    .count()
    .orderBy(F.desc("count"))
)

# COMMAND ----------

# Distribution of condition

display(
    jtcg_variants
    .groupBy("condition")
    .count()
    .orderBy(F.desc("count"))
)

# COMMAND ----------

#rarity distribution of card

display(
    jtcg_variants
    .groupBy("printing")
    .count()
    .orderBy(F.desc("count"))
)

# COMMAND ----------

# Price coverage of ptcg

ptcg_total_cards = ptcg_cards.select("card_id").distinct()

ptcg_tcg_covered = ptcg_tcg_prices.select("card_id").distinct()
ptcg_cm_covered = ptcg_cardmarket_prices.select("card_id").distinct()

coverage_df = (
    ptcg_total_cards.alias("c")
    .join(ptcg_tcg_covered.alias("t"), on="card_id", how="left")
    .join(ptcg_cm_covered.alias("cm"), on="card_id", how="left")
    .select(
        F.count("*").alias("total_pokemontcg_cards"),
        F.count("t.card_id").alias("cards_with_tcgplayer_price"),
        F.count("cm.card_id").alias("cards_with_cardmarket_price"),
        (F.count("t.card_id") / F.count("*")).alias("tcgplayer_coverage_rate"),
        (F.count("cm.card_id") / F.count("*")).alias("cardmarket_coverage_rate")
    )
)

display(coverage_df)

# COMMAND ----------

# JustTCG price coverage summary

display(
    jtcg_cards.alias("c")
    .join(
        jtcg_variants.select("justtcg_id").distinct().alias("v"),
        on="justtcg_id",
        how="left"
    )
    .select(
        F.countDistinct("c.justtcg_id").alias("total_justtcg_records"),
        F.countDistinct("v.justtcg_id").alias("records_with_variants"),
        (F.countDistinct("v.justtcg_id") / F.countDistinct("c.justtcg_id")).alias("variant_coverage_rate")
    )
)

# COMMAND ----------

# COMMAND ----------

summary_rows = [
    {
        "area": "pokemontcg_cards",
        "row_count": ptcg_cards.count(),
        "primary_key": "card_id",
        "distinct_key_count": ptcg_cards.select("card_id").distinct().count(),
        "notes": "Canonical-ish card identity table from Pokémon TCG API"
    },
    {
        "area": "pokemontcg_tcgplayer_prices",
        "row_count": ptcg_tcg_prices.count(),
        "primary_key": "card_id + price_variant",
        "distinct_key_count": ptcg_tcg_prices.select("card_id", "price_variant").distinct().count(),
        "notes": "One row per card and TCGplayer price variant"
    },
    {
        "area": "pokemontcg_cardmarket_prices",
        "row_count": ptcg_cardmarket_prices.count(),
        "primary_key": "card_id",
        "distinct_key_count": ptcg_cardmarket_prices.select("card_id").distinct().count(),
        "notes": "One row per card with Cardmarket prices when available"
    },
    {
        "area": "justtcg_cards",
        "row_count": jtcg_cards.count(),
        "primary_key": "justtcg_id",
        "distinct_key_count": jtcg_cards.select("justtcg_id").distinct().count(),
        "notes": "JustTCG card/sealed product records"
    },
    {
        "area": "justtcg_variants_prices",
        "row_count": jtcg_variants.count(),
        "primary_key": "justtcg_id + variant_id",
        "distinct_key_count": jtcg_variants.select("justtcg_id", "variant_id").distinct().count(),
        "notes": "One row per condition/printing/language variant"
    },
]

summary_df = spark.createDataFrame(summary_rows)

display(summary_df)