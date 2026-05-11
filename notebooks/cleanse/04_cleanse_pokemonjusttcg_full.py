# Databricks notebook source
# --------------------------------------------------
# JustTCG Bronze v2 -> Silver Transform
# --------------------------------------------------
# Purpose:
# - Read raw JustTCG JSON payloads from Bronze
# - Parse card/sealed-product level fields
# - Expand nested variants into a separate price table
# - Reject rows with parsing problems or non-Pokemon data
# - Write clean Silver tables
#
# This notebook/script does NOT call the API.
# It only transforms already-landed Bronze data.
# --------------------------------------------------

from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DoubleType,
    LongType,
    ArrayType,
)

# --------------------------------------------------
# Source and target table names
# --------------------------------------------------

BRONZE_TABLE = "workspace.pokemon_market.bronze_justtcg_target_pokemon_raw_v2"

SILVER_CARDS_TABLE = "workspace.pokemon_market.silver_justtcg_cards"
SILVER_VARIANTS_TABLE = "workspace.pokemon_market.silver_justtcg_variants_prices"
SILVER_ERRORS_TABLE = "workspace.pokemon_market.silver_justtcg_errors"


# --------------------------------------------------
# Read Bronze
# --------------------------------------------------
# Bronze should have:
# - source_system
# - endpoint
# - query_text
# - request_url
# - source_record_id
# - payload
# - run_id
# - ingested_at

bronze_df = spark.table(BRONZE_TABLE)

print("Bronze rows:", bronze_df.count())

display(bronze_df.limit(5))


# --------------------------------------------------
# Deduplicate Bronze
# --------------------------------------------------
# Bronze is append-only, so repeated runs can create duplicate records.
#
# For Silver, keep the latest version per source_record_id.
# source_record_id is the JustTCG card/product ID.

w = Window.partitionBy("source_record_id").orderBy(F.col("ingested_at").desc())

bronze_latest_df = (
    bronze_df
    .withColumn("rn", F.row_number().over(w))
    .filter(F.col("rn") == 1)
    .drop("rn")
)

print("Latest distinct Bronze records:", bronze_latest_df.count())

# COMMAND ----------

# --------------------------------------------------
# Define manual JSON schema
# --------------------------------------------------
# JustTCG payload shape looks like:
#
# {
#   "id": "...",
#   "name": "...",
#   "game": "Pokemon",
#   "set": "...",
#   "set_name": "...",
#   "number": "...",
#   "rarity": "...",
#   "tcgplayerId": "...",
#   "details": "...",
#   "variants": [
#      {
#        "id": "...",
#        "condition": "...",
#        "printing": "...",
#        "language": "...",
#        "price": 123.45,
#        "lastUpdated": 1777299317,
#        "priceHistory": [{"p": 100, "t": 1776729600}],
#        ...
#      }
#   ]
# }

price_history_schema = StructType([
    StructField("p", DoubleType(), True),  # price
    StructField("t", LongType(), True),    # unix timestamp
])

variant_schema = StructType([
    StructField("id", StringType(), True),
    StructField("condition", StringType(), True),
    StructField("printing", StringType(), True),
    StructField("language", StringType(), True),
    StructField("tcgplayerSkuId", StringType(), True),

    StructField("price", DoubleType(), True),
    StructField("lastUpdated", LongType(), True),

    StructField("priceHistory", ArrayType(price_history_schema), True),

    StructField("priceChange24hr", DoubleType(), True),

    StructField("priceChange7d", DoubleType(), True),
    StructField("avgPrice", DoubleType(), True),
    StructField("minPrice7d", DoubleType(), True),
    StructField("maxPrice7d", DoubleType(), True),
    StructField("stddevPopPrice7d", DoubleType(), True),
    StructField("covPrice7d", DoubleType(), True),
    StructField("iqrPrice7d", DoubleType(), True),
    StructField("trendSlope7d", DoubleType(), True),
    StructField("priceChangesCount7d", DoubleType(), True),

    StructField("priceChange30d", DoubleType(), True),
    StructField("avgPrice30d", DoubleType(), True),
    StructField("minPrice30d", DoubleType(), True),
    StructField("maxPrice30d", DoubleType(), True),
    StructField("stddevPopPrice30d", DoubleType(), True),
    StructField("covPrice30d", DoubleType(), True),
    StructField("iqrPrice30d", DoubleType(), True),
    StructField("trendSlope30d", DoubleType(), True),
    StructField("priceChangesCount30d", DoubleType(), True),
    StructField("priceRelativeTo30dRange", DoubleType(), True),

    StructField("priceChange90d", DoubleType(), True),
    StructField("avgPrice90d", DoubleType(), True),
    StructField("minPrice90d", DoubleType(), True),
    StructField("maxPrice90d", DoubleType(), True),
    StructField("stddevPopPrice90d", DoubleType(), True),
    StructField("covPrice90d", DoubleType(), True),
    StructField("iqrPrice90d", DoubleType(), True),
    StructField("trendSlope90d", DoubleType(), True),
    StructField("priceChangesCount90d", DoubleType(), True),
    StructField("priceRelativeTo90dRange", DoubleType(), True),

    StructField("minPrice1y", DoubleType(), True),
    StructField("maxPrice1y", DoubleType(), True),
    StructField("minPriceAllTime", DoubleType(), True),
    StructField("minPriceAllTimeDate", StringType(), True),
    StructField("maxPriceAllTime", DoubleType(), True),
    StructField("maxPriceAllTimeDate", StringType(), True),
])

payload_schema = StructType([
    StructField("id", StringType(), True),
    StructField("name", StringType(), True),
    StructField("game", StringType(), True),
    StructField("set", StringType(), True),
    StructField("set_name", StringType(), True),
    StructField("number", StringType(), True),
    StructField("rarity", StringType(), True),
    StructField("tcgplayerId", StringType(), True),
    StructField("mtgjsonId", StringType(), True),
    StructField("scryfallId", StringType(), True),
    StructField("details", StringType(), True),
    StructField("variants", ArrayType(variant_schema), True),
])

# COMMAND ----------

# --------------------------------------------------
# Parse raw JSON payload
# --------------------------------------------------

parsed_df = bronze_latest_df.withColumn(
    "parsed",
    F.from_json(F.col("payload"), payload_schema)
)

display(
    parsed_df.select(
        "source_record_id",
        "query_text",
        "parsed.id",
        "parsed.name",
        "parsed.game",
        "parsed.set",
        "parsed.set_name",
        "parsed.number",
        "parsed.rarity",
        "parsed.variants",
    ).limit(10)
)


# --------------------------------------------------
# Error checks
# --------------------------------------------------
# Critical errors:
# - payload missing
# - JSON parse failed
# - JustTCG ID missing
# - name missing
# - game missing
# - game is not Pokemon
#
# We do NOT reject sealed products here.
# JustTCG returns sealed products too, and sealed prices are useful later.
#
# We also do NOT reject missing price/variants at this stage.
# We can flag missing variants later.

error_checked_df = (
    parsed_df
    .withColumn(
        "error_reason",
        F.concat_ws(
            "; ",
            F.when(F.col("payload").isNull(), F.lit("payload_is_null")),
            F.when(F.col("parsed").isNull(), F.lit("payload_json_parse_failed")),
            F.when(F.col("parsed.id").isNull(), F.lit("justtcg_id_missing")),
            F.when(F.col("parsed.name").isNull(), F.lit("name_missing")),
            F.when(F.col("parsed.game").isNull(), F.lit("game_missing")),
            F.when(
                F.lower(F.col("parsed.game")) != F.lit("pokemon"),
                F.lit("game_not_pokemon")
            ),
        )
    )
)

errors_df = (
    error_checked_df
    .filter(F.col("error_reason") != "")
    .select(
        "source_system",
        "endpoint",
        "query_text",
        "request_url",
        "source_record_id",
        "run_id",
        "ingested_at",
        "payload",
        "error_reason",
    )
    .withColumn("error_stage", F.lit("bronze_to_silver_parse"))
    .withColumn("processed_at", F.current_timestamp())
)

clean_df = error_checked_df.filter(F.col("error_reason") == "")

print("Clean rows:", clean_df.count())
print("Error rows:", errors_df.count())

display(errors_df.limit(20))


# COMMAND ----------

# --------------------------------------------------
# Write error table
# --------------------------------------------------

(
    errors_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SILVER_ERRORS_TABLE)
)

print(f"Wrote JustTCG error table: {SILVER_ERRORS_TABLE}")


# COMMAND ----------


# --------------------------------------------------
# Build Silver JustTCG card/product table
# --------------------------------------------------
# Grain:
# - one row per JustTCG record
#
# Important:
# JustTCG's /cards endpoint can include both:
# - actual cards
# - sealed products
#
# So we create is_likely_sealed to help separate them later.

silver_cards_df = (
    clean_df
    .select(
        F.col("parsed.id").alias("justtcg_id"),
        F.col("parsed.name").alias("name"),
        F.col("parsed.game").alias("game"),

        F.col("parsed.set").alias("set_id"),
        F.col("parsed.set_name").alias("set_name"),
        F.col("parsed.number").alias("card_number"),
        F.col("parsed.rarity").alias("rarity"),

        F.col("parsed.tcgplayerId").alias("tcgplayer_id"),
        F.col("parsed.details").alias("details"),

        # Count how many nested variants this record has.
        # Cards/products with no variants may not have price data.
        F.size(F.col("parsed.variants")).alias("variant_count"),

        # Carry source/query metadata.
        F.col("query_text"),
        F.col("source_system"),
        F.col("source_record_id"),
        F.col("request_url"),
        F.col("run_id"),
        F.col("ingested_at"),
    )
    .withColumn(
        "is_likely_sealed",
        F.when(
            (F.col("card_number") == "N/A") |
            (F.lower(F.col("name")).contains("booster")) |
            (F.lower(F.col("name")).contains("elite trainer box")) |
            (F.lower(F.col("name")).contains("etb")) |
            (F.lower(F.col("name")).contains("collection")) |
            (F.lower(F.col("name")).contains("tin")) |
            (F.lower(F.col("name")).contains("case")) |
            (F.lower(F.col("name")).contains("box")) |
            (F.lower(F.col("name")).contains("pack")),
            F.lit(True)
        ).otherwise(F.lit(False))
    )
    .withColumn("processed_at", F.current_timestamp())
)

display(silver_cards_df.limit(20))

(
    silver_cards_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SILVER_CARDS_TABLE)
)

print(f"Wrote JustTCG cards table: {SILVER_CARDS_TABLE}")

# COMMAND ----------

# --------------------------------------------------
# Build Silver JustTCG variant price table
# --------------------------------------------------
# Grain:
# - one row per JustTCG variant
#
# This is the important price table.
# Variants capture condition / printing / language / price.
#
# Example variants:
# - Lightly Played / Holofoil / English
# - Near Mint / Reverse Holofoil / English
# - Sealed / Normal / English

silver_variants_df = (
    clean_df
    .filter(F.col("parsed.variants").isNotNull())
    .select(
        F.col("parsed.id").alias("justtcg_id"),
        F.col("parsed.name").alias("name"),
        F.col("parsed.game").alias("game"),
        F.col("parsed.set").alias("set_id"),
        F.col("parsed.set_name").alias("set_name"),
        F.col("parsed.number").alias("card_number"),
        F.col("parsed.rarity").alias("rarity"),
        F.col("parsed.tcgplayerId").alias("tcgplayer_id"),

        F.explode(F.col("parsed.variants")).alias("variant"),

        F.col("query_text"),
        F.col("source_system"),
        F.col("source_record_id"),
        F.col("request_url"),
        F.col("run_id"),
        F.col("ingested_at"),
    )
    .select(
        "justtcg_id",
        "name",
        "game",
        "set_id",
        "set_name",
        "card_number",
        "rarity",
        "tcgplayer_id",

        F.col("variant.id").alias("variant_id"),
        F.col("variant.condition").alias("condition"),
        F.col("variant.printing").alias("printing"),
        F.col("variant.language").alias("language"),
        F.col("variant.tcgplayerSkuId").alias("tcgplayer_sku_id"),

        F.col("variant.price").alias("price"),
        F.from_unixtime(F.col("variant.lastUpdated")).cast("timestamp").alias("price_last_updated_at"),

        F.col("variant.priceChange24hr").alias("price_change_24h"),

        F.col("variant.priceChange7d").alias("price_change_7d"),
        F.col("variant.avgPrice").alias("avg_price_7d"),
        F.col("variant.minPrice7d").alias("min_price_7d"),
        F.col("variant.maxPrice7d").alias("max_price_7d"),
        F.col("variant.stddevPopPrice7d").alias("stddev_pop_price_7d"),
        F.col("variant.covPrice7d").alias("cov_price_7d"),
        F.col("variant.iqrPrice7d").alias("iqr_price_7d"),
        F.col("variant.trendSlope7d").alias("trend_slope_7d"),
        F.col("variant.priceChangesCount7d").alias("price_changes_count_7d"),

        F.col("variant.priceChange30d").alias("price_change_30d"),
        F.col("variant.avgPrice30d").alias("avg_price_30d"),
        F.col("variant.minPrice30d").alias("min_price_30d"),
        F.col("variant.maxPrice30d").alias("max_price_30d"),
        F.col("variant.stddevPopPrice30d").alias("stddev_pop_price_30d"),
        F.col("variant.covPrice30d").alias("cov_price_30d"),
        F.col("variant.iqrPrice30d").alias("iqr_price_30d"),
        F.col("variant.trendSlope30d").alias("trend_slope_30d"),
        F.col("variant.priceChangesCount30d").alias("price_changes_count_30d"),
        F.col("variant.priceRelativeTo30dRange").alias("price_relative_to_30d_range"),

        F.col("variant.priceChange90d").alias("price_change_90d"),
        F.col("variant.avgPrice90d").alias("avg_price_90d"),
        F.col("variant.minPrice90d").alias("min_price_90d"),
        F.col("variant.maxPrice90d").alias("max_price_90d"),
        F.col("variant.stddevPopPrice90d").alias("stddev_pop_price_90d"),
        F.col("variant.covPrice90d").alias("cov_price_90d"),
        F.col("variant.iqrPrice90d").alias("iqr_price_90d"),
        F.col("variant.trendSlope90d").alias("trend_slope_90d"),
        F.col("variant.priceChangesCount90d").alias("price_changes_count_90d"),
        F.col("variant.priceRelativeTo90dRange").alias("price_relative_to_90d_range"),

        F.col("variant.minPrice1y").alias("min_price_1y"),
        F.col("variant.maxPrice1y").alias("max_price_1y"),
        F.col("variant.minPriceAllTime").alias("min_price_all_time"),
        F.to_timestamp(F.col("variant.minPriceAllTimeDate")).alias("min_price_all_time_date"),
        F.col("variant.maxPriceAllTime").alias("max_price_all_time"),
        F.to_timestamp(F.col("variant.maxPriceAllTimeDate")).alias("max_price_all_time_date"),

        # Keep the full price history array as a nested column for now.
        # Later, if useful, we can explode it into its own history table.
        F.col("variant.priceHistory").alias("price_history"),

        "query_text",
        "source_system",
        "source_record_id",
        "request_url",
        "run_id",
        "ingested_at",
    )
    .withColumn("price_source", F.lit("justtcg"))
    .withColumn("currency", F.lit("USD"))
    .withColumn("processed_at", F.current_timestamp())
)

display(silver_variants_df.limit(20))

(
    silver_variants_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SILVER_VARIANTS_TABLE)
)

print(f"Wrote JustTCG variants/prices table: {SILVER_VARIANTS_TABLE}")


# COMMAND ----------

# --------------------------------------------------
# Final validation checks
# --------------------------------------------------

print("JustTCG Silver cards/products:", spark.table(SILVER_CARDS_TABLE).count())
print("JustTCG variant price rows:", spark.table(SILVER_VARIANTS_TABLE).count())
print("JustTCG error rows:", spark.table(SILVER_ERRORS_TABLE).count())


# --------------------------------------------------
# Data quality / coverage checks
# --------------------------------------------------

# Check that only Pokemon made it through.
display(
    spark.table(SILVER_CARDS_TABLE)
    .groupBy("game")
    .count()
)

# Check how many are likely sealed products.
display(
    spark.table(SILVER_CARDS_TABLE)
    .groupBy("is_likely_sealed")
    .count()
)

# Check variant conditions.
display(
    spark.table(SILVER_VARIANTS_TABLE)
    .groupBy("condition")
    .count()
    .orderBy(F.desc("count"))
)

# Check variant printings.
display(
    spark.table(SILVER_VARIANTS_TABLE)
    .groupBy("printing")
    .count()
    .orderBy(F.desc("count"))
)

# Check price coverage.
display(
    spark.table(SILVER_VARIANTS_TABLE)
    .select(
        F.count("*").alias("variant_rows"),
        F.count("price").alias("rows_with_price"),
        F.count("price_last_updated_at").alias("rows_with_last_updated"),
        F.count("price_history").alias("rows_with_price_history"),
    )
)

# See highest-priced variants.
display(
    spark.table(SILVER_VARIANTS_TABLE)
    .orderBy(F.desc("price"))
    .limit(50)
)