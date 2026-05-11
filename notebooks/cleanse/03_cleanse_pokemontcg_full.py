# Databricks notebook source
# --------------------------------------------------
# Pokémon TCG Bronze v2 -> Silver Transform
# --------------------------------------------------
# Purpose:
# - Read raw Pokémon TCG JSON payloads from Bronze
# - Parse nested JSON into structured fields
# - Create clean Silver card table
# - Create TCGplayer price table
# - Create Cardmarket price table
# - Send bad/problem rows to an error table
#
# Important:
# - This does NOT call the API.
# - This only transforms data already stored in Bronze.
# --------------------------------------------------

from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    DoubleType,
    MapType,
)

# --------------------------------------------------
# Source and target table names
# --------------------------------------------------

BRONZE_TABLE = "workspace.pokemon_market.bronze_pokemontcg_cards_raw_v2"

SILVER_CARDS_TABLE = "workspace.pokemon_market.silver_pokemontcg_cards"
SILVER_TCGPLAYER_PRICES_TABLE = "workspace.pokemon_market.silver_pokemontcg_tcgplayer_prices"
SILVER_CARDMARKET_PRICES_TABLE = "workspace.pokemon_market.silver_pokemontcg_cardmarket_prices"
SILVER_ERRORS_TABLE = "workspace.pokemon_market.silver_pokemontcg_errors"


# --------------------------------------------------
# Read Bronze table
# --------------------------------------------------
# Bronze table should have columns like:
# - source_system
# - endpoint
# - request_url
# - source_record_id
# - payload
# - run_id
# - ingested_at
#
# payload is the raw JSON string for each card.

bronze_df = spark.table(BRONZE_TABLE)

print("Bronze rows:", bronze_df.count())

display(bronze_df.limit(5))

# COMMAND ----------

# --------------------------------------------------
# Deduplicate Bronze
# --------------------------------------------------
# Bronze is append-only, so if you ran the ingestion multiple times,
# the same card may exist multiple times.
#
# For Silver, we keep only the latest version of each card based on ingested_at.

w = Window.partitionBy("source_record_id").orderBy(F.col("ingested_at").desc())

bronze_latest_df = (
    bronze_df
    .withColumn("rn", F.row_number().over(w))
    .filter(F.col("rn") == 1)
    .drop("rn")
)

print("Latest distinct Bronze card records:", bronze_latest_df.count())


# COMMAND ----------

# --------------------------------------------------
# Define manual JSON schema
# --------------------------------------------------
# We use a manual schema instead of inferring schema because:
# - serverless compute blocks custom RDD code
# - DBFS root may be disabled
# - manual schema is more predictable
#
# This schema matches the richer v2 pull:
# SELECT_FIELDS = "id,name,number,artist,rarity,set,images,tcgplayer,cardmarket"

tcgplayer_price_object_schema = StructType([
    StructField("low", DoubleType(), True),
    StructField("mid", DoubleType(), True),
    StructField("high", DoubleType(), True),
    StructField("market", DoubleType(), True),
    StructField("directLow", DoubleType(), True),
])

cardmarket_prices_schema = StructType([
    StructField("averageSellPrice", DoubleType(), True),
    StructField("lowPrice", DoubleType(), True),
    StructField("trendPrice", DoubleType(), True),
    StructField("reverseHoloSell", DoubleType(), True),
    StructField("reverseHoloLow", DoubleType(), True),
    StructField("reverseHoloTrend", DoubleType(), True),
    StructField("avg1", DoubleType(), True),
    StructField("avg7", DoubleType(), True),
    StructField("avg30", DoubleType(), True),
])

payload_schema = StructType([
    StructField("id", StringType(), True),
    StructField("name", StringType(), True),
    StructField("number", StringType(), True),
    StructField("artist", StringType(), True),
    StructField("rarity", StringType(), True),

    StructField("set", StructType([
        StructField("id", StringType(), True),
        StructField("name", StringType(), True),
        StructField("series", StringType(), True),
        StructField("releaseDate", StringType(), True),
        StructField("printedTotal", IntegerType(), True),
        StructField("total", IntegerType(), True),
    ]), True),

    StructField("images", StructType([
        StructField("small", StringType(), True),
        StructField("large", StringType(), True),
    ]), True),

    StructField("tcgplayer", StructType([
        StructField("url", StringType(), True),
        StructField("updatedAt", StringType(), True),
        StructField("prices", MapType(StringType(), tcgplayer_price_object_schema), True),
    ]), True),

    StructField("cardmarket", StructType([
        StructField("url", StringType(), True),
        StructField("updatedAt", StringType(), True),
        StructField("prices", cardmarket_prices_schema, True),
    ]), True),
])


# --------------------------------------------------
# Parse raw JSON payload
# --------------------------------------------------
# This creates a nested struct column called parsed.
# Example:
# parsed.id
# parsed.name
# parsed.set.id
# parsed.tcgplayer.prices
# parsed.cardmarket.prices

parsed_df = bronze_latest_df.withColumn(
    "parsed",
    F.from_json(F.col("payload"), payload_schema)
)

display(
    parsed_df.select(
        "source_record_id",
        "parsed.id",
        "parsed.name",
        "parsed.number",
        "parsed.artist",
        "parsed.rarity",
        "parsed.set.id",
        "parsed.set.name",
        "parsed.tcgplayer",
        "parsed.cardmarket",
    ).limit(10)
)

# COMMAND ----------

# --------------------------------------------------
# Error checks
# --------------------------------------------------
# These are critical errors.
#
# We DO NOT fail rows just because prices are missing.
# Some Pokémon cards may not have TCGplayer or Cardmarket data.
#
# Critical errors:
# - payload missing
# - JSON parse failed
# - card ID missing
# - card name missing
# - set ID missing
#
# Since this is the fixed v2 Bronze pull, set.id should now exist.
# If it does not, we still derive set_id from card_id as a fallback.

parsed_with_derived_df = (
    parsed_df
    .withColumn("card_id", F.col("parsed.id"))
    .withColumn(
        "derived_set_id",
        F.regexp_extract(F.col("parsed.id"), r"^(.+)-[^-]+$", 1)
    )
    .withColumn(
        "final_set_id",
        F.coalesce(F.col("parsed.set.id"), F.col("derived_set_id"))
    )
)

error_checked_df = (
    parsed_with_derived_df
    .withColumn(
        "error_reason",
        F.concat_ws(
            "; ",
            F.when(F.col("payload").isNull(), F.lit("payload_is_null")),
            F.when(F.col("parsed").isNull(), F.lit("payload_json_parse_failed")),
            F.when(F.col("parsed.id").isNull(), F.lit("card_id_missing")),
            F.when(F.col("parsed.name").isNull(), F.lit("card_name_missing")),
            F.when(
                F.col("final_set_id").isNull() | (F.col("final_set_id") == ""),
                F.lit("set_id_missing")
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

(
    errors_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SILVER_ERRORS_TABLE)
)

print(f"Wrote error table: {SILVER_ERRORS_TABLE}")

# COMMAND ----------

# MAGIC %md #Create the Silver card table

# COMMAND ----------

# --------------------------------------------------
# Build Silver card identity table
# --------------------------------------------------
# One row per card.
#
# This is your clean Pokémon TCG card table.
# It contains card identity, artist, rarity, set info, images, and source metadata.

silver_cards_df = (
    clean_df
    .select(
        F.col("parsed.id").alias("card_id"),
        F.col("parsed.name").alias("card_name"),
        F.col("parsed.number").alias("card_number"),
        F.col("parsed.artist").alias("artist"),
        F.col("parsed.rarity").alias("rarity"),

        F.col("final_set_id").alias("set_id"),
        F.col("parsed.set.name").alias("set_name"),
        F.col("parsed.set.series").alias("set_series"),
        F.to_date(F.col("parsed.set.releaseDate"), "yyyy/MM/dd").alias("set_release_date"),
        F.col("parsed.set.printedTotal").alias("set_printed_total"),
        F.col("parsed.set.total").alias("set_total"),

        F.col("parsed.images.small").alias("image_small_url"),
        F.col("parsed.images.large").alias("image_large_url"),

        F.col("parsed.tcgplayer.url").alias("tcgplayer_url"),
        F.to_timestamp(F.col("parsed.tcgplayer.updatedAt"), "yyyy/MM/dd").alias("tcgplayer_updated_at"),

        F.col("parsed.cardmarket.url").alias("cardmarket_url"),
        F.to_timestamp(F.col("parsed.cardmarket.updatedAt"), "yyyy/MM/dd").alias("cardmarket_updated_at"),

        F.col("source_system"),
        F.col("source_record_id"),
        F.col("request_url"),
        F.col("run_id"),
        F.col("ingested_at"),
    )
    .withColumn("processed_at", F.current_timestamp())
)

display(silver_cards_df.limit(20))


# COMMAND ----------

(
    silver_cards_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SILVER_CARDS_TABLE)
)

print(f"Wrote Silver cards table: {SILVER_CARDS_TABLE}")

# COMMAND ----------

# MAGIC %md #Create TCGplayer price table

# COMMAND ----------

# --------------------------------------------------
# Build TCGplayer prices table
# --------------------------------------------------
# Pokémon TCG's TCGplayer prices are nested by price variant.
#
# Example variants can include:
# - normal
# - holofoil
# - reverseHolofoil
# - 1stEditionHolofoil
#
# This table has one row per:
# card_id + price_variant
#
# We use explode, not explode_outer, because if no price object exists,
# we do not want a fake empty price row.

tcgplayer_prices_df = (
    clean_df
    .filter(F.col("parsed.tcgplayer.prices").isNotNull())
    .select(
        F.col("parsed.id").alias("card_id"),
        F.col("parsed.name").alias("card_name"),
        F.col("final_set_id").alias("set_id"),
        F.col("parsed.set.name").alias("set_name"),
        F.to_timestamp(F.col("parsed.tcgplayer.updatedAt"), "yyyy/MM/dd").alias("price_updated_at"),
        F.explode(F.col("parsed.tcgplayer.prices")).alias("price_variant", "price_obj"),
        F.col("run_id"),
        F.col("ingested_at"),
    )
    .select(
        "card_id",
        "card_name",
        "set_id",
        "set_name",
        "price_variant",

        F.col("price_obj.low").alias("price_low"),
        F.col("price_obj.mid").alias("price_mid"),
        F.col("price_obj.high").alias("price_high"),
        F.col("price_obj.market").alias("price_market"),
        F.col("price_obj.directLow").alias("price_direct_low"),

        F.lit("USD").alias("currency"),
        F.lit("tcgplayer").alias("price_source"),
        "price_updated_at",
        "run_id",
        "ingested_at",
    )
    .withColumn("processed_at", F.current_timestamp())
)

display(tcgplayer_prices_df.limit(20))



# COMMAND ----------

(
    tcgplayer_prices_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SILVER_TCGPLAYER_PRICES_TABLE)
)

print(f"Wrote TCGplayer prices table: {SILVER_TCGPLAYER_PRICES_TABLE}")


# COMMAND ----------

# MAGIC %md #Create Cardmarket price table
# MAGIC

# COMMAND ----------

# --------------------------------------------------
# Build Cardmarket prices table
# --------------------------------------------------
# Cardmarket pricing is one nested object per card.
#
# This table has one row per card that has Cardmarket price data.
#
# Currency is EUR because Cardmarket is a European marketplace.

cardmarket_prices_df = (
    clean_df
    .filter(F.col("parsed.cardmarket.prices").isNotNull())
    .select(
        F.col("parsed.id").alias("card_id"),
        F.col("parsed.name").alias("card_name"),
        F.col("final_set_id").alias("set_id"),
        F.col("parsed.set.name").alias("set_name"),

        F.col("parsed.cardmarket.prices.averageSellPrice").alias("average_sell_price"),
        F.col("parsed.cardmarket.prices.lowPrice").alias("low_price"),
        F.col("parsed.cardmarket.prices.trendPrice").alias("trend_price"),
        F.col("parsed.cardmarket.prices.reverseHoloSell").alias("reverse_holo_sell"),
        F.col("parsed.cardmarket.prices.reverseHoloLow").alias("reverse_holo_low"),
        F.col("parsed.cardmarket.prices.reverseHoloTrend").alias("reverse_holo_trend"),
        F.col("parsed.cardmarket.prices.avg1").alias("avg_1d"),
        F.col("parsed.cardmarket.prices.avg7").alias("avg_7d"),
        F.col("parsed.cardmarket.prices.avg30").alias("avg_30d"),

        F.lit("EUR").alias("currency"),
        F.lit("cardmarket").alias("price_source"),
        F.to_timestamp(F.col("parsed.cardmarket.updatedAt"), "yyyy/MM/dd").alias("cardmarket_updated_at"),

        F.col("run_id"),
        F.col("ingested_at"),
    )
    .withColumn("processed_at", F.current_timestamp())
)

display(cardmarket_prices_df.limit(20))

# COMMAND ----------

(
    cardmarket_prices_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SILVER_CARDMARKET_PRICES_TABLE)
)

print(f"Wrote Cardmarket prices table: {SILVER_CARDMARKET_PRICES_TABLE}")


# COMMAND ----------

# --------------------------------------------------
# Final validation checks
# --------------------------------------------------

print("Silver cards:", spark.table(SILVER_CARDS_TABLE).count())
print("TCGplayer price rows:", spark.table(SILVER_TCGPLAYER_PRICES_TABLE).count())
print("Cardmarket price rows:", spark.table(SILVER_CARDMARKET_PRICES_TABLE).count())
print("Error rows:", spark.table(SILVER_ERRORS_TABLE).count())


# --------------------------------------------------
# Useful coverage checks
# --------------------------------------------------
# These help you quickly verify whether the Silver tables are useful.

print("Price coverage summary:")

display(
    spark.table(SILVER_CARDS_TABLE)
    .select(
        F.count("*").alias("silver_card_rows"),
        F.count("tcgplayer_url").alias("cards_with_tcgplayer_url"),
        F.count("cardmarket_url").alias("cards_with_cardmarket_url"),
        F.count("artist").alias("cards_with_artist"),
        F.count("rarity").alias("cards_with_rarity"),
    )
)

display(
    spark.table(SILVER_TCGPLAYER_PRICES_TABLE)
    .select(
        F.count("*").alias("tcgplayer_price_rows"),
        F.count("price_market").alias("rows_with_market_price"),
        F.count("price_low").alias("rows_with_low_price"),
        F.count("price_mid").alias("rows_with_mid_price"),
        F.count("price_high").alias("rows_with_high_price"),
    )
)

display(
    spark.table(SILVER_CARDMARKET_PRICES_TABLE)
    .select(
        F.count("*").alias("cardmarket_price_rows"),
        F.count("average_sell_price").alias("rows_with_average_sell_price"),
        F.count("low_price").alias("rows_with_low_price"),
        F.count("trend_price").alias("rows_with_trend_price"),
    )
)