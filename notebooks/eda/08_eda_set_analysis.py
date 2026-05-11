# Databricks notebook source
# Databricks notebook source
# MAGIC %md
# MAGIC # 10 - EDA Set Analysis
# MAGIC
# MAGIC Goal:
# MAGIC - Analyze Pokémon sets using current V1 card-price data.
# MAGIC - Use Pokémon TCG for full set/card metadata.
# MAGIC - Use JustTCG for targeted high-value price data.
# MAGIC - Do not use sealed-product analysis yet because sealed data is currently unreliable.
# MAGIC
# MAGIC Important:
# MAGIC - Set value here means card-value only.
# MAGIC - We will calculate multiple set value definitions to avoid misleading conclusions.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# COMMAND ----------

# Load Tables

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

# Define working card-price tables

# Use only non-sealed JustTCG records for card set analysis.
# Sealed products are currently excluded from V1 set analysis.

jtcg_card_prices = (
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

print("JustTCG non-sealed variant price rows:", jtcg_card_prices.count())

display(jtcg_card_prices.limit(10))

# COMMAND ----------

# Build Pokémon TCG representative price table

# Pokémon TCG TCGplayer has multiple price variants per card:
# normal, holofoil, reverseHolofoil, etc.
#
# For set analysis, create one representative price per card.
# Priority:
# 1. price_market
# 2. price_mid
# 3. price_low
# 4. price_high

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

# Choose the highest representative price per card.
# This avoids multiple variants per card when calculating set value.

w_ptcg_card_price = Window.partitionBy("card_id").orderBy(F.desc("representative_price"))

ptcg_card_representative_prices = (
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

print("Pokémon TCG cards with representative TCGplayer price:", ptcg_card_representative_prices.count())

display(
    ptcg_card_representative_prices
    .orderBy(F.desc("representative_price"))
    .limit(20)
)

# COMMAND ----------

# Build JustTCG representative price table

# JustTCG has many variants per card:
# condition, printing, language.
#
# For set analysis, create one representative price per JustTCG card.
# For V1, choose the max variant price.
# Later, this can be replaced with a better rule like Near Mint English preferred.

w_jtcg_card_price = Window.partitionBy("justtcg_id").orderBy(F.desc("price"))

jtcg_card_representative_prices = (
    jtcg_card_prices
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
        "price",
        "price_change_7d",
        "price_change_30d",
        "price_change_90d",
        "avg_price_30d",
        "min_price_30d",
        "max_price_30d",
        "price_source",
        "currency",
        "price_last_updated_at"
    )
    .withColumnRenamed("price", "representative_price")
)

print("JustTCG cards with representative price:", jtcg_card_representative_prices.count())

display(
    jtcg_card_representative_prices
    .orderBy(F.desc("representative_price"))
    .limit(20)
)

# COMMAND ----------

# List all sets from Pokémon TCG

# Pokémon TCG is the best source for full set inventory.

ptcg_set_inventory = (
    ptcg_cards
    .groupBy(
        "set_id",
        "set_name",
        "set_series",
        "set_release_date",
        "set_printed_total",
        "set_total"
    )
    .agg(
        F.countDistinct("card_id").alias("card_count"),
        F.countDistinct("rarity").alias("rarity_count"),
        F.countDistinct("artist").alias("artist_count")
    )
    .orderBy(F.desc("set_release_date"))
)

display(ptcg_set_inventory)

# COMMAND ----------

# Pokémon TCG set price coverage

ptcg_set_price_coverage = (
    ptcg_cards.alias("c")
    .join(
        ptcg_card_representative_prices
        .select("card_id", "representative_price")
        .alias("p"),
        on="card_id",
        how="left"
    )
    .groupBy(
        "c.set_id",
        "c.set_name",
        "c.set_series",
        "c.set_release_date"
    )
    .agg(
        F.countDistinct("c.card_id").alias("total_cards"),
        F.countDistinct(F.when(F.col("p.representative_price").isNotNull(), F.col("c.card_id"))).alias("priced_cards"),
        F.countDistinct(F.when(F.col("p.representative_price").isNull(), F.col("c.card_id"))).alias("missing_price_cards")
    )
    .withColumn("price_coverage_rate", F.col("priced_cards") / F.col("total_cards"))
    .orderBy(F.desc("price_coverage_rate"), F.desc("total_cards"))
)

display(ptcg_set_price_coverage)

# COMMAND ----------

# JustTCG set price coverage

jtcg_set_price_coverage = (
    jtcg_cards
    .filter(F.col("is_likely_sealed") == False)
    .alias("c")
    .join(
        jtcg_card_representative_prices
        .select("justtcg_id", "representative_price")
        .alias("p"),
        on="justtcg_id",
        how="left"
    )
    .groupBy(
        "c.set_id",
        "c.set_name"
    )
    .agg(
        F.countDistinct("c.justtcg_id").alias("total_cards"),
        F.countDistinct(F.when(F.col("p.representative_price").isNotNull(), F.col("c.justtcg_id"))).alias("priced_cards"),
        F.countDistinct(F.when(F.col("p.representative_price").isNull(), F.col("c.justtcg_id"))).alias("missing_price_cards")
    )
    .withColumn("price_coverage_rate", F.col("priced_cards") / F.col("total_cards"))
    .orderBy(F.desc("priced_cards"))
)

display(jtcg_set_price_coverage)

# COMMAND ----------

# Pokémon TCG set value using representative prices

# This calculates set value using one representative TCGplayer price per card.
# This is useful for full-universe set analysis.

ptcg_set_value = (
    ptcg_cards.alias("c")
    .join(
        ptcg_card_representative_prices
        .select("card_id", "representative_price")
        .alias("p"),
        on="card_id",
        how="left"
    )
    .groupBy(
        "c.set_id",
        "c.set_name",
        "c.set_series",
        "c.set_release_date"
    )
    .agg(
        F.countDistinct("c.card_id").alias("total_cards"),
        F.countDistinct(F.when(F.col("p.representative_price").isNotNull(), F.col("c.card_id"))).alias("priced_cards"),
        F.sum("p.representative_price").alias("total_representative_card_value"),
        F.avg("p.representative_price").alias("avg_representative_card_price"),
        F.expr("percentile_approx(representative_price, 0.5)").alias("median_representative_card_price"),
        F.max("p.representative_price").alias("max_representative_card_price"),
        F.stddev("p.representative_price").alias("stddev_representative_card_price")
    )
    .withColumn("missing_price_cards", F.col("total_cards") - F.col("priced_cards"))
    .withColumn("price_coverage_rate", F.col("priced_cards") / F.col("total_cards"))
    .withColumn(
        "has_missing_prices",
        F.col("missing_price_cards") > 0
    )
    .orderBy(F.desc("total_representative_card_value"))
)

display(ptcg_set_value)

# COMMAND ----------

# JustTCG set value using representative prices

# This calculates set value using one representative JustTCG price per card.
# This is targeted, not full-universe, because JustTCG data was pulled for selected Pokémon.

jtcg_set_value = (
    jtcg_card_representative_prices
    .groupBy(
        "set_id",
        "set_name"
    )
    .agg(
        F.countDistinct("justtcg_id").alias("priced_cards"),
        F.sum("representative_price").alias("total_representative_card_value"),
        F.avg("representative_price").alias("avg_representative_card_price"),
        F.expr("percentile_approx(representative_price, 0.5)").alias("median_representative_card_price"),
        F.max("representative_price").alias("max_representative_card_price"),
        F.stddev("representative_price").alias("stddev_representative_card_price")
    )
    .orderBy(F.desc("total_representative_card_value"))
)

display(jtcg_set_value)

# COMMAND ----------

# Pokémon TCG total variant value by set

# This sums all Pokémon TCG TCGplayer price variants by set.
# This is not the same as set value because it counts multiple variants per card.

ptcg_variant_value_by_set = (
    ptcg_tcg_prices_clean
    .groupBy(
        "set_id",
        "set_name"
    )
    .agg(
        F.countDistinct("card_id").alias("distinct_priced_cards"),
        F.count("*").alias("price_variant_rows"),
        F.sum("representative_price").alias("total_variant_value"),
        F.avg("representative_price").alias("avg_variant_price"),
        F.max("representative_price").alias("max_variant_price")
    )
    .orderBy(F.desc("total_variant_value"))
)

display(ptcg_variant_value_by_set)

# COMMAND ----------

# JustTCG total variant value by set

# This sums all JustTCG variant prices by set.
# This counts conditions, printings, and languages separately.

jtcg_variant_value_by_set = (
    jtcg_card_prices
    .groupBy(
        "set_id",
        "set_name"
    )
    .agg(
        F.countDistinct("justtcg_id").alias("distinct_priced_cards"),
        F.countDistinct("variant_id").alias("variant_count"),
        F.sum("price").alias("total_variant_value"),
        F.avg("price").alias("avg_variant_price"),
        F.max("price").alias("max_variant_price")
    )
    .orderBy(F.desc("total_variant_value"))
)

display(jtcg_variant_value_by_set)

# COMMAND ----------

# Rarity distribution by set from Pokémon TCG

ptcg_rarity_by_set = (
    ptcg_cards
    .groupBy(
        "set_id",
        "set_name",
        "set_series",
        "rarity"
    )
    .agg(
        F.countDistinct("card_id").alias("card_count")
    )
    .orderBy("set_name", F.desc("card_count"))
)

display(ptcg_rarity_by_set)

# COMMAND ----------

# Set value by rarity from Pokémon TCG

ptcg_set_value_by_rarity = (
    ptcg_cards.alias("c")
    .join(
        ptcg_card_representative_prices
        .select("card_id", "representative_price")
        .alias("p"),
        on="card_id",
        how="left"
    )
    .groupBy(
        "c.set_id",
        "c.set_name",
        "c.set_series",
        "c.rarity"
    )
    .agg(
        F.countDistinct("c.card_id").alias("total_cards"),
        F.countDistinct(F.when(F.col("p.representative_price").isNotNull(), F.col("c.card_id"))).alias("priced_cards"),
        F.sum("p.representative_price").alias("total_representative_card_value"),
        F.avg("p.representative_price").alias("avg_representative_card_price"),
        F.expr("percentile_approx(representative_price, 0.5)").alias("median_representative_card_price"),
        F.max("p.representative_price").alias("max_representative_card_price")
    )
    .withColumn("missing_price_cards", F.col("total_cards") - F.col("priced_cards"))
    .withColumn("price_coverage_rate", F.col("priced_cards") / F.col("total_cards"))
    .orderBy(F.desc("total_representative_card_value"))
)

display(ptcg_set_value_by_rarity)

# COMMAND ----------

# Set value by rarity from JustTCG

jtcg_set_value_by_rarity = (
    jtcg_card_representative_prices
    .groupBy(
        "set_id",
        "set_name",
        "rarity"
    )
    .agg(
        F.countDistinct("justtcg_id").alias("priced_cards"),
        F.sum("representative_price").alias("total_representative_card_value"),
        F.avg("representative_price").alias("avg_representative_card_price"),
        F.expr("percentile_approx(representative_price, 0.5)").alias("median_representative_card_price"),
        F.max("representative_price").alias("max_representative_card_price")
    )
    .orderBy(F.desc("total_representative_card_value"))
)

display(jtcg_set_value_by_rarity)

# COMMAND ----------

# Most expensive Pokémon TCG cards in each set

w_ptcg_set_rank = Window.partitionBy("set_id").orderBy(F.desc("representative_price"))

ptcg_top_cards_by_set = (
    ptcg_card_representative_prices
    .withColumn("rank_in_set", F.row_number().over(w_ptcg_set_rank))
    .filter(F.col("rank_in_set") <= 5)
    .select(
        "set_id",
        "set_name",
        "rank_in_set",
        "card_id",
        "card_name",
        "price_variant",
        "representative_price",
        "price_market",
        "price_mid",
        "price_low",
        "price_high"
    )
    .orderBy("set_name", "rank_in_set")
)

display(ptcg_top_cards_by_set)

# COMMAND ----------

# Most expensive JustTCG cards in each set

w_jtcg_set_rank = Window.partitionBy("set_id").orderBy(F.desc("representative_price"))

jtcg_top_cards_by_set = (
    jtcg_card_representative_prices
    .withColumn("rank_in_set", F.row_number().over(w_jtcg_set_rank))
    .filter(F.col("rank_in_set") <= 5)
    .select(
        "set_id",
        "set_name",
        "rank_in_set",
        "justtcg_id",
        "name",
        "card_number",
        "rarity",
        "condition",
        "printing",
        "language",
        "representative_price"
    )
    .orderBy("set_name", "rank_in_set")
)

display(jtcg_top_cards_by_set)

# COMMAND ----------

# Pokémon TCG set concentration

# Concentration tells us whether a set's value is dominated by a small number of cards.

w_ptcg_set_price_rank = Window.partitionBy("set_id").orderBy(F.desc("representative_price"))

ptcg_ranked_cards_for_concentration = (
    ptcg_card_representative_prices
    .withColumn("rank_in_set", F.row_number().over(w_ptcg_set_price_rank))
)

ptcg_set_totals = (
    ptcg_ranked_cards_for_concentration
    .groupBy("set_id", "set_name")
    .agg(
        F.sum("representative_price").alias("set_total_value")
    )
)

ptcg_top_value_sums = (
    ptcg_ranked_cards_for_concentration
    .groupBy("set_id", "set_name")
    .agg(
        F.sum(F.when(F.col("rank_in_set") <= 1, F.col("representative_price")).otherwise(0)).alias("top_1_value"),
        F.sum(F.when(F.col("rank_in_set") <= 5, F.col("representative_price")).otherwise(0)).alias("top_5_value"),
        F.sum(F.when(F.col("rank_in_set") <= 10, F.col("representative_price")).otherwise(0)).alias("top_10_value")
    )
)

ptcg_set_concentration = (
    ptcg_set_totals.alias("t")
    .join(ptcg_top_value_sums.alias("v"), on=["set_id", "set_name"], how="inner")
    .withColumn("top_1_share", F.col("top_1_value") / F.col("set_total_value"))
    .withColumn("top_5_share", F.col("top_5_value") / F.col("set_total_value"))
    .withColumn("top_10_share", F.col("top_10_value") / F.col("set_total_value"))
    .orderBy(F.desc("top_5_share"))
)

display(ptcg_set_concentration)

# COMMAND ----------

# JustTCG set concentration

w_jtcg_set_price_rank = Window.partitionBy("set_id").orderBy(F.desc("representative_price"))

jtcg_ranked_cards_for_concentration = (
    jtcg_card_representative_prices
    .withColumn("rank_in_set", F.row_number().over(w_jtcg_set_price_rank))
)

jtcg_set_totals = (
    jtcg_ranked_cards_for_concentration
    .groupBy("set_id", "set_name")
    .agg(
        F.sum("representative_price").alias("set_total_value")
    )
)

jtcg_top_value_sums = (
    jtcg_ranked_cards_for_concentration
    .groupBy("set_id", "set_name")
    .agg(
        F.sum(F.when(F.col("rank_in_set") <= 1, F.col("representative_price")).otherwise(0)).alias("top_1_value"),
        F.sum(F.when(F.col("rank_in_set") <= 5, F.col("representative_price")).otherwise(0)).alias("top_5_value"),
        F.sum(F.when(F.col("rank_in_set") <= 10, F.col("representative_price")).otherwise(0)).alias("top_10_value")
    )
)

jtcg_set_concentration = (
    jtcg_set_totals.alias("t")
    .join(jtcg_top_value_sums.alias("v"), on=["set_id", "set_name"], how="inner")
    .withColumn("top_1_share", F.col("top_1_value") / F.col("set_total_value"))
    .withColumn("top_5_share", F.col("top_5_value") / F.col("set_total_value"))
    .withColumn("top_10_share", F.col("top_10_value") / F.col("set_total_value"))
    .orderBy(F.desc("top_5_share"))
)

display(jtcg_set_concentration)

# COMMAND ----------

# JustTCG set movement / volatility

# JustTCG has price change and volatility columns.
# This shows which sets have the strongest recent movement.

jtcg_set_movement = (
    jtcg_card_representative_prices
    .groupBy("set_id", "set_name")
    .agg(
        F.countDistinct("justtcg_id").alias("priced_cards"),
        F.avg("price_change_7d").alias("avg_price_change_7d"),
        F.avg("price_change_30d").alias("avg_price_change_30d"),
        F.avg("price_change_90d").alias("avg_price_change_90d"),
        F.avg("avg_price_30d").alias("avg_30d_price"),
        F.avg("max_price_30d").alias("avg_max_30d_price"),
        F.avg("min_price_30d").alias("avg_min_30d_price")
    )
    .orderBy(F.desc("avg_price_change_90d"))
)

display(jtcg_set_movement)

# COMMAND ----------

# Sets with high value but weak coverage

# These sets may look valuable but have incomplete price coverage.
# Useful for deciding where more ingestion may be needed.

ptcg_high_value_low_coverage = (
    ptcg_set_value
    .filter(F.col("total_representative_card_value").isNotNull())
    .filter(F.col("price_coverage_rate") < 0.80)
    .orderBy(F.desc("total_representative_card_value"))
)

display(ptcg_high_value_low_coverage)

# COMMAND ----------

# Compare Pokémon TCG vs JustTCG set values by set name

# This is a loose comparison by normalized set name.
# It is not perfect, but useful for spotting overlapping sets.

def normalize_set_name(col):
    return F.lower(
        F.trim(
            F.regexp_replace(
                F.regexp_replace(col, r"[^a-zA-Z0-9]+", " "),
                r"\s+",
                " "
            )
        )
    )

ptcg_set_value_norm = (
    ptcg_set_value
    .withColumn("norm_set_name", normalize_set_name(F.col("set_name")))
)

jtcg_set_value_norm = (
    jtcg_set_value
    .withColumn("norm_set_name", normalize_set_name(F.col("set_name")))
)

set_value_comparison = (
    jtcg_set_value_norm.alias("j")
    .join(
        ptcg_set_value_norm.alias("p"),
        on="norm_set_name",
        how="left"
    )
    .select(
        F.col("j.set_id").alias("justtcg_set_id"),
        F.col("j.set_name").alias("justtcg_set_name"),
        F.col("j.priced_cards").alias("justtcg_priced_cards"),
        F.col("j.total_representative_card_value").alias("justtcg_total_representative_card_value"),
        F.col("j.max_representative_card_price").alias("justtcg_max_card_price"),

        F.col("p.set_id").alias("pokemontcg_set_id"),
        F.col("p.set_name").alias("pokemontcg_set_name"),
        F.col("p.total_cards").alias("pokemontcg_total_cards"),
        F.col("p.priced_cards").alias("pokemontcg_priced_cards"),
        F.col("p.price_coverage_rate").alias("pokemontcg_price_coverage_rate"),
        F.col("p.total_representative_card_value").alias("pokemontcg_total_representative_card_value"),
        F.col("p.max_representative_card_price").alias("pokemontcg_max_card_price")
    )
    .orderBy(F.desc("justtcg_total_representative_card_value"))
)

display(set_value_comparison)