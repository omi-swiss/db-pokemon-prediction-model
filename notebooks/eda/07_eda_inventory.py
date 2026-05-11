# Databricks notebook source
# Databricks notebook source
# MAGIC %md
# MAGIC # 09 - EDA Inventory
# MAGIC
# MAGIC Goal:
# MAGIC - Understand the basic inventory of cards, sets, artists, languages, and rarities.
# MAGIC - Separate Pokémon TCG full-universe metadata from JustTCG targeted price data.
# MAGIC - Avoid relying on perfect joins for this notebook.

# COMMAND ----------

# Imports

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# COMMAND ----------

# Load tables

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

# Main target list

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


# This assigns a target Pokémon label based on whether the card name contains one of our target names.
# Important: some cards may contain multiple Pokémon names, like "Mewtwo & Mew".
# This simple version assigns the first match in the list.

pokemon_case_expr = F.coalesce(
    *[
        F.when(F.lower(F.col("card_name")).contains(p), F.lit(p.title()))
        for p in TARGET_POKEMON
    ]
)

justtcg_pokemon_case_expr = F.coalesce(
    *[
        F.when(F.lower(F.col("name")).contains(p), F.lit(p.title()))
        for p in TARGET_POKEMON
    ]
)

# COMMAND ----------

#All unique sets from Pokemon TCG
# Pokémon TCG is the better full-universe source for set metadata.

ptcg_sets = (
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

display(ptcg_sets)

# COMMAND ----------

# Unique sets from JustTCG
# JustTCG is the better source for targeted market-priced set coverage.

jtcg_sets = (
    jtcg_cards
    .groupBy(
        "set_id",
        "set_name"
    )
    .agg(
        F.countDistinct("justtcg_id").alias("record_count"),
        F.sum(F.col("is_likely_sealed").cast("int")).alias("likely_sealed_count"),
        F.countDistinct("rarity").alias("rarity_count")
    )
    .orderBy(F.desc("record_count"))
)

display(jtcg_sets)

# COMMAND ----------

# Cards per set from Pokémon TCG

ptcg_cards_per_set = (
    ptcg_cards
    .groupBy(
        "set_id",
        "set_name",
        "set_series",
        "set_release_date"
    )
    .agg(
        F.countDistinct("card_id").alias("card_count")
    )
    .orderBy(F.desc("card_count"))
)

display(ptcg_cards_per_set)

# COMMAND ----------

# COMMAND ----------

jtcg_cards_per_set = (
    jtcg_cards
    .filter(F.col("is_likely_sealed") == False)
    .groupBy(
        "set_id",
        "set_name"
    )
    .agg(
        F.countDistinct("justtcg_id").alias("card_count"),
        F.countDistinct("query_text").alias("query_count")
    )
    .orderBy(F.desc("card_count"))
)

display(jtcg_cards_per_set)

# COMMAND ----------

# Rarity distribution across full Pokémon TCG universe

display(
    ptcg_cards
    .groupBy("rarity")
    .agg(
        F.countDistinct("card_id").alias("card_count")
    )
    .orderBy(F.desc("card_count"))
)

# COMMAND ----------

# Rarity distribution within each set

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

# JustTCG rarity distribution

display(
    jtcg_cards
    .filter(F.col("is_likely_sealed") == False)
    .groupBy("rarity")
    .agg(
        F.countDistinct("justtcg_id").alias("card_count")
    )
    .orderBy(F.desc("card_count"))
)

# COMMAND ----------

# List of artists

artists = (
    ptcg_cards
    .groupBy("artist")
    .agg(
        F.countDistinct("card_id").alias("card_count"),
        F.countDistinct("set_id").alias("set_count"),
        F.countDistinct("rarity").alias("rarity_count")
    )
    .orderBy(F.desc("card_count"))
)

display(artists)

# COMMAND ----------

# Artists by target Pokémon

ptcg_target_cards = (
    ptcg_cards
    .withColumn("target_pokemon", pokemon_case_expr)
    .filter(F.col("target_pokemon").isNotNull())
)

artists_by_target_pokemon = (
    ptcg_target_cards
    .groupBy("target_pokemon", "artist")
    .agg(
        F.countDistinct("card_id").alias("card_count"),
        F.countDistinct("set_id").alias("set_count"),
        F.countDistinct("rarity").alias("rarity_count")
    )
    .orderBy("target_pokemon", F.desc("card_count"))
)

display(artists_by_target_pokemon)

# COMMAND ----------

# Distinct cards for each target Pokémon from Pokémon TCG

ptcg_target_summary = (
    ptcg_target_cards
    .groupBy("target_pokemon")
    .agg(
        F.countDistinct("card_id").alias("distinct_card_count"),
        F.countDistinct("set_id").alias("set_count"),
        F.countDistinct("rarity").alias("rarity_count"),
        F.countDistinct("artist").alias("artist_count")
    )
    .orderBy(F.desc("distinct_card_count"))
)

display(ptcg_target_summary)

# COMMAND ----------

# Distinct cards for each target Pokémon from JustTCG

jtcg_target_cards = (
    jtcg_cards
    .filter(F.col("is_likely_sealed") == False)
    .withColumn("target_pokemon", justtcg_pokemon_case_expr)
    .filter(F.col("target_pokemon").isNotNull())
)

jtcg_target_summary = (
    jtcg_target_cards
    .groupBy("target_pokemon")
    .agg(
        F.countDistinct("justtcg_id").alias("distinct_card_count"),
        F.countDistinct("set_id").alias("set_count"),
        F.countDistinct("rarity").alias("rarity_count"),
        F.countDistinct("query_text").alias("query_count")
    )
    .orderBy(F.desc("distinct_card_count"))
)

display(jtcg_target_summary)

# COMMAND ----------

# List of cards in each set from Pokémon TCG

# Change SET_NAME_FILTER to inspect one set.
# Leave as None to show all cards.

SET_NAME_FILTER = None
# SET_NAME_FILTER = "Evolving Skies"

ptcg_cards_in_sets = (
    ptcg_cards
    .select(
        "set_id",
        "set_name",
        "set_series",
        "set_release_date",
        "card_id",
        "card_name",
        "card_number",
        "rarity",
        "artist"
    )
)

if SET_NAME_FILTER:
    ptcg_cards_in_sets = ptcg_cards_in_sets.filter(
        F.lower(F.col("set_name")).contains(SET_NAME_FILTER.lower())
    )

display(
    ptcg_cards_in_sets
    .orderBy("set_name", "card_number")
)

# COMMAND ----------

# List of cards in each set from JustTCG

# Change SET_NAME_FILTER to inspect one set.
# Leave as None to show all cards.

SET_NAME_FILTER = None
# SET_NAME_FILTER = "Evolving Skies"

jtcg_cards_in_sets = (
    jtcg_cards
    .filter(F.col("is_likely_sealed") == False)
    .select(
        "set_id",
        "set_name",
        "justtcg_id",
        "name",
        "card_number",
        "rarity",
        "query_text",
        "variant_count"
    )
)

if SET_NAME_FILTER:
    jtcg_cards_in_sets = jtcg_cards_in_sets.filter(
        F.lower(F.col("set_name")).contains(SET_NAME_FILTER.lower())
    )

display(
    jtcg_cards_in_sets
    .orderBy("set_name", "card_number")
)

# COMMAND ----------

# Language inventory from JustTCG

# Current data quality check showed only English, but keep this here for future V2.

display(
    jtcg_variants
    .groupBy("language")
    .agg(
        F.count("*").alias("variant_rows"),
        F.countDistinct("justtcg_id").alias("distinct_cards"),
        F.avg("price").alias("avg_price"),
        F.max("price").alias("max_price")
    )
    .orderBy(F.desc("variant_rows"))
)

# COMMAND ----------

#Condition inventory from JustTCG

display(
    jtcg_variants
    .groupBy("condition")
    .agg(
        F.count("*").alias("variant_rows"),
        F.countDistinct("justtcg_id").alias("distinct_cards"),
        F.avg("price").alias("avg_price"),
        F.max("price").alias("max_price")
    )
    .orderBy(F.desc("variant_rows"))
)

# COMMAND ----------

# Printing inventory from JustTCG

display(
    jtcg_variants
    .groupBy("printing")
    .agg(
        F.count("*").alias("variant_rows"),
        F.countDistinct("justtcg_id").alias("distinct_cards"),
        F.avg("price").alias("avg_price"),
        F.max("price").alias("max_price")
    )
    .orderBy(F.desc("variant_rows"))
)

# COMMAND ----------

# Pokémon TCG price coverage by set

ptcg_tcg_covered = ptcg_tcg_prices.select("card_id").distinct()
ptcg_cm_covered = ptcg_cardmarket_prices.select("card_id").distinct()

ptcg_price_coverage_by_set = (
    ptcg_cards.alias("c")
    .join(ptcg_tcg_covered.alias("t"), on="card_id", how="left")
    .join(ptcg_cm_covered.alias("cm"), on="card_id", how="left")
    .groupBy(
        "c.set_id",
        "c.set_name",
        "c.set_series",
        "c.set_release_date"
    )
    .agg(
        F.countDistinct("c.card_id").alias("total_cards"),
        F.countDistinct("t.card_id").alias("cards_with_tcgplayer"),
        F.countDistinct("cm.card_id").alias("cards_with_cardmarket")
    )
    .withColumn(
        "tcgplayer_coverage_rate",
        F.col("cards_with_tcgplayer") / F.col("total_cards")
    )
    .withColumn(
        "cardmarket_coverage_rate",
        F.col("cards_with_cardmarket") / F.col("total_cards")
    )
    .orderBy(F.desc("total_cards"))
)

display(ptcg_price_coverage_by_set)

# COMMAND ----------

# JustTCG price coverage by set

jtcg_price_covered = jtcg_variants.select("justtcg_id").distinct()

jtcg_price_coverage_by_set = (
    jtcg_cards.alias("c")
    .filter(F.col("c.is_likely_sealed") == False)
    .join(jtcg_price_covered.alias("v"), on="justtcg_id", how="left")
    .groupBy(
        "c.set_id",
        "c.set_name"
    )
    .agg(
        F.countDistinct("c.justtcg_id").alias("total_cards"),
        F.countDistinct("v.justtcg_id").alias("cards_with_justtcg_price")
    )
    .withColumn(
        "justtcg_price_coverage_rate",
        F.col("cards_with_justtcg_price") / F.col("total_cards")
    )
    .orderBy(F.desc("total_cards"))
)

display(jtcg_price_coverage_by_set)

# COMMAND ----------

#Sealed product inventory

sealed_inventory = (
    jtcg_cards
    .filter(F.col("is_likely_sealed") == True)
    .select(
        "justtcg_id",
        "name",
        "set_id",
        "set_name",
        "card_number",
        "rarity",
        "variant_count",
        "query_text"
    )
    .orderBy("set_name", "name")
)

display(sealed_inventory)

# COMMAND ----------

# COMMAND ----------

summary_rows = [
    {
        "metric": "pokemon_tcg_total_cards",
        "value": float(ptcg_cards.select("card_id").distinct().count())
    },
    {
        "metric": "pokemon_tcg_total_sets",
        "value": float(ptcg_cards.select("set_id").distinct().count())
    },
    {
        "metric": "pokemon_tcg_total_artists",
        "value": float(ptcg_cards.select("artist").distinct().count())
    },
    {
        "metric": "pokemon_tcg_total_rarities",
        "value": float(ptcg_cards.select("rarity").distinct().count())
    },
    {
        "metric": "justtcg_total_records",
        "value": float(jtcg_cards.select("justtcg_id").distinct().count())
    },
    {
        "metric": "justtcg_non_sealed_cards",
        "value": float(jtcg_cards.filter(F.col("is_likely_sealed") == False).select("justtcg_id").distinct().count())
    },
    {
        "metric": "justtcg_sealed_products",
        "value": float(jtcg_cards.filter(F.col("is_likely_sealed") == True).select("justtcg_id").distinct().count())
    },
    {
        "metric": "justtcg_languages",
        "value": float(jtcg_variants.select("language").distinct().count())
    },
    {
        "metric": "justtcg_conditions",
        "value": float(jtcg_variants.select("condition").distinct().count())
    },
    {
        "metric": "justtcg_printings",
        "value": float(jtcg_variants.select("printing").distinct().count())
    },
]

inventory_summary_df = spark.createDataFrame(summary_rows)

display(inventory_summary_df)

# COMMAND ----------

