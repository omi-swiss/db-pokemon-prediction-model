# Databricks notebook source
from pyspark.sql import functions as F
from pyspark.sql.window import Window

POKEMONTCG_CARDS_TABLE = "workspace.pokemon_market.silver_pokemontcg_cards"
POKEMONTCG_TCGPLAYER_PRICES_TABLE = "workspace.pokemon_market.silver_pokemontcg_tcgplayer_prices"
POKEMONTCG_CARDMARKET_PRICES_TABLE = "workspace.pokemon_market.silver_pokemontcg_cardmarket_prices"

JUSTTCG_CARDS_TABLE = "workspace.pokemon_market.silver_justtcg_cards"
JUSTTCG_VARIANTS_TABLE = "workspace.pokemon_market.silver_justtcg_variants_prices"

CANDIDATE_MAP_TABLE = "workspace.pokemon_market.eda_card_source_map_candidates"

GOLD_TABLE = "workspace.pokemon_market.gold_card_market_features_v1"

# COMMAND ----------

ptcg_cards = spark.table(POKEMONTCG_CARDS_TABLE)
ptcg_tcg_prices = spark.table(POKEMONTCG_TCGPLAYER_PRICES_TABLE)
ptcg_cardmarket_prices = spark.table(POKEMONTCG_CARDMARKET_PRICES_TABLE)

jtcg_cards = spark.table(JUSTTCG_CARDS_TABLE)
jtcg_variants = spark.table(JUSTTCG_VARIANTS_TABLE)

print("Pokémon TCG cards:", ptcg_cards.count())
print("Pokémon TCG TCGplayer price rows:", ptcg_tcg_prices.count())
print("Pokémon TCG Cardmarket price rows:", ptcg_cardmarket_prices.count())
print("JustTCG cards:", jtcg_cards.count())
print("JustTCG variants:", jtcg_variants.count())

# COMMAND ----------

source_map_exists = False

try:
    source_map = spark.table(CANDIDATE_MAP_TABLE)
    source_map_exists = True
    print("Loaded source map:", source_map.count())
except Exception as e:
    print("No source map table found. JustTCG features will not be joined yet.")
    source_map = None

# COMMAND ----------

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

target_expr = F.coalesce(
    *[
        F.when(F.lower(F.col("card_name")).contains(p), F.lit(p.title()))
        for p in TARGET_POKEMON
    ]
)

is_eeveelution_expr = (
    F.lower(F.col("card_name")).contains("umbreon") |
    F.lower(F.col("card_name")).contains("espeon") |
    F.lower(F.col("card_name")).contains("vaporeon") |
    F.lower(F.col("card_name")).contains("jolteon") |
    F.lower(F.col("card_name")).contains("flareon") |
    F.lower(F.col("card_name")).contains("leafeon") |
    F.lower(F.col("card_name")).contains("glaceon") |
    F.lower(F.col("card_name")).contains("sylveon")
)

is_legendary_expr = (
    F.lower(F.col("card_name")).contains("rayquaza") |
    F.lower(F.col("card_name")).contains("lugia") |
    F.lower(F.col("card_name")).contains("giratina") |
    F.lower(F.col("card_name")).contains("groudon") |
    F.lower(F.col("card_name")).contains("kyogre") |
    F.lower(F.col("card_name")).contains("dialga") |
    F.lower(F.col("card_name")).contains("palkia") |
    F.lower(F.col("card_name")).contains("mewtwo") |
    F.lower(F.col("card_name")).contains("mew")
)

# COMMAND ----------

base_cards = (
    ptcg_cards
    .select(
        "card_id",
        "card_name",
        "card_number",
        "set_id",
        "set_name",
        "set_series",
        "set_release_date",
        "set_printed_total",
        "set_total",
        "rarity",
        "artist",
        "image_small_url",
        "image_large_url",
        "tcgplayer_url",
        "cardmarket_url",
        "source_system",
        "source_record_id",
        "ingested_at"
    )
    .withColumn("target_pokemon", target_expr)
    .withColumn("is_target_pokemon", F.col("target_pokemon").isNotNull())
    .withColumn("is_charizard", F.lower(F.col("card_name")).contains("charizard"))
    .withColumn("is_pikachu", F.lower(F.col("card_name")).contains("pikachu"))
    .withColumn("is_eeveelution", is_eeveelution_expr)
    .withColumn("is_legendary", is_legendary_expr)
    .withColumn("card_age_days", F.datediff(F.current_date(), F.col("set_release_date")))
    .withColumn("card_age_years", F.col("card_age_days") / F.lit(365.25))
    .withColumn(
        "set_age_bucket",
        F.when(F.col("card_age_years") >= 20, F.lit("vintage"))
         .when(F.col("card_age_years") >= 10, F.lit("older_modern"))
         .when(F.col("card_age_years") >= 5, F.lit("modern"))
         .when(F.col("card_age_years") >= 2, F.lit("recent"))
         .otherwise(F.lit("new"))
    )
)

print("Base card rows:", base_cards.count())

display(base_cards.limit(20))

# COMMAND ----------

tcg_prices_clean = (
    ptcg_tcg_prices
    .withColumn(
        "tcgplayer_representative_price",
        F.coalesce(
            F.col("price_market"),
            F.col("price_mid"),
            F.col("price_low"),
            F.col("price_high")
        )
    )
    .filter(F.col("tcgplayer_representative_price").isNotNull())
)

tcgplayer_card_features = (
    tcg_prices_clean
    .groupBy("card_id")
    .agg(
        F.count("*").alias("tcgplayer_price_variant_count"),
        F.countDistinct("price_variant").alias("tcgplayer_distinct_price_variants"),

        F.max("tcgplayer_representative_price").alias("tcgplayer_max_representative_price"),
        F.avg("tcgplayer_representative_price").alias("tcgplayer_avg_representative_price"),
        F.expr("percentile_approx(tcgplayer_representative_price, 0.5)").alias("tcgplayer_median_representative_price"),

        F.max("price_market").alias("tcgplayer_market_price"),
        F.max("price_low").alias("tcgplayer_low_price"),
        F.max("price_mid").alias("tcgplayer_mid_price"),
        F.max("price_high").alias("tcgplayer_high_price"),
        F.max("price_direct_low").alias("tcgplayer_direct_low_price"),

        F.max("price_updated_at").alias("tcgplayer_latest_price_updated_at")
    )
    .withColumn(
        "tcgplayer_spread_high_low",
        F.col("tcgplayer_high_price") - F.col("tcgplayer_low_price")
    )
    .withColumn(
        "tcgplayer_spread_pct_high_low",
        F.when(
            F.col("tcgplayer_market_price") > 0,
            F.col("tcgplayer_spread_high_low") / F.col("tcgplayer_market_price")
        )
    )
    .withColumn(
        "tcgplayer_market_vs_mid_ratio",
        F.when(
            F.col("tcgplayer_mid_price") > 0,
            F.col("tcgplayer_market_price") / F.col("tcgplayer_mid_price")
        )
    )
    .withColumn("has_tcgplayer_price", F.lit(True))
)

print("TCGplayer card feature rows:", tcgplayer_card_features.count())

display(tcgplayer_card_features.limit(20))

# COMMAND ----------

cardmarket_features = (
    ptcg_cardmarket_prices
    .groupBy("card_id")
    .agg(
        F.max("average_sell_price").alias("cardmarket_average_sell_price"),
        F.max("low_price").alias("cardmarket_low_price"),
        F.max("trend_price").alias("cardmarket_trend_price"),
        F.max("reverse_holo_sell").alias("cardmarket_reverse_holo_sell"),
        F.max("reverse_holo_low").alias("cardmarket_reverse_holo_low"),
        F.max("reverse_holo_trend").alias("cardmarket_reverse_holo_trend"),
        F.max("avg_1d").alias("cardmarket_avg_1d"),
        F.max("avg_7d").alias("cardmarket_avg_7d"),
        F.max("avg_30d").alias("cardmarket_avg_30d"),
        F.max("cardmarket_updated_at").alias("cardmarket_latest_price_updated_at")
    )
    .withColumn(
        "cardmarket_trend_vs_avg30_ratio",
        F.when(
            F.col("cardmarket_avg_30d") > 0,
            F.col("cardmarket_trend_price") / F.col("cardmarket_avg_30d")
        )
    )
    .withColumn(
        "cardmarket_low_to_trend_spread",
        F.col("cardmarket_trend_price") - F.col("cardmarket_low_price")
    )
    .withColumn("has_cardmarket_price", F.lit(True))
)

print("Cardmarket feature rows:", cardmarket_features.count())

display(cardmarket_features.limit(20))

# COMMAND ----------

jtcg_non_sealed_variants = (
    jtcg_variants.alias("v")
    .join(
        jtcg_cards.select("justtcg_id", "is_likely_sealed").alias("c"),
        on="justtcg_id",
        how="left"
    )
    .filter(F.col("c.is_likely_sealed") == False)
    .filter(F.col("v.price").isNotNull())
)

jtcg_card_price_features = (
    jtcg_non_sealed_variants
    .groupBy("justtcg_id")
    .agg(
        F.countDistinct("variant_id").alias("justtcg_variant_count"),
        F.countDistinct("condition").alias("justtcg_condition_count"),
        F.countDistinct("printing").alias("justtcg_printing_count"),
        F.countDistinct("language").alias("justtcg_language_count"),

        F.max("price").alias("justtcg_max_variant_price"),
        F.avg("price").alias("justtcg_avg_variant_price"),
        F.expr("percentile_approx(price, 0.5)").alias("justtcg_median_variant_price"),
        F.min("price").alias("justtcg_min_variant_price"),

        F.max("price_change_7d").alias("justtcg_max_price_change_7d"),
        F.max("price_change_30d").alias("justtcg_max_price_change_30d"),
        F.max("price_change_90d").alias("justtcg_max_price_change_90d"),

        F.avg("price_change_7d").alias("justtcg_avg_price_change_7d"),
        F.avg("price_change_30d").alias("justtcg_avg_price_change_30d"),
        F.avg("price_change_90d").alias("justtcg_avg_price_change_90d"),

        F.avg("cov_price_30d").alias("justtcg_avg_cov_price_30d"),
        F.avg("cov_price_90d").alias("justtcg_avg_cov_price_90d"),
        F.avg("stddev_pop_price_30d").alias("justtcg_avg_stddev_pop_price_30d"),
        F.avg("stddev_pop_price_90d").alias("justtcg_avg_stddev_pop_price_90d"),

        F.avg("trend_slope_30d").alias("justtcg_avg_trend_slope_30d"),
        F.avg("trend_slope_90d").alias("justtcg_avg_trend_slope_90d"),

        F.min("min_price_1y").alias("justtcg_min_price_1y"),
        F.max("max_price_1y").alias("justtcg_max_price_1y"),
        F.min("min_price_all_time").alias("justtcg_min_price_all_time"),
        F.max("max_price_all_time").alias("justtcg_max_price_all_time"),

        F.max("price_last_updated_at").alias("justtcg_latest_price_updated_at")
    )
    .withColumn(
        "justtcg_price_to_1y_low",
        F.when(
            F.col("justtcg_min_price_1y") > 0,
            F.col("justtcg_max_variant_price") / F.col("justtcg_min_price_1y")
        )
    )
    .withColumn(
        "justtcg_price_to_1y_high",
        F.when(
            F.col("justtcg_max_price_1y") > 0,
            F.col("justtcg_max_variant_price") / F.col("justtcg_max_price_1y")
        )
    )
    .withColumn(
        "justtcg_upside_to_1y_high",
        F.when(
            F.col("justtcg_max_variant_price") > 0,
            F.col("justtcg_max_price_1y") / F.col("justtcg_max_variant_price")
        )
    )
    .withColumn(
        "justtcg_momentum_score",
        F.coalesce(F.col("justtcg_avg_price_change_7d"), F.lit(0)) * F.lit(0.2)
        + F.coalesce(F.col("justtcg_avg_price_change_30d"), F.lit(0)) * F.lit(0.4)
        + F.coalesce(F.col("justtcg_avg_price_change_90d"), F.lit(0)) * F.lit(0.4)
    )
    .withColumn(
        "justtcg_volatility_score",
        F.coalesce(F.col("justtcg_avg_cov_price_30d"), F.lit(0)) * F.lit(0.4)
        + F.coalesce(F.col("justtcg_avg_cov_price_90d"), F.lit(0)) * F.lit(0.6)
    )
    .withColumn("has_justtcg_price", F.lit(True))
)

print("JustTCG card price feature rows:", jtcg_card_price_features.count())

display(jtcg_card_price_features.limit(20))

# COMMAND ----------

if source_map_exists:
    source_map_clean = (
        source_map
        .filter(F.col("pokemontcg_card_id").isNotNull())
        .select(
            F.col("pokemontcg_card_id").alias("card_id"),
            "justtcg_id",
            "match_method",
            "match_score",
            "match_confidence",
            "set_name_distance",
            "rarity_distance",
            "review_status"
        )
    )

    w_source_map = Window.partitionBy("card_id").orderBy(
        F.desc("match_score"),
        F.asc("set_name_distance"),
        F.asc("rarity_distance")
    )

    source_map_best = (
        source_map_clean
        .withColumn("rn", F.row_number().over(w_source_map))
        .filter(F.col("rn") == 1)
        .drop("rn")
        .withColumn("has_justtcg_match", F.lit(True))
        .withColumn(
            "has_high_confidence_justtcg_match",
            F.col("match_confidence") == "high"
        )
    )

    print("Best source map rows:", source_map_best.count())
    display(source_map_best.limit(20))

else:
    source_map_best = None

# COMMAND ----------

set_features = (
    ptcg_cards
    .groupBy("set_id")
    .agg(
        F.countDistinct("card_id").alias("set_card_count"),
        F.countDistinct("rarity").alias("set_rarity_count"),
        F.countDistinct("artist").alias("set_artist_count"),
        F.min("set_release_date").alias("set_release_date_check")
    )
)

display(set_features.limit(20))

# COMMAND ----------

rarity_price_features = (
    base_cards.alias("c")
    .join(
        tcgplayer_card_features
        .select("card_id", "tcgplayer_max_representative_price")
        .alias("p"),
        on="card_id",
        how="left"
    )
    .groupBy("rarity")
    .agg(
        F.countDistinct("card_id").alias("rarity_card_count"),
        F.avg("tcgplayer_max_representative_price").alias("rarity_avg_tcgplayer_price"),
        F.expr("percentile_approx(tcgplayer_max_representative_price, 0.5)").alias("rarity_median_tcgplayer_price"),
        F.max("tcgplayer_max_representative_price").alias("rarity_max_tcgplayer_price")
    )
)

display(rarity_price_features.limit(20))

# COMMAND ----------

set_price_features = (
    base_cards.alias("c")
    .join(
        tcgplayer_card_features
        .select("card_id", "tcgplayer_max_representative_price")
        .alias("p"),
        on="card_id",
        how="left"
    )
    .groupBy("set_id")
    .agg(
        F.countDistinct("c.card_id").alias("set_total_cards"),
        F.countDistinct(F.when(F.col("p.tcgplayer_max_representative_price").isNotNull(), F.col("c.card_id"))).alias("set_priced_cards"),
        F.avg("p.tcgplayer_max_representative_price").alias("set_avg_tcgplayer_price"),
        F.expr("percentile_approx(tcgplayer_max_representative_price, 0.5)").alias("set_median_tcgplayer_price"),
        F.max("p.tcgplayer_max_representative_price").alias("set_max_tcgplayer_price"),
        F.sum("p.tcgplayer_max_representative_price").alias("set_total_tcgplayer_value")
    )
    .withColumn(
        "set_tcgplayer_price_coverage_rate",
        F.col("set_priced_cards") / F.col("set_total_cards")
    )
)

display(set_price_features.limit(20))

# COMMAND ----------

artist_price_features = (
    base_cards.alias("c")
    .join(
        tcgplayer_card_features
        .select("card_id", "tcgplayer_max_representative_price")
        .alias("p"),
        on="card_id",
        how="left"
    )
    .groupBy("artist")
    .agg(
        F.countDistinct("card_id").alias("artist_card_count"),
        F.countDistinct("set_id").alias("artist_set_count"),
        F.countDistinct("rarity").alias("artist_rarity_count"),
        F.countDistinct(F.when(F.col("p.tcgplayer_max_representative_price").isNotNull(), F.col("card_id"))).alias("artist_priced_card_count"),
        F.avg("p.tcgplayer_max_representative_price").alias("artist_avg_tcgplayer_price"),
        F.expr("percentile_approx(tcgplayer_max_representative_price, 0.5)").alias("artist_median_tcgplayer_price"),
        F.max("p.tcgplayer_max_representative_price").alias("artist_max_tcgplayer_price")
    )
)

display(artist_price_features.limit(20))

# COMMAND ----------

gold_df = (
    base_cards.alias("c")
    .join(tcgplayer_card_features.alias("t"), on="card_id", how="left")
    .join(cardmarket_features.alias("cm"), on="card_id", how="left")
    .join(set_features.alias("sf"), on="set_id", how="left")
    .join(set_price_features.alias("sp"), on="set_id", how="left")
    .join(rarity_price_features.alias("rp"), on="rarity", how="left")
    .join(artist_price_features.alias("ap"), on="artist", how="left")
)

# Only join JustTCG if the source map exists and was loaded successfully.
if source_map_best is not None:
    gold_df = (
        gold_df
        .join(source_map_best.alias("sm"), on="card_id", how="left")
        .join(jtcg_card_price_features.alias("j"), on="justtcg_id", how="left")
    )
else:
    gold_df = (
        gold_df
        .withColumn("justtcg_id", F.lit(None).cast("string"))
        .withColumn("match_method", F.lit(None).cast("string"))
        .withColumn("match_score", F.lit(None).cast("double"))
        .withColumn("match_confidence", F.lit(None).cast("string"))
        .withColumn("set_name_distance", F.lit(None).cast("double"))
        .withColumn("rarity_distance", F.lit(None).cast("double"))
        .withColumn("review_status", F.lit(None).cast("string"))

        .withColumn("has_justtcg_match", F.lit(False))
        .withColumn("has_high_confidence_justtcg_match", F.lit(False))
        .withColumn("has_justtcg_price", F.lit(False))

        .withColumn("justtcg_variant_count", F.lit(None).cast("long"))
        .withColumn("justtcg_condition_count", F.lit(None).cast("long"))
        .withColumn("justtcg_printing_count", F.lit(None).cast("long"))
        .withColumn("justtcg_language_count", F.lit(None).cast("long"))

        .withColumn("justtcg_max_variant_price", F.lit(None).cast("double"))
        .withColumn("justtcg_avg_variant_price", F.lit(None).cast("double"))
        .withColumn("justtcg_median_variant_price", F.lit(None).cast("double"))
        .withColumn("justtcg_min_variant_price", F.lit(None).cast("double"))

        .withColumn("justtcg_max_price_change_7d", F.lit(None).cast("double"))
        .withColumn("justtcg_max_price_change_30d", F.lit(None).cast("double"))
        .withColumn("justtcg_max_price_change_90d", F.lit(None).cast("double"))

        .withColumn("justtcg_avg_price_change_7d", F.lit(None).cast("double"))
        .withColumn("justtcg_avg_price_change_30d", F.lit(None).cast("double"))
        .withColumn("justtcg_avg_price_change_90d", F.lit(None).cast("double"))

        .withColumn("justtcg_avg_cov_price_30d", F.lit(None).cast("double"))
        .withColumn("justtcg_avg_cov_price_90d", F.lit(None).cast("double"))
        .withColumn("justtcg_avg_stddev_pop_price_30d", F.lit(None).cast("double"))
        .withColumn("justtcg_avg_stddev_pop_price_90d", F.lit(None).cast("double"))

        .withColumn("justtcg_avg_trend_slope_30d", F.lit(None).cast("double"))
        .withColumn("justtcg_avg_trend_slope_90d", F.lit(None).cast("double"))

        .withColumn("justtcg_min_price_1y", F.lit(None).cast("double"))
        .withColumn("justtcg_max_price_1y", F.lit(None).cast("double"))
        .withColumn("justtcg_min_price_all_time", F.lit(None).cast("double"))
        .withColumn("justtcg_max_price_all_time", F.lit(None).cast("double"))

        .withColumn("justtcg_price_to_1y_low", F.lit(None).cast("double"))
        .withColumn("justtcg_price_to_1y_high", F.lit(None).cast("double"))
        .withColumn("justtcg_upside_to_1y_high", F.lit(None).cast("double"))
        .withColumn("justtcg_momentum_score", F.lit(None).cast("double"))
        .withColumn("justtcg_volatility_score", F.lit(None).cast("double"))

        .withColumn("justtcg_latest_price_updated_at", F.lit(None).cast("timestamp"))
    )

gold_df = (
    gold_df
    .withColumn("has_tcgplayer_price", F.coalesce(F.col("has_tcgplayer_price"), F.lit(False)))
    .withColumn("has_cardmarket_price", F.coalesce(F.col("has_cardmarket_price"), F.lit(False)))
    .withColumn("has_justtcg_match", F.coalesce(F.col("has_justtcg_match"), F.lit(False)))
    .withColumn("has_high_confidence_justtcg_match", F.coalesce(F.col("has_high_confidence_justtcg_match"), F.lit(False)))
    .withColumn("has_justtcg_price", F.coalesce(F.col("has_justtcg_price"), F.lit(False)))
    .withColumn("has_artist", F.col("artist").isNotNull())
    .withColumn("has_rarity", F.col("rarity").isNotNull())
    .withColumn("has_set_metadata", F.col("set_id").isNotNull() & F.col("set_name").isNotNull())
)

print("Gold rows before derived features:", gold_df.count())

display(gold_df.limit(20))

# COMMAND ----------

gold_df = (
    gold_df
    .withColumn(
        "justtcg_vs_tcgplayer_abs_diff",
        F.col("justtcg_max_variant_price") - F.col("tcgplayer_max_representative_price")
    )
    .withColumn(
        "justtcg_vs_tcgplayer_pct_diff",
        F.when(
            F.col("tcgplayer_max_representative_price") > 0,
            (F.col("justtcg_max_variant_price") - F.col("tcgplayer_max_representative_price")) / F.col("tcgplayer_max_representative_price")
        )
    )
    .withColumn(
        "cardmarket_vs_tcgplayer_abs_diff",
        F.col("cardmarket_trend_price") - F.col("tcgplayer_max_representative_price")
    )
    .withColumn(
        "cardmarket_vs_tcgplayer_pct_diff",
        F.when(
            F.col("tcgplayer_max_representative_price") > 0,
            (F.col("cardmarket_trend_price") - F.col("tcgplayer_max_representative_price")) / F.col("tcgplayer_max_representative_price")
        )
    )
    .withColumn(
        "price_to_rarity_median",
        F.when(
            F.col("rarity_median_tcgplayer_price") > 0,
            F.col("tcgplayer_max_representative_price") / F.col("rarity_median_tcgplayer_price")
        )
    )
    .withColumn(
        "price_to_set_median",
        F.when(
            F.col("set_median_tcgplayer_price") > 0,
            F.col("tcgplayer_max_representative_price") / F.col("set_median_tcgplayer_price")
        )
    )
    .withColumn(
        "price_to_artist_median",
        F.when(
            F.col("artist_median_tcgplayer_price") > 0,
            F.col("tcgplayer_max_representative_price") / F.col("artist_median_tcgplayer_price")
        )
    )
    .withColumn(
        "tcgplayer_spread_score",
        F.when(
            F.col("tcgplayer_spread_pct_high_low").isNotNull(),
            F.col("tcgplayer_spread_pct_high_low")
        )
    )
    .withColumn("gold_processed_at", F.current_timestamp())
)

display(
    gold_df
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "tcgplayer_max_representative_price",
        "cardmarket_trend_price",
        "justtcg_max_variant_price",
        "price_to_rarity_median",
        "price_to_set_median",
        "price_to_artist_median",
        "justtcg_vs_tcgplayer_pct_diff"
    )
    .limit(50)
)

# COMMAND ----------

display(
    gold_df
    .agg(
        F.count("*").alias("rows"),
        F.countDistinct("card_id").alias("distinct_card_ids"),
        (F.count("*") - F.countDistinct("card_id")).alias("duplicate_card_rows")
    )
)

# COMMAND ----------

display(
    gold_df
    .groupBy("card_id")
    .count()
    .filter(F.col("count") > 1)
    .orderBy(F.desc("count"))
    .limit(50)
)

# COMMAND ----------

display(
    gold_df
    .select(
        F.count("*").alias("total_cards"),
        F.sum(F.col("has_tcgplayer_price").cast("int")).alias("cards_with_tcgplayer"),
        F.sum(F.col("has_cardmarket_price").cast("int")).alias("cards_with_cardmarket"),
        F.sum(F.col("has_justtcg_match").cast("int")).alias("cards_with_justtcg_match"),
        F.sum(F.col("has_high_confidence_justtcg_match").cast("int")).alias("cards_with_high_conf_justtcg_match"),
        F.sum(F.col("has_justtcg_price").cast("int")).alias("cards_with_justtcg_price"),
        F.sum(F.col("is_target_pokemon").cast("int")).alias("target_pokemon_cards")
    )
)

# COMMAND ----------

display(
    gold_df
    .filter(F.col("tcgplayer_max_representative_price").isNotNull())
    .select(
        "card_id",
        "card_name",
        "set_name",
        "set_series",
        "set_release_date",
        "rarity",
        "artist",
        "target_pokemon",
        "tcgplayer_max_representative_price",
        "tcgplayer_market_price",
        "tcgplayer_price_variant_count",
        "cardmarket_trend_price",
        "justtcg_id",
        "match_confidence",
        "justtcg_max_variant_price",
        "justtcg_variant_count",
        "price_to_rarity_median",
        "price_to_set_median",
        "price_to_artist_median"
    )
    .orderBy(F.desc("tcgplayer_max_representative_price"))
    .limit(100)
)

# COMMAND ----------

(
    gold_df
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(GOLD_TABLE)
)

print(f"Wrote Gold table: {GOLD_TABLE}")
print("Gold row count:", spark.table(GOLD_TABLE).count())

# COMMAND ----------

gold = spark.table(GOLD_TABLE)

display(
    gold
    .agg(
        F.count("*").alias("rows"),
        F.countDistinct("card_id").alias("distinct_card_ids"),
        F.sum(F.col("has_tcgplayer_price").cast("int")).alias("cards_with_tcgplayer"),
        F.sum(F.col("has_cardmarket_price").cast("int")).alias("cards_with_cardmarket"),
        F.sum(F.col("has_justtcg_match").cast("int")).alias("cards_with_justtcg_match"),
        F.sum(F.col("has_justtcg_price").cast("int")).alias("cards_with_justtcg_price")
    )
)

# COMMAND ----------

display(
    gold
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "tcgplayer_max_representative_price",
        "cardmarket_trend_price",
        "justtcg_max_variant_price",
        "has_tcgplayer_price",
        "has_cardmarket_price",
        "has_justtcg_price",
        "target_pokemon"
    )
    .orderBy(F.desc("tcgplayer_max_representative_price"))
    .limit(50)
)

# COMMAND ----------

spark.sql("SHOW TABLES IN workspace.pokemon_market").show(truncate=False)