# Databricks notebook source
from pyspark.sql import functions as F
from pyspark.sql.window import Window

GOLD_FEATURES_TABLE = "workspace.pokemon_market.gold_card_market_features_v1"
MISPRICING_SCORES_TABLE = "workspace.pokemon_market.gold_card_mispricing_scores_v1"

# COMMAND ----------

gold = spark.table(GOLD_FEATURES_TABLE)

print("Gold feature rows:", gold.count())

display(
    gold.select(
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
        "has_tcgplayer_price",
        "has_cardmarket_price",
        "has_justtcg_price"
    ).limit(20)
)

# COMMAND ----------

MIN_PRICE_FOR_SCORING = 5.00

scoring_base = (
    gold
    .filter(F.col("has_tcgplayer_price") == True)
    .filter(F.col("tcgplayer_max_representative_price").isNotNull())
    .filter(F.col("tcgplayer_max_representative_price") >= MIN_PRICE_FOR_SCORING)
)

print("Rows eligible for scoring:", scoring_base.count())

display(
    scoring_base
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "tcgplayer_max_representative_price"
    )
    .orderBy(F.desc("tcgplayer_max_representative_price"))
    .limit(20)
)

# COMMAND ----------

scoring_features = (
    scoring_base
    .withColumn(
        "price_vs_rarity_median_pct",
        F.when(
            F.col("rarity_median_tcgplayer_price") > 0,
            (F.col("tcgplayer_max_representative_price") - F.col("rarity_median_tcgplayer_price"))
            / F.col("rarity_median_tcgplayer_price")
        )
    )
    .withColumn(
        "price_vs_set_median_pct",
        F.when(
            F.col("set_median_tcgplayer_price") > 0,
            (F.col("tcgplayer_max_representative_price") - F.col("set_median_tcgplayer_price"))
            / F.col("set_median_tcgplayer_price")
        )
    )
    .withColumn(
        "price_vs_artist_median_pct",
        F.when(
            F.col("artist_median_tcgplayer_price") > 0,
            (F.col("tcgplayer_max_representative_price") - F.col("artist_median_tcgplayer_price"))
            / F.col("artist_median_tcgplayer_price")
        )
    )
    .withColumn(
        "cardmarket_vs_tcgplayer_signal",
        F.when(
            F.col("tcgplayer_max_representative_price") > 0,
            (F.col("cardmarket_trend_price") - F.col("tcgplayer_max_representative_price"))
            / F.col("tcgplayer_max_representative_price")
        )
    )
    .withColumn(
        "justtcg_vs_tcgplayer_signal",
        F.when(
            F.col("tcgplayer_max_representative_price") > 0,
            (F.col("justtcg_max_variant_price") - F.col("tcgplayer_max_representative_price"))
            / F.col("tcgplayer_max_representative_price")
        )
    )
)

display(
    scoring_features
    .select(
        "card_id",
        "card_name",
        "tcgplayer_max_representative_price",
        "price_vs_rarity_median_pct",
        "price_vs_set_median_pct",
        "price_vs_artist_median_pct",
        "cardmarket_vs_tcgplayer_signal",
        "justtcg_vs_tcgplayer_signal"
    )
    .limit(20)
)

# COMMAND ----------

scoring_features = (
    scoring_features
    .withColumn(
        "undervalued_vs_rarity_score",
        F.when(F.col("price_to_rarity_median").isNull(), F.lit(0))
         .when(F.col("price_to_rarity_median") <= 0.50, F.lit(25))
         .when(F.col("price_to_rarity_median") <= 0.75, F.lit(15))
         .when(F.col("price_to_rarity_median") <= 0.90, F.lit(8))
         .otherwise(F.lit(0))
    )
    .withColumn(
        "undervalued_vs_set_score",
        F.when(F.col("price_to_set_median").isNull(), F.lit(0))
         .when(F.col("price_to_set_median") <= 0.50, F.lit(25))
         .when(F.col("price_to_set_median") <= 0.75, F.lit(15))
         .when(F.col("price_to_set_median") <= 0.90, F.lit(8))
         .otherwise(F.lit(0))
    )
    .withColumn(
        "undervalued_vs_artist_score",
        F.when(F.col("price_to_artist_median").isNull(), F.lit(0))
         .when(F.col("price_to_artist_median") <= 0.50, F.lit(15))
         .when(F.col("price_to_artist_median") <= 0.75, F.lit(10))
         .when(F.col("price_to_artist_median") <= 0.90, F.lit(5))
         .otherwise(F.lit(0))
    )
    .withColumn(
        "cardmarket_higher_than_tcgplayer_score",
        F.when(F.col("cardmarket_vs_tcgplayer_signal").isNull(), F.lit(0))
         .when(F.col("cardmarket_vs_tcgplayer_signal") >= 1.00, F.lit(15))
         .when(F.col("cardmarket_vs_tcgplayer_signal") >= 0.50, F.lit(10))
         .when(F.col("cardmarket_vs_tcgplayer_signal") >= 0.20, F.lit(5))
         .otherwise(F.lit(0))
    )
    .withColumn(
        "justtcg_higher_than_tcgplayer_score",
        F.when(F.col("justtcg_vs_tcgplayer_signal").isNull(), F.lit(0))
         .when(F.col("justtcg_vs_tcgplayer_signal") >= 1.00, F.lit(15))
         .when(F.col("justtcg_vs_tcgplayer_signal") >= 0.50, F.lit(10))
         .when(F.col("justtcg_vs_tcgplayer_signal") >= 0.20, F.lit(5))
         .otherwise(F.lit(0))
    )
)

# COMMAND ----------

scoring_features = (
    scoring_features
    .withColumn(
        "near_1y_low_score",
        F.when(F.col("justtcg_price_to_1y_low").isNull(), F.lit(0))
         .when(F.col("justtcg_price_to_1y_low") <= 1.05, F.lit(15))
         .when(F.col("justtcg_price_to_1y_low") <= 1.15, F.lit(10))
         .when(F.col("justtcg_price_to_1y_low") <= 1.30, F.lit(5))
         .otherwise(F.lit(0))
    )
    .withColumn(
        "upside_to_1y_high_score",
        F.when(F.col("justtcg_upside_to_1y_high").isNull(), F.lit(0))
         .when(F.col("justtcg_upside_to_1y_high") >= 3.00, F.lit(15))
         .when(F.col("justtcg_upside_to_1y_high") >= 2.00, F.lit(10))
         .when(F.col("justtcg_upside_to_1y_high") >= 1.50, F.lit(5))
         .otherwise(F.lit(0))
    )
    .withColumn(
        "positive_momentum_score",
        F.when(F.col("justtcg_momentum_score").isNull(), F.lit(0))
         .when(F.col("justtcg_momentum_score") >= 50, F.lit(10))
         .when(F.col("justtcg_momentum_score") >= 20, F.lit(6))
         .when(F.col("justtcg_momentum_score") >= 5, F.lit(3))
         .otherwise(F.lit(0))
    )
)

# COMMAND ----------

scoring_features = (
    scoring_features
    .withColumn(
        "overvalued_vs_rarity_score",
        F.when(F.col("price_to_rarity_median").isNull(), F.lit(0))
         .when(F.col("price_to_rarity_median") >= 5.00, F.lit(25))
         .when(F.col("price_to_rarity_median") >= 3.00, F.lit(15))
         .when(F.col("price_to_rarity_median") >= 2.00, F.lit(8))
         .otherwise(F.lit(0))
    )
    .withColumn(
        "overvalued_vs_set_score",
        F.when(F.col("price_to_set_median").isNull(), F.lit(0))
         .when(F.col("price_to_set_median") >= 5.00, F.lit(25))
         .when(F.col("price_to_set_median") >= 3.00, F.lit(15))
         .when(F.col("price_to_set_median") >= 2.00, F.lit(8))
         .otherwise(F.lit(0))
    )
    .withColumn(
        "overvalued_vs_artist_score",
        F.when(F.col("price_to_artist_median").isNull(), F.lit(0))
         .when(F.col("price_to_artist_median") >= 5.00, F.lit(15))
         .when(F.col("price_to_artist_median") >= 3.00, F.lit(10))
         .when(F.col("price_to_artist_median") >= 2.00, F.lit(5))
         .otherwise(F.lit(0))
    )
    .withColumn(
        "cardmarket_lower_than_tcgplayer_score",
        F.when(F.col("cardmarket_vs_tcgplayer_signal").isNull(), F.lit(0))
         .when(F.col("cardmarket_vs_tcgplayer_signal") <= -0.50, F.lit(15))
         .when(F.col("cardmarket_vs_tcgplayer_signal") <= -0.30, F.lit(10))
         .when(F.col("cardmarket_vs_tcgplayer_signal") <= -0.15, F.lit(5))
         .otherwise(F.lit(0))
    )
    .withColumn(
        "justtcg_lower_than_tcgplayer_score",
        F.when(F.col("justtcg_vs_tcgplayer_signal").isNull(), F.lit(0))
         .when(F.col("justtcg_vs_tcgplayer_signal") <= -0.50, F.lit(15))
         .when(F.col("justtcg_vs_tcgplayer_signal") <= -0.30, F.lit(10))
         .when(F.col("justtcg_vs_tcgplayer_signal") <= -0.15, F.lit(5))
         .otherwise(F.lit(0))
    )
)

# COMMAND ----------

scoring_features = (
    scoring_features
    .withColumn(
        "spread_uncertainty_score",
        F.when(F.col("tcgplayer_spread_pct_high_low").isNull(), F.lit(0))
         .when(F.col("tcgplayer_spread_pct_high_low") >= 5.00, F.lit(25))
         .when(F.col("tcgplayer_spread_pct_high_low") >= 2.00, F.lit(15))
         .when(F.col("tcgplayer_spread_pct_high_low") >= 1.00, F.lit(8))
         .otherwise(F.lit(0))
    )
    .withColumn(
        "volatility_uncertainty_score",
        F.when(F.col("justtcg_volatility_score").isNull(), F.lit(0))
         .when(F.col("justtcg_volatility_score") >= 2.00, F.lit(20))
         .when(F.col("justtcg_volatility_score") >= 1.00, F.lit(10))
         .when(F.col("justtcg_volatility_score") >= 0.50, F.lit(5))
         .otherwise(F.lit(0))
    )
    .withColumn(
        "source_coverage_score",
        F.col("has_tcgplayer_price").cast("int") * F.lit(10)
        + F.col("has_cardmarket_price").cast("int") * F.lit(5)
        + F.col("has_justtcg_price").cast("int") * F.lit(5)
    )
    .withColumn(
        "uncertainty_score",
        F.col("spread_uncertainty_score") + F.col("volatility_uncertainty_score")
    )
)

# COMMAND ----------

scored = (
    scoring_features
    .withColumn(
        "raw_undervaluation_score",
        F.col("undervalued_vs_rarity_score")
        + F.col("undervalued_vs_set_score")
        + F.col("undervalued_vs_artist_score")
        + F.col("cardmarket_higher_than_tcgplayer_score")
        + F.col("justtcg_higher_than_tcgplayer_score")
        + F.col("near_1y_low_score")
        + F.col("upside_to_1y_high_score")
        + F.col("positive_momentum_score")
    )
    .withColumn(
        "raw_overvaluation_score",
        F.col("overvalued_vs_rarity_score")
        + F.col("overvalued_vs_set_score")
        + F.col("overvalued_vs_artist_score")
        + F.col("cardmarket_lower_than_tcgplayer_score")
        + F.col("justtcg_lower_than_tcgplayer_score")
    )
    .withColumn(
        "undervaluation_score",
        F.greatest(
            F.lit(0),
            F.col("raw_undervaluation_score") - (F.col("uncertainty_score") * F.lit(0.25))
        )
    )
    .withColumn(
        "overvaluation_score",
        F.greatest(
            F.lit(0),
            F.col("raw_overvaluation_score") - (F.col("uncertainty_score") * F.lit(0.25))
        )
    )
    .withColumn(
        "net_mispricing_score",
        F.col("undervaluation_score") - F.col("overvaluation_score")
    )
)

display(
    scored
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "tcgplayer_max_representative_price",
        "undervaluation_score",
        "overvaluation_score",
        "net_mispricing_score",
        "uncertainty_score"
    )
    .orderBy(F.desc("undervaluation_score"))
    .limit(50)
)

# COMMAND ----------

scored = (
    scored
    .withColumn(
        "opportunity_label",
        F.when(
            (F.col("undervaluation_score") >= 55) & (F.col("uncertainty_score") <= 20),
            F.lit("Strong undervalued candidate")
        )
        .when(
            (F.col("undervaluation_score") >= 35) & (F.col("uncertainty_score") <= 30),
            F.lit("Possible undervalued candidate")
        )
        .when(
            (F.col("overvaluation_score") >= 55) & (F.col("uncertainty_score") <= 20),
            F.lit("Strong overvalued candidate")
        )
        .when(
            (F.col("overvaluation_score") >= 35) & (F.col("uncertainty_score") <= 30),
            F.lit("Possible overvalued candidate")
        )
        .when(
            F.col("uncertainty_score") >= 35,
            F.lit("High uncertainty")
        )
        .otherwise(F.lit("Fair / unclear"))
    )
)

display(
    scored
    .groupBy("opportunity_label")
    .agg(
        F.count("*").alias("cards"),
        F.avg("tcgplayer_max_representative_price").alias("avg_price"),
        F.max("tcgplayer_max_representative_price").alias("max_price")
    )
    .orderBy(F.desc("cards"))
)

# COMMAND ----------

scored = (
    scored
    .withColumn(
        "reason_codes",
        F.array_remove(
            F.array(
                F.when(F.col("undervalued_vs_rarity_score") > 0, F.lit("cheap_vs_rarity")),
                F.when(F.col("undervalued_vs_set_score") > 0, F.lit("cheap_vs_set")),
                F.when(F.col("undervalued_vs_artist_score") > 0, F.lit("cheap_vs_artist")),
                F.when(F.col("cardmarket_higher_than_tcgplayer_score") > 0, F.lit("cardmarket_above_tcgplayer")),
                F.when(F.col("justtcg_higher_than_tcgplayer_score") > 0, F.lit("justtcg_above_tcgplayer")),
                F.when(F.col("near_1y_low_score") > 0, F.lit("near_1y_low")),
                F.when(F.col("upside_to_1y_high_score") > 0, F.lit("large_upside_to_1y_high")),
                F.when(F.col("positive_momentum_score") > 0, F.lit("positive_momentum")),
                F.when(F.col("overvalued_vs_rarity_score") > 0, F.lit("expensive_vs_rarity")),
                F.when(F.col("overvalued_vs_set_score") > 0, F.lit("expensive_vs_set")),
                F.when(F.col("overvalued_vs_artist_score") > 0, F.lit("expensive_vs_artist")),
                F.when(F.col("cardmarket_lower_than_tcgplayer_score") > 0, F.lit("cardmarket_below_tcgplayer")),
                F.when(F.col("justtcg_lower_than_tcgplayer_score") > 0, F.lit("justtcg_below_tcgplayer")),
                F.when(F.col("spread_uncertainty_score") > 0, F.lit("wide_tcgplayer_spread")),
                F.when(F.col("volatility_uncertainty_score") > 0, F.lit("high_volatility"))
            ),
            None
        )
    )
)

display(
    scored
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "tcgplayer_max_representative_price",
        "opportunity_label",
        "undervaluation_score",
        "overvaluation_score",
        "uncertainty_score",
        "reason_codes"
    )
    .orderBy(F.desc("undervaluation_score"))
    .limit(100)
)

# COMMAND ----------

scored_final = (
    scored
    .select(
        "card_id",
        "card_name",
        "card_number",
        "set_id",
        "set_name",
        "set_series",
        "set_release_date",
        "set_age_bucket",
        "rarity",
        "artist",
        "target_pokemon",
        "is_target_pokemon",
        "is_charizard",
        "is_pikachu",
        "is_eeveelution",
        "is_legendary",

        "tcgplayer_max_representative_price",
        "tcgplayer_market_price",
        "tcgplayer_low_price",
        "tcgplayer_mid_price",
        "tcgplayer_high_price",
        "tcgplayer_spread_high_low",
        "tcgplayer_spread_pct_high_low",

        "cardmarket_trend_price",
        "cardmarket_low_price",
        "cardmarket_avg_7d",
        "cardmarket_avg_30d",

        "justtcg_id",
        "match_confidence",
        "match_score",
        "justtcg_max_variant_price",
        "justtcg_avg_variant_price",
        "justtcg_median_variant_price",
        "justtcg_variant_count",
        "justtcg_price_to_1y_low",
        "justtcg_price_to_1y_high",
        "justtcg_upside_to_1y_high",
        "justtcg_momentum_score",
        "justtcg_volatility_score",

        "price_to_rarity_median",
        "price_to_set_median",
        "price_to_artist_median",
        "price_vs_rarity_median_pct",
        "price_vs_set_median_pct",
        "price_vs_artist_median_pct",
        "cardmarket_vs_tcgplayer_signal",
        "justtcg_vs_tcgplayer_signal",

        "undervalued_vs_rarity_score",
        "undervalued_vs_set_score",
        "undervalued_vs_artist_score",
        "cardmarket_higher_than_tcgplayer_score",
        "justtcg_higher_than_tcgplayer_score",
        "near_1y_low_score",
        "upside_to_1y_high_score",
        "positive_momentum_score",

        "overvalued_vs_rarity_score",
        "overvalued_vs_set_score",
        "overvalued_vs_artist_score",
        "cardmarket_lower_than_tcgplayer_score",
        "justtcg_lower_than_tcgplayer_score",

        "spread_uncertainty_score",
        "volatility_uncertainty_score",
        "source_coverage_score",
        "uncertainty_score",

        "raw_undervaluation_score",
        "raw_overvaluation_score",
        "undervaluation_score",
        "overvaluation_score",
        "net_mispricing_score",
        "opportunity_label",
        "reason_codes",

        "has_tcgplayer_price",
        "has_cardmarket_price",
        "has_justtcg_match",
        "has_high_confidence_justtcg_match",
        "has_justtcg_price",

        "gold_processed_at"
    )
    .withColumn("scored_at", F.current_timestamp())
)

print("Scored final rows:", scored_final.count())

display(scored_final.limit(20))

# COMMAND ----------

display(
    scored_final
    .agg(
        F.count("*").alias("rows"),
        F.countDistinct("card_id").alias("distinct_card_ids"),
        (F.count("*") - F.countDistinct("card_id")).alias("duplicate_card_rows")
    )
)

# COMMAND ----------

display(
    scored_final
    .groupBy("card_id")
    .count()
    .filter(F.col("count") > 1)
    .orderBy(F.desc("count"))
    .limit(50)
)

# COMMAND ----------

#Top undervalued candidates
display(
    scored_final
    .filter(F.col("opportunity_label").isin(
        "Strong undervalued candidate",
        "Possible undervalued candidate"
    ))
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "target_pokemon",
        "tcgplayer_max_representative_price",
        "cardmarket_trend_price",
        "justtcg_max_variant_price",
        "undervaluation_score",
        "overvaluation_score",
        "uncertainty_score",
        "net_mispricing_score",
        "reason_codes"
    )
    .orderBy(F.desc("undervaluation_score"), F.desc("tcgplayer_max_representative_price"))
    .limit(100)
)

# COMMAND ----------

#Top overvalued candidates
display(
    scored_final
    .filter(F.col("opportunity_label").isin(
        "Strong overvalued candidate",
        "Possible overvalued candidate"
    ))
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "target_pokemon",
        "tcgplayer_max_representative_price",
        "cardmarket_trend_price",
        "justtcg_max_variant_price",
        "undervaluation_score",
        "overvaluation_score",
        "uncertainty_score",
        "net_mispricing_score",
        "reason_codes"
    )
    .orderBy(F.desc("overvaluation_score"), F.desc("tcgplayer_max_representative_price"))
    .limit(100)
)

# COMMAND ----------

display(
    scored_final
    .groupBy("opportunity_label")
    .agg(
        F.count("*").alias("cards"),
        F.avg("tcgplayer_max_representative_price").alias("avg_price"),
        F.expr("percentile_approx(tcgplayer_max_representative_price, 0.5)").alias("median_price"),
        F.avg("undervaluation_score").alias("avg_undervaluation_score"),
        F.avg("overvaluation_score").alias("avg_overvaluation_score"),
        F.avg("uncertainty_score").alias("avg_uncertainty_score"),
        F.max("tcgplayer_max_representative_price").alias("max_price")
    )
    .orderBy(F.desc("cards"))
)

# COMMAND ----------

(
    scored_final
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(MISPRICING_SCORES_TABLE)
)

print(f"Wrote table: {MISPRICING_SCORES_TABLE}")
print("Rows:", spark.table(MISPRICING_SCORES_TABLE).count())

# COMMAND ----------

scores = spark.table(MISPRICING_SCORES_TABLE)

display(
    scores
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "tcgplayer_max_representative_price",
        "opportunity_label",
        "undervaluation_score",
        "overvaluation_score",
        "uncertainty_score",
        "reason_codes"
    )
    .orderBy(F.desc("undervaluation_score"))
    .limit(50)
)