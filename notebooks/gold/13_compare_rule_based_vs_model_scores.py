# Databricks notebook source
from pyspark.sql import functions as F
from pyspark.sql.window import Window

RULE_SCORES_TABLE = "workspace.pokemon_market.gold_card_mispricing_scores_v1"
MODEL_PREDICTIONS_TABLE = "workspace.pokemon_market.gold_card_price_predictions_v1"

COMBINED_SIGNALS_TABLE = "workspace.pokemon_market.gold_combined_mispricing_signals_v1"

# COMMAND ----------

rule_scores = spark.table(RULE_SCORES_TABLE)
model_predictions = spark.table(MODEL_PREDICTIONS_TABLE)

print("Rule score rows:", rule_scores.count())
print("Model prediction rows:", model_predictions.count())

display(rule_scores.limit(10))
display(model_predictions.limit(10))

# COMMAND ----------

rule_selected = (
    rule_scores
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
        "cardmarket_trend_price",
        "justtcg_max_variant_price",

        "undervaluation_score",
        "overvaluation_score",
        "net_mispricing_score",
        "uncertainty_score",
        "opportunity_label",
        "reason_codes",

        "has_tcgplayer_price",
        "has_cardmarket_price",
        "has_justtcg_match",
        "has_high_confidence_justtcg_match",
        "has_justtcg_price"
    )
)

display(rule_selected.limit(20))

# COMMAND ----------

model_selected = (
    model_predictions
    .select(
        "card_id",
        "predicted_price",
        "model_residual",
        "model_residual_pct",
        "model_price_signal",
        "model_undervaluation_score",
        "model_overvaluation_score",
        "model_name",
        "model_target",
        "model_rmse_log",
        "model_mae_log",
        "model_r2_log",
        "predicted_at"
    )
)

display(model_selected.limit(20))

# COMMAND ----------

combined = (
    rule_selected.alias("r")
    .join(model_selected.alias("m"), on="card_id", how="left")
)

print("Combined rows:", combined.count())

display(
    combined
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "tcgplayer_max_representative_price",
        "predicted_price",
        "undervaluation_score",
        "overvaluation_score",
        "net_mispricing_score",
        "opportunity_label",
        "model_price_signal",
        "model_residual_pct"
    )
    .limit(20)
)

# COMMAND ----------

combined = (
    combined
    .withColumn(
        "rule_leans_undervalued",
        F.col("undervaluation_score") > F.col("overvaluation_score")
    )
    .withColumn(
        "rule_leans_overvalued",
        F.col("overvaluation_score") > F.col("undervaluation_score")
    )
    .withColumn(
        "model_leans_undervalued",
        F.col("model_residual_pct") < 0
    )
    .withColumn(
        "model_leans_overvalued",
        F.col("model_residual_pct") > 0
    )
    .withColumn(
        "both_undervalued",
        F.col("rule_leans_undervalued") & F.col("model_leans_undervalued")
    )
    .withColumn(
        "both_overvalued",
        F.col("rule_leans_overvalued") & F.col("model_leans_overvalued")
    )
    .withColumn(
        "signal_disagreement",
        (
            F.col("rule_leans_undervalued") & F.col("model_leans_overvalued")
        ) | (
            F.col("rule_leans_overvalued") & F.col("model_leans_undervalued")
        )
    )
)

display(
    combined
    .groupBy("both_undervalued", "both_overvalued", "signal_disagreement")
    .count()
)

# COMMAND ----------

combined = (
    combined
    .withColumn(
        "model_undervaluation_score_capped",
        F.least(F.coalesce(F.col("model_undervaluation_score"), F.lit(0.0)), F.lit(100.0))
    )
    .withColumn(
        "model_overvaluation_score_capped",
        F.least(F.coalesce(F.col("model_overvaluation_score"), F.lit(0.0)), F.lit(100.0))
    )
    .withColumn(
        "combined_undervaluation_score",
        (
            F.coalesce(F.col("undervaluation_score"), F.lit(0.0)) * F.lit(0.60)
            + F.col("model_undervaluation_score_capped") * F.lit(0.40)
        )
        - (
            F.coalesce(F.col("uncertainty_score"), F.lit(0.0)) * F.lit(0.15)
        )
    )
    .withColumn(
        "combined_overvaluation_score",
        (
            F.coalesce(F.col("overvaluation_score"), F.lit(0.0)) * F.lit(0.60)
            + F.col("model_overvaluation_score_capped") * F.lit(0.40)
        )
        - (
            F.coalesce(F.col("uncertainty_score"), F.lit(0.0)) * F.lit(0.15)
        )
    )
    .withColumn(
        "combined_undervaluation_score",
        F.greatest(F.col("combined_undervaluation_score"), F.lit(0.0))
    )
    .withColumn(
        "combined_overvaluation_score",
        F.greatest(F.col("combined_overvaluation_score"), F.lit(0.0))
    )
    .withColumn(
        "combined_net_score",
        F.col("combined_undervaluation_score") - F.col("combined_overvaluation_score")
    )
)

display(
    combined
    .select(
        "card_id",
        "card_name",
        "tcgplayer_max_representative_price",
        "undervaluation_score",
        "model_undervaluation_score",
        "combined_undervaluation_score",
        "overvaluation_score",
        "model_overvaluation_score",
        "combined_overvaluation_score",
        "combined_net_score"
    )
    .orderBy(F.desc("combined_undervaluation_score"))
    .limit(50)
)

# COMMAND ----------

combined = (
    combined
    .withColumn(
        "combined_opportunity_label",
        F.when(
            (F.col("both_undervalued") == True)
            & (F.col("combined_undervaluation_score") >= 55)
            & (F.col("uncertainty_score") <= 25),
            F.lit("High-conviction undervalued candidate")
        )
        .when(
            (F.col("combined_undervaluation_score") >= 45)
            & (F.col("uncertainty_score") <= 35),
            F.lit("Possible undervalued candidate")
        )
        .when(
            (F.col("both_overvalued") == True)
            & (F.col("combined_overvaluation_score") >= 55)
            & (F.col("uncertainty_score") <= 25),
            F.lit("High-conviction overvalued candidate")
        )
        .when(
            (F.col("combined_overvaluation_score") >= 45)
            & (F.col("uncertainty_score") <= 35),
            F.lit("Possible overvalued candidate")
        )
        .when(
            F.col("signal_disagreement") == True,
            F.lit("Signal disagreement")
        )
        .when(
            F.col("uncertainty_score") >= 35,
            F.lit("High uncertainty")
        )
        .otherwise(F.lit("Fair / unclear"))
    )
)

display(
    combined
    .groupBy("combined_opportunity_label")
    .agg(
        F.count("*").alias("cards"),
        F.avg("tcgplayer_max_representative_price").alias("avg_price"),
        F.max("tcgplayer_max_representative_price").alias("max_price"),
        F.avg("combined_undervaluation_score").alias("avg_combined_undervaluation_score"),
        F.avg("combined_overvaluation_score").alias("avg_combined_overvaluation_score")
    )
    .orderBy(F.desc("cards"))
)

# COMMAND ----------

combined = (
    combined
    .withColumn(
        "combined_reason_codes",
        F.array_remove(
            F.array(
                F.when(F.col("both_undervalued") == True, F.lit("rule_and_model_undervalued")),
                F.when(F.col("both_overvalued") == True, F.lit("rule_and_model_overvalued")),
                F.when(F.col("signal_disagreement") == True, F.lit("rule_model_disagreement")),
                F.when(F.col("undervaluation_score") >= 35, F.lit("rule_undervaluation_signal")),
                F.when(F.col("overvaluation_score") >= 35, F.lit("rule_overvaluation_signal")),
                F.when(F.col("model_undervaluation_score") >= 35, F.lit("model_undervaluation_signal")),
                F.when(F.col("model_overvaluation_score") >= 35, F.lit("model_overvaluation_signal")),
                F.when(F.col("uncertainty_score") >= 35, F.lit("high_uncertainty")),
                F.when(F.col("has_cardmarket_price") == True, F.lit("has_cardmarket_confirmation")),
                F.when(F.col("has_justtcg_price") == True, F.lit("has_justtcg_confirmation"))
            ),
            None
        )
    )
)

display(
    combined
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "tcgplayer_max_representative_price",
        "combined_opportunity_label",
        "combined_undervaluation_score",
        "combined_overvaluation_score",
        "combined_net_score",
        "combined_reason_codes",
        "reason_codes"
    )
    .orderBy(F.desc("combined_undervaluation_score"))
    .limit(100)
)

# COMMAND ----------

combined_final = (
    combined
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
        "cardmarket_trend_price",
        "justtcg_max_variant_price",
        "predicted_price",
        "model_residual",
        "model_residual_pct",

        "undervaluation_score",
        "overvaluation_score",
        "net_mispricing_score",
        "uncertainty_score",
        "opportunity_label",
        "model_price_signal",
        "model_undervaluation_score",
        "model_overvaluation_score",

        "combined_undervaluation_score",
        "combined_overvaluation_score",
        "combined_net_score",
        "combined_opportunity_label",
        "combined_reason_codes",
        "reason_codes",

        "both_undervalued",
        "both_overvalued",
        "signal_disagreement",

        "has_tcgplayer_price",
        "has_cardmarket_price",
        "has_justtcg_match",
        "has_high_confidence_justtcg_match",
        "has_justtcg_price",

        "model_name",
        "model_target",
        "model_rmse_log",
        "model_mae_log",
        "model_r2_log",
        "predicted_at"
    )
    .withColumn("combined_scored_at", F.current_timestamp())
)

print("Combined final rows:", combined_final.count())

display(combined_final.limit(20))

# COMMAND ----------

display(
    combined_final
    .agg(
        F.count("*").alias("rows"),
        F.countDistinct("card_id").alias("distinct_card_ids"),
        (F.count("*") - F.countDistinct("card_id")).alias("duplicate_card_rows")
    )
)

# COMMAND ----------

display(
    combined_final
    .groupBy("card_id")
    .count()
    .filter(F.col("count") > 1)
    .orderBy(F.desc("count"))
    .limit(50)
)

# COMMAND ----------

display(
    combined_final
    .filter(F.col("combined_opportunity_label") == "High-conviction undervalued candidate")
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "target_pokemon",
        "tcgplayer_max_representative_price",
        "predicted_price",
        "model_residual_pct",
        "undervaluation_score",
        "model_undervaluation_score",
        "combined_undervaluation_score",
        "uncertainty_score",
        "combined_reason_codes",
        "reason_codes"
    )
    .orderBy(F.desc("combined_undervaluation_score"))
    .limit(100)
)

# COMMAND ----------

display(
    combined_final
    .filter(F.col("signal_disagreement") == True)
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "tcgplayer_max_representative_price",
        "predicted_price",
        "model_residual_pct",
        "opportunity_label",
        "model_price_signal",
        "undervaluation_score",
        "overvaluation_score",
        "model_undervaluation_score",
        "model_overvaluation_score",
        "combined_opportunity_label",
        "combined_reason_codes"
    )
    .orderBy(F.desc("tcgplayer_max_representative_price"))
    .limit(100)
)

# COMMAND ----------

(
    combined_final
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(COMBINED_SIGNALS_TABLE)
)

print(f"Wrote table: {COMBINED_SIGNALS_TABLE}")
print("Rows:", spark.table(COMBINED_SIGNALS_TABLE).count())

# COMMAND ----------

signals = spark.table(COMBINED_SIGNALS_TABLE)

display(
    signals
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "tcgplayer_max_representative_price",
        "predicted_price",
        "combined_opportunity_label",
        "combined_undervaluation_score",
        "combined_overvaluation_score",
        "combined_net_score",
        "combined_reason_codes"
    )
    .orderBy(F.desc("combined_undervaluation_score"))
    .limit(50)
)