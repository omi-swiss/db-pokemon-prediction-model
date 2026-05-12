# Databricks notebook source
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator

GOLD_FEATURES_TABLE = "workspace.pokemon_market.gold_card_market_features_v1"
PRICE_PREDICTIONS_TABLE = "workspace.pokemon_market.gold_card_price_predictions_v1"

# COMMAND ----------

gold = spark.table(GOLD_FEATURES_TABLE)

print("Gold feature rows:", gold.count())

display(
    gold.select(
        "card_id",
        "card_name",
        "set_name",
        "set_series",
        "rarity",
        "artist",
        "target_pokemon",
        "tcgplayer_max_representative_price",
        "card_age_years",
        "set_card_count",
        "set_rarity_count",
        "set_artist_count",
        "artist_card_count",
        "rarity_card_count"
    ).limit(20)
)

# COMMAND ----------

MIN_PRICE = 5.00

model_base = (
    gold
    .filter(F.col("has_tcgplayer_price") == True)
    .filter(F.col("tcgplayer_max_representative_price").isNotNull())
    .filter(F.col("tcgplayer_max_representative_price") >= MIN_PRICE)
    .withColumn("label_price", F.col("tcgplayer_max_representative_price"))
    .withColumn("label_log_price", F.log1p(F.col("tcgplayer_max_representative_price")))
)

print("Rows eligible for modeling:", model_base.count())

display(
    model_base
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "label_price",
        "label_log_price"
    )
    .orderBy(F.desc("label_price"))
    .limit(20)
)

# COMMAND ----------

categorical_cols = [
    "rarity",
    "set_series",
    "set_age_bucket",
    "target_pokemon",
    "artist"
]

numeric_cols = [
    "card_age_years",
    "set_card_count",
    "set_rarity_count",
    "set_artist_count",
    "set_total_cards",
    "set_tcgplayer_price_coverage_rate",
    "rarity_card_count",
    "artist_card_count",
    "artist_set_count",
    "artist_rarity_count",
    "is_target_pokemon_int",
    "is_charizard_int",
    "is_pikachu_int",
    "is_eeveelution_int",
    "is_legendary_int"
]

# COMMAND ----------

model_df = (
    model_base
    .withColumn("is_target_pokemon_int", F.col("is_target_pokemon").cast("int"))
    .withColumn("is_charizard_int", F.col("is_charizard").cast("int"))
    .withColumn("is_pikachu_int", F.col("is_pikachu").cast("int"))
    .withColumn("is_eeveelution_int", F.col("is_eeveelution").cast("int"))
    .withColumn("is_legendary_int", F.col("is_legendary").cast("int"))
)

# Fill categorical nulls with "unknown"
for col_name in categorical_cols:
    model_df = model_df.withColumn(
        col_name,
        F.coalesce(F.col(col_name).cast("string"), F.lit("unknown"))
    )

# Fill numeric nulls with 0.0
for col_name in numeric_cols:
    model_df = model_df.withColumn(
        col_name,
        F.coalesce(F.col(col_name).cast("double"), F.lit(0.0))
    )

# Select each column only once.
model_df = model_df.select(
    "card_id",
    "card_name",
    "set_id",
    "set_name",
    "tcgplayer_max_representative_price",
    "label_price",
    "label_log_price",
    *categorical_cols,
    *numeric_cols
)

print("Prepared model rows:", model_df.count())

display(model_df.limit(20))

# COMMAND ----------

train_df, test_df = model_df.randomSplit([0.8, 0.2], seed=42)

print("Train rows:", train_df.count())
print("Test rows:", test_df.count())

# COMMAND ----------

indexers = [
    StringIndexer(
        inputCol=col_name,
        outputCol=f"{col_name}_idx",
        handleInvalid="keep"
    )
    for col_name in categorical_cols
]

encoders = [
    OneHotEncoder(
        inputCol=f"{col_name}_idx",
        outputCol=f"{col_name}_ohe",
        handleInvalid="keep"
    )
    for col_name in categorical_cols
]

feature_cols = [f"{col_name}_ohe" for col_name in categorical_cols] + numeric_cols

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features",
    handleInvalid="keep"
)

rf = RandomForestRegressor(
    featuresCol="features",
    labelCol="label_log_price",
    predictionCol="prediction_log_price",
    numTrees=100,
    maxDepth=8,
    minInstancesPerNode=5,
    seed=42
)

pipeline = Pipeline(stages=indexers + encoders + [assembler, rf])

# COMMAND ----------

model = pipeline.fit(train_df)

print("Model training complete.")

# COMMAND ----------

test_predictions = (
    model.transform(test_df)
    .withColumn("predicted_price", F.expm1(F.col("prediction_log_price")))
    .withColumn("actual_price", F.col("label_price"))
    .withColumn("residual", F.col("actual_price") - F.col("predicted_price"))
    .withColumn(
        "residual_pct",
        F.when(
            F.col("predicted_price") > 0,
            F.col("residual") / F.col("predicted_price")
        )
    )
)

display(
    test_predictions
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "actual_price",
        "predicted_price",
        "residual",
        "residual_pct"
    )
    .orderBy(F.desc("actual_price"))
    .limit(50)
)

# COMMAND ----------

rmse_eval = RegressionEvaluator(
    labelCol="label_log_price",
    predictionCol="prediction_log_price",
    metricName="rmse"
)

mae_eval = RegressionEvaluator(
    labelCol="label_log_price",
    predictionCol="prediction_log_price",
    metricName="mae"
)

r2_eval = RegressionEvaluator(
    labelCol="label_log_price",
    predictionCol="prediction_log_price",
    metricName="r2"
)

rmse_log = rmse_eval.evaluate(test_predictions)
mae_log = mae_eval.evaluate(test_predictions)
r2_log = r2_eval.evaluate(test_predictions)

print("Log-price RMSE:", rmse_log)
print("Log-price MAE:", mae_log)
print("Log-price R2:", r2_log)

# COMMAND ----------

error_metrics = (
    test_predictions
    .withColumn("abs_error", F.abs(F.col("actual_price") - F.col("predicted_price")))
    .withColumn(
        "abs_pct_error",
        F.when(
            F.col("actual_price") > 0,
            F.abs(F.col("actual_price") - F.col("predicted_price")) / F.col("actual_price")
        )
    )
    .select(
        F.count("*").alias("test_rows"),
        F.avg("abs_error").alias("mae_dollars"),
        F.expr("percentile_approx(abs_error, 0.5)").alias("median_abs_error_dollars"),
        F.avg("abs_pct_error").alias("mean_abs_pct_error"),
        F.expr("percentile_approx(abs_pct_error, 0.5)").alias("median_abs_pct_error")
    )
)

display(error_metrics)

# COMMAND ----------

full_predictions = (
    model.transform(model_df)
    .withColumn("predicted_log_price", F.col("prediction_log_price"))
    .withColumn("predicted_price", F.expm1(F.col("prediction_log_price")))
    .withColumn("actual_price", F.col("label_price"))
    .withColumn("model_residual", F.col("actual_price") - F.col("predicted_price"))
    .withColumn(
        "model_residual_pct",
        F.when(
            F.col("predicted_price") > 0,
            F.col("model_residual") / F.col("predicted_price")
        )
    )
)

display(
    full_predictions
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "actual_price",
        "predicted_price",
        "model_residual",
        "model_residual_pct"
    )
    .orderBy(F.asc("model_residual_pct"))
    .limit(50)
)

# COMMAND ----------

full_predictions = (
    full_predictions
    .withColumn(
        "model_price_signal",
        F.when(F.col("model_residual_pct") <= -0.50, F.lit("Strong model undervalued"))
         .when(F.col("model_residual_pct") <= -0.25, F.lit("Possible model undervalued"))
         .when(F.col("model_residual_pct") >= 1.00, F.lit("Strong model overvalued"))
         .when(F.col("model_residual_pct") >= 0.50, F.lit("Possible model overvalued"))
         .otherwise(F.lit("Model fair / unclear"))
    )
    .withColumn(
        "model_undervaluation_score",
        F.when(F.col("model_residual_pct") < 0, F.abs(F.col("model_residual_pct")) * F.lit(100))
         .otherwise(F.lit(0.0))
    )
    .withColumn(
        "model_overvaluation_score",
        F.when(F.col("model_residual_pct") > 0, F.col("model_residual_pct") * F.lit(100))
         .otherwise(F.lit(0.0))
    )
)

display(
    full_predictions
    .groupBy("model_price_signal")
    .agg(
        F.count("*").alias("cards"),
        F.avg("actual_price").alias("avg_actual_price"),
        F.avg("predicted_price").alias("avg_predicted_price"),
        F.avg("model_residual_pct").alias("avg_residual_pct")
    )
    .orderBy(F.desc("cards"))
)

# COMMAND ----------

display(
    full_predictions
    .filter(F.col("model_price_signal").isin(
        "Strong model undervalued",
        "Possible model undervalued"
    ))
    .select(
        "card_id",
        "card_name",
        "set_name",
        "set_series",
        "rarity",
        "artist",
        "target_pokemon",
        "actual_price",
        "predicted_price",
        "model_residual",
        "model_residual_pct",
        "model_undervaluation_score"
    )
    .orderBy(F.desc("model_undervaluation_score"))
    .limit(100)
)

# COMMAND ----------

display(
    full_predictions
    .filter(F.col("model_price_signal").isin(
        "Strong model overvalued",
        "Possible model overvalued"
    ))
    .select(
        "card_id",
        "card_name",
        "set_name",
        "set_series",
        "rarity",
        "artist",
        "target_pokemon",
        "actual_price",
        "predicted_price",
        "model_residual",
        "model_residual_pct",
        "model_overvaluation_score"
    )
    .orderBy(F.desc("model_overvaluation_score"))
    .limit(100)
)

# COMMAND ----------

prediction_cols = (
    full_predictions
    .select(
        "card_id",
        "actual_price",
        "predicted_log_price",
        "predicted_price",
        "model_residual",
        "model_residual_pct",
        "model_price_signal",
        "model_undervaluation_score",
        "model_overvaluation_score"
    )
)

prediction_output = (
    gold.alias("g")
    .join(prediction_cols.alias("p"), on="card_id", how="left")
    .withColumn("model_name", F.lit("random_forest_metadata_baseline_v1"))
    .withColumn("model_target", F.lit("log_tcgplayer_max_representative_price"))
    .withColumn("model_rmse_log", F.lit(float(rmse_log)))
    .withColumn("model_mae_log", F.lit(float(mae_log)))
    .withColumn("model_r2_log", F.lit(float(r2_log)))
    .withColumn("predicted_at", F.current_timestamp())
)

print("Prediction output rows:", prediction_output.count())

display(prediction_output.limit(20))

# COMMAND ----------

display(
    prediction_output
    .agg(
        F.count("*").alias("rows"),
        F.countDistinct("card_id").alias("distinct_card_ids"),
        (F.count("*") - F.countDistinct("card_id")).alias("duplicate_card_rows")
    )
)

# COMMAND ----------

display(
    prediction_output
    .groupBy("card_id")
    .count()
    .filter(F.col("count") > 1)
    .orderBy(F.desc("count"))
    .limit(50)
)

# COMMAND ----------

(
    prediction_output
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(PRICE_PREDICTIONS_TABLE)
)

print(f"Wrote table: {PRICE_PREDICTIONS_TABLE}")
print("Rows:", spark.table(PRICE_PREDICTIONS_TABLE).count())

# COMMAND ----------

predictions = spark.table(PRICE_PREDICTIONS_TABLE)

display(
    predictions
    .select(
        "card_id",
        "card_name",
        "set_name",
        "rarity",
        "artist",
        "tcgplayer_max_representative_price",
        "predicted_price",
        "model_residual",
        "model_residual_pct",
        "model_price_signal"
    )
    .orderBy(F.desc("model_undervaluation_score"))
    .limit(50)
)