# Databricks notebook source
# Databricks notebook source
# MAGIC %md
# MAGIC # 08 - EDA Entity Resolution
# MAGIC
# MAGIC Goal:
# MAGIC - Use JustTCG as the pricing universe.
# MAGIC - Enrich JustTCG records with Pokémon TCG metadata when possible.
# MAGIC - Focus matching on the targeted JustTCG cards, not all 20k+ Pokémon TCG cards.
# MAGIC - Create match candidates, confidence scores, and unmatched high-value review lists.

# COMMAND ----------

#import libraries
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# COMMAND ----------

# Load silver Tables

POKEMONTCG_CARDS_TABLE = "workspace.pokemon_market.silver_pokemontcg_cards"
JUSTTCG_CARDS_TABLE = "workspace.pokemon_market.silver_justtcg_cards"
JUSTTCG_VARIANTS_TABLE = "workspace.pokemon_market.silver_justtcg_variants_prices"

ptcg_cards = spark.table(POKEMONTCG_CARDS_TABLE)
jtcg_cards = spark.table(JUSTTCG_CARDS_TABLE)
jtcg_variants = spark.table(JUSTTCG_VARIANTS_TABLE)

print("Pokémon TCG cards:", ptcg_cards.count())
print("JustTCG cards/products:", jtcg_cards.count())
print("JustTCG variants:", jtcg_variants.count())

# COMMAND ----------


# Exclude sealed products from card-to-card matching.
# Sealed products are useful later, but they should not match to Pokémon TCG card records.

jtcg_card_only = (
    jtcg_cards
    .filter(F.col("is_likely_sealed") == False)
)

print("JustTCG non-sealed records:", jtcg_card_only.count())

display(
    jtcg_card_only
    .select(
        "justtcg_id",
        "name",
        "set_name",
        "card_number",
        "rarity",
        "query_text",
        "variant_count"
    )
    .limit(20)
)

# COMMAND ----------

# JustTCG variants are condition/printing/language-level prices.
# For matching, summarize them to one row per justtcg_id.

jtcg_price_summary = (
    jtcg_variants
    .groupBy("justtcg_id")
    .agg(
        F.countDistinct("variant_id").alias("variant_price_count"),
        F.max("price").alias("max_variant_price"),
        F.avg("price").alias("avg_variant_price"),
        F.expr("percentile_approx(price, 0.5)").alias("median_variant_price"),
        F.min("price").alias("min_variant_price")
    )
)

display(jtcg_price_summary.limit(20))

# COMMAND ----------

# This is the driver table for matching.
# We are doing: JustTCG priced cards LEFT JOIN Pokémon TCG metadata.

jtcg_matching_universe = (
    jtcg_card_only.alias("c")
    .join(jtcg_price_summary.alias("p"), on="justtcg_id", how="left")
)

print("JustTCG matching universe rows:", jtcg_matching_universe.count())

display(
    jtcg_matching_universe
    .select(
        "justtcg_id",
        "name",
        "set_name",
        "card_number",
        "rarity",
        "query_text",
        "variant_price_count",
        "max_variant_price",
        "median_variant_price"
    )
    .orderBy(F.desc("max_variant_price"))
    .limit(50)
)

# COMMAND ----------

# helper functions

def normalize_text_basic(col):
    """
    Basic text normalization:
    - lowercase
    - trim
    - remove punctuation
    - normalize spaces
    """
    return F.lower(
        F.trim(
            F.regexp_replace(
                F.regexp_replace(col, r"[^a-zA-Z0-9★☆δ]+", " "),
                r"\s+",
                " "
            )
        )
    )

def normalize_pokemon_card_name(col):
    """
    Pokémon-specific card-name normalization.
    
    Handles cases like:
    - Rayquaza ★ vs Rayquaza Star
    - Rayquaza δ vs Rayquaza Delta Species
    - Rayquaza (Delta Species) vs Rayquaza δ
    - M Charizard-EX vs Mega Charizard EX
    """
    x = F.lower(F.trim(col))

    # Normalize Pokémon spelling
    x = F.regexp_replace(x, r"pokémon", "pokemon")

    # Normalize star cards
    x = F.regexp_replace(x, r"[★☆]", " star ")
    x = F.regexp_replace(x, r"\bstar\b", " star ")

    # Normalize delta species
    x = F.regexp_replace(x, r"[δ]", " delta species ")
    x = F.regexp_replace(x, r"\(delta species\)", " delta species ")
    x = F.regexp_replace(x, r"\bdelta\b", " delta species ")

    # Normalize Mega notation
    # M Charizard-EX -> Mega Charizard EX
    x = F.regexp_replace(x, r"^m\s+", "mega ")
    x = F.regexp_replace(x, r"\bm\s+([a-z0-9]+)\s*[- ]?\s*ex\b", r"mega \1 ex")

    # Normalize card mechanics casing/spacing
    x = F.regexp_replace(x, r"\bex\b", " ex ")
    x = F.regexp_replace(x, r"\bgx\b", " gx ")
    x = F.regexp_replace(x, r"\bvmax\b", " vmax ")
    x = F.regexp_replace(x, r"\bvstar\b", " vstar ")
    x = F.regexp_replace(x, r"\bv\b", " v ")

    # Remove punctuation after handling special symbols
    x = F.regexp_replace(x, r"[^a-z0-9]+", " ")

    # Normalize spaces
    x = F.regexp_replace(x, r"\s+", " ")
    x = F.trim(x)

    return x

def normalize_card_number(col):
    """
    Normalize card numbers.

    Examples:
    - 004/102 -> 4
    - 4/102 -> 4
    - 004 -> 4
    - TG05 -> tg05
    """
    cleaned = F.lower(F.trim(col))
    left_side = F.regexp_extract(cleaned, r"^0*([a-z0-9]+)", 1)

    return (
        F.when(left_side == "", cleaned)
         .otherwise(left_side)
    )


def normalize_set_id(col):
    """
    Normalize set IDs.
    JustTCG sometimes has suffixes like '-pokemon'.
    """
    cleaned = normalize_text_basic(col)
    cleaned = F.regexp_replace(cleaned, r"\s+pokemon$", "")
    return cleaned


def normalize_rarity(col):
    """
    Normalize rarity text.
    """
    return normalize_text(col)

def normalize_pokemon_card_name_core(col):
    """
    Aggressive name normalization for candidate generation.
    
    Use this to create possible matches, not as the only final matching rule.
    """
    x = normalize_pokemon_card_name(col)

    # Remove common trailing collector/product wording
    x = F.regexp_replace(x, r"\bcard\b", " ")
    x = F.regexp_replace(x, r"\bholo\b", " holofoil ")
    x = F.regexp_replace(x, r"\bholofoil\b", " holofoil ")
    x = F.regexp_replace(x, r"\breverse holofoil\b", " reverse holofoil ")

    # Remove standalone set/product noise if it appears in names
    x = F.regexp_replace(x, r"\bpromo\b", " promo ")
    x = F.regexp_replace(x, r"\bfull art\b", " full art ")
    x = F.regexp_replace(x, r"\bsecret rare\b", " secret rare ")

    # Remove extra spaces
    x = F.regexp_replace(x, r"\s+", " ")
    x = F.trim(x)

    return x

# COMMAND ----------

# Build normalized Pokémon TCG cards

# COMMAND ----------

ptcg_norm = (
    ptcg_cards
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
        "image_small_url",
        "image_large_url"
    )
    .withColumn("norm_name_basic", normalize_text_basic(F.col("card_name")))
    .withColumn("norm_name_pokemon", normalize_pokemon_card_name(F.col("card_name")))
    .withColumn("norm_name_core", normalize_pokemon_card_name_core(F.col("card_name")))
    .withColumn("norm_number", normalize_card_number(F.col("card_number")))
    .withColumn("norm_set_id", normalize_set_id(F.col("set_id")))
    .withColumn("norm_set_name", normalize_text_basic(F.col("set_name")))
    .withColumn("norm_rarity", normalize_text_basic(F.col("rarity")))
)

display(ptcg_norm.limit(20))



# COMMAND ----------

# Build normalized JustTCG cards

jtcg_norm = (
    jtcg_matching_universe
    .select(
        "justtcg_id",
        "name",
        "card_number",
        "set_id",
        "set_name",
        "rarity",
        "tcgplayer_id",
        "query_text",
        "variant_count",
        "variant_price_count",
        "max_variant_price",
        "avg_variant_price",
        "median_variant_price",
        "min_variant_price"
    )
    .withColumn("norm_name_basic", normalize_text_basic(F.col("name")))
    .withColumn("norm_name_pokemon", normalize_pokemon_card_name(F.col("name")))
    .withColumn("norm_name_core", normalize_pokemon_card_name_core(F.col("name")))
    .withColumn("norm_number", normalize_card_number(F.col("card_number")))
    .withColumn("norm_set_id", normalize_set_id(F.col("set_id")))
    .withColumn("norm_set_name", normalize_text_basic(F.col("set_name")))
    .withColumn("norm_rarity", normalize_text_basic(F.col("rarity")))
)

display(jtcg_norm.limit(20))

# COMMAND ----------


# Tier 1 is the strongest automatic match:
# normalized name + normalized card number.
tier1_candidates = (
    jtcg_norm.alias("j")
    .join(
        ptcg_norm.alias("p"),
        on=[
            F.col("j.norm_name_pokemon") == F.col("p.norm_name_pokemon"),
            F.col("j.norm_number") == F.col("p.norm_number")
        ],
        how="left"
    )
    .withColumn(
        "set_name_distance",
        F.levenshtein(
            F.coalesce(F.col("j.norm_set_name"), F.lit("")),
            F.coalesce(F.col("p.norm_set_name"), F.lit(""))
        )
    )
    .withColumn(
        "rarity_distance",
        F.levenshtein(
            F.coalesce(F.col("j.norm_rarity"), F.lit("")),
            F.coalesce(F.col("p.norm_rarity"), F.lit(""))
        )
    )
    .withColumn("match_method", F.lit("pokemon_name_number"))
)

# COMMAND ----------

# Match tier 2: name + number only

# Tier 2 helps when card numbers do not line up.
# This is looser and needs review.
tier2_candidates = (
    jtcg_norm.alias("j")
    .join(
        ptcg_norm.alias("p"),
        on=[
            F.col("j.norm_name_pokemon") == F.col("p.norm_name_pokemon")
        ],
        how="left"
    )
    .withColumn(
        "set_name_distance",
        F.levenshtein(
            F.coalesce(F.col("j.norm_set_name"), F.lit("")),
            F.coalesce(F.col("p.norm_set_name"), F.lit(""))
        )
    )
    .withColumn(
        "number_match",
        F.col("j.norm_number") == F.col("p.norm_number")
    )
    .withColumn(
        "rarity_distance",
        F.levenshtein(
            F.coalesce(F.col("j.norm_rarity"), F.lit("")),
            F.coalesce(F.col("p.norm_rarity"), F.lit(""))
        )
    )
    .filter(F.col("set_name_distance") <= 15)
    .withColumn("match_method", F.lit("pokemon_name_set_similarity"))
)

# COMMAND ----------

# Match tier 3: name + set similarity
# COMMAND ----------

# Tier 3 is weak.
# It is mainly useful for manual review of high-value unmatched records.

tier3_candidates = (
    jtcg_norm.alias("j")
    .join(
        ptcg_norm.alias("p"),
        on=[
            F.col("j.norm_name_core") == F.col("p.norm_name_core")
        ],
        how="left"
    )
    .withColumn(
        "set_name_distance",
        F.levenshtein(
            F.coalesce(F.col("j.norm_set_name"), F.lit("")),
            F.coalesce(F.col("p.norm_set_name"), F.lit(""))
        )
    )
    .withColumn(
        "number_match",
        F.col("j.norm_number") == F.col("p.norm_number")
    )
    .withColumn(
        "rarity_distance",
        F.levenshtein(
            F.coalesce(F.col("j.norm_rarity"), F.lit("")),
            F.coalesce(F.col("p.norm_rarity"), F.lit(""))
        )
    )
    .withColumn("match_method", F.lit("core_name_only"))
)

print("Tier 3 candidate rows:", tier3_candidates.count())

display(
    tier3_candidates
    .select(
        F.col("j.justtcg_id").alias("justtcg_id"),
        F.col("j.name").alias("justtcg_name"),
        F.col("j.card_number").alias("justtcg_number"),
        F.col("j.set_name").alias("justtcg_set_name"),
        F.col("j.rarity").alias("justtcg_rarity"),
        F.col("j.max_variant_price").alias("max_variant_price"),

        F.col("p.card_id").alias("pokemontcg_card_id"),
        F.col("p.card_name").alias("pokemontcg_name"),
        F.col("p.card_number").alias("pokemontcg_number"),
        F.col("p.set_name").alias("pokemontcg_set_name"),
        F.col("p.rarity").alias("pokemontcg_rarity"),
        F.col("p.artist").alias("artist"),

        "number_match",
        "set_name_distance",
        "rarity_distance",
        "match_method"
    )
    .orderBy(F.desc("max_variant_price"), "set_name_distance")
    .limit(100)
)

# COMMAND ----------

# COMMAND ----------

def standardize_candidates(df):
    return (
        df
        .select(
            F.col("j.justtcg_id").alias("justtcg_id"),
            F.col("j.name").alias("justtcg_name"),
            F.col("j.card_number").alias("justtcg_number"),
            F.col("j.set_id").alias("justtcg_set_id"),
            F.col("j.set_name").alias("justtcg_set_name"),
            F.col("j.rarity").alias("justtcg_rarity"),
            F.col("j.query_text").alias("query_text"),
            F.col("j.variant_price_count").alias("variant_price_count"),
            F.col("j.max_variant_price").alias("max_variant_price"),
            F.col("j.avg_variant_price").alias("avg_variant_price"),
            F.col("j.median_variant_price").alias("median_variant_price"),

            F.col("p.card_id").alias("pokemontcg_card_id"),
            F.col("p.card_name").alias("pokemontcg_name"),
            F.col("p.card_number").alias("pokemontcg_number"),
            F.col("p.set_id").alias("pokemontcg_set_id"),
            F.col("p.set_name").alias("pokemontcg_set_name"),
            F.col("p.set_series").alias("pokemontcg_set_series"),
            F.col("p.set_release_date").alias("pokemontcg_set_release_date"),
            F.col("p.rarity").alias("pokemontcg_rarity"),
            F.col("p.artist").alias("artist"),
            F.col("p.image_small_url").alias("image_small_url"),
            F.col("p.image_large_url").alias("image_large_url"),

            F.col("set_name_distance"),
            F.col("rarity_distance"),
            F.col("match_method")
        )
    )


tier1_export = standardize_candidates(tier1_candidates)
tier2_export = standardize_candidates(tier2_candidates)
tier3_export = standardize_candidates(tier3_candidates)

all_candidates = (
    tier1_export
    .unionByName(tier2_export)
    .unionByName(tier3_export)
    .dropDuplicates(["justtcg_id", "pokemontcg_card_id", "match_method"])
)

print("All candidate rows:", all_candidates.count())

display(all_candidates.limit(50))

# COMMAND ----------

# Score candidates

# Higher score = more likely to be a correct match.

scored_candidates = (
    all_candidates
    .withColumn(
        "has_pokemontcg_match",
        F.col("pokemontcg_card_id").isNotNull()
    )
    .withColumn(
        "method_base_score",
        F.when(F.col("match_method") == "pokemon_name_number", F.lit(95))
         .when(F.col("match_method") == "pokemon_name_set_similarity", F.lit(75))
         .when(F.col("match_method") == "core_name_only", F.lit(45))
         .otherwise(F.lit(10))
    )
    .withColumn(
        "set_distance_penalty",
        F.when(F.col("set_name_distance").isNull(), F.lit(30))
         .otherwise(F.least(F.col("set_name_distance"), F.lit(30)))
    )
    .withColumn(
        "rarity_distance_penalty",
        F.when(F.col("rarity_distance").isNull(), F.lit(10))
         .otherwise(F.least(F.col("rarity_distance"), F.lit(20)) * F.lit(0.5))
    )
    .withColumn(
        "match_score",
        F.when(
            F.col("has_pokemontcg_match") == False,
            F.lit(0)
        ).otherwise(
            F.col("method_base_score")
            - F.col("set_distance_penalty")
            - F.col("rarity_distance_penalty")
        )
    )
    .withColumn(
        "match_confidence",
        F.when(F.col("match_score") >= 85, F.lit("high"))
         .when(F.col("match_score") >= 60, F.lit("medium"))
         .when(F.col("match_score") > 0, F.lit("low"))
         .otherwise(F.lit("unmatched"))
    )
)

display(
    scored_candidates
    .orderBy(F.desc("match_score"), F.desc("max_variant_price"))
    .limit(100)
)

# COMMAND ----------

# Select best match per JustTCG record
# COMMAND ----------

# This creates one best candidate per JustTCG record.
# JustTCG is the left side of the matching universe.

w_best_jtcg = Window.partitionBy("justtcg_id").orderBy(
    F.desc("match_score"),
    F.asc("set_name_distance"),
    F.asc("rarity_distance")
)

best_match_per_jtcg = (
    scored_candidates
    .withColumn("rn", F.row_number().over(w_best_jtcg))
    .filter(F.col("rn") == 1)
    .drop("rn")
)

print("Best-match rows:", best_match_per_jtcg.count())

display(
    best_match_per_jtcg
    .select(
        "justtcg_id",
        "justtcg_name",
        "justtcg_number",
        "justtcg_set_name",
        "justtcg_rarity",
        "max_variant_price",

        "pokemontcg_card_id",
        "pokemontcg_name",
        "pokemontcg_number",
        "pokemontcg_set_name",
        "pokemontcg_rarity",
        "artist",

        "match_method",
        "match_score",
        "match_confidence",
        "set_name_distance",
        "rarity_distance"
    )
    .orderBy(F.desc("max_variant_price"))
    .limit(100)
)

# COMMAND ----------


# Match coverage summary.
# Important: we cast all metric values to float because Spark cannot infer
# a single type when some values are integers and others are decimals.

total_jtcg_records = jtcg_matching_universe.select("justtcg_id").distinct().count()

priced_jtcg_records = (
    jtcg_matching_universe
    .filter(F.col("max_variant_price").isNotNull())
    .select("justtcg_id")
    .distinct()
    .count()
)

high_conf_jtcg_records = (
    best_match_per_jtcg
    .filter(F.col("match_confidence") == "high")
    .select("justtcg_id")
    .distinct()
    .count()
)

medium_or_high_jtcg_records = (
    best_match_per_jtcg
    .filter(F.col("match_confidence").isin("high", "medium"))
    .select("justtcg_id")
    .distinct()
    .count()
)

all_matched_jtcg_records = (
    best_match_per_jtcg
    .filter(F.col("match_confidence") != "unmatched")
    .select("justtcg_id")
    .distinct()
    .count()
)

high_confidence_match_rate = (
    high_conf_jtcg_records / total_jtcg_records
    if total_jtcg_records else None
)

medium_or_high_match_rate = (
    medium_or_high_jtcg_records / total_jtcg_records
    if total_jtcg_records else None
)

any_match_rate = (
    all_matched_jtcg_records / total_jtcg_records
    if total_jtcg_records else None
)

coverage_rows = [
    {
        "metric": "total_justtcg_non_sealed_records",
        "value": float(total_jtcg_records)
    },
    {
        "metric": "priced_justtcg_records",
        "value": float(priced_jtcg_records)
    },
    {
        "metric": "high_confidence_matched_justtcg_records",
        "value": float(high_conf_jtcg_records)
    },
    {
        "metric": "medium_or_high_matched_justtcg_records",
        "value": float(medium_or_high_jtcg_records)
    },
    {
        "metric": "all_matched_justtcg_records",
        "value": float(all_matched_jtcg_records)
    },
    {
        "metric": "high_confidence_match_rate",
        "value": float(high_confidence_match_rate) if high_confidence_match_rate is not None else None
    },
    {
        "metric": "medium_or_high_match_rate",
        "value": float(medium_or_high_match_rate) if medium_or_high_match_rate is not None else None
    },
    {
        "metric": "any_match_rate",
        "value": float(any_match_rate) if any_match_rate is not None else None
    }
]

coverage_df = spark.createDataFrame(coverage_rows)

display(coverage_df)

# COMMAND ----------

# COMMAND ----------

# High-value match coverage matters more than total match coverage.

top_100_jtcg = (
    jtcg_matching_universe
    .filter(F.col("max_variant_price").isNotNull())
    .orderBy(F.desc("max_variant_price"))
    .limit(100)
    .select("justtcg_id")
    .distinct()
)

top_100_match_check = (
    top_100_jtcg.alias("t")
    .join(
        best_match_per_jtcg.select(
            "justtcg_id",
            "match_confidence",
            "match_score",
            "pokemontcg_card_id"
        ).alias("m"),
        on="justtcg_id",
        how="left"
    )
)

display(
    top_100_match_check
    .select(
        F.count("*").alias("top_100_records"),
        F.count("pokemontcg_card_id").alias("top_100_with_any_match"),
        F.sum(F.when(F.col("match_confidence") == "high", 1).otherwise(0)).alias("top_100_high_confidence"),
        F.sum(F.when(F.col("match_confidence").isin("high", "medium"), 1).otherwise(0)).alias("top_100_medium_or_high")
    )
)

# COMMAND ----------

# Match coverage

total_jtcg_records = jtcg_card_only.select("justtcg_id").distinct().count()
matched_jtcg_records = high_confidence_matches.select("justtcg_id").distinct().count()

total_ptcg_records = ptcg_cards.select("card_id").distinct().count()
matched_ptcg_records = high_confidence_matches.select("pokemontcg_card_id").distinct().count()

coverage_rows = [
    {
        "source": "JustTCG targeted non-sealed records",
        "total_records": total_jtcg_records,
        "high_confidence_matched_records": matched_jtcg_records,
        "high_confidence_match_rate": matched_jtcg_records / total_jtcg_records if total_jtcg_records else None,
    },
    {
        "source": "PokemonTCG full card records",
        "total_records": total_ptcg_records,
        "high_confidence_matched_records": matched_ptcg_records,
        "high_confidence_match_rate": matched_ptcg_records / total_ptcg_records if total_ptcg_records else None,
    },
]

coverage_df = spark.createDataFrame(coverage_rows)

display(coverage_df)

# COMMAND ----------


display(
    top_100_match_check
    .join(jtcg_matching_universe, on="justtcg_id", how="left")
    .orderBy(F.desc("max_variant_price"))
)

# COMMAND ----------


# Use this subset for joined-source analysis.

high_confidence_matches = (
    best_match_per_jtcg
    .filter(F.col("match_confidence") == "high")
)

display(
    high_confidence_matches
    .select(
        "justtcg_id",
        "justtcg_name",
        "justtcg_number",
        "justtcg_set_name",
        "justtcg_rarity",
        "max_variant_price",

        "pokemontcg_card_id",
        "pokemontcg_name",
        "pokemontcg_number",
        "pokemontcg_set_name",
        "pokemontcg_rarity",
        "artist",

        "match_score",
        "match_method",
        "set_name_distance",
        "rarity_distance"
    )
    .orderBy(F.desc("max_variant_price"))
    .limit(200)
)

# COMMAND ----------

# COMMAND ----------

# Use this subset for joined-source analysis.

high_confidence_matches = (
    best_match_per_jtcg
    .filter(F.col("match_confidence") == "high")
)

display(
    high_confidence_matches
    .select(
        "justtcg_id",
        "justtcg_name",
        "justtcg_number",
        "justtcg_set_name",
        "justtcg_rarity",
        "max_variant_price",

        "pokemontcg_card_id",
        "pokemontcg_name",
        "pokemontcg_number",
        "pokemontcg_set_name",
        "pokemontcg_rarity",
        "artist",

        "match_score",
        "match_method",
        "set_name_distance",
        "rarity_distance"
    )
    .orderBy(F.desc("max_variant_price"))
    .limit(200)
)

# COMMAND ----------


# These are important because they may need manual mapping.

unmatched_or_low_confidence = (
    best_match_per_jtcg
    .filter(~F.col("match_confidence").isin("high", "medium"))
)

display(
    unmatched_or_low_confidence
    .select(
        "justtcg_id",
        "justtcg_name",
        "justtcg_number",
        "justtcg_set_name",
        "justtcg_rarity",
        "query_text",
        "variant_price_count",
        "max_variant_price",
        "median_variant_price",
        "pokemontcg_card_id",
        "pokemontcg_name",
        "pokemontcg_set_name",
        "match_score",
        "match_confidence",
        "match_method"
    )
    .orderBy(F.desc("max_variant_price"))
    .limit(100)
)

# COMMAND ----------

# COMMAND ----------

# Valuable cards with weak/missing matches should be manually reviewed later.

MANUAL_REVIEW_PRICE_THRESHOLD = 50

manual_review_queue = (
    best_match_per_jtcg
    .filter(F.col("max_variant_price") >= MANUAL_REVIEW_PRICE_THRESHOLD)
    .filter(~F.col("match_confidence").isin("high"))
    .select(
        "justtcg_id",
        "justtcg_name",
        "justtcg_number",
        "justtcg_set_name",
        "justtcg_rarity",
        "query_text",
        "variant_price_count",
        "max_variant_price",

        "pokemontcg_card_id",
        "pokemontcg_name",
        "pokemontcg_number",
        "pokemontcg_set_name",
        "pokemontcg_rarity",
        "artist",

        "match_method",
        "match_score",
        "match_confidence",
        "set_name_distance",
        "rarity_distance"
    )
    .orderBy(F.desc("max_variant_price"))
)

print("Manual review queue rows:", manual_review_queue.count())

display(manual_review_queue)

# COMMAND ----------

# Match confidence distribution ----------

display(
    best_match_per_jtcg
    .groupBy("match_confidence")
    .agg(
        F.count("*").alias("records"),
        F.avg("max_variant_price").alias("avg_max_variant_price"),
        F.max("max_variant_price").alias("highest_max_variant_price")
    )
    .orderBy(F.desc("records"))
)

# COMMAND ----------

# COMMAND ----------

display(
    best_match_per_jtcg
    .groupBy("query_text", "match_confidence")
    .agg(
        F.count("*").alias("records"),
        F.max("max_variant_price").alias("max_price")
    )
    .orderBy("query_text", "match_confidence")
)

# COMMAND ----------

# COMMAND ----------

# Change this value to inspect a different Pokémon.

TARGET_QUERY = "Rayquaza"

display(
    best_match_per_jtcg
    .filter(F.lower(F.col("query_text")) == TARGET_QUERY.lower())
    .select(
        "justtcg_id",
        "justtcg_name",
        "justtcg_number",
        "justtcg_set_name",
        "justtcg_rarity",
        "max_variant_price",

        "pokemontcg_card_id",
        "pokemontcg_name",
        "pokemontcg_number",
        "pokemontcg_set_name",
        "pokemontcg_rarity",
        "artist",

        "match_method",
        "match_score",
        "match_confidence",
        "set_name_distance",
        "rarity_distance"
    )
    .orderBy(F.desc("max_variant_price"))
)

# COMMAND ----------

# COMMAND ----------

# This saves the best automatic match per JustTCG record.
# This is not a final approved source map yet.

WRITE_CANDIDATE_MAP = False

candidate_map_df = (
    best_match_per_jtcg
    .select(
        "justtcg_id",
        "justtcg_name",
        "justtcg_number",
        "justtcg_set_id",
        "justtcg_set_name",
        "justtcg_rarity",
        "query_text",
        "variant_price_count",
        "max_variant_price",
        "avg_variant_price",
        "median_variant_price",

        "pokemontcg_card_id",
        "pokemontcg_name",
        "pokemontcg_number",
        "pokemontcg_set_id",
        "pokemontcg_set_name",
        "pokemontcg_set_series",
        "pokemontcg_set_release_date",
        "pokemontcg_rarity",
        "artist",
        "image_small_url",
        "image_large_url",

        "match_method",
        "match_score",
        "match_confidence",
        "set_name_distance",
        "rarity_distance"
    )
    .withColumn("review_status", F.lit("not_reviewed"))
    .withColumn("created_at", F.current_timestamp())
)

if WRITE_CANDIDATE_MAP:
    (
        candidate_map_df
        .write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(CANDIDATE_MAP_TABLE)
    )

    print(f"Wrote candidate map table: {CANDIDATE_MAP_TABLE}")
else:
    print("Candidate map table not written. Set WRITE_CANDIDATE_MAP = True when ready.")

# COMMAND ----------

from pyspark.sql import functions as F

POKEMON_NAME = "Rayquaza"  # change this

ptcg_cards = spark.table("workspace.pokemon_market.silver_pokemontcg_cards")

display(
    ptcg_cards
    .filter(F.lower(F.col("card_name")).contains(POKEMON_NAME.lower()))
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
        "tcgplayer_url",
        "cardmarket_url",
        "image_small_url"
    )
    .orderBy(F.desc("set_release_date"), "set_name", "card_number")
)