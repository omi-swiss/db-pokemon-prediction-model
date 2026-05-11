# Databricks notebook source
import requests, json
from databricks.sdk.runtime import dbutils

api_key = dbutils.secrets.get(scope="pokemon-market", key="justtcg-api-key")

resp = requests.get(
    "https://api.justtcg.com/v1/cards",
    headers={"x-api-key": api_key},
    params={
        "game": "pokemon",
        "q": "Mew",
        "limit": 20,
        "offset": 0
    },
    timeout=60
)

print(resp.status_code)
print(resp.url)
resp.raise_for_status()

payload = resp.json()
print(json.dumps(payload, indent=2)[:5000])

# COMMAND ----------

import requests
import json
import uuid
import time
from datetime import datetime, UTC
from pyspark.sql import Row
from pyspark.sql import functions as F
from databricks.sdk.runtime import dbutils

# --------------------------------------------------
# Basic run configuration
# --------------------------------------------------

SOURCE_SYSTEM = "justtcg"
RUN_ID = str(uuid.uuid4())
INGESTED_AT_UTC = datetime.now(UTC).isoformat()

API_KEY = dbutils.secrets.get(scope="pokemon-market", key="justtcg-api-key")

BASE_URL = "https://api.justtcg.com/v1/cards"
HEADERS = {"x-api-key": API_KEY}

# Your JustTCG free tier currently allows max limit = 20
LIMIT = 20

# Start small to protect your daily API calls.
# 16 Pokemon * 3 pages = up to 48 calls.
MAX_PAGES_PER_QUERY = 2

# Small delay between requests
REQUEST_SLEEP_SECONDS = 7

# Bronze target table
BRONZE_TABLE = "workspace.pokemon_market.bronze_justtcg_target_pokemon_raw_v2"


# --------------------------------------------------
# Target Pokemon
# --------------------------------------------------

TARGET_POKEMON = [
    "Charizard",
    "Rayquaza",
    "Mew",
    "Mewtwo",
    "Gengar",
    "Lugia",
    "Umbreon",
    "Espeon",
    "Pikachu",
    "Tyranitar",
    "Giratina",
    "Greninja",
    "Groudon",
    "Kyogre",
    "Dialga",
    "Palkia",
]


# --------------------------------------------------
# Optional supplemental chase-form queries
# --------------------------------------------------
# These are not every possible combination.
# They are high-value forms that may be worth explicitly searching.
#
# Keep this list modest because every query consumes API calls.

SUPPLEMENTAL_QUERIES = [
    # Charizard chase forms
    "Charizard Gold Star",
    "Shining Charizard",
    "Charizard ex",
    "Charizard EX",
    "Charizard VMAX",
    "Charizard VSTAR",
    "Mega Charizard",
    "M Charizard",

    # Rayquaza chase forms
    "Rayquaza Gold Star",
    "Rayquaza ex",
    "Rayquaza EX",
    "Rayquaza VMAX",
    "Mega Rayquaza",

    # Mew / Mewtwo chase forms
    "Mew Gold Star",
    "Shining Mew",
    "Mew ex",
    "Mew EX",
    "Mewtwo Gold Star",
    "Shining Mewtwo",
    "Mewtwo ex",
    "Mewtwo EX",

    # Gengar / Lugia chase forms
    "Gengar VMAX",
    "Gengar ex",
    "Gengar EX",
    "Lugia ex",
    "Lugia EX",
    "Lugia VSTAR",

    # Eeveelution chase forms
    "Umbreon Gold Star",
    "Umbreon VMAX",
    "Umbreon ex",
    "Umbreon EX",
    "Espeon Gold Star",
    "Espeon VMAX",
    "Espeon ex",
    "Espeon EX",

    # Pikachu chase forms
    "Pikachu Gold Star",
    "Pikachu VMAX",
    "Pikachu ex",
    "Pikachu EX",

    # Other chase forms
    "Tyranitar ex",
    "Tyranitar EX",
    "Giratina VSTAR",
    "Giratina V",
    "Greninja ex",
    "Greninja EX",
    "Groudon ex",
    "Groudon EX",
    "Kyogre ex",
    "Kyogre EX",
    "Dialga VSTAR",
    "Palkia VSTAR",
]


# --------------------------------------------------
# Choose whether to include supplemental queries
# --------------------------------------------------
# Set this to False if you only want the 16 base Pokemon.
# Set this to True if you want base Pokemon + chase-form searches.

INCLUDE_SUPPLEMENTAL_QUERIES = False

if INCLUDE_SUPPLEMENTAL_QUERIES:
    SEARCH_QUERIES = TARGET_POKEMON + SUPPLEMENTAL_QUERIES
else:
    SEARCH_QUERIES = TARGET_POKEMON


# Remove duplicates while preserving order
seen = set()
SEARCH_QUERIES = [
    query for query in SEARCH_QUERIES
    if not (query.lower() in seen or seen.add(query.lower()))
]


# --------------------------------------------------
# Safety check for API usage
# --------------------------------------------------

estimated_max_calls = len(SEARCH_QUERIES) * MAX_PAGES_PER_QUERY

print(f"Run ID: {RUN_ID}")
print(f"Queries to run: {len(SEARCH_QUERIES)}")
print(f"Max pages per query: {MAX_PAGES_PER_QUERY}")
print(f"Estimated max API calls: {estimated_max_calls}")

if estimated_max_calls > 90:
    raise ValueError(
        f"Estimated API calls is {estimated_max_calls}, which is close to or above your daily limit. "
        "Reduce MAX_PAGES_PER_QUERY or set INCLUDE_SUPPLEMENTAL_QUERIES = False."
    )


# --------------------------------------------------
# Helper function
# --------------------------------------------------

def fetch_justtcg_page(query_text, offset, max_retries=5):
    """
    Calls one page of the JustTCG cards endpoint.

    Handles 429 Too Many Requests by waiting and retrying.
    """

    params = {
        "game": "pokemon",
        "q": query_text,
        "limit": 20,
        "offset": offset
    }

    for attempt in range(1, max_retries + 1):
        resp = requests.get(
            BASE_URL,
            headers=HEADERS,
            params=params,
            timeout=60,
        )

        print(f"status={resp.status_code}, url={resp.url}")

        if resp.status_code == 429:
            wait_seconds = 30 * attempt
            print(f"Rate limited. Waiting {wait_seconds} seconds before retry {attempt}/{max_retries}...")
            time.sleep(wait_seconds)
            continue

        resp.raise_for_status()
        payload = resp.json()
        return payload, resp.url

    raise RuntimeError(
        f"Failed after {max_retries} retries because of rate limiting: query={query_text}, offset={offset}"
    )


# --------------------------------------------------
# Main ingestion loop
# --------------------------------------------------

all_raw_rows = []
total_rows = 0
total_api_calls = 0

for query_text in SEARCH_QUERIES:
    print(f"\nStarting query: {query_text}")

    offset = 0
    page_num = 1

    while True:
        payload, request_url = fetch_justtcg_page(query_text=query_text, offset=offset)

        total_api_calls += 1

        data = payload.get("data", [])
        meta = payload.get("meta", {})
        metadata = payload.get("_metadata", {})

        count = len(data)

        print(
            f"query={query_text}, page={page_num}, offset={offset}, "
            f"rows={count}, hasMore={meta.get('hasMore')}"
        )

        if metadata:
            print(
                "API usage:",
                {
                    "apiDailyLimit": metadata.get("apiDailyLimit"),
                    "apiDailyRequestsUsed": metadata.get("apiDailyRequestsUsed"),
                    "apiDailyRequestsRemaining": metadata.get("apiDailyRequestsRemaining"),
                    "apiPlan": metadata.get("apiPlan"),
                }
            )

        if count == 0:
            break

        for record in data:
            all_raw_rows.append(
                Row(
                    source_system=SOURCE_SYSTEM,
                    endpoint="/v1/cards",
                    query_text=query_text,
                    request_url=request_url,
                    source_record_id=record.get("id"),
                    payload=json.dumps(record),
                    run_id=RUN_ID,
                    ingested_at=INGESTED_AT_UTC,
                )
            )

        total_rows += count

        # Stop this query after a safe page cap
        if page_num >= MAX_PAGES_PER_QUERY:
            print(f"Stopping query '{query_text}' after MAX_PAGES_PER_QUERY={MAX_PAGES_PER_QUERY}")
            break

        # Stop if the API says no more rows
        has_more = meta.get("hasMore", False)
        if not has_more:
            break

        offset += LIMIT
        page_num += 1

        time.sleep(REQUEST_SLEEP_SECONDS)


print("\nFinished targeted JustTCG Bronze pull.")
print(f"Total rows pulled: {total_rows}")
print(f"Total API calls used: {total_api_calls}")
print(f"Run ID: {RUN_ID}")


# --------------------------------------------------
# Write raw rows to Bronze
# --------------------------------------------------

if len(all_raw_rows) == 0:
    print("No rows returned. Nothing written to Bronze.")
else:
    raw_df = (
        spark.createDataFrame(all_raw_rows)
        .withColumn("ingested_at", F.to_timestamp("ingested_at"))
    )

    raw_df.write.format("delta").mode("append").saveAsTable(BRONZE_TABLE)

    print(f"Bronze raw write complete: {BRONZE_TABLE}")

# COMMAND ----------

