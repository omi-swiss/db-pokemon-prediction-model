# Databricks notebook source
# Import the library used to make HTTP requests to the API
import requests

# Import json so we can convert Python dictionaries into JSON strings
import json

# Import uuid so each ingestion run gets a unique ID
import uuid

# Import time so we can pause briefly between API page requests
import time

# Import datetime so we can stamp when this ingestion happened
from datetime import datetime

# Row lets us build Spark rows manually before converting them into a DataFrame
from pyspark.sql import Row

# Spark SQL functions, used here for casting ingested_at into a timestamp
from pyspark.sql import functions as F

# dbutils gives access to Databricks utilities, including secrets
from databricks.sdk.runtime import dbutils

# DatabricksSession is how we create a Spark session when working from VS Code / Databricks Connect
from databricks.connect import DatabricksSession


# Create or reuse the Spark session
# This is what lets us build Spark DataFrames and write to Delta tables
spark = DatabricksSession.builder.getOrCreate()

# Label for where this data came from
# Useful later if you ingest from multiple sources
SOURCE_SYSTEM = "pokemontcg"

# Create a unique ID for this run
# Every record written in this batch will share the same run_id
RUN_ID = str(uuid.uuid4())

# Store the current UTC timestamp as a string
# This marks when this full ingestion run started
INGESTED_AT_UTC = datetime.utcnow().isoformat()


# ----------------------------
# Authentication / API setup
# ----------------------------

# Pull the Pokémon TCG API key securely from Databricks secrets
# This avoids hardcoding your API key in the script
API_KEY = dbutils.secrets.get(scope="pokemon-market", key="pokemontcg-api-key")

# Base endpoint for the card API
BASE_URL = "https://api.pokemontcg.io/v2/cards"

# Send the API key in the request headers
HEADERS = {"X-Api-Key": API_KEY}


# ----------------------------
# Field selection
# ----------------------------

# The Pokémon TCG API supports "select", which lets you choose
# only the fields you want returned.
#
# That is useful because:
# - it reduces noise
# - it reduces response size
# - it keeps your raw JSON a little cleaner
#
# For now you're keeping:
# - card identity
# - artist
# - rarity
# - set info
# - image
# - TCGplayer pricing info
# - Cardmarket pricing info
SELECT_FIELDS = "id,name,number,artist,rarity,set,images,tcgplayer,cardmarket"

# Maximum number of records to request per page
PAGE_SIZE = 250


# ----------------------------
# Variables used during pagination
# ----------------------------

# This will hold every raw record before writing to Spark
all_raw_rows = []

# Start on page 1
page = 1

# Running total of how many card records we pulled
total_rows = 0


# ----------------------------
# Pagination loop
# ----------------------------

# Keep calling the API page by page until it returns zero rows
while True:
    # Query parameters sent with the API request
    params = {"page": page, "pageSize": PAGE_SIZE, "select": SELECT_FIELDS}

    # Make the API request
    # timeout=60 means fail if the request hangs too long
    resp = requests.get(BASE_URL, headers=HEADERS, params=params, timeout=60)

    # If the request failed (4xx or 5xx), raise an error immediately
    resp.raise_for_status()

    # Convert the JSON response into a Python dictionary
    payload = resp.json()

    # The actual card records are in the "data" list
    # If "data" is missing for some reason, default to an empty list
    data = payload.get("data", [])

    # Count how many records came back on this page
    count = len(data)

    # Print progress so you can monitor the pull
    print(f"page={page}, rows={count}")

    # If no rows came back, we've reached the end of the dataset
    if count == 0:
        break

    # Save the fully resolved request URL for traceability/debugging
    request_url = resp.url

    # Loop through each card record returned by this page
    for record in data:
        # Build one raw Bronze row per card
        #
        # What you're storing:
        # - source system
        # - endpoint used
        # - exact request URL
        # - source record ID (card ID)
        # - full JSON payload as a string
        # - run ID
        # - ingestion timestamp
        all_raw_rows.append(
            Row(
                source_system=SOURCE_SYSTEM,
                endpoint="/v2/cards",
                request_url=request_url,
                source_record_id=record.get("id"),
                payload=json.dumps(record),
                run_id=RUN_ID,
                ingested_at=INGESTED_AT_UTC,
            )
        )

    # Update the running total
    total_rows += count

    # Move to the next page
    page += 1

    # Small pause between requests so you're not hammering the API
    time.sleep(0.2)


# Print a summary when the loop is finished
print(f"Finished pull. Total rows: {total_rows}")
print(f"Run ID: {RUN_ID}")


# ----------------------------
# Convert Python rows into Spark DataFrame
# ----------------------------

# Turn the list of Row objects into a Spark DataFrame
# Then cast ingested_at from string -> timestamp
raw_df = spark.createDataFrame(all_raw_rows).withColumn("ingested_at", F.to_timestamp("ingested_at"))


# ----------------------------
# Write to Bronze Delta table
# ----------------------------

# Write the raw data to a Delta table in the workspace catalog / bronze schema
#
# mode("append") means:
# - do not overwrite old data
# - add this new ingestion run as more rows
#
# This is what you want for Bronze raw history
raw_df.write.format("delta").mode("append").saveAsTable("workspace.pokemon_market.bronze_pokemontcg_cards_raw_v2")

# Confirm success
print("Bronze raw write complete.")

# COMMAND ----------

row = spark.table("workspace.pokemon_market.bronze_pokemontcg_cards_raw_v2").limit(1).collect()[0]
print(row["payload"][:3000])