from databricks.sdk.runtime import dbutils

pokemontcg_api_key = dbutils.secrets.get(scope="pokemon-market", key="pokemontcg-api-key")
justtcg_api_key = dbutils.secrets.get(scope="pokemon-market", key="justtcg-api-key")
psa_api_token = dbutils.secrets.get(scope="pokemon-market", key="psa-api-token")

print("all secrets loaded")
