import requests
import json
from databricks.sdk.runtime import dbutils

api_key = dbutils.secrets.get(scope="pokemon-market", key="justtcg-api-key")

url = "https://api.justtcg.com/v1/cards"
headers = {"x-api-key": api_key}
params = {"game": "Pokemon", "q": "151", "limit": 10}

resp = requests.get(url, headers=headers, params=params, timeout=30)
print(resp.status_code)
print(resp.url)
resp.raise_for_status()

payload = resp.json()
print(json.dumps(payload, indent=2)[:5000])
