import requests
import json
from databricks.sdk.runtime import dbutils


api_key = dbutils.secrets.get(scope="pokemon-market", key="pokemontcg-api-key")

url = "https://api.pokemontcg.io/v2/cards"
params = {"pageSize": 2, "select": "id,name,number,artist,rarity,set,images,tcgplayer,cardmarket"}
headers = {"X-Api-Key": api_key}

resp = requests.get(url, headers=headers, params=params, timeout=30)
print(resp.status_code)
print(resp.url)

data = resp.json()["data"]
print(json.dumps(data[:2], indent=2))
