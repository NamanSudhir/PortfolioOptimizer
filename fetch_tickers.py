import io
import pandas as pd
import requests

URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.nseindia.com/"}
r = requests.get(URL, headers=headers, timeout=30)
r.raise_for_status()
df = pd.read_csv(io.StringIO(r.text))
df.columns = [c.strip() for c in df.columns]
df.to_csv("nse_tickers.csv", index=False)
print(f"Saved {len(df)} rows to nse_tickers.csv")