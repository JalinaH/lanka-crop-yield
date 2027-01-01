"""Download the DCS Statistical Abstract tables used in this project.

Table 5.17 = area cultivated (ha), Table 5.21 = production (tonnes).
Run: python src/download.py
"""
from pathlib import Path

import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
BASE = "https://www.statistics.gov.lk/abstract{year}/CHAP5/{table}{ext}"
# The 2019 and 2020 editions have no .pdf ending in their links.
EDITIONS = {2019: "", 2020: "", 2022: ".pdf", 2023: ".pdf", 2024: ".pdf", 2025: ".pdf"}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for year, ext in EDITIONS.items():
        for table in ("5.17", "5.21"):
            path = RAW / f"{year}_{table}.pdf"
            if path.exists():
                print("have", path.name)
                continue
            url = BASE.format(year=year, table=table, ext=ext)
            try:
                r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
                r.raise_for_status()
            except requests.RequestException as e:
                print("FAILED", url, e)
                continue
            if not r.content.startswith(b"%PDF"):
                print("NOT A PDF, open it in a browser and save it:", url)
                continue
            path.write_bytes(r.content)
            print("saved", path.name)


if __name__ == "__main__":
    main()
