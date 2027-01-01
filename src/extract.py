"""Turn the DCS area and production PDFs into one tidy table.

Each PDF holds several seasons. Every season is split into two blocks
(grains and pulses, then roots and vegetables), and each block starts
with a "Sri Lanka" total row followed by 25 district rows.
Run: python src/extract.py
"""
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "crops.csv"

DISTRICTS = [
    "Colombo", "Gampaha", "Kalutara", "Kandy", "Matale", "Nuwara Eliya", "Galle",
    "Matara", "Hambantota", "Jaffna", "Mannar", "Vavuniya", "Mullaitivu",
    "Kilinochchi", "Batticaloa", "Ampara", "Trincomalee", "Kurunegala", "Puttalam",
    "Anuradhapura", "Polonnaruwa", "Badulla", "Monaragala", "Ratnapura", "Kegalle",
]
SPELLING = {"Monaragala": "Mon[ae]ragala"}  # spelled both ways in the PDFs
CROPS_1 = ["Kurakkan", "Maize", "Sorghum", "Meneri", "Green gram", "Cowpea",
           "Gingelly", "Groundnut"]
CROPS_2 = ["Manioc", "Sweet potato", "Potato", "Red onion", "Big onion",
           "Green chilli", "Mustard", "Ginger", "Turmeric"]

# First Maha season (starting year) in each edition and table.
FIRST_YEAR = {
    (2019, "5.17"): 2016, (2019, "5.21"): 2016, (2020, "5.17"): 2017, (2020, "5.21"): 2017,
    (2022, "5.17"): 2019, (2022, "5.21"): 2019, (2023, "5.17"): 2020, (2023, "5.21"): 2020,
    (2024, "5.17"): 2021, (2024, "5.21"): 2021, (2025, "5.17"): 2021, (2025, "5.21"): 2022,
}
# Misprint: from Trincomalee down, this block shows the neighbouring
# district's figures. The 2023 edition has the correct values.
SKIP = {(2024, "5.21", "2021/22", 1)}
SKIP_CROPS = {
    # Areas do not add up to the printed total. The 2023 edition does.
    (2024, "5.17", "2021/22", "Turmeric"), (2025, "5.17", "2021/22", "Turmeric"),
    # Areas are printed against the wrong districts (Anuradhapura, the main
    # growing area, shows 4 ha) and no edition has a correct version.
    (2024, "5.17", "2023", "Gingelly"), (2025, "5.17", "2023", "Gingelly"),
}

VALUES = r"\s+([\d,.\-–\s]+)$"


def to_number(text):
    if text in {"-", "–", ".."}:
        return 0.0
    if re.fullmatch(r"\d{1,3}(,\d{3})*(\.\d+)?|\d+(\.\d+)?", text):
        return float(text.replace(",", ""))
    return None


def page_lines(page):
    """Read a page as text lines.

    The older PDFs contain stray spaces inside numbers ("1 86" for 186), so
    drop the space characters and split words by the gaps between letters.
    """
    page = page.filter(lambda o: not (o["object_type"] == "char" and o["text"].isspace()))
    return (page.extract_text(x_tolerance=1.5) or "").splitlines()


def read_blocks(lines):
    """Return [(total row, {district: values})] in page order."""
    blocks = []
    for line in lines:
        line = line.strip()
        total = re.search("Sri Lanka" + VALUES, line)
        if total:
            blocks.append((total[1].split(), {}))
            continue
        if not blocks:
            continue
        for name in DISTRICTS:
            row = re.search(r"\b" + SPELLING.get(name, name) + VALUES, line)
            if row:
                blocks[-1][1][name] = row[1].split()
                break
    return blocks


def parse(lines, edition, table):
    """Return (records, warnings) for one PDF."""
    records, warnings = [], []
    blocks = read_blocks(lines)
    if not blocks or len(blocks) % 4:
        warnings.append(f"{edition} {table}: found {len(blocks)} blocks, expected a multiple of 4")
    first = FIRST_YEAR[edition, table]
    width_1 = 8
    for i, (total, rows) in enumerate(blocks):
        part = i % 2 + 1
        season_no = i // 2
        year = first + season_no // 2 + 1  # harvest year
        season = "Maha" if season_no % 2 == 0 else "Yala"
        label = f"{year - 1}/{str(year)[2:]}" if season == "Maha" else str(year)
        where = f"{edition} {table} {season} {label} part {part}"

        width = Counter(map(len, rows.values())).most_common(1)[0][0] if rows else len(total)
        if part == 1:
            width_1 = width
            crops = CROPS_1[:width]
        else:  # in some Yala tables groundnut moves to the second block
            crops = (CROPS_1[width_1:] + CROPS_2)[:width]
        if (edition, table, label, part) in SKIP:
            continue

        sums = [0.0] * len(crops)
        complete = True
        for name in DISTRICTS:
            values = [to_number(v) for v in rows.get(name, [])]
            if len(values) != len(crops) or None in values:
                warnings.append(f"{where}: check {name}, got {rows.get(name)}")
                complete = False
                continue
            for j, (crop, value) in enumerate(zip(crops, values)):
                sums[j] += value
                if (edition, table, label, crop) in SKIP_CROPS:
                    continue
                records.append((year, season, label, name, crop, table, edition, value))

        # District figures should add up to the printed national total.
        if complete and len(total) == len(crops):
            for crop, printed, added in zip(crops, map(to_number, total), sums):
                if printed is not None and abs(printed - added) > max(5, 0.01 * printed):
                    warnings.append(f"{where}: {crop} total {printed:.0f}, districts add to {added:.0f}")
    return records, warnings


def combine(records):
    """Keep the newest edition of each figure, join area and production."""
    df = pd.DataFrame(records, columns=["year", "season", "season_label", "district",
                                        "crop", "table", "edition", "value"])
    keys = ["year", "season", "season_label", "district", "crop"]
    df = df.sort_values("edition").drop_duplicates(keys + ["table"], keep="last")
    wide = df.pivot(index=keys, columns="table", values="value").reset_index()
    wide = wide.rename(columns={"5.17": "area_ha", "5.21": "production_mt"})
    wide.columns.name = None
    wide = wide[(wide.area_ha > 0) & (wide.production_mt > 0)].copy()
    wide["yield_t_ha"] = (wide.production_mt / wide.area_ha).round(3)
    return wide.reset_index(drop=True)


def main():
    import pdfplumber

    records, warnings = [], []
    for edition, table in FIRST_YEAR:
        path = RAW / f"{edition}_{table}.pdf"
        if not path.exists():
            warnings.append(f"missing file: {path.name}")
            continue
        with pdfplumber.open(path) as pdf:
            lines = [line for page in pdf.pages for line in page_lines(page)]
        found, problems = parse(lines, edition, table)
        print(f"{path.name}: {len(found)} values, {len(problems)} warnings")
        records += found
        warnings += problems

    print("\n".join(warnings))
    if not records:
        raise SystemExit("No data extracted")
    df = combine(records)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df)} rows, {df.season_label.nunique()} seasons, to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
