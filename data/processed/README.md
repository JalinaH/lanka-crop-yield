---
license: other
license_name: see-licence-section
license_link: https://www.statistics.gov.lk
pretty_name: Sri Lanka District Crop Yields (2016/17 - 2024)
language:
- en
task_categories:
- tabular-regression
tags:
- agriculture
- sri-lanka
- crop-yield
- weather
- tabular
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files: lanka_crop_yield.csv
---

# Sri Lanka District Crop Yields (2016/17 - 2024)

Area, production and yield of 17 field crops other than paddy, for all 25
districts of Sri Lanka, with rainfall and temperature for each growing season.
The figures were published as separate PDF tables. This dataset extracts them,
corrects several misprints and joins them with weather data.

- **Records:** 4,147 (one per district, crop and season)
- **Period:** 16 seasons, Maha 2016/17 to Yala 2024
- **Code:** https://github.com/JalinaH/lanka-crop-yield

## Columns

| Column | Description |
|---|---|
| `year` | Harvest year (Maha 2016/17 is 2017) |
| `season` | Maha (September to March) or Yala (May to August) |
| `season_label` | Season as printed in the source, e.g. `2016/17` or `2017` |
| `district` | One of 25 administrative districts |
| `crop` | One of 17 crops |
| `area_ha` | Area cultivated, in hectares |
| `production_mt` | Production, in metric tons |
| `yield_t_ha` | `production_mt` / `area_ha` |
| `rain_mm` | Total rainfall in the season, in mm |
| `rainy_days` | Days with at least 1 mm of rain |
| `temp_mean_c` | Average daily mean temperature, in °C |
| `temp_max_c` | Average daily maximum temperature, in °C |

Crops: big onion, cowpea, gingelly, ginger, green chilli, green gram,
groundnut, kurakkan, maize, manioc, meneri, mustard, potato, red onion,
sorghum, sweet potato, turmeric.

## Sources

- **Area and production:** Department of Census and Statistics, Sri Lanka,
  *Statistical Abstract*, tables 5.17 and 5.21, editions 2019, 2020, 2022,
  2023, 2024 and 2025 (https://www.statistics.gov.lk).
- **Weather:** [Open-Meteo](https://open-meteo.com) historical weather API,
  CC BY 4.0, using one point per district (its main town).

## Processing

1. Text was extracted from 12 PDFs and split into seasons, crops and districts.
2. District values were added up and compared with the printed national totals.
3. Where editions overlap, the newest is used, except for the corrections below.
4. Rows are kept only if both area and production are above zero.
   No missing values were filled in.

**Corrections to the source**

- Maha 2021/22 production, first eight crops: the 2024 edition shows figures
  against the wrong district from Trincomalee down. The 2023 edition is used.
- Maha 2021/22 turmeric area: the 2024 and 2025 editions do not add up to the
  printed total. The 2023 edition is used.
- Yala 2023 gingelly: areas are printed against the wrong districts in every
  available edition, so these rows were removed.

## Limitations

- For 2016/17 to 2017/18, district values for some crops do not add up to the
  printed national total.
- A few source rows with blank cells could not be read reliably and were skipped.
- Yields from very small areas are unreliable because of rounding. 508 rows have
  an area under 5 ha.
- Some values look like errors in the source but were kept, such as green gram
  in Kandy, Yala 2018 (14.6 t/ha).
- Mannar yields in Maha 2023/24 are very low for most crops. It is not known
  whether this is a real loss or a reporting error.
- One weather point cannot represent a whole district, especially in the hills.
- The Mahaweli "H" area, listed separately in the source, is not included.

## Licence

The crop figures belong to the Department of Census and Statistics, Sri Lanka,
and no open licence was found for them. They are shared here for education and
research, with credit to the source. The weather data is from Open-Meteo under
CC BY 4.0. Check the department's terms before any commercial use.

## Citation

Gunathunga, G. A. J. H. (2027). *Sri Lanka District Crop Yields
(2016/17 - 2024)* [Data set]. Hugging Face.
