# lanka-crop-yield

Predicting district-level yields of 17 field crops in Sri Lanka from official
statistics and seasonal weather.

## Dataset

4,147 records covering 17 crops, 25 districts and 16 seasons (Maha 2016/17 to
Yala 2024), compiled from Department of Census and Statistics PDF tables and
joined with Open-Meteo weather data.

**Published dataset and data card:** https://huggingface.co/datasets/Jalina/lanka-crop-yield

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Rebuild the dataset

```bash
python src/download.py   # source PDFs into data/raw
python src/extract.py    # area, production and yield
python src/weather.py    # add rainfall and temperature
```

## Sources

- Department of Census and Statistics, Sri Lanka: Statistical Abstract, tables 5.17 and 5.21
- Weather data by [Open-Meteo](https://open-meteo.com), CC BY 4.0
