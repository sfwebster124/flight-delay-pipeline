# U.S. Flight Delay Data Pipeline

This project builds a reproducible modeling dataset for U.S. domestic flight delay prediction using official U.S. government sources only:

- BTS TranStats Reporting Carrier On-Time Performance (1987-present)
- NOAA NCEI Global Hourly / ISD station data via the official Access Data Service
- NOAA `isd-history.csv` station metadata for airport-to-station mapping

## Purpose

The pipeline downloads monthly BTS on-time performance files for a requested date range, maps airports to NOAA hourly weather stations, downloads historical hourly weather for origin and destination airports, joins the weather to scheduled flight times, engineers leakage-safe features, and writes a modeling-ready dataset.

## Official Data Sources

### BTS flights

- Dataset page: `https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ`
- Monthly pre-zipped files directory: `https://transtats.bts.gov/PREZIP/`
- File pattern used by the pipeline:
  `On_Time_Reporting_Carrier_On_Time_Performance_1987_present_<YEAR>_<MONTH>.zip`

### NOAA weather

- Access Data Service API: `https://www.ncei.noaa.gov/access/services/data/v1`
- Global Hourly / ISD product page: `https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database`
- Station metadata used for mapping: `https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv`

Note: NOAA describes ISD / Global Hourly as superseded by GHCNh, but the Access Data Service path above remains an official NOAA source for historical hourly station observations and is appropriate for this pipeline.

## Project Files

- `config.py`: shared configuration, path handling, HTTP retries, and helper utilities
- `bts_downloader.py`: BTS monthly download and schema normalization
- `station_mapper.py`: airport-to-NOAA station mapping and cached station metadata
- `noaa_downloader.py`: NOAA hourly download, parsing, and cleaning
- `build_features.py`: timestamp handling, weather joins, feature engineering, and quality reporting
- `main.py`: CLI entrypoint

## Setup

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Optional: set `NOAA_TOKEN` if you later extend the code to use NOAA CDO endpoints. The current default pipeline uses the token-free NOAA Access Data Service and does not require the token.

PowerShell example:

```powershell
$env:NOAA_TOKEN="your_token_here"
```

## Run

Windows example:

```powershell
python main.py `
  --start-year 2024 `
  --start-month 1 `
  --end-year 2024 `
  --end-month 3 `
  --output-dir data_output `
  --airlines AA,DL,UA `
  --origin-airports ORD,DFW,ATL
```

Linux/macOS example:

```bash
python main.py \
  --start-year 2024 \
  --start-month 1 \
  --end-year 2024 \
  --end-month 3 \
  --output-dir data_output \
  --airlines AA,DL,UA \
  --origin-airports ORD,DFW,ATL
```

### CLI options

- `--start-year`, `--start-month`: inclusive start month
- `--end-year`, `--end-month`: inclusive end month
- `--output-dir`: root output directory
- `--airlines`: optional comma-separated carrier filter
- `--origin-airports`: optional comma-separated origin airport filter
- `--filter-start-date`: optional post-download flight-date filter, `YYYY-MM-DD`
- `--filter-end-date`: optional post-download flight-date filter, `YYYY-MM-DD`
- `--overwrite`: redownload and rebuild cached outputs

## Outputs

The pipeline writes:

- `raw/bts/`: raw monthly BTS ZIP files
- `raw/bts/extracted/`: extracted BTS CSV files
- `raw/noaa/<station_id>/`: raw NOAA station-year JSON payloads
- `cache/noaa_isd_history.csv`: NOAA station metadata cache
- `processed/flights_combined.parquet`
- `processed/airport_station_mapping.parquet`
- `processed/weather_hourly.parquet`
- `processed/modeling_dataset.parquet`
- `reports/data_quality_report.md`

## Feature Notes

The final modeling dataset includes:

- Core flight descriptors: carrier, route, origin, destination, schedule timing, distance
- Delay targets: `dep_delayed_15`, `arr_delayed_15`, raw delay minutes
- Leakage-safe historical aggregates computed only from prior flights in time order
- Previous-leg delay features using `Tail_Number` when available
- Weather features for both origin and destination based on the most recent hourly NOAA observation within a three-hour tolerance

## Data Quality Checks

The report includes:

- duplicate flight count
- malformed scheduled times
- missing delay shares
- missing weather mappings
- weather join coverage
- target class balance
- summary statistics by carrier and airport

## Known Limitations

- Airport-to-station mapping relies primarily on NOAA station metadata fields such as ICAO and CALL sign. Coverage is strong for most large U.S. airports, but some airports may remain unmatched or low-confidence without adding an airport reference table from another official source.
- Weather parsing uses NOAA Global Hourly compound columns that are common across station files, but some stations omit certain variables.
- Scheduled arrival UTC timestamps are inferred from destination local time and may require refinement for unusual overnight or irregular schedule cases.
- Very large date ranges can take substantial time and disk space because BTS files and hourly weather are both cached locally.
