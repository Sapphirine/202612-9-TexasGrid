# Data and model attributions

| Resource | Origin and terms |
|---|---|
| ERCOT market data | [Official market prices](https://www.ercot.com/mktinfo/prices). Public MIS files subject to ERCOT website terms. The 1,758 node reports (NP6-905-CD) for November 7-25 and December 7, 2026 were downloaded from the same ERCOT documents through the ERCOT Public API (apiexplorer.ercot.com), under its terms of use. Source URLs and hashes of the 17 bulk files are in data/source_manifest.json; node reports are kept under their ERCOT document IDs in data/raw/live/. |
| EIA-930 and EIA-860M | [U.S. Energy Information Administration](https://www.eia.gov/). U.S. government data, cited in the report. Monthly generator values are preliminary estimates. |
| Weather | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api). ERA5 reanalysis. Attribute Open-Meteo and the underlying Copernicus/ECMWF data. CC BY 4.0, academic noncommercial use. |
| Henry Hub | [EIA daily spot prices](https://www.eia.gov/dnav/ng/hist_xls/RNGWHHDd.xls). U.S. government data. |
| Local generator | [Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF). Apache 2.0. Q4_K_M weights. |
| CPU inference runtime | [llama.cpp](https://github.com/ggml-org/llama.cpp). MIT. The local runtime also includes its LLVM OpenMP license. |

Python package versions are frozen in requirements.txt. Their upstream licenses continue to apply. The local model weights and runtime are separate dependencies and are omitted from the source ZIP.
