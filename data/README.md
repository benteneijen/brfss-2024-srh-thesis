# BRFSS data (not included)

Download the 2024 BRFSS SAS Transport file (`LLCP2024.XPT`) and the 2024 codebook from the CDC:
<https://www.cdc.gov/brfss/annual_data/annual_2024.html>

Place them here as:

```text
data/LLCP2024.XPT
data/codebook/USCODE24_LLCP_082125.HTML
```

The file used for the thesis had SHA-256 `7d53cf088f858e02bcc029a51cf0408cc68f40a0ebeb02a3c0f73058aab36b1c`, 457,670 respondents, and 301 variables. The `data` stage of `pipeline/thesis_pipeline.py` checks the checksum before running.

The raw file and all respondent-level derivatives are excluded from this repository.
