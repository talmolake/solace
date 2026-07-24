# Botswana HCP evidence

This directory separates reviewed human-capital proxy (HCP) evidence from the frozen monthly forecasting dataset. None of these indicators is merged into or used to refit the food-inflation model.

`HCP_Workbook.xlsx` is the approved, manually reviewed source workbook. `botswana_hcp_primary.csv` contains the seven official survey observations used for the two exploratory regressions. `botswana_hcp_supporting.csv` contains four-period descriptive context only. `hcp_source_provenance.csv` records definitions, tables, page references, official URLs, analytical roles and limitations.

The primary series is intentionally irregular: 2019-Q3, 2019-Q4, 2020-Q1, 2020-Q4, 2021-Q4, 2022-Q4 and 2023-Q3. Missing survey quarters are not interpolated. The seven-observation primary models use youth unemployment (ages 15-35) and labour-force participation (ages 15+). The 15+ measure is a working-age measure and is never described as adult-only.

The 18+ labour-force participation series is descriptive only and is calculated as `labour_force_18_plus / population_18_plus * 100`. Derived from official Statistics Botswana population and labour-force counts. It is not a published rate and has only four observations.

## Source verification

- Approved workbook SHA-256: `0abaedb4db9b5f8e83e9a612125ef6509c2f07b9abf23d3d711402d1c3e392ad`.
- User-provided Q3 2023 Statistics Botswana PDF SHA-256: `780188aaf21ef6bf9ca87a125cef22dd5ae80a35eac3240b5cb8f43bc047a964`.
- User-provided indicator extract SHA-256: `1d9c3458c17d7be0bfb7a0421709d8b2612e5e8d35086017a93abe484917962d`; its four headline periods match the workbook.
- User-provided provenance extract SHA-256: `cded75d8f0970230cacc036508d8a579114cfe26da498677e67aa0690074e4f5`; its explicitly prohibited 2024 HCP observation is excluded from every canonical table, regression and projection.
- Official sources: Statistics Botswana, *Quarterly Multi-Topic Survey: Quarter 4, 2022* (Tables 1.0 and 1.2b) and *Quarterly Multi-Topic Survey—Labour Force Module Q3, 2023* (Tables 1.0, 1.2b and YE2b). Page references are recorded in the provenance CSV.

The Q3 2023 report records survey evidence ending in September 2023. Its publication timing is not treated as a 2024 HCP observation, forecast input, tuning signal or hidden validation result.

Running `python models/hcp_linkage.py` validates these canonical values, rebuilds the inflation alignment, statistics, projections and figures, and refuses any primary HCP period after 2023-Q4. The workbook itself is retained as source evidence; reusable transformations live in the Python module.
