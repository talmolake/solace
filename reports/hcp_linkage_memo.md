# Botswana food inflation and labour-market indicators
Team Solace | Exploratory historical linkage and conditional 2024 projection

> This analysis provides an exploratory Botswana-specific estimate of the association between food-price inflation and selected labour-market indicators. The results should not be interpreted as causal estimates.

## Objective and Botswana evidence

The analysis links the frozen Botswana food-CPI inflation history to seven official Statistics Botswana survey rounds: 2019-Q3, 2019-Q4, 2020-Q1, 2020-Q4, 2021-Q4, 2022-Q4 and 2023-Q3. It uses youth unemployment (ages 15-35) and the official labour-force participation rate (LFPR, ages 15+). The 15+ LFPR is a working-age measure and not an adult-only measure. No missing quarter is filled or interpolated.

## Method

For each observed round, monthly food inflation is averaged over the exact survey quarter and the exact previous quarter, using three months in every window. Two separate one-variable OLS equations are fitted: the prespecified primary equation uses previous-quarter inflation; the sensitivity equation uses same-quarter inflation. Pearson and Spearman correlations and seven leave-one-out refits accompany each primary fit. Coefficients were frozen before applying the approved 2024 food-inflation forecast.

## Historical association results (n=7)

| Indicator / specification | Inflation coefficient | p-value | R2 | Pearson r | Spearman rho |
|---|---:|---:|---:|---:|---:|
| Youth unemployment, previous quarter | 0.424 | 0.036 | 0.620 | 0.787 | 0.937 |
| Youth unemployment, same quarter | 0.407 | 0.090 | 0.468 | 0.684 | 0.883 |
| LFPR 15+, previous quarter | 0.187 | 0.108 | 0.434 | 0.658 | 0.342 |
| LFPR 15+, same quarter | 0.080 | 0.580 | 0.065 | 0.256 | 0.216 |

## Interpretation

Both primary coefficients are positive in this very small sample, but that pattern is an association, not evidence that food inflation causes labour-market changes. Leave-one-out coefficients remain positive: 0.316 to 0.489 for youth unemployment and 0.006 to 0.301 for LFPR. No one round reverses either direction. However, nominal 5% significance changes under omission, and removing 2023-Q3 nearly eliminates the LFPR coefficient; magnitude, p-values and intervals are therefore unstable. The rank association is strong for youth unemployment but much weaker for LFPR.

Sources: [Statistics Botswana QMTS Q4 2022](https://www.statsbots.org.bw/sites/default/files/Quarterly%20Multi-Topic%20Survey%20Quarter%204%2C%202022.pdf) (Tables 1.0 and 1.2b) and [Statistics Botswana QMTS Q3 2023](https://www.statsbots.org.bw/sites/default/files/Quarterly%20%20Multi-Topic%20Survey-%20%20Labour%20Force%20Module%20Q3%2C%202023%20.pdf) (Tables 1.0, 1.2b and YE2b).

<!-- PAGEBREAK -->

# Conditional 2024 projection and decision use

## Inflation path and primary projections

The approved monthly food-inflation forecast averages 9.615% in Q1, 8.534% in Q2, 7.613% in Q3 and 7.141% in Q4; the annual mean is 8.226%. The primary lag maps 2024-Q1 to observed 2023-Q4 inflation (6.627%), then maps Q2-Q4 to the preceding forecast quarter.

| 2024 quarter | Youth unemployment projection (95% mean CI) | LFPR 15+ projection (95% mean CI) |
|---|---:|---:|
| Q1 | 31.67% (29.72-33.62) | 60.21% (58.95-61.46) |
| Q2 | 32.94% (30.61-35.26) | 60.76% (59.27-62.26) |
| Q3 | 32.48% (30.35-34.61) | 60.56% (59.19-61.93) |
| Q4 | 32.09% (30.07-34.10) | 60.39% (59.10-61.68) |

The same-quarter sensitivity gives youth-unemployment projections of 32.86%, 32.42%, 32.05% and 31.86%, and LFPR projections of 60.41%, 60.32%, 60.25% and 60.21%. These are conditional scenario values, not observed 2024 HCP outcomes or policy targets. Prediction intervals are available in the machine-readable output and are wider than the mean-response intervals shown here.

## Botswana implications and adult-focused context

The equations can support scenario planning around labour-market monitoring when food-price pressure changes, but cannot isolate an inflation channel from growth, sectoral employment, policy, demographics or other drivers. Four available legal-adult observations are descriptive only: 18+ unemployment is 24.4%, 25.8%, 25.1% and 25.3%; derived 18+ LFPR is 65.5%, 64.2%, 64.4% and 68.7%. Derived from official Statistics Botswana population and labour-force counts. The latter is not a directly published rate.

## Limitations and policy relevance

- Statistical power is limited because n=7, survey rounds are irregular, quarters differ seasonally and COVID-era gaps interrupt the series.
- Omitted variables may account for the associations; p-values and intervals are unstable, and four 18+ observations cannot support strong inference.
- The forecast is conditional on historical relationships continuing. Unprecedented shocks may invalidate the projection.
- Use the results as a prompt for targeted monitoring and future data collection, not as a causal estimate or a stand-alone basis for intervention.

Evidence files: `hcp_regression_results.csv`, `hcp_correlation_results.csv`, `hcp_leave_one_out_results.csv`, `hcp_2024_quarterly_inflation.csv` and `hcp_2024_projections.csv`.
