# Open Econometric Systems (OES)

A free, open-source econometric workspace. It runs every model of the research guides on
[tuhingm.github.io/almamun](https://tuhingm.github.io/almamun/) — time series, panel data, causal inference and
machine learning — plus Bayesian VARs and Markov-switching models, on the user's own data, **inside the browser**. Nothing is installed and the data never leave the
user's computer.

**Use it:** <https://tuhingm.github.io/almamun/oes/>

## Models (253)

Every econometrics model (221) and every Statistics Division procedure (32) runs the full chain a paper reports, with every table labelled by its step: pre-tests, specification, estimation, diagnostics and robustness.

### Econometrics (221)

| Group | Models |
|---|---|
| Time series (59) | OLS with diagnostics · ARDL bounds test · Nonlinear ARDL (NARDL) · Vector autoregression (VAR) · Vector error correction (VECM) · 2SLS and GMM · Local projections (impulse responses) · Structural VAR (SVAR) · Structural breaks (Bai-Perron) · Threshold regression (TAR / SETAR) · Smooth-transition regression (LSTAR / ESTAR) · ARIMA / SARIMA with forecast evaluation · GARCH, GJR and EGARCH volatility models · Quantile regression (growth at risk) · Cointegration tests (Engle-Granger, Johansen, Gregory-Hansen) · Wavelet coherence · Unit-root and stationarity tests (ADF, DF-GLS, PP, KPSS, Zivot-Andrews) · Unobserved components: trend-cycle decomposition (with HP and Hamilton filters) · Forecast comparison (rolling forecasts, Diebold-Mariano tests) · Connectedness and spillovers (Diebold-Yilmaz) · Granger causality in levels (Toda-Yamamoto) · Seasonal decomposition and adjustment (STL) · Long memory (GPH and local Whittle fractional integration) · Factor model (principal components, Bai-Ng number of factors) · Spectral analysis (cycles, coherence) · Time-varying-parameter regression (Kalman filter) · Quantile ARDL (QARDL) · Quantile-on-quantile regression · Fourier cointegration test (Tsong et al.) · Proxy SVAR workflow (external instrument) · Long-run and max-share SVAR workflow (Blanchard-Quah, Uhlig, news shocks) · LP-IV and smooth local projections workflow · Quantile VAR and quantile local projections workflow · Asymmetric causality workflow (Hatemi-J) · Frequency-domain and time-varying Granger causality workflow · Dynamic factor nowcasting workflow (mixed frequency, news decomposition) · MIDAS regression workflow · Natural rate of interest workflow (Holston-Laubach-Williams) · Trend inflation workflow (UC-SV, Stock-Watson) · Output gap workflow (Beveridge-Nelson filter, Kamber-Morley-Wong) · Business-cycle regimes workflow (Markov-switching dynamic factor model) · Nonlinear unit-root workflow (KSS and Fourier KSS) · Threshold cointegration workflow (Enders-Siklos, Hansen-Seo) · Bootstrap ARDL bounds test and dynamic simulation workflow · TVP-VAR connectedness · Cross-quantilogram · Threshold VAR with an endogenous threshold · Cointegration with multiple structural breaks workflow (Maki, Kejriwal-Perron) · Seasonal unit roots and seasonal cointegration workflow (HEGY, Canova-Hansen, EGHL) · Density forecast evaluation workflow (log score, CRPS, PIT, pooling) · Real-time data and revisions workflow (news vs noise, real-time forecasting) · Exchange-rate forecasting against the random walk workflow (Meese-Rogoff, Clark-West) · Hybrid New Keynesian Phillips curve workflow (GMM, weak identification, slope stability) · Taylor rule workflow (real-time data, interest smoothing, GMM, regimes) · Fiscal multipliers workflow (Blanchard-Perotti, anticipated shocks, state dependence) · Fiscal reaction function and debt sustainability workflow (Bohn test, fiscal fatigue, fiscal space) · High-frequency monetary policy surprises workflow (policy factor, information effects, sign-restricted split) · Oil-market SVAR workflow (supply, demand and risk shocks; sign and elasticity restrictions) · Entropic tilting workflow (density forecasts tilted to factor-model moments, log score and CRPS tests) |
| Panel data (34) | Pooled OLS · Fixed effects · Random effects · Panel in first differences · Fixed effects with Driscoll-Kraay errors · Panel-corrected standard errors (PCSE, Beck-Katz) · Feasible GLS (Parks-Kmenta) · Difference GMM (Arellano-Bond) · Mean group and CCE mean group · Panel ARDL: PMG, MG and DFE · Cross-sectionally augmented ARDL (CS-ARDL) · Panel local projections · Panel threshold regression (Hansen) · Hausman-Taylor estimator (endogenous and time-invariant regressors) · Panel unit-root tests (Levin-Lin-Chu type, IPS, Fisher, Hadri) · Panel Granger causality (Dumitrescu-Hurlin) · Correlated random effects (Mundlak) and robust Hausman test · Interactive fixed effects (Bai 2009): common factors with unit-specific loadings · Two-way fixed effects: clustering, wild bootstrap, placebo · Dynamic panel threshold regression · Panel cointegration tests (Kao, Westerlund-type, CIPS) · Panel quantile regression (pooled, Canay, MM-QR) · Spatial panel models (SAR, SEM, SDM) · System GMM (Blundell-Bond) · Augmented mean group (AMG) · Panel FMOLS and CCR (group-mean, Pedroni) · Global VAR (GVAR) · Panel NARDL workflow (asymmetric pooled mean group) · Panel smooth transition regression workflow (PSTR) · Early-warning system for crises workflow (signals, logit, thresholds, AUROC, out of sample) · Grouped fixed effects workflow (Bonhomme-Manresa latent groups) · Dynamic panel bias correction workflow (Nickell, bias-corrected LSDV, half-panel jackknife, GMM) · Panel VECM workflow (panel unit roots, Larsson-Lyhagen-Lothgren rank test, Breitung two-step long run) · Climate damage function workflow (weather and growth, optimum temperature, growth versus level effects) |
| Causal inference (27) | Difference-in-differences · Staggered DiD (Callaway-Sant'Anna) · Interrupted time series · Instrumental variables (2SLS) · Regression discontinuity · Synthetic control · Generalized synthetic control · Event study (Sun-Abraham) with pre-trend sensitivity · Synthetic difference-in-differences · Matching, IPW and doubly robust estimation · Shift-share (Bartik) instrumental variables · Weak-instrument-robust IV inference (AR, LM, CLR, LIML) · Randomised experiments: balance, adjustment, randomisation inference, power · Causal mediation analysis (ACME, ADE, sensitivity) · Lee bounds for sample selection and attrition · Distributional effects: quantile treatment effects and KS tests · DiD with a non-binary treatment workflow (de Chaisemartin-D'Haultfoeuille DID(l), two-way FE weights) · Fuzzy DiD and changes-in-changes workflow (Wald-DiD, Athey-Imbens CiC, quantile effects) · Difference-in-discontinuities workflow (two jumps, density and covariate checks, placebo cutoffs) · G-methods workflow (IP-weighted marginal structural model, g-formula, g-estimation, AIPW) · LATE diagnostics workflow (IV validity test, strata, compliers, kappa weights) · Many-instrument IV workflow (LIML, Fuller, JIVE, split-sample, post-lasso, Bekker standard errors) · Plausibly exogenous IV and omitted-variable sensitivity workflow (Conley-Hansen-Rossi, Oster, Cinelli-Hazlett) · Marginal treatment effects workflow (local IV, ATE/ATT/ATU, policy-relevant effects) · Augmented synthetic control with staggered adoption workflow (partial pooling, ridge augmentation, jackknife) · Dose-response with the generalized propensity score workflow (Hirano-Imbens, stabilised IPW, subclassification) · IV quantile regression workflow (Chernozhukov-Hansen inverse QR, complier quantile effects) |
| Machine learning (22) | LASSO · Ridge · Elastic net · Random forest · XGBoost · Support vector regression (SVR) · Kernel regularized least squares (KRLS) · Double ML: partially linear model · Double ML: interactive model (binary treatment) · Double ML: partially linear IV · Causal forest (heterogeneous effects) · Classification: logit, L1 logit, random forest, boosting (ROC, calibration) · Interpreting a machine-learning model (importance, partial dependence, interactions) · Stacking: the super learner · Heterogeneous effects in experiments: BLP, GATES and CLAN · Double-selection LASSO (post-double-selection inference) · Clustering: k-means, Gaussian mixture and Ward (number of clusters, stability) · Neural network regression (multilayer perceptron, early stopping, ensemble) · BART workflow (Bayesian additive regression trees, causal BART and ps-BART treatment effects) · Policy learning workflow (doubly robust scores, shallow treatment rules, cross-validated policy value) · Conformal prediction workflow (split conformal, conformalized quantile regression, jackknife+, CV+) · Text as data workflow (latent Dirichlet allocation, held-out perplexity, dictionary sentiment) |
| Bayesian (19) | Bayesian linear regression · Bayesian VAR (Minnesota, Normal-Wishart, ...) · Factor-augmented VAR (FAVAR) · Mean-adjusted (steady-state) BVAR · Panel VAR (6 estimators) · Time-varying parameter VAR (TVP-VAR) · Stochastic-volatility VAR (SV-VAR) · Mixed-frequency BVAR (monthly + quarterly) · Threshold VAR (Bayesian) · Bayesian local projections · Sign-restricted Bayesian VAR · Hierarchical panel regression · Bayesian model averaging (g-prior, PIPs, MC3) · Bayesian logit and probit (MCMC, marginal effects) · Bayesian shrinkage regression (horseshoe, lasso, ridge priors) · Bayesian change points (exact posterior, regressions allowed) · Bayesian quantile regression (asymmetric Laplace) · Bayesian structural time series (local level / trend, seasonal, forecasts) · Bayesian count regression (Poisson, negative binomial) |
| Markov switching (7) | Markov-switching regression · Markov-switching autoregression (Hamilton) · Markov-switching VAR · Markov-switching panel VAR · Markov switching with time-varying probabilities · Bayesian Markov-switching regression (Gibbs sampler) · Markov chain transition model (Bayesian, stationary distribution, mobility) |
| Microeconometrics (17) | Logit and probit (binary outcome) · Ordered logit and probit (ordinal outcome) · Multinomial logit (unordered outcome) · Tobit (censored outcome) · Heckman sample-selection model · Poisson and negative-binomial regression (counts) · Zero-inflated and hurdle count models · Generalized linear model (fractional, gamma, quasi-likelihood) · Systems of equations: SUR and three-stage least squares · Panel logit and probit (pooled, random effects, fixed effects) · IV probit and control function (endogenous regressors in a binary model) · Conditional and mixed logit (discrete choice among alternatives) · Gap decomposition workflow (Oaxaca-Blinder, reweighting, RIF quantile decomposition) · Recursive bivariate probit workflow (binary outcome, binary endogenous regressor) · Double-hurdle workflow (tobit, Cragg hurdles, independent and dependent double hurdles) · Inequality and poverty workflow (Gini, GE and Atkinson indices, FGT, decompositions, dominance) · Latent class count workflow (finite mixture of negative binomial regressions, Deb-Trivedi) |
| Finance (16) | Factor-pricing regressions (CAPM, multi-factor) and the GRS test · Value at risk and expected shortfall with backtests · Dynamic conditional correlation (DCC-GARCH) · Portfolio optimisation: minimum variance, maximum Sharpe, risk parity · Volatility forecast evaluation (QLIKE, Mincer-Zarnowitz, Diebold-Mariano) · Explosive bubble tests (SADF, GSADF) and date-stamping · Nelson-Siegel yield curve: level, slope and curvature factors · Realized volatility workflow (HAR, HAR-J/CJ, HARQ) · Jump detection workflow (Barndorff-Nielsen-Shephard, Lee-Mykland) · Bayesian stochastic volatility with leverage workflow · GARCH-MIDAS workflow (macro drivers of long-run volatility) · Term premium workflow (Adrian-Crump-Moench) · Return predictability workflow (Stambaugh bias, Amihud-Hurvich, IVX Wald, out-of-sample R2) · Fama-MacBeth workflow (two-pass risk premia, Shanken standard errors, pricing-error tests) · Systemic risk workflow (CoVaR and Delta-CoVaR by quantile regression, marginal expected shortfall) · Consumption CAPM workflow (Hansen-Singleton GMM, S-sets, linear SDF, Hansen-Jagannathan bound and distance) |
| Productivity and spatial (10) | Stochastic frontier analysis: technical efficiency · Data envelopment analysis: efficiency scores and peers · Malmquist productivity index: catch-up and frontier shift · Growth regressions: augmented Solow model and convergence · Production and cost functions: elasticities and returns to scale · Spatial regression: Moran's I, spatial lag and spatial error · Growth and development accounting workflow (TFP, Hall-Jones levels, success measures) · Panel stochastic frontier workflow (Pitt-Lee, Battese-Coelli 1992 and 1995, true fixed effects) · Convergence clubs workflow (Phillips-Sul log t test, clustering and merging) · Structural gravity workflow (PPML with exporter-year, importer-year and pair fixed effects) |
| Nonparametric and robust (8) | Kernel and local linear regression: bandwidth by cross-validation · Partially linear model (Robinson): parametric effects with a flexible control · Penalised splines and additive models (P-splines, GCV) · Robust regression: Huber, bisquare, LAD and MM estimators · Cluster-robust inference and the wild cluster bootstrap · Kernel density estimation: bandwidth selection and test of modes · Multiple testing: Bonferroni, Holm, Benjamini-Hochberg and q-values · Extreme value analysis: generalised Pareto tail, Hill estimator and return levels |

### Statistics Division (32)

| Group | Models |
|---|---|
| Analysis of variance (6) | One-way ANOVA · Two-way ANOVA · Repeated-measures ANOVA · Analysis of covariance (ANCOVA) · Multivariate ANOVA (MANOVA) · Multivariate ANCOVA (MANCOVA) |
| Nonparametric statistics (5) | Mann-Whitney U test · Wilcoxon signed-rank test · Kruskal-Wallis test · Friedman test · Kendall's tau correlation |
| Multivariate analysis (7) | Principal component analysis (PCA) · Exploratory factor analysis (EFA) · Confirmatory factor analysis (CFA) · Linear discriminant analysis (LDA) · Canonical correlation analysis (CCA) · Correspondence analysis (CA) · Structural equation model (SEM) |
| Survival analysis (5) | Kaplan-Meier estimator and log-rank test · Cox proportional hazards model · Accelerated failure time model · Fine-Gray competing-risks regression · Parametric survival (Weibull, exponential, log-normal) |
| Mixed-effects and longitudinal (4) | Linear mixed-effects model (LMM) · Generalised linear mixed model (GLMM) · Generalised estimating equations (GEE) · Intraclass correlation (ICC) and reliability |
| Resampling and simulation (3) | Bootstrap confidence intervals · Permutation tests · Power and sample-size analysis |
| Meta-analysis (2) | Fixed-effect meta-analysis · Random-effects meta-analysis |

## Paper workflows

The models named *workflow* run the whole chain of tests a paper using the method reports, on one dataset: pre-tests (descriptive statistics, unit roots and, where relevant, cointegration), specification (lag order, instrument strength, nonlinearity), the main estimation, diagnostics and robustness checks. Every table title starts with its step (`Step 1, pre-tests: ...` to `Step 5, robustness: ...`), so `oes.show(result, "Step 3")` prints one step.

The nine-stage workflows (modules `wf9_ts`, `wf9_macro`, `wf9_panel`, `wf9_causal`, `wf9_micro` and `wf9_more`) go further, from the research question to a reproducible results section: 1 research question and data design, 2 pre-estimation tests, 3 model selection, 4 estimation, 5 post-estimation diagnostics, 6 robustness, 7 extensions and interpretation, 8 paper kit (exhibits, method, results and limitations paragraphs, referee questions) and 9 reproducibility (example data, seed, replication script, package versions). Every test row carries a verdict and the rule that sends the user to the next stage, and table titles start with `Stage n, ...`, so `oes.show(result, "Stage 2")` prints one stage.

## Output

Every result carries, besides its coefficient and test tables:

- **Test reports**: each test with its null and alternative hypotheses, statistic, distribution and degrees of freedom, p-value, critical values at 10%, 5% and 1% and the decision; regression diagnostics in both F and Obs*R-squared form with the test equation; unit-root, cointegration and break tests with their own tabulated or simulated critical values.
- **Estimation statistics**: log likelihood, information criteria (per observation and total), R-squared or pseudo R-squared, dependent-variable moments, panel statistics (R-squared within/between/overall, obs per group, sigma_u, sigma_e, rho), equation statistics for systems and VARs, and the residual correlogram for time series.
- **Full output log** (`result['log']`): the whole output as plain text, as on the web page.

The Bayesian VARs follow the ECB's BEAR toolbox (Dieppe, Legrand and van Roye 2016). The Bayesian and Markov-switching
groups have their own guides on the website, [Bayesian Guide](https://tuhingm.github.io/almamun/bayesian-guide/) and
[Markov-Switching Guide](https://tuhingm.github.io/almamun/markov-guide/): one page per model, with pre-estimation tests,
estimation, convergence and regime checks, diagnostics, robustness and text for the paper.

DSGE models run in Dynare, not in the browser: the **DSGE Lab** (<https://tuhingm.github.io/almamun/oes/dsge/>) sends a `.mod` file to the `oes-dynare` service (GNU Octave + Dynare, see `oes-dynare/README.md`).

## How it works

```
oes-engine/oes_engine/     pure-Python estimators (NumPy, pandas, SciPy, statsmodels, scikit-learn, XGBoost)
        │  copied by tools/oes_sync.py in the website repository
        ▼
almamun/oes/               the web page; oes/worker.js runs the engine in Pyodide (Python compiled to WebAssembly)
```

The engine has one entry point, `oes_engine.run(model_id, csv_text, spec)`, which returns tables, summary
statistics, charts and notes in one format for every model. The same call works on a laptop:

```bash
git clone https://github.com/tuhingm/open-econometric-systems
pip install -e "open-econometric-systems/oes-engine[test]"
```

```python
import oes_engine
r = oes_engine.run("ardl", open("yield.csv").read(),
                   {"y": "yield_10y", "x": ["inflation", "gdp_growth", "unemployment"], "time": "date"})
print(r["summary"])
```

`oes_engine.catalog()` lists every model with its input fields and its guide example. Data operations (lags,
differences, logs, growth rates, cross-sectional demeaning, sample restriction) are passed as `spec["ops"]`.

## Testing

`oes-engine/tests/` (281 tests) checks that every model runs on its guide example and compares the
estimates with reference implementations and published results:

- OLS, VAR and VECM against statsmodels; 2SLS and GMM (all covariance options, Hansen J) against linearmodels;
- pooled OLS, fixed effects (one- and two-way; conventional, robust, clustered and Driscoll-Kraay errors), random
  effects and first differences against linearmodels, to its small-sample scaling;
- difference GMM against Arellano and Bond (1991); the ARDL bounds test and long-run coefficients against the guide;
- 2SLS (Card) and two-way fixed effects against linearmodels; DiD, double ML (PLR, IRM, IV), CS-ARDL and the causal
  forest on simulated data with known effects; LASSO and the XGBoost wrapper against scikit-learn and xgboost;
- Markov-switching regression and AR against Stata's `mswitch` manual and Hamilton (1989); the MS-VAR likelihood
  against statsmodels; BVARs against the OLS VAR (loose prior), the prior (tight prior) and a Monte Carlo marginal
  likelihood; TVP-, SV-, mixed-frequency, threshold, steady-state and panel VARs on simulated data with known features.

```bash
cd oes-engine
OES_SITE=/path/to/almamun python -m pytest -q      # OES_FAST=1 skips the slow models
```

The tests run on GitHub Actions with the package versions of Pyodide 0.27.2. The web page also has a
**Run the test suite** button that runs every model in the visitor's browser and compares the results with the
reference values in `almamun/oes/engine/expected.json`.

## Optional server API

`oes-backend/` is an earlier FastAPI service with an OLS endpoint (`render.yaml` deploys it to Render). The website
does not need it: all estimation runs in the browser.
