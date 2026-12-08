# HW4 Design: Shared 16D Stock–Investor Embedding Space

## 1. Data Sources and Temporal Cutoffs
All inputs strictly respect the required publication cutoffs:
- **Holdings (`2025-03-31` to `2025-12-31`)**: All 24,126 rows in `holdings.csv` and 798 rows in `filings.csv` have `filing_date <= 2026-02-27`, strictly before the `2026-03-02` cutoff (`make_vectors.py` explicitly filters `filing_date <= "2026-03-02"`).
- **SEC EDGAR (`external.parquet`, 2.19 MB)**: Using `sec_cik`, we fetched company submission metadata and pre-cutoff filings via the SEC EDGAR API for all 197 stocks. For the 100 `established` stocks, we extracted the latest `10-K`, `20-F`, or `40-F` filed before `2026-03-02`. For all 97 IPOs (53 `ipo_2025H2` and 44 `ipo_2026`), we extracted the latest full registration statement (`S-1`, `S-1/A`, `F-1`, or `F-1/A`) filed strictly before each stock's `listing_date`, skipping fee-table exhibits.

From each filing and submission record we built:
1. **Industry & cover-page metadata**: 4-digit SIC codes (present for all 197 stocks), 1-digit and frequent 2-digit SIC indicators, foreign-issuer status (`F-1`/`20-F`), S-1/F-1 amendment count, FWP/Reg-D flags, exchange indicators (NYSE/Nasdaq), cover-page underwriter counts (`n_bulge`, `n_top5`), keyword flags (`has_net_loss`, `has_clinical`, `has_ai_cloud`), and `is_ipo`. In `ipo_2025H2`, `n_bulge` correlates `+0.6938` with December 2025 institutional holder count.
2. **Pretrained text embeddings**: Cleaned business-overview / prospectus-summary chunks were encoded locally with two approved models at pinned revisions: `BAAI/bge-base-en-v1.5` (`70e8c52057794ed37381f7da00a03097927500a7`, 768D) and `sentence-transformers/all-MiniLM-L6-v2` (`7dbbc90392e2f80f3d3c277d6e90027e55de9125`, 384D). Fitting SVD/PCA solely on training stocks reduces each model to 16 L2-normalized semantic coordinates (32 total) concatenated with standardized metadata and SIC features.
3. **Investor features**: Seven standardized features from `manager_info.csv` and pre-cutoff training holdings (`log1p` of 197-stock positions, total positions, AUM, 197-share ratio, established holdings count, training-IPO holdings count, and quarterly initiation turnover).

## 2. Model Architecture and Training Objective
Historical analysis revealed a structural tension across the three evaluation tasks:
- **Test 1 & Test 2 (Cold-start IPOs)**: Only 64 of 200 managers bought any `ipo_2025H2` stock, creating strong IPO-propensity and underwriter-tier signals alongside industry alignment.
- **Test 3 (Existing-stock additions)**: Evaluates unheld stocks within popularity quartiles. Furthermore, positions held earlier in 2025 and exited by Q3 were re-entered in Q4 at `18.2%` versus `1.37%` for never-held stocks, so training on `Y_any` (held in any 2025 quarter) substantially improves Test 3 recall.

To serve both regimes in one 16D cosine space, each vector concatenates two L2-normalized subspaces (`[u_A, 0.8 * u_B]`, then re-normalized):
- **Subspace A (10D, Collaborative + Content Prior)**: Each stock has `s_j = W_A x_j + b_A + \Delta_j` (with `\Delta_j = 0` for 2026 IPOs and `5%` residual dropout), and each investor has `m_i = m_{i,free} + 0.35 W_{m,A} z_i`. It minimizes scaled cosine-logit BCE (`tau=5.0`) plus bidirectional BPR ranking loss (`reg_resid=1e-3`).
- **Subspace B (6D, Cold-Start IPO Specialist)**: Same hybrid parameterization with `35%` residual dropout, `5x` IPO weighting, within-stock investor ranking (`col_w=0.6`), popularity-matched stock ranking (`row_w=0.2`), and an explicit cross-IPO Test 2 pairwise difference loss (`t2_w=0.45`) on cold-start projections.

## 3. Validation and Choosing 16 Dimensions
We evaluated all design choices using leak-free historical backtests: 5-fold stratified CV over `ipo_2025H2` (22 IPOs with >=3 holders), a strict chronological `Q3 -> Q4` 2025 IPO split, and `Q3 -> Q4` Test 3 (88 stocks, 128 managers).

First, ablating embedding dimensionality on the unified objective showed `16` dimensions gave the best cold-start Test 1 and Test 2 balance before 32D began overfitting IPOs:
- `d = 4`: Test 1 = `0.8621`, Test 2 = `0.6276`, Test 3 = `0.6327`
- `d = 8`: Test 1 = `0.8731`, Test 2 = `0.7224`, Test 3 = `0.6529`
- `d = 16`: Test 1 = `0.8883`, Test 2 = `0.7445`, Test 3 = `0.6536`
- `d = 32`: Test 1 = `0.8770`, Test 2 = `0.7239`, Test 3 = `0.6670`

Splitting 16D into `10+6` outperformed `8+8` (`T1=0.8747`, `T2=0.7107`, `T3=0.6513`) and the unified 16D model, reaching `T1=0.8924`, `T2=0.7573`, and `T3=0.6686` on 5-fold CV (and `T1=0.9063`, `T2=0.7953` on strict `Q3 -> Q4` chronological IPO holdout) with seed `42`. All seeds and deterministic PyTorch CPU algorithms are fixed in `make_vectors.py` for exact offline reproduction.
