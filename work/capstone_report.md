# Capstone Report — Lane 2: Refresh / Content Opportunity Scoring

- **Author:** Shankar Angadi
- **Lane:** Refresh / Content Opportunity Scoring
- **Repo:** https://github.com/angadi/flyrank-saa-ml
- **Paper:** https://angadi.github.io/flyrank-saa-ml/
- **Notebook:** `work/notebooks/capstone.ipynb` (receipts: `work/outputs/capstone_metrics.json`)

## 0. Abstract

FlyRank editors can review only a few dozen pages a month, yet more than half of all pages show falling search impressions, so the decision is which pages to open first. Using 30,000 pseudonymized pages from 32 clients, I ranked pages with a logistic-regression score for "impressions fell more than 20% over the last 30 days" and compared it with a transparent hand-written rule, on clients unseen in training. The model's top 50 was declining about 82% of the time (fold range 70–92%), versus 54% for a random list and 47% for the rule. A leakage audit shows most of this skill comes from traffic features that overlap the label window, so the ranking describes pages declining now rather than forecasting decline. The output is a human-reviewed refresh queue with reason codes, actions and a no-go list: decision-support, not causal evidence.

## 1. Problem framing

- **Decision:** which ~50 pages a FlyRank editor reviews this month, and what kind of work each needs.
- **Unit:** one content page. **Output:** a ranked queue (score, priority, reason code, action, confidence).
- **Action:** fix CTR, protect, refresh, expand, or prune review (human only).
- **Cost of a wrong call:** a false alarm wastes an editor hour; a miss lets a page keep losing traffic, and big pages' misses cost most.
- **Why ML:** a rule flags ~15,000 pages and ranks them below random at the top; signals interact (age flips with position; visibility vs clicks).

## 2. Data safety

Starter release `content_refresh_anonymized.csv` (30,000 × 44, 32 clients, trailing 90 days). Optional extension: warehouse March 2026 (features 1–15 Mar, label 16–31 Mar, June sealed).
Excluded: `trend_direction`, `trend_pct`, all `*_last_30d`/`*_prev_30d` (label source); `content_id`/`client_id` (grouping only); tier columns (re-buckets); provider/model fields. Only hashed IDs exist in `work/`; the queue CSV is regenerated and never committed.

## 3. Baseline

`stale_visible_page` (frozen since ML-07): updated 90+ days ago, position 4–20, 300+ impressions; score `log(1+impressions) × days_since_update / 90`. Signal checks first: staleness MIXED, search volume OPPOSITE (bigger keywords decline less). On the same 5 client-grouped folds: precision@50 **0.472**, ROC-AUC 0.519 (base rate 0.544).

## 4. Model / analysis

Logistic regression (kept), random forest and gradient boosting as challengers. Features: log impressions/clicks/sessions (90d), CTR, avg position, days with impressions/sessions, content age, days since update, word count, engagement rate, search volume, competition, content type, intent; median imputation with missing flags. **Target:** impressions in the last 30 days >20% below the previous 30 days.

## 5. Evaluation

5-fold `GroupKFold` by client (every score on unseen clients), baseline on the same folds, seed 42.

| Method | p@50 | ROC-AUC | avg precision | p@50 range |
|---|---|---|---|---|
| Random list (base rate) | 0.544 | 0.500 | 0.544 | 0.38–0.65 |
| Baseline rule | 0.472 | 0.519 | 0.548 | 0.36–0.62 |
| **Logistic regression** | **0.816** | 0.658 | 0.672 | 0.70–0.92 |
| Random forest | 0.768 | 0.669 | 0.680 | 0.64–0.86 |
| Gradient boosting | 0.800 | 0.665 | 0.670 | 0.76–0.90 |

Audit: random split 0.852 vs grouped 0.816 (client memorisation); deliberate leak → 1.000; window-free features only → 0.552 (≈ base rate). Errors: top false alarms are page-1 pages with thousands of impressions and ~0% CTR that are stable or rising; the largest real losses (top-5 pages losing 65k–98k impressions) were scored low.

## 6. Interpretation

Strongest signal: many impressions but few clicks → more often declining (association). No position data → low score (thin data, not health). Staleness carries little weight, matching the MIXED signal check. Negative results kept: search volume runs opposite to intuition; window-free features alone carry no skill on this snapshot.

## 7. Recommendation

Queue ordered by priority = score × log(1+impressions): p@50 0.70 but captures 2.5% of all lost impressions (vs 0.6% score-only) from 0.17% of pages. Top 50: 43 fix CTR, 7 protect. Editors verify the drop, check seasonality and site-wide causes, and choose the action. Never automate deletes/merges/redirects, AI rewrites, bulk title changes, or top-3 edits. Retrain on p@50 < 0.65 for two months, base-rate shift > 10 pts, input drift > 25%, or quarterly. Confidence: decision-support only; not a forecast, not causal.

## 8. Reproducibility

```
git clone https://github.com/angadi/flyrank-saa-ml && cd flyrank-saa-ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
export HF_TOKEN=hf_...   # optional: enables the warehouse forward-window check (section 4b)
cd work/notebooks && jupyter nbconvert --to notebook --execute --inplace capstone.ipynb
```
Seed 42; scikit-learn version printed in the notebook; metrics in `work/outputs/capstone_metrics.json`. No sealed-holdout claim is made.

## 9. Acknowledgments & data credit

Built on the FlyRank ML Internship dataset — [flyrank.ai](https://flyrank.ai).
