# Metaculus Forecasting Comments Study

**Paper:** "Superforecasting at the Person Level: Linguistic Features Do Not Predict Comment Accuracy in Online Forecasting Communities"

## Overview
This repository contains the full pipeline for a two-domain NLP study testing whether Tetlock-style linguistic features predict forecasting accuracy in Metaculus comments (economy-business and geopolitics, N=11,130 modeled comments).

## Key Findings
- **Linguistic null result**: Hedging, epistemic markers, causal reasoning, and belief-updating language do not predict comment-level accuracy in either domain (permutation-confirmed)
- **Author track record**: The only consistent predictor — transfers cross-domain (r=0.344, p<0.001 across 164 shared authors)
- **Two-dimension framework**: Social approval (upvotes) and accuracy are near-orthogonal (within-question r=0.051, r²=0.003)
- **Post-hoc observation**: 65-70% of late correct comments were posted within 7 days of resolution — timing effect is partially confounded

## Repository Structure
notebooks/          Economy-business pipeline (Phases 1-8)
notebooks/geopolitics/  Geopolitics replication pipeline
analysis/           Cross-domain and diagnostic analyses
data/               Question and resolution files
data/features/      Engineered feature sets (17 features)
data/results/       Model outputs and DeLong test results
paper/              LaTeX source for the paper

## Reproduction
1. Install dependencies: `pip install -r requirements.txt`
2. Add Metaculus token and Anthropic API key to `.env`
3. Run economy-business pipeline: notebooks 01→08 in order
4. Run geopolitics pipeline: notebooks/geopolitics/ g1→g7 in order
5. Run combined analysis: `python analysis/combined_analysis.py`

## Data
Raw comment files are not included due to size. Questions and resolution files are included. Feature files (engineered from comments) are included for reproducibility of modeling results.

## Tools
Python 3.11+, scikit-learn, spaCy, TextBlob, textstat, Playwright, Anthropic API
