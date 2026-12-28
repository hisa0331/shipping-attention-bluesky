# shipping-attention-bluesky

Code for

The code collects public Bluesky posts about the environmental burdens of shipping (2023 to 28 September 2026), filters them, assigns burden themes and topics, builds the like, repost, reply and quote networks, and produces the tables and figures of the paper.

**Data:** the post identifiers and labels, the pseudonymous interaction network and aggregate results are on Hugging Face: <https://huggingface.co/datasets/hisa0331/shipping-attention-bluesky>. Post text and account information are not redistributed. Use `release/hydrate.py` to retrieve post text from the public API.

## Contents

| Path | Content |
|---|---|
| `config/keywords.yaml` | Search queries (Table A.1), relevance filter, exclusion rules and the 37 dictionary topics used for issue focus |
| `config/pressure_themes.yaml` | Term dictionary of the six themes (Table 1) |
| `config/config.yaml` | Collection period, API settings, language handling and automation-score threshold |
| `config/url_domains.yaml`, `config/events.csv` | Domain categories and the policy events marked in the figures |
| `src/shipsense/` | Python package: collection (`collection/`), preprocessing, deduplication, language and automation score (`preprocessing/`), dictionary matching (`terms.py`, `nlp/topics.py`), network construction (`network/build.py`) and Leiden clustering (`network/community.py`) |
| `scripts/pone_analysis.py` | Activity and new posters, interaction distributions and power-law exponents, yearly networks, BERTopic, dictionary-topic clusters, shared domains, account–neighbor correlations |
| `scripts/collection_analysis.py` | Theme shares by year, likes per post by theme, theme co-occurrence (lift) |
| `scripts/make_collection_figures.py` | Figures of the paper (imports `make_pone_figures.py` for shared styling) |
| `release/` | Scripts that built the Hugging Face release (`build_release.py`), retrieve post text (`hydrate.py`) and upload the release (`upload.py`), and the dataset card |
| `data/external/fetch.sh` | Downloads the third-party source ratings (Baly et al., 2020; Lin et al., 2023) and checks their hashes |
| `tests/` | Unit tests on synthetic data |

## Setup

Python 3.10 or later. The versions used for the paper are listed in `requirements-lock.txt`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[topics,dev]"
pytest
sh data/external/fetch.sh
```

Collection works without login, but unauthenticated search returns only the first page of results, so the code splits truncated time windows down to one hour (`api.min_slice_hours`). Logging in with an app password gives more stable rate limits:

```bash
export BSKY_HANDLE=you.bsky.social
export BSKY_APP_PASSWORD=xxxx-xxxx-xxxx-xxxx   # Settings > Privacy and security > App passwords
```

## Reproducing the paper

| Step | Command | Output |
|---|---|---|
| 1. Search posts (resumable) | `shipsense collect` | `data/raw/search/`, `data/metadata/search_log.jsonl` |
| 2. Deduplicate (AT URI), filter, language | `shipsense preprocess` | `data/processed/posts_all.parquet` (31,938 posts), `posts.parquet` (22,608 analyzed posts) |
| 3. Likes, reposts, quotes, profiles | `shipsense enrich`, then `shipsense preprocess` again | `data/processed/{likes,reposts,quote_posts,profiles}.parquet` |
| 4. Accounts and automation score | `shipsense users` | `data/processed/users.parquet` |
| 5. Main analyses | `python scripts/pone_analysis.py` | `results/pone/` |
| 6. Burden themes | `python scripts/collection_analysis.py` | `results/pone/themes_*.csv` |
| 7. Figures | `python scripts/make_collection_figures.py en` | `figures/main/` |

Step 5 runs the sections `activity distributions networks topics domains neighbourhood` in this order; each can be run on its own, e.g. `python scripts/pone_analysis.py neighbourhood`. The `domains` section expands shortened URLs over the network and caches them in `data/processed/url_expansions.json`.

Because posts can be deleted, and the search API changes over time, a new collection will not return exactly the same posts. To reproduce the published numbers, start from the released identifiers and labels on Hugging Face.

### Where the results of the paper come from

| Paper | Output of step 5–7 |
|---|---|
| Table 2 | `results/pone/activity_yearly.csv` |
| Table 3 | `results/pone/topics_top_by_year.csv`, `bertopic_info.csv` |
| Table A.2 | `results/pone/distributions_overall.csv`, `distributions_yearly.csv` |
| Table A.3 | `results/pone/domains_top.csv` |
| Fig. 1, new posters by day | `results/pone/activity_weekly.csv`, `activity_peak_days.csv`; `figures/main/fig2_activity` |
| Fig. 2 | `results/pone/themes_yearly.csv`, `themes_engagement.csv`, `themes_cooccurrence.csv`; `figures/main/fig3_themes` |
| Fig. 3 | `results/pone/distributions_freq.csv`, `network_yearly.csv`; `figures/main/fig4_structure` |
| Fig. 4, Fig. A.1 | `results/pone/domains_{bias,fact}_yearly.csv`, `neighbourhood_summary*.json`; `figures/main/fig5_sources_neigh`, `figures/main/supp/fig7_neighbourhood` |

The manual validation of the filter and themes (precision, recall, Cohen's κ) and the 95% confidence intervals reported in the paper were computed separately and are not part of this code.

## Privacy

Post AT URIs contain the author's DID, as any public Bluesky post link does; they are released so that posts can be retrieved, and posts deleted by their authors can no longer be retrieved. Accounts in the interaction network are identified only by salted hashes (`acct_xxxxxxxxxxxx`; the salt `SHIPSENSE_RELEASE_SALT` is kept private), and these pseudonyms appear only in tables without post identifiers or exact times, so they cannot be joined to the DIDs in the URIs. See `release/build_release.py`.

## License

Code: MIT (see `LICENSE`). Data: see the Hugging Face dataset card (CC BY 4.0).
