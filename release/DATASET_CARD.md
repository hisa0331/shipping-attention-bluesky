---
pretty_name: "Public attention to the environmental burdens of shipping on Bluesky (identifiers, labels and interactions)"
license: cc-by-4.0
language:
  - en
task_categories:
  - text-classification
tags:
  - bluesky
  - social-media
  - shipping
  - maritime
  - environmental-policy
  - network-analysis
  - computational-social-science
size_categories:
  - 100K<n<1M
configs:
  - config_name: posts
    default: true
    data_files: data/posts.parquet
  - config_name: interactions
    data_files: data/interactions.parquet
  - config_name: accounts
    data_files: data/accounts.parquet
  - config_name: links
    data_files: data/links.parquet
---

# Public attention to the environmental burdens of shipping on Bluesky

This dataset accompanies the paper *Regulatory events and issue segmentation in public attention to the environmental burdens of shipping on Bluesky* (Naganawa and Yoshida, submitted to *PNAS Nexus*). It contains identifiers and labels for 31,938 Bluesky posts about shipping and emissions or pollution, retrieved with 180 search queries up to 28 September 2026. The 22,608 posts that passed the relevance filter (from 9,347 accounts) are the analyzed posts of the paper. It also contains 156,085 likes, reposts, replies and quotes between accounts, and the aggregate tables behind the paper's tables and figures.

The dataset contains **no post text, handles, display names or profile text**. Post-level tables (`posts`, `links`) contain no account identifiers, and account-level tables (`interactions`, `accounts`) contain only salted-hash pseudonyms and no post identifiers, so the pseudonyms cannot be joined to posts or to the DIDs in the AT URIs. Post text can be retrieved from the AT URIs through the public Bluesky API (see [Retrieving post text](#retrieving-post-text)).

Code: <https://github.com/hisa0331/shipping-attention-bluesky>

## Files

| Path | Content |
|---|---|
| `data/posts.parquet` | One row per retrieved post (31,938): identifier, time, language, relevance flag, engagement counts, theme labels, dictionary topics, issue clusters, BERTopic topic |
| `data/interactions.parquet` | One row per interaction (156,085): like, repost, reply or quote, from the responding account to the account responded to, with the year |
| `data/accounts.parquet` | One row per account that wrote an analyzed post (9,347): automation flag, source bias and issue focus |
| `data/links.parquet` | One row per post and linked domain (16,086): domain, automated-author flag and news-source ratings |
| `dictionaries/` | Search queries, relevance filter and exclusion rules, dictionary topics (`keywords.yaml`); theme dictionary (`pressure_themes.yaml`); domain categories (`url_domains.yaml`) |
| `results/` | Aggregate tables behind the paper's tables and figures (see the code repository for the mapping) |
| `hydrate.py` | Retrieves post text from the AT URIs |
| `build_release.py` | Script that built this release from the authors' private processed data, for transparency |

## `data/posts.parquet`

| Field | Type | Description |
|---|---|---|
| `uri` | string | AT URI of the post (`at://<did>/app.bsky.feed.post/<rkey>`) |
| `timestamp` | string | Post time in UTC (ISO 8601): `createdAt`, or `indexedAt` when the two differ by more than 24 h |
| `year` | int | Year of `timestamp` |
| `lang` | string | Language declared by the author, or identified with langdetect when none was declared |
| `search_queries` | list[string] | Search queries that returned the post |
| `analysed` | bool | Passed the relevance filter and exclusion rules: one of the 22,608 analyzed posts |
| `is_reply`, `is_quote` | bool | The post is a reply to, or quotes, another post |
| `like_count`, `repost_count`, `reply_count`, `quote_count` | int | Counts reported by the API at collection time |
| `T0_climate` … `T5_governance` | bool | Themes of Table 1: climate, air and health, discharges, physical disturbance, alternative fuels, governance. A post can belong to several. Empty for posts that were not analyzed and for 7 analyzed posts dated before 2023 |
| `dict_topics` | list[string] | The 37 dictionary topics (e.g. SOx, IMO) matched in the post |
| `issue_clusters` | list[int] | Clusters of the dictionary-topic co-occurrence network matched by the post. The cluster of each topic is in `results/topic_clusters.csv` (0: ports and health, 2: climate governance) |
| `bertopic` | int | BERTopic topic (`-1`: not assigned). Present for the 19,800 English analyzed posts with at least 20 characters after removing URLs and mentions. Topic terms are in `results/bertopic_info.csv` |

To select the posts analyzed in the paper: `analysed == True`; for yearly comparisons, also `year` between 2023 and 2026.

## `data/interactions.parquet`

| Field | Type | Description |
|---|---|---|
| `layer` | string | `like`, `repost`, `reply` or `quote` |
| `source_id` | string | Pseudonymous id (`acct_` + 12 hex characters of a salted SHA-256) of the account that liked, reposted, replied or quoted |
| `target_id` | string | Pseudonymous id of the author of the post that was responded to |
| `year` | int | Year of the interaction (UTC). For reposts, the year of the original post, as the API does not return the time of reposting |

Likes, reposts and quotes were retrieved for analyzed posts that had at least one of them. Replies and quotes made by analyzed posts to other posts are also included. Self-loops have been removed. Rows are in random order within each layer and year. Post identifiers and exact times are omitted because they would reveal the DID behind `target_id`. The monthly network sizes of the paper are in `results/network_monthly.csv`.

## `data/accounts.parquet`

| Field | Type | Description |
|---|---|---|
| `account_id` | string | Pseudonymous account id, as in `interactions` |
| `automated` | bool | Shared more than 100 links or has a heuristic automation score ≥ 0.5 (342 accounts); their links are excluded from the source analysis |
| `source_bias` | float | Mean political bias of the rated links shared (left −1, center 0, right +1); empty without rated links or for automated accounts |
| `source_bias_min2` | bool | `source_bias` is based on at least two rated links |
| `issue_focus` | float | Mean over posts in exactly one of the clusters ports and health (−1) and climate governance (+1) |
| `issue_focus_min2` | bool | `issue_focus` is based on at least two posts (sensitivity analysis of the paper) |

Counts of posts, follower counts and times of first posts are omitted because they could be matched to the posts. Counts of new posters by day and week are in `results/activity_weekly.csv` and `results/activity_peak_days.csv`.

## `data/links.parquet`

| Field | Type | Description |
|---|---|---|
| `uri`, `year` | | Post and year |
| `domain` | string | Domain of the link after expanding shortened URLs (counted once per post) |
| `automated_account` | bool | The author is an automated account (excluded from the source analysis) |
| `mbfc_bias`, `mbfc_fact` | string | Political bias (left / center / right) and factual reporting (high / mixed / low) from Baly et al. (2020), based on Media Bias/Fact Check |
| `lin_quality` | float | Domain quality, 0–1 (Lin et al., 2023) |

## Example: account–neighbor correlation of issue focus

```python
import pandas as pd
from scipy.stats import spearmanr

acc = pd.read_parquet("data/accounts.parquet").set_index("account_id")
x = acc["issue_focus"].dropna()
e = pd.read_parquet("data/interactions.parquet")
e = e[(e.layer == "like") & e.source_id.isin(x.index) & e.target_id.isin(x.index)]
e = e.drop_duplicates(["source_id", "target_id"])
xn = e.assign(xj=e.target_id.map(x)).groupby("source_id")["xj"].mean()
print(len(xn), spearmanr(xn.index.map(x), xn))   # 1269 accounts, rho = 0.25
# sensitivity: acc[acc.issue_focus_min2] and at least two neighbors -> 219 accounts, rho = 0.33
```

## Retrieving post text

```bash
pip install pandas pyarrow requests
python hydrate.py --posts data/posts.parquet --out hydrated.jsonl --analysed-only
```

Posts deleted by their authors since collection cannot be retrieved. Keep retrieved text private and follow Bluesky's terms of service.

## Collection and processing

Posts were retrieved with `app.bsky.feed.searchPosts` using 180 queries (165 combinations of 11 ship-related and 15 emission-related terms, plus 15 single terms), with no start date, up to 28 September 2026. Duplicates were removed by AT URI. Posts were kept if the text or link card contained both a ship-related term and a term related to emissions or pollution, and unrelated uses (e.g. "free shipping", "blood vessel", "exhaust port") were excluded. Likes, reposts and quotes were retrieved with `getLikes`, `getRepostedBy` and `getQuotes`. Unauthenticated search returns only the first page, so truncated time windows were split down to one hour; one one-hour window could not be retrieved completely. See the paper and the code repository for details.

## Ethics and privacy

All data were public on Bluesky. Post AT URIs contain the author's DID, as any public post link does; they are included so that posts can be retrieved, and posts that authors delete can no longer be retrieved. Account pseudonyms are salted hashes with a secret salt and appear only in tables without post identifiers or exact times, so they cannot be joined to the DIDs in the URIs. Because the underlying likes, reposts, replies and quotes are themselves public on Bluesky, a person who collects them again could match part of the pseudonymous network to accounts by its structure; this cannot be prevented by pseudonymization alone. Do not attempt to identify or contact individual users.

## License and citation

CC BY 4.0. The news-source ratings in `data/links.parquet` come from Baly et al. (2020) and Lin et al. (2023); please cite them when you use those fields.

```bibtex
@article{naganawa_shipping_bluesky,
  author  = {Naganawa, Hisatoshi and Yoshida, Mitsuo},
  title   = {Regulatory events and issue segmentation in public attention to the environmental burdens of shipping on Bluesky},
  journal = {PNAS Nexus},
  note    = {Submitted}
}
```
