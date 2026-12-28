#!/bin/sh
# Download the third-party news-source ratings used in the source analysis (not redistributed here).
#   baly.tsv: Baly et al. (2020), ACL 2020 corpus of 859 media rated by Media Bias/Fact Check
#   lin.csv : Lin et al. (2023), PNAS Nexus 2(9) pgad286, aggregate domain quality (pc1)
set -e
cd "$(dirname "$0")"
curl -fsSL -o baly.tsv https://raw.githubusercontent.com/ramybaly/News-Media-Reliability/master/data/acl2020/corpus.tsv
curl -fsSL -o lin.csv  https://raw.githubusercontent.com/hauselin/domain-quality-ratings/main/data/domain_pc1.csv
# SHA-1 of the files used in the paper
echo "831dea0adac5bc557af7f017ff7ff9861c3d5b73  baly.tsv" | shasum -c -
echo "3851e40b1a6c6b30309610d9c0c22c26105f72c9  lin.csv"  | shasum -c -
