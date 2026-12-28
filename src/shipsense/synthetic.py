"""Synthetic Bluesky-like data for testing the full pipeline offline.

Writes raw files in exactly the format produced by the collectors
(post views, profiles, reposts, quotes), so every stage from `preprocess`
onward is exercised. The data are fake and must never be reported.
"""
from __future__ import annotations

import random
import shutil
import string
from pathlib import Path

import pandas as pd

from .config import PROJECT_ROOT
from .io import write_jsonl

DOMAIN_PROFILES = {
    "researcher": ["Professor of atmospheric chemistry, University of {c}", "Postdoc researcher, ship emissions & air quality",
                   "Climate scientist at the {c} Institute of Marine Research"],
    "health_professional": ["Physician and public health researcher", "Epidemiologist working on air pollution and health"],
    "ngo": ["Non-profit campaigning for clean shipping", "Environmental charity. Clean air for port communities"],
    "activist": ["Climate activist, organiser, port-community campaigner", "Climate justice activist from {c}"],
    "media": ["Maritime journalist covering shipping", "Reporter at a daily newspaper, climate desk", "Shipping news and analysis"],
    "government": ["Official account of the Ministry of Transport", "Environmental agency of {c}. Official account"],
    "maritime_industry": ["Shipowner and ship management company", "Classification society, maritime industry insights"],
    "port": ["Port authority of {c}"],
    "general_user": ["Cat person. Coffee. Opinions my own.", "Dad, cyclist, sometimes online", ""],
}
TYPE_WEIGHTS = {"researcher": 10, "health_professional": 4, "ngo": 6, "activist": 8, "media": 8, "government": 4,
                "maritime_industry": 6, "port": 2, "general_user": 52}
CITIES = ["Rotterdam", "Hamburg", "Gothenburg", "Kobe", "Long Beach", "Marseille", "Barcelona", "Antwerp"]

TEMPLATES = {
    "researcher": ["New study: ship emissions of {p} near ports increase {h}", "Our paper quantifies {p} from shipping and {h}",
                   "Satellite data show shipping {p} dropped after the {r} rules", "Modelling {p} from container ships in port cities"],
    "health_professional": ["Ship exhaust {p} is linked to {h} in coastal communities", "Port pollution and {h}: the evidence on shipping {p}"],
    "ngo": ["The {r} must cut shipping emissions now. {t} is not enough", "Shipping pollution harms port communities. Support stronger {r} rules",
            "Cruise ships emit more {p} than cars in {c}. Shore power now!"],
    "activist": ["Environmental justice: port cities breathe ship exhaust {p}. #cleanshipping", "Ships pollute our harbour, {h} rising. Act on {r}!"],
    "media": ["{r} talks on shipping emissions: {t} debated", "Shipping emissions: what the {r} deal means for {t}",
              "Analysis: can {t} decarbonise shipping? Emissions of {p} under scrutiny"],
    "government": ["Our new {r} regulation cuts ship emissions of {p} in port", "Shore power at the port will reduce vessel emissions"],
    "maritime_industry": ["Our vessels switch to {t} to cut CO2 emissions", "{t} is the pragmatic path to lower shipping emissions; {r} rules too costly"],
    "port": ["Port of {c} launches shore power to cut ship emissions", "Port emissions inventory: {p} from vessels down 12%"],
    "general_user": ["Ugh, cruise ship pollution in {c} again", "Did not know ships emitted so much {p}", "Shipping emissions are wild honestly",
                     "Why is nobody talking about shipping pollution?"],
}
FILL = {"p": ["NOx", "SOx", "PM2.5", "black carbon", "CO2", "methane", "sulphur", "particulate matter"],
        "h": ["asthma", "respiratory health", "cardiovascular disease", "premature deaths", "air quality"],
        "r": ["IMO", "MARPOL", "ECA", "EU ETS", "FuelEU"],
        "t": ["LNG", "methanol", "ammonia", "hydrogen", "scrubbers", "shore power", "slow steaming", "wind propulsion"],
        "c": CITIES}
NOISE = ["I ship them so hard, the pollution of my feed is real", "Free shipping on all orders this week, emissions free packaging!",
         "Just a nice day at the beach", "Port forwarding broke my router again"]


def _rkey(rng) -> str:
    return "3l" + "".join(rng.choices(string.ascii_lowercase + string.digits, k=11))


def generate(root: Path, n_users: int = 400, n_posts: int = 5000, seed: int = 7,
             start: str = "2025-01-01", end: str = "2026-12-31") -> None:
    rng = random.Random(seed)
    types = rng.choices(list(TYPE_WEIGHTS), weights=list(TYPE_WEIGHTS.values()), k=n_users)
    users = []
    for i, t in enumerate(types):
        did = f"did:plc:synth{i:05d}"
        desc = rng.choice(DOMAIN_PROFILES[t]).format(c=rng.choice(CITIES))
        handle = f"user{i}.bsky.social" if t in ("general_user", "activist", "researcher", "health_professional") else f"org{i}.example.org"
        if i % 97 == 0:
            desc, handle = "Automated RSS feed of shipping headlines", f"shipnewsbot{i}.bsky.social"
            t = "bot"
        users.append({"did": did, "handle": handle, "displayName": handle.split(".")[0].title(), "description": desc,
                      "followersCount": rng.randint(5, 20000), "_type": t})
    by_type = pd.DataFrame(users).groupby("_type")["did"].apply(list).to_dict()
    affinity = {  # who tends to interact with whom (drives community structure)
        "researcher": ["researcher", "health_professional", "ngo", "government", "media"],
        "health_professional": ["researcher", "health_professional", "activist"],
        "ngo": ["ngo", "activist", "government", "researcher"],
        "activist": ["activist", "ngo", "general_user"],
        "media": ["media", "government", "maritime_industry", "researcher"],
        "government": ["government", "ngo", "maritime_industry", "port"],
        "maritime_industry": ["maritime_industry", "port", "government", "media"],
        "port": ["port", "maritime_industry", "government"],
        "general_user": ["general_user", "activist", "media"],
        "bot": ["media"],
    }
    t0, t1 = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    events = [pd.Timestamp(d, tz="UTC") for d in ("2025-04-11", "2025-10-17", "2026-04-15")]
    span = (t1 - t0).total_seconds()
    posts = []
    for _ in range(n_posts):
        u = rng.choice(users)
        t = u["_type"]
        # activity bursts around events
        if rng.random() < 0.25:
            ts = rng.choice(events) + pd.Timedelta(days=rng.expovariate(1 / 6))
        else:
            ts = t0 + pd.Timedelta(seconds=rng.random() * span)
        if rng.random() < 0.05:
            text = rng.choice(NOISE)
        else:
            tmpl = rng.choice(TEMPLATES.get(t, TEMPLATES["media"]))
            text = tmpl.format(**{k: rng.choice(v) for k, v in FILL.items()})
        if t == "bot":
            text = "Feed: Shipping news\n" + text
        rec = {"$type": "app.bsky.feed.post", "createdAt": ts.isoformat().replace("+00:00", "Z"), "text": text,
               "langs": ["en"] if rng.random() > 0.05 else ["de"]}
        # mentions
        facets = []
        if rng.random() < 0.35:
            tt = rng.choice(affinity[t]) if rng.random() < 0.8 else rng.choice(list(by_type))
            target = rng.choice(by_type.get(tt, by_type["general_user"]))
            facets.append({"index": {"byteStart": 0, "byteEnd": 1},
                           "features": [{"$type": "app.bsky.richtext.facet#mention", "did": target}]})
        if rng.random() < 0.3:
            dom = rng.choice(["doi.org", "imo.org", "theguardian.com", "splash247.com", "transportenvironment.org", "example.com"])
            rec["embed"] = {"$type": "app.bsky.embed.external",
                            "external": {"uri": f"https://{dom}/a/{_rkey(rng)}", "title": "Shipping emissions report", "description": ""}}
        if facets:
            rec["facets"] = facets
        uri = f"at://{u['did']}/app.bsky.feed.post/{_rkey(rng)}"
        # replies / quotes to earlier posts by affine users
        if posts and rng.random() < 0.3:
            cands = [p for p in posts[-300:] if p["_type"] in affinity[t]] or posts[-50:]
            parent = rng.choice(cands)
            if rng.random() < 0.6:
                rec["reply"] = {"parent": {"uri": parent["uri"], "cid": "bafy"}, "root": {"uri": parent["uri"], "cid": "bafy"}}
            else:
                rec["embed"] = {"$type": "app.bsky.embed.record", "record": {"uri": parent["uri"], "cid": "bafy"}}
        posts.append({"uri": uri, "cid": "bafy" + _rkey(rng), "author": {"did": u["did"], "handle": u["handle"],
                      "displayName": u["displayName"]}, "record": rec, "replyCount": 0,
                      "repostCount": rng.choice([0, 0, 0, 1, 2, 5]), "likeCount": rng.randint(0, 30), "quoteCount": 0,
                      "indexedAt": rec["createdAt"], "labels": [], "_type": t,
                      "_query": "shipping emissions", "_collected_at": "2026-09-27T00:00:00+00:00"})
    raw = root / "data" / "raw"
    clean = [{k: v for k, v in p.items() if k != "_type"} for p in posts]
    write_jsonl(raw / "search" / "synthetic_000.jsonl.gz", clean)
    write_jsonl(raw / "enrich" / "profiles.jsonl.gz",
                [{**{k: v for k, v in u.items() if k != "_type"}, "_key": u["did"]} for u in users])
    reps = []
    for p in posts:
        for _ in range(p["repostCount"]):
            tt = rng.choice(affinity[p["_type"]])
            reps.append({"subject_uri": p["uri"], "reposter_did": rng.choice(by_type.get(tt, by_type["general_user"])),
                         "_key": p["uri"]})
    write_jsonl(raw / "enrich" / "reposts.jsonl.gz", reps)


def make_demo_project(root: Path, **kw) -> Path:
    root = Path(root)
    if (root / "config").exists():
        shutil.rmtree(root / "config")
    shutil.copytree(PROJECT_ROOT / "config", root / "config")
    for d in ("data", "results", "figures"):
        if (root / d).exists():
            shutil.rmtree(root / d)
    generate(root, **kw)
    return root / "config" / "config.yaml"
