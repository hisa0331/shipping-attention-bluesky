import numpy as np
import pandas as pd
import pytest

from shipsense.config import load_config
from shipsense.preprocessing.filtering import RelevanceFilter
from shipsense.preprocessing.parse import did_from_uri, parse_post_view
from shipsense.terms import TermMatcher
from shipsense.validation.coding import krippendorff_alpha_nominal


@pytest.fixture(scope="module")
def kw():
    return load_config().keywords()


def test_term_syntax():
    m = TermMatcher(["vessel*", "cs:IMO", "net-zero framework", "PM2.5"])
    assert m.search("Two vessels at berth")
    assert m.search("The IMO met today")
    assert not m.search("imo this is fine")          # case-sensitive acronym
    assert m.search("the net zero framework")          # hyphen/space variants
    assert m.search("PM2.5 levels")
    assert not m.search("relationship")


def test_relevance_rules(kw):
    f = RelevanceFilter(kw)
    assert f.is_relevant("Shipping emissions of NOx are harming port cities")
    assert f.is_relevant("Container ships burn heavy fuel: sulphur pollution")
    assert not f.is_relevant("Shipping this order today, free shipping!")          # no emission term
    assert not f.is_relevant("I ship them so hard, the pollution of my feed")       # fandom exclusion
    assert f.is_relevant("I ship them... but vessel emissions are the real story")  # rescue term
    assert f.in_dataset("Ship exhaust NOx causes asthma", "health")
    assert f.in_dataset("IMO rules on shipping emissions", "policy")
    assert not f.in_dataset("Shipping emissions are high", "technology")


def test_parse_post_view():
    pv = {
        "uri": "at://did:plc:aaa/app.bsky.feed.post/1", "cid": "c1",
        "author": {"did": "did:plc:aaa", "handle": "a.bsky.social"},
        "record": {
            "text": "Ship emissions #CleanShipping @b", "createdAt": "2025-04-11T10:00:00Z", "langs": ["en"],
            "reply": {"parent": {"uri": "at://did:plc:bbb/app.bsky.feed.post/2"},
                      "root": {"uri": "at://did:plc:ccc/app.bsky.feed.post/3"}},
            "embed": {"$type": "app.bsky.embed.recordWithMedia",
                      "record": {"record": {"uri": "at://did:plc:ddd/app.bsky.feed.post/4"}},
                      "media": {"$type": "app.bsky.embed.external", "external": {"uri": "https://www.nature.com/x", "title": "T"}}},
            "facets": [{"features": [{"$type": "app.bsky.richtext.facet#mention", "did": "did:plc:bbb"}]}],
        },
        "likeCount": 3, "repostCount": 1, "replyCount": 0, "quoteCount": 2, "indexedAt": "2025-04-11T10:00:01Z",
    }
    r = parse_post_view(pv)
    assert r["reply_parent_did"] == "did:plc:bbb" and r["reply_root_did"] == "did:plc:ccc"
    assert r["quote_did"] == "did:plc:ddd"
    assert r["mention_dids"] == ["did:plc:bbb"]
    assert r["hashtags"] == ["cleanshipping"]
    assert r["url_domains"] == ["nature.com"]
    assert r["link_title"] == "T"
    assert did_from_uri("at://did:web:x.org/app.bsky.feed.post/1") == "did:web:x.org"


def test_krippendorff_alpha():
    # perfect agreement
    d = np.array([["a", "b", "a", "c"], ["a", "b", "a", "c"]], dtype=object)
    assert krippendorff_alpha_nominal(d) == pytest.approx(1.0)
    # textbook example (Krippendorff 2011, nominal, 3 coders with missing): alpha ~= 0.743
    nan = None
    d = np.array([
        [1, 2, 3, 3, 2, 1, 4, 1, 2, nan, nan, nan],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, nan, 3],
        [nan, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, nan],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, nan],
    ], dtype=object)
    assert krippendorff_alpha_nominal(d) == pytest.approx(0.743, abs=0.002)
