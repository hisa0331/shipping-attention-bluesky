"""Minimal XRPC client for the Bluesky AppView with retry / rate-limit handling.

Unauthenticated requests go to `api.appview`. If BSKY_HANDLE and
BSKY_APP_PASSWORD are set, a session is created on `api.pds` and requests are
sent there with a bearer token (the PDS proxies app.bsky.* calls to the AppView).
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Iterator

import requests

log = logging.getLogger("shipsense.collection")


class XrpcError(RuntimeError):
    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


class BlueskyClient:
    def __init__(self, appview: str = "https://api.bsky.app", pds: str = "https://bsky.social",
                 sleep_seconds: float = 0.3, max_retries: int = 6, timeout: int = 30,
                 handle: str | None = None, app_password: str | None = None):
        self.appview = appview.rstrip("/")
        self.pds = pds.rstrip("/")
        self.sleep_seconds = sleep_seconds
        self.max_retries = max_retries
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "shipsense-research/0.1 (academic research)"
        self._access_jwt: str | None = None
        self._refresh_jwt: str | None = None
        handle = handle or os.environ.get("BSKY_HANDLE")
        app_password = app_password or os.environ.get("BSKY_APP_PASSWORD")
        if handle and app_password:
            self._login(handle, app_password)

    @classmethod
    def from_config(cls, cfg) -> "BlueskyClient":
        a = cfg["api"]
        return cls(a["appview"], a["pds"], a["sleep_seconds"], a["max_retries"], a["timeout"])

    @property
    def authenticated(self) -> bool:
        return self._access_jwt is not None

    @property
    def host(self) -> str:
        return self.pds if self.authenticated else self.appview

    def _login(self, handle: str, password: str) -> None:
        r = self.session.post(f"{self.pds}/xrpc/com.atproto.server.createSession",
                              json={"identifier": handle, "password": password}, timeout=self.timeout)
        if r.status_code != 200:
            raise XrpcError(f"login failed: {r.status_code} {r.text[:200]}")
        data = r.json()
        self._access_jwt, self._refresh_jwt = data["accessJwt"], data["refreshJwt"]
        log.info("authenticated as %s", data.get("handle"))

    def _refresh(self) -> None:
        r = self.session.post(f"{self.pds}/xrpc/com.atproto.server.refreshSession",
                              headers={"Authorization": f"Bearer {self._refresh_jwt}"}, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        self._access_jwt, self._refresh_jwt = data["accessJwt"], data["refreshJwt"]

    def get(self, method: str, **params: Any) -> dict:
        params = {k: v for k, v in params.items() if v is not None}
        url = f"{self.host}/xrpc/{method}"
        for attempt in range(self.max_retries + 1):
            headers = {"Authorization": f"Bearer {self._access_jwt}"} if self._access_jwt else {}
            try:
                r = self.session.get(url, params=params, headers=headers, timeout=self.timeout)
            except requests.RequestException as e:
                wait = min(2 ** attempt, 60)
                log.warning("%s: %s; retry in %ss", method, e, wait)
                time.sleep(wait)
                continue
            if r.status_code == 200:
                time.sleep(self.sleep_seconds)
                return r.json()
            if r.status_code == 400 and "ExpiredToken" in r.text and self._refresh_jwt:
                self._refresh()
                continue
            if r.status_code == 429 or r.status_code >= 500:
                reset = r.headers.get("ratelimit-reset")
                wait = max(1.0, float(reset) - time.time()) if reset else min(2 ** attempt, 120)
                log.warning("%s: HTTP %s; waiting %.0fs", method, r.status_code, wait)
                time.sleep(min(wait, 900))
                continue
            raise XrpcError(f"{method} HTTP {r.status_code}: {r.text[:300]}", r.status_code)
        raise XrpcError(f"{method}: exhausted retries")

    def paginate(self, method: str, key: str, max_pages: int = 10_000, **params: Any) -> Iterator[dict]:
        """Yield items under `key` across cursor pages."""
        cursor = None
        for _ in range(max_pages):
            try:
                data = self.get(method, cursor=cursor, **params)
            except XrpcError as e:
                # unauthenticated cursor requests are refused (403): keep what we have
                if cursor is not None and e.status == 403:
                    log.debug("%s: pagination refused after first page", method)
                    return
                raise
            yield from data.get(key, [])
            cursor = data.get("cursor")
            if not cursor or not data.get(key):
                return
