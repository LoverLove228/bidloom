"""Reddit adapter: official OAuth API when configured, PullPush archive fallback.

Reddit's unauthenticated JSON endpoints are rate-limited/blocked for many
networks, so fresh data requires a free Reddit "script" app:
  REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET (https://www.reddit.com/prefs/apps)
The fallback uses the public PullPush API (a Reddit archive); its index can lag
behind by weeks, which is explicitly reported and penalized by freshness score.
"""

from __future__ import annotations

import time
from datetime import timedelta
from typing import Any

from ..models import FetchResult, RawPost
from ..utils import normalize_text, truncate, utcnow
from .base import API_UA, SourceAdapter, SourceHTTPError, http_get_json, http_request, parse_date

REDDIT_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
REDDIT_OAUTH_BASE = "https://oauth.reddit.com"
PULLPUSH_URL = "https://api.pullpush.io/reddit/search/submission/"


def _is_seller_title(title: str, tags: list[str]) -> bool:
    low = (title or "").lower()
    return any(tag.lower() in low for tag in tags)


def _reddit_post(data: dict[str, Any], *, subreddit: str, query: str | None, via: str) -> RawPost | None:
    post_id = str(data.get("id") or "").strip()
    title = normalize_text(str(data.get("title") or ""))[:300]
    if not post_id or not title:
        return None
    permalink = str(data.get("permalink") or "")
    if permalink.startswith("http"):
        url = permalink
    elif permalink:
        url = f"https://www.reddit.com{permalink if permalink.startswith('/') else '/' + permalink}"
    else:
        url = f"https://www.reddit.com/r/{subreddit}/comments/{post_id}/"
    author = str(data.get("author") or "").strip()
    if author.lower() in {"[deleted]", "deleted", "automoderator"}:
        author = ""
    raw_body = str(data.get("selftext") or "")
    if raw_body.strip().lower() in {"[removed]", "[deleted]"}:
        raw_body = ""
    body = truncate(normalize_text(raw_body), 6000)
    published = parse_date(data.get("created_utc") or data.get("created"))
    return RawPost(
        source="reddit",
        source_label="Reddit",
        external_id=post_id,
        url=url,
        title=title,
        body=body,
        published_at=published,
        author_name=author or None,
        author_username=author or None,
        author_url=f"https://www.reddit.com/user/{author}" if author else None,
        community=f"r/{subreddit}",
        is_order_listing=False,
        raw={
            "subreddit": subreddit,
            "query": query,
            "via": via,
            "score": data.get("score"),
            "num_comments": data.get("num_comments"),
            "link_flair_text": data.get("link_flair_text"),
            "is_self": data.get("is_self"),
            "url": data.get("url"),
        },
    )


class RedditAdapter(SourceAdapter):
    key = "reddit"
    label = "Reddit"
    kind = "api"

    def _seller_tags(self) -> list[str]:
        return [str(t) for t in (self.cfg.get("seller_title_tags") or ["[for hire]", "[forhire]", "(for hire)", "[fh]", "[offer]"])]

    def _max_age_days(self) -> int:
        return int(self.cfg.get("max_age_days") or 120)

    def _recent(self, published, cutoff) -> bool:
        return published is None or published >= cutoff

    # ------------------------------------------------------------- OAuth API
    def _oauth_token(self) -> str:
        client_id = (self.settings.reddit_client_id or "").strip()
        client_secret = (self.settings.reddit_client_secret or "").strip()
        if not client_id or not client_secret:
            raise SourceHTTPError("Reddit OAuth не настроен (REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET).")
        response = http_request(
            "POST",
            REDDIT_TOKEN_URL,
            auth=(client_id, client_secret),
            data={"grant_type": "client_credentials"},
            headers={"User-Agent": self.settings.reddit_user_agent, "Accept": "application/json"},
            timeout=self.settings.http_timeout,
            retries=2,
        )
        try:
            token = response.json().get("access_token")
        except ValueError:
            token = None
        if not token:
            raise SourceHTTPError("Reddit OAuth не вернул access_token.")
        return str(token)

    def _fetch_oauth(self, *, max_age_days: int) -> tuple[list[RawPost], list[str], int]:
        token = self._oauth_token()
        headers = {"User-Agent": self.settings.reddit_user_agent, "Authorization": f"Bearer {token}", "Accept": "application/json"}
        cutoff = utcnow() - timedelta(days=max_age_days)
        seller_tags = self._seller_tags()
        searches = self.cfg.get("oauth_searches") or [{"subreddit": "forhire", "query": None, "limit": 100}]
        posts: list[RawPost] = []
        errors: list[str] = []
        seen: set[str] = set()
        raw_count = 0
        for idx, search in enumerate(searches):
            subreddit = str(search.get("subreddit") or "forhire").strip().lstrip("r/")
            query = search.get("query")
            limit = max(1, min(100, int(search.get("limit") or 100)))
            if query:
                url = f"{REDDIT_OAUTH_BASE}/r/{subreddit}/search"
                params: dict[str, Any] = {"q": str(query), "restrict_sr": 1, "sort": "new", "t": "month", "limit": limit, "raw_json": 1}
            else:
                url = f"{REDDIT_OAUTH_BASE}/r/{subreddit}/new"
                params = {"limit": limit, "raw_json": 1}
            try:
                data = http_get_json(url, params=params, headers=headers, timeout=self.settings.http_timeout, retries=2)
            except SourceHTTPError as exc:
                errors.append(f"r/{subreddit}: {exc}")
                continue
            children = ((data.get("data") or {}).get("children") or [])
            raw_count += len(children)
            for child in children:
                if not isinstance(child, dict) or child.get("kind") != "t3":
                    continue
                item = child.get("data") or {}
                if item.get("stickied"):
                    continue
                title = str(item.get("title") or "")
                if _is_seller_title(title, seller_tags):
                    continue
                post = _reddit_post(item, subreddit=subreddit, query=str(query) if query else None, via="oauth")
                if post and post.external_id not in seen and self._recent(post.published_at, cutoff):
                    seen.add(post.external_id)
                    posts.append(post)
            if idx < len(searches) - 1:
                time.sleep(0.8)
        return posts, errors, raw_count

    # -------------------------------------------------------- PullPush archive
    def _fetch_pullpush(self, *, max_age_days: int) -> tuple[list[RawPost], list[str], int]:
        cutoff = utcnow() - timedelta(days=max_age_days)
        seller_tags = self._seller_tags()
        queries = self.cfg.get("pullpush_queries") or [{"subreddit": "forhire", "size": 100}]
        posts: list[RawPost] = []
        errors: list[str] = []
        seen: set[str] = set()
        raw_count = 0
        ok_queries = 0
        for idx, query_cfg in enumerate(queries):
            subreddit = str(query_cfg.get("subreddit") or "forhire").strip().lstrip("r/")
            params: dict[str, Any] = {
                "subreddit": subreddit,
                "size": max(1, min(100, int(query_cfg.get("size") or 100))),
                "sort": "desc",
                "sort_type": "created_utc",
            }
            if query_cfg.get("q"):
                params["q"] = str(query_cfg["q"])
            try:
                data = http_get_json(
                    PULLPUSH_URL,
                    params=params,
                    headers={"User-Agent": API_UA, "Accept": "application/json"},
                    timeout=min(18.0, max(8.0, self.settings.http_timeout)),
                    retries=1,
                )
            except SourceHTTPError as exc:
                errors.append(f"PullPush r/{subreddit}: {exc}")
                if "Сетевая ошибка" in str(exc) or exc.status in {403, 429}:
                    break
                continue
            ok_queries += 1
            items = data.get("data") or []
            raw_count += len(items)
            for item in items:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or "")
                if _is_seller_title(title, seller_tags):
                    continue
                post = _reddit_post(item, subreddit=subreddit, query=query_cfg.get("q"), via="pullpush")
                if post and post.external_id not in seen and self._recent(post.published_at, cutoff):
                    seen.add(post.external_id)
                    posts.append(post)
            if idx < len(queries) - 1:
                time.sleep(1.0)
        if ok_queries == 0 and queries:
            raise SourceHTTPError("; ".join(errors) or "PullPush API недоступен.")
        return posts, errors, raw_count

    def fetch(self, *, limit: int | None = None) -> FetchResult:
        max_age_days = self._max_age_days()
        notes: list[str] = []
        errors: list[str] = []
        posts: list[RawPost] = []
        raw_count = 0

        oauth_posts: list[RawPost] = []
        oauth_ok = False
        if self.settings.reddit_oauth_configured:
            try:
                oauth_posts, oauth_errors, oauth_raw = self._fetch_oauth(max_age_days=max_age_days)
                raw_count += oauth_raw
                errors.extend(oauth_errors)
                oauth_ok = len(oauth_errors) == 0 or bool(oauth_posts)
                notes.append(f"Reddit OAuth API: получено {len(oauth_posts)} публикаций (без seller-тегов).")
                posts.extend(oauth_posts)
            except SourceHTTPError as exc:
                errors.append(f"Reddit OAuth: {exc}")
        else:
            notes.append("Reddit OAuth не настроен (REDDIT_CLIENT_ID/SECRET) — используется публичный архив PullPush.")

        need_fallback = not oauth_posts and bool(self.cfg.get("use_pullpush_fallback", True))
        if need_fallback:
            try:
                pp_posts, pp_errors, pp_raw = self._fetch_pullpush(max_age_days=max_age_days)
                raw_count += pp_raw
                errors.extend(pp_errors)
                existing = {p.external_id for p in posts}
                new_pp = [p for p in pp_posts if p.external_id not in existing]
                posts.extend(new_pp)
                latest = max((p.published_at for p in new_pp if p.published_at), default=None)
                lag_note = f"; самая свежая запись в выдаче: {latest.date().isoformat()}" if latest else ""
                notes.append(
                    f"PullPush (публичный архив Reddit): получено {len(new_pp)} публикаций{lag_note}. "
                    "Индекс PullPush может отставать от Reddit; для свежих данных настройте OAuth."
                )
                if self.settings.reddit_oauth_configured:
                    errors.append("OAuth не дал результатов — использован PullPush.")
                elif not new_pp:
                    errors.append("PullPush не вернул подходящих публикаций.")
            except SourceHTTPError as exc:
                errors.append(f"PullPush: {exc}")

        if not posts and errors:
            raise SourceHTTPError("Reddit недоступен: " + "; ".join(errors))
        if not posts and not notes:
            raise SourceHTTPError("Reddit недоступен: нет данных.")

        via = "oauth" if oauth_posts else "pullpush"
        if errors and (via == "pullpush" and self.settings.reddit_oauth_configured):
            status = "partial"
        elif self.settings.reddit_oauth_configured and not oauth_ok:
            status = "partial"
        else:
            status = "ok" if not errors else "partial"
        return FetchResult(
            source=self.key,
            posts=posts,
            status=status,
            error="; ".join(errors) if errors else None,
            raw_count=raw_count,
            notes=notes + errors,
        )
