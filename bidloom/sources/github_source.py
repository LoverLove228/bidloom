"""GitHub adapter: public issue search (REST) + optional Discussions (GraphQL).

Public search works without a token (shared limit: 10 requests/minute).
A fine-grained personal access token is optional and raises limits.
Issues/Discussions are candidate publications; the AI filter separates real
paid requests from feature requests, discussions and spam.
"""

from __future__ import annotations

import hashlib
import re
import time
from typing import Any
from urllib.parse import urlsplit

from ..models import FetchResult, RawPost
from ..utils import clean_html, normalize_text, truncate
from .base import API_UA, SourceAdapter, SourceHTTPError, http_get_json, http_request, parse_date

GITHUB_API = "https://api.github.com"


def _repo_from_issue(issue: dict[str, Any]) -> str | None:
    repo_url = str(issue.get("repository_url") or "")
    marker = "/repos/"
    if marker in repo_url:
        return repo_url.split(marker, 1)[1].strip("/") or None
    html_url = str(issue.get("html_url") or "")
    parts = [p for p in urlsplit(html_url).path.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return None


def _clean_markdown(raw: str | None) -> str:
    text = str(raw or "")
    # GitHub bodies are Markdown with occasional HTML; strip tags but keep text.
    if re.search(r"<[a-zA-Z][^>]*>", text):
        text = clean_html(text)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n"))
    return normalize_text(text)


def parse_issue(issue: dict[str, Any], *, query_label: str = "") -> RawPost | None:
    if "pull_request" in issue:
        return None
    url = str(issue.get("html_url") or "").strip()
    if not url:
        return None
    user = issue.get("user") or {}
    login = (user.get("login") or "").strip() or None
    labels = [str(item.get("name")) for item in (issue.get("labels") or []) if isinstance(item, dict) and item.get("name")]
    title = normalize_text(str(issue.get("title") or ""))[:300]
    body = truncate(_clean_markdown(issue.get("body")), 6000)
    if not title and not body:
        return None
    return RawPost(
        source="github",
        source_label="GitHub",
        external_id=str(issue.get("id") or url),
        url=url,
        title=title,
        body=body,
        published_at=parse_date(issue.get("created_at")),
        author_name=login,
        author_username=login,
        author_url=user.get("html_url") or (f"https://github.com/{login}" if login else None),
        community=_repo_from_issue(issue),
        is_order_listing=False,
        raw={
            "number": issue.get("number"),
            "state": issue.get("state"),
            "labels": labels,
            "comments": issue.get("comments"),
            "query_label": query_label,
        },
    )


class GitHubAdapter(SourceAdapter):
    key = "github"
    label = "GitHub"
    kind = "api"

    def _headers(self) -> dict[str, str]:
        headers = {
            "User-Agent": API_UA,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        token = (self.settings.github_token or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    @staticmethod
    def _rate_error(exc: SourceHTTPError, authenticated: bool) -> str:
        if exc.status == 403:
            hint = "" if authenticated else " Добавьте бесплатный GITHUB_TOKEN в .env, чтобы увеличить лимит."
            return f"GitHub API: лимит запросов или доступ запрещён (HTTP 403).{hint}"
        if exc.status == 429:
            return "GitHub API: превышен лимит запросов (HTTP 429)."
        return f"GitHub: {exc}"

    def _fetch_issues(self, *, limit: int | None) -> tuple[list[RawPost], list[str], int]:
        queries = self.cfg.get("queries") or []
        per_query = int(limit or self.cfg.get("limit_per_query") or 12)
        per_query = max(1, min(100, per_query))
        authenticated = bool((self.settings.github_token or "").strip())
        pause = 1.2 if authenticated else 2.6
        posts: list[RawPost] = []
        errors: list[str] = []
        raw_count = 0
        seen: set[str] = set()
        ok_queries = 0
        for index, item in enumerate(queries):
            if isinstance(item, str):
                query, query_label = item, ""
            elif isinstance(item, dict) and item.get("q"):
                query, query_label = str(item["q"]), str(item.get("label") or "")
            else:
                continue
            try:
                data = http_get_json(
                    f"{GITHUB_API}/search/issues",
                    params={"q": query, "sort": "created", "order": "desc", "per_page": per_query},
                    headers=self._headers(),
                    timeout=self.settings.http_timeout,
                    retries=1,
                )
            except SourceHTTPError as exc:
                errors.append(self._rate_error(exc, authenticated))
                continue
            except Exception as exc:  # defensive: isolation per query
                errors.append(f"GitHub: {type(exc).__name__}: {truncate(str(exc), 120)}")
                continue
            ok_queries += 1
            items = data.get("items") or []
            raw_count += len(items)
            for issue in items:
                post = parse_issue(issue, query_label=query_label)
                if post and post.url not in seen:
                    seen.add(post.url)
                    posts.append(post)
            if index < len(queries) - 1:
                time.sleep(pause)
        self._last_ok_queries = ok_queries
        self._last_total_queries = len(queries)
        return posts, errors, raw_count

    def _fetch_discussions(self, *, limit: int | None) -> tuple[list[RawPost], list[str], int]:
        token = (self.settings.github_token or "").strip()
        queries = self.cfg.get("discussion_queries") or []
        if not token or not queries:
            return [], [], 0
        per_query = max(1, min(50, int(limit or self.cfg.get("limit_per_query") or 12)))
        gql = """
        query($q: String!, $n: Int!) {
          search(query: $q, type: DISCUSSION, first: $n) {
            nodes {
              ... on Discussion {
                title url body createdAt
                author { login url }
                category { name }
                repository { nameWithOwner }
              }
            }
          }
        }
        """
        posts: list[RawPost] = []
        errors: list[str] = []
        raw_count = 0
        seen: set[str] = set()
        for index, item in enumerate(queries):
            query = item.get("q") if isinstance(item, dict) else str(item)
            if not query:
                continue
            try:
                response = http_request(
                    "POST",
                    f"{GITHUB_API}/graphql",
                    headers=self._headers(),
                    json_body={"query": gql, "variables": {"q": query, "n": per_query}},
                    timeout=self.settings.http_timeout,
                    retries=1,
                )
                data = response.json()
            except Exception as exc:
                errors.append(f"GitHub Discussions: {truncate(str(exc), 140)}")
                continue
            if data.get("errors"):
                errors.append("GitHub Discussions: " + truncate("; ".join(str(e.get("message")) for e in data["errors"]), 200))
                continue
            for node in (((data.get("data") or {}).get("search") or {}).get("nodes") or []):
                if not isinstance(node, dict) or not node.get("url"):
                    continue
                url = str(node["url"])
                if url in seen:
                    continue
                seen.add(url)
                raw_count += 1
                author = node.get("author") or {}
                login = author.get("login") if isinstance(author, dict) else None
                repo = (node.get("repository") or {}).get("nameWithOwner") if isinstance(node.get("repository"), dict) else None
                category = (node.get("category") or {}).get("name") if isinstance(node.get("category"), dict) else None
                body = truncate(_clean_markdown(node.get("body")), 6000)
                title = normalize_text(str(node.get("title") or ""))[:300]
                if not title and not body:
                    continue
                posts.append(
                    RawPost(
                        source=self.key,
                        source_label=self.label,
                        external_id="discussion:" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:16],
                        url=url,
                        title=title,
                        body=body,
                        published_at=parse_date(node.get("createdAt")),
                        author_name=login,
                        author_username=login,
                        author_url=(author.get("url") if isinstance(author, dict) else None),
                        community=" / ".join(p for p in [repo, category] if p) or None,
                        is_order_listing=False,
                        raw={"kind": "discussion", "repo": repo, "category": category},
                    )
                )
            if index < len(queries) - 1:
                time.sleep(1.2)
        return posts, errors, raw_count

    def fetch(self, *, limit: int | None = None) -> FetchResult:
        self._last_ok_queries = 0
        self._last_total_queries = 0
        issue_posts, issue_errors, issue_raw = self._fetch_issues(limit=limit)
        discussion_posts, discussion_errors, discussion_raw = self._fetch_discussions(limit=limit)
        posts = issue_posts + discussion_posts
        errors = issue_errors + discussion_errors
        if self._last_total_queries == 0 and not (self.cfg.get("discussion_queries") or []):
            raise SourceHTTPError("Запросы GitHub не настроены (config/sources.json → github.queries).")
        if issue_posts == [] and self._last_ok_queries == 0 and not discussion_posts:
            raise SourceHTTPError("; ".join(errors) or "GitHub API недоступен (лимит запросов или сеть).")
        status = "ok" if not errors else "partial"
        notes = [
            f"GitHub Search API: успешных запросов {self._last_ok_queries} из {self._last_total_queries}, найдено публикаций: {len(issue_posts)}.",
        ]
        if discussion_posts:
            notes.append(f"GitHub Discussions: {len(discussion_posts)} публикаций.")
        return FetchResult(
            source=self.key,
            posts=posts,
            status=status,
            error="; ".join(errors) if errors else None,
            raw_count=issue_raw + discussion_raw,
            notes=notes + errors,
        )
