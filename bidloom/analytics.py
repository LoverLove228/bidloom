"""Aggregated statistics for the Streamlit dashboard and CLI.

Hard v5 filtering: statistics count ONLY valid main-source leads:
RU/EN language, RUB/USD or no budget, non-vacancy, status != 'excluded',
and never any marketplace / freelance-exchange source or other currency.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from .config import Settings
from .db import Database
from .models import FEEDBACK_LABELS, FeedbackKind
from .source_policy import excluded_source_keys
from .utils import utcnow


class Analytics:
    def __init__(self, repo: Database, settings: Settings | None = None):
        self.repo = repo
        self.settings = settings

    def stats(self) -> dict[str, Any]:
        now = utcnow()
        min_show = float(self.settings.min_score_to_show) if self.settings else 20.0
        excluded = excluded_source_keys()
        src_marks = ",".join("?" for _ in excluded)
        src_ok = f"p.source NOT IN ({src_marks})" if excluded else "1=1"
        base_params = list(excluded)
        valid_nosrc = (
            "l.status != 'excluded' "
            "AND l.direct_contact = 1 "
            "AND COALESCE(NULLIF(l.language, ''), 'other') IN ('ru', 'en') "
            "AND (l.budget_stated = 0 OR UPPER(COALESCE(l.budget_currency, '')) IN ('RUB', 'USD')) "
            "AND COALESCE(l.lead_type, '') != 'vacancy'"
        )
        base = f"{valid_nosrc} AND {src_ok}"
        lead_join = "FROM leads l JOIN posts p ON p.id = l.post_id"

        with self.repo.connect() as conn:
            def one(sql: str, extra: list[Any] | None = None) -> Any:
                return conn.execute(sql, base_params + list(extra or [])).fetchone()

            total_posts = int(one(f"SELECT COUNT(*) AS c FROM posts p WHERE {src_ok}")["c"])
            analyzed_posts = int(one(
                f"SELECT COUNT(*) AS c FROM posts p WHERE {src_ok} AND processing_status = 'processed'"
            )["c"])
            error_posts = int(one(
                f"SELECT COUNT(*) AS c FROM posts p WHERE {src_ok} AND processing_status = 'error'"
            )["c"])
            commercial = int(one(
                f"SELECT COUNT(*) AS c {lead_join} WHERE {base} AND l.is_commercial = 1 AND l.status != 'hidden'"
            )["c"])
            relevant = int(one(
                f"SELECT COUNT(*) AS c {lead_join} WHERE {base} AND l.is_commercial = 1 "
                "AND l.status != 'hidden' AND l.feasibility_score >= 0.35"
            )["c"])
            new_orders = int(one(
                f"SELECT COUNT(*) AS c {lead_join} WHERE {base} AND l.is_commercial = 1 "
                "AND l.lead_type = 'order' AND l.status = 'new' AND l.score >= ? AND l.feasibility_score >= 0.35",
                [min_show],
            )["c"])
            strong = int(one(
                f"SELECT COUNT(*) AS c {lead_join} WHERE {base} AND l.is_commercial = 1 "
                "AND l.status != 'hidden' AND l.score >= 75"
            )["c"])
            archived = int(one(
                f"SELECT COUNT(*) AS c {lead_join} WHERE {base} AND l.is_commercial = 1 AND l.status = 'archived'"
            )["c"])
            hidden_leads = int(one(
                f"SELECT COUNT(*) AS c {lead_join} WHERE {base} AND l.is_commercial = 1 AND l.status = 'hidden'"
            )["c"])
            very_strong = int(one(
                f"SELECT COUNT(*) AS c {lead_join} WHERE {base} AND l.is_commercial = 1 "
                "AND l.status != 'hidden' AND l.score >= 90"
            )["c"])
            processed = int(one(
                f"SELECT COUNT(*) AS c {lead_join} WHERE {base} AND l.is_commercial = 1 AND l.status = 'processed'"
            )["c"])
            favorites = int(one(
                f"SELECT COUNT(*) AS c {lead_join} WHERE {base} AND l.is_commercial = 1 "
                "AND l.is_favorite = 1 AND l.status != 'archived'"
            )["c"])
            replies = int(one(
                f"SELECT COUNT(*) AS c FROM replies r JOIN leads l ON l.id = r.lead_id "
                f"JOIN posts p ON p.id = l.post_id WHERE {base} AND l.is_commercial = 1 "
                "AND l.status NOT IN ('archived', 'hidden') AND l.feasibility_score >= 0.45"
            )["c"])
            edited_replies = int(one(
                f"SELECT COUNT(*) AS c FROM replies r JOIN leads l ON l.id = r.lead_id "
                f"JOIN posts p ON p.id = l.post_id WHERE {base} AND r.is_user_edited = 1"
            )["c"])
            llm_analyzed = int(one(
                f"SELECT COUNT(*) AS c {lead_join} WHERE {base} AND l.analyzer LIKE 'qwen%'"
            )["c"])
            avg_row = one(
                f"SELECT AVG(l.score) AS a, MAX(l.score) AS m {lead_join} "
                f"WHERE {base} AND l.is_commercial = 1 AND l.status != 'hidden'"
            )
            avg_commercial = float(avg_row["a"] or 0.0)
            max_score = float(avg_row["m"] or 0.0)
            avg_all_row = one(f"SELECT AVG(l.score) AS a {lead_join} WHERE {base}")
            avg_all = float(avg_all_row["a"] or 0.0)

            fb_rows = conn.execute(
                f"SELECT f.lead_id, f.kind FROM feedback f JOIN leads l ON l.id = f.lead_id "
                f"JOIN posts p ON p.id = l.post_id WHERE {base}",
                base_params,
            ).fetchall()
            feedback_counts: dict[str, int] = {k.value: 0 for k in FeedbackKind}
            evaluated_leads: set[int] = set()
            for row in fb_rows:
                feedback_counts[row["kind"]] = feedback_counts.get(row["kind"], 0) + 1
                evaluated_leads.add(int(row["lead_id"]))
            by_kind_leads: dict[str, set[int]] = {}
            for row in fb_rows:
                by_kind_leads.setdefault(row["kind"], set()).add(int(row["lead_id"]))
            contacted_leads = set().union(*(by_kind_leads.get(k, set()) for k in ("contacted", "replied", "won", "paid")))
            replied_leads = set().union(*(by_kind_leads.get(k, set()) for k in ("replied", "won", "paid")))
            won_leads = set().union(*(by_kind_leads.get(k, set()) for k in ("won", "paid")))
            paid_leads = by_kind_leads.get("paid", set())

            sources = conn.execute(
                f"""SELECT p.source AS source, p.source_label AS label, COUNT(*) AS posts,
                          SUM(CASE WHEN l.id IS NOT NULL AND {valid_nosrc} AND l.is_commercial = 1
                                   THEN 1 ELSE 0 END) AS commercial,
                          AVG(CASE WHEN l.id IS NOT NULL AND {valid_nosrc} AND l.is_commercial = 1
                                   THEN l.score END) AS avg_score,
                          MAX(CASE WHEN l.id IS NOT NULL AND {valid_nosrc} AND l.is_commercial = 1
                                   THEN l.score ELSE 0 END) AS max_score,
                          SUM(CASE WHEN l.id IS NOT NULL AND {valid_nosrc} AND l.is_commercial = 1
                                        AND r.id IS NOT NULL THEN 1 ELSE 0 END) AS drafts
                   FROM posts p
                   LEFT JOIN leads l ON l.post_id = p.id
                   LEFT JOIN replies r ON r.lead_id = l.id
                   WHERE {src_ok}
                   GROUP BY p.source, p.source_label
                   ORDER BY posts DESC, p.source""",
                base_params,
            ).fetchall()
            by_source = [
                {
                    "source": r["source"],
                    "label": r["label"],
                    "posts": int(r["posts"] or 0),
                    "commercial": int(r["commercial"] or 0),
                    "avg_score": round(float(r["avg_score"] or 0.0), 1),
                    "max_score": round(float(r["max_score"] or 0.0), 1),
                    "drafts": int(r["drafts"] or 0),
                }
                for r in sources
            ]

            services = conn.execute(
                f"""SELECT l.service_category, l.service_label, COUNT(*) AS c, AVG(l.score) AS avg_score
                    {lead_join} WHERE {base} AND l.is_commercial = 1
                    GROUP BY l.service_category, l.service_label ORDER BY c DESC, l.service_category""",
                base_params,
            ).fetchall()
            by_service = [
                {
                    "category": r["service_category"],
                    "label": r["service_label"] or r["service_category"],
                    "count": int(r["c"]),
                    "avg_score": round(float(r["avg_score"] or 0.0), 1),
                }
                for r in services
            ]

            day_rows = conn.execute(
                f"""SELECT substr(l.discovered_at, 1, 10) AS day,
                          COUNT(*) AS posts,
                          SUM(CASE WHEN l.is_commercial = 1 THEN 1 ELSE 0 END) AS commercial
                   {lead_join} WHERE {base} AND l.discovered_at >= ?
                   GROUP BY day ORDER BY day""",
                base_params + [(now - timedelta(days=13)).date().isoformat()],
            ).fetchall()
            day_map = {r["day"]: (int(r["posts"]), int(r["commercial"] or 0)) for r in day_rows}
            by_day = []
            for offset in range(13, -1, -1):
                day = (now - timedelta(days=offset)).date().isoformat()
                posts_n, comm_n = day_map.get(day, (0, 0))
                by_day.append({"day": day, "posts": posts_n, "commercial": comm_n})

            hist_rows = conn.execute(
                f"""SELECT CASE
                              WHEN l.score < 20 THEN '0–19'
                              WHEN l.score < 40 THEN '20–39'
                              WHEN l.score < 60 THEN '40–59'
                              WHEN l.score < 80 THEN '60–79'
                              ELSE '80–100' END AS bucket,
                          COUNT(*) AS c
                   {lead_join} WHERE {base} AND l.is_commercial = 1 GROUP BY bucket""",
                base_params,
            ).fetchall()
            histogram = {label: 0 for label in ["0–19", "20–39", "40–59", "60–79", "80–100"]}
            for r in hist_rows:
                histogram[r["bucket"]] = int(r["c"])

            notif = conn.execute(
                f"""SELECT n.status, COUNT(*) AS c FROM notifications n
                   LEFT JOIN leads l ON l.id = n.lead_id
                   LEFT JOIN posts p ON p.id = l.post_id
                   WHERE (n.lead_id IS NULL OR ({base}))
                   GROUP BY n.status""",
                base_params,
            ).fetchall()
            notifications = {r["status"]: int(r["c"]) for r in notif}

            type_rows = conn.execute(
                f"""SELECT l.lead_type, COUNT(*) AS c {lead_join}
                   WHERE {base} AND l.status != 'hidden'
                   GROUP BY l.lead_type ORDER BY c DESC""",
                base_params,
            ).fetchall()
            by_type = [{"type": r["lead_type"] or "unknown", "count": int(r["c"])} for r in type_rows]

            contact_rows = conn.execute(
                f"""SELECT l.contact_status, COUNT(*) AS c {lead_join}
                   WHERE {base} AND l.is_commercial = 1 AND l.status != 'hidden'
                   GROUP BY l.contact_status ORDER BY c DESC""",
                base_params,
            ).fetchall()
            by_contact = [{"status": r["contact_status"] or "not_found", "count": int(r["c"])} for r in contact_rows]

        evaluated = len(evaluated_leads)

        def rate(numerator: int | set[int]) -> float:
            value = len(numerator) if isinstance(numerator, set) else int(numerator)
            return round(100.0 * value / evaluated, 1) if evaluated else 0.0

        return {
            "total_posts": total_posts,
            "analyzed_posts": analyzed_posts,
            "error_posts": error_posts,
            "commercial_leads": commercial,
            "relevant_leads": relevant,
            "new_orders": new_orders,
            "strong_leads": strong,
            "very_strong_leads": very_strong,
            "archived": archived,
            "hidden_leads": hidden_leads,
            "processed": processed,
            "favorites": favorites,
            "replies": replies,
            "edited_replies": edited_replies,
            "llm_analyzed": llm_analyzed,
            "avg_commercial_score": round(avg_commercial, 1),
            "avg_all_score": round(avg_all, 1),
            "max_score": round(max_score, 1),
            "feedback_counts": feedback_counts,
            "feedback_labels": FEEDBACK_LABELS,
            "evaluated_leads": evaluated,
            "funnel": {
                "evaluated": evaluated,
                "contacted": len(contacted_leads),
                "replied": len(replied_leads),
                "won": len(won_leads),
                "paid": len(paid_leads),
                "contact_rate": rate(contacted_leads),
                "reply_rate": rate(replied_leads),
                "win_rate": rate(won_leads),
                "payment_rate": rate(paid_leads),
            },
            "by_source": by_source,
            "by_service": by_service,
            "by_type": by_type,
            "by_contact_status": by_contact,
            "by_day": by_day,
            "score_histogram": histogram,
            "notifications": notifications,
            "generated_at": now.isoformat(),
        }
