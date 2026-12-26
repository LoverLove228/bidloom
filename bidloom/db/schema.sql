-- Bidloom AI SQLite schema (version 5, migrated automatically in Database._migrate)

CREATE TABLE IF NOT EXISTS posts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    source_label TEXT NOT NULL,
    external_id TEXT NOT NULL,
    url TEXT NOT NULL,
    canonical_url TEXT NOT NULL UNIQUE,
    content_hash TEXT NOT NULL,
    simhash TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    author_name TEXT,
    author_username TEXT,
    author_url TEXT,
    community TEXT,
    published_at TEXT,
    fetched_at TEXT NOT NULL,
    detected_language TEXT,
    is_order_listing INTEGER NOT NULL DEFAULT 0,
    allow_external_ai INTEGER NOT NULL DEFAULT 1,
    raw_json TEXT NOT NULL DEFAULT '{}',
    processing_status TEXT NOT NULL DEFAULT 'pending',
    processing_error TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (source, external_id)
);
CREATE INDEX IF NOT EXISTS idx_posts_content_hash ON posts(content_hash);
CREATE INDEX IF NOT EXISTS idx_posts_fetched_at ON posts(fetched_at);
CREATE INDEX IF NOT EXISTS idx_posts_source ON posts(source);

CREATE TABLE IF NOT EXISTS leads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id INTEGER NOT NULL UNIQUE REFERENCES posts(id) ON DELETE CASCADE,
    base_score REAL NOT NULL DEFAULT 0,
    score REAL NOT NULL DEFAULT 0,
    score_breakdown_json TEXT NOT NULL DEFAULT '{}',
    feedback_adjustment REAL NOT NULL DEFAULT 0,
    is_commercial INTEGER NOT NULL DEFAULT 0,
    lead_type TEXT NOT NULL DEFAULT 'unknown',
    direct_contact INTEGER NOT NULL DEFAULT 0,
    country TEXT,
    contact_status TEXT NOT NULL DEFAULT 'not_found',
    budget_rub_estimate REAL,
    service_category TEXT NOT NULL DEFAULT 'none',
    service_label TEXT NOT NULL DEFAULT '',
    task_summary TEXT NOT NULL DEFAULT '',
    specialist TEXT,
    deadline TEXT,
    requirements_json TEXT NOT NULL DEFAULT '[]',
    intent_score REAL NOT NULL DEFAULT 0,
    specificity_score REAL NOT NULL DEFAULT 0,
    budget_stated INTEGER NOT NULL DEFAULT 0,
    budget_min REAL,
    budget_max REAL,
    budget_currency TEXT,
    budget_evidence TEXT,
    urgency TEXT NOT NULL DEFAULT 'unknown',
    urgency_score REAL NOT NULL DEFAULT 0,
    complexity TEXT NOT NULL DEFAULT 'medium',
    feasibility_score REAL NOT NULL DEFAULT 0,
    estimated_revenue_min REAL,
    estimated_revenue_max REAL,
    estimated_revenue_currency TEXT,
    recommended_service TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT 'other',
    facts_json TEXT NOT NULL DEFAULT '[]',
    assumptions_json TEXT NOT NULL DEFAULT '[]',
    red_flags_json TEXT NOT NULL DEFAULT '[]',
    reasoning TEXT NOT NULL DEFAULT '',
    analyzer TEXT NOT NULL DEFAULT 'heuristics',
    confidence REAL NOT NULL DEFAULT 0,
    contact_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'new',
    excluded_reason TEXT,
    is_favorite INTEGER NOT NULL DEFAULT 0,
    discovered_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    processed_at TEXT,
    archived_at TEXT,
    notified_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_leads_score ON leads(score);
CREATE INDEX IF NOT EXISTS idx_leads_status ON leads(status);
CREATE INDEX IF NOT EXISTS idx_leads_commercial ON leads(is_commercial);
CREATE INDEX IF NOT EXISTS idx_leads_urgency ON leads(urgency);
CREATE INDEX IF NOT EXISTS idx_leads_budget ON leads(budget_stated);
CREATE INDEX IF NOT EXISTS idx_leads_discovered ON leads(discovered_at);
-- Indexes on columns added in schema v2+ are created in Database._migrate()
-- AFTER ALTER TABLE for databases created by earlier versions.

CREATE TABLE IF NOT EXISTS replies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lead_id INTEGER NOT NULL UNIQUE REFERENCES leads(id) ON DELETE CASCADE,
    language TEXT NOT NULL DEFAULT 'ru',
    body TEXT NOT NULL,
    generator TEXT NOT NULL DEFAULT 'template',
    style TEXT NOT NULL DEFAULT 'detailed',
    is_user_edited INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reply_variants (
    lead_id INTEGER NOT NULL REFERENCES leads(id) ON DELETE CASCADE,
    style TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT 'ru',
    body TEXT NOT NULL,
    generator TEXT NOT NULL DEFAULT 'template',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (lead_id, style)
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lead_id INTEGER NOT NULL REFERENCES leads(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    weight REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_lead ON feedback(lead_id);

CREATE TABLE IF NOT EXISTS feature_stats (
    feature TEXT PRIMARY KEY,
    good REAL NOT NULL DEFAULT 0,
    bad REAL NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS source_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    status TEXT NOT NULL,
    fetched INTEGER NOT NULL DEFAULT 0,
    new_posts INTEGER NOT NULL DEFAULT 0,
    new_leads INTEGER NOT NULL DEFAULT 0,
    duplicates INTEGER NOT NULL DEFAULT 0,
    errors INTEGER NOT NULL DEFAULT 0,
    message TEXT NOT NULL DEFAULT '',
    duration_ms INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_source_runs_started ON source_runs(started_at);

CREATE TABLE IF NOT EXISTS source_state (
    source TEXT PRIMARY KEY,
    last_run_at TEXT,
    last_status TEXT,
    last_error TEXT,
    last_fetched INTEGER NOT NULL DEFAULT 0,
    last_new_posts INTEGER NOT NULL DEFAULT 0,
    last_new_leads INTEGER NOT NULL DEFAULT 0,
    last_duplicates INTEGER NOT NULL DEFAULT 0,
    last_duration_ms INTEGER NOT NULL DEFAULT 0,
    last_message TEXT NOT NULL DEFAULT '',
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lead_id INTEGER REFERENCES leads(id) ON DELETE SET NULL,
    chat_id TEXT,
    status TEXT NOT NULL,
    error TEXT,
    sent_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_notifications_sent ON notifications(sent_at);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    level TEXT NOT NULL DEFAULT 'info',
    lead_id INTEGER,
    message TEXT NOT NULL,
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_created ON events(created_at);
CREATE INDEX IF NOT EXISTS idx_events_level ON events(level);

-- Telegram-first features (v3) ------------------------------------------------
CREATE TABLE IF NOT EXISTS telegram_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL DEFAULT 'unknown',          -- channel | group | unknown
    username TEXT,                                 -- public username without @
    invite_hash TEXT,                              -- t.me/+hash (never auto-joined)
    chat_id INTEGER,                               -- resolved Telethon chat id
    internal_id INTEGER,                           -- entity.id used in t.me/c/<id>/<msg>
    title TEXT NOT NULL DEFAULT '',
    link TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    source_status TEXT NOT NULL DEFAULT 'new',     -- new | ok | warning | error | no_access | flood_wait
    last_check_at TEXT,
    last_success_at TEXT,
    last_error TEXT,
    processed_messages INTEGER NOT NULL DEFAULT 0,
    matched_messages INTEGER NOT NULL DEFAULT 0,
    last_message_id INTEGER NOT NULL DEFAULT 0,
    relevance_score REAL,
    added_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tg_sources_username ON telegram_sources(username);
CREATE INDEX IF NOT EXISTS idx_tg_sources_chat ON telegram_sources(chat_id);

CREATE TABLE IF NOT EXISTS telegram_keywords (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,                            -- hashtag | phrase
    value TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT 'ru',
    enabled INTEGER NOT NULL DEFAULT 1,
    is_default INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE (kind, value)
);

CREATE TABLE IF NOT EXISTS telegram_messages (
    source_id INTEGER NOT NULL REFERENCES telegram_sources(id) ON DELETE CASCADE,
    message_id INTEGER NOT NULL,
    matched INTEGER NOT NULL DEFAULT 0,
    lead_id INTEGER,
    processed_at TEXT NOT NULL,
    PRIMARY KEY (source_id, message_id)
);
CREATE INDEX IF NOT EXISTS idx_tg_messages_lead ON telegram_messages(lead_id);
