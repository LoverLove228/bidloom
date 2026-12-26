"""Interactive Telethon login (official Telegram API).

Usage:
    python scripts/login_telegram.py [--phone +79990000000]

Requires TELEGRAM_API_ID and TELEGRAM_API_HASH in .env. Telethon will ask for
the confirmation code (and 2FA password if enabled). The session file is stored
in data/ (gitignored). Only public channels/groups from config/sources.json are
read later by the adapter.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bidloom.cli import main  # noqa: E402

if __name__ == "__main__":
    args = ["login-telegram", *sys.argv[1:]]
    raise SystemExit(main(args))
