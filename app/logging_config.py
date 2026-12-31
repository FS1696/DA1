"""Logging setup (deployment spec 12.2): one format, and no secret ever reaches a log line.

The Telegram bot token travels inside the request URL, and ``urllib3`` writes that URL to its own
log at DEBUG level, a library the application cannot control. So the secrets are removed where
every record ends up, in the formatter: the message, its arguments and any traceback are all
scrubbed after formatting, whichever logger produced them.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterable, Mapping
from typing import Final
from urllib.parse import unquote, urlsplit

from app.config import SOURCE_CREDENTIAL_ENV_VARS, Settings

__all__ = ["LOG_FORMAT", "REDACTED", "RedactingFormatter", "configure_logging", "secret_values"]

LOG_FORMAT: Final[str] = "%(asctime)s %(levelname)s %(name)s: %(message)s"
REDACTED: Final[str] = "***"
# Chuỗi quá ngắn (ví dụ mật khẩu "1") sẽ làm hỏng cả những dòng log bình thường nếu bị thay thế.
MIN_SECRET_LENGTH: Final[int] = 6


class RedactingFormatter(logging.Formatter):
    """Formatter that replaces every known secret in the finished text with ``***``."""

    def __init__(self, secrets: Iterable[str] = (), fmt: str = LOG_FORMAT) -> None:
        super().__init__(fmt)
        # Thay chuỗi dài trước: một bí mật nằm trong bí mật khác không để lại phần dư.
        self._secrets = tuple(sorted({s for s in secrets if s}, key=len, reverse=True))

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        for secret in self._secrets:
            text = text.replace(secret, REDACTED)
        return text


def secret_values(settings: Settings, environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Return the secret strings of this configuration (longest first).

    They are the Telegram bot token, the database password (as written in DATABASE_URL and
    decoded), POSTGRES_PASSWORD and the credential of every data source found in ``environ``.
    Values shorter than ``MIN_SECRET_LENGTH`` are left out.
    """
    env = os.environ if environ is None else environ
    candidates = [settings.telegram.bot_token, env.get("POSTGRES_PASSWORD", "")]
    try:
        password = urlsplit(settings.database_url).password
    except ValueError:
        password = None
    if password:
        candidates += [password, unquote(password)]
    for names in SOURCE_CREDENTIAL_ENV_VARS.values():  # mọi nguồn, không chỉ nguồn đang dùng
        candidates += [env.get(name, "") for name in names]
    unique = {value.strip() for value in candidates if value and len(value.strip()) >= MIN_SECRET_LENGTH}
    return tuple(sorted(unique, key=len, reverse=True))


def configure_logging(level: str = "INFO", secrets: Iterable[str] = ()) -> None:
    """Send every log record to stderr in one format, with ``secrets`` scrubbed.

    Replaces the handlers of the root logger, so calling it twice never duplicates a line.
    Results meant for the operator are printed on stdout by the caller, not logged.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(RedactingFormatter(secrets))
    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level.upper())
