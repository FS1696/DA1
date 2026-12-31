"""Command line entry point (deployment spec sections 3.4 and 11).

    python -m app.main [--check-config | --check-source | --backfill | --once | --schedule]

Mode            What it does                                                Telegram
--check-config  checks the environment variables and the configuration     no message sent
                rules, group by group; touches no database and no network
--check-source  checks the data source credential and fetches a few days    not needed
                of one ticker
--backfill      refreshes the 5-year window and recomputes indicators,      not needed
                events and signals (``--tickers`` limits it to some tickers)
--once          runs the daily pipeline once, for the latest completed      required
                session (run it only after the market closed)
--schedule      runs the daily pipeline on the configured schedule; this     required
                is the default of the app container

This module only parses the arguments, loads and checks the configuration and starts the chosen
mode; it holds no business logic. A configuration that cannot run the chosen mode stops it
before anything starts, so a scheduler is never left running with a configuration that fails
every day.

Exit codes: 0 done (also NO_NEW_SESSION), 1 failed, 2 configuration or argument problem,
3 finished with problems (PARTIAL: some tickers failed or lack the session's candle).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final
from urllib.parse import urlsplit

from app.config import SOURCE_CREDENTIAL_ENV_VARS, ConfigError, Settings, load_settings
from app.data.collector import CollectorError, SourceError, StockCollector
from app.data.repository import RepositoryError
from app.logging_config import configure_logging, secret_values
from app.scheduler.jobs import describe_schedule, run_scheduler
from app.services.pipeline import (
    STATUS_FAILED,
    STATUS_PARTIAL,
    PipelineResult,
    run_backfill_pipeline,
    run_daily_pipeline,
)

__all__ = [
    "Commands",
    "EXIT_CONFIG",
    "EXIT_FAILED",
    "EXIT_OK",
    "EXIT_PARTIAL",
    "SourceProbe",
    "build_parser",
    "describe_database",
    "main",
    "probe_source",
]

EXIT_OK: Final[int] = 0
EXIT_FAILED: Final[int] = 1
EXIT_CONFIG: Final[int] = 2
EXIT_PARTIAL: Final[int] = 3

MODE_CHECK_CONFIG: Final[str] = "check-config"
MODE_CHECK_SOURCE: Final[str] = "check-source"
MODE_BACKFILL: Final[str] = "backfill"
MODE_ONCE: Final[str] = "once"
MODE_SCHEDULE: Final[str] = "schedule"
TELEGRAM_MODES: Final[frozenset[str]] = frozenset({MODE_ONCE, MODE_SCHEDULE})
TICKER_MODES: Final[frozenset[str]] = frozenset({MODE_BACKFILL, MODE_CHECK_SOURCE})

PROBE_DAYS: Final[int] = 10


# ---------------------------------------------------------------------------
# Kiểm tra nguồn dữ liệu (--check-source)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceProbe:
    """Result of fetching a few days of one ticker from the data source."""

    ticker: str
    source: str
    rows: int
    first_date: date | None
    last_date: date | None


def probe_source(settings: Settings, ticker: str, days: int = PROBE_DAYS) -> SourceProbe:
    """Fetch the last ``days`` calendar days of ``ticker`` to prove the credential works.

    Raises SourceError if the provider refuses the credential or the request, and
    CollectorError if its answer has an unexpected shape.
    """
    collector = StockCollector(settings)
    end = collector.market_today()
    frame = collector.fetch_daily_ohlcv(ticker, end - timedelta(days=days), end)
    dates = list(frame["trading_date"]) if len(frame) else []
    return SourceProbe(
        ticker=ticker,
        source=settings.data.source,
        rows=len(frame),
        first_date=min(dates) if dates else None,
        last_date=max(dates) if dates else None,
    )


@dataclass(frozen=True)
class Commands:
    """The actions ``main`` can start; tests replace them so nothing real runs."""

    daily: Callable[[Settings], PipelineResult] = run_daily_pipeline
    backfill: Callable[[Settings, Sequence[str] | None], PipelineResult] = run_backfill_pipeline
    schedule: Callable[[Settings, Callable[[], object]], None] = run_scheduler
    probe: Callable[[Settings, str], SourceProbe] = probe_source


# ---------------------------------------------------------------------------
# Dòng lệnh
# ---------------------------------------------------------------------------

_EPILOG = (
    "Mã thoát: 0 xong (kể cả NO_NEW_SESSION), 1 thất bại, 2 lỗi cấu hình hoặc tham số, "
    "3 hoàn tất nhưng có vấn đề (PARTIAL)."
)


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser; the five modes are mutually exclusive."""
    parser = argparse.ArgumentParser(
        prog="python -m app.main",
        description="Hệ thống phân tích cổ phiếu ngân hàng Việt Nam.",
        epilog=_EPILOG,
    )
    modes = parser.add_mutually_exclusive_group()
    for mode, text in (
        (MODE_CHECK_CONFIG, "kiểm tra biến môi trường và quy tắc cấu hình, không gửi tin"),
        (MODE_CHECK_SOURCE, "kiểm tra khóa nguồn dữ liệu và gọi thử dữ liệu một mã"),
        (MODE_BACKFILL, "tải lại cửa sổ 5 năm và tính lại chỉ báo, sự kiện, tín hiệu (không gửi tin)"),
        (MODE_ONCE, "chạy pipeline một lần cho phiên đã hoàn tất mới nhất (có gửi Telegram)"),
        (MODE_SCHEDULE, "chạy pipeline theo lịch cấu hình (có gửi Telegram); chế độ mặc định"),
    ):
        modes.add_argument(f"--{mode}", dest="mode", action="store_const", const=mode, help=text)
    parser.set_defaults(mode=MODE_SCHEDULE)
    parser.add_argument(
        "--tickers",
        metavar="ACB,VCB",
        help="danh sách mã cách nhau bởi dấu phẩy; dùng với --backfill (nhiều mã) "
        "hoặc --check-source (đúng một mã)",
    )
    return parser


def _parse_tickers(raw: str) -> tuple[str, ...]:
    """Split ``ACB, vcb,ACB`` into ``("ACB", "VCB")``: upper case, no repeats, order kept."""
    return tuple(dict.fromkeys(part.strip().upper() for part in raw.split(",") if part.strip()))


def _parse_arguments(argv: Sequence[str] | None) -> tuple[str, tuple[str, ...] | None]:
    parser = build_parser()
    args = parser.parse_args(argv)
    tickers: tuple[str, ...] | None = None
    if args.tickers is not None:
        if args.mode not in TICKER_MODES:
            parser.error("--tickers chỉ dùng với --backfill hoặc --check-source.")
        tickers = _parse_tickers(args.tickers)
        if not tickers:
            parser.error("--tickers không có mã nào.")
        if args.mode == MODE_CHECK_SOURCE and len(tickers) != 1:
            parser.error("--check-source chỉ gọi thử một mã: truyền đúng một mã vào --tickers.")
    return args.mode, tickers


# ---------------------------------------------------------------------------
# --check-config
# ---------------------------------------------------------------------------


def describe_database(url: str) -> str:
    """Return the database target without user name or password, e.g. ``postgresql+psycopg://db:5432/x``."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
        port = parts.port
    except ValueError:
        return "(không đọc được DATABASE_URL)"
    if not host:
        return "(không đọc được DATABASE_URL)"
    where = f"{host}:{port}" if port else host
    return f"{parts.scheme}://{where}{parts.path}"


def _print_problems(problems: Sequence[str]) -> None:
    for problem in problems:
        print(f"    - {problem}")


def check_config(settings: Settings) -> int:
    """Report the two configuration groups; return EXIT_OK when both are valid, else EXIT_CONFIG.

    Group 1 is what every mode needs (database, data source, tickers, schedule, analysis
    parameters, log level); group 2 is the Telegram setting that only --once and --schedule need.
    Nothing is connected, fetched or sent.
    """
    base = settings.problems(require_telegram=False)
    telegram = [problem for problem in settings.problems(require_telegram=True) if problem not in base]
    credentials = " hoặc ".join(SOURCE_CREDENTIAL_ENV_VARS.get(settings.data.source, ()))
    print("Kiểm tra cấu hình: chỉ đọc biến môi trường; không kết nối database, không gọi nguồn "
          "dữ liệu, không gửi tin Telegram.")
    print()
    print("Nhóm 1 - Cơ sở (database, nguồn dữ liệu, danh sách mã, lịch chạy, tham số phân tích, "
          "log; cần cho mọi chế độ): " + ("LỖI" if base else "HỢP LỆ"))
    if base:
        _print_problems(base)
    else:
        print(f"    database      : {describe_database(settings.database_url)}")
        print(f"    nguồn dữ liệu : {settings.data.source} (khóa đọc từ {credentials})")
        print(f"    danh sách mã  : {len(settings.tickers)} mã")
        print(f"    lịch chạy     : {describe_schedule(settings)}")
    print("Nhóm 2 - Telegram (bot token, chat id; chỉ bắt buộc cho --once và --schedule): "
          + ("LỖI" if telegram else "HỢP LỆ"))
    if telegram:
        _print_problems(telegram)
    print()
    if not base and not telegram:
        print("Kết luận: cấu hình hợp lệ cho mọi chế độ.")
        return EXIT_OK
    if not base:
        print("Kết luận: --backfill và --check-source chạy được; --once và --schedule chưa chạy được.")
    else:
        print("Kết luận: chưa chạy được chế độ nào cho tới khi sửa nhóm 1.")
    return EXIT_CONFIG


# ---------------------------------------------------------------------------
# Các chế độ chạy
# ---------------------------------------------------------------------------


def _exit_code(status: str) -> int:
    if status == STATUS_FAILED:
        return EXIT_FAILED
    if status == STATUS_PARTIAL:
        return EXIT_PARTIAL
    return EXIT_OK


def _describe_result(result: PipelineResult) -> str:
    """One summary line (and the problems, if any) of a finished run."""
    parts = [
        f"Lượt chạy {result.run_id} ({result.mode}): {result.status}",
        f"phiên {result.session_date.isoformat() if result.session_date else 'không có'}",
        f"{result.tickers_ok} mã ổn, {result.tickers_failed} mã lỗi hoặc thiếu nến",
        f"{result.rows_saved} dòng giá đã lưu",
    ]
    if result.mode == "daily":
        parts.append(f"cảnh báo: {result.alerts_sent} đã gửi, {result.alerts_failed} lỗi")
        parts.append(f"bản tin: {result.summary or 'không gửi'}")
    lines = [" | ".join(parts)]
    lines += [f"  {ticker}: {reason}" for ticker, reason in result.problems.items()]
    if result.error_summary and not result.problems:
        lines.append(f"  {result.error_summary}")
    return "\n".join(lines)


def _report(result: PipelineResult) -> int:
    print(_describe_result(result))
    return _exit_code(result.status)


def _check_source(settings: Settings, ticker: str, commands: Commands) -> int:
    try:
        probe = commands.probe(settings, ticker)
    except SourceError as exc:
        print(f"Nguồn {settings.data.source} từ chối hoặc lỗi ({exc.code or 'không rõ mã'}): {exc}",
              file=sys.stderr)
        return EXIT_FAILED
    except CollectorError as exc:
        print(f"Nguồn {settings.data.source} trả dữ liệu sai định dạng: {exc}", file=sys.stderr)
        return EXIT_FAILED
    if probe.rows == 0:
        print(f"Nguồn {probe.source} trả lời được nhưng {probe.ticker} không có phiên nào trong "
              f"{PROBE_DAYS} ngày gần đây (có thể do kỳ nghỉ).")
    else:
        print(f"Nguồn {probe.source} hoạt động: {probe.ticker} có {probe.rows} phiên từ "
              f"{probe.first_date} đến {probe.last_date}.")
    return EXIT_OK


def main(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    commands: Commands | None = None,
) -> int:
    """Run the chosen mode and return the exit code (see the module docstring).

    argv: arguments without the program name; default is ``sys.argv[1:]``.
    environ: the environment to read the configuration from; default is ``os.environ``.
    commands: the actions to start; default is the real pipeline, scheduler and data source.
    """
    mode, tickers = _parse_arguments(argv)
    env = os.environ if environ is None else environ
    try:
        settings = load_settings(env)
    except ConfigError as exc:
        print(f"Không đọc được cấu hình:\n{exc}", file=sys.stderr)
        return EXIT_CONFIG
    if mode == MODE_CHECK_CONFIG:
        return check_config(settings)

    try:
        settings.validate(require_telegram=mode in TELEGRAM_MODES)
    except ConfigError as exc:
        print(f"Cấu hình chưa đủ để chạy --{mode}:\n{exc}", file=sys.stderr)
        return EXIT_CONFIG
    unknown = [ticker for ticker in tickers or () if ticker not in settings.tickers]
    if unknown:
        print(f"Mã không có trong cấu hình TICKERS: {unknown}", file=sys.stderr)
        return EXIT_CONFIG

    configure_logging(settings.log_level, secret_values(settings, env))
    actions = commands if commands is not None else Commands()
    try:
        if mode == MODE_CHECK_SOURCE:
            return _check_source(settings, (tickers or settings.tickers)[0], actions)
        if mode == MODE_BACKFILL:
            return _report(actions.backfill(settings, tickers))
        if mode == MODE_ONCE:
            return _report(actions.daily(settings))
        actions.schedule(settings, lambda: actions.daily(settings))
        return EXIT_OK
    except RepositoryError as exc:
        print(f"Lỗi cơ sở dữ liệu: {exc}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
