from __future__ import annotations

import ast
import dataclasses
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import ScheduleSettings, load_settings
from app.scheduler import jobs
from app.scheduler.jobs import (
    JOB_ID,
    JOB_NAME,
    build_scheduler,
    describe_schedule,
    make_job,
    register_daily_job,
    run_scheduler,
)

SETTINGS = load_settings({"DATABASE_URL": "postgresql+psycopg://u:p@db:5432/x", "FHSC_API_KEY": "k"})


class RecordingScheduler:
   

    def __init__(self) -> None:
        self.calls: list[tuple[object, dict]] = []

    def add_job(self, func, **kwargs):
        self.calls.append((func, kwargs))
        return SimpleNamespace(func=func, **kwargs)


def trigger_fields(trigger) -> dict[str, str]:
    return {field.name: str(field) for field in trigger.fields}


class Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def captured_logs():
    
    handler, logger = Capture(), logging.getLogger("app.scheduler.jobs")
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)

    def restore() -> None:
        logger.removeHandler(handler)
        logger.setLevel(previous)

    return handler, restore


# ===========================================================================
# Đăng ký job (mục 3.2 và ví dụ lịch chạy của đặc tả)
# ===========================================================================


def test_the_job_is_registered_like_the_spec_example():
    scheduler = RecordingScheduler()
    register_daily_job(scheduler, SETTINGS, lambda: None)
    ((func, kwargs),) = scheduler.calls
    assert callable(func)
    assert kwargs["id"] == "daily_stock_pipeline" == JOB_ID and kwargs["name"] == JOB_NAME
    assert kwargs["replace_existing"] is True and kwargs["max_instances"] == 1 and kwargs["coalesce"] is True
    fields = trigger_fields(kwargs["trigger"])
    assert (fields["day_of_week"], fields["hour"], fields["minute"]) == ("mon-fri", "16", "0")
    assert str(kwargs["trigger"].timezone) == "Asia/Ho_Chi_Minh"


def test_the_schedule_and_the_timezone_come_from_the_settings():
    custom = dataclasses.replace(
        SETTINGS, schedule=ScheduleSettings(day_of_week="mon,wed", hour=9, minute=30), timezone="UTC"
    )
    scheduler = RecordingScheduler()
    register_daily_job(scheduler, custom, lambda: None)
    trigger = scheduler.calls[0][1]["trigger"]
    fields = trigger_fields(trigger)
    assert (fields["day_of_week"], fields["hour"], fields["minute"]) == ("mon,wed", "9", "30")
    assert str(trigger.timezone) == "UTC"


def test_a_missed_run_is_not_caught_up_by_the_scheduler():
    
    scheduler = RecordingScheduler()
    register_daily_job(scheduler, SETTINGS, lambda: None)
    options = scheduler.calls[0][1]
    assert set(options) == {"trigger", "id", "name", "replace_existing", "max_instances", "coalesce"}
    assert "misfire_grace_time" not in options, "để mặc định 1 giây của APScheduler: lượt bỏ lỡ bị bỏ qua"
    assert "next_run_time" not in options and "jobstore" not in options


def test_registering_again_replaces_the_job_instead_of_adding_a_copy():
    scheduler = RecordingScheduler()
    register_daily_job(scheduler, SETTINGS, lambda: None)
    register_daily_job(scheduler, SETTINGS, lambda: None)
    assert [kwargs["id"] for _, kwargs in scheduler.calls] == [JOB_ID, JOB_ID]
    assert all(kwargs["replace_existing"] is True for _, kwargs in scheduler.calls)


def test_build_scheduler_creates_one_timezone_aware_scheduler_that_is_not_started():
    calls = []
    scheduler = build_scheduler(SETTINGS, lambda: calls.append("run"))
    assert {job.id for job in scheduler.get_jobs()} == {JOB_ID}
    assert str(scheduler.timezone) == "Asia/Ho_Chi_Minh" and not scheduler.running
    scheduler.get_jobs()[0].func()
    assert calls == ["run"], "job gọi đúng hàm pipeline được truyền vào"


def test_an_invalid_schedule_expression_is_rejected():
    broken = dataclasses.replace(SETTINGS, schedule=ScheduleSettings(day_of_week="xyz"))
    with pytest.raises(ValueError):
        register_daily_job(RecordingScheduler(), broken, lambda: None)


def test_describe_schedule():
    assert describe_schedule(SETTINGS) == "mon-fri 16:00 (Asia/Ho_Chi_Minh)"
    custom = dataclasses.replace(SETTINGS, schedule=ScheduleSettings(day_of_week="fri", hour=9, minute=5), timezone="UTC")
    assert describe_schedule(custom) == "fri 09:05 (UTC)"


# ===========================================================================
# Hàm bọc pipeline
# ===========================================================================


def test_the_job_calls_the_pipeline_once_without_arguments_and_logs_the_run():
    calls = []
    handler, restore = captured_logs()
    try:
        result = make_job(lambda *args, **kwargs: calls.append((args, kwargs)) or "bỏ qua kết quả")()
    finally:
        restore()
    assert result is None and calls == [((), {})]
    messages = [record.getMessage() for record in handler.records]
    assert any("bắt đầu" in text for text in messages) and any("kết thúc" in text for text in messages)
    assert all(record.levelno == logging.INFO for record in handler.records)


def test_a_failing_run_is_logged_with_its_traceback_and_does_not_stop_the_scheduler():
    outcomes = iter([RuntimeError("kết nối DB hỏng"), None])

    def pipeline():
        outcome = next(outcomes)
        if outcome:
            raise outcome

    handler, restore = captured_logs()
    try:
        job = make_job(pipeline)
        with pytest.raises(RuntimeError, match="kết nối DB hỏng"):
            job()
        assert job() is None, "lượt chạy tiếp theo vẫn hoạt động bình thường"
    finally:
        restore()
    errors = [record for record in handler.records if record.levelno == logging.ERROR]
    assert len(errors) == 1 and errors[0].exc_info and "kết nối DB hỏng" in str(errors[0].exc_info[1])
    assert any("kết thúc" in record.getMessage() for record in handler.records), "lượt thứ hai kết thúc"


def test_stop_signals_are_not_swallowed_by_the_job():
    for signal in (KeyboardInterrupt, SystemExit):
        def pipeline(signal=signal):
            raise signal()

        with pytest.raises(signal):
            make_job(pipeline)()


# ===========================================================================
# Chạy scheduler
# ===========================================================================


class SchedulerDouble:
    
    instances: list[SchedulerDouble] = []
    effect: type[BaseException] | None = None

    def __init__(self, **options) -> None:
        self.options, self.jobs, self.shutdowns, self.starts = options, [], [], 0
        self.running = False
        SchedulerDouble.instances.append(self)

    def add_job(self, func, **kwargs):
        self.jobs.append((func, kwargs))

    def start(self) -> None:
        self.starts += 1
        self.running = True
        if SchedulerDouble.effect is not None:
            raise SchedulerDouble.effect()
        self.running = False  # start() trả về vì scheduler đã bị shutdown ở nơi khác

    def shutdown(self, wait: bool = True) -> None:
        self.shutdowns.append(wait)
        self.running = False


def run_with_double(effect):
    real = jobs.BlockingScheduler
    jobs.BlockingScheduler = SchedulerDouble
    SchedulerDouble.instances, SchedulerDouble.effect = [], effect
    try:
        outcome = None
        try:
            run_scheduler(SETTINGS, lambda: None)
        except BaseException as exc:  # noqa: BLE001
            outcome = exc
        return list(SchedulerDouble.instances), outcome
    finally:
        jobs.BlockingScheduler = real
        SchedulerDouble.effect = None


def test_run_scheduler_builds_exactly_one_scheduler_and_stops_cleanly_on_interrupt():
    for stop in (KeyboardInterrupt, SystemExit):
        instances, outcome = run_with_double(stop)
        assert outcome is None, "dừng bằng Ctrl-C hoặc SystemExit thì hàm trả về bình thường"
        (scheduler,) = instances
        assert scheduler.starts == 1 and scheduler.shutdowns == [False], "không chờ job đang chạy"
        assert scheduler.options == {"timezone": "Asia/Ho_Chi_Minh"}
        ((_, kwargs),) = scheduler.jobs
        assert kwargs["id"] == JOB_ID


def test_run_scheduler_does_not_shut_down_a_scheduler_that_already_stopped():
    (scheduler,), outcome = run_with_double(None)
    assert outcome is None and scheduler.starts == 1 and scheduler.shutdowns == []


def test_an_unexpected_error_still_shuts_the_scheduler_down_and_is_raised():
    (scheduler,), outcome = run_with_double(RuntimeError)
    assert isinstance(outcome, RuntimeError) and scheduler.shutdowns == [False]


def test_run_scheduler_logs_the_schedule_and_the_stop():
    handler, restore = captured_logs()
    try:
        run_with_double(KeyboardInterrupt)
    finally:
        restore()
    messages = " | ".join(record.getMessage() for record in handler.records)
    assert "mon-fri 16:00 (Asia/Ho_Chi_Minh)" in messages and "nhận tín hiệu dừng" in messages
    assert "đã dừng" in messages


# ===========================================================================
# Kiến trúc: scheduler không chứa logic nghiệp vụ (mục 11)
# ===========================================================================


def test_the_scheduler_module_has_no_business_logic_dependencies():
    tree = ast.parse(Path(jobs.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    allowed = {"__future__", "logging", "time", "collections.abc", "typing",
               "apscheduler.job", "apscheduler.schedulers.blocking", "apscheduler.triggers.cron",
               "app.config"}
    assert imported <= allowed, f"import ngoài danh sách cho phép: {sorted(imported - allowed)}"
    assert not [name for name in imported if name.startswith("app.") and name != "app.config"]
