from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Final

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from app.config import Settings

if TYPE_CHECKING:
    from apscheduler.job import Job

__all__ = [
    "JOB_ID",
    "JOB_NAME",
    "build_scheduler",
    "describe_schedule",
    "make_job",
    "register_daily_job",
    "run_scheduler",
]

logger = logging.getLogger(__name__)

# Id cố định: đăng ký lại cùng id thay thế job cũ chứ không tạo thêm bản sao.
JOB_ID: Final[str] = "daily_stock_pipeline"
JOB_NAME: Final[str] = "Daily stock pipeline"


def describe_schedule(settings: Settings) -> str:
    
    schedule = settings.schedule
    return f"{schedule.day_of_week} {schedule.hour:02d}:{schedule.minute:02d} ({settings.timezone})"


def make_job(pipeline: Callable[[], object]) -> Callable[[], None]:
    

    def run() -> None:
        started = time.monotonic()
        logger.info("Scheduler: bắt đầu lượt chạy theo lịch.")
        try:
            pipeline()
        except Exception:
            logger.exception(
                "Scheduler: lượt chạy theo lịch thất bại sau %.1f giây.", time.monotonic() - started
            )
            raise
        logger.info(
            "Scheduler: lượt chạy theo lịch kết thúc sau %.1f giây.", time.monotonic() - started
        )

    return run


def register_daily_job(
    scheduler: BlockingScheduler, settings: Settings, pipeline: Callable[[], object]
) -> Job:
    
    schedule = settings.schedule
    trigger = CronTrigger(
        day_of_week=schedule.day_of_week,
        hour=schedule.hour,
        minute=schedule.minute,
        timezone=settings.timezone,
    )
    return scheduler.add_job(
        make_job(pipeline),
        trigger=trigger,
        id=JOB_ID,
        name=JOB_NAME,
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )


def build_scheduler(settings: Settings, pipeline: Callable[[], object]) -> BlockingScheduler:
    
    scheduler = BlockingScheduler(timezone=settings.timezone)
    register_daily_job(scheduler, settings, pipeline)
    return scheduler


def run_scheduler(settings: Settings, pipeline: Callable[[], object]) -> None:
    
    scheduler = build_scheduler(settings, pipeline)
    logger.info("Scheduler: khởi động, lịch %s.", describe_schedule(settings))
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler: nhận tín hiệu dừng.")
    finally:
        if scheduler.running:
            scheduler.shutdown(wait=False)
        logger.info("Scheduler: đã dừng.")
