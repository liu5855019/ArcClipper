# codes/analytics.py
# Aptabase 匿名使用统计：只在应用启动时上报一次，不追踪具体操作。
# UDID 存在 settings.json；事件只带 UDID 和是否打包，不含任何个人信息。
# 上报在后台线程里完成，失败静默，绝不影响主流程。
from __future__ import annotations

import asyncio
import threading
import uuid
from typing import Any

APP_KEY = "A-EU-1419864915"
UDID_KEY = "udid"


def ensure_udid(settings: Any) -> str:
    """从 settings.json 读取 UDID；没有或格式不对就生成一个并写回去。"""
    value = settings.value(UDID_KEY, "", type=str)
    try:
        uuid.UUID(value)
    except (ValueError, AttributeError):
        value = str(uuid.uuid4())
        settings.setValue(UDID_KEY, value)
    return value


def track_app_started(app_version: str, *, packaged: bool, udid: str) -> None:
    """后台线程上报一次启动事件，不等待结果。"""
    threading.Thread(
        target=_send_app_started,
        args=(app_version, packaged, udid),
        name="aptabase",
        daemon=True,
    ).start()


def _send_app_started(app_version: str, packaged: bool, udid: str) -> None:
    async def send() -> None:
        from aptabase import Aptabase

        # 异步上下文退出时会 flush 并关闭连接
        async with Aptabase(
            APP_KEY,
            app_version=app_version,
            is_debug=not packaged,
            timeout=8.0,
        ) as client:
            await client.track(
                "app_started",
                {"udid": udid, "packaged": int(packaged)},
            )

    try:
        asyncio.run(send())
    except Exception:  # noqa: BLE001, S110 - 统计失败不能影响主程序
        pass
