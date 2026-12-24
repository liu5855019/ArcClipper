# main.py
# 桌面应用入口（项目根目录）。
# 用法:
#   python main.py                 正常启动
#   python main.py --smoke-test    离屏创建窗口后立即退出（打包验证）
#   python main.py --check-deps    检查 torch / cv2 / ultralytics 是否可用
#   python main.py --self-check    打印环境自检结果（JSON）
#   python main.py --worker job.json   内部使用：子进程执行流水线
import os
import sys
from pathlib import Path

from codes.pipeline.paths import is_frozen, resource_root
from codes.ui.core.anonymous_usage import ensure_udid, track_app_started

APP_NAME = "ArcClipper"
APP_VERSION = "1.5.0"


def _emit(text: str) -> None:
    """打印诊断信息；打包成窗口程序后没有控制台，额外保存一份到用户目录。"""
    print(text, end="")
    if not getattr(sys, "frozen", False):
        return
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home())
    try:
        target = base / "ArcClipper" / "diagnostics.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    except OSError:
        pass


def check_deps() -> int:
    import cv2
    import torch
    import ultralytics
    from PySide6 import __version__ as pyside_version

    _emit(
        f"PySide6     {pyside_version}\n"
        f"torch       {torch.__version__} (cuda={torch.cuda.is_available()})\n"
        f"opencv      {cv2.__version__}\n"
        f"ultralytics {ultralytics.__version__}\n"
        f"resource    {resource_root()}\n"
    )
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)

    if "--worker" in argv:
        index = argv.index("--worker")
        if index + 1 >= len(argv):
            print("--worker 需要 job.json 路径", file=sys.stderr)
            return 2
        from codes.pipeline.worker import main as worker_main

        return worker_main(argv[index + 1])

    if "--train" in argv:
        index = argv.index("--train")
        if index + 1 >= len(argv):
            print("--train 需要 job.json 路径", file=sys.stderr)
            return 2
        from codes.pipeline.train_action import main as train_main

        return train_main(argv[index + 1])

    if "--prepare" in argv:
        index = argv.index("--prepare")
        if index + 1 >= len(argv):
            print("--prepare 需要 job.json 路径", file=sys.stderr)
            return 2
        from codes.pipeline.train_action import prepare_main

        return prepare_main(argv[index + 1])

    if "--check-deps" in argv:
        return check_deps()

    if "--self-check" in argv:
        import json

        from codes.pipeline.selfcheck import check_environment

        _emit(json.dumps(check_environment(), ensure_ascii=False, indent=2) + "\n")
        return 0

    if "--smoke-test" in argv:
        # 无显示器环境（CI / 打包验证）也能创建窗口
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI", 10))

    # 匿名使用统计：只上报启动事件，smoke-test 不上报，失败静默。
    from codes.ui.core.app_settings import AppSettings

    settings = AppSettings()
    if "--smoke-test" not in argv:
        track_app_started(APP_VERSION, packaged=is_frozen(), udid=ensure_udid(settings))

    from codes.ui.pages.window import MainWindow

    window = MainWindow(settings)
    window.show()

    if "--smoke-test" in argv:
        QTimer.singleShot(0, app.quit)

    return app.exec()


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    raise SystemExit(main())
