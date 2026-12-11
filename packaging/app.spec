# packaging/app.spec
# PyInstaller 打包配置（onedir，不要用 onefile：torch 太大，onefile 每次启动都要解压）
import os

from PyInstaller.utils.hooks import collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
CODES = os.path.join(ROOT, "codes")

# ultralytics 有大量动态导入，必须显式收集
hiddenimports = collect_submodules("ultralytics")

# 流水线里的算法模块是延迟 import 的（避免界面启动就加载 torch），
# 静态分析可能扫不到，这里显式列出来。
hiddenimports += [
    "codes.pipeline.runner",
    "codes.pipeline.worker",
    "codes.pipeline.errors",
    "codes.pipeline.visualize",
    "codes.ui.window",
    "codes.ui.params_panel",
    "codes.ui.worker_client",
    "codes.pipeline.classify_action",
    "codes.pipeline.classify_frame",
    "codes.pipeline.clip_video",
    "codes.tools.video_to_frames",
    "codes.tools.video_utils",
    "codes.ui.anonymous_usage",
    "aptabase",
    "httpx",
]

# 把模型一起打进去（models/ 已被 .gitignore 忽略，只在本地存在）
datas = []
models_dir = os.path.join(ROOT, "models")
if os.path.isdir(models_dir):
    datas.append((models_dir, "models"))

a = Analysis(
    [os.path.join(ROOT, "main.py")],
    pathex=[ROOT, CODES],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # 新界面不再使用 tkinter，排除掉可以少打几十 MB
    excludes=["tkinter", "PIL.ImageTk"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ArcClipper",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    # 窗口程序：不弹出黑色控制台。worker 子进程的日志写到 events.jsonl / worker.log。
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ArcClipper",
)
