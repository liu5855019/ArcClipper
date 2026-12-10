# ArcClipper
乒乓球视频自动剪辑 - Automatic Table Tennis Video Clipping

乒乓球视频自动剪辑：抽帧 → 人物检测 → 选区找人 → 动作分类 → 帧状态 → 状态平滑 → 滑动投票 →（可选）标注视频 → 回合分段 → 合成成片。
桌面界面使用 `codes/pipeline/` 里的流水线。

> 要求固定镜头拍摄。用 `yolo26n.pt` 检测 person，只保留检测框中心点落在选区内的运动员；
> 动作分类用 `player_action.pt`（发球 / 捡球 / 打球 / 准备打球 / 站立）。两个模型已随仓库提供，路径可在「设置」页替换。
> 每个任务的配置写入 `task.json`，界面支持选区编辑、逐帧预览、任务续跑与分段编辑。

## 环境要求

- Windows 10 / 11（64 位，仅支持 Windows）
- Python 3.12 / 3.13（推荐 3.13.11，即 `requirements.txt` 验证过的版本；3.10/3.11 装不上 `numpy==2.5.5`，3.14 缺预编译包）
  - 注意 `setup.ps1` 只做 `python -m venv`，**不校验 Python 版本**，请先自行装对版本
- FFmpeg（`ffmpeg` / `ffprobe` 需在 PATH 中）
- `models/` 下的 `yolo26n.pt`（人物检测）与 `player_action.pt`（动作分类），仓库已自带

## 首次安装

```powershell
.\setup.ps1
```

脚本会在项目根目录创建 `.venv`，并安装 `requirements.txt` 中的全部依赖：运行时依赖 + 打包 / 静态检查工具（全部固定到具体版本 `==`，换机器重装结果一致）。

## 启动界面

```powershell
.\.venv\Scripts\python.exe main.py
```

入口在项目根目录，也可以先激活虚拟环境再运行 `python main.py`。

界面左侧有三个页面：

- **任务**：落地页点「开始剪辑」选择视频，进入两步向导 —— 第 1 步「视频与选区」拖滑条选帧、拖 4~6 个点圈出活动区域；第 2 步「参数与输出」查看视频信息、按视频修改参数
- **任务列表**：一个视频一条任务。双击任务进入详情页，实时查看阶段进度、日志和产物；详情页可继续 / 编辑 / 取消任务
- **设置**：环境自检（ffmpeg、模型、torch、输出目录剩余空间）、输出位置、视频参数模板

用法：

1. 在「任务」页点「开始剪辑」选择视频（也可以直接把视频拖进窗口；一条视频一个任务，选定后不能更换）
2. 第 1 步拖动预览帧滑条，再用 4~6 个点圈出球员活动区域（底部可改点数、可「重置选区」）
3. 点「下一步：确认信息」；第 2 步的参数默认来自「设置」页模板，可以只针对这个视频修改（可「从模板重置」）
4. 点「开始任务」开始处理（输出位置在「设置」页统一配置），随后直接进入任务详情页
5. 详情页顶部有「开始任务」（继续 / 补跑）、「编辑任务」（载入选区和参数回向导）、「取消任务」；中间是阶段表（状态 / 耗时 / 产物）和实时日志
6. 双击阶段可打开产物：双击「人物检测」「选区找人」「动作分类」会生成并打开抽样可视化图（检测框、选区、保留/丢弃、动作标签）；双击「回合分段」进入分段编辑页（逐段播放、删除分段、重新合成）；双击「合成成片」直接打开成片；其余阶段打开对应产物
7. 阶段表的产物单元格可单个删除（`×`），删掉后该阶段回到「等待中」，下次运行重跑
8. 勾选「生成标注视频」后会额外产出带人物框、选区、动作和帧状态的 `*_4_3_class_frame_vote_annotated.mp4`；底部可播放成片、打开标注视频、打开目录或查看完整配置
9. 任务中断、失败或取消后，在详情页点「开始任务」继续；已完成的阶段会复用，只重跑未完成的阶段（未完成阶段留下的半成品会被清理，其它阶段的产物保留）

任务目录在输出位置下按视频名创建（源码运行默认 `<项目根>\output\<视频名>\`，打包后为 exe 同级的 `output\`，可在「设置」页修改输出位置）。
中间产物、`manifest.json` 和每个任务的 `task.json` 都会保存在这里，下次处理同一视频会自动复用已完成阶段。
想重跑某个阶段，直接在任务详情页把该阶段的产物删掉即可。

## 打包成 exe

```powershell
.\packaging\build.ps1            # 默认 --clean 清 PyInstaller 缓存
.\packaging\build.ps1 -NoClean   # 复用缓存，打包更快
```

产物为 `packaging\dist\ArcClipper\ArcClipper.exe`（onedir），分发时拷贝整个目录；`models/` 会一并打进包里。
exe 不带控制台窗口。每个任务的日志在任务目录的 `.run\` 下：`task.log`（界面显示的任务日志）、`bootstrap.log`（子进程 stdout/stderr）、`events.jsonl`（阶段进度事件）、`job.json`（本次运行配置）。

## 自检与诊断

```powershell
.\.venv\Scripts\python.exe main.py --check-deps   # PySide6 / torch / cv2 / ultralytics 版本
.\.venv\Scripts\python.exe main.py --self-check   # ffmpeg、模型、torch、输出目录等 JSON 自检
.\.venv\Scripts\python.exe main.py --smoke-test   # 离屏创建窗口后立即退出（打包验证用）
```

打包后的 exe 同样支持这三个参数。由于窗口程序没有控制台，结果会额外写入
`%LOCALAPPDATA%\ArcClipper\diagnostics.txt`。
「设置」页顶部也有环境自检行，可点「重新检测」随时查看 ffmpeg / 模型 / 输出目录状态。

## 目录结构

```
main.py             桌面入口（界面 / --worker / 自检 / 打包验证）
codes/ui/           桌面界面（主窗口、任务向导、任务列表与详情、选区编辑器、参数面板、设置页）
codes/pipeline/     流水线核心（配置、任务 JSON、阶段编排、复用缓存、worker 入口、可视化）
codes/tools/        抽帧、ffmpeg 查找 / 裁剪 / 合并工具
codes/logger/       loguru 日志封装
packaging/          PyInstaller 打包配置与脚本
models/             模型权重（yolo26n.pt、player_action.pt，随仓库提供）
settings.json       运行时生成的界面配置（输出位置、参数模板等，不入库）
output/             运行时生成的输出根目录（不入库）
```
