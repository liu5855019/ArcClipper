# ArcClipper
乒乓球自动剪辑

乒乓球视频自动剪辑：抽帧 → 人物检测 → 选区找人 → 动作分类 → 帧状态 → 平滑 → 投票 →（可选）标注视频 → 按回合裁剪。
桌面界面使用 `codes/pipeline/` 里的流水线。

> 开发中：界面已支持单视频、逐帧预览和 4~6 点选区，每个任务的配置写入 `task.json`。
> 当前用 `yolo26n.pt` 检测 person（要求固定镜头），只保留检测框中心点落在选区内的运动员。

## 环境要求

- Windows 10 / 11（64 位，仅支持 Windows）
- Python 3.12 或 3.13（推荐 3.13）
- FFmpeg（`ffmpeg` / `ffprobe` 需在 PATH 中）
- `models/` 下需要 `yolo26n.pt` 与 `player_action.pt`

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

- **开始剪辑**：分两步。第 1 步添加视频（一次一个，要求固定镜头）、拖动滑条选帧并拖 4~6 个点圈出活动区域；第 2 步查看视频信息、按视频修改参数
- **任务列表**：一个视频一条任务。双击任务进入详情页，实时查看处理阶段、日志和产物；双击已完成的阶段可打开该阶段产物；未完成的任务可以在详情页点「开始任务」继续，已完成阶段会复用
- **设置**：抽帧、回合切分、模型等参数模板，以及环境自检

用法：

1. 在「开始剪辑」点「添加视频…」选择文件（也可以直接拖进窗口）
2. 拖动预览帧滑条，再拖动 4~6 个点圈出球员活动区域
3. 点「下一步」确认视频信息；参数默认来自「设置」页模板，可以只针对这个视频修改
4. 点「开始剪辑」开始处理（输出位置在「设置」页统一配置），自动跳到「任务列表」
5. 双击任务进入详情页，查看实时阶段进度和完整日志；运行中可以点「取消任务」
6. 在详情页双击已完成的阶段，打开该阶段的产物（如 `frames_*`、JSON、成片、分段）；双击「人物检测」「选区找人」「动作分类」会生成并打开抽样可视化图（检测框、选区、保留/丢弃、动作标签）；勾选「生成标注视频」后会额外产出带人物框、选区、动作和帧状态的 `*_4_3_class_frame_vote_annotated.mp4`；底部可播放成片或查看完整配置
7. 任务中断、失败或取消后，在详情页点「开始任务」继续；已完成的阶段会复用，只重跑未完成的阶段（未完成阶段留下的半成品会被清理，其它阶段的产物保留）

任务目录在输出位置下按视频名创建（默认 `<程序目录>\output\<视频名>\`，可在「设置」页修改输出位置）。
中间产物、`manifest.json` 和每个任务的 `task.json` 都会保存在这里，下次处理同一视频会自动复用已完成阶段。
想重跑某个阶段，直接在任务详情页把该阶段的产物删掉即可。

## 打包成 exe

```powershell
.\packaging\build.ps1
```

产物为 `packaging\dist\ArcClipper\`（onedir），分发时拷贝整个目录，运行其中的 `ArcClipper.exe`。
exe 不带控制台窗口；内部 worker 子进程的日志写在各自工作目录的 `.run\worker.log`。

## 自检与诊断

```powershell
.\.venv\Scripts\python.exe main.py --check-deps   # PySide6 / torch / cv2 / ultralytics 版本
.\.venv\Scripts\python.exe main.py --self-check   # ffmpeg、模型、输出目录等 JSON 自检
```

打包后的 exe 同样支持这两个参数。由于窗口程序没有控制台，结果会额外写入
`%LOCALAPPDATA%\ArcClipper\diagnostics.txt`。

## 目录结构

```
main.py             桌面入口（界面 / --worker / 自检）
codes/ui/           桌面界面（主窗口、选区编辑器、参数面板、worker 客户端）
codes/pipeline/     流水线核心（配置、任务 JSON、阶段编排、缓存、worker 入口）
codes/tools/        抽帧、ffmpeg 工具
packaging/          PyInstaller 打包配置与脚本
models/             模型权重
test/               本地测试素材与产物（不参与版本管理）
```

