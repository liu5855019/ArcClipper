# ArcClipper
__乒乓球__ / __羽毛球__ 视频自动剪辑 - Automatic Table Tennis & Badminton Video Clipping

## 鸣谢
- 本项目灵感来源为另一个非常优秀的 乒乓球/羽毛球视频剪辑软件 __<<[弧迹](https://github.com/hhoao/huji)>>__
- 在其思路上加上自己的思路实现, 万分感谢

## 概述
- ArcClipper 是一个本地运行的视频自动剪辑应用，支持**乒乓球**和**羽毛球**比赛视频。
- 自动识别人物、动作和回合，去除捡球、擦汗等冗余片段，输出精简的比赛集锦。


## 开始使用

- 方法一: 下载源码执行
  ```ps1
  # 1. 克隆项目
  git clone https://github.com/liu5855019/ArcClipper.git

  # 2. 安装依赖
  cd ArcClipper
  .\setup.ps1

  # 3. 启动
  python main.py

  ```

- 方法二: 下载 release (推荐)
  - 地址: [Releases](https://github.com/liu5855019/ArcClipper/releases)



## 环境要求
- 下载 Release:
  - Windows 10 / 11（64 位，仅支持 Windows）
  - **不再需要单独安装 FFmpeg**，安装包已内置

- 下载源码执行:
  - Windows 10 及以上
  - Python 3.12 / 3.13（推荐 3.13.11, 是我验证过的版本, 其他版本没有尝试）
  - 注意 `setup.ps1` 只做 `python -m venv`，**不校验 Python 版本**，请先自行装对版本
  - FFmpeg：优先使用 `packaging/ffmpeg/bin` 里的版本；没有的话会回退到 PATH 或常见安装目录

## 视频要求
- 必须固定镜头拍摄
- 使用 4~6 点多边形选区排除无关人员：
  - 乒乓球按检测框中心点判断是否在选区内；
  - 羽毛球按检测框底边中心（脚点）判断，选区应覆盖球员活动区域和脚点。

## 实现逻辑

```text
抽帧 → 人物检测 → 选区找人 → 动作分类 → 帧状态 → 状态平滑 → 滑动投票
→ 回合分段 → 合成成片 → 标注视频（可选）
```

- 乒乓球动作模型使用 5 类：发球、打球、准备打球、站立、其他；
- 羽毛球动作模型使用 3 类：打球、站立、其他；


## 界面
![开始剪辑](https://raw.githubusercontent.com/liu5855019/dm-assets/main/ArcClipper/assets/page_start_clipper.png)
![选择选区](https://raw.githubusercontent.com/liu5855019/dm-assets/main/ArcClipper/assets/page_select_roi.png)
![分段编辑](https://raw.githubusercontent.com/liu5855019/dm-assets/main/ArcClipper/assets/page_segment_editor.png)
![标注视频](https://raw.githubusercontent.com/liu5855019/dm-assets/main/ArcClipper/assets/video_annotated.png)
