# ArcClipper
乒乓球视频自动剪辑 - Automatic Table Tennis Video Clipping

## 鸣谢
- 本项目灵感来源为另一个非常优秀的 乒乓球/羽毛球视频剪辑软件 __<<[弧迹](https://github.com/hhoao/huji)>>__
- 在其思路上加上自己的思路实现, 万分感谢

## 概述
- ArcClipper是一个乒乓球视频自动剪辑应用，它用于自动检测乒乓球赛中的精彩回合，去除捡球等冗余片段，输出精简的比赛集锦。
- 本地执行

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
- 通过矩形选框可以排除其他无关人员

## 实现逻辑

乒乓球视频自动剪辑：抽帧 → 人物检测 → 选区找人 → 动作分类 → 帧状态 → 状态平滑 → 滑动投票 → 标注视频（可选） → 回合分段 → 合成成片。

## 界面
![](assets/page_start.png)
![](assets/page_debug.png)


.\gh.exe release upload v1.1.0 "C:\WorkSpace\github\ArcClipper1\packaging\dist\ArcClipper_win_c_v1.1.0.zip" --clobber -R liu5855019/ArcClipper --verbose
