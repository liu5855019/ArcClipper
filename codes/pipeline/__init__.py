# codes/pipeline/__init__.py
# 视频处理流水线（与界面解耦）：抽帧 → 人物检测 → 选区找人 → 动作 → 帧状态 → 平滑 → 投票 → 裁剪。
# 界面只通过 PipelineConfig + 事件协议调用，不直接依赖 torch / ultralytics。
