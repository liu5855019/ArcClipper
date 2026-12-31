# codes/ui/pages/task_export.py
# 任务详情页的数据集导出、导出后编辑/统计与按钮状态维护。

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox

from codes.pipeline import task as task_store
from codes.pipeline.dataset_records import regenerate_labels_from_action
from codes.pipeline.export_dataset import (
    CONFIDENCE_THRESHOLD,
    dataset_dir,
    players_export_dir,
)
from codes.pipeline.stage_specs import action_json_path
from codes.pipeline.train_action import dataset_summary_counts
from codes.ui.core.common import STATUS_COLORS, _stage_artifacts, _task_stem
from codes.ui.dialogs.dataset_dialogs import DatasetSummaryDialog
from codes.ui.dialogs.players_editor import PlayersEditorDialog
from codes.ui.widgets.controls import _ExportThread


class TaskExportMixin:
    def _refresh_export_buttons(self) -> None:
        if not hasattr(self, "detail_players_export_btn"):
            return
        blocked = self.worker.is_running() or self._export_thread is not None
        task = self._task_by_path.get(self._detail_task_path) if self._detail_task_path else None
        if task is None:
            self.detail_players_export_btn.setEnabled(False)
            self.detail_players_export_btn.show()
            self.detail_players_edit_btn.hide()
            return

        work = Path(self._detail_task_path).parent
        stem = _task_stem(task)
        out_root = self._out_root()
        dataset_name = work.name
        sport = task_store.task_sport(task)
        export_dir = players_export_dir(out_root, dataset_name, sport)
        if export_dir is not None:
            self.detail_players_export_btn.hide()
            self.detail_players_edit_btn.show()
            self.detail_players_edit_btn.setEnabled(not blocked)
            return

        self.detail_players_edit_btn.hide()
        self.detail_players_export_btn.show()
        frames = bool(_stage_artifacts(work, stem, "frames", task.get("config") or {}))
        action_ok = action_json_path(work, stem).is_file()
        target_dir = dataset_dir(out_root, dataset_name, sport)
        dataset_exists = target_dir.exists()
        self.detail_players_export_btn.setEnabled(
            not blocked and frames and action_ok and not dataset_exists
        )
        if blocked:
            tip = "等任务运行/导出完成后再操作。"
        elif dataset_exists:
            tip = "数据集文件夹已存在，只能导出一次；如需重新导出请先删除该文件夹。"
        elif not frames:
            tip = "还没有抽帧结果，先完成「抽帧」阶段。"
        elif not action_ok:
            tip = "还没有动作分类结果，先完成「动作分类」阶段。"
        else:
            tip = (
                "点击后选择导出方式：直接导出 / 按预测结果导出 / "
                f"按大于 {CONFIDENCE_THRESHOLD:g} 可信度导出。\n"
                "读取动作分类结果，把每帧每名运动员裁剪后导出到\n"
                f"{target_dir} 文件夹，\n"
                "同时生成 labels.json；文件名带视频名防重名，bbox 左右扩 20%、上下扩 10%"
            )
        self.detail_players_export_btn.setToolTip(tip)

    def _ask_export_mode(self) -> str | None:
        """点击导出后让用户选择导出方式；关闭或取消返回 None。"""
        box = QMessageBox(self)
        box.setWindowTitle("导出数据集")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText("请选择导出方式：")
        box.setInformativeText(
            "直接导出：全部裁剪图放到数据集根目录，逐张手动编辑分类。\n"
            "按预测结果导出：按动作预测结果直接放进对应动作文件夹。\n"
            f"按大于 {CONFIDENCE_THRESHOLD:g} 可信度导出：预测可信度大于 "
            f"{CONFIDENCE_THRESHOLD:g} 的按预测结果放进对应动作文件夹，"
            "其余的留在根目录待编辑。"
        )
        direct_btn = box.addButton("直接导出", QMessageBox.ButtonRole.ActionRole)
        predicted_btn = box.addButton(
            "按预测结果导出", QMessageBox.ButtonRole.ActionRole
        )
        confident_btn = box.addButton(
            f"按大于 {CONFIDENCE_THRESHOLD:g} 可信度导出",
            QMessageBox.ButtonRole.ActionRole,
        )
        cancel_btn = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(direct_btn)
        box.setEscapeButton(cancel_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is direct_btn:
            return "direct"
        if clicked is predicted_btn:
            return "predicted"
        if clicked is confident_btn:
            return "confident"
        return None

    def _export_players(self) -> None:
        if self._detail_task_path is None:
            return
        if self.worker.is_running():
            QMessageBox.information(self, "任务正在运行", "等任务完成后再导出。")
            return
        if self._export_thread is not None:
            QMessageBox.information(self, "正在导出", "正在导出数据集，请稍候。")
            return
        task = self._task_by_path.get(self._detail_task_path)
        if task is None:
            return
        work = Path(self._detail_task_path).parent
        stem = _task_stem(task)
        sport = task_store.task_sport(task)
        out_dir = dataset_dir(self._out_root(), work.name, sport)
        if out_dir.exists():
            QMessageBox.information(
                self, "导出数据集",
                "数据集文件夹已存在，只能导出一次。\n如需重新导出，请先删除该文件夹。\n\n"
                f"{out_dir}",
            )
            return
        frames = _stage_artifacts(work, stem, "frames", task.get("config") or {})
        if not frames:
            QMessageBox.information(self, "导出数据集", "还没有抽帧结果，先完成「抽帧」阶段。")
            return
        action_source = action_json_path(work, stem)
        if not action_source.is_file():
            QMessageBox.information(
                self, "导出数据集", "还没有动作分类结果，先完成「动作分类」阶段。"
            )
            return
        mode = self._ask_export_mode()
        if mode is None:
            return

        thread = _ExportThread(action_source, out_dir, stem, self, mode=mode, sport=sport)
        self._export_thread = thread
        self._refresh_export_buttons()
        self._set_footer_status(
            "正在导出数据集…", STATUS_COLORS.get(task_store.STATUS_RUNNING)
        )
        queued = Qt.ConnectionType.QueuedConnection
        thread.progress.connect(self._export_progress, queued)
        thread.done.connect(lambda result: self._export_done(result), queued)
        thread.failed.connect(lambda message: self._export_failed(message), queued)
        thread.finished.connect(lambda: self._export_finished(thread), queued)
        thread.start()

    def _export_progress(self, current: int, total: int) -> None:
        if self.worker.is_running():
            return
        self._set_footer_status(
            f"正在导出数据集… {current}/{total}",
            STATUS_COLORS.get(task_store.STATUS_RUNNING),
        )

    def _restore_detail_footer(self) -> None:
        task = self._task_by_path.get(self._detail_task_path) if self._detail_task_path else None
        if task is not None and not self.worker.is_running():
            status = str(task.get("status") or "")
            self._set_footer_status(self._task_status_text(task), STATUS_COLORS.get(status))

    def _export_done(self, result: dict) -> None:
        self._restore_detail_footer()
        if result.get("cancelled"):
            return
        out_dir = Path(result["out_dir"])
        saved = int(result.get("saved") or 0)
        mode = str(result.get("mode") or "direct")
        filed = int(result.get("filed") or 0)
        threshold_text = f"{CONFIDENCE_THRESHOLD:g}"
        if mode == "predicted":
            pending = max(saved - filed, 0)
            if pending:
                text = (
                    f"已按预测结果导出 {saved} 张裁剪图（{filed} 张已归入对应动作文件夹，"
                    f"{pending} 张未识别预测、留在根目录待编辑）并生成 labels.json：\n{out_dir}"
                )
            else:
                text = (
                    f"已按预测结果导出 {saved} 张裁剪图（已全部归入对应动作文件夹）"
                    f"并生成 labels.json：\n{out_dir}"
                )
        elif mode == "confident":
            pending = max(saved - filed, 0)
            if pending:
                text = (
                    f"已按可信度大于 {threshold_text} 导出 {saved} 张裁剪图（{filed} 张已归入"
                    f"对应动作文件夹，{pending} 张留在根目录待编辑）并生成 labels.json：\n"
                    f"{out_dir}"
                )
            else:
                text = (
                    f"已按可信度大于 {threshold_text} 导出 {saved} 张裁剪图"
                    f"（已全部归入对应动作文件夹）并生成 labels.json：\n{out_dir}"
                )
        else:
            text = f"已导出 {saved} 张裁剪图并生成 labels.json：\n{out_dir}"
        skipped = []
        if result.get("skipped_no_image"):
            skipped.append(f"读取不到帧图片 {result['skipped_no_image']} 个")
        if result.get("skipped_bad_box"):
            skipped.append(f"bbox 无效 {result['skipped_bad_box']} 个")
        if result.get("skipped_write"):
            skipped.append(f"写入失败 {result['skipped_write']} 个")
        if skipped:
            text += "\n\n跳过：" + "，".join(skipped)

        box = QMessageBox(self)
        box.setWindowTitle("导出数据集完成")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(text)
        open_btn = box.addButton("打开文件夹", QMessageBox.ButtonRole.AcceptRole)
        edit_btn = box.addButton("开始编辑", QMessageBox.ButtonRole.ActionRole)
        box.addButton("关闭", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is open_btn and out_dir.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_dir)))
        elif clicked is edit_btn:
            self._edit_players()

    def _export_failed(self, message: str) -> None:
        self._restore_detail_footer()
        QMessageBox.warning(self, "导出失败", message)

    def _export_finished(self, thread: _ExportThread) -> None:
        if thread is self._export_thread:
            self._export_thread = None
        self._refresh_export_buttons()
        thread.deleteLater()

    def _edit_players(self) -> None:
        if self._detail_task_path is None:
            return
        work = Path(self._detail_task_path).parent
        task = self._task_by_path.get(self._detail_task_path) or {}
        export_dir = players_export_dir(
            self._out_root(), work.name, task_store.task_sport(task)
        )
        if export_dir is None:
            QMessageBox.information(self, "还没有导出结果", "先点「导出数据集」。")
            return
        try:
            regenerate_labels_from_action(export_dir)
        except OSError as exc:
            QMessageBox.warning(self, "生成 labels.json 失败", str(exc))
        dialog = PlayersEditorDialog(
            export_dir, self, sport=task_store.task_sport(task)
        )
        if dialog.is_empty():
            dialog.save_if_dirty()
            dialog.deleteLater()
            self._show_dataset_summary(export_dir, task_store.task_sport(task))
            return
        dialog.exec()
        self._refresh_export_buttons()

    def _show_dataset_summary(
        self, export_dir: Path, sport: str | None = None
    ) -> None:
        """所有图片都已归类时，展示各类数量、实际比例与推荐比例。"""
        if sum(dataset_summary_counts(export_dir, sport).values()) <= 0:
            QMessageBox.information(
                self, "数据集是空的", f"数据集文件夹里还没有图片：\n{export_dir}"
            )
            return
        dialog = DatasetSummaryDialog(export_dir, self, sport=sport)
        dialog.exec()
        dialog.deleteLater()
