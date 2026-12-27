# draw_train.py
# 按 ultralytics/draw.py 的 2x3 六联图样式，绘制 ArcClipper 当前/最新训练曲线。
#
# 用法:
#   python codes\tools\draw_train.py
#   python codes\tools\draw_train.py --sport badminton
#   python codes\tools\draw_train.py D:\dm\output\training\table_tennis\20261220_223619
#   python codes\tools\draw_train.py D:\dm\output\training\table_tennis\20261220_223619\train\results.csv
#   python codes\tools\draw_train.py --output-root D:\dm\output --output curve.png
#
# 默认读取 settings.json 里的输出目录，在
# {输出目录}/training/<sport>/<时间戳>/train/results.csv 下找修改时间最新的一次训练；
# 也兼容旧版 {输出目录}/training/<时间戳>/train/results.csv（按乒乓球处理）。
# 训练进行中也可以运行，只画已经完成的轮次。
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

# 脚本在 codes/tools/ 下，从任意工作目录运行都要能导入项目内的 codes 包。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from codes.pipeline.paths import default_output_root, project_root
from codes.pipeline.task import SPORTS, normalize_sport, sport_label

_RESERVED_RUN_DIRS = {"dataset", "prepare"}

# draw.py 里固定写死的结果列；分类训练一定会有这些列。
REQUIRED_COLUMNS = (
    "train/loss",
    "val/loss",
    "metrics/accuracy_top1",
    "metrics/accuracy_top5",
)
FONT_CANDIDATES = (
    "Microsoft YaHei",
    "Microsoft YaHei UI",
    "SimHei",
    "Noto Sans CJK SC",
    "WenQuanYi Zen Hei",
)


def _output_root(override: str | None) -> Path:
    if override:
        return Path(override).expanduser()
    settings_path = project_root() / "settings.json"
    try:
        payload = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = {}
    if isinstance(payload, dict):
        text = str(payload.get("output_root") or "").strip()
        if text:
            return Path(text).expanduser()
    return default_output_root()


def _sport_filter(value: str | None) -> str | None:
    """解析 --sport 参数；支持英文标识和中文名称，空值表示不限制。"""
    if value is None or str(value).strip() == "":
        return None
    normalized = normalize_sport(value, default="")
    if not normalized:
        raise RuntimeError(
            f"未知运动项目：{value}（可选：table_tennis / badminton / 乒乓球 / 羽毛球）"
        )
    return normalized


def _results_in_run(run_dir: Path) -> Path | None:
    """兼容 ArcClipper 的 {run}/train/results.csv 和直接放在 {run}/ 的情况。"""
    for relative in (Path("train") / "results.csv", Path("results.csv")):
        candidate = run_dir / relative
        if candidate.is_file():
            return candidate
    return None


def _collect_run_candidates(run_root: Path) -> list[tuple[float, Path, Path]]:
    """扫描某个目录下的训练运行子目录，返回 (mtime, 运行目录, results.csv)。"""
    candidates: list[tuple[float, Path, Path]] = []
    try:
        children = sorted(run_root.iterdir(), key=lambda path: path.name)
    except OSError:
        return candidates
    for child in children:
        if not child.is_dir() or child.name in _RESERVED_RUN_DIRS:
            continue
        results = _results_in_run(child)
        if results is None:
            continue
        try:
            mtime = results.stat().st_mtime
        except OSError:
            continue
        candidates.append((mtime, child, results))
    return candidates


def _find_latest_in_training_root(
    training_root: Path,
    sport: str | None = None,
    *,
    allow_legacy: bool = True,
) -> tuple[Path, Path, str]:
    """在 training 根目录下查找最新 results.csv，返回 (运行目录, csv, sport)。"""
    candidates: list[tuple[float, Path, Path, str]] = []
    sport_names = [sport] if sport else list(SPORTS)
    for sport_name in sport_names:
        sport_dir = training_root / sport_name
        if not sport_dir.is_dir():
            continue
        for mtime, run_dir, results in _collect_run_candidates(sport_dir):
            candidates.append((mtime, run_dir, results, sport_name))

    # 新结构没有结果时，兼容旧版 training/<时间戳>（历史数据属于乒乓球）。
    if allow_legacy and not candidates and (sport is None or sport == SPORTS[0]):
        for mtime, run_dir, results in _collect_run_candidates(training_root):
            if run_dir.name in SPORTS:
                continue
            candidates.append((mtime, run_dir, results, SPORTS[0]))

    if not candidates:
        scope = f"{sport_label(sport)}训练" if sport else "训练"
        raise RuntimeError(
            f"没有找到{scope}结果 results.csv：{training_root}\n"
            "请先在训练页完成至少 1 轮训练，或手动指定训练目录。"
        )
    _, run_dir, results, detected_sport = max(candidates, key=lambda item: item[0])
    return run_dir, results, detected_sport


def find_latest_results(
    output_root: str | Path,
    sport: str | None = None,
) -> tuple[Path, Path]:
    """返回 (训练运行目录, results.csv)，按 results.csv 的修改时间取最新。"""
    training_root = Path(output_root).expanduser() / "training"
    if not training_root.is_dir():
        raise RuntimeError(f"训练目录不存在：{training_root}")
    run_dir, results, _ = _find_latest_in_training_root(
        training_root, _sport_filter(sport)
    )
    return run_dir, results


def resolve_results(
    target: str | None,
    output_root: str | None = None,
    sport: str | None = None,
) -> tuple[Path, Path]:
    """把用户给的运行目录/train 目录/results.csv 解析成 (运行目录, csv 路径)。

    也支持直接传训练页的 sport 目录（如 training/badminton）、training 目录或
    输出根目录，此时返回对应范围内最新的一次训练结果。
    """
    sport_filter = _sport_filter(sport)
    if not target:
        return find_latest_results(_output_root(output_root), sport_filter)

    path = Path(target).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if path.is_file():
        if path.name.lower() != "results.csv":
            raise RuntimeError(f"请传入 results.csv 或训练目录：{path}")
        run_dir = path.parent.parent if path.parent.name.lower() == "train" else path.parent
        return run_dir, path
    if path.is_dir():
        results = _results_in_run(path)
        if results is not None:
            # 允许直接传 {run}/train；标题仍用训练运行目录名。
            run_dir = (
                path.parent
                if path.name.lower() == "train" and results.parent == path
                else path
            )
            return run_dir, results
        if path.name in SPORTS and path.parent.name == "training":
            if sport_filter and sport_filter != path.name:
                raise RuntimeError(
                    f"指定目录属于{sport_label(path.name)}，"
                    f"与 --sport {sport_label(sport_filter)} 不一致：{path}"
                )
            run_dir, csv_path, _ = _find_latest_in_training_root(
                path.parent, path.name, allow_legacy=False
            )
            return run_dir, csv_path
        if path.name == "training":
            run_dir, csv_path, _ = _find_latest_in_training_root(path, sport_filter)
            return run_dir, csv_path
        if (path / "training").is_dir():
            run_dir, csv_path, _ = _find_latest_in_training_root(
                path / "training", sport_filter
            )
            return run_dir, csv_path
        raise RuntimeError(
            f"目录里没有 results.csv：{path}\n"
            "应为 {训练目录}/train/results.csv，或直接指定 results.csv。"
        )
    raise RuntimeError(f"路径不存在：{path}")


def _read_results(csv_path: Path) -> tuple[list[float], dict[str, list[float]]]:
    """读取 results.csv；跳过训练中途尚未写完/非数字的最后一行。"""
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if not header:
                raise RuntimeError(f"results.csv 是空的：{csv_path}")
            header = [name.strip() for name in header]
            rows: list[dict[str, float]] = []
            for raw in reader:
                if not raw or len(raw) < len(header):
                    continue
                row: dict[str, float] = {}
                valid = True
                for key, text in zip(header, raw):
                    text = text.strip()
                    try:
                        number = float(text)
                    except ValueError:
                        valid = False
                        break
                    if not math.isfinite(number):
                        valid = False
                        break
                    row[key] = number
                if valid:
                    rows.append(row)
    except OSError as exc:
        raise RuntimeError(f"无法读取 results.csv：{csv_path}（{exc}）") from exc

    if not rows:
        raise RuntimeError(
            f"results.csv 还没有可绘制的数据：{csv_path}\n"
            "训练可能刚开始，等完成至少 1 轮后再运行。"
        )

    columns: dict[str, list[float]] = {
        key: [row[key] for row in rows] for key in header if key in rows[0]
    }
    missing = [key for key in REQUIRED_COLUMNS if key not in columns]
    if missing:
        raise RuntimeError(
            "results.csv 缺少训练指标列：" + "、".join(missing) + f"\n{csv_path}"
        )
    epochs = columns.get("epoch")
    if epochs is None:
        epochs = [float(index + 1) for index in range(len(rows))]
        columns["epoch"] = epochs
    return epochs, columns


def _configure_fonts(plt) -> None:
    """优先使用 Windows 自带中文字体，避免图中中文变成方框。"""
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    chosen = next((name for name in FONT_CANDIDATES if name in available), None)
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False


def _epoch_axis(ax, epochs: list[float]) -> None:
    """轮次少时逐轮标刻度；轮次多时自动抽稀，避免横轴挤成一团。"""
    from matplotlib.ticker import MaxNLocator

    if len(epochs) <= 20:
        ax.set_xticks(epochs)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=12, integer=True))
    if len(epochs) == 1:
        ax.set_xlim(epochs[0] - 0.5, epochs[0] + 0.5)
    else:
        padding = max(0.3, (epochs[-1] - epochs[0]) * 0.02)
        ax.set_xlim(epochs[0] - padding, epochs[-1] + padding)


def _best_marker(ax, epochs: list[float], values: list[float], *, best_max: bool, label: str) -> int:
    index = (
        max(range(len(values)), key=lambda i: values[i])
        if best_max
        else min(range(len(values)), key=lambda i: values[i])
    )
    color = "#e74c3c" if best_max else "#27ae60"
    ax.scatter(
        epochs[index],
        values[index],
        color=color,
        s=110,
        zorder=5,
        edgecolors="black",
        linewidths=1.0,
    )
    # 靠右/靠左的点把标注放到内侧，避免被坐标轴裁掉。
    if index >= len(values) - 2 and index > 0:
        offset, align = (-8, 8), "right"
    elif index == 0 and len(values) > 1:
        offset, align = (8, 8), "left"
    else:
        offset, align = (8, 8), "left"
    ax.annotate(
        label.format(value=values[index], epoch=int(epochs[index])),
        xy=(epochs[index], values[index]),
        xytext=offset,
        textcoords="offset points",
        fontsize=10,
        fontweight="bold",
        color=color,
        ha=align,
        clip_on=True,
    )
    return index


def _accuracy_limits(values: list[float]) -> tuple[float, float]:
    low = min(values)
    high = max(values)
    span = max(high - low, 1.0)
    return max(0.0, low - span * 0.25), min(100.0, high + span * 0.25)


def _overfit_index(val_loss: list[float]) -> int | None:
    """与 draw.py 一致：验证损失上升且高于此前均值，视为可能过拟合。"""
    for index in range(1, len(val_loss)):
        previous_mean = sum(val_loss[:index]) / index
        if val_loss[index] > val_loss[index - 1] and val_loss[index] > previous_mean:
            return index
    return None


def _main_lr_series(
    epochs: list[float],
    columns: dict[str, list[float]],
) -> tuple[str, list[float], list[float], int]:
    """取主参数组 lr/pg0，并跳过开头连续上升的 warmup 轮次。

    AdamW 在 warmup 结束后各参数组学习率相同，且 warmup 期间学习率会一路
    升到峰值；若把 warmup 一起画，正常训练阶段的缓慢衰减会被压在底部。
    """
    lr_keys = [key for key in columns if key.startswith("lr/")]
    if not lr_keys:
        return "", [], [], 0
    key = (
        "lr/pg0"
        if "lr/pg0" in columns
        else min(
            lr_keys,
            key=lambda name: (
                int(name.split("pg")[-1]) if name.split("pg")[-1].isdigit() else 999
            ),
        )
    )
    values = columns[key]
    peak = 0
    while peak + 1 < len(values) and values[peak + 1] > values[peak]:
        peak += 1
    # 只有峰值之后已出现下降段时才视为 warmup 结束，避免训练刚开始时丢点。
    skipped = peak + 1 if 0 < peak < len(values) - 1 else 0
    return key, epochs[skipped:], values[skipped:], skipped


def _sport_of_run_dir(run_dir: Path) -> str | None:
    """新结构 training/<sport>/<时间戳> 返回运动项目；旧结构返回 None。"""
    parent = run_dir.parent
    if parent.name in SPORTS and parent.parent.name == "training":
        return parent.name
    return None


def plot_results(
    run_dir: Path,
    csv_path: Path,
    output_path: Path,
    *,
    show: bool = False,
) -> dict:
    """绘制六联图并保存 PNG，返回关键统计。"""
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_fonts(plt)
    epochs, columns = _read_results(csv_path)
    train_loss = columns["train/loss"]
    val_loss = columns["val/loss"]
    top1 = [value * 100.0 for value in columns["metrics/accuracy_top1"]]
    top5 = [value * 100.0 for value in columns["metrics/accuracy_top5"]]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    run_sport = _sport_of_run_dir(run_dir)
    title = (
        f"训练指标 · {sport_label(run_sport)} · {run_dir.name}"
        if run_sport
        else f"训练指标 · {run_dir.name}"
    )
    fig.suptitle(title, fontsize=18, fontweight="bold")

    # 1. 训练损失
    ax1 = axes[0, 0]
    ax1.plot(epochs, train_loss, "b-o", linewidth=2, markersize=5)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("损失", fontsize=12)
    ax1.set_title("训练损失", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    _epoch_axis(ax1, epochs)

    # 2. 验证损失（标注最低点）
    ax2 = axes[0, 1]
    ax2.plot(epochs, val_loss, "-o", linewidth=2, markersize=5, color="#e74c3c")
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("损失", fontsize=12)
    ax2.set_title("验证损失", fontsize=14, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    _epoch_axis(ax2, epochs)
    best_val = _best_marker(
        ax2,
        epochs,
        val_loss,
        best_max=False,
        label="最低 {value:.4f}（Epoch {epoch}）",
    )

    # 3. Top-1 准确率（标注最高点）
    ax3 = axes[0, 2]
    ax3.plot(epochs, top1, "-o", linewidth=2, markersize=5, color="#2ecc71")
    ax3.set_xlabel("Epoch", fontsize=12)
    ax3.set_ylabel("准确率 (%)", fontsize=12)
    ax3.set_title("Top-1 准确率", fontsize=14, fontweight="bold")
    ax3.grid(True, alpha=0.3)
    _epoch_axis(ax3, epochs)
    ax3.set_ylim(*_accuracy_limits(top1))
    best_top1 = _best_marker(
        ax3,
        epochs,
        top1,
        best_max=True,
        label="最高 {value:.2f}%（Epoch {epoch}）",
    )

    # 4. Top-5 准确率
    ax4 = axes[1, 0]
    ax4.plot(
        epochs,
        top5,
        "purple",
        linestyle="--",
        marker="o",
        linewidth=2,
        markersize=5,
    )
    ax4.set_xlabel("Epoch", fontsize=12)
    ax4.set_ylabel("准确率 (%)", fontsize=12)
    ax4.set_title("Top-5 准确率", fontsize=14, fontweight="bold")
    ax4.grid(True, alpha=0.3)
    _epoch_axis(ax4, epochs)
    ax4.set_ylim(*_accuracy_limits(top5))
    best_top5 = _best_marker(
        ax4,
        epochs,
        top5,
        best_max=True,
        label="最高 {value:.2f}%（Epoch {epoch}）",
    )

    # 5. 学习率：只画主参数组，跳过 warmup，单独缩放纵轴
    ax5 = axes[1, 1]
    lr_key, lr_epochs, lr_values, lr_skipped = _main_lr_series(epochs, columns)
    if lr_values:
        scale = 1000.0 if max(lr_values) <= 1.0 else 1.0
        scaled_lr = [value * scale for value in lr_values]
        ax5.plot(
            lr_epochs,
            scaled_lr,
            linestyle="-",
            marker="o",
            linewidth=2,
            markersize=5,
            color="#3498db",
            label=f"{lr_key}（跳过 warmup）" if lr_skipped else lr_key,
        )
        ax5.legend(loc="best")
        if scale != 1.0:
            ax5.set_ylabel(r"学习率 ($\times 10^{-3}$)", fontsize=12)
        else:
            ax5.set_ylabel("学习率", fontsize=12)
        lr_max = max(scaled_lr)
        if lr_max > 0:
            ax5.set_ylim(0.0, lr_max * 1.1)
    else:
        ax5.text(0.5, 0.5, "没有学习率数据", ha="center", va="center", fontsize=12)
    ax5.set_xlabel("Epoch", fontsize=12)
    ax5.set_title("学习率变化", fontsize=14, fontweight="bold")
    ax5.grid(True, alpha=0.3)
    _epoch_axis(ax5, lr_epochs or epochs)

    # 6. 训练/验证损失对比（过拟合检测）
    ax6 = axes[1, 2]
    ax6.plot(epochs, train_loss, "b-o", linewidth=2.2, markersize=5, label="训练损失")
    ax6.plot(
        epochs,
        val_loss,
        "r-s",
        linewidth=2.2,
        markersize=5,
        label="验证损失",
    )
    ax6.set_xlabel("Epoch", fontsize=12)
    ax6.set_ylabel("损失", fontsize=12)
    ax6.set_title("训练 / 验证损失对比（过拟合检测）", fontsize=14, fontweight="bold")
    ax6.grid(True, alpha=0.3)
    ax6.legend(loc="best")
    _epoch_axis(ax6, epochs)
    overfit = _overfit_index(val_loss)
    if overfit is not None:
        center = epochs[overfit]
        ax6.axvspan(center - 0.4, center + 0.4, alpha=0.18, color="red")
        ax6.text(
            center,
            0.97,
            "可能过拟合",
            ha="center",
            va="top",
            fontsize=10,
            color="red",
            fontweight="bold",
            transform=ax6.get_xaxis_transform(),
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 2},
        )

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)

    return {
        "epochs": epochs,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "top1": top1,
        "top5": top5,
        "best_val": best_val,
        "best_top1": best_top1,
        "best_top5": best_top5,
        "overfit": overfit,
        "output": output_path,
    }


def _print_summary(stats: dict, csv_path: Path) -> None:
    epochs = stats["epochs"]
    train_loss = stats["train_loss"]
    val_loss = stats["val_loss"]
    top1 = stats["top1"]
    best_val = stats["best_val"]
    best_top1 = stats["best_top1"]
    best_top5 = stats["best_top5"]
    print("\n" + "=" * 65)
    print("训练关键统计")
    print("=" * 65)
    print(f"结果文件: {csv_path}")
    print(f"已完成轮数: {len(epochs)}（Epoch {int(epochs[0])} - {int(epochs[-1])}）")
    print(
        f"最低验证损失: {val_loss[best_val]:.6f} "
        f"（Epoch {int(epochs[best_val])}）"
    )
    print(
        f"最高 Top-1 准确率: {top1[best_top1]:.4f}% "
        f"（Epoch {int(epochs[best_top1])}）"
    )
    print(
        f"最高 Top-5 准确率: {stats['top5'][best_top5]:.4f}% "
        f"（Epoch {int(epochs[best_top5])}）"
    )
    print(f"最后 Top-1 准确率: {top1[-1]:.4f}%")
    if train_loss[0] != 0:
        drop = (train_loss[0] - train_loss[-1]) / train_loss[0] * 100.0
        print(f"训练损失下降: {train_loss[0]:.4f} → {train_loss[-1]:.4f}（{drop:.1f}%）")
    else:
        print(f"训练损失变化: {train_loss[0]:.4f} → {train_loss[-1]:.4f}")

    rise = next(
        (index for index in range(1, len(val_loss)) if val_loss[index] > val_loss[index - 1]),
        None,
    )
    if rise is not None:
        print(
            f"验证损失首次上升: Epoch {int(epochs[rise - 1])} → {int(epochs[rise])}："
            f"{val_loss[rise - 1]:.4f} → {val_loss[rise]:.4f}"
        )
    else:
        print("验证损失整体持续下降，未出现上升")
    if stats["overfit"] is not None:
        print(f"可能过拟合的位置: Epoch {int(epochs[stats['overfit']])}")
    print("=" * 65)
    print(f"图片已保存: {stats['output']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="绘制 ArcClipper 当前/最新训练的六联图（参考 ultralytics/draw.py）。",
    )
    parser.add_argument(
        "run",
        nargs="?",
        help=(
            "训练运行目录、{run}/train 目录、results.csv，或运动项目目录"
            "（training/table_tennis 等）；不填则自动找最新训练。"
        ),
    )
    parser.add_argument(
        "--output-root",
        help="输出根目录（默认读取 settings.json，找不到则用项目 output 目录）。",
    )
    parser.add_argument(
        "--sport",
        help="只查找指定运动项目的最近训练：table_tennis / badminton（也支持中文）。",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="PNG 保存路径；默认保存到训练运行目录，文件名带时间戳。",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="保存后打开 matplotlib 窗口预览。",
    )
    args = parser.parse_args(argv)

    try:
        run_dir, csv_path = resolve_results(
            args.run, args.output_root, args.sport
        )
        if args.output:
            output_path = Path(args.output).expanduser()
            if not output_path.is_absolute():
                output_path = (Path.cwd() / output_path).resolve()
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = run_dir / f"{run_dir.name}_{stamp}.png"
        stats = plot_results(run_dir, csv_path, output_path, show=args.show)
    except RuntimeError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - 命令行工具需要给出可读错误
        print(f"绘制失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    _print_summary(stats, csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
