# codes/ui/core/model_update.py
# 动作预测模型在线检查与下载：从 dm-assets 仓库对应目录读取模型列表，
# 按文件名末尾日期自动挑选最新 .pt，下载后校验 GitHub blob sha 再原子替换。
from __future__ import annotations

import hashlib
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx

MODEL_REPO = "liu5855019/dm-assets"
MODEL_BRANCH = "main"
MODEL_REMOTE_DIRS = {
    "tt": "ArcClipper/models/tt",
    "badminton": "ArcClipper/models/bmt",
}
MODEL_REMOTE_DIR = MODEL_REMOTE_DIRS["tt"]
MODEL_LABELS = {
    "tt": "乒乓球动作预测模型",
    "badminton": "羽毛球动作预测模型",
}


def remote_list_url(kind: str = "tt") -> str:
    remote_dir = MODEL_REMOTE_DIRS.get(kind)
    if remote_dir is None:
        raise ModelUpdateError(f"未知的模型类型：{kind}")
    return (
        f"https://api.github.com/repos/{MODEL_REPO}/contents/"
        f"{remote_dir}?ref={MODEL_BRANCH}"
    )


REMOTE_LIST_URL = remote_list_url("tt")
RAW_BASE_URL = (
    f"https://raw.githubusercontent.com/{MODEL_REPO}/refs/heads/{MODEL_BRANCH}"
)
_REQUEST_HEADERS = {
    "Accept": "application/vnd.github+json",
    "User-Agent": "ArcClipper",
    "X-GitHub-Api-Version": "2022-11-28",
}
_DOWNLOAD_HEADERS = {"User-Agent": "ArcClipper"}
_VERSION_RE = re.compile(r"_(\d{6}|\d{8})\.pt$", re.IGNORECASE)
_CHUNK_SIZE = 64 * 1024
_CHECK_TIMEOUT = 15.0
_CONNECT_TIMEOUT = 8.0
_DOWNLOAD_TIMEOUT = 120.0
_DOWNLOAD_CONNECT_TIMEOUT = 15.0


class ModelUpdateError(RuntimeError):
    """模型检查或下载失败。"""


class ModelUpdateCancelled(ModelUpdateError):
    """模型下载被取消。"""


def parse_model_date(filename: str) -> date | None:
    """从模型文件名末尾提取日期：支持 _YYMMDD.pt 和 _YYYYMMDD.pt。"""
    match = _VERSION_RE.search(str(filename or ""))
    if not match:
        return None
    digits = match.group(1)
    fmt = "%y%m%d" if len(digits) == 6 else "%Y%m%d"
    try:
        return datetime.strptime(digits, fmt).date()
    except ValueError:
        return None


def _to_int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _normalize_proxy(value) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if "://" not in text:
        text = f"http://{text}"
    return text


def _is_loopback(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return host in {"localhost", "::1"} or host.startswith("127.")


def _system_proxies() -> list[str]:
    """读取 Windows 系统代理（IE/Clash 等写入的注册表代理设置）。"""
    if sys.platform != "win32":
        return []
    try:
        import urllib.request

        registry = urllib.request.getproxies_registry() or {}
    except Exception:  # noqa: BLE001 - 读取系统代理失败时按直连处理
        return []
    result: list[str] = []
    for key in ("https", "http", "all"):
        proxy = _normalize_proxy(registry.get(key))
        if proxy and proxy not in result:
            result.append(proxy)
    return result


def _proxy_candidates(url: str) -> list[str | None]:
    """按「环境变量代理 -> Windows 系统代理 -> 直连」生成连接候选。"""
    if _is_loopback(url):
        return [None]
    env_proxies: dict = {}
    try:
        import urllib.request

        env_proxies = urllib.request.getproxies_environment() or {}
    except Exception:  # noqa: BLE001
        env_proxies = {}
    candidates: list[str | None] = []
    for key in ("https", "http", "all"):
        proxy = _normalize_proxy(env_proxies.get(key))
        if proxy and proxy not in candidates:
            candidates.append(proxy)
    for proxy in _system_proxies():
        if proxy not in candidates:
            candidates.append(proxy)
    candidates.append(None)
    return candidates


def _connection_plan(url: str) -> list[str | None]:
    """连接顺序：依次尝试各代理/直连，最后再重试一次直连。"""
    candidates = _proxy_candidates(url)
    return [*candidates, candidates[-1]]


def _remote_download_url(
    item: dict, remote_dir: str = MODEL_REMOTE_DIR
) -> str:
    url = str(item.get("download_url") or "").strip()
    if url:
        return url
    path = str(item.get("path") or "").strip().lstrip("/")
    if not path:
        raise ModelUpdateError("远程模型缺少下载地址")
    return f"{RAW_BASE_URL}/{quote(path)}"


def select_latest_model(
    items: list[dict], remote_dir: str = MODEL_REMOTE_DIR
) -> dict:
    """从 GitHub 目录列表里按文件名末尾日期选出最新的 .pt。"""
    candidates: list[tuple[date, str, dict]] = []
    for item in items:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        name = str(item.get("name") or "")
        if not name.lower().endswith(".pt"):
            continue
        model_date = parse_model_date(name)
        if model_date is None:
            continue
        candidates.append((model_date, name, item))
    if not candidates:
        raise ModelUpdateError("远程目录里没有找到以日期结尾的 .pt 模型")

    candidates.sort(key=lambda value: (value[0], value[1]))
    model_date, name, item = candidates[-1]
    match = _VERSION_RE.search(name)
    version = match.group(1) if match else ""
    return {
        "name": name,
        "path": str(item.get("path") or ""),
        "size": _to_int(item.get("size")),
        "sha": str(item.get("sha") or "").strip().lower(),
        "download_url": _remote_download_url(item, remote_dir),
        "date": model_date.isoformat(),
        "version": version,
    }


def fetch_latest_remote_model(
    kind: str = "tt", timeout: float = _CHECK_TIMEOUT
) -> dict:
    """读取 dm-assets 对应模型目录并返回日期最新的 .pt 信息。"""
    remote_dir = MODEL_REMOTE_DIRS.get(kind)
    if remote_dir is None:
        raise ModelUpdateError(f"未知的模型类型：{kind}")
    url = remote_list_url(kind)
    request_timeout = httpx.Timeout(
        timeout,
        connect=min(timeout, _CONNECT_TIMEOUT),
    )
    response = None
    last_error: Exception | None = None
    for proxy in _connection_plan(url):
        try:
            with httpx.Client(
                proxy=proxy,
                trust_env=False,
                follow_redirects=True,
                timeout=request_timeout,
            ) as client:
                response = client.get(url, headers=_REQUEST_HEADERS)
            break
        except httpx.HTTPError as exc:
            last_error = exc
    if response is None:
        raise ModelUpdateError(
            f"无法连接 GitHub（已尝试代理与直连）：{last_error}"
        ) from last_error
    if response.status_code != 200:
        if response.status_code == 403:
            message = "GitHub 接口访问受限（可能触发频率限制）"
        elif response.status_code == 404:
            message = "远程模型目录不存在"
        else:
            message = f"GitHub 返回 HTTP {response.status_code}"
        raise ModelUpdateError(message)
    try:
        payload = response.json()
    except ValueError as exc:
        raise ModelUpdateError("GitHub 返回内容无法解析") from exc
    if isinstance(payload, dict):
        message = str(payload.get("message") or "远程目录读取失败")
        raise ModelUpdateError(message)
    if not isinstance(payload, list):
        raise ModelUpdateError("GitHub 返回内容不是文件列表")
    return select_latest_model(payload, remote_dir)


def fetch_latest_remote_tt_model(timeout: float = _CHECK_TIMEOUT) -> dict:
    """读取 dm-assets/ArcClipper/models/tt 并返回日期最新的 .pt 信息。"""
    return fetch_latest_remote_model("tt", timeout=timeout)


def fetch_latest_remote_badminton_model(
    timeout: float = _CHECK_TIMEOUT,
) -> dict:
    """读取 dm-assets/ArcClipper/models/bmt 并返回日期最新的 .pt 信息。"""
    return fetch_latest_remote_model("badminton", timeout=timeout)


def git_blob_sha1(path: str | Path) -> str:
    """计算与 GitHub contents API 的 sha 字段一致的 git blob sha1。"""
    file_path = Path(path)
    size = file_path.stat().st_size
    header = f"blob {size}\0".encode("ascii")
    digest = hashlib.sha1(header, usedforsecurity=False)
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def model_matches_remote(path: str | Path, remote: dict) -> bool:
    """本地模型文件内容是否与远程模型完全一致。"""
    file_path = Path(path)
    try:
        if not file_path.is_file():
            return False
    except OSError:
        return False
    expected_sha = str(remote.get("sha") or "").strip().lower()
    if expected_sha:
        try:
            return git_blob_sha1(file_path).lower() == expected_sha
        except OSError:
            return False
    expected_size = _to_int(remote.get("size"))
    if expected_size <= 0:
        return False
    try:
        return file_path.stat().st_size == expected_size
    except OSError:
        return False


def _remove_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _download_once(
    url: str,
    part: Path,
    target: Path,
    *,
    proxy: str | None,
    expected_size: int,
    expected_sha: str,
    progress=None,
    cancelled=None,
) -> None:
    received = 0
    with httpx.Client(
        proxy=proxy,
        trust_env=False,
        follow_redirects=True,
        timeout=httpx.Timeout(
            _DOWNLOAD_TIMEOUT,
            connect=_DOWNLOAD_CONNECT_TIMEOUT,
        ),
    ) as client, client.stream("GET", url, headers=_DOWNLOAD_HEADERS) as response:
        if response.status_code != 200:
            raise ModelUpdateError(f"下载模型失败：HTTP {response.status_code}")
        total = (
            _to_int(response.headers.get("content-length"))
            or expected_size
            or 0
        )
        if progress is not None:
            progress(0, total)
        with part.open("wb") as handle:
            for chunk in response.iter_bytes(_CHUNK_SIZE):
                if cancelled is not None and cancelled():
                    raise ModelUpdateCancelled("下载已取消")
                if not chunk:
                    continue
                handle.write(chunk)
                received += len(chunk)
                if progress is not None:
                    progress(received, total)
    if cancelled is not None and cancelled():
        raise ModelUpdateCancelled("下载已取消")
    if expected_size > 0 and received != expected_size:
        raise ModelUpdateError(
            f"模型文件大小不对（期望 {expected_size}，实际 {received}）"
        )
    if expected_sha and git_blob_sha1(part).lower() != expected_sha:
        raise ModelUpdateError("模型文件校验失败（SHA 不一致）")
    os.replace(part, target)


def download_model(
    remote: dict,
    dest: str | Path,
    *,
    progress=None,
    cancelled=None,
) -> Path:
    """下载远程模型到 dest：先写 .part，校验大小和 sha，再原子替换。"""
    target = Path(dest)
    url = str(remote.get("download_url") or "").strip()
    if not url:
        raise ModelUpdateError("远程模型缺少下载地址")
    expected_size = _to_int(remote.get("size"))
    expected_sha = str(remote.get("sha") or "").strip().lower()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ModelUpdateError(f"无法创建模型目录：{exc}") from exc
    part = target.with_name(target.name + ".part")
    last_error: Exception | None = None
    for proxy in _connection_plan(url):
        try:
            _download_once(
                url,
                part,
                target,
                proxy=proxy,
                expected_size=expected_size,
                expected_sha=expected_sha,
                progress=progress,
                cancelled=cancelled,
            )
        except httpx.TransportError as exc:
            _remove_quietly(part)
            last_error = exc
            continue
        except ModelUpdateError:
            _remove_quietly(part)
            raise
        except httpx.HTTPError as exc:
            _remove_quietly(part)
            raise ModelUpdateError(f"下载模型失败：{exc}") from exc
        except OSError as exc:
            _remove_quietly(part)
            raise ModelUpdateError(f"保存模型失败：{exc}") from exc
        except BaseException:
            _remove_quietly(part)
            raise
        return target
    raise ModelUpdateError(
        f"下载模型失败（已尝试代理与直连）：{last_error}"
    ) from last_error


def download_tt_model(
    remote: dict,
    dest: str | Path,
    *,
    progress=None,
    cancelled=None,
) -> Path:
    """兼容旧调用名：下载模型到 dest。"""
    return download_model(
        remote, dest, progress=progress, cancelled=cancelled
    )


def download_badminton_model(
    remote: dict,
    dest: str | Path,
    *,
    progress=None,
    cancelled=None,
) -> Path:
    """下载羽毛球模型到 dest。"""
    return download_model(
        remote, dest, progress=progress, cancelled=cancelled
    )
