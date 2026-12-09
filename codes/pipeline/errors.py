# codes/pipeline/errors.py
# 流水线内部共享的异常类型。
from __future__ import annotations


class Cancelled(Exception):
    """用户取消 / 程序请求中止。"""
