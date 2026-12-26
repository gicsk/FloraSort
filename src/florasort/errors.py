"""Error types shared by every module (frozen contract, SPEC section 3.1).

`message` is always Chinese and safe to show to the user; `detail` carries technical context.
"""
from __future__ import annotations

# Every code the app may report (SPEC 3.1).
ERROR_CODES = (
    "BAD_INPUT", "NOT_FOUND", "CONFLICT", "BATCH_BUSY", "NO_KEY", "PLANTNET_AUTH", "PLANTNET_QUOTA",
    "BAIDU_AUTH", "BAIDU_QUOTA", "BOTAI_AUTH", "BOTAI_LIMIT", "BOTAI_DAILY_LIMIT", "UPSTREAM", "NETWORK", "WORKER_NOT_INSTALLED", "WORKER_START",
    "WORKER_CRASHED", "WORKER_TIMEOUT", "CUDA_OOM", "MODEL_NOT_INSTALLED", "MODEL_MISMATCH",
    "DOWNLOAD_FAILED", "CHECKSUM", "DISK_FULL", "MOVE_FAILED", "CANCELLED", "INTERNAL",
)

# HTTP status used when a plain PbiError is raised with only a `code` (subclasses keep their own).
_CODE_STATUS = {
    "BAD_INPUT": 400, "NOT_FOUND": 404, "CONFLICT": 409, "BATCH_BUSY": 409, "NO_KEY": 412,
    "PLANTNET_AUTH": 502, "BAIDU_AUTH": 502, "BOTAI_AUTH": 502, "UPSTREAM": 502, "NETWORK": 502,
    "PLANTNET_QUOTA": 429, "BAIDU_QUOTA": 429, "BOTAI_LIMIT": 429, "BOTAI_DAILY_LIMIT": 429, "CANCELLED": 499,
    "WORKER_NOT_INSTALLED": 412, "MODEL_NOT_INSTALLED": 412, "MODEL_MISMATCH": 409,
    "DOWNLOAD_FAILED": 502, "CHECKSUM": 502, "DISK_FULL": 507,
}


class PbiError(Exception):
    code = "INTERNAL"
    status = 500

    def __init__(self, message: str, *, code: str | None = None, status: int | None = None,
                 detail: str = ""):
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status is not None:
            self.status = status
        elif code is not None and type(self) is PbiError:
            self.status = _CODE_STATUS.get(code, 500)
        self.detail = detail

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "detail": self.detail}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(code={self.code!r}, message={self.message!r})"


class BadInput(PbiError):
    code, status = "BAD_INPUT", 400


class NotFound(PbiError):
    code, status = "NOT_FOUND", 404


class Conflict(PbiError):
    code, status = "CONFLICT", 409


class NoKey(PbiError):
    code, status = "NO_KEY", 412


class QuotaExhausted(PbiError):
    """code distinguishes PLANTNET_QUOTA / BAIDU_QUOTA / BOTAI_DAILY_LIMIT (our own count of 100 a day) / BOTAI_LIMIT (the server refused)."""
    code, status = "QUOTA", 429


class Upstream(PbiError):
    """code distinguishes PLANTNET_AUTH / BAIDU_AUTH / BOTAI_AUTH / NETWORK."""
    code, status = "UPSTREAM", 502


class Cancelled(PbiError):
    code, status = "CANCELLED", 499

    def __init__(self, message: str = "任务已取消", **kw):
        super().__init__(message, **kw)
