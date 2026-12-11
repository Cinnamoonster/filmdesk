"""Abstract camera backend interface for multi-camera extensibility."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CameraDevice:
    model: str
    port: str
    certified: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BracketShot:
    ev: float
    shutter: str
    shutter_sec: float
    primary_path: Path
    jpeg_path: Path | None = None


@dataclass(frozen=True)
class CaptureResult:
    primary_path: Path
    jpeg_path: Path | None = None
    is_raw: bool = True
    brackets: tuple[BracketShot, ...] = ()
    raw_pending: bool = False
    remote_folder: str = ""
    remote_raw: str = ""
    remote_jpeg: str = ""


class CameraBackend(ABC):
    """Single-owner serial camera interface."""

    @property
    @abstractmethod
    def is_demo(self) -> bool:
        ...

    @abstractmethod
    def open(self, port: str | None = None) -> None:
        ...

    @abstractmethod
    def close(self) -> None:
        ...

    @abstractmethod
    def info(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def set_value(self, name: str, value: str) -> str:
        ...

    @abstractmethod
    def preview_jpeg(self) -> bytes:
        ...

    @abstractmethod
    def capture(self, target_stem_path: Path) -> CaptureResult:
        """Execute at most one exposure. Never auto-retry shutter, never delete card files."""
        ...
