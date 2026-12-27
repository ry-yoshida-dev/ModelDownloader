from dataclasses import dataclass
from pathlib import PurePosixPath

from file_downloader import Sha256DigestValidator


@dataclass(frozen=True, kw_only=True)
class SnapshotFile:
    """
    One file of a `HubSnapshot`: its path in the repository and how to recognize its content.

    Attributes
    ----------
    path : str
        Path of the file in the repository, which may contain folders, without leading or trailing ``/``.
    sha256 : str
        Lowercase hexadecimal sha256 digest of the file, the Hub's LFS object id for large files.
    size_bytes : int | None
        Size of the file in bytes, checked before hashing, or ``None`` when not known.

    Raises
    ------
    ValueError
        If ``path`` is empty, starts or ends with ``/``, or holds ``.`` or ``..`` parts, ``sha256`` is not 64
        lowercase hexadecimal digits, or ``size_bytes`` is negative.
    """

    path: str
    sha256: str
    size_bytes: int | None = None

    def __post_init__(self) -> None:
        parts: tuple[str, ...] = PurePosixPath(self.path).parts
        if not self.path or self.path.startswith("/") or self.path.endswith("/") or {".", ".."} & set(parts):
            raise ValueError(f"path must be a relative path of the repository. got {self.path!r}")
        Sha256DigestValidator.validate(self.sha256)
        if self.size_bytes is not None and self.size_bytes < 0:
            raise ValueError(f"size_bytes must not be negative. got {self.size_bytes}")
