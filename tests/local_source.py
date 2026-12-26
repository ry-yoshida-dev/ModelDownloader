import shutil
from dataclasses import dataclass
from pathlib import Path

from file_downloader import RetrievalContext, RetrievedFile, Source


@dataclass(frozen=True)
class LocalSource(Source):
    """Delivers a local file as if it were downloaded."""

    path: Path

    @property
    def description(self) -> str:
        return f"local://{self.path}"

    def host(self, context: RetrievalContext) -> str:
        return "localhost"

    @property
    def is_transport_authenticated(self) -> bool:
        return True

    def retrieve(self, staging_path: Path, context: RetrievalContext) -> RetrievedFile:
        staging_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.path, staging_path)
        return RetrievedFile(path=staging_path, is_staged=True)
