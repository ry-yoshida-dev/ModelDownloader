from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import Mock

from huggingface_hub.errors import RepositoryNotFoundError


class FakeApi:
    """Stands in for HfApi: a repository's existing files and model card, and a record of every call."""

    existing_files: ClassVar[list[str] | None] = None
    model_card: ClassVar[str] = ""
    card_path: ClassVar[Path | None] = None
    calls: ClassVar[list[tuple[str, dict[str, object]]]] = []

    @classmethod
    def reset(
        cls, existing_files: list[str] | None = None, model_card: str = "", card_path: Path | None = None
    ) -> None:
        cls.existing_files = existing_files
        cls.model_card = model_card
        cls.card_path = card_path
        cls.calls = []

    def __init__(self, **arguments: object) -> None:
        FakeApi.calls.append(("init", arguments))

    def list_repo_files(self, repo_id: str, **arguments: object) -> list[str]:
        if FakeApi.existing_files is None:
            raise RepositoryNotFoundError(f"{repo_id} not found", response=Mock())
        return FakeApi.existing_files

    def hf_hub_download(self, repo_id: str, filename: str, **arguments: object) -> str:
        if FakeApi.card_path is None:
            raise FileNotFoundError(filename)
        FakeApi.card_path.write_text(FakeApi.model_card)
        return str(FakeApi.card_path)

    def create_repo(self, repo_id: str, **arguments: object) -> None:
        FakeApi.calls.append(("create_repo", {"repo_id": repo_id, **arguments}))

    def create_commit(self, **arguments: object) -> SimpleNamespace:
        FakeApi.calls.append(("create_commit", arguments))
        return SimpleNamespace(oid="abc123")
