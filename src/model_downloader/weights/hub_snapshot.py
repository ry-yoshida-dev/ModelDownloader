from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from file_downloader import HuggingFaceSource, RemoteFile
from hugging_face_account import RepositoryIdValidator

from .snapshot_file import SnapshotFile


@dataclass(frozen=True, kw_only=True)
class HubSnapshot:
    """
    Files of one revision of a Hugging Face model repository, loaded together as a folder.

    Checkpoints that ``transformers`` loads with ``from_pretrained`` are such folders: a weight file next to its
    ``config.json`` and processor files. Declaring them as a snapshot names the repository and revision once, and the
    download yields the snapshot folder of the Hugging Face cache, which ``from_pretrained`` loads without requests.

    Attributes
    ----------
    repository_id : str
        ``<owner>/<name>`` of the model repository.
    revision : str
        Commit hash, or a branch or tag; a commit hash pins the files, whose digests are checked either way.
    files : tuple[SnapshotFile, ...]
        Files of the snapshot, the weight file first.

    Raises
    ------
    ValueError
        If ``repository_id`` breaks the Hub's rules, ``revision`` is blank, ``files`` is empty, or two files share a
        path or the name they are cached under.
    """

    repository_id: str
    revision: str
    files: tuple[SnapshotFile, ...]

    def __post_init__(self) -> None:
        RepositoryIdValidator.validate(self.repository_id)
        if not self.revision.strip():
            raise ValueError("revision must not be blank.")
        if not self.files:
            raise ValueError("files must contain at least the weight file.")
        names: tuple[str, ...] = self._cached_names
        if len(set(names)) != len(names):
            raise ValueError(f"files of {self.repository_id} must have distinct paths. got {names}")

    @property
    def _cached_names(self) -> tuple[str, ...]:
        # Folders of one repository may hold files of the same name, such as the tokenizers of two networks.
        paths: list[PurePosixPath] = [PurePosixPath(snapshot_file.path) for snapshot_file in self.files]
        counts: Counter[str] = Counter(path.name for path in paths)
        return tuple(path.name if counts[path.name] == 1 else "--".join(path.parts) for path in paths)

    @property
    def remote_files(self) -> tuple[RemoteFile, ...]:
        """
        The files to download, each from this repository revision.

        Returns
        -------
        tuple[RemoteFile, ...]
            One remote file per snapshot file, the weight file first, cached under the file name of its path, or under
            the whole path joined with ``--`` where files in several folders share a name.
        """
        return tuple(
            RemoteFile(
                filename=name,
                sources=(
                    HuggingFaceSource(
                        repository_id=self.repository_id, filename=snapshot_file.path, revision=self.revision
                    ),
                ),
                sha256=snapshot_file.sha256,
                size_bytes=snapshot_file.size_bytes,
            )
            for snapshot_file, name in zip(self.files, self._cached_names, strict=True)
        )

    def folder(self, paths: tuple[Path, ...]) -> Path:
        """
        Snapshot folder holding the downloaded files at their paths in the repository.

        Parameters
        ----------
        paths : tuple[Path, ...]
            Downloaded files, in the order of ``files``.

        Returns
        -------
        Path
            Folder in which every file sits at its repository path, for ``from_pretrained``.

        Raises
        ------
        ValueError
            If the number of paths differs from the number of files.
        FileNotFoundError
            If the files were not delivered into one snapshot folder, as when a copy came from another source.
        """
        if len(paths) != len(self.files):
            raise ValueError(f"expected {len(self.files)} paths. got {len(paths)}")
        depth: int = len(PurePosixPath(self.files[0].path).parts)
        folder: Path = paths[0].parents[depth - 1]
        for snapshot_file, path in zip(self.files, paths, strict=True):
            if path != folder / snapshot_file.path:
                raise FileNotFoundError(
                    f"{self.repository_id}@{self.revision} was not delivered into one snapshot folder: "
                    + f"{snapshot_file.path} is at {path}, not under {folder}."
                )
        return folder
