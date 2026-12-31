from dataclasses import dataclass
from pathlib import Path

from license_kit import LicenseExpression


@dataclass(frozen=True, kw_only=True)
class DownloadedModel:
    """
    Local, verified files of weights, with their license.

    Attributes
    ----------
    weights_path : Path
        Local weight file, its archive member, or the folder of local weights given as a folder.
    additional_file_paths : tuple[Path, ...]
        Files needed to load the model besides ``weights_path``, such as a ``config.json``, a Caffe prototxt, or the
        remaining shards of split weights, in the order they were declared; empty when the weight file is enough.
    directory : Path
        Folder to load the weights from: the snapshot folder of weights declared from a `HubSnapshot`, which holds
        every file at its repository path, the folder of local weights given as a folder, otherwise the folder of
        ``weights_path``.
    license : LicenseExpression
        License of the weights with the terms of their training datasets, as `ModelCatalog.license_of` decides it.
    """

    weights_path: Path
    additional_file_paths: tuple[Path, ...]
    directory: Path
    license: LicenseExpression
