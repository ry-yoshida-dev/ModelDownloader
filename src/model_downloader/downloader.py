from dataclasses import dataclass, field, replace
from pathlib import Path

from file_downloader import FileDownloader
from hugging_face_account import HubSettings
from license_kit import UNDECLARED_LICENSE, LicenseExpression, UseAssessment, UsePolicy

from .downloaded_model import DownloadedModel
from .format_policy import FormatPolicy
from .model_catalog import ModelCatalog
from .model_weights import ModelWeights
from .transformers import TransformersLocation


@dataclass(frozen=True, kw_only=True)
class ModelDownloader:
    """
    Downloads model weights after checking their licensing and format, and scans pickles before handing them over.

    ``hub_settings`` is a configuration file section as it is, so a downloader is built from a ``model_downloader``
    section with ``DictConfigHandler`` or any dataclass builder; ``use_policy`` is set in code, or by a containing
    configuration from a section of its own, as dataclass builders do not build an optional nested section.
    ``format_policy`` and ``file_downloader`` are set in code.

    Weights are named by a package's `ModelCatalog` or given as local files: `resolve` downloads catalog weights or
    takes local ones, and `assess` checks the use of weights that run elsewhere, such as on an inference server,
    without fetching anything. Local weights are checked against the licensing the caller declares, or, when none is
    declared, against ``license_kit.UNDECLARED_LICENSE``, every use unspecified, so a use policy refuses them unless
    it accepts unspecified uses.

    Attributes
    ----------
    hub_settings : HubSettings
        Token source, endpoint, cache, and offline mode of every download; offline, no source sends a request.
    use_policy : UsePolicy | None
        Intended use checked against the licensing before downloading, or ``None`` to download without checking.
    format_policy : FormatPolicy
        Formats accepted and the pickle scan; by default formats running no code and scanned pickles.
    file_downloader : FileDownloader
        Cache, download policy, progress, and transfer settings; its own Hub settings are replaced by
        ``hub_settings``.
    """

    hub_settings: HubSettings = field(default_factory=HubSettings)
    use_policy: UsePolicy | None = None
    format_policy: FormatPolicy = field(default_factory=FormatPolicy)
    file_downloader: FileDownloader = field(default_factory=FileDownloader)
    _files: FileDownloader = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_files", replace(self.file_downloader, hub_settings=self.hub_settings))

    def download(self, weights: ModelWeights) -> DownloadedModel:
        """
        Check the weights, download their files, and inspect the weight file.

        Parameters
        ----------
        weights : ModelWeights
            Weights to obtain.

        Returns
        -------
        DownloadedModel
            Local files, the folder to load them from, and the assessment of their use.

        Raises
        ------
        UnsafeFormatError
            If the format is not allowed.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        UnsafePickleError
            If the downloaded pickle imports names outside the allowlist; the file stays cached but is not returned.
        file_downloader.DownloadError
            If no source delivers a file.
        file_downloader.PolicyViolationError
            If a file breaks the download policy.
        FileNotFoundError
            If the files of a snapshot were not delivered into one snapshot folder.
        """
        self.format_policy.check(weights)
        assessment: UseAssessment | None = self._check(weights.license, weights.name)
        path: Path = self._files.download(weights.file)
        self.format_policy.inspect(weights, path)
        companion_paths: tuple[Path, ...] = tuple(self._files.download(c) for c in weights.companions)
        directory: Path = path.parent if weights.snapshot is None else weights.snapshot.folder((path, *companion_paths))
        return DownloadedModel(
            path=path, companion_paths=companion_paths, directory=directory, weights=weights, assessment=assessment
        )

    def resolve(
        self,
        catalog: ModelCatalog,
        name_or_path: str,
        *,
        licensing: LicenseExpression | None = None,
        companions: tuple[str, ...] = (),
    ) -> DownloadedModel:
        """
        Obtain catalog weights by name, or take local weights by path, checking the intended use first.

        Catalog weights are downloaded as by `download`. Local weights, a file or a folder, are checked against
        ``licensing``, or ``UNDECLARED_LICENSE`` when it is ``None``, and are not inspected, as their format is not
        declared.

        Parameters
        ----------
        catalog : ModelCatalog
            Weights a package declares, looked up by name or snapshot repository.
        name_or_path : str
            Key of the catalog, or path of local weights; ``~`` is expanded.
        licensing : LicenseExpression | None
            Licensing of local weights; ``None`` assesses them as undeclared.
        companions : tuple[str, ...]
            Paths of files local weights need, such as a ``config.json``.

        Returns
        -------
        DownloadedModel
            Local files, the folder to load them from, and the assessment of their use.

        Raises
        ------
        ValueError
            If ``licensing`` or ``companions`` is given for catalog weights, which declare their own.
        FileNotFoundError
            If ``name_or_path`` is neither a catalog key nor an existing path, or a companion is not a file.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        if name_or_path in catalog:
            if licensing is not None or companions:
                raise ValueError(f"{name_or_path} is catalog weights, which declare their own licensing and files.")
            return self.download(catalog.get(name_or_path))
        path: Path = Path(name_or_path).expanduser()
        companion_paths: tuple[Path, ...] = tuple(Path(companion).expanduser() for companion in companions)
        if not path.exists():
            raise FileNotFoundError(f"{name_or_path} is neither weights of the catalog nor an existing path.")
        missing: list[str] = [str(companion) for companion in companion_paths if not companion.is_file()]
        if missing:
            raise FileNotFoundError(f"companions of {path} are not files: {missing}")
        return DownloadedModel(
            path=path,
            companion_paths=companion_paths,
            directory=path if path.is_dir() else path.parent,
            weights=None,
            assessment=self._check(UNDECLARED_LICENSE if licensing is None else licensing, path.name),
        )

    def assess(
        self, catalog: ModelCatalog, name: str, *, licensing: LicenseExpression | None = None
    ) -> UseAssessment | None:
        """
        Check the intended use of weights without fetching them, such as weights served by an inference server.

        Parameters
        ----------
        catalog : ModelCatalog
            Weights a package declares.
        name : str
            Key of the catalog, or any name of weights the catalog does not declare.
        licensing : LicenseExpression | None
            Licensing of weights the catalog does not declare; ``None`` assesses them as undeclared.

        Returns
        -------
        UseAssessment | None
            The assessment, or ``None`` without a use policy.

        Raises
        ------
        ValueError
            If ``licensing`` is given for catalog weights, which declare their own.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        if name in catalog:
            if licensing is not None:
                raise ValueError(f"{name} is catalog weights, which declare their own licensing.")
            weights: ModelWeights = catalog.get(name)
            return self._check(weights.license, weights.name)
        return self._check(UNDECLARED_LICENSE if licensing is None else licensing, name)

    def locate(
        self,
        catalog: ModelCatalog,
        name_or_path: str,
        *,
        licensing: LicenseExpression | None = None,
        revision: str | None = None,
    ) -> TransformersLocation:
        """
        Find where a ``transformers`` checkpoint loads from, checking the intended use first.

        Catalog weights are downloaded as by `download` and load from their snapshot folder. Any other checkpoint, a
        local folder or a Hub repository, is only assessed; ``from_pretrained`` then fetches what it needs of it.

        Parameters
        ----------
        catalog : ModelCatalog
            Weights a package declares, looked up by name or snapshot repository.
        name_or_path : str
            Key of the catalog, a local folder, or the id of another Hub repository.
        licensing : LicenseExpression | None
            Licensing of a checkpoint the catalog does not declare; ``None`` assesses it as undeclared.
        revision : str | None
            Branch, tag or commit of a Hub repository the catalog does not declare; ``None`` for ``main``.

        Returns
        -------
        TransformersLocation
            Arguments of ``from_pretrained``, and the assessment of the use.

        Raises
        ------
        ValueError
            If ``licensing`` or ``revision`` is given for catalog weights, which declare their own.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        hugging_face_account.SnapshotNotCachedError
            If the Hub settings are offline and a repository the catalog does not declare is not in the cache.
        file_downloader.DownloadError
            If a file of catalog weights cannot be downloaded or does not match its digest.
        """
        if name_or_path in catalog:
            if revision is not None:
                raise ValueError(f"{name_or_path} is catalog weights, which are pinned to a revision.")
            model: DownloadedModel = self.resolve(catalog, name_or_path, licensing=licensing)
            return TransformersLocation(
                keywords=self.hub_settings.pretrained_keywords(str(model.directory)),
                weights=model.weights,
                assessment=model.assessment,
            )
        assessment: UseAssessment | None = self.assess(catalog, name_or_path, licensing=licensing)
        return TransformersLocation(
            keywords=self.hub_settings.pretrained_keywords(name_or_path, revision=revision),
            weights=None,
            assessment=assessment,
        )

    def _check(self, licensing: LicenseExpression, work_name: str) -> UseAssessment | None:
        return None if self.use_policy is None else self.use_policy.check(licensing, work_name)
