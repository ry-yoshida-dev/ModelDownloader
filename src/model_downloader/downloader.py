from dataclasses import dataclass, field, replace
from pathlib import Path

from file_downloader import FileDownloader
from hugging_face_account import HubSettings
from license_kit import LicenseExpression, UsePolicy

from .downloaded_model import DownloadedModel
from .format_policy import FormatPolicy
from .model_catalog import ModelCatalog
from .model_weights import ModelWeights
from .transformers import TransformersLocation
from .weight_format import WeightFormat
from .weights_settings import WeightsSettings


@dataclass(frozen=True, kw_only=True)
class ModelDownloader:
    """
    Downloads model weights after checking their licensing and format, and scans pickles before handing them over.

    ``hub_settings`` is a configuration file section as it is, so a downloader is built from a ``model_downloader``
    section with ``DictConfigHandler`` or any dataclass builder; ``use_policy`` is set in code, or by a containing
    configuration from a section of its own, as dataclass builders do not build an optional nested section.
    ``format_policy`` and ``file_downloader`` are set in code.

    `WeightsSettings` name weights of a package's `ModelCatalog` or others: `resolve` obtains files, `locate` a
    `transformers` checkpoint, and `check_use` nothing, for weights that run elsewhere, such as on an inference server.
    Each returns the license, which `ModelCatalog.license_of` decides, after checking it against the use policy. Every
    use of undeclared weights is unspecified, so a use policy refuses them unless it accepts unspecified uses.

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
            Local files, the folder to load them from, and their license.

        Raises
        ------
        UnsafeFormatError
            If the format is not allowed.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        UnsafePickleError
            If a downloaded pickle imports names outside the allowlist; the file stays cached but is not returned.
        file_downloader.DownloadError
            If no source delivers a file.
        file_downloader.PolicyViolationError
            If a file breaks the download policy.
        FileNotFoundError
            If the files of a snapshot were not delivered into one snapshot folder.
        """
        self.format_policy.check(weights)
        self._check(weights.license, weights.name)
        path: Path = self._files.download(weights.file)
        self.format_policy.inspect(weights, path)
        companion_paths: tuple[Path, ...] = tuple(self._files.download(c) for c in weights.companions)
        for shard in (companion for companion in companion_paths if companion.suffix == path.suffix):
            self.format_policy.inspect(weights, shard)
        directory: Path = path.parent if weights.snapshot is None else weights.snapshot.folder((path, *companion_paths))
        return DownloadedModel(
            path=path,
            companion_paths=companion_paths,
            directory=directory,
            weights=weights,
            license=weights.license,
        )

    def resolve(
        self, catalog: ModelCatalog, settings: WeightsSettings, *, companions: tuple[str, ...] = ()
    ) -> DownloadedModel:
        """
        Obtain catalog weights by name, or take local weights by path, checking the intended use first.

        Catalog weights are downloaded as by `download`. Local weights, a file or a folder, are not inspected, as their
        format is not declared.

        Parameters
        ----------
        catalog : ModelCatalog
            Weights a package declares, looked up by name or snapshot repository.
        settings : WeightsSettings
            Key of the catalog, or path of local weights, whose ``~`` is expanded.
        companions : tuple[str, ...]
            Paths of files local weights need, such as a ``config.json``.

        Returns
        -------
        DownloadedModel
            Local files, the folder to load them from, and their license.

        Raises
        ------
        ValueError
            If ``companions`` or a license is given for catalog weights, which declare their own, or the settings have
            an option of `transformers` checkpoints, ``revision`` or ``is_pickle_allowed``.
        FileNotFoundError
            If the name is neither a catalog key nor an existing path, or a companion is not a file.
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        """
        if settings.revision is not None or settings.is_pickle_allowed:
            raise ValueError(f"revision and is_pickle_allowed are for transformers checkpoints. got {settings}")
        license: LicenseExpression = catalog.license_of(settings)
        if settings.name in catalog:
            if companions:
                raise ValueError(f"{settings.name} is catalog weights, which declare their own files.")
            return self.download(catalog.get(settings.name))
        path: Path = Path(settings.name).expanduser()
        companion_paths: tuple[Path, ...] = tuple(Path(companion).expanduser() for companion in companions)
        if not path.exists():
            raise FileNotFoundError(f"{settings.name} is neither weights of the catalog nor an existing path.")
        missing: list[str] = [str(companion) for companion in companion_paths if not companion.is_file()]
        if missing:
            raise FileNotFoundError(f"companions of {path} are not files: {missing}")
        self._check(license, path.name)
        return DownloadedModel(
            path=path,
            companion_paths=companion_paths,
            directory=path if path.is_dir() else path.parent,
            weights=None,
            license=license,
        )

    def locate(self, catalog: ModelCatalog, settings: WeightsSettings) -> TransformersLocation:
        """
        Find where a ``transformers`` checkpoint loads from, checking the intended use first.

        Catalog weights are downloaded as by `download` and load from their snapshot folder. For any other checkpoint,
        a local folder or a Hub repository, only the use is checked; ``from_pretrained`` then fetches what it needs.

        Parameters
        ----------
        catalog : ModelCatalog
            Weights a package declares, looked up by name or snapshot repository.
        settings : WeightsSettings
            Key of the catalog, a local folder, or the id of another Hub repository.

        Returns
        -------
        TransformersLocation
            Arguments of ``from_pretrained``, and the license.

        Raises
        ------
        ValueError
            If a license or a revision is given for catalog weights, which declare their own, or a revision for a local
            folder.
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        hugging_face_account.SnapshotNotCachedError
            If the Hub settings are offline and a repository the catalog does not declare is not in the cache.
        file_downloader.DownloadError
            If a file of catalog weights cannot be downloaded or does not match its digest.
        """
        license: LicenseExpression = self.check_use(catalog, settings)
        if settings.name in catalog:
            weights: ModelWeights = catalog.get(settings.name)
            return TransformersLocation(
                keywords=self.hub_settings.pretrained_keywords(str(self.download(weights).directory)),
                is_pickle_allowed=weights.weight_format is WeightFormat.PICKLE,
                license=license,
            )
        if settings.revision is not None and Path(settings.name).expanduser().is_dir():
            raise ValueError(f"revision is for Hub repositories; {settings.name} is a local folder.")
        return TransformersLocation(
            keywords=self.hub_settings.pretrained_keywords(settings.name, revision=settings.revision),
            is_pickle_allowed=settings.is_pickle_allowed,
            license=license,
        )

    def check_use(self, catalog: ModelCatalog, settings: WeightsSettings) -> LicenseExpression:
        """
        Check the intended use of weights without fetching them, such as weights served by an inference server.

        Parameters
        ----------
        catalog : ModelCatalog
            Weights a package declares.
        settings : WeightsSettings
            Key of the catalog, or any name of weights the catalog does not declare.

        Returns
        -------
        LicenseExpression
            License of the weights; `license_kit.UseAssessment.of` lists what a use of them requires.

        Raises
        ------
        ValueError
            If a license or a revision is given for catalog weights, which declare their own.
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        """
        if settings.revision is not None and settings.name in catalog:
            raise ValueError(f"{settings.name} is catalog weights, which declare their own revision.")
        license: LicenseExpression = catalog.license_of(settings)
        self._check(license, settings.name)
        return license

    def _check(self, license: LicenseExpression, work_name: str) -> None:
        if self.use_policy is not None:
            self.use_policy.check(license, work_name)
