from dataclasses import dataclass, field
from pathlib import Path

from file_downloader import FileDownloader
from license_kit import UseAssessment, UsePolicy

from .downloaded_model import DownloadedModel
from .format_policy import FormatPolicy
from .model_weights import ModelWeights


@dataclass(frozen=True, kw_only=True)
class ModelDownloader:
    """
    Downloads model weights after checking their licensing and format, and scans pickles before handing them over.

    Attributes
    ----------
    file_downloader : FileDownloader
        Cache, download policy, offline mode, progress, and transfer settings.
    format_policy : FormatPolicy
        Formats accepted and the pickle scan; by default formats running no code and scanned pickles.
    use_policy : UsePolicy | None
        Intended use checked against the licensing before downloading, or ``None`` to download without checking.
    """

    file_downloader: FileDownloader = field(default_factory=FileDownloader)
    format_policy: FormatPolicy = field(default_factory=FormatPolicy)
    use_policy: UsePolicy | None = None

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
            Local files and the assessment of their use.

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
        """
        self.format_policy.check(weights)
        assessment: UseAssessment | None = (
            self.use_policy.check(weights.license, weights.name) if self.use_policy is not None else None
        )
        path: Path = self.file_downloader.download(weights.file)
        self.format_policy.inspect(weights, path)
        companion_paths: tuple[Path, ...] = tuple(self.file_downloader.download(c) for c in weights.companions)
        return DownloadedModel(path=path, companion_paths=companion_paths, weights=weights, assessment=assessment)
