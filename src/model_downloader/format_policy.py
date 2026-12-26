from dataclasses import dataclass, field
from pathlib import Path

from .errors import UnsafeFormatError
from .model_weights import ModelWeights
from .pickle_scan import PickleScanner
from .weight_format import WeightFormat


@dataclass(frozen=True, kw_only=True)
class FormatPolicy:
    """
    Which weight formats are accepted, with pickles accepted only once a scan finds nothing but data in them.

    Attributes
    ----------
    allowed_formats : frozenset[WeightFormat]
        Formats accepted. By default every format whose loading runs no code, plus pickles that pass the scan;
        TorchScript and TensorRT engines are refused unless added.
    pickle_scanner : PickleScanner | None
        Scanner every pickle is checked with after downloading, or ``None`` to accept pickles unscanned, which is safe
        only for weights from a trusted publisher.

    Raises
    ------
    ValueError
        If ``allowed_formats`` is empty.
    """

    allowed_formats: frozenset[WeightFormat] = field(
        default_factory=lambda: (
            frozenset(f for f in WeightFormat if not f.is_code_executed_on_load) | {WeightFormat.PICKLE}
        )
    )
    pickle_scanner: PickleScanner | None = field(default_factory=PickleScanner)

    def __post_init__(self) -> None:
        if not self.allowed_formats:
            raise ValueError("allowed_formats must contain at least one format.")

    def check(self, weights: ModelWeights) -> None:
        """
        Raise before downloading if the format is not allowed.

        Parameters
        ----------
        weights : ModelWeights
            Weights about to be downloaded.

        Raises
        ------
        UnsafeFormatError
            If the format of the weights is not allowed.
        """
        if weights.weight_format not in self.allowed_formats:
            raise UnsafeFormatError(weights.name, weights.weight_format)

    def inspect(self, weights: ModelWeights, path: Path) -> None:
        """
        Scan a downloaded pickle; other formats need no inspection.

        Parameters
        ----------
        weights : ModelWeights
            Weights the file belongs to.
        path : Path
            Downloaded weight file.

        Raises
        ------
        UnsafePickleError
            If the pickle imports names outside the scanner's allowlist or cannot be parsed.
        """
        if weights.weight_format is WeightFormat.PICKLE and self.pickle_scanner is not None:
            self.pickle_scanner.scan(path, weights.name)
