from dataclasses import dataclass

from license_kit import License


@dataclass(frozen=True, kw_only=True)
class WeightsSettings:
    """
    Which weights a model loads: the ``weights`` section of a model's settings, the same in every task package.

    Attributes
    ----------
    name : str
        Name or repository id of weights the package's `ModelCatalog` declares, a local file or folder, or, for
        `transformers` checkpoints, another Hub repository.
    license : License | None
        License of weights the catalog does not declare, written by its SPDX identifier, e.g. ``Apache-2.0``; ``None``
        takes them as undeclared. It must be ``None`` for catalog weights, which declare their own.
    revision : str | None
        Branch, tag or commit of a Hub repository the catalog does not declare; ``None`` for ``main``.
    is_pickle_allowed : bool
        Whether a `transformers` checkpoint the catalog does not declare may be read from a pickle when it has no
        safetensors weights.

    Raises
    ------
    ValueError
        If ``name`` or ``revision`` is blank.
    """

    name: str
    license: License | None = None
    revision: str | None = None
    is_pickle_allowed: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("the name of the weights must not be blank.")
        if self.revision is not None and not self.revision.strip():
            raise ValueError("revision must not be blank; use None for main.")
