from collections.abc import Iterator
from dataclasses import dataclass, field

from .errors import UnknownModelError
from .model_weights import ModelWeights


@dataclass(frozen=True)
class ModelCatalog:
    """
    The weights a package offers, looked up by name, as task packages declare them.

    Weights declared from a Hub snapshot are also found by their repository id, such as ``"PekingU/rtdetr_r18vd"``,
    so that settings naming a Hub repository find its declaration.

    Attributes
    ----------
    weights : tuple[ModelWeights, ...]
        Weights of the catalog, in the order they are listed.

    Raises
    ------
    ValueError
        If two weights share a name or a snapshot repository, or a repository id is the name of other weights.
    """

    weights: tuple[ModelWeights, ...]
    _by_key: dict[str, ModelWeights] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        by_key: dict[str, ModelWeights] = {}
        for weights in self.weights:
            keys: tuple[str, ...] = (
                (weights.name,) if weights.snapshot is None else (weights.name, weights.snapshot.repository_id)
            )
            for key in keys:
                if key in by_key:
                    raise ValueError(f"the catalog lists {key!r} twice.")
                by_key[key] = weights
        object.__setattr__(self, "_by_key", by_key)

    def get(self, key: str) -> ModelWeights:
        """
        Weights of a name or of a snapshot repository.

        Parameters
        ----------
        key : str
            Name of the weights, or repository id of weights declared from a Hub snapshot.

        Returns
        -------
        ModelWeights
            Weights of that key.

        Raises
        ------
        UnknownModelError
            If the catalog has no weights of that key; the error lists the names it has.
        """
        found: ModelWeights | None = self._by_key.get(key)
        if found is None:
            raise UnknownModelError(key, self.names)
        return found

    @property
    def names(self) -> tuple[str, ...]:
        """
        Names of the weights, sorted.

        Returns
        -------
        tuple[str, ...]
            Sorted names.
        """
        return tuple(sorted(weights.name for weights in self.weights))

    def __iter__(self) -> Iterator[ModelWeights]:
        return iter(self.weights)

    def __len__(self) -> int:
        return len(self.weights)

    def __contains__(self, key: object) -> bool:
        return key in self._by_key
