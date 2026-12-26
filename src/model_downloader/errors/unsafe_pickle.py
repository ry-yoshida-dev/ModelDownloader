class UnsafePickleError(Exception):
    """
    A pickled checkpoint imports names outside the allowlist, or cannot be parsed.

    Loading such a checkpoint could run code.

    Attributes
    ----------
    weights_name : str
        Name of the weights refused.
    refused_globals : frozenset[str]
        ``<module>.<name>`` imports that are not allowed; empty when the pickle could not be parsed.
    """

    def __init__(self, weights_name: str, refused_globals: frozenset[str], reason: str) -> None:
        """
        Describe the refused pickle.

        Parameters
        ----------
        weights_name : str
            Name of the weights refused.
        refused_globals : frozenset[str]
            Imports that are not allowed.
        reason : str
            Why the pickle is refused.
        """
        listed: str = f": {', '.join(sorted(refused_globals))}" if refused_globals else ""
        super().__init__(f"{weights_name} was refused because {reason}{listed}.")
        self.weights_name: str = weights_name
        self.refused_globals: frozenset[str] = refused_globals
