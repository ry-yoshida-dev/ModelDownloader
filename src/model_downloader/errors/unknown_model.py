class UnknownModelError(KeyError):
    """
    A catalog has no weights of the requested name.

    Attributes
    ----------
    name : str
        Requested name.
    known_names : tuple[str, ...]
        Names the catalog holds, sorted.
    """

    def __init__(self, name: str, known_names: tuple[str, ...]) -> None:
        """
        Describe the missing name and the names available.

        Parameters
        ----------
        name : str
            Requested name.
        known_names : tuple[str, ...]
            Names the catalog holds, sorted.
        """
        super().__init__(f"no weights named {name!r}; known names: {', '.join(known_names)}")
        self.name: str = name
        self.known_names: tuple[str, ...] = known_names

    def __str__(self) -> str:
        return str(self.args[0])
