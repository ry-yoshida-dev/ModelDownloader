import urllib.parse
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class ModelOrigin:
    """
    Who made a model and where it is published, for attribution in mirrors and documentation.

    Attributes
    ----------
    authors : str
        Authors or organization credited by the license, such as ``"OpenMMLab"``.
    project_url : str
        Page of the project that publishes the model.
    paper_url : str | None
        Paper describing the model, or ``None`` when there is none.

    Raises
    ------
    ValueError
        If ``authors`` is blank or a URL is not an absolute HTTP(S) URL.
    """

    authors: str
    project_url: str
    paper_url: str | None = None

    def __post_init__(self) -> None:
        if not self.authors.strip():
            raise ValueError("authors must not be blank.")
        for url in (self.project_url, self.paper_url):
            if url is None:
                continue
            parts: urllib.parse.SplitResult = urllib.parse.urlsplit(url)
            if parts.scheme not in {"http", "https"} or not parts.netloc:
                raise ValueError(f"URLs must be absolute HTTP(S) URLs. got {url!r}")
