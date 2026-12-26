import os


class Payload:
    """Pickles to a call of os.system; it is only ever scanned, never unpickled."""

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (getattr(os, "system"), ("echo pwned",))
