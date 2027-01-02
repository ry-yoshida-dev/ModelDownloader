import io
import pickletools
import tarfile
import zipfile
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from io import BufferedReader
from pathlib import Path
from typing import IO, ClassVar

from ...errors import UnsafePickleError
from .safe_globals import SafePickleGlobals


@dataclass(frozen=True, kw_only=True)
class PickleScanner:
    """
    Reads the pickles of a checkpoint without unpickling them, and refuses any that import names outside an allowlist.

    Every callable a pickle invokes is named by a ``GLOBAL``, ``INST`` or ``STACK_GLOBAL`` opcode, so listing those
    names tells what loading it would run. Both PyTorch formats are read: zip archives, whose ``*.pkl`` members are
    scanned, and the legacy format of consecutive pickles followed by raw tensor data. Refused are pickles that cannot
    be parsed, files that some readers take for an archive and others for a pickle, and the tar archives of the first
    PyTorch versions. The scan complements, and does not replace, loading with ``torch.load(weights_only=True)``.

    Attributes
    ----------
    allowed_globals : frozenset[str]
        ``<module>.<name>`` callables a pickle may import; by default those of tensors, containers, and NumPy arrays.
    """

    allowed_globals: frozenset[str] = field(default_factory=lambda: SafePickleGlobals.DEFAULT)
    LEGACY_PICKLE_COUNT: ClassVar[int] = 5
    ZIP_SIGNATURE: ClassVar[bytes] = b"PK\x03\x04"

    def scan(self, path: Path, weights_name: str) -> None:
        """
        Raise if a pickle of the checkpoint imports a name that is not allowed.

        Parameters
        ----------
        path : Path
            Checkpoint file.
        weights_name : str
            Name of the weights, for the message.

        Raises
        ------
        UnsafePickleError
            If a pickle imports names outside ``allowed_globals`` or cannot be parsed.
        """
        imported: set[str] = set()
        try:
            for pickle_stream in self._pickles(path):
                imported |= self._globals(pickle_stream)
        # Encrypted members and unknown compressions raise RuntimeError.
        except (ValueError, EOFError, RuntimeError, zipfile.BadZipFile, zlib.error) as error:
            raise UnsafePickleError(weights_name, frozenset(), f"its pickle cannot be parsed: {error}") from error
        refused: frozenset[str] = frozenset(imported - self.allowed_globals)
        if refused:
            raise UnsafePickleError(weights_name, refused, "it imports names outside the allowlist")

    def _pickles(self, path: Path) -> Iterator[IO[bytes]]:
        file: BufferedReader
        with path.open("rb") as file:
            is_zip: bool = file.read(len(self.ZIP_SIGNATURE)) == self.ZIP_SIGNATURE
        # torch.load looks at the first bytes, zipfile at the end of the file: a pickle with an archive appended would
        # have the harmless archive scanned and the pickle loaded.
        if is_zip != zipfile.is_zipfile(path):
            raise ValueError("it is a zip archive to some readers only")
        if is_zip:
            with zipfile.ZipFile(path) as archive:
                # PyTorch finds members whatever their case. Members are opened by entry, as names may repeat.
                members: list[zipfile.ZipInfo] = [
                    member for member in archive.infolist() if member.filename.lower().endswith(".pkl")
                ]
                if not members:
                    raise ValueError("the zip archive holds no pickle")
                for member in members:
                    yield io.BytesIO(archive.read(member))
            return
        # torch.load first tries to read a tar archive, whose leading file name can pass for a harmless pickle.
        if tarfile.is_tarfile(path):
            raise ValueError("it is a tar archive")
        with path.open("rb") as file:
            # torch.load reads exactly five pickles (magic number, protocol, system info, object, storage keys)
            # before the raw storage bytes, which are not pickles.
            for index in range(self.LEGACY_PICKLE_COUNT):
                if index > 0 and not file.peek(1)[:1]:
                    return
                yield file

    @staticmethod
    def _globals(stream: IO[bytes]) -> set[str]:
        names: set[str] = set()
        # Strings pushed so far, with those fetched from the memo resolved, so STACK_GLOBAL can name its two operands.
        strings: list[str | None] = []
        memo: dict[int, str | None] = {}
        for opcode, argument, _ in pickletools.genops(stream):
            top: str | None = strings[-1] if strings else None
            match opcode.name:
                case "GLOBAL" | "INST":
                    module, name = str(argument).split(" ", 1)
                    names.add(f"{module}.{name}")
                    strings.append(None)
                case "STACK_GLOBAL":
                    module_name: list[str | None] = strings[-2:]
                    if len(module_name) < 2 or None in module_name:
                        raise ValueError("STACK_GLOBAL whose module and name are not strings")
                    names.add(f"{module_name[0]}.{module_name[1]}")
                    strings.append(None)
                case "SHORT_BINUNICODE" | "BINUNICODE" | "BINUNICODE8" | "UNICODE":
                    strings.append(str(argument))
                case "MEMOIZE":
                    memo[len(memo)] = top
                case "PUT" | "BINPUT" | "LONG_BINPUT":
                    memo[int(str(argument))] = top
                case "GET" | "BINGET" | "LONG_BINGET":
                    strings.append(memo.get(int(str(argument))))
                case "PROTO" | "FRAME":
                    # Neither touches the stack, and a frame may start between the two operands of STACK_GLOBAL.
                    pass
                case _:
                    strings.append(None)
        return names
