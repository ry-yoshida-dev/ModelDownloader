import collections
import io
import os
import pickle
import tarfile
import warnings
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import make_weights
from file_downloader import FileDownloader
from payload import Payload

from model_downloader import FormatPolicy, ModelDownloader, ModelWeights, PickleScanner, UnsafePickleError, WeightFormat

STATE: collections.OrderedDict[str, list[float]] = collections.OrderedDict(
    [("layer.weight", [1.0, 2.0]), ("layer.bias", [0.5])]
)


def zip_checkpoint(path: Path, data: bytes) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", data)
        archive.writestr("archive/data/0", b"\x00" * 16)
    return path


def legacy_checkpoint(path: Path, data: bytes) -> Path:
    buffer: io.BytesIO = io.BytesIO()
    for value in (0x1950A86A20F9469CFC6C, 1001, {"protocol_version": 1001}):
        pickle.dump(value, buffer, protocol=2)
    buffer.write(data)
    pickle.dump(["0"], buffer, protocol=2)
    buffer.write(os.urandom(64))
    path.write_bytes(buffer.getvalue())
    return path


@pytest.mark.parametrize("protocol", [2, 4, 5])
@pytest.mark.parametrize("container", [zip_checkpoint, legacy_checkpoint])
def test_state_dicts_pass(tmp_path: Path, protocol: int, container: Callable[[Path, bytes], Path]) -> None:
    path: Path = container(tmp_path / "model.pth", pickle.dumps([STATE, STATE], protocol=protocol))
    PickleScanner().scan(path, "model")


@pytest.mark.parametrize("protocol", [2, 4, 5])
@pytest.mark.parametrize("container", [zip_checkpoint, legacy_checkpoint])
def test_code_execution_is_refused(tmp_path: Path, protocol: int, container: Callable[[Path, bytes], Path]) -> None:
    path: Path = container(tmp_path / "model.pth", pickle.dumps({"state": STATE, "x": Payload()}, protocol=protocol))
    with pytest.raises(UnsafePickleError, match="system") as raised:
        PickleScanner().scan(path, "model")
    assert any(name.endswith(".system") for name in raised.value.refused_globals)


def test_allowlist_is_configurable(tmp_path: Path) -> None:
    path: Path = zip_checkpoint(tmp_path / "model.pth", pickle.dumps(STATE, protocol=2))
    with pytest.raises(UnsafePickleError, match="collections.OrderedDict"):
        PickleScanner(allowed_globals=frozenset()).scan(path, "model")


@pytest.mark.parametrize("content", [b"not a pickle at all", b"PK\x03\x04broken zip"])
def test_unparsable_files_are_refused(tmp_path: Path, content: bytes) -> None:
    path: Path = tmp_path / "model.pth"
    path.write_bytes(content)
    with pytest.raises(UnsafePickleError, match="cannot be parsed"):
        PickleScanner().scan(path, "model")


def test_zip_without_pickle_is_refused(tmp_path: Path) -> None:
    path: Path = tmp_path / "model.pth"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("weights.bin", b"\x00")
    with pytest.raises(UnsafePickleError, match="no pickle"):
        PickleScanner().scan(path, "model")


def test_downloader_scans_pickles(tmp_path: Path, file_downloader: FileDownloader) -> None:
    benign: Path = zip_checkpoint(tmp_path / "benign.pth", pickle.dumps(STATE, protocol=2))
    malicious: Path = zip_checkpoint(tmp_path / "malicious.pth", pickle.dumps(Payload(), protocol=2))
    downloader: ModelDownloader = ModelDownloader(file_downloader=file_downloader)
    downloader.download(make_weights(benign, weight_format=WeightFormat.PICKLE))
    with pytest.raises(UnsafePickleError):
        downloader.download(make_weights(malicious, weight_format=WeightFormat.PICKLE, name="malicious"))
    trusting: ModelDownloader = ModelDownloader(
        file_downloader=file_downloader, format_policy=FormatPolicy(pickle_scanner=None)
    )
    trusting.download(make_weights(malicious, weight_format=WeightFormat.PICKLE, name="malicious"))


def test_every_pickled_shard_is_scanned(tmp_path: Path, file_downloader: FileDownloader) -> None:
    benign: Path = tmp_path / "pytorch_model-00001-of-00002.bin"
    malicious: Path = tmp_path / "pytorch_model-00002-of-00002.bin"
    benign.write_bytes(pickle.dumps({"weight": [1.0, 2.0]}))
    malicious.write_bytes(pickle.dumps(Payload()))
    weights: ModelWeights = make_weights(benign, weight_format=WeightFormat.PICKLE, additional_files=(malicious,))
    with pytest.raises(UnsafePickleError):
        ModelDownloader(file_downloader=file_downloader).download(weights)


def test_an_archive_behind_a_pickle_does_not_hide_it(tmp_path: Path) -> None:
    benign: Path = zip_checkpoint(tmp_path / "benign.pth", pickle.dumps(STATE, protocol=2))
    path: Path = legacy_checkpoint(tmp_path / "model.pth", pickle.dumps(Payload(), protocol=2))
    path.write_bytes(path.read_bytes() + benign.read_bytes())
    assert zipfile.is_zipfile(path)
    with pytest.raises(UnsafePickleError, match="some readers only"):
        PickleScanner().scan(path, "model")


@pytest.mark.parametrize("name", ["archive/DATA.PKL", "archive/data.pkl"])
def test_every_pickle_of_an_archive_is_scanned(tmp_path: Path, name: str) -> None:
    path: Path = tmp_path / "model.pth"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(name, pickle.dumps(Payload(), protocol=2))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the repeated name
            archive.writestr("archive/data.pkl", pickle.dumps(STATE, protocol=2))
    with pytest.raises(UnsafePickleError, match="system"):
        PickleScanner().scan(path, "model")


def test_tar_archives_are_refused(tmp_path: Path) -> None:
    path: Path = tmp_path / "model.pth"
    with tarfile.open(path, "w:") as archive:
        # The name is a run of pickles of None, which starts the file.
        archive.addfile(tarfile.TarInfo("N." * 8))
    with pytest.raises(UnsafePickleError, match="tar archive"):
        PickleScanner().scan(path, "model")


def test_encrypted_archives_are_refused(tmp_path: Path) -> None:
    path: Path = zip_checkpoint(tmp_path / "model.pth", pickle.dumps(STATE, protocol=2))
    content: bytearray = bytearray(path.read_bytes())
    content[6] |= 1
    content[content.find(b"PK\x01\x02") + 8] |= 1
    path.write_bytes(content)
    with pytest.raises(UnsafePickleError, match="cannot be parsed"):
        PickleScanner().scan(path, "model")


def test_a_frame_between_module_and_name_is_no_reason_to_refuse(tmp_path: Path) -> None:
    # The pickler starts a new frame after 64 KiB, wherever that is.
    content: bytes = b"\x80\x04\x8c\x0bcollections\x95" + (17).to_bytes(8, "little") + b"\x8c\x0bOrderedDict\x93)R."
    assert pickle.loads(content) == collections.OrderedDict()
    path: Path = tmp_path / "model.pkl"
    path.write_bytes(content)
    PickleScanner().scan(path, "model")
