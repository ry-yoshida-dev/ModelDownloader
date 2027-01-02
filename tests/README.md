# tests

## Overview

Unit tests with local files standing in for downloads and a fake Hugging Face API, without network access.

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | Published files, a temporary file downloader, `local_file`, and `make_weights`. |
| [local_source.py](./local_source.py) | `LocalSource`: a source copying a local file. |
| [fake_api.py](./fake_api.py) | `FakeApi`: stands in for `HfApi`, recording calls and serving existing files. |
| [payload.py](./payload.py) | `Payload`: an object pickling to a shell call, only ever scanned. |
| [test_download.py](./test_download.py) | Catalogs, formats, license and format policies, training data, additional files, downloads, and building from a configuration section. |
| [test_resolve.py](./test_resolve.py) | Catalog names and local weights resolved, undeclared licenses, uses checked without downloads, and Hub snapshots. |
| [test_pickle_scanner.py](./test_pickle_scanner.py) | Pickle scans of zip and legacy checkpoints across protocols. |
| [test_mirror.py](./test_mirror.py) | Mirror plans and model cards by license, refusals, and publishing in one pinned commit. |
| [test_transformers.py](./test_transformers.py) | Declared `transformers` checkpoints, and where they and others load from. |
