# model_downloader

## Overview

Declaring model weights with their format, licensing, and origin, downloading them under format and license
policies, and mirroring them.

## Components

| Component | Description |
| --------- | ----------- |
| [model_weights.py](./model_weights.py) | `ModelWeights`: name, remote file, companion files, format, licensing, and origin of published weights. |
| [model_catalog.py](./model_catalog.py) | `ModelCatalog`: weights looked up by unique name. |
| [weight_format.py](./weight_format.py) | `WeightFormat`: serialization formats and whether loading runs code. |
| [model_origin.py](./model_origin.py) | `ModelOrigin`: the name this package first gave `license_kit.WorkOrigin`, the authors, project page, and paper to credit. |
| [format_policy.py](./format_policy.py) | `FormatPolicy`: allowed formats, and the pickle scan run after download. |
| [downloader.py](./downloader.py) | `ModelDownloader`: checks the format and a `license_kit.UsePolicy`, downloads with a `FileDownloader`, and scans the result. |
| [downloaded_model.py](./downloaded_model.py) | `DownloadedModel`: local files and the assessment of their use. |
| [pickle_scan/](./pickle_scan/README.md) | Static scan of pickled checkpoints against an allowlist of imported names. |
| [errors/](./errors/README.md) | Refusals by format, pickle content, mirror conflict, or unknown name. |
| [mirror/](./mirror/README.md) | Hugging Face mirrors published when the license permits redistribution. |
