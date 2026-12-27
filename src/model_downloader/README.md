# model_downloader

## Overview

Declaring model weights with their format, licensing, and origin, downloading them under format and license
policies, and mirroring them.

## Components

| Component | Description |
| --------- | ----------- |
| [model_weights.py](./model_weights.py) | `ModelWeights`: name, remote file, companion files, format, weights license, training datasets, and origin of published weights, and their combined licensing. |
| [hub_snapshot.py](./hub_snapshot.py) | `HubSnapshot`: files of one Hugging Face repository revision, loaded together as a folder. |
| [snapshot_file.py](./snapshot_file.py) | `SnapshotFile`: path in the repository, digest, and size of one file of a snapshot. |
| [model_catalog.py](./model_catalog.py) | `ModelCatalog`: weights looked up by unique name, or by repository for snapshot weights; decides the license of declared and undeclared weights. |
| [weights_settings.py](./weights_settings.py) | `WeightsSettings`: which weights a model loads, the `weights` section shared by the task packages. |
| [weight_format.py](./weight_format.py) | `WeightFormat`: serialization formats and whether loading runs code. |
| [format_policy.py](./format_policy.py) | `FormatPolicy`: allowed formats, and the pickle scan run after download. |
| [downloader.py](./downloader.py) | `ModelDownloader`: Hub settings and a `license_kit.UsePolicy`; checks the format and the use, downloads with a `FileDownloader`, scans the result, resolves catalog names or local weights, and checks a use without fetching the weights. |
| [downloaded_model.py](./downloaded_model.py) | `DownloadedModel`: local files, the folder to load them from, and their license. |
| [pickle_scan/](./pickle_scan/README.md) | Static scan of pickled checkpoints against an allowlist of imported names. |
| [errors/](./errors/README.md) | Refusals by format, pickle content, mirror conflict, or unknown name. |
| [mirror/](./mirror/README.md) | Hugging Face mirrors published when the license permits redistribution. |
| [transformers/](./transformers/README.md) | Declaring `transformers` checkpoints, and where they load from. |
