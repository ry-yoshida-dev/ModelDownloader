# model_downloader

## Overview

Declaring model weights with their format, licensing, and origin, downloading them under format and license
policies, and mirroring them.

## Components

| Component | Description |
| --------- | ----------- |
| [weights/](./weights/README.md) | Declaring published weights: files, format, licensing, and origin. |
| [catalog/](./catalog/README.md) | Weights a package offers, and the settings choosing among them. |
| [format_policy.py](./format_policy.py) | `FormatPolicy`: allowed formats, and the pickle scan run after download. |
| [downloader.py](./downloader.py) | `ModelDownloader`: Hub settings and a `license_kit.UsePolicy`; checks the format and the use, downloads with a `FileDownloader`, scans the result, resolves catalog names or local weights, and checks a use without fetching the weights. |
| [downloaded_model.py](./downloaded_model.py) | `DownloadedModel`: local files, the folder to load them from, and their license. |
| [scan/](./scan/README.md) | Static scans of weight files whose loading could run code. |
| [errors/](./errors/README.md) | Refusals by format, pickle content, mirror conflict, or unknown name. |
| [mirror/](./mirror/README.md) | Hugging Face mirrors published when the license permits redistribution. |
| [transformers/](./transformers/README.md) | Declaring `transformers` checkpoints, and where they load from. |
