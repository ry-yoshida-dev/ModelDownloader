# ModelDownloader

## Overview

`model_downloader` downloads model weights declared with what an application needs to know before using them: their
serialization format, their licensing, and who published them. A `ModelWeights` wraps the `RemoteFile` of
[FileDownloader](https://github.com/ry-yoshida-dev/FileDownloader), which does the downloading, caching, verification,
and mirror fallback. Before anything is downloaded, a `FormatPolicy` refuses formats that are not allowed, and an
optional `license_kit.UsePolicy` refuses weights whose licenses do not permit the intended use. Pickled weights are allowed by
default but scanned statically after download: a pickle importing anything outside an allowlist of tensor-rebuilding
names is refused without ever being unpickled. Weights may carry companion files, such as configurations, downloaded
alongside. Licenses are described with [License](https://github.com/ry-yoshida-dev/License).

Weights published only on servers that may disappear can be mirrored to Hugging Face with `HuggingFacePublisher`. It
publishes only when the licensing permits redistribution and every obligation can be fulfilled by the mirror itself
(attribution, notices, keeping the terms), so licenses requiring source disclosure are refused. It uploads the
unmodified files, the license text, any notice, and a model card crediting the origin in one commit, refuses
repositories holding other files, and returns each mirror as a source pinned to that commit, to append to the same
`RemoteFile` since the sha256 digest is unchanged.

Packages keep their own `ModelCatalog` of `ModelWeights`; this package holds no model list.

Module details are in [src/model_downloader/](src/model_downloader/README.md).

## Installation

```bash
uv add "model-downloader @ git+https://github.com/ry-yoshida-dev/ModelDownloader"
```

## Usage

Declare weights with an original source and a mirror:

```python
from file_downloader import HuggingFaceSource, RemoteFile, UrlSource
from license_kit import License

from model_downloader import ModelOrigin, ModelWeights, WeightFormat

RTMPOSE_M = ModelWeights(
    name="rtmpose-m-body7-256x192",
    file=RemoteFile(
        filename="rtmpose-m.zip",
        sources=(
            UrlSource("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m.zip"),
            HuggingFaceSource(repository_id="owner/rtmpose-mirror", filename="rtmpose-m.zip"),
        ),
        sha256="...",
    ),
    weight_format=WeightFormat.ONNX,
    license=License.APACHE_2_0.definition,
    origin=ModelOrigin(authors="OpenMMLab", project_url="https://github.com/open-mmlab/mmpose"),
)
```

Collect weights into a catalog and look them up by name:

```python
from model_downloader import ModelCatalog

CATALOG = ModelCatalog.of(RTMPOSE_M)
weights = CATALOG.get("rtmpose-m-body7-256x192")  # UnknownModelError lists the known names
```

Download for a commercial product, refusing pickles altogether:

```python
from license_kit import IntendedUse

from license_kit import UsePolicy

from model_downloader import FormatPolicy, ModelDownloader, WeightFormat

use = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=True,
    is_redistributed=False,
    is_offered_over_network=True,
)
downloader = ModelDownloader(
    format_policy=FormatPolicy(allowed_formats=frozenset(f for f in WeightFormat if not f.is_code_executed_on_load)),
    use_policy=UsePolicy(intended_use=use),
)
downloaded = downloader.download(weights)
assert downloaded.assessment is not None
for requirement in downloaded.assessment.requirements:
    print(requirement.obligation)  # e.g. attribution to fulfill
```

Mirror weights whose license permits it:

```python
from pathlib import Path

from model_downloader import HuggingFacePublisher

from hugging_face_account import HubSettings

publisher = HuggingFacePublisher(hub_settings=HubSettings())  # HF_TOKEN, else the stored `hf auth login` token
plan = publisher.plan(RTMPOSE_M, "owner/rtmpose-mirror", license_file=Path("LICENSE"))
print(plan.model_card)
mirrors = publisher.publish(plan)  # filename -> HuggingFaceSource pinned to the commit
```
