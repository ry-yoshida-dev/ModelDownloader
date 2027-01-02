# ModelDownloader

## Overview

`model_downloader` downloads model weights declared with what an application needs to know before using them: their
serialization format, their licensing, and who published them. A `ModelWeights` wraps the `RemoteFile` of
[FileDownloader](https://github.com/ry-yoshida-dev/FileDownloader), which does the downloading, caching, verification,
and mirror fallback. Before anything is downloaded, a `FormatPolicy` refuses formats that are not allowed, and an
optional `license_kit.UsePolicy` refuses weights whose licenses do not permit the intended use. Pickled weights are allowed by
default but scanned statically after download: a pickle importing anything outside an allowlist of tensor-rebuilding
names is refused without ever being unpickled. Weights may list the additional files needed
to load them, such as configurations, downloaded alongside. Licenses are described with
[License](https://github.com/ry-yoshida-dev/License): the license the weights are published under, combined with the
terms of the datasets they were trained on. A `transformers` checkpoint, the files of one Hub repository revision, is
declared as a `HubSnapshot` and downloaded into the snapshot folder that `from_pretrained` loads.

Weights published only on servers that may disappear can be mirrored to Hugging Face with
`HuggingFaceMirrorPublisher`. It publishes only when the licensing permits redistribution and every obligation can be fulfilled by the mirror itself
(attribution, notices, keeping the terms), so licenses requiring source disclosure are refused. It uploads the
unmodified files, the license text, any notice, and a model card crediting the origin in one commit, refuses
repositories holding other files, and returns each mirror as a source pinned to that commit, to append to the same
`RemoteFile` since the sha256 digest is unchanged.

Packages keep their own `ModelCatalog` of `ModelWeights`; this package holds no model list. `ModelDownloader.resolve`
takes a catalog name or a path of local weights, so task packages need no resolution of their own; local weights are
checked against the licensing the caller declares, or as undeclared, every use unspecified.

Module details are in [src/model_downloader/](src/model_downloader/README.md).

## Installation

```bash
uv add model-downloader --index ry-yoshida-dev=https://ry-yoshida-dev.github.io/python-index/simple/
```

## Usage

Declare weights with an original source and a mirror, and the datasets they were trained on:

```python
from file_downloader import HuggingFaceSource, RemoteFile, UrlSource
from license_kit import DatasetTerms, License, WorkOrigin

from model_downloader import ModelWeights, WeightFormat

RTMPOSE_M = ModelWeights(
    name="rtmpose-m-body7-256x192",
    files=(
        RemoteFile(
            filename="rtmpose-m.zip",
            sources=(
                UrlSource("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m.zip"),
                HuggingFaceSource(repository_id="owner/rtmpose-mirror", filename="rtmpose-m.zip"),
            ),
            sha256="...",
        ),
    ),
    weight_format=WeightFormat.ONNX,
    weights_license=License.APACHE_2_0,
    training_datasets=(DatasetTerms.COCO, DatasetTerms.MPII_HUMAN_POSE),
    origin=WorkOrigin(authors="OpenMMLab", project_url="https://github.com/open-mmlab/mmpose"),
)
# RTMPOSE_M.license combines Apache-2.0 with the terms of COCO and MPII Human Pose.
```

Declare a `transformers` checkpoint by its repository revision, naming them once:

```python
from model_downloader import HubSnapshot, SnapshotFile

RT_DETR = ModelWeights(
    name="rtdetr-r18vd",
    files=HubSnapshot(
        repository_id="PekingU/rtdetr_r18vd",
        revision="<commit hash>",
        files=(SnapshotFile(path="model.safetensors", sha256="..."), SnapshotFile(path="config.json", sha256="...")),
    ),
    weight_format=WeightFormat.SAFETENSORS,
    weights_license=License.APACHE_2_0,
    training_datasets=(DatasetTerms.COCO,),
    origin=WorkOrigin(authors="Yian Zhao et al., Baidu", project_url="https://github.com/lyuwenyu/RT-DETR"),
)
```

Collect weights into a catalog, build the downloader from a configuration file, and resolve a name or a local path:

```yaml
model_downloader:
  hub_settings:
    credential: environment
    cache_directory: /data/hf-cache
    is_offline: false
```

```python
from dataclasses import replace

from dictconfig_handler import DictConfigHandler
from license_kit import IntendedUse, License, UseAssessment, UsePolicy

from model_downloader import ModelCatalog, ModelDownloader, WeightsSettings

CATALOG = ModelCatalog((RTMPOSE_M, RT_DETR))  # also finds RT_DETR by "PekingU/rtdetr_r18vd"
use = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=True,
    is_redistributed=False,
    is_offered_over_network=True,
)
downloader = replace(
    DictConfigHandler(cfg=cfg).build_dataclass(ModelDownloader, key="model_downloader"),
    use_policy=UsePolicy(intended_use=use, is_unspecified_accepted=True),
)
downloaded = downloader.resolve(CATALOG, WeightsSettings(name="rtdetr-r18vd"))
model = AutoModelForObjectDetection.from_pretrained(downloaded.directory)  # no request: the verified snapshot folder
for requirement in UseAssessment.assess(downloaded.license, use).requirements:
    print(requirement.obligation)  # e.g. attribution to fulfill
local = downloader.resolve(CATALOG, WeightsSettings(name="/models/my-detector", license=License.MIT))
served = downloader.check_use(CATALOG, WeightsSettings(name="rtmpose-m-body7-256x192"))  # downloads nothing
```

Refuse pickles altogether:

```python
from model_downloader import FormatPolicy, WeightFormat

strict = ModelDownloader(
    format_policy=FormatPolicy(allowed_formats=frozenset(f for f in WeightFormat if not f.is_code_executed_on_load))
)
```

Mirror weights whose license permits it:

```python
from pathlib import Path

from hugging_face_account import HubSettings

from model_downloader import HuggingFaceMirrorPublisher

publisher = HuggingFaceMirrorPublisher(hub_settings=HubSettings())  # HF_TOKEN, else the stored `hf auth login` token
plan = publisher.plan(RTMPOSE_M, "owner/rtmpose-mirror", license_file=Path("LICENSE"))
print(plan.model_card)
mirrors = publisher.publish(plan)  # filename -> HuggingFaceSource pinned to the commit
```
