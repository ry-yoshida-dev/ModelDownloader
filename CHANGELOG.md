# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

## [0.8.0] - 2026-12-31

### Changed

- **Breaking:** `ModelWeights.files` takes the remote files, the weight file first, or a `HubSnapshot`, in place of
  `file`, `companions`, `snapshot` and `ModelWeights.from_hub_snapshot`. `ModelWeights.remote_files` lists every file to
  download, as `files` did.
- **Breaking:** `DownloadedModel.path` is `weights_path`, and `companion_paths` is `additional_file_paths`; the argument
  `companions` of `ModelDownloader.resolve` is `additional_files`.
- **Breaking:** `ModelCatalog.license_of` no longer refuses a revision for catalog weights; `ModelDownloader.resolve`,
  `locate` and `check_use` still do.
- **Breaking:** `HuggingFacePublisher` is `HuggingFaceMirrorPublisher`, and `ModelCardRenderer` is `MirrorCardRenderer`.
  Their modules are in `mirror/hugging_face/`.
- **Breaking:** the package `pickle_scan` is `scan.pickle`; `PickleScanner` and `SafePickleGlobals` are still imported from
  `model_downloader`.
- **Breaking:** the modules declaring weights are in the package `weights`, and those of the catalog and its settings in
  `catalog`. Every class is still imported from `model_downloader`.

### Removed

- **Breaking:** `DownloadedModel.weights`. `ModelCatalog.get` gives the declaration of catalog weights.

## [0.7.0] - 2026-12-31

### Added

- A `HubSnapshot` may hold files of the same name in several folders, such as the tokenizers of two networks.

## [0.6.0] - 2026-12-29

### Security

- `PickleScanner` refuses three kinds of files that passed the scan although `torch.load(weights_only=False)` ran code
  from them: a pickle with a harmless zip archive appended, a zip archive whose `data.pkl` is spelled in upper case, and
  the tar archives of the first PyTorch versions. Loading with `weights_only=True` was not affected.

### Changed

- **Breaking:** `HuggingFacePublisher.plan` refuses weights with a file named `LICENSE`, `NOTICE`, `README.md` or
  `.gitattributes`, which the mirror replaced by its own while returning it as an identical copy.

### Fixed

- `PickleScanner` no longer refuses some harmless pickles of protocol 4 and 5 larger than 64 KiB, in which a frame starts
  between the module and the name of an import.
- `PickleScanner` raises `UnsafePickleError` for encrypted and damaged archives too.
- `ModelDownloader.locate` refuses a revision for a local folder written with `~`.

## [0.5.0] - 2026-12-28

### Added

- `WeightsSettings`: name, license, revision and pickle permission of the weights a model loads, one `weights` section
  for every task package.
- `TransformersWeightsFactory.weights` declares sharded weights, pickled ones, and tokenizers without `tokenizer.json`.
- `TransformersFile` names the generation, processor and video processor configurations, and WordPiece vocabularies.
- `ModelCatalog.license_of` decides the license of declared and undeclared weights.

### Changed

- **Breaking:** `ModelDownloader.resolve` and `locate` take `WeightsSettings` in place of the name, `licensing` and
  `revision`; `assess` is `check_use` and returns the license.
- **Breaking:** `DownloadedModel` and `TransformersLocation` hold the `license` of the weights, always set, in place of
  an `assessment` that was `None` without a use policy. `license_kit.UseAssessment.of(license, use)` gives the
  requirements of a use.
- **Breaking:** `TransformersLocation.is_pickle_allowed` replaces `weights`.
- Every shard of pickled weights is scanned, not only the first file.
- `ModelDownloader.resolve` refuses `revision` and `is_pickle_allowed`, which only `transformers` checkpoints have.
- **Breaking:** classes named after an action or a value are named after what they do. The old names are gone:

| Before | After |
| ------ | ----- |
| `TransformersPublisher` | `TransformersWeightsFactory` |
| `ModelCard` | `ModelCardRenderer` |
| `HuggingFaceLicense` | `HuggingFaceLicenseMapper` |
| `PickleGlobals` | `SafePickleGlobals` |

## [0.4.0] - 2026-12-27

### Added

- `TransformersPublisher` and `TransformersFile`, which declare the `transformers` checkpoints of one Hub account.
- `ModelDownloader.locate`, which checks the use of a `transformers` checkpoint, from the catalog, a local folder or any
  Hub repository, and returns the arguments of `from_pretrained` as a `TransformersLocation`.

## [0.3.0] - 2026-12-27

### Removed

- **Breaking:** the MPL, LGPL, GPL, and AGPL entries of `HuggingFaceLicense.IDENTIFIERS`. `HuggingFacePublisher.plan`
  refuses these licenses before a model card is rendered, since a mirror cannot disclose the source;
  `HuggingFaceLicense.metadata` called directly now gives `license: other` for them.

## [0.2.0] - 2026-12-26

### Added

- `ModelWeights.training_datasets` declares the dataset terms the weights were trained on, and
  `ModelWeights.license` combines them with the license of the weights; the mirror model card names them.
- `HubSnapshot` and `SnapshotFile` declare weights stored as files of one pinned Hugging Face repository revision,
  and `ModelWeights.from_hub_snapshot` builds the weights from them without repeating the repository or revision.
  Downloading such weights returns the snapshot folder in `DownloadedModel.directory`, ready for `from_pretrained`.
- `DownloadedModel.directory`, the folder to load the files from, and `DownloadedModel.weights`, the catalog entry
  the files came from, or `None` for local files.
- `ModelDownloader.resolve` takes a catalog name, a repository id of a catalog snapshot, or a local file or folder,
  and returns a `DownloadedModel`. Local weights are checked against the licensing the caller declares, or
  against `license_kit.UNDECLARED_LICENSE` when none is declared.
- `ModelDownloader.assess` checks the use of catalog or declared weights without fetching anything, for weights
  that run elsewhere.
- `ModelCatalog.get` and lookups by the repository id of snapshot weights.
- The release workflow and the CI `install` job, which installs the package from the package index.

### Changed

- **Breaking:** `ModelDownloader` is built from a configuration section: `hub_settings` holds the token source,
  endpoint, cache, and offline mode of every download and replaces the Hub settings of `file_downloader`.
- **Breaking:** `ModelWeights.license` is renamed to `weights_license`; `license` is now the combined licensing of
  the weights and their training datasets.
- **Breaking:** `HuggingFacePublisher` takes `is_conditional_accepted` and `is_unspecified_accepted` instead of a
  set of accepted permissions, following license-kit 0.3.0.
- **Breaking:** requires license-kit 0.3.0, hugging-face-account 0.2.0, and file-downloader 0.2.0, installed from
  the package index.

### Removed

- **Breaking:** the `ModelOrigin` alias; use `license_kit.WorkOrigin`.
- **Breaking:** `ModelCatalog.of`; declare a module-level `ModelCatalog` and look weights up with `get` or
  `ModelDownloader.resolve`.
