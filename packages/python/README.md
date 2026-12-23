# `yoao-plugin-sdk`

English | [简体中文](README.zh-CN.md)

Unified Python SDK (`requires-python >= 3.10`) for authoring YOAO plugins across all four extension points (`inference`, `trainer`, `format_adapter`, and `theme`). See the [Plugin-SDK repository README](../../README.md) for workspace overview and related repositories.

## Capabilities

### Included in the base package (`pydantic>=2.5`)

- **Manifest validation** (`yoao_plugin_sdk.manifest`, re-exported from `yoao_plugin_sdk`): `ExtensionManifestV1`, `load_manifest_file`, and `validate_manifest_dict` for strict `yoao-extension-manifest/v1` validation, including `container` and `direct` inference modes.
- **Auth helpers** (`yoao_plugin_sdk.auth`): `verify_bearer_token` for constant-time Bearer token comparison and `read_secret` for direct or `*_FILE` secret loading.
- **Protocol models**:
  - `yoao_plugin_sdk.inference`: `yoao-inference/v2` manifest models and capability constants.
  - `yoao_plugin_sdk.trainer`: `yoao-trainer/v1` contract models (`TrainerCapabilitiesV1`, `ValidateConfigResultV1`, `TrainSpecV1`, `TrainEventV1`, `TrainReceiptV1`, `PreviewSpecV1`, `PreviewReportV1`, and related types), atomic file I/O (`digest_file`, `atomic_write_bytes`, `atomic_write_json`, `immutable_copy`, `sync_directory`), structured errors (`TrainerError`, `InputMismatchError`, `NativeConfigurationMismatch`, `NativeRuntimeMismatch`, `DatasetContractError`, `classify_failure`, `sanitize_failure_message`), runtime helpers (`EventEmitter`, `CheckpointSlotStore`, `SUPERVISOR_OWNED_ARTIFACTS`, `build_artifact_entry`, `load_dataset_identity`, `run_with_signal_receipt`), frozen input membership prover (`InputMembership`, `POLICY_DIGEST`), pure-stdlib dataset and lineage checks (`validate_source_lineage`, `validate_frozen_manifest_core`, `validate_sample_files`, `validate_yolo_bbox_label`), strict schema and metric helpers (`validate_value`, `normalized`, `metrics_of`, `hash_source_files`), and the `TrainerPlugin` CLI driver (`run_trainer_cli`, `build_trainer_parser`).
  - `yoao_plugin_sdk.format_adapter`: `yoao-format-adapter/stdio-v1` stdio NDJSON runtime (`run_stdio_adapter`, `resolve_confined_path`, `StdioAdapterError`) and protocol models (`FormatAdapterImportSpec`, `FormatAdapterExportSpec`, `ParsedAnnotation`, `ParsedItem`, `ExportTaskRecord`, `ExportFile`, `ExportMediaRef`, `ImportContext`, `ExportContext`).
- **Base CLI** (`yoao-plugin`): `version`, `init` (including `--type format_adapter` and `--type trainer --example`), `validate`, `format check`, and `trainer check`.

### Optional extras

- `[inference-runtime]` (`yoao_plugin_sdk.inference.runtime`): `ManagedLruPool`, `TrackerSessionManager`, `ManagedGpuLifecycle`, device and GPU helpers, lifecycle evidence helpers, and `plugin_service` route and auth integration.
- `[inference]` (`yoao_plugin_sdk.inference`, `yoao_plugin_sdk.inference.authoring`): framework-independent detection authoring API (`Detection`, `DetectionConfig`, `DetectionModel`, `DetectionProvider`, `create_detection_app`, `load_manifest`) and `yoao-plugin` `dev`, `check`, and `build` commands.
- `[mask]` (`yoao_plugin_sdk.inference.mask_utils`): `mask_to_polygon`, `mask_to_multi_polygon`, `mask_to_preview_polygon`, `normalize_coords`, COCO RLE codecs (`encode_coco_rle`, `decode_coco_rle`, `validate_coco_rle`), and prompt adapters.
- `[qualification]` (`yoao_plugin_sdk.inference.runtime.qualification_http`): ephemeral loopback HTTP client and route-admission helper for local qualification runs.
- For a managed, weight-free uv installation, call `inference.runtime.uv_qualification.qualify_uv_gpu` at startup. The launcher must start the process in the package root and set `YOAO_PLUGIN_LOCKFILE` to the selected lockfile's relative path. Qualification hashes that file, checks the CUDA device UUID, and measures two pool allocation and release cycles. The lockfile must be a regular file inside the package. No path component may be a symlink. Bind the report's `boot_id` to `ManagedGpuLifecycle`. Inside the serialized, admitted builder, call `verify_model` with a verified model identity and a cold builder before serving that model. This does not qualify an OCI image or replace signed GPU admission.
- `[trainer]` and `[format]`: extension-point extras with no extra runtime dependencies beyond the base package.

`[inference-runtime]` and `[inference]` depend on `yoao-sdk[protocol]` from [YOAO](https://github.com/YOAO-Labs/YOAO). All other extras work standalone without `yoao-sdk`. `yoao-plugin-sdk` never pins PyTorch or TorchVision.

### Direct inference setup

For a flat-layout plugin, package `manifest.json` at `share/<distribution_name>/manifest.json` in the installation prefix. Call `yoao_plugin_sdk.inference.runtime.plugin_manifest_identity(distribution_name, source_root=source_root)` with the directory that contains the plugin module or package. In a source checkout, this directory contains `pyproject.toml` and `manifest.json`.

For an unregistered service, merge `direct_plugin_setup_fields(**identity, pool_topology=pools, runtime_versions=versions, device=device)` into `/setup`. Use `cpu` or `cuda`. Report the same pools in `/health`. For a managed service, use `plugin_service.plugin_setup_fields` instead. Never substitute direct fields after a configuration error.

Keep `YOAO_PLUGIN_TOKEN_FILE` configured for `/setup` and `/predict`. Only supervised `uv_venv` services bound to loopback with an installation ID can omit it. `/health` is public.

To target one process, send `X-YOAO-Direct-Boot-ID` once with the `residency.boot_id` from `/health`. A stale or repeated value, an unavailable lifecycle, or a registry binding returns HTTP 409 before inference. This header does not replace authentication.

### Performance samples

`NvmlPerfHudCollector.sample_snapshot()` returns a `PerfHudSample`. A missing reading is `None`. `sample()` and `to_dict()` omit missing fields. Use `to_dict(include_none=True)` to keep them.

| Field | Meaning |
| --- | --- |
| `gpu_uuid` | UUID read from the selected NVML handle. The UUID passed to the collector selects a handle but is never a reading. |
| `observed_device_uuid` | Physical `GPU-*` UUID read from NVML. For a MIG slice this requires a readable parent handle. |
| `observed_mig_uuid` | `MIG-*` UUID read from the selected slice. The collector does not report board temperature or power for a slice. |
| `container_cpu_percent` | CPU time charged to the process's Linux cgroup divided by elapsed wall time between samples. One busy core is 100%. Multiple cores can exceed 100%. The first sample has no rate. |
| `container_memory_percent` | Bytes charged to the cgroup, including page cache, divided by the smallest visible hard memory limit. If all visible limits are unlimited, the denominator is physical RAM. |
| `cpu_percent`, `ram_used_mb`, `ram_total_mb`, `ram_percent` | System-wide readings from `psutil`, not cgroup readings. |
| `process_rss_mb` | Resident memory of the current process, not total cgroup memory. |

The two cgroup readings work independently on Linux cgroup v2 and on v1 with the corresponding `cpuacct` or `memory` controller. Neither requires GPU hardware or `psutil`. A CPU counter reset, an unreadable counter, or an unknown denominator does not produce a zero reading. Set `include_system=False` to omit both cgroup and system readings.

## Installation

Install from a local repository checkout (from `packages/python`):

```sh
# Base package (pydantic>=2.5 only)
python -m pip install -e .

# Optional extras
python -m pip install -e ".[mask]"
python -m pip install -e ".[dev]"
```

When installing from published wheels or a local wheelhouse (with `yoao-sdk[protocol]` available for inference extras):

```sh
python -m pip install yoao-plugin-sdk
python -m pip install "yoao-plugin-sdk[inference-runtime]"
python -m pip install "yoao-plugin-sdk[inference]"
python -m pip install "yoao-plugin-sdk[inference-runtime,mask]"
```

## Quick start

```sh
yoao-plugin version
yoao-plugin init --type trainer --example ./my-trainer-plugin
yoao-plugin validate ./my-trainer-plugin/manifest.json
python -m pip install --no-deps --no-build-isolation ./my-trainer-plugin
yoao-plugin trainer check --manifest ./my-trainer-plugin/manifest.json --entrypoint my-trainer-plugin --preview

yoao-plugin init --type format_adapter ./my-format-plugin
yoao-plugin validate ./my-format-plugin/manifest.json
yoao-plugin format check ./my-format-plugin

# Generate the runnable CPU color-region detection demo (running it requires [inference])
yoao-plugin init --type inference --example ./my-detector-plugin
```

For inference authoring commands (after installing `[inference]`):

```sh
yoao-plugin dev --help
yoao-plugin check --help
yoao-plugin build --help
```

## Testing

From `packages/python`:

```sh
# Core, format adapter, and trainer SDK tests (base + [dev])
python -m pytest tests/test_sdk.py tests/test_format_adapter_sdk.py tests/trainer

# Mask utilities tests ([mask,dev])
python -m pytest --import-mode=importlib tests/mask_utils

# Full suite (requires yoao-sdk[protocol] and [inference,mask,qualification,dev])
python -m pytest --import-mode=importlib tests
```

## License

First-party source in this package is licensed under the [MIT License](LICENSE). Third-party dependencies and plugin assets retain their own licenses and terms.
