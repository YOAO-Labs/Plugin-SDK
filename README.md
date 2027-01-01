# YOAO Plugin SDK (Archived)

English | [简体中文](README.zh-CN.md)

> [!IMPORTANT]
> **This repository has moved into the main [`YOAO-Labs/YOAO`](https://github.com/YOAO-Labs/YOAO) monorepo and is archived read-only.**
>
> - Python SDK (`yoao-plugin-sdk`): [`YOAO-Labs/YOAO/packages/plugin-sdk-python`](https://github.com/YOAO-Labs/YOAO/tree/dev/packages/plugin-sdk-python)
> - JavaScript / TypeScript SDK (`@yoao/plugin-sdk`): [`YOAO-Labs/YOAO/packages/plugin-sdk-js`](https://github.com/YOAO-Labs/YOAO/tree/dev/packages/plugin-sdk-js)
> - Issues and pull requests: [`YOAO-Labs/YOAO/issues`](https://github.com/YOAO-Labs/YOAO/issues)
> - New releases (`plugin-sdk-v<X.Y.Z>`): [`YOAO-Labs/YOAO/releases`](https://github.com/YOAO-Labs/YOAO/releases)
>
> Package names (`yoao-plugin-sdk` on PyPI, `@yoao/plugin-sdk` on npm), install commands (`pip install yoao-plugin-sdk`, `npm install @yoao/plugin-sdk`), Python/JS module imports, and CLIs (`yoao-plugin`, `yoao-plugin-js`) are unchanged. Historical tags and Releases (`v0.1.0` through `v0.4.0`, including `SHA256SUMS` and release assets) remain accessible read-only at [`YOAO-Labs/Plugin-SDK/releases`](https://github.com/YOAO-Labs/Plugin-SDK/releases).

---

Plugin SDKs, CLIs, and shared runtime libraries for authors of independent YOAO (**You Only Annotate Once**) plugins.

This repository covers all four YOAO extension points under the `yoao-extension-manifest/v1` manifest schema:

- `inference` (`yoao-inference/v2`, container and direct modes)
- `trainer` (`yoao-trainer/v1`)
- `format_adapter` (`yoao-format-adapter/stdio-v1`)
- `theme` (`yoao-theme/v1`)

## Packages

| Path | Package | Runtime | Summary |
| --- | --- | --- | --- |
| [`packages/python`](packages/python/README.md) | `yoao-plugin-sdk` | Python `>=3.10` | Manifest validation, Bearer and `*_FILE` auth helpers, protocol models, `yoao-plugin` CLI, and optional inference runtime, authoring, and mask utilities |
| [`packages/js`](packages/js/README.md) | `@yoao/plugin-sdk` | Node.js `>=20` and TypeScript | Zero-dependency ESM and `.d.ts` package for manifest validation, declarative `--sc-*` theme validation, `yoao-trainer/v1` validators, auth helpers, and `yoao-plugin-js` CLI |

## Python optional extras

Python plugins on Python 3.10, 3.11, or 3.12 install the single `yoao-plugin-sdk` distribution and add only the extras they need.

| Extra | Module namespace | Scope |
| --- | --- | --- |
| Base (`yoao-plugin-sdk`) | `yoao_plugin_sdk.{manifest,auth,cli,inference,trainer,format_adapter}` | Manifest validation, auth helpers, `yoao-plugin` base commands (`version`, `validate`, `init`, `format check`, `trainer check`), stdio format adapter runtime (`run_stdio_adapter`), protocol models, and dependency-free trainer runtime components (`pydantic>=2.5` only) |
| `[inference-runtime]` | `yoao_plugin_sdk.inference.runtime` | Model LRU pool, tracker sessions, managed GPU lifecycle, and `plugin_service` route and auth helpers |
| `[inference]` | `yoao_plugin_sdk.inference`, `yoao_plugin_sdk.inference.authoring` | Detection authoring API (`create_detection_app`) and `yoao-plugin` `dev`, `check`, and `build` commands |
| `[mask]` | `yoao_plugin_sdk.inference.mask_utils` | Mask-to-polygon conversion, COCO RLE codecs, and prompt adapters |
| `[qualification]` | `yoao_plugin_sdk.inference.runtime.qualification_http` | Local loopback route-admission checks |
| `[trainer]` | `yoao_plugin_sdk.trainer` | Extension-point extra for trainer plugins (no extra runtime dependencies beyond base) |
| `[format]` | `yoao_plugin_sdk.format_adapter` | Extension-point extra for format adapter plugins (no extra runtime dependencies beyond base) |

`yoao-plugin-sdk` never pins PyTorch or TorchVision. Each plugin environment or container image pins its own ML framework and CUDA stack.

Base `yoao-plugin-sdk`, `[mask]`, `[trainer]`, `[format]`, and `@yoao/plugin-sdk` work standalone without platform contract packages. Only `[inference-runtime]` and `[inference]` depend on `yoao-sdk[protocol]`, the portable contract distribution owned by [YOAO](https://github.com/YOAO-Labs/YOAO).

## Quick start

### Python SDK

Install directly from PyPI (`pip install yoao-plugin-sdk`), or install in editable mode from a local checkout to develop and run the core tests:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e "packages/python[dev]"
yoao-plugin version
yoao-plugin init --type trainer --example ./my-trainer-plugin
yoao-plugin validate ./my-trainer-plugin/manifest.json
python -m pip install --no-deps --no-build-isolation ./my-trainer-plugin
yoao-plugin trainer check --manifest ./my-trainer-plugin/manifest.json --entrypoint my-trainer-plugin --preview
yoao-plugin init --type format_adapter ./my-format-plugin
yoao-plugin validate ./my-format-plugin/manifest.json
yoao-plugin format check ./my-format-plugin
python -m pytest packages/python/tests/test_sdk.py packages/python/tests/test_format_adapter_sdk.py packages/python/tests/trainer
```

To test the mask utilities extra, install `packages/python[mask,dev]` and run `python -m pytest --import-mode=importlib packages/python/tests/mask_utils`. For package details, CLI subcommands, and inference extras, see [`packages/python/README.md`](packages/python/README.md).

### JavaScript and TypeScript SDK

Install directly from npm (`npm install @yoao/plugin-sdk`), or run the test suite and CLI directly from a local checkout with Node.js `>=20`:

```sh
node --test packages/js/test/sdk.test.mjs
node packages/js/src/cli.mjs validate ./my-trainer-plugin/manifest.json
```

For exports and CLI usage, see [`packages/js/README.md`](packages/js/README.md).

## Related repositories

| Repository | Role |
| --- | --- |
| [YOAO](https://github.com/YOAO-Labs/YOAO) | Core annotation platform. Owns `yoao plugins` management, portable contract source (`yoao-sdk`), authorization, storage, and asset governance |
| [Plugin-SDK](https://github.com/YOAO-Labs/Plugin-SDK) | This repository. Provides multi-language SDKs, CLIs, and shared runtime utilities for custom plugins |
| [YOAO-Plugins](https://github.com/YOAO-Labs/YOAO-Plugins) | Official plugin implementations maintained by YOAO-Labs |
| [YOAO-Docs](https://github.com/YOAO-Labs/YOAO-Docs) | Official user guides, plugin development documentation, API references, and deployment guides |

## Publishing SDK releases

Run `pre-commit install` once to enable the pre-push check. CI also checks the PR merge result. If `v<version>` exists, changes to `packages/python` or the npm package require matching unpublished versions in `packages/python/src/yoao_plugin_sdk/_version.py` and `packages/js/package.json`. Parallel branches may share an unpublished version. Repository docs, the protocol lock and tests excluded from the npm package do not require a bump.

For a [coordinated release](https://yoao-labs.github.io/YOAO-Docs/dev/release#sdk-rollout), merge the approved provider changes first. Start **SDK rollout** on YOAO's `dev` with the registered `root`, not a PR SHA. Do not push a second tag. Review the resulting `scripts/protocol-requirements.lock` update in this repository. The group stays open until the official SDKs pass regression on all four default branches.

For standalone verification use **Actions → SDK release publish** with `target=dry-run`. `target=pypi-and-npm` publishes the Python and npm packages via OIDC; `publish_github_release` also archives the packages and `SHA256SUMS` on GitHub.

## License

First-party SDK source in this repository is licensed under the [MIT License](LICENSE). Third-party dependencies and plugin model assets retain their own licenses and terms.
