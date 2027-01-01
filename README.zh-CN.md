# YOAO Plugin SDK（已归档）

[English](README.md) | 简体中文

> [!IMPORTANT]
> **本仓库源码已回迁至主仓 [`YOAO-Labs/YOAO`](https://github.com/YOAO-Labs/YOAO)，原仓库只读归档。**
>
> - Python SDK（`yoao-plugin-sdk`）：[`YOAO-Labs/YOAO/packages/plugin-sdk-python`](https://github.com/YOAO-Labs/YOAO/tree/dev/packages/plugin-sdk-python)
> - JavaScript / TypeScript SDK（`@yoao/plugin-sdk`）：[`YOAO-Labs/YOAO/packages/plugin-sdk-js`](https://github.com/YOAO-Labs/YOAO/tree/dev/packages/plugin-sdk-js)
> - 问题反馈与 PR：[`YOAO-Labs/YOAO/issues`](https://github.com/YOAO-Labs/YOAO/issues)
> - 后续版本发布（`plugin-sdk-v<X.Y.Z>`）：[`YOAO-Labs/YOAO/releases`](https://github.com/YOAO-Labs/YOAO/releases)
>
> 安装方式（`pip install yoao-plugin-sdk`、`npm install @yoao/plugin-sdk`）、分发包名、导入路径以及 CLI（`yoao-plugin`、`yoao-plugin-js`）均保持不变。历史标签与 Release（`v0.1.0` 至 `v0.4.0`，含 `SHA256SUMS` 与发布制品）继续在 [`YOAO-Labs/Plugin-SDK/releases`](https://github.com/YOAO-Labs/Plugin-SDK/releases) 只读保留。

---

面向独立 YOAO（**You Only Annotate Once**）插件开发者的多语言插件 SDK、CLI 与共享运行时仓库。

本仓库基于统一的 `yoao-extension-manifest/v1` 清单规范，覆盖 YOAO 全部四个扩展点：

- `inference`：推理服务（`yoao-inference/v2`，支持 `container` 与 `direct` 模式）
- `trainer`：训练器（`yoao-trainer/v1`）
- `format_adapter`：格式适配器（`yoao-format-adapter/stdio-v1`）
- `theme`：声明式主题（`yoao-theme/v1`）

## 包结构

| 路径 | 分发包 | 运行时要求 | 说明 |
| --- | --- | --- | --- |
| [`packages/python`](packages/python/README.zh-CN.md) | `yoao-plugin-sdk` | Python `>=3.10` | 清单校验、Bearer 与 `*_FILE` 鉴权辅助、各扩展点协议模型、`yoao-plugin` CLI，以及按需安装的推理运行时、检测开发接口与掩码工具 |
| [`packages/js`](packages/js/README.zh-CN.md) | `@yoao/plugin-sdk` | Node.js `>=20` / TypeScript | 零运行时依赖的 ESM 与 `.d.ts` 包，提供清单校验、声明式 `--sc-*` 主题校验、`yoao-trainer/v1` 契约校验、鉴权辅助与 `yoao-plugin-js` CLI |

## Python 可选依赖

Python 3.10、3.11 或 3.12 插件均安装统一的 `yoao-plugin-sdk` 分发包，并按需选择对应 extra：

| Extra | 模块命名空间 | 适用范围 |
| --- | --- | --- |
| 基础包（`yoao-plugin-sdk`） | `yoao_plugin_sdk.{manifest,auth,cli,inference,trainer,format_adapter}` | 清单校验、鉴权辅助、`yoao-plugin` 基础命令（`version`、`validate`、`init`、`format check`、`trainer check`）、stdio 格式适配器运行时（`run_stdio_adapter`）、各扩展点协议模型与零 ML 依赖的训练器公共运行时组件（仅依赖 `pydantic>=2.5`） |
| `[inference-runtime]` | `yoao_plugin_sdk.inference.runtime` | 模型 LRU 池、有状态追踪会话、受管 GPU 生命周期与 `plugin_service` 路由及鉴权集成 |
| `[inference]` | `yoao_plugin_sdk.inference`、`yoao_plugin_sdk.inference.authoring` | 检测插件开发接口（`create_detection_app`）及 `yoao-plugin` 的 `dev`、`check`、`build` 命令 |
| `[mask]` | `yoao_plugin_sdk.inference.mask_utils` | 掩码转多边形、COCO RLE 编解码与交互式提示适配器 |
| `[qualification]` | `yoao_plugin_sdk.inference.runtime.qualification_http` | 本地环回路由准入校验辅助 |
| `[trainer]` | `yoao_plugin_sdk.trainer` | 训练器扩展点 extra（当前无基础包之外的额外运行时依赖） |
| `[format]` | `yoao_plugin_sdk.format_adapter` | 格式适配器扩展点 extra（当前无基础包之外的额外运行时依赖） |

`yoao-plugin-sdk` 不会锁定 PyTorch 或 TorchVision 版本，每个插件的虚拟环境或容器镜像自行管理其机器学习框架与 CUDA 栈。

基础包 `yoao-plugin-sdk`、`[mask]`、`[trainer]`、`[format]` 以及 `@yoao/plugin-sdk` 均可独立使用，不依赖平台契约包；仅 `[inference-runtime]` 和 `[inference]` 需要依赖由 [YOAO](https://github.com/YOAO-Labs/YOAO) 提供的便携契约包 `yoao-sdk[protocol]`。

## 快速上手

### Python SDK

可直接从 PyPI 安装（`pip install yoao-plugin-sdk`），或在本地仓库中以可编辑模式安装并运行核心测试：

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

如需测试掩码工具 extra，安装 `packages/python[mask,dev]` 后运行 `python -m pytest --import-mode=importlib packages/python/tests/mask_utils`。更多模块说明、CLI 子命令及推理 extra 用法请参阅 [`packages/python/README.zh-CN.md`](packages/python/README.zh-CN.md)。

### JavaScript / TypeScript SDK

可直接从 npm 安装（`npm install @yoao/plugin-sdk`），或使用 Node.js `>=20` 直接在本地运行测试与 CLI：

```sh
node --test packages/js/test/sdk.test.mjs
node packages/js/src/cli.mjs validate ./my-trainer-plugin/manifest.json
```

完整导出列表与 CLI 说明请参阅 [`packages/js/README.zh-CN.md`](packages/js/README.zh-CN.md)。

## 相关仓库

| 仓库 | 定位 |
| --- | --- |
| [YOAO](https://github.com/YOAO-Labs/YOAO) | 核心标注平台，负责 `yoao plugins` 安装管理、便携契约源码（`yoao-sdk`）、权限授权、存储与资产治理 |
| [Plugin-SDK](https://github.com/YOAO-Labs/Plugin-SDK) | 本仓库，为自定义插件开发者提供多语言 SDK、CLI 与共享运行时库 |
| [YOAO-Plugins](https://github.com/YOAO-Labs/YOAO-Plugins) | YOAO-Labs 维护的官方插件实现 |
| [YOAO-Docs](https://github.com/YOAO-Labs/YOAO-Docs) | 官方文档站，包含用户指南、插件开发文档、API 参考与部署指南 |

## 发布 SDK

首次运行 `pre-commit install` 启用推送前检查，CI 也会检查 PR 合并结果。已有 `v<版本>` 标签时，修改 `packages/python` 或 npm 分发内容，须将 `packages/python/src/yoao_plugin_sdk/_version.py` 和 `packages/js/package.json` 同步改为未发布版本。并行分支可共用同一未发布版本。只改仓库文档、协议锁或未打包的 JS 测试无需升版。

[跨仓发布](https://yoao-labs.github.io/YOAO-Docs/dev/release#sdk-rollout)先合入已审批的提供方变更，再在 YOAO 的 `dev` 上运行 **SDK rollout**，填写登记编号 `root`，不传 PR 提交号。不要重复推标签。审阅本仓的 `scripts/protocol-requirements.lock` 更新；四仓默认分支均通过正式制品回归后，联测才会结束。

独立验证可在 **Actions → SDK release publish** 选择 `target=dry-run`。`target=pypi-and-npm` 通过 OIDC 发布 Python 和 npm 包；勾选 `publish_github_release` 还会归档包和 `SHA256SUMS`。

## 许可证

本仓库第一方 SDK 源码采用 [MIT License](LICENSE)。第三方依赖与插件模型资产保留各自原有的许可证与条款。
