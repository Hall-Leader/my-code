# my-code

这个仓库收录两个独立项目。源码按目录存放，可运行成品在 [Releases](../../releases) 下载。下载后可用 `SHA256SUMS.txt` 核对文件完整性。

| 项目 | 源码 | 免服务单文件 | 其他运行方式 |
| --- | --- | --- | --- |
| 轴承故障诊断与寿命预测 | [`bearing-fault-system/`](bearing-fault-system/) | `bearing-fault-offline.html` | `bearing-fault-windows-desktop.zip`（Windows 桌面版）、`bearing-fault-html-server.zip`（网页服务版） |
| 故障树分析 | [`fault-tree-web/`](fault-tree-web/) | `fault-tree-offline.html` | `fault-tree-html-server.zip`、`fault-tree-web-offline-deploy.zip`、`fault-tree-web-server-deploy.zip`（网页服务版） |

`both-offline-html.zip` 收录两份单文件网页。解压后可在 Windows 或 Linux 上用支持 WebAssembly 的浏览器直接打开。轴承网页可多选、按文件夹导入或拖入数据，查看时域波形、频谱和包络谱，并批量诊断。

Windows 桌面包须整包解压，再运行 `BearingFaultDiagnosis/BearingFaultDiagnosis.exe`。`_internal` 文件夹是该程序的运行依赖。故障树网页服务的启动方法见[故障树部署说明](fault-tree-web/README_DEPLOY.md)。两份旧故障树部署包内容相同，保留了各自的原文件名。

## 修改界面并重建离线 HTML

- 轴承界面位于 [`bearing-fault-system/offline/`](bearing-fault-system/offline/) 下的 `bearing-ui.html`、`bearing-ui.css` 和 `bearing-ui.js`。
- 故障树界面沿用 [`fault-tree-web/templates/index.html`](fault-tree-web/templates/index.html)、[`fault-tree-web/static/style.css`](fault-tree-web/static/style.css) 和 [`fault-tree-web/static/app.js`](fault-tree-web/static/app.js)。
- 各项目的 `offline/` 目录包含浏览器本地计算入口。`offline-build/` 包含共用的调用桥、构建脚本和固定版本的运行依赖，包括 Pyodide 0.27.7（在浏览器里运行 Python）和 ONNX Runtime Web 1.22.0（在浏览器里调用模型）。故障树本地识图使用已随源码收录的 RapidOCR 1.2.3 运行文件。

在仓库根目录用 Python 3.10 或以上运行以下命令。构建会读取仓库内的运行依赖，输出到 `offline-output/`。

```text
python offline-build/build.py
```

Windows 与 Linux 可分别按本机情况将 `python` 改为 `py -3` 或 `python3`。只构建一个项目时在命令末尾加 `bearing` 或 `fault`。

轴承训练数据的原始文件不在源目录，数据说明见[轴承模型复现指南](bearing-fault-system/docs/reproducibility.md)，汇总实验结果见 [`bearing-fault-system/results/`](bearing-fault-system/results/)。项目目录收录现有模型权重、配置、测试和样例。编辑器缓存、临时验证环境和故障树整改前的重复备份留在本机。

## 许可

除 `fault-tree-web/` 按 Apache-2.0 许可发布（对应公开仓库 [Hall-Leader/fta-web-reproducibility](https://github.com/Hall-Leader/fta-web-reproducibility)）外，本仓库其余内容采用 [MIT License](LICENSE)。
