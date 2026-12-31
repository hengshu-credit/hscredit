# HSCredit Theme

适用于 JupyterLab 3.6 和 4.x 的预构建主题，包含 **HSCredit Light** 和 **HSCredit Dark**。独立安装只依赖 JupyterLab，无需启动风控平台或构建前端。

## 从 GitHub 安装

在运行 JupyterLab 的 Python 环境执行以下命令。需要 Git，安装时使用仓库的 `main` 分支。

```bash
python -m pip install "hscredit-theme @ git+https://github.com/hengshu-credit/hscredit.git@main#subdirectory=hscredit/resources/jupyter/labextensions/hscredit-theme"
```

主题不使用仓库的 LFS 数据集。若已安装 Git LFS，可在运行上面的命令前，在当前终端临时设置 `GIT_LFS_SKIP_SMUDGE=1`。PowerShell 使用 `$env:GIT_LFS_SKIP_SMUDGE='1'`，Bash 使用 `export GIT_LFS_SKIP_SMUDGE=1`。

重启 JupyterLab，进入 **设置 → 主题** 选择 **HSCredit Light** 或 **HSCredit Dark**。已选的主题会由 JupyterLab 记住。首次安装不会切换你原来的主题。运行 `jupyter labextension list` 可检查扩展是否已启用。

## 使用与卸载

独立主题使用内置的蓝色配色，代码区使用阿里妈妈方圆体，终端使用 Maple Mono。独立安装不需要平台账号，也不包含平台数据集或代码片段。HSCredit Web 已内置主题，使用平台的主题配置。

DataFrame 等 HTML 表格支持表内滚动和固定表头。拖动表头右边缘可调列宽，拖动底部双线手柄可调高度。按 **Esc** 取消拖动，双击手柄恢复默认尺寸。尺寸调整仅作用于当前视图，不会改写笔记本。

卸载前切回 JupyterLab 自带主题，然后在同一环境运行 `python -m pip uninstall hscredit-theme`，重启 JupyterLab。

主题代码、阿里妈妈方圆体和 Maple Mono 的许可分别见 [MIT](static/HSCredit-MIT.txt)、[阿里妈妈方圆体使用声明](static/AlimamaFangYuanTiVF-LICENSE.txt) 和 [SIL OFL 1.1](static/MapleMono-OFL.txt)。
