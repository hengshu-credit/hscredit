// 独立安装时向原生主题菜单登记两个选项，保留用户已有的默认主题。
export function registerThemes(manager, root, base, apply) {
  for (const mode of ['light', 'dark']) {
    const name = mode === 'light' ? 'HSCredit Light' : 'HSCredit Dark'
    let lifetime
    manager.register({
      name, displayName:name, isLight:mode === 'light', themeScrollbars:false,
      async load() {
        // 使用 Lab 自己提供的编辑器语法色和图标资源，适配不同版本。
        await Promise.all([
          manager.loadCSS('@jupyterlab/theme-' + mode + '-extension/index.css'),
          manager.loadCSS(new URL('standalone.css', base).href),
        ])
        root.dataset.hscredit = mode
        lifetime = new AbortController()
        apply(lifetime.signal)
      },
      async unload() {
        lifetime?.abort()
        if (root.dataset.hscredit === mode) delete root.dataset.hscredit
      },
    })
  }
}
