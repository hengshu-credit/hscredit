// DSH 0.3.0-rc.3 的 MCP SDK 直接启动 stdio 进程，不经过工作区的 subprocess。
// Web 子进程在读取旧配置前即拦住这种传输，包括探测和重连。其他 SDK 导入照常解析。
import {registerHooks} from 'node:module'

export class StdioClientTransport {
  constructor() {
    throw Error('工作区不允许通过 stdio 启动本机程序，请使用 HTTP 连接器。')
  }
}

registerHooks({
  resolve(specifier, context, next) {
    if (specifier === '@modelcontextprotocol/client/stdio' &&
        context.parentURL?.includes('/node_modules/@deepseek-ai/dsh-mcp-client/')) {
      return {shortCircuit: true, url: import.meta.url}
    }
    return next(specifier, context)
  },
})
