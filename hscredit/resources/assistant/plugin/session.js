// 由 Node --import 在 DSH 初始化前载入。仅当前 Host 进程的插件能读取这份会话配置。
const raw = process.env.HSCREDIT_MCP_SESSION
delete process.env.HSCREDIT_MCP_SESSION
export const session = raw ? JSON.parse(raw) : null
