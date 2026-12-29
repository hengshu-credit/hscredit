// 原生文件预览默认允许绝对路径读取。校验 DSH 解析后的真实目标，阻止链接跳出服务文件夹。
import {createRequire} from 'node:module'
import {pathToFileURL} from 'node:url'
import {inWorkspace} from './workspace.mjs'

const runtime = createRequire(process.argv[1])
const {SandboxedFileSystem} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-fs-sandbox')))
const {FsError} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-fs')))

export default class CreditFiles extends SandboxedFileSystem {
  async resolve(path, options) {
    const target = await super.resolve(path, options)
    if (!inWorkspace(this.processPath(target))) {
      // 原生预设会逐级探测祖先目录的 .git。工作区外的路径在本文件系统中一律不可见，
      // 不能返回文件句柄，也不能让目录探测的权限异常中断整轮对话。
      throw new FsError('工作区内未找到该文件', 'FS_NOT_FOUND')
    }
    return target
  }
}
