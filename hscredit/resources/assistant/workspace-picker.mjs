// 平台的文件选择器接管原生入口。直接调用 DSH 选择接口时按取消处理，不弹出系统文件对话框。
import {createRequire} from 'node:module'
import {pathToFileURL} from 'node:url'

const runtime = createRequire(process.argv[1])
const {DirectoryPicker} = await import(pathToFileURL(runtime.resolve('@deepseek-ai/dsh-host-directory-picker')))
const capability = Object.freeze({
  kind: 'native',
  async pick(signal) {
    signal?.throwIfAborted()
    return null
  },
})

export default class CreditDirectoryPicker extends DirectoryPicker {
  capability() {
    return capability
  }
}
