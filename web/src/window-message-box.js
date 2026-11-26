import {h} from 'vue'
import {ElMessageBox} from 'element-plus'
import WindowResizeHandle from './components/WindowResizeHandle.vue'

const messageContent = text => () => [text, h(WindowResizeHandle)]
export const windowMessageBox = {
  confirm(text, title, options) { return ElMessageBox.confirm(messageContent(text), title, options) },
  prompt(text, title, options) { return ElMessageBox.prompt(messageContent(text), title, options) },
}
