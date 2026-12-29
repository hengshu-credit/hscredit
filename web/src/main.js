import {createApp,defineAsyncComponent} from 'vue'
import ElementPlus from 'element-plus'
import zhCn from 'element-plus/es/locale/lang/zh-cn'
import 'element-plus/dist/index.css'
import 'element-plus/theme-chalk/dark/css-vars.css'
import WindowResizeHandle from './components/WindowResizeHandle.vue'
import './style.css'
import './layout.css'
import './theme.css'
import './windows.css'
import './assistant-picker.css'
// 共用平台入口。访客只挂载工作台的分享视图，不初始化私人数据、任务轮询或 Harness。
const shared=location.hash.startsWith('#share/')
window.addEventListener('hashchange',event=>{
  if(shared||location.hash.startsWith('#share/')){
    event.stopImmediatePropagation()
    location.reload()
  }
})
const App=defineAsyncComponent(shared?()=>import('./components/SharedConversation.vue'):()=>import('./App.vue'))
createApp(App).use(ElementPlus,{locale:zhCn}).component('WindowResizeHandle',WindowResizeHandle).mount('#app')
if (import.meta.env.DEV&&!shared) import('./dev-reload.js')
