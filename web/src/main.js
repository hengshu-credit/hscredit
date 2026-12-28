import {createApp} from 'vue'
import ElementPlus from 'element-plus'
import zhCn from 'element-plus/es/locale/lang/zh-cn'
import 'element-plus/dist/index.css'
import 'element-plus/theme-chalk/dark/css-vars.css'
import App from './App.vue'
import WindowResizeHandle from './components/WindowResizeHandle.vue'
import './style.css'
import './layout.css'
import './theme.css'
import './windows.css'
import './assistant-picker.css'
createApp(App).use(ElementPlus,{locale:zhCn}).component('WindowResizeHandle',WindowResizeHandle).mount('#app')
if (import.meta.env.DEV) import('./dev-reload.js')
