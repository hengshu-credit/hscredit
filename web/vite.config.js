import {defineConfig} from 'vite'
import vue from '@vitejs/plugin-vue'
import {readFileSync} from 'node:fs'

// 只把官方色卡中的实色编入网页，不将整张 SVG 打包到浏览器。
const card=readFileSync(new URL('../docs/assets/brand/hscredit-color-card.svg',import.meta.url),'utf8')
export const swatches=[...new Set(Array.from(card.matchAll(/data-swatch="(#[\da-f]{6})"/gi),m=>m[1]))]
if(!swatches.length)throw new Error('未找到 hscredit 品牌色卡中的色块')

// 保留浏览器访问的 Host，使后端能按原始 Origin 检查同源请求。
const backend = {target:'http://127.0.0.1:8765', changeOrigin:false}
export default defineConfig({
  plugins:[vue()],
  // 多个工作目录可以共用 node_modules，但不能相互覆盖 Vite 的依赖预构建。
  // 混用不同版本的依赖块会让 Monaco 在同一页面重复注册扩展。
  cacheDir:'.cache/vite',
  define:{__HSCREDIT_SWATCHES__:JSON.stringify(swatches)},
  build:{outDir:'../hscredit/resources/platform', emptyOutDir:true, chunkSizeWarningLimit:1600, rollupOptions:{output:{
    // 工作台与 DSH 插件共用文档站的品牌文件，插件安装时从发布资源读取。
    assetFileNames:asset=>asset.names.includes('hengshucredit_logo.svg')?'assets/hscredit-logo.svg':'assets/[name]-[hash][extname]',
    manualChunks:{charts:['echarts'], ui:['element-plus','@element-plus/icons-vue']},
  }}},
  server:{proxy:{'/api':backend,'/services':backend,'/share/':backend,'/jupyter/':{...backend,ws:true}}},
})
