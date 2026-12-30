import test from 'node:test'
import assert from 'node:assert/strict'
import {isAbsolute,relative,resolve,sep} from 'node:path'
import {resolveConfig} from 'vite'
import config from '../vite.config.js'

test('共享 node_modules 的工作目录各自缓存 Monaco 依赖块',async()=>{
  for(const root of [resolve('.'),resolve('preview/web')]){
    const {cacheDir}=await resolveConfig({...config,root,configFile:false,logLevel:'silent'},'serve')
    const path=relative(root,cacheDir)
    assert.ok(path&&!isAbsolute(path))
    assert.ok(!['..','node_modules'].includes(path.split(sep)[0]),path)
  }
})
