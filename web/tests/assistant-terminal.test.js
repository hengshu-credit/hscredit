import assert from 'node:assert/strict'
import {chmodSync, mkdtempSync, mkdirSync, rmSync, statSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import test from 'node:test'
import {terminalConfig, terminalEnvironment, prepareMacPty, windowsShellArgv, bindPtyIdentity} from '../../hscredit/resources/assistant/terminal.mjs'

const available = (...paths) => path => paths.includes(path)

test('Windows 优先 PowerShell 7，过滤 WSL、相对路径和不存在的默认程序，可退回系统 PowerShell 和 CMD', () => {
  const root = 'C:\\Windows', path = 'D:\\PowerShell 7'
  const pwsh = path + '\\pwsh.exe', legacy = root + '\\System32\\WindowsPowerShell\\v1.0\\powershell.exe'
  const cmd = root + '\\System32\\cmd.exe'
  const env = {SystemRoot: root, ComSpec:'X:\\bad.exe', PATH: '.;;' + path + ';C:\\Windows\\System32'}
  const pick = (...installed) => terminalConfig('win32', env, available(...installed, 'pwsh.exe', root + '\\System32\\bash.exe'))
  assert.deepEqual(pick(cmd,legacy,pwsh), {shell:{path:pwsh,name:'pwsh.exe',args:['-NoLogo']},shellCandidates:[legacy,cmd]})
  assert.equal(pick(cmd,legacy).shell.path,legacy)
  assert.deepEqual(pick(cmd).shell,{path:cmd,name:'cmd.exe',args:[]})
  assert.equal(pick(),undefined)
})

test('macOS 选择 zsh，Linux 选择 bash，默认程序未安装时退回可执行的 sh', () => {
  const env={PATH:'.:/usr/bin:/bin',SHELL:'/bin/missing'}
  const installed=available('/bin/zsh','/bin/bash','/bin/sh','/usr/bin/bash','/usr/bin/fish')
  assert.equal(terminalConfig('darwin',env,installed).shell.path,'/bin/zsh')
  const linux=terminalConfig('linux',env,installed)
  assert.equal(linux.shell.name,'bash')
  assert.deepEqual(linux.shell.args,['-i'])
  assert.ok(linux.shellCandidates.includes('/usr/bin/fish'))
  assert.equal(terminalConfig('linux',{...env,SHELL:'/bin/sh'},installed).shell.path,'/bin/sh')
  assert.equal(terminalConfig('linux',env,available('/bin/sh')).shell.path,'/bin/sh')
  assert.equal(terminalConfig('darwin',env,available('/bin/bash')).shell.path,'/bin/bash')
})

test('助手的子进程使用 UTF-8，保留有效的用户语言，不修改父进程环境', () => {
  const env={LC_ALL:'C', LANG:'zh_CN.UTF-8'}
  assert.equal(terminalEnvironment('linux',env).LC_ALL,'C.UTF-8')
  assert.equal(env.LC_ALL,'C')
  assert.equal(terminalEnvironment('linux',{}).LANG,'C.UTF-8')
  assert.equal(terminalEnvironment('linux',{LANG:'zh_CN.utf8'}).LANG,'zh_CN.utf8')
  assert.equal(terminalEnvironment('darwin',{LANG:'C'}).LANG,'en_US.UTF-8')
  assert.equal(terminalEnvironment('win32',{}).PYTHONIOENCODING,'utf-8')
})

test('交互式终端按 shell 初始化编码，不改写用户脚本或被沙箱包裹的命令',()=>{
  assert.deepEqual(windowsShellArgv(['cmd.exe']),['cmd.exe','/d','/k','chcp 65001>nul'])
  for(const shell of ['pwsh.exe','C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe']){
    const argv=windowsShellArgv([shell,'-NoLogo'])
    assert.ok(argv.includes('-NoExit'))
    assert.match(argv.at(-1),/OutputEncoding/)
  }
  for(const argv of [['node.exe','sandbox.js','pwsh.exe'],['pwsh.exe','-Command','原始命令']]){
    assert.equal(windowsShellArgv(argv),argv)
  }
})

test('ConPTY 就绪后按真实的进程号和启动时间登记终端，已退出的句柄不再接管',async()=>{
  const root={pid:528,started:'当前'}
  const terminal={pid:0}
  const handle={pid:0,running:true,terminal,inspector:{snapshot:()=>({tree:pid=>pid===528?[root]:[]})}}
  setTimeout(()=>{terminal.pid=528},15)
  await bindPtyIdentity(handle)
  assert.equal(handle.pid,528)
  assert.equal(handle.rootIdentity,root)
  const exited={...handle,pid:0,running:false}
  await bindPtyIdentity(exited)
  assert.equal(exited.pid,0)
})

test('macOS 只恢复当前架构的 node-pty 辅助文件执行位', {skip:process.platform==='win32'},()=>{
  const root=mkdtempSync(join(tmpdir(),'hscredit-pty-'))
  try{
    for(const arch of ['arm64','x64']){
      const dir=join(root,'prebuilds','darwin-'+arch)
      mkdirSync(dir,{recursive:true})
      writeFileSync(join(dir,'spawn-helper'),'')
      chmodSync(join(dir,'spawn-helper'),0o644)
    }
    prepareMacPty(root,'arm64')
    assert.equal(statSync(join(root,'prebuilds/darwin-arm64/spawn-helper')).mode&0o777,0o755)
    assert.equal(statSync(join(root,'prebuilds/darwin-x64/spawn-helper')).mode&0o777,0o644)
  } finally {rmSync(root,{recursive:true,force:true})}
})
