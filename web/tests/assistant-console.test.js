import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync, realpathSync, mkdirSync, writeFileSync, readFileSync, rmSync, symlinkSync, linkSync, existsSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {spawnSync} from 'node:child_process'
import {createConsole, consoleArgv} from '../../hscredit/resources/assistant/workspace-console.mjs'

function fixture(t) {
  const parent = realpathSync.native(mkdtempSync(join(tmpdir(), 'hscredit-console-')))
  t.after(() => rmSync(parent, {recursive:true, force:true, maxRetries:3}))
  const root = join(parent,'hscredit-ai-workspace')
  const sub = join(root,'分析 结果')
  mkdirSync(sub,{recursive:true})
  writeFileSync(join(sub,'中文.txt'),'第一行\n第二行')
  const outside = join(parent,'外部.txt')
  writeFileSync(outside,'区外信息不可见')
  return {root,sub,parent,outside}
}

test('交互终端只显示工作区路径，支持中英文文件和系统常用别名',t=>{
  const {root,sub,parent}=fixture(t)
  const terminal=createConsole(root,root,true)
  assert.equal(terminal.run('pwd'),'hscredit-ai-workspace')
  assert.match(terminal.run('ls -la'),/分析 结果/)
  terminal.run('cd "分析 结果"')
  assert.equal(terminal.run('Get-Location'),'hscredit-ai-workspace/分析 结果')
  assert.equal(terminal.run('Get-Content -Encoding UTF8 -LiteralPath "中文.txt"'),'第一行\n第二行')
  assert.equal(terminal.run('type 中文.txt'),'第一行\n第二行')
  terminal.run('cd ..')
  assert.equal(terminal.run('pwd'),'hscredit-ai-workspace')
  assert.throws(()=>terminal.run('cd ..'),/工作区/)
  assert.equal(terminal.run('pwd'),'hscredit-ai-workspace')
  terminal.run('cd "'+sub+'"')
  terminal.run('cd ~')
  assert.ok(!terminal.run('pwd').includes(parent))
})

test('拒绝跳出根目录、空壳命令及外部程序，不读取或改动边界外文件',t=>{
  const {root,outside,parent}=fixture(t)
  symlinkSync(parent,join(root,'链接'),process.platform==='win32'?'junction':'dir')
  linkSync(outside,join(root,'硬链接.txt'))
  for(const write of [false,true]){
    const terminal=createConsole(root,root,write)
    assert.doesNotMatch(terminal.run('dir'),/链接|外部/)
    for(const command of ['cd ..','cd /','cat ../外部.txt','type "'+outside+'"','cat 链接/外部.txt',
      'cat 硬链接.txt','cd 链接','ls | cat ../外部.txt','cd .. && pwd','pwd; ls','cat $HOME/x',
      'python -V','node --version','cmd','bash','pwsh','echo 测试 > ../新建.txt','mkdir ../新建',
      'mv 硬链接.txt ./危险.txt','ls\npwd','cat C:\\Windows\\win.ini','cd \\\\server\\share']){
      assert.throws(()=>terminal.run(command),e=>!e.message.includes(parent)&&!e.message.includes('区外信息'),command)
    }
    assert.equal(terminal.run('pwd'),'hscredit-ai-workspace')
  }
  assert.equal(readFileSync(outside,'utf8'),'区外信息不可见')
  assert.ok(!existsSync(join(parent,'新建.txt')))
  assert.ok(!existsSync(join(parent,'新建')))
})

test('写操作只能在工作区落地，受限的只读命令保持只读',t=>{
  const {root}=fixture(t)
  const terminal=createConsole(root,root,true)
  terminal.run('mkdir 临时')
  terminal.run('cd 临时')
  terminal.run('echo "输出 文本" > 本地.txt')
  assert.equal(terminal.run('cat 本地.txt').trim(),'输出 文本')
  terminal.run('cp 本地.txt 副本.txt')
  terminal.run('mv 副本.txt 备份.txt')
  const read=createConsole(root,join(root,'临时'),false)
  for(const command of ['rm 本地.txt','mkdir 其他','echo abc > 本地.txt','touch 新建','mv 本地.txt 另一份.txt']) {
    assert.throws(()=>read.run(command),/只读/)
  }
  assert.equal(read.run('cat 备份.txt').trim(),'输出 文本')
  terminal.run('rm 备份.txt')
  assert.ok(!existsSync(join(root,'临时','备份.txt')))
})

test('后台命令按单个参数交给受限解释器，旧会话的外部工作目录直接拒绝',t=>{
  const {root,parent,sub}=fixture(t)
  function execute(line,cwd=sub) {
    const [node,...args]=consoleArgv(root,cwd,false,line)
    return spawnSync(node,args,{cwd,encoding:'utf8',windowsHide:true,timeout:12000})
  }
  const ok=execute('cat 中文.txt')
  assert.equal(ok.status,0,ok.stderr)
  assert.match(ok.stdout,/第一行/)
  const refused=execute('cat ../../外部.txt')
  assert.notEqual(refused.status,0)
  assert.match(refused.stderr,/工作区/)
  assert.doesNotMatch(refused.stdout+refused.stderr,/区外信息不可见/)
  assert.throws(()=>execute('pwd',parent),/工作区/)
})
