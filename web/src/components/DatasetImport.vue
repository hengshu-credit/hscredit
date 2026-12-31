<script setup>
import {computed, h, reactive, ref, shallowRef, watch} from 'vue'
import {ElDialog} from 'element-plus'
import {Upload} from '@element-plus/icons-vue'
import FilePickerButton from './FilePickerButton.vue'
import GraphDatasetImport from './GraphDatasetImport.vue'
import CodeEditor from './CodeEditor.vue'
import {api} from '../api'
import {databases,noSqlGroups,sqlEngines,useDatabaseImport} from '../database-import'
import {rememberForm,writeDraft} from '../form-drafts'

const open = defineModel({type:Boolean})
const InlineImport=(_, {slots})=>h('section',{class:'embedded-import'},[slots.default?.(),slots.footer?.()])
const props=defineProps({embedded:Boolean,lockedSource:String,draftKey:{type:String,default:'dataset-import'},preset:Object,dictionary:Boolean})
const emit = defineEmits(['imported','preview'])
const source = ref(props.lockedSource||'file'), name = ref(''), file = ref(null), fileInput = ref(null)
const encoding = ref('utf-8-sig'), sheet = ref(''), importing = ref(false), testing = ref(false), error = ref('')
const busy = computed(() => importing.value || testing.value)
const {engine,config,mode,noSql,query,connection,databaseValid,validation,recipe,settings,restore} = useDatabaseImport()
const hive = computed(() => ['hive','impala'].includes(engine.value))
const queryLabel = computed(() => noSql.value ? config.value.format+' 查询' : '查询 SQL')
const example = computed(() => {
  if (noSql.value) return (props.dictionary && config.value.dictionary) || config.value.example
  return props.dictionary?'SELECT field_name, cn_name, description, unit FROM field_dictionary':'SELECT customer_id, score FROM risk_scores'
})
const addressLabel = computed(() => ({oracle:'连接串（DSN）', maxcompute:'服务地址（Endpoint）'}[engine.value] || '主机地址'))
const addressHint = computed(() => ({oracle:'host:1521/service_name', maxcompute:'https://…/api'}[engine.value] || '主机名或 IP'))
const useTunnel = ref(false), keyFile = shallowRef(null), testMessage = ref('')
const emptyTunnel = () => ({host:'', port:22, username:'', auth:'password', password:'', passphrase:'', host_fingerprint:''})
const tunnel = reactive(emptyTunnel())
const needsKey = computed(() => tunnel.auth !== 'password')
const needsPassword = computed(() => tunnel.auth !== 'key')
const canConnect = computed(() => connection.address.trim() && databaseValid.value && (!config.value.port || connection.port) &&
  !(noSql.value && useTunnel.value && connection.secure) &&
  (!useTunnel.value || (tunnel.host.trim() && tunnel.port && tunnel.username.trim() && (!needsKey.value || keyFile.value) && (!needsPassword.value || tunnel.password))))
const trusted = ref(false), pickle = ref(false)
watch(file, selected => {
  trusted.value = false
  if (!props.lockedSource && !props.dictionary && selected) pickle.value = /\.(pkl|pickle|dill|joblib|cloudpickle|bin)(\.(gz|gzip|bz2|xz|lz4|zst|zstd))?$/i.test(selected.name)
})
watch([open,source,pickle], () => {trusted.value=false})
const canSubmit = computed(() => source.value === 'file' ? !!file.value && (!pickle.value || trusted.value) : !!(canConnect.value && (props.dictionary||name.value.trim()) && query.value.trim() && !validation.value))
defineExpose({canSubmit,busy,importing,submit})

function resetTunnel(){
  Object.assign(tunnel, emptyTunnel())
  keyFile.value = null
}
watch(engine, () => {useTunnel.value=false}, {flush:'sync'})
watch(useTunnel, enabled => { if (!enabled) resetTunnel() }, {flush:'sync'})
watch(() => tunnel.auth, () => {
  if (!needsPassword.value) tunnel.password = ''
  if (!needsKey.value) { keyFile.value = null; tunnel.passphrase = '' }
})
watch([engine, connection, useTunnel, tunnel, keyFile, source], () => {
  testMessage.value = error.value = ''
})
watch(query, () => {error.value=''})
async function connectionBody(){
  const body = {db_type:engine.value, ...settings(), username:connection.username, password:connection.password}
  if (useTunnel.value) {
    body.tunnel = {host:tunnel.host.trim(), port:tunnel.port, username:tunnel.username.trim(), auth:tunnel.auth, host_fingerprint:tunnel.host_fingerprint.trim()}
    if (needsPassword.value) body.tunnel.password = tunnel.password
    if (needsKey.value) {
      body.tunnel.private_key = await keyFile.value.text()
      body.tunnel.passphrase = tunnel.passphrase
    }
  }
  return body
}
async function testConnection(){
  if (busy.value || !canConnect.value) return
  testing.value = true
  testMessage.value = error.value = ''
  try {
    const result = await api('/datasets/database/test', {method:'POST', body:JSON.stringify(await connectionBody())})
    testMessage.value = result.message
  } catch (e) {
    error.value = e.message
  } finally {
    testing.value = false
  }
}

watch(() => connection.secure, secure => {
  if (engine.value === 'clickhouse' && [8123,8443].includes(connection.port)) connection.port = secure ? 8443 : 8123
})
const safeSettings=() => ({
  source:source.value,name:name.value,sheet:sheet.value,encoding:encoding.value,...recipe.value,
  connection:settings(),
  useTunnel:useTunnel.value,tunnel:{host:tunnel.host,port:tunnel.port,auth:tunnel.auth,host_fingerprint:tunnel.host_fingerprint},
})
if(props.preset?.db_type) restore(props.preset)
if(!props.dictionary)rememberForm(props.draftKey, safeSettings, saved => {
  source.value=props.lockedSource||saved.source;name.value=saved.name;sheet.value=saved.sheet;encoding.value=saved.encoding
  restore(saved)
  useTunnel.value=saved.useTunnel
  Object.assign(tunnel,saved.tunnel)
})
watch(open, visible => {
  if (!visible) {
    connection.password = tunnel.password = tunnel.passphrase = ''
    keyFile.value = null
    testMessage.value = error.value = ''
  }
})
async function submit() {
  if (busy.value || !canSubmit.value) return
  importing.value = true
  error.value = testMessage.value = ''
  try {
    let dataset
    if (source.value === 'file') {
      const body = new FormData()
      body.append('file',file.value)
      body.append('name',name.value)
      if(pickle.value){
        body.append('trusted',String(trusted.value))
        dataset = await api('/flow/sources/pickle',{method:'POST',body})
      }else{
        body.append('encoding',encoding.value)
        body.append('sheet',sheet.value)
        dataset = await api('/datasets',{method:'POST',body})
      }
    } else {
      const body = {...await connectionBody(), ...recipe.value}
      if(props.dictionary){
        const result=await api('/datasets/dictionary/database',{method:'POST',body:JSON.stringify(body)})
        emit('preview',result)
        return
      }
      dataset = await api('/datasets/database',{method:'POST',body:JSON.stringify({...body,name:name.value.trim()})})
    }
    const acquisition=source.value==='database'?recipe.value:{filename:file.value.name,encoding:encoding.value,sheet:sheet.value}
    file.value = null
    if(props.lockedSource)writeDraft('flow-import/'+dataset.id,safeSettings())
    if(props.embedded){
      connection.password = tunnel.password = tunnel.passphrase = ''
      keyFile.value = null
    }else open.value = false
    emit('imported',dataset,acquisition)
  } catch (e) {
    error.value = e.message
  } finally {
    importing.value = false
  }
}
</script>

<template>
  <component :is="embedded?InlineImport:ElDialog" :class="embedded?'':'workspace-dialog'" v-model="open" :title="lockedSource==='database'?'数据库直连取数':lockedSource==='file'?'pandas 读取文件':'导入数据集'" width="min(640px, 94vw)" destroy-on-close
    :close-on-click-modal="!busy" :close-on-press-escape="!busy" :show-close="!busy">
    <el-tabs v-if="!lockedSource" v-model="source">
      <el-tab-pane label="本地文件" name="file" :disabled="busy"/>
      <el-tab-pane label="数据库查询" name="database" :disabled="busy"/>
      <el-tab-pane label="图数据集" name="graph" :disabled="busy"/>
    </el-tabs>
    <GraphDatasetImport v-if="source==='graph'" @imported="d=>{open=false;emit('imported',d,{})}"/>
    <el-form v-else label-position="top" :disabled="busy" @submit.prevent="submit">
      <template v-if="source === 'file'">
        <div class="upload-zone" role="button" tabindex="0" @keydown.enter.prevent="!busy && fileInput.click()"
          @keydown.space.prevent="!busy && fileInput.click()" @click="!busy && fileInput.click()"
          @dragover.prevent @drop.prevent="!busy && (file=$event.dataTransfer.files[0])">
          <el-icon><Upload/></el-icon><strong>{{file?.name || '点击选择或拖入文件'}}</strong>
          <span>支持 CSV、XLSX、Parquet{{!lockedSource && !dictionary?'、Pickle 二进制文件':''}}</span>
          <input ref="fileInput" type="file" :accept="lockedSource||dictionary?'.csv,.xlsx,.parquet':undefined" hidden @click.stop @change="file=$event.target.files[0]"/>
        </div>
        <el-checkbox v-if="!lockedSource && !dictionary" v-model="pickle">通过 load_pickle 读取二进制内容</el-checkbox>
        <template v-if="pickle">
          <p class="muted">反序列化可能执行代码，仅允许在平台本机导入可信文件。</p>
          <el-checkbox v-model="trusted">我确认此文件来自可信来源</el-checkbox>
        </template>
        <div v-else class="form-grid import-fields">
          <el-form-item label="CSV 文件编码"><el-select v-model="encoding"><el-option label="UTF-8" value="utf-8-sig"/><el-option label="GB18030 / GBK" value="gb18030"/></el-select></el-form-item>
          <el-form-item label="Excel 工作表"><el-input v-model="sheet" placeholder="留空读取第一张表"/></el-form-item>
        </div>
      </template>
      <template v-else>
        <div class="form-grid import-fields">
          <el-form-item label="查询方式">
            <el-radio-group v-model="mode" class="query-mode" aria-label="查询方式">
              <el-radio-button value="sql">SQL</el-radio-button>
              <el-radio-button value="nosql">NoSQL</el-radio-button>
            </el-radio-group>
          </el-form-item>
          <el-form-item label="数据库类型">
            <el-select v-model="engine" :key="mode" aria-label="数据库类型">
              <template v-if="noSql">
                <el-option-group v-for="(types,group) in noSqlGroups" :key="group" :label="group">
                  <el-option v-for="key in types" :key="key" :label="databases[key].label" :value="key"/>
                </el-option-group>
              </template>
              <template v-else>
                <el-option v-for="key in sqlEngines" :key="key" :label="databases[key].label" :value="key"/>
              </template>
            </el-select>
          </el-form-item>
          <el-form-item :label="addressLabel" required><el-input v-model="connection.address" :placeholder="addressHint"/></el-form-item>
          <el-form-item v-if="config.port" label="端口"><el-input-number v-model="connection.port" :min="1" :max="65535" :controls="false"/></el-form-item>
          <el-form-item v-if="!config.hideDatabase" :label="config.databaseLabel||'数据库名'" :required="config.required"
                        :error="engine==='redis'&&!databaseValid?'请输入非负整数':''">
            <el-input v-model="connection.database" :placeholder="config.databaseHint" :inputmode="engine==='redis'?'numeric':undefined"/>
          </el-form-item>
          <el-form-item v-if="engine==='mongodb'" label="认证数据库"><el-input v-model="connection.auth_source" placeholder="留空使用 admin"/></el-form-item>
          <el-form-item :label="engine === 'maxcompute' ? 'AccessKey ID' : '用户名'"><el-input v-model="connection.username" placeholder="查询账号"/></el-form-item>
          <el-form-item :label="engine === 'maxcompute' ? 'AccessKey Secret' : '密码'"><el-input v-model="connection.password" type="password" show-password autocomplete="off"/></el-form-item>
          <el-form-item v-if="hive" label="认证方式"><el-select v-model="connection.auth_mechanism"><el-option v-for="auth in ['PLAIN','LDAP','NOSASL','GSSAPI']" :key="auth" :value="auth"/></el-select></el-form-item>
          <el-form-item v-if="config.port&&engine!=='nebula'" label="TLS 加密连接"><el-switch v-model="connection.secure" :disabled="noSql&&useTunnel"/></el-form-item>
          <el-form-item label="使用 SSH 隧道"><el-switch v-model="useTunnel" :disabled="noSql&&connection.secure"/></el-form-item>
        </div>
        <p v-if="noSql&&engine!=='nebula'&&(useTunnel||connection.secure)" class="muted import-hint">NoSQL 连接的 TLS 和 SSH 隧道不能同时启用。请先关闭当前选项再切换。</p>
        <fieldset v-if="useTunnel" class="ssh-settings">
          <legend>SSH 跳板机</legend>
          <div class="form-grid import-fields">
            <el-form-item label="SSH 主机地址"><el-input v-model="tunnel.host" placeholder="跳板机主机名或 IP"/></el-form-item>
            <el-form-item label="SSH 端口"><el-input-number v-model="tunnel.port" :min="1" :max="65535" :controls="false"/></el-form-item>
            <el-form-item label="SSH 用户名"><el-input v-model="tunnel.username"/></el-form-item>
            <el-form-item label="SSH 认证方式"><el-select v-model="tunnel.auth">
              <el-option label="账号密码" value="password"/><el-option label="公钥" value="key"/><el-option label="账号密码 + 公钥" value="key_password"/>
            </el-select></el-form-item>
            <el-form-item v-if="needsPassword" label="SSH 登录密码"><el-input v-model="tunnel.password" type="password" show-password autocomplete="off"/></el-form-item>
            <el-form-item v-if="needsKey" label="SSH 私钥文件">
              <FilePickerButton v-model="keyFile" label="选择与公钥配对的私钥" :disabled="busy"/>
            </el-form-item>
            <el-form-item v-if="needsKey" label="私钥口令"><el-input v-model="tunnel.passphrase" type="password" show-password autocomplete="off" placeholder="仅加密私钥需要"/></el-form-item>
          </div>
          <el-form-item label="SSH 主机指纹"><el-input v-model="tunnel.host_fingerprint" placeholder="SHA256:…，留空使用平台用户的 known_hosts"/></el-form-item>
        </fieldset>
        <div class="connection-test">
          <el-button :disabled="!canConnect || importing" :loading="testing" @click="testConnection">测试连接</el-button>
          <span v-if="testMessage" role="status">{{testMessage}}</span>
        </div>
        <el-form-item :label="queryLabel" required>
          <template #label>
            {{queryLabel}}
            <el-button v-if="noSql&&!query.trim()" type="primary" link class="fill-example" @click.prevent="query=example">填入示例</el-button>
          </template>
          <CodeEditor :key="engine" v-model="query" :language="!noSql?'sql':config.schema?'json':'plaintext'" :schema="config.schema"
            :sql-dialect="engine" :label="queryLabel" :rows="6" :disabled="busy" :placeholder="example"/>
          <p v-if="validation" class="query-error" role="alert">{{validation}}</p>
          <p v-if="noSql" class="muted query-hint">{{config.hint||'仅支持单条只读查询。使用 RETURN 返回所需字段，图查询结果按表格导入。'}}</p>
        </el-form-item>
        <p v-if="dictionary" class="muted import-hint">请使用只读账号。结果至少包含字段名和中文名称，最多 10,000 行、80 列。预览不会创建数据集。</p>
        <p v-else class="muted import-hint">使用只读账号。查询结果保存为本次分析的数据集快照，账号和密码仅用于此次导入。</p>
      </template>
      <el-form-item v-if="!dictionary" label="数据集名称" :required="source==='database'"><el-input v-model="name" :placeholder="source === 'file' ? '留空使用文件名' : '例如：授信评分样本'" maxlength="150"/></el-form-item>
    </el-form>
    <el-alert v-if="error" type="error" :closable="false" :title="error" show-icon/>
    <template #footer>
      <el-button v-if="!embedded" :disabled="busy" @click="open=false">取消</el-button>
      <el-button v-if="source!=='graph'&&!dictionary" type="primary" :disabled="!canSubmit || testing" :loading="importing" @click="submit">{{importing ? '正在导入' : embedded?'导入数据集':'导入并预览'}}</el-button>
    </template>
    <WindowResizeHandle v-if="!embedded"/>
  </component>
</template>

<style scoped>
.import-fields{grid-template-columns:repeat(2,minmax(0,1fr))}
.import-fields .el-input-number{width:100%}
.query-mode{width:100%;flex-wrap:nowrap}
.query-mode .el-radio-button{flex:1;min-width:0}
.query-mode :deep(.el-radio-button__inner){width:100%;padding-inline:8px}
.fill-example{margin-left:12px}
.query-hint,.query-error{width:100%;margin:6px 0 0;line-height:1.6;font-size:var(--font-caption)}
.query-error{color:var(--el-color-danger)}
.embedded-import .import-fields{grid-template-columns:repeat(auto-fit,minmax(min(140px,100%),1fr))}.import-actions{display:flex;justify-content:flex-end;gap:8px}.import-hint{margin:0 0 16px}
.ssh-settings{min-width:0;margin:0 0 16px;padding:12px 14px 0;border:1px solid var(--el-border-color);border-radius:var(--radius)}
.ssh-settings legend{padding:0 6px;font-weight:600}
.connection-test{display:flex;align-items:center;gap:12px;margin:0 0 16px}
.connection-test span{color:var(--el-color-success)}
@media(max-width:520px){.import-fields{grid-template-columns:1fr}}
</style>
