<script setup>
import {ref} from 'vue'
import {api} from '../api'

const props=defineProps({service:{type:Object,required:true},mode:{type:String,required:true}})
const emit=defineEmits(['close','saved','issued'])
const editing=props.mode==='settings'
const username=ref(props.service.username)
const password=ref(!editing && props.service.default_credentials?'hscreditlab':'')
const error=ref(''), busy=ref(false)
async function submit(){
  if(busy.value || !username.value.trim() || !password.value)return
  error.value='';busy.value=true
  const body=JSON.stringify({username:username.value.trim(),password:password.value})
  try{
    if(editing){
      const service=await api('/services/'+props.service.id+'/credentials',{method:'PUT',body})
      emit('saved',service)
    }else{
      const response=await fetch('/services/'+props.service.id+'/token',{method:'POST',headers:{'Content-Type':'application/json'},body})
      const result=await response.json()
      if(!response.ok)throw new Error(result.detail||result.message)
      emit('issued',result.data)
    }
    password.value=''
    emit('close')
  }catch(e){error.value=e.message}
  finally{busy.value=false}
}
</script>
<template>
  <el-dialog :model-value="true" :title="editing?'设置服务账密':'获取服务令牌'" width="min(440px,95vw)" append-to-body
    :close-on-click-modal="false" :show-close="!busy" :close-on-press-escape="!busy" @close="emit('close')">
    <el-form label-position="top" @submit.prevent="submit">
      <p class="muted">{{service.name}} · {{service.credentials_required?'待设置独立账密':service.default_credentials?'使用本机默认账密':'使用独立账密'}}</p>
      <el-form-item label="服务账号"><el-input v-model="username" aria-label="服务账号" autocomplete="off" maxlength="100"/></el-form-item>
      <el-form-item :label="editing?'新服务密码':'服务密码'"><el-input v-model="password" :aria-label="editing?'新服务密码':'服务密码'" type="password" show-password :autocomplete="editing?'new-password':'current-password'" maxlength="256"/></el-form-item>
      <p class="muted">{{editing?'保存后，该服务已签发的令牌会立即失效。':'签发后 30 分钟开始换新，旧令牌可继续使用 3 分钟。'}}</p>
      <el-alert v-if="error" :title="error" type="error" :closable="false"/>
      <div class="submit-bar"><el-button :disabled="busy" @click="emit('close')">取消</el-button>
        <el-button type="primary" native-type="submit" :loading="busy" :disabled="!username.trim()||!password">{{editing?'保存账密':'获取令牌'}}</el-button></div>
    </el-form>
  </el-dialog>
</template>
