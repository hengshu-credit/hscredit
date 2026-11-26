<script setup>
import {ref} from 'vue'
import {FolderOpened} from '@element-plus/icons-vue'

defineProps({label:{type:String,required:true}, accept:String, disabled:Boolean})
const file=defineModel({type:File,default:null})
const input=ref(null)
function choose(event){
  const selected=event.target.files[0]
  if(selected)file.value=selected
  event.target.value=''
}
</script>

<template>
  <div class="file-picker-button">
    <el-button native-type="button" :icon="FolderOpened" :disabled="disabled" @click="input.click()">{{label}}</el-button>
    <input ref="input" type="file" hidden :accept="accept" :aria-label="label" :disabled="disabled" @change="choose"/>
    <span v-if="file" class="muted" role="status">{{file.name}}</span>
  </div>
</template>

<style scoped>
.file-picker-button{display:flex;align-items:center;flex-wrap:wrap;gap:6px 10px;max-width:100%}
.file-picker-button span{min-width:0;overflow-wrap:anywhere}
</style>
