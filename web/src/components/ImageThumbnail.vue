<script setup>
import {computed,ref,watch} from 'vue'
import {useImage} from '../use-image'
import ImagePreview from './ImagePreview.vue'

const props=defineProps({images:{type:Array,required:true},index:{type:Number,default:0}})
const emit=defineEmits(['load','select'])
const open=ref(false)
const item=computed(()=>props.images[props.index])
const {image,error,retry}=useImage(()=>item.value?.path)
watch(image,()=>{open.value=false})
function close(index){
  open.value=false
  if(index!==props.index)emit('select',index)
}
</script>
<template>
  <div class="image-thumbnail">
    <el-alert v-if="error" :title="error" type="error" :closable="false">
      <el-button link @click="retry">重新加载</el-button>
    </el-alert>
    <button v-else-if="image" type="button" aria-haspopup="dialog" :aria-label="'预览图片：'+item.title" title="点击预览图片" @click="open=true">
      <img :src="image.src" :alt="item.title" @load="emit('load',$event.target)" @error="error='图片无法显示'"/>
    </button>
    <el-skeleton v-else :rows="5" animated/>
    <ImagePreview v-if="open&&image" :images="images" :index="index" :thumbnail="image" @close="close"/>
  </div>
</template>
<style scoped>
.image-thumbnail button[aria-haspopup]{display:block;width:100%;height:100%;border:0;padding:0;background:transparent;cursor:zoom-in;outline-offset:-2px}
.image-thumbnail img{display:block;width:100%;height:100%;object-fit:contain}
</style>
