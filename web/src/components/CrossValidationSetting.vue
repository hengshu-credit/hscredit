<script setup>
const folds=defineModel({type:Number,default:null})
</script>
<template>
  <div class="cv-setting">
    <el-checkbox :model-value="folds!=null" @update:model-value="on=>folds=on?3:null">启用交叉验证</el-checkbox>
    <label v-if="folds!=null">折数
      <el-input-number :model-value="folds" aria-label="交叉验证折数" :min="2" :max="10" :step="1" step-strictly
        @update:model-value="n=>folds=n??3"/>
    </label>
  </div>
</template>
<style scoped>
.cv-setting,.cv-setting>label{display:flex;align-items:center;flex-wrap:wrap;gap:6px 12px}
.cv-setting>label{gap:6px}.cv-setting>label>.el-input-number{width:108px}
</style>
