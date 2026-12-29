<template>
  <section class="panel task-run" aria-label="任务运行">
    <div class="muted"><slot name="summary"/></div>
    <div class="run-actions"><slot/></div>
  </section>
</template>

<style scoped>
.task-run,.run-actions{display:flex;align-items:center;flex-wrap:wrap;gap:10px 16px}
.task-run>.muted{min-width:0;overflow-wrap:anywhere}
.run-actions{justify-content:flex-end;margin-left:auto;gap:8px}
.run-actions :deep(.el-button){margin:0}
</style>
