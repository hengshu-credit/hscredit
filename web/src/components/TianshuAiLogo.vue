<script setup>
import animatedLogo from '../assets/tianshu-ai-compass.svg'
import staticLogo from '../assets/tianshu-ai-compass-static.svg'

defineProps({animated:Boolean})
</script>

<template>
  <picture v-if="animated" aria-hidden="true">
    <source media="(prefers-reduced-motion: reduce)" :srcset="staticLogo"/>
    <img class="tianshu-ai-logo" :src="animatedLogo" alt="" draggable="false"/>
  </picture>
  <span v-else class="tianshu-ai-logo is-mono" aria-hidden="true"/>
</template>

<style scoped>
picture{display:contents}
.tianshu-ai-logo{display:block;flex:none;width:1.25em;height:1.25em}
.is-mono{
  background-color:currentColor;
  -webkit-mask:url('../assets/tianshu-ai-compass-static.svg') center/contain no-repeat;
  mask:url('../assets/tianshu-ai-compass-static.svg') center/contain no-repeat;
}
</style>
