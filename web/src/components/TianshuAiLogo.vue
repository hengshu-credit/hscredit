<script setup>
import animatedLogo from '../assets/tianshu-ai-compass.svg'

defineProps({animated:Boolean})
</script>

<template>
  <img v-if="animated" class="tianshu-ai-logo" :src="animatedLogo" alt="" aria-hidden="true" draggable="false"/>
  <span v-else class="tianshu-ai-logo is-mono" aria-hidden="true"/>
</template>

<style scoped>
.tianshu-ai-logo{display:block;flex:none;width:1.25em;height:1.25em}
.is-mono{
  background-color:currentColor;
  -webkit-mask:url('../assets/tianshu-ai-compass-static.svg') center/contain no-repeat;
  mask:url('../assets/tianshu-ai-compass-static.svg') center/contain no-repeat;
}
</style>
