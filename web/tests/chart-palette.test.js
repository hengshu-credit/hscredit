import test from 'node:test'
import assert from 'node:assert/strict'
import {swatches} from '../vite.config.js'
import {contrast,presets,resolveTheme} from '../src/theme.js'
import {categoryColors,groupNames,seriesColor,seriesPalette} from '../src/chart-palette.js'

test('不同主题下 512 个分组不循环用色，保留原有 30 组和 100 组配色',()=>{
  assert.equal(swatches.length,15)
  for(const scheme of ['light','dark']){
    for(const config of [...presets.map((_,preset)=>({preset})),{custom:true,primary:'#fe7715'}]){
      const {accentText,surface}=resolveTheme({...config,scheme})
      const colors=seriesPalette(30,accentText,surface,swatches)
      assert.equal(colors[0],accentText)
      assert.equal(new Set(colors.map(c=>c.toUpperCase())).size,30)
      assert.ok(colors.every(c=>contrast(c,surface)>=3))
      assert.ok(colors.slice(1,5).some(c=>swatches.includes(c)))
      assert.deepEqual(seriesPalette(5,accentText,surface,swatches),colors.slice(0,5))
      const timeColors=seriesPalette(100,accentText,surface,swatches)
      assert.deepEqual(timeColors.slice(0,30),colors)
      assert.equal(new Set(timeColors.map(c=>c.toUpperCase())).size,100)
      assert.ok(timeColors.every(c=>contrast(c,surface)>=3))
      const all=seriesPalette(512,accentText,surface,swatches)
      assert.deepEqual(all.slice(0,100),timeColors)
      assert.equal(all.length,512)
      assert.equal(new Set(all.map(c=>c.toUpperCase())).size,512)
      assert.ok(all.every(c=>contrast(c,surface)>=(scheme==='dark'?4:3)))
    }
  }
})

test('优先拉开颜色差距，跳过与当前主题相同或接近的色块',()=>{
  const primary='#2639e9',surface='#ffffff'
  const palette=seriesPalette(3,primary,surface,['#2639E9','#2639EA','#E52DD0','#C00000'])
  assert.deepEqual(new Set(palette),new Set([primary,'#C00000','#E52DD0']))
})

test('分组按原始名称统一映射，散点顺序、缺少部分分组和只筛选一组均不改变颜色',()=>{
  const labels=['优质客群-消费金融类','衍生客群','优质客群-房贷类','高危客群','优质客群-公积金类']
  const base={target:'GROUP',distributions:[{by_group:labels.map(name=>({分组标签:name}))}]}
  const groups=groupNames({...base,points:[{label:labels[1]}]})
  const reversed=groupNames({target:'GROUP',pairs:[{density:labels.toReversed().map(标签=>({标签}))}]})
  const colors=seriesPalette(groups.length,'#873ff2','#ffffff',swatches)
  const mapping=categoryColors(groups,colors)
  assert.deepEqual(mapping,categoryColors(reversed,colors))
  const color=name=>seriesColor(name,mapping,'#873ff2','#F76E6C')
  const legend=labels.map(color)
  assert.equal(new Set(legend).size,5)
  assert.equal(color(labels[2]),categoryColors(reversed,colors).get(labels[2]))
  assert.equal(seriesColor('坏样本',new Map(), '#873ff2','#F76E6C'),'#F76E6C')
  assert.equal(seriesColor('好样本',new Map(), '#873ff2','#F76E6C'),'#873ff2')
  assert.deepEqual(groupNames({target:null,points:[{label:'好样本'}]}),[])
})
