import assert from 'node:assert/strict'
import test from 'node:test'
import {computed,ref} from 'vue'
import {createDatasetLabels,datasetPaths} from '../src/dataset-labels.js'
import {assetHierarchy,datasetHierarchy} from '../src/split-editor.js'

function setup(){
  const child=(id,parent_id,name)=>({id,parent_id,name,revision:1,splitting:{plan_id:id,part_index:0}})
  const rows=ref([
    {id:'a',name:'一月'},{id:'b',name:'二月'},{id:'t',name:'训练集'},
    child('dev','a','开发集'),child('a1','dev','训练集'),child('b1','b','训练集'),child('a2','a','留出'),
  ])
  const tree=computed(()=>assetHierarchy(datasetHierarchy(rows.value)))
  return {rows,...createDatasetLabels(computed(()=>datasetPaths(tree.value)))}
}

test('按标识显示完整路径，跳过虚拟方案，父级改名后更新所有子级且不改写短名',()=>{
  const {rows,datasetLabel}=setup()
  assert.deepEqual(rows.value.map(datasetLabel),['一月','二月','训练集','一月/开发集','一月/开发集/训练集','二月/训练集','一月/留出'])
  rows.value[0].name='首月'
  assert.equal(datasetLabel(rows.value[4]),'首月/开发集/训练集')
  assert.equal(datasetLabel('a1'),'首月/开发集/训练集')
  assert.equal(rows.value[4].name,'训练集')
  assert.equal(datasetLabel({id:'old',name:'测试',splitting:{source_name:'旧表'}}),'旧表/测试')
})

test('同一划分方案内的实体分组也进入路径',()=>{
  const tree=[{id:'root',name:'贷款',children:[{id:'group',name:'新客',group_path:[0],children:[{id:'x',name:'训练集'}]}]}]
  const {datasetLabel}=createDatasetLabels(ref(datasetPaths(tree)))
  assert.equal(datasetLabel({id:'x'}),'贷款/新客/训练集')
})

test('历史任务和跨样本表头按角色及版本取路径，保留原始报告键和普通文本',()=>{
  const {rows,jobDatasetLabel,reportDatasetLabel}=setup()
  const job={dataset_id:'a1',dataset_revision:1,dataset_name:'训练集',config:{
    test_dataset:{id:'b1',revision:1},evaluation_datasets:[{id:'a2',revision:1}],
  }}
  assert.equal(jobDatasetLabel(job),'一月/开发集/训练集')
  assert.equal(reportDatasetLabel(job,'训练集 · 训练集 / 评分 / 分箱表'),'训练集 · 一月/开发集/训练集 / 评分 / 分箱表')
  assert.equal(reportDatasetLabel(job,'测试集 · 训练集'),'测试集 · 二月/训练集')
  assert.equal(reportDatasetLabel(job,'统计 / 评估集1 · 留出'),'统计 / 评估集1 · 一月/留出')
  assert.equal(reportDatasetLabel(job,'训练集 / 训练集占比'),'训练集 / 训练集占比')
  assert.equal(reportDatasetLabel({...job,result:{datasets:['训练集 · 训练集']}},'训练集 · 汇总指标'),'训练集 · 汇总指标')
  assert.equal(job.dataset_name,'训练集')
  job.dataset_paths={'a1/1':'一月/开发集/训练集','b1/1':'二月/训练集'}
  rows.value[4].revision=2
  rows.value[4].name='新训练'
  rows.value.splice(5,1)
  assert.equal(jobDatasetLabel(job),'一月/开发集/训练集')
  assert.equal(reportDatasetLabel(job,'测试集 · 训练集'),'测试集 · 二月/训练集')
  assert.equal(jobDatasetLabel({dataset_id:'missing',dataset_name:'历史样本'}),'历史样本')
})
