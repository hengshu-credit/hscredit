import test from 'node:test'
import assert from 'node:assert/strict'
import {effectScope, nextTick, reactive, ref} from 'vue'
import {datasetDraftKey,rememberForm,treeFormForMode} from '../src/form-drafts.js'

const shared=['tree_depth','tree_min_samples','amount','date','freq','method','max_n_bins']
const catalog={
  forms:{binary:[...shared,'random_state'],multiway:shared},
  scopes:{binary:['binning','binary_tree','tree_report'],multiway:['binning','multiway_tree','tree_report']},
}
const numeric=new Set(['评分','年龄','收入'])

test('切换树类型双向同步共有参数和重置，不串用树专属参数、任务和节点操作',()=>{
  const common={tree_depth:4,tree_min_samples:13,amount:'金额',date:'时间',freq:'2W',method:'tree',max_n_bins:6}
  const drafts=reactive({
    binary:{
      form:{...common,features:['评分','年龄'],random_state:0,library_params:{
        binary_tree:{criterion:'entropy'},tree_report:{leaf_only:true},binning:{special_codes:[-1]},
      }},
      rows:[{action:'split',node:0,values:'30, '}],appliedRows:[],jobId:'二叉任务',
    },
    multiway:{
      form:{tree_depth:2,features:[],library_params:{multiway_tree:{alpha:0.02}}},
      rows:[{action:'prune',node:2}],appliedRows:[{action:'prune',node:2}],jobId:'多叉任务',
    },
  })
  const {binary,multiway}=drafts
  multiway.form=treeFormForMode(drafts,catalog,'multiway',numeric)
  assert.deepEqual(multiway.form,{...common,features:['评分','年龄'],library_params:{
    multiway_tree:{alpha:0.02},tree_report:{leaf_only:true},binning:{special_codes:[-1]},
  }})
  multiway.form.features.push('收入')
  multiway.form.tree_depth=5
  multiway.form.amount=null
  multiway.form.library_params.binning.special_codes.push(-2)
  delete multiway.form.library_params.tree_report
  assert.deepEqual(binary.form.features,['评分','年龄'])
  assert.deepEqual(binary.form.library_params.binning.special_codes,[-1])
  binary.form=treeFormForMode(drafts,catalog,'binary',numeric)
  assert.deepEqual(binary.form,{...common,tree_depth:5,amount:null,random_state:0,features:['评分','年龄','收入'],
    library_params:{binary_tree:{criterion:'entropy'},binning:{special_codes:[-1,-2]}}})
  assert.deepEqual(multiway.form.library_params.multiway_tree,{alpha:0.02})
  assert.deepEqual(binary.rows,[{action:'split',node:0,values:'30, '}])
  assert.deepEqual(binary.appliedRows,[])
  assert.deepEqual(multiway.rows,[{action:'prune',node:2}])
  assert.deepEqual(multiway.appliedRows,multiway.rows)
  assert.deepEqual([binary.jobId,multiway.jobId],['二叉任务','多叉任务'])
})

test('二叉树仅提交数值字段，切回多叉树恢复非数值字段的位置且不复活已移除的数值字段',()=>{
  const drafts={binary:{form:{features:[],library_params:{}}},multiway:{form:{features:['渠道','年龄','类型','评分'],library_params:{}}}}
  const change=mode=>{drafts[mode].form=treeFormForMode(drafts,catalog,mode,numeric)}
  for(let i=0;i<2;i++){
    change('binary')
    assert.deepEqual(drafts.binary.form.features,['年龄','评分'])
    change('multiway')
    assert.deepEqual(drafts.multiway.form.features,['渠道','年龄','类型','评分'])
  }
  change('binary')
  drafts.binary.form.features=['收入','年龄']
  change('multiway')
  assert.deepEqual(drafts.multiway.form.features,['渠道','收入','类型','年龄'])
  drafts.multiway.form.features=['渠道']
  change('binary')
  assert.deepEqual(drafts.binary.form.features,[])
  change('multiway')
  assert.deepEqual(drafts.multiway.form.features,['渠道'])
})

test('同一数据版本重新进入时恢复子页与未完成的分裂草稿，不同数据或版本各自独立', async () => {
  const values = new Map()
  const original = Object.getOwnPropertyDescriptor(globalThis,'localStorage')
  Object.defineProperty(globalThis,'localStorage',{configurable:true,value:{
    getItem:key=>values.get(key) ?? null, setItem:(key,value)=>values.set(key,value),
  }})
  function open(id,revision) {
    const scope=effectScope(), form=ref({mode:'single',rows:[]})
    scope.run(()=>rememberForm(datasetDraftKey({id,revision},'strategy'),()=>form.value,saved=>{form.value=saved}))
    return {scope,form}
  }
  try {
    const first=open('训练',1)
    first.form.value={mode:'multiway',rows:[{node:0,values:'30, '}]}
    await nextTick()
    first.scope.stop()
    for(const [id,revision] of [['训练',2],['另一份训练',1]]) {
      const other=open(id,revision)
      assert.deepEqual(other.form.value,{mode:'single',rows:[]})
      other.scope.stop()
    }
    const restored=open('训练',1)
    assert.deepEqual(restored.form.value,first.form.value)
    restored.scope.stop()
  } finally {
    if(original) Object.defineProperty(globalThis,'localStorage',original)
    else delete globalThis.localStorage
  }
})
