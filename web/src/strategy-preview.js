// 策略预览只针对当前拟合样本，不创建任务。切换配置后立刻清空旧结果。
import {computed,nextTick,ref,shallowRef,watch} from 'vue'
import {distributionAxes} from './chart-labels.js'
import {binMetrics,mergedBins} from './pair-binning.js'
import {treeEditFailure} from './tree-edits.js'
import {treeQuantity} from './decision-tree.js'

// 已打开的旧服务可能仍只提供探索接口。读取同一拟合样本的整体分箱，不提交报告任务。
async function exploreBins(config,api,signal){
  const {dataset_id,dataset_revision:revision,features,strategy_mode:mode,method,max_n_bins,min_bin_size}=config
  const path='/datasets/'+encodeURIComponent(dataset_id)
  const labels={label_mode:config.label_mode,handle_missing_target:config.handle_missing_target,del_grey:config.del_grey}
  const index=config.primary_index||0
  if(config.label_mode==='overdue'){
    labels.overdue=[config.overdue[Math.floor(index/config.dpds.length)]]
    labels.dpds=[config.dpds[index%config.dpds.length]]
    labels.overdue_operator=config.overdue_operator
  }else if(typeof config.target==='string'){
    labels.targets=[config.target]
    labels.positive_labels={[config.target]:config.positive_label}
  }else{
    const name=config.target_order[index]
    labels.target={[name]:config.target[name]}
  }
  const pair=mode==='pair'
  const summary={method,max_n_bins,min_bin_size}
  // 趋势统计只取全样本面板，不按分组拆分或拟合各组边界。
  if(!pair)summary.group=labels.targets?.[0]||labels.overdue?.[0]||Object.values(labels.target)[0].field
  const body=JSON.stringify({
    revision,features,labels,
    library_params:{summary,trend_plot:{shared_bins:false,show_overall:true,max_groups:0},pair_binning:config.library_params?.pair_binning},
  })
  const {binning,target_counts}=await api(path+'/explore-preview',{method:'POST',body,signal})
  const counts=target_counts?.[0]
  if(!counts?.好样本||!counts.坏样本)throw new Error('主标签必须同时包含好坏样本')
  const item=pair?binning?.two_d?.[0]:binning?.trend?.items?.[0]?.labels?.[0]
  const rows=pair?item?.rows:item?.panels?.[0]?.rows
  if(!rows?.length)throw new Error(item?.error||'当前服务未提供分箱统计，请重启本地服务后重试')
  const base={total:counts.有效样本,bad:counts.坏样本,excluded:counts.剔除样本}
  if(pair)return {...base,grid:rows,marginals:item.marginals,rows:item.merged_rows||mergedBins(rows,config.library_params?.pair_binning?.woe_clip)}
  const columns=['分箱','分箱标签',...binMetrics]
  return {...base,
    rows:rows.map(row=>Object.fromEntries(columns.filter(key=>key in row).map(key=>[key,row[key]])))}
}

export function useStrategyPreview(config,api,legacy=()=>false,snapshotRows=()=>undefined,proposedEdits=()=>null){
  const result=shallowRef(null),loading=ref(false),error=ref(''),retry=ref(0)
  const key=computed(()=>config.value&&JSON.stringify(config.value))
  // 节点编号会随前序分裂和剪枝改变。只对完整草稿按真实拟合顺序预检，不替换当前树。
  const bodyFor=edits=>JSON.stringify({...config.value,tree_edits:edits})
  const proposedBody=computed(()=>{
    const edits=proposedEdits()
    return !legacy()&&config.value&&edits?.length?bodyFor(edits):null
  })
  const checking=ref(false),draftFailure=shallowRef(null)
  const editFailure=computed(()=>proposedBody.value?draftFailure.value:treeEditFailure(error.value))
  let check=null
  watch(proposedBody,(body,_,cleanup)=>{
    draftFailure.value=null
    checking.value=!!body
    if(!body)return
    const controller=new AbortController(),signal=controller.signal
    let pending,timer
    function run(){
      clearTimeout(timer)
      if(!pending){
        pending=api('/strategy-preview',{method:'POST',body,signal})
        pending.then(()=>{if(!signal.aborted)checking.value=false},e=>{
          if(signal.aborted)return
          checking.value=false
          draftFailure.value=treeEditFailure(e.message)
          // 网络等与行无关的临时错误，用户确认应用时可以重试。
          if(!draftFailure.value)pending=null
        })
      }
      return pending
    }
    check={body,run}
    timer=setTimeout(run,400)
    cleanup(()=>{clearTimeout(timer);controller.abort();check=null})
  },{immediate:true})
  // 节点旁提交先验证候选树。只有同一份配置仍在展示时才提交草稿，
  // 并让配置监听器直接采用这次响应，避免清空画布和重复拟合。
  let prepared=null
  const undo=shallowRef([]),redo=shallowRef([]),updating=ref(false)
  // 规范化请求会把末尾 null 转为独立缺失标志。历史记录还需保留用户输入的原始切点。
  const current=()=>({body:key.value,response:result.value,rows:snapshotRows()})
  async function publish(frame,commit){
    prepared=frame
    try{
      commit()
      await nextTick()
    }finally{
      prepared=null
    }
  }
  // 同时保存配置与统计结果。撤销和重做只还原快照，不再次请求模型。
  async function restore(direction,commit){
    const [from,to]=direction==='undo'?[undo,redo]:[redo,undo]
    if(updating.value||!from.value.length)return
    const previous=current(),target=from.value.at(-1)
    updating.value=true
    try{
      await publish(target,()=>commit(JSON.parse(target.body).tree_edits,target.rows))
      from.value=from.value.slice(0,-1)
      to.value=[...to.value,previous]
    }finally{updating.value=false}
  }
  async function applyTreeEdits(edits,signal,commit){
    if(updating.value)return
    const original=key.value
    const body=bodyFor(edits)
    if(original===body){commit();return}
    updating.value=true
    try{
      // 确认与预检共用同一份请求。重排、修改参数或切换数据集后旧结果不可复用。
      const validation=check?.body===body?check:null
      const response=await (validation?validation.run():api('/strategy-preview',{method:'POST',body,signal}))
      if(signal.aborted||key.value!==original||(validation&&check!==validation))return
      if(!response.tree?.nodes?.length)throw Error('未获取到调整后的决策树')
      const previous=current()
      await publish({body,response},commit)
      if(previous.response?.tree)undo.value=[...undo.value.slice(-49),previous]
      redo.value=[]
    }finally{updating.value=false}
  }
  const applyTreeEdit=(edit,signal,commit)=>applyTreeEdits([...config.value.tree_edits,edit],signal,commit)
  const history=computed(()=>({canUndo:undo.value.length>0,canRedo:redo.value.length>0,busy:updating.value,restore}))
  watch([key,retry,legacy],([body,_,compatible],previous,cleanup)=>{
    if(prepared&&prepared.body===body&&!compatible){
      result.value=prepared.response
      loading.value=false
      error.value=''
      return
    }
    // 样本、标签、树类型或训练参数改变，旧树的节点编号不再适用。
    undo.value=[]
    redo.value=[]
    result.value=null
    error.value=''
    loading.value=!!body
    if(!body)return
    const controller=new AbortController()
    const timer=setTimeout(async()=>{
      try{
        const response=compatible?await exploreBins(JSON.parse(body),api,controller.signal)
          :await api('/strategy-preview',{method:'POST',body,signal:controller.signal})
        if(!controller.signal.aborted)result.value=response
      }catch(e){
        if(!controller.signal.aborted)error.value=e.message
      }finally{
        if(!controller.signal.aborted)loading.value=false
      }
    },250)
    cleanup(()=>{clearTimeout(timer);controller.abort()})
  },{immediate:true})
  return {result,loading,error,retry,applyTreeEdit,applyTreeEdits,history,checking,editFailure}
}

export {matchesJob as matchesStrategyJob} from './job-config.js'

const compactAmount=new Intl.NumberFormat('zh-CN',{notation:'compact',maximumFractionDigits:2})
export function strategyChart(rows,mode,basis='order',rateMax){
  const amount=basis==='amount'
  const labels=rows.map(row=>mode==='single'?row.分箱标签:'节点 '+row.节点编号)
  const axes=distributionAxes(labels,{top:48,right:68})
  if(labels.length<=10){
    delete axes.dataZoom
    axes.grid.bottom=36
  }
  const volume=(name,key)=>({name,type:'bar',stack:'样本数',barMaxWidth:64,data:rows.map(r=>r[key]),
    tooltip:{valueFormatter:value=>treeQuantity(value,amount)}})
  return {
    ...axes,legend:{top:0},tooltip:{trigger:'axis',axisPointer:{type:'shadow'}},
    yAxis:[amount?{type:'value',name:'金额',axisLabel:{formatter:v=>compactAmount.format(v)}}:{type:'value',name:'样本数',minInterval:1},
      {type:'value',name:'坏样本率',min:0,max:rateMax,axisLabel:{formatter:'{value}%'},splitLine:{show:false}}],
    series:[volume('好样本','好样本数'),volume('坏样本','坏样本数'),{
      name:'坏样本率',type:'line',semanticRole:'badRate',yAxisIndex:1,symbolSize:7,
      data:rows.map(row=>row.样本总数?100*row.坏样本数/row.样本总数:null),
      tooltip:{valueFormatter:v=>v==null?'—':v.toFixed(2)+'%'},
    }],
  }
}
