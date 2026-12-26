import {onScopeDispose,ref,shallowRef,watch} from 'vue'
import {flowReportUrl,taskModule,taskUrl} from './task-center.js'

const identifier=value=>typeof value==='string'&&/^[0-9a-f]{32}$/.test(value)
const version=value=>Number.isSafeInteger(value)&&value>0

export const canvasUrl=id=>identifier(id)?'#flow/saved/'+id:''
export const sourceCanvas=hash=>/^#flow\/saved\/([0-9a-f]{32})$/.exec(hash)?.[1]||''
export const canvasVersion=(id,revision)=>identifier(id)&&version(revision)?id+' v'+revision:''
export function assistantJobUrl(job,flowId){
  if(!identifier(job?.id))return ''
  return job.kind==='flow'?flowReportUrl(job.id,canvasUrl(flowId)):taskUrl(taskModule(job),job.id)
}

export function matchingFlows(rows,dataset){
  if(!dataset?.id)return []
  return rows.filter(row=>row.source?.id===dataset.id&&row.source.revision===(dataset.revision||1)&&canvasVersion(row.id,row.revision))
}

// 仅传递用户选中的已保存版本。画布名称、图结构、脚本和未保存草稿均不拼入指令。
export function canvasPrompt(row){
  if(!canvasVersion(row?.id,row?.revision))throw new Error('画布编号或版本无效，请刷新后重试。')
  return '请用 hscredit_flow_get 读取已保存的流程画布（flow_id="'+row.id+'"，expected_revision='+row.revision+
    '），说明节点、连线和评估方式。若版本不一致请先提醒我，暂不保存或运行。'
}

const templates=[
  ['classification','分类建模与留出评估'],['scorecard','WOE 评分卡'],['compare','多模型同集对比'],
  ['selection','缺失率与 IV 筛选'],['tuning','逻辑回归调参'],['woe','分箱与 WOE 编码'],
  ['strategy','单变量策略回测'],['tree','决策树规则回测'],['exploration','字段与标签探索'],
  ['feature_report','批量特征分析'],['regression','连续目标回归'],['graph','图学习与评估'],
]
export function flowExamples(graph){
  return templates.filter(([kind])=>(kind==='graph')===graph).map(([kind,title])=>{
    const fields=graph?'先核对图任务和适用模型。':'先与我确认'+(kind==='regression'?'连续目标':'标签口径')+'及决策时可用的特征。'
    return {kind,title,prompt:'帮我在流程画布中完成“'+title+'”。'+fields+'用 hscredit_flow_template 生成 kind="'+kind+
      '" 的流程，调用 hscredit_flow_validate 校验节点和连线。确认方案后再用 hscredit_flow_save 另存为新画布，返回画布编号及版本。'}
  })
}

export const flowTools={
  hscredit_flow_catalog:['算子目录','查看当前数据集可用的画布算子，并按分析阶段说明如何搭配。'],
  hscredit_flow_operator:['算子详情','查询一个适合当前任务的算子，解释输入输出端口、参数及连接方式。'],
  hscredit_flow_template:['生成模板','帮我选择合适的流程模板，核对输入和任务目标后生成可编辑画布。'],
  hscredit_flow_list:['查询画布','列出当前数据版本已保存的流程画布和最近一次运行状态。'],
  hscredit_flow_get:['读取画布','先让我选择已保存画布，再核对指定版本的节点和连线。'],
  hscredit_flow_validate:['校验画布','请核对画布版本，校验各节点的输入、参数和连线，列出需要调整的地方。'],
  hscredit_flow_save:['保存画布','帮我把校验后的方案另存为新画布，请先与我确认画布名称和修改内容。'],
  hscredit_flow_run:['运行画布','请先核对画布编号和版本，等我确认后再运行。'],
  hscredit_flow_result:['查询流程结果','帮我查看流程任务状态和报告要点，请先让我选择任务。'],
}

export function useAssistantFlows(dataset,api){
  const rows=shallowRef([]),loading=ref(false),error=ref('')
  let request
  async function refresh(){
    request?.abort()
    rows.value=matchingFlows(rows.value,dataset())
    error.value=''
    if(!dataset()?.id){loading.value=false;return}
    const current=new AbortController()
    request=current
    loading.value=true
    try{
      const data=await api('/flows',{signal:current.signal})
      if(!current.signal.aborted)rows.value=matchingFlows(data,dataset())
    }catch(e){
      if(!current.signal.aborted)error.value=e.message
    }finally{
      if(request===current)loading.value=false
    }
  }
  watch([()=>dataset()?.id,()=>dataset()?.revision],refresh,{immediate:true,flush:'sync'})
  onScopeDispose(()=>request?.abort())
  return {rows,loading,error,refresh}
}
