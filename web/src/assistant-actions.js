import {flowTools} from './assistant-flow.js'
import {assistantToolAvailable} from './assistant-guide.js'

// 按用户要做的事分组。只展示后端实际提供的工具，菜单顺序不依赖 MCP 注册顺序。
const sections=[
  ['数据与风险',{
    hscredit_datasets:['查看平台数据集','列出平台数据集的名称、类型、版本和规模。只查目录，不读取样本。'],
    hscredit_profile:['诊断数据质量','检查全表字段的缺失、取值单一和疑似标签泄漏问题，给出统计依据和优先处理建议。'],
    hscredit_trend:['按月分析风险','核对日期字段与坏样本定义，按月对比样本量、有效标签数和坏率，找出变化大的月份，区分证据和推测。'],
    hscredit_fields:['查询字段','核对字段类型、缺失数和唯一值数，指出需要排查的标签泄漏风险。'],
    hscredit_target:['分析标签分布','核对目标字段和坏样本定义，计算有效样本数、剔除样本数和坏样本率。'],
    hscredit_binning:['分析分箱效果','核对贷前变量和标签后做等频分箱，解读坏样本率、WOE 和 IV，检查风险趋势是否单调。'],
    hscredit_rule_compare:['对比规则','核对规则条件、顺序和标签，比较各规则独立命中和按顺序新增命中的效果。如指定金额字段，单独对比金额指标。'],
  }],
  ['平台任务',{
    hscredit_plan_job:['配置并预检任务','配置逻辑回归和 WOE 评分卡对比。核对标签、决策时可用的特征和留出比例，预检后给出配置和待确认项，不提交任务。'],
    hscredit_submit_job:['执行已确认的方案','核对我已确认的任务方案和数据版本，预检通过后只提交一次，返回编号和状态。方案不明确、版本变化或已提交过时，先向我确认。'],
    hscredit_recent_jobs:['查看平台最近任务','列出平台最近任务的编号、类型、状态和进度。标出需要排查的失败任务，不要重跑。'],
    hscredit_jobs:['查看此版本的任务','查询该数据版本的任务列表，给出编号、状态和进度，区分进行中、成功和失败的任务。'],
    hscredit_job:['解读结果或排查失败','查询普通任务的进度和制品。没有编号时列出近期任务供我选择。成功时解读关键指标，失败时根据实际回执排查原因，不要重跑。'],
  }],
  ['内嵌技能',{
    hscredit:['选择合适的技能','调用 hscredit_skills 查询可用技能和操作，根据我的目标推荐技能组合，列出还需提供的信息。只查技能目录。'],
    hsbin:['字段分箱','核对标签口径，对选择的数值和类别字段逐个分箱，默认等频 5 箱。按页核对完整分箱结果，比较坏样本率和 IV。'],
    hsselect:['特征筛选','排除贷后信息。按缺失率筛选时可直接分析全样本；按 IV 或 KS 筛选时先核对标签。列出候选字段的指标和筛选结果。'],
    hsmodel:['训练与比较模型','核对标签、决策时可用的特征和留出比例，预检逻辑回归和评分卡的模型对比配置。先不提交，等我确认后再提交，返回任务编号和状态。'],
    hsrule:['规则评估','核对字段、阈值、标签和规则组合方式。评估命中率、坏样本率与 LIFT，多条规则对比时分别统计独立和增量命中。'],
    hsviz:['绘制分析图','按指定字段和图形类型出图。默认对每一个数值特征核对坏样本定义，用 hscredit_export_skill 生成 PNG 分箱图并保存到工作区。直方图和相关性热力图可不传标签，评估曲线请核对评分方向。返回各图文件名。'],
    hsreport:['生成特征分析报告','核对标签、特征、日期和金额字段，预检三方特征分析报告配置。多个逾期阈值用 dpds 一并配置。先不提交，等我确认后再提交，返回任务编号和报告获取方式。'],
    hsexcel:['导出分箱统计表','核对一个数值特征和坏样本定义，用 hscredit_export_skill 将各箱件数、坏率、WOE 和 IV 等指标导出为 Excel 并保存到工作区。返回文件名和关键指标，不导出样本明细。'],
    hswriter:['风控公众号写作','按衡枢风控实验室的风格，根据我提供的材料写一篇风控公众号文章，使用 Article Studio 楷体红 Markdown。缺少关键证据时先指出来，不编造数据，不发布。'],
  }],
  ['技能工具',{
    hscredit_skills:['查看技能目录','列出可调用的 HSCredit 技能、操作和需要提供的参数。'],
    hscredit_run_skill:['运行技能','核对目标标签和候选字段，选用合适的内嵌技能筛选特征，解读入选与剔除结果。'],
  }],
  ['画布工具',{
    hsflow:['流程画布','核对任务和输入，搭建可编辑的流程画布并校验连线，先不保存或运行。'],
    ...flowTools,
  }],
  ['答疑与演示',{
    hsguide:['使用指南','说明 HSCredit 和 Web 平台分别适合什么场景，举一个从导入数据到查看结果的例子。只演示，不执行。'],
    hscredit_guide:['查询使用指南','查一下分箱，简要说明用途、Web 操作步骤和 Python 示例。只演示，不执行。'],
  }],
]

function workbookAction(entry,withData){
  const content=withData
    ?'导出本轮引用表格的全部字段明细（fields）。若我还指定了特征和标签，请将各特征的分箱统计（binning）放入同一工作簿，可分表或按相同 sheet_name 在同表纵向排列。'
    :'将平台全部可见数据集的目录（catalog）和字段明细（catalog_fields）分别写入两个工作表。'
  return {
    name:'hsexcel',label:withData?'导出字段明细':'导出数据集总览',description:entry.description,withData,
    prompt:'请使用 hsexcel 技能，调用 hscredit_export_workbook，'+content+'将 Excel 保存到工作区，返回文件名和工作表清单，不导出样本明细。',
  }
}

export function workspaceActions(config,dataset){
  const tools=new Map((config?.tools||[]).map(item=>[item.name,item]))
  const skills=new Map((config?.skills||[]).map(item=>[item.name,item]))
  return sections.map(([title,items])=>{
    const actions=[]
    for(const [name,[label,request]] of Object.entries(items)){
      const skill=!name.startsWith('hscredit_')
      const entry=(skill?skills:tools).get(name)
      if(!entry)continue
      const scoped=!['hsguide','hscredit','hswriter'].includes(name)&&!assistantToolAvailable(name)
      const flow=name==='hsflow'||Object.hasOwn(flowTools,name)
      if(scoped&&dataset?.kind==='graph'&&!flow)continue
      if(name==='hsexcel'&&tools.has('hscredit_export_workbook')){
        actions.push(workbookAction(entry,!!dataset?.id))
        continue
      }
      if(scoped&&!dataset?.id&&!tools.has('hscredit_datasets'))continue
      // 仅原生工作台可先查目录再调用版本工具。选定版本时随草稿附引用，不把名称或编号拼进指令。
      const withData=scoped&&!!dataset?.id
      const locate=scoped&&!withData&&name!=='hscredit_job'?'若未指定数据集，先查平台目录，有多个候选时请让我选择。':''
      const use=skill?'请使用 '+name+' 技能。':'使用 '+name+'。'
      actions.push({name,label,description:entry.description,withData,prompt:locate+use+request})
    }
    return [title,actions]
  }).filter(([,actions])=>actions.length)
}

export function taskPrompt(job){
  if(!/^[a-f0-9]{32}$/.test(job.id))throw new Error('任务编号无效，请刷新后重试。')
  const name=job.kind==='flow'?'hscredit_flow_result':'hscredit_job'
  return '请用 '+name+' 查询任务 job_id='+job.id+' 的状态和进度。成功时解读关键指标，失败时排查原因并给出处理建议。不要重跑。'
}
