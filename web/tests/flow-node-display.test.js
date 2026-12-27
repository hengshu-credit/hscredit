import assert from 'node:assert/strict'
import test from 'node:test'
import {cardSummary,nextGroups,operatorTitle,portLabel} from '../src/flow-node-display.js'

test('节点卡片区分同名编码器，保留原目录和其他算子的名称',()=>{
  const spec={label:'CatBoost 编码'}
  assert.equal(operatorTitle('CatBoostEncoder',spec),'CatBoost 编码')
  assert.equal(operatorTitle('CatBoostGBMEncoder',spec),'CatBoost 提升树编码')
  assert.equal(operatorTitle('CatBoostGBMEncoder',{label:'自定义名称'}),'自定义名称')
  assert.equal(spec.label,'CatBoost 编码')
})

test('卡片展示实际拆分规则、训练参数与报告指标，不改变配置',()=>{
  const spec={family:'split_dataset',fixed:{method:'random'},defaults:{parts:[{ratio:.7},{ratio:.3}]}}
  assert.equal(cardSummary({op:'split_random'},spec),'70% / 30%')
  const parts=[{ratio:.825},{ratio:.175}]
  assert.equal(cardSummary({op:'split_random',params:{parts}},spec),'82.5% / 17.5%')
  assert.equal(cardSummary({op:'split_condition'},{...spec,fixed:{method:'condition'}}),'2 个条件分区')
  const model={op:'LogisticRegression',params:{params:{C:.5},fit_params:{weights:true}}}
  const before=structuredClone(model)
  assert.equal(cardSummary(model,{fixed:{model:'logistic'},defaults:{seed:0}}),'2 项自定义参数 · 种子 0')
  assert.deepEqual(model,before)
  assert.equal(cardSummary({op:'regression_report',params:{metrics:['R²','MAE']}},{}),'R² · MAE')
  assert.equal(cardSummary({op:'evaluate_report',params:{bins:8}},{defaults:{method:'quantile'}}),'等频 · 8 箱')
  assert.equal(cardSummary({op:'graph_report',params:{bins:10,with_plots:false}},{}),'10 箱 · 无交互图')
})

test('筛选与评分摘要尊重显式零值和目录默认值',()=>{
  const score={family:'score_model',class_options:{base_score:{default:600},pdo:{default:20}}}
  assert.equal(cardSummary({op:'StandardScoreTransformer',params:{options:{base_score:0}}},score),'基准 0 · PDO 20')
  const iv={selector_options:{threshold:{default:.02}}}
  assert.equal(cardSummary({op:'IVSelector',params:{options:{threshold:0}}},iv),'阈值 0')
  assert.equal(cardSummary({op:'label_definition',params:{target:'FPD'}},{}),'分类 · FPD')
})

test('横向多端口使用短标签，纵向留足空间时展示原名，保留动态端口编号',()=>{
  assert.equal(portLabel('训练集 / 回归建模样本',2),'训练')
  assert.equal(portLabel('独立评估集（分表时）',2),'评估')
  assert.equal(portLabel('独立评估集（分表时）',15),'独立评估集（分表时）')
  assert.equal(portLabel('数据 3',2),'表3')
  assert.equal(portLabel('数据 10',2),'10')
  assert.equal(portLabel('constructor',2),'c…')
  assert.equal(portLabel('输入',0),'')
})

test('连接菜单优先列出可用报告，支持名称、分类和类名查找',()=>{
  const opts=[
    ['score',{group:'评分转换',class_name:'StandardScoreTransformer',label:'标准评分转换'}],
    ['evaluate_report',{group:'分析报告',label:'分类与规则评估'}],
    ['comparison_report',{group:'分析报告',label:'跨样本多标签对比'}],
    ['CatBoostGBMEncoder',{group:'编码器',class_name:'GBMEncoder',label:'CatBoost 编码'}]
  ]
  const groups=nextGroups(opts,'')
  assert.deepEqual(groups.map(([name])=>name),['分析报告','评分转换','编码器'])
  assert.deepEqual(groups[0][1].map(item=>item.op),['evaluate_report','comparison_report'])
  assert.equal(nextGroups(opts,' ScOrEtRaNsFoRmEr ')[0][1][0].op,'score')
  assert.equal(nextGroups(opts,'分析报告')[0][1].length,2)
  assert.equal(nextGroups(opts,'提升树')[0][1][0].op,'CatBoostGBMEncoder')
  assert.equal(nextGroups(opts,'GBMEncoder')[0][1][0].op,'CatBoostGBMEncoder')
  assert.deepEqual(nextGroups(opts,'无此节点'),[])
})
