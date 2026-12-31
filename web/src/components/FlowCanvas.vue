<script setup>
import {useDatasetLabels} from '../dataset-labels'
import {computed,nextTick,onBeforeUnmount,onMounted,reactive,ref,useId,watch} from 'vue'
import {ArrowRight,Search} from '@element-plus/icons-vue'
import LogicFlow,{RectNode,RectNodeModel,h} from '@logicflow/core'
import '@logicflow/core/dist/index.css'
import {MiniMap,SelectionSelect,DynamicGroup} from '@logicflow/extension'
import '@logicflow/extension/dist/index.css'
import {readDraft,writeDraft} from '../form-drafts'
import {arrangeNodes,canvasFragment,connectionError,frameMethod,clone,groupingSelection,groupSelection,inputPorts,nodeSize,normalizeCanvas,outputPorts,portPosition,portSpacing,removeCanvasNodes,selectionPositions} from '../flow-graph'
import {cardSummary,nextGroups,operatorTitle,portLabel} from '../flow-node-display'
import {categoryName,categoryStyle,flowCategories,fallbackCategory} from '../flow-categories'
import {routePolylines} from '../flow-routing'
import {windowMessageBox} from '../window-message-box'
const props=defineProps({initial:Object,fixedTopology:Boolean,catalog:Object,sourceNames:Object,models:Object,readOnly:Boolean,nodeStates:Object,running:Boolean,outputs:Object,inspectable:Boolean})
const iconPrefix=useId()+'-flow-icon-'
const icons={...flowCategories,other:fallbackCategory}
const emit=defineEmits(['change','select','edit-properties','error','palette-drop','next-node','results','inspect'])
const host=ref(null)
const menu=ref(null)
const nextQuery=ref('')
const nextOptions=computed(()=>nextGroups(menu.value?.options||[],nextQuery.value))
const defaults={visible:true,snap:true,size:14,type:'dot',color:null,background:null}
const prefs=readDraft('flow-tools')||{}
const tools=reactive({selected:0,selectedOperators:0,groupable:0,undo:false,redo:false,area:false,map:false,zoom:100,direction:'LR',line:prefs.line||'polyline',grid:{...defaults,animateEdges:true,...prefs.grid}})
let version=2,lf,observer,clipboard,changeQueued=false
const anchorId=(id,side,port)=>id+'_'+side+(port===side?'':':'+port)
const portId=(anchor,id,side)=>anchor?.startsWith(id+'_'+side+':')?anchor.slice((id+'_'+side+':').length):side
const edge=(source,target,sp='out',tp='in',order)=>({type:tools.line,sourceNodeId:source,targetNodeId:target,sourceAnchorId:anchorId(source,'out',sp),targetAnchorId:anchorId(target,'in',tp),...(order==null?{}:{properties:{input_order:order}})})
function businessEdge(e){
  return {source:e.sourceNodeId,target:e.targetNodeId,source_port:portId(e.sourceAnchorId,e.sourceNodeId,'out'),target_port:portId(e.targetAnchorId,e.targetNodeId,'in'),...(e.properties?.input_order==null?{}:{input_order:e.properties.input_order})}
}
function groupData(g){return {id:g.id,type:'dynamic-group',x:g.x,y:g.y,children:g.children,text:g.title||'分组',properties:{width:g.width,height:g.height,children:g.children,collapsible:false,allowEdgeConnect:false,autoResize:false,style:{fill:'transparent',stroke:'var(--accent-text)',strokeDasharray:'5 4'},textStyle:{color:'var(--muted)'}}}}
function graph(){
  const data=lf.getGraphRawData()
  const groups=data.nodes.filter(n=>n.type==='dynamic-group').map(n=>{
    const m=lf.getNodeModelById(n.id)
    return {id:n.id,title:m.text.value,x:n.x,y:n.y,width:m.width,height:m.height,children:n.children||n.properties.children||[]}
  })
  return {version,direction:tools.direction,groups,nodes:data.nodes.filter(n=>n.type==='operator').map(n=>({id:n.id,op:n.properties.op,params:clone(n.properties.params),x:n.x,y:n.y,...nodeSize(n.properties),
    ...(n.properties.title?{title:n.properties.title}:{}),...(n.properties.op==='combine_rules'?{rule_inputs:n.properties.rule_inputs||1}:{})})),
    edges:data.edges.map(businessEdge)}
}
const {bindingLabel}=useDatasetLabels()
function sourceName(params){
  if(!params.dataset_id)return ''
  const revision=params.dataset_revision??params.revision
  return props.sourceNames?.[params.dataset_id+'/'+revision]||bindingLabel(null,{id:params.dataset_id,revision},'')
}
function portsFor(n,g){
  return {inputs:inputPorts(n,props.catalog,g),outputs:outputPorts(n,props.catalog,g)}
}
function nodeData(n,g=props.initial){return {id:n.id,type:'operator',x:n.x,y:n.y,properties:{op:n.op,params:clone(n.params),ports:portsFor(n,g),caption:sourceName(n.params),
  ...nodeSize(n),direction:tools.direction,title:n.title||'',rule_inputs:n.rule_inputs||1}}}
function refreshSourceNames(){
  for(const n of lf?.graphModel.nodes||[])if(n.type==='operator'&&n.properties.params.dataset_id){
    const caption=sourceName(n.properties.params)
    if(n.properties.caption!==caption)lf.setProperties(n.id,{caption})
  }
}
watch(()=>props.sourceNames,refreshSourceNames)
function withSavedPositions(restore){
  // 网格吸附只作用于编辑手势，恢复草稿或历史时保留原坐标。
  const snapGrid=lf.getEditConfig().snapGrid
  lf.updateEditConfig({snapGrid:false})
  try{restore()}finally{lf.updateEditConfig({snapGrid})}
}
function render(input,reset=true,fitContent=true){
  const data=normalizeCanvas(input)
  version=data.version||1
  tools.direction=data.direction
  menu.value=null
  if(reset){lf.history.destroy();clipboard=null}
  const routes=tools.line==='polyline'?routePolylines(data,props.catalog):[]
  const raw={nodes:[...data.nodes.map(n=>nodeData(n,data)),...(data.groups||[]).map(groupData)],
    edges:data.edges.map((e,i)=>({...edge(e.source,e.target,e.source_port,e.target_port,e.input_order),pointsList:routes[i]}))}
  const parents=new Map((data.groups||[]).flatMap(g=>g.children.map(id=>[id,g.id])))
  for(const node of raw.nodes.filter(n=>n.type==='dynamic-group')){
    const ancestors=new Set([node.id])
    let parent=parents.get(node.id)
    while(parent!==undefined&&!ancestors.has(parent)){ancestors.add(parent);parent=parents.get(parent)}
    node.properties.zIndex=-10000+ancestors.size
  }
  if(reset){
    withSavedPositions(()=>lf.render(raw))
    // LogicFlow 首条记录使用导出格式，组框后续历史另含 isGroup。统一起始快照，避免空撤销。
    lf.history.undos[0]=lf.graphModel.modelToHistoryData()
  }else{
    lf.clearSelectElements()
    withSavedPositions(()=>lf.graphModel.graphDataToModel(raw))
    lf.emit('graph:rendered',{data:raw,graphModel:lf.graphModel})
    checkpoint()
  }
  syncExecution();sync();if(fitContent)nextTick(fit)
}
function viewport(){
  const rect=host.value.getBoundingClientRect()
  const toolbar=host.value.closest('.flow-board')?.querySelector('.flow-view-controls')?.getBoundingClientRect()
  const drawer=host.value.parentElement.querySelector('.flow-properties:not(.flow-drawer-leave-active)')
  // 进场动画不改变 offsetWidth，展开属性时按最终遮挡范围计算可见区域。
  const available=rect.width-(drawer?.offsetWidth||0)
  const width=available>48?available:rect.width
  const top=toolbar?toolbar.bottom-rect.top+12:12
  const height=Math.max(1,rect.height-top-12)
  return {width,height,top,center:point({clientX:rect.left+width/2,clientY:rect.top+top+height/2})}
}
function ensureVisible(id){
  nextTick(()=>{
    const node=lf?.getNodeModelById(id)
    if(!node||!host.value?.clientWidth||!host.value.clientHeight)return
    const view=viewport(),model=lf.graphModel.transformModel
    const scale=Math.min(model.SCALE_X,(view.width-32)/node.width,(view.height-32)/node.height)
    if(scale<model.SCALE_X)lf.zoom(Math.max(.25,scale))
    const [x,y]=model.CanvasPointToHtmlPoint([node.x,node.y])
    const dx=node.width*model.SCALE_X/2+14,dy=node.height*model.SCALE_Y/2+14
    if(x<dx||x+dx>view.width||y<view.top+dy||y+dy>view.top+view.height)
      model.focusOn(node.x,node.y,view.width,view.height+2*view.top)
  })
}
function reveal(id){
  if(!lf?.getNodeModelById(id))return
  select(id)
  ensureVisible(id)
}
function showResults(id){
  if(!hasResults(id))return
  if(!props.readOnly)select(id)
  emit('results',id)
  if(!props.readOnly)ensureVisible(id)
}
function fit(){
  if(!lf||!lf.graphModel.nodes.length||!host.value?.clientWidth||!host.value.clientHeight)return
  const view=viewport(),bounds=lf.graphModel.getVirtualRectSize()
  let left=bounds.x-bounds.width/2,right=bounds.x+bounds.width/2,top=bounds.y-bounds.height/2,bottom=bounds.y+bounds.height/2
  for(const link of lf.graphModel.edges)for(const point of link.pointsList||[]){
    left=Math.min(left,point.x);right=Math.max(right,point.x);top=Math.min(top,point.y);bottom=Math.max(bottom,point.y)
  }
  const scale=Math.min(1,(view.width-32)/(right-left),(view.height-16)/(bottom-top))
  lf.zoom(Math.max(.25,scale))
  lf.graphModel.transformModel.focusOn((left+right)/2,(top+bottom)/2,view.width,view.height+2*view.top)
}
function checkpoint(){
  const snapshot=lf.graphModel.modelToHistoryData()
  if(snapshot)lf.history.add(snapshot)
}
function hasResults(id){return !!props.outputs&&Object.hasOwn(props.outputs,id)&&!!props.outputs[id]}
function syncEdgeAnimation(operators=new Set()){
  for(const link of lf.graphModel.edges){
    const active=props.nodeStates&&(props.running||props.readOnly)
      ? props.running && props.nodeStates[link.targetNodeId]!=='已完成'
      : tools.grid.animateEdges && (operators.has(link.sourceNodeId)||operators.has(link.targetNodeId))
    if(active!==link.isAnimation){
      if(active)lf.openEdgeAnimation(link.id)
      else lf.closeEdgeAnimation(link.id)
    }
  }
}
function syncExecution(){
  if(!lf)return
  for(const model of lf.graphModel.nodes){
    if(model.type!=='operator')continue
    const runState=props.nodeStates?.[model.id]||'',available=hasResults(model.id)
    if((model.properties.runState||'')!==runState||!!model.properties.hasResults!==available)
      lf.setProperties(model.id,{runState,hasResults:available})
  }
  syncEdgeAnimation(new Set(lf.getSelectElements(true).nodes.map(node=>node.id)))
}
watch([()=>props.nodeStates,()=>props.running,()=>props.outputs],syncExecution)
function sync(){
  if(!lf)return
  const first=lf.graphModel.nodes.find(n=>n.type==='operator')
  if(first)tools.direction=first.properties.direction||'LR'
  const {nodes,edges}=lf.getSelectElements(true)
  tools.selected=nodes.length+edges.length
  const operators=new Set(nodes.filter(n=>n.type==='operator').map(n=>n.id))
  tools.selectedOperators=operators.size
  syncEdgeAnimation(operators)
  tools.groupable=groupingSelection(graph(),nodes.map(n=>n.id)).members.length
  tools.undo=lf.history.undoAble();tools.redo=lf.history.redoAble()
  tools.zoom=Math.round(lf.getTransform().SCALE_X*100)
  const id=tools.selected===1&&nodes[0]?.type==='operator'?nodes[0].id:''
  emit('select',id)
  return id
}
function select(id){lf.selectElementById(id);sync()}
function requestSelectionSync(){requestAnimationFrame(sync)}
function queueGraphChange(){
  if(changeQueued)return
  changeQueued=true
  queueMicrotask(()=>{
    changeQueued=false
    if(lf){refreshPorts();sync();emit('change',graph())}
  })
}
function refreshPorts(){
  // 移除失去输入的数据分支，其他端口的编号和下游连接保持稳定。
  let g=graph()
  for(;;){
    const outputs=new Map(g.nodes.filter(n=>frameMethod(n.op)).map(n=>[n.id,new Set(outputPorts(n,props.catalog,g).map(p=>anchorId(n.id,'out',p.id)))]))
    const obsolete=lf.graphModel.edges.filter(link=>{
      const valid=outputs.get(link.sourceNodeId)
      return valid&&!valid.has(link.sourceAnchorId)
    })
    if(!obsolete.length)break
    for(const link of obsolete)lf.deleteEdge(link.id)
    g=graph()
  }
  for(const n of g.nodes){
    const ports=portsFor(n,g),m=lf.getNodeModelById(n.id)
    if(JSON.stringify(m.properties.ports)!==JSON.stringify(ports))lf.setProperties(n.id,{ports})
  }
  for(const link of lf.graphModel.edges){
    const start=link.sourceNode.getAnchorInfo(link.sourceAnchorId),end=link.targetNode.getAnchorInfo(link.targetAnchorId)
    if(start&&(start.x!==link.startPoint.x||start.y!==link.startPoint.y))link.updateStartPoint(start)
    if(end&&(end.x!==link.endPoint.x||end.y!==link.endPoint.y))link.updateEndPoint(end)
  }
}
function focus(){lf?.container.focus({preventScroll:true})}
function editNode(id){select(id);emit('edit-properties',id);ensureVisible(id)}
function point(e){return lf.getPointByClient(e.clientX,e.clientY).canvasOverlayPosition}
function add(op,params,event,title,rule_inputs){
  const center=viewport().center
  const pos=event?point(event):freePosition(center.x,center.y,nodeSize(),tools.direction==='TB')
  const n=lf.addNode(nodeData({op,params,title,rule_inputs,...pos}))
  emit('change',graph());editNode(n.id)
  return n.id
}
function update(id,params){
  const model=lf.getNodeModelById(id)
  const changedPorts=Array.isArray(params.parts) && JSON.stringify(model.properties.params.parts.map(p=>p.id))!==JSON.stringify(params.parts.map(p=>p.id))
  const links=changedPorts?lf.getGraphRawData().edges.filter(e=>e.sourceNodeId===id||e.targetNodeId===id):[]
  const current=graph(),node=current.nodes.find(n=>n.id===id)
  node.params=params
  lf.setProperties(id,{params:clone(params),ports:portsFor(node,current)})
  for(const link of links){
    const e=businessEdge(link)
    lf.deleteEdge(link.id)
    if(e.source!==id || params.parts.some(p=>p.id===e.source_port)||e.source_port==='@samples'&&params.parts.length===2)lf.addEdge({...edge(e.source,e.target,e.source_port,e.target_port,e.input_order),id:link.id})
  }
  emit('change',graph())
}
function ruleInputs(id,count){
  const g=graph(),node=g.nodes.find(n=>n.id===id)
  if(node?.op!=='combine_rules'||count<1||count>160)return
  if(g.edges.some(e=>e.target===id&&Number(e.target_port.slice(6))>count))return
  node.rule_inputs=count
  render(g,false,false);select(id);emit('change',graph())
}
function remove(id){lf.deleteNode(id);sync();emit('change',graph())}
function inputs(id,sources,targetPort='in'){
  const g=graph()
  const slots=inputPorts(g.nodes.find(n=>n.id===id),props.catalog,g)
  g.edges=g.edges.filter(e=>e.target!==id||e.target_port!==targetPort)
  for(const ref of sources){
    const [source,port]=JSON.parse(ref)
    const message=connectionError(g,props.catalog,source,id,port,targetPort,slots)
    if(message){emit('error',message);return}
    g.edges.push({source,target:id,source_port:port,target_port:targetPort})
  }
  const connected=new Set()
  for(const link of [...lf.graphModel.edges]){
    const e=businessEdge(link)
    if(e.target!==id||e.target_port!==targetPort)continue
    const ref=JSON.stringify([e.source,e.source_port])
    if(sources.includes(ref))connected.add(ref)
    else lf.deleteEdge(link.id)
  }
  for(const ref of sources)if(!connected.has(ref)){
    const [source,port]=JSON.parse(ref)
    lf.addEdge(edge(source,id,port,targetPort))
  }
  emit('change',graph())
}
function drop(event){
  if(props.fixedTopology)return
  const op=event.dataTransfer.getData('application/hscredit-operator')
  if(props.catalog[op])emit('palette-drop',op,event,event.dataTransfer.getData('application/hscredit-preset'))
}
function styleCanvas(){
  const g=tools.grid
  lf.graphModel.updateGridOptions({visible:g.visible,size:g.size,type:g.type,config:{color:g.color||'var(--border)',thickness:1}})
  lf.updateEditConfig({snapGrid:g.snap})
  lf.graphModel.updateGridSize(g.snap?g.size:1)
  lf.graphModel.updateBackgroundOptions({backgroundColor:g.background||'var(--soft)'})
}
function beautify(direction=tools.direction){
  const g=graph()
  const selected=lf.getSelectElements(true).nodes
  g.direction=direction
  arrangeNodes(g,props.catalog,direction)
  render(g,false)
  for(const node of selected)lf.selectElementById(node.id,true)
  sync()
  emit('change',graph())
}
function setArea(enabled){
  const area=lf.extension.selectionSelect
  if(!enabled)area.closeSelectionSelect()
  area.setExclusiveMode(enabled)
  if(enabled)area.openSelectionSelect()
  tools.area=enabled
}
function copySelection(){
  if(props.fixedTopology)return false
  const selected=lf.getSelectElements(true).nodes.map(node=>node.id)
  clipboard=selected.length?{fragment:canvasFragment(graph(),selected),selected,offset:0}:null
  return false
}
function pasteSelection(){
  if(props.fixedTopology)return false
  if(!clipboard)return true
  const {fragment,selected}=clipboard
  const offset=clipboard.offset+=40
  const ids=new Map([...fragment.nodes,...fragment.groups].map(node=>[node.id,crypto.randomUUID()]))
  const place=node=>({...node,id:ids.get(node.id),x:node.x+offset,y:node.y+offset})
  const pasted={nodes:fragment.nodes.map(place),edges:fragment.edges.map(e=>({...e,source:ids.get(e.source),target:ids.get(e.target)}))}
  for(const node of pasted.nodes)lf.addNode(nodeData(node,pasted))
  for(const group of fragment.groups)lf.addNode(groupData({...place(group),children:group.children.map(id=>ids.get(id))}))
  for(const link of fragment.edges)lf.addEdge(edge(ids.get(link.source),ids.get(link.target),link.source_port,link.target_port,link.input_order))
  lf.clearSelectElements()
  for(const id of selected)lf.selectElementById(ids.get(id),true)
  checkpoint();sync();emit('change',graph())
  return false
}
function action(name,value){
  if(!lf||props.fixedTopology&&['delete','group'].includes(name))return
  menu.value=null
  const chosen=lf.getSelectElements(true)
  if(name==='delete'){
    checkpoint()
    for(const e of chosen.edges)lf.deleteEdge(e.id)
    if(chosen.nodes.some(n=>n.type==='dynamic-group')){
      const data=graph()
      removeCanvasNodes(data,chosen.nodes.map(n=>n.id))
      render(data,false,false)
    }else for(const n of chosen.nodes)lf.deleteNode(n.id)
  }
  if(name==='undo'||name==='redo'){
    checkpoint()
    withSavedPositions(()=>lf[name]())
    checkpoint()
    lf.extension.dynamicGroup.onGraphRendered({data:lf.getGraphRawData()})
    refreshSourceNames();syncExecution()
    const type=lf.graphModel.edges[0]?.type
    if(type){tools.line=type;lf.setDefaultEdgeType(type)}
  }
  if(name==='area'){setArea(!tools.area);if(tools.area)emit('edit-properties','')}
  if(name==='group'){
    const data=graph(),group=groupSelection(data,chosen.nodes.map(n=>n.id),crypto.randomUUID())
    if(!group)return
    checkpoint();render(data,false,false)
    setArea(false);select(group.id)
  }
  if(name==='layout')beautify()
  if(name==='arrange'){
    const nodes=chosen.nodes.filter(n=>n.type==='operator').map(n=>lf.getNodeModelById(n.id))
    for(const {id,x,y} of selectionPositions(nodes,value))lf.graphModel.moveNode2Coordinate(id,x,y)
  }
  if(name==='direction'&&value!==tools.direction)beautify(value)
  if(name==='map'){tools.map=!tools.map;lf.extension.miniMap[tools.map?'show':'hide']()}
  if(name==='zoom'||name==='percent'){
    const n=name==='percent'?parseFloat(value):tools.zoom+(value?10:-10)
    const {x,y}=viewport().center
    if(Number.isFinite(n))lf.zoom(Math.max(25,Math.min(400,n))/100,[x,y])
  }
  if(name==='fit')fit()
  if(name==='line'){
    tools.line=value;lf.setDefaultEdgeType(value)
    for(const e of [...lf.graphModel.edges])if(e.type!==value)lf.changeEdgeType(e.id,value)
    if(value==='polyline'){
      const routes=routePolylines(graph(),props.catalog)
      lf.getGraphRawData().edges.forEach((e,i)=>{if(routes[i])lf.getEdgeModelById(e.id).updatePath(routes[i])})
    }
  }
  if(name==='grid'||name==='resetGrid'){Object.assign(tools.grid,name==='grid'?value:defaults);styleCanvas()}
  if(['grid','resetGrid','line','undo','redo'].includes(name))writeDraft('flow-tools',{grid:tools.grid,line:tools.line})
  if(['undo','redo','delete','group','layout','arrange','direction','line'].includes(name)){
    checkpoint();emit('change',graph())
  }
  sync()
}
function showMenu(e,content,count){
  const rect=host.value.getBoundingClientRect()
  const view=viewport(),next=content.kind==='next'
  const width=Math.min(next?246:190,rect.width-8)
  const height=Math.min(next?338:20+count*34,view.height)
  menu.value={...content,width,height,x:Math.max(4,Math.min(e.clientX-rect.left+3,view.width-width-4)),
    y:Math.max(view.top,Math.min(e.clientY-rect.top+3,rect.height-height-4))}
}
const nodeCommands=computed(()=>props.fixedTopology?{rename:'编辑节点名称',properties:'编辑属性'}:{rename:'编辑节点名称',properties:'编辑属性',copy:'复制节点',delete:'删除节点'})
const edgeCommands=computed(()=>props.fixedTopology?{source:'查看上游节点',target:'查看下游节点'}:{source:'查看上游节点',target:'查看下游节点',delete:'删除连线'})
function openContext({data,e}){
  if(data.type!=='operator')return
  select(data.id)
  showMenu(e,{kind:'context',id:data.id},Object.keys(nodeCommands.value).length)
}
function openEdgeContext({data,e}){
  if(!lf.getEdgeModelById(data.id))return
  select(data.id)
  emit('edit-properties','')
  showMenu(e,{kind:'edge',id:data.id},Object.keys(edgeCommands.value).length)
}
function edgeAction(command){
  const id=menu.value?.id
  menu.value=null
  const model=id&&lf.getEdgeModelById(id)
  if(!model)return
  if(command==='delete'){
    checkpoint()
    lf.deleteEdge(id)
    refreshPorts()
    checkpoint();sync();emit('change',graph());focus()
    return
  }
  const nodeId=command==='source'?model.sourceNodeId:model.targetNodeId
  editNode(nodeId)
}
async function nodeAction(command){
  const {id}=menu.value
  menu.value=null
  const m=lf.getNodeModelById(id)
  if(!m)return
  if(command==='delete'){remove(id);return}
  if(command==='properties'){editNode(id);return}
  if(command==='copy'){
    const vertical=tools.direction==='TB'
    const p=freePosition(m.x+(vertical?m.width+36:0),m.y+(vertical?0:m.height+36),m,vertical)
    const copy=lf.addNode(nodeData({...m.properties,...p}))
    select(copy.id);emit('change',graph());return
  }
  if(command==='rename')await renameNode(m)
}
async function renameNode(model){
  const group=model.type==='dynamic-group',label=group?'分组名称':'节点名称'
  const previous=group?model.text.value:model.properties.title||props.catalog[model.properties.op].label
  try{
    const {value}=await windowMessageBox.prompt(label,'编辑'+label,{inputValue:previous,
      inputValidator:v=>!!v?.trim()&&v.trim().length<=80||'请输入 1 至 80 个字符',confirmButtonText:'保存',cancelButtonText:'取消'})
    const title=value.trim()
    if(title===previous||lf?.getNodeModelById(model.id)!==model)return
    checkpoint()
    if(group)lf.updateText(model.id,title)
    else lf.setProperties(model.id,{title})
    checkpoint();emit('change',graph())
  }catch{/* 用户关闭改名窗口。 */}
}
function openNext({nodeModel,data,e}){
  if(props.fixedTopology||!nodeModel||!data.id.startsWith(nodeModel.id+'_out'))return
  const port=outputPorts({id:nodeModel.id,...nodeModel.properties},props.catalog,graph()).find(p=>anchorId(nodeModel.id,'out',p.id)===data.id)
  if(!port)return
  const options=Object.entries(props.catalog).filter(([op,s])=>{
    if(s.legacy||s.unavailable||!s.inputs.includes(port.type))return false
    if(port.type==='label_config'&&['train_model','train_regression'].includes(s.family))
      return (nodeModel.properties.params.task_type==='regression')===(s.family==='train_regression')
    return inputPorts(op,props.catalog).some(p=>(p.types||s.inputs).includes(port.type))
  })
  if(!options.length)return
  nextQuery.value=''
  showMenu(e,{kind:'next',id:nodeModel.id,port:port.id,type:port.type,options},options.length)
}
function freePosition(x,y,size,vertical){
  while(lf.graphModel.nodes.some(n=>!n.isGroup&&Math.abs(n.x-x)<(n.width+size.width)/2+12&&Math.abs(n.y-y)<(n.height+size.height)/2+12)){
    if(vertical)x+=size.width+36
    else y+=size.height+36
  }
  return {x,y}
}
function addNext(source,op,params,sourcePort='out',targetPort){
  const from=lf.getNodeModelById(source)
  const type=from&&outputPorts({id:from.id,...from.properties},props.catalog,graph()).find(p=>p.id===sourcePort)?.type
  if(!props.catalog[op].inputs.includes(type))return
  const size=nodeSize(),vertical=tools.direction==='TB'
  const pos=freePosition(from.x+(vertical?0:(from.width+size.width)/2+66),from.y+(vertical?(from.height+size.height)/2+66:0),size,vertical)
  const slot=inputPorts(op,props.catalog).find(p=>(!targetPort||p.id===targetPort)&&(p.types||props.catalog[op].inputs).includes(type))
  if(!slot)return
  const n=lf.addNode(nodeData({op,params,...pos}))
  lf.addEdge(edge(source,n.id,sourcePort,slot.id));emit('change',graph());editNode(n.id)
}
function chooseNext(op,targetPort){
  const {id,port,type}=menu.value
  const slots=inputPorts(op,props.catalog).filter(p=>(p.types||props.catalog[op].inputs).includes(type))
  if(!targetPort&&slots.length>1){menu.value={...menu.value,kind:'ports',op,slots};return}
  menu.value=null;emit('next-node',id,op,port,targetPort||slots[0].id)
}
function outside(e){if(!host.value?.parentElement?.contains(e.target)||!e.target.closest('.flow-next-menu'))menu.value=null}
function escape(e){
  if(e.key!=='Escape')return
  menu.value=null
  if(host.value?.contains(e.target)){if(tools.area)setArea(false);emit('edit-properties','')}
}
onMounted(()=>{
  const shortcut=(keys,name)=>({keys,callback:()=>{
    action(name)
    focus()
    return false
  }})
  const keyboard={enabled:!props.readOnly,shortcuts:[
    shortcut(['backspace','delete'],'delete'),shortcut(['ctrl+z','cmd+z'],'undo'),shortcut(['ctrl+y','cmd+y','ctrl+shift+z','cmd+shift+z'],'redo'),
    {keys:['ctrl+c','cmd+c'],callback:copySelection},{keys:['ctrl+v','cmd+v'],callback:pasteSelection}
  ]}
  lf=new LogicFlow({container:host.value,isSilentMode:props.readOnly,plugins:props.readOnly?[DynamicGroup]:[SelectionSelect,DynamicGroup,MiniMap],pluginsOptions:{dynamicGroup:{cascadeDeleteChildren:false,disallowEdgeConnectToGroup:true},miniMap:{width:160,height:100,showEdge:true,isShowHeader:false,isShowCloseIcon:false,leftPosition:8,bottomPosition:8}},grid:{size:14,type:'dot',config:{color:'var(--border)'}},background:{backgroundColor:'var(--soft)'},edgeType:tools.line,allowResize:!props.readOnly,adjustEdgeStartAndEnd:false,nodeTextEdit:false,edgeTextEdit:false,keyboard,multipleSelectKey:'shift',stopScrollGraph:true})
  lf.setZoomMiniSize(.25);lf.setZoomMaxSize(4)
  class Operator extends RectNodeModel{
    getData(){
      const data=super.getData()
      // 快照名称和运行状态由外部加载，不写入业务数据或撤销记录。
      delete data.properties.caption
      delete data.properties.runState
      delete data.properties.hasResults
      return data
    }
    setAttributes(){
      const size=nodeSize(this.properties)
      this.width=size.width;this.height=size.height;this.radius=0
      this.minWidth=144;this.minHeight=80
    }
    getDefaultAnchor(){
      const direction=this.properties.direction
      const editable=!props.readOnly&&!props.fixedTopology
      const anchors=(ports,side)=>ports.map((p,i)=>({
        ...portPosition(this,side,i,ports.length,direction),id:anchorId(this.id,side,p.id),side,edgeAddable:side==='out'&&editable,
        spacing:portSpacing(this,ports.length,direction),canAdd:side==='out'&&p.type!=='report'&&editable,
        label:p.label==='上游节点'?'输入':p.label,
        hint:[p.label+(p.multiple?'（可多接）':''),p.binding,side==='out'&&editable&&p.type!=='report'?'点击添加下游节点，或拖动连线':''].filter(Boolean).join(' · ')
      }))
      const ports=this.properties.ports||portsFor({id:this.id,...this.properties},props.initial)
      return [...anchors(ports.inputs,'in'),...anchors(ports.outputs,'out')]
    }
    getConnectedSourceRules(){
      this.sourceRules=[{message:'请从输出端连接兼容的输入端，避免重复连接或环路',validate:(s,t,a,b)=>
        !props.fixedTopology && a?.id.startsWith(s.id+'_out') && b?.id.startsWith(t.id+'_in') && !connectionError(graph(),props.catalog,s.id,t.id,portId(a.id,s.id,'out'),portId(b.id,t.id,'in'))}]
      return this.sourceRules
    }
    getNodeStyle(){
      const spec=props.catalog[this.properties.op]
      const {color}=categoryStyle(categoryName(spec))
      return {...super.getNodeStyle(),fill:'var(--surface)',stroke:this.isSelected?'var(--accent-text)':this.isHovered?color:'var(--border)',
        strokeWidth:this.isSelected?2.25:this.isHovered?1.75:1.25}
    }
    getTextStyle(){return {...super.getTextStyle(),color:'var(--text)',fontSize:13}}
  }
  class OperatorView extends RectNode{
    getAnchorShape(a){
      const {color}=categoryStyle(categoryName(props.catalog[this.props.model.properties.op]))
      const add=a.canAdd&&a.spacing>=15
      return h('g',{'data-port':a.id},h('title',{},a.hint),h('circle',{cx:a.x,cy:a.y,r:Math.min(9,a.spacing/2),fill:'transparent'}),
        h('circle',{cx:a.x,cy:a.y,r:add?7:Math.min(4,a.spacing/3),fill:add?'var(--accent-text)':'var(--surface)',stroke:add?'var(--surface)':color,strokeWidth:1.5}),
        add&&h('path',{d:`M${a.x-3.5} ${a.y}h7M${a.x} ${a.y-3.5}v7`,stroke:'var(--surface)',strokeWidth:1.4}))
    }
    getShape(){
      const m=this.props.model,{op,params}=m.properties,spec=props.catalog[op]
      const category=categoryName(spec),iconKey=icons[category]?category:'other'
      const label=operatorTitle(op,spec),title=m.properties.title||label
      const summary=cardSummary(m.properties,spec,m.properties.caption||sourceName(params),props.models)
      const detail=m.properties.title&&title!==label?label+' · '+summary:summary
      const color=icons[iconKey].color
      const vertical=m.properties.direction==='TB',left=m.x-m.width/2,top=m.y-m.height/2
      const anchors=m.getDefaultAnchor(),{runState,hasResults}=m.properties
      // 单端口通过悬浮提示展示名称。多端口在各自一侧预留空间，不覆盖正文。
      const sideChars=Math.max(2,Math.min(6,Math.floor((m.width-138)/22)))
      const labels=new Map()
      function inset(side){
        const ports=anchors.filter(a=>a.side===side)
        if(ports.length<2||ports[0].spacing<12)return vertical?5:13
        const limit=vertical?Math.floor((ports[0].spacing-4)/11):sideChars
        for(const a of ports)labels.set(a.id,portLabel(a.label,limit))
        if(vertical)return 18
        return 14+Math.max(...ports.map(a=>labels.get(a.id).length))*11
      }
      const start=inset('in'),end=inset('out')
      const width=m.width-(vertical?24:start+end),height=m.height-(vertical?start+end:10)
      const compact=height<61,hasBadge=hasResults||runState
      const resultLabel='查看'+title+'的运行结果'
      return h('g',{'data-flow-node':m.id,'data-flow-category':category,'data-run-state':runState||undefined,
        'data-result-link':props.readOnly&&hasResults?'true':undefined,'data-selected':m.isSelected?'true':undefined},super.getShape(),
        h('title',{},[category,title,detail,runState,hasResults?'可查看运行结果':''].filter(Boolean).join(' · ')),
        h('foreignObject',{x:left+(vertical?12:start),y:top+(vertical?start:5),width,height,pointerEvents:'none'},
          h('div',{xmlns:'http://www.w3.org/1999/xhtml',className:compact?'flow-node-info compact':'flow-node-info',style:{'--category-color':color}},
            h('div',{className:'flow-node-head'},
              h('span',{className:'flow-node-icon'},
                h('svg',{width:15,height:15,'aria-hidden':'true'},h('use',{href:'#'+iconPrefix+iconKey,width:15,height:15}))),
              (!hasBadge||width>=118)&&h('span',{className:'flow-node-category'},category),
              hasResults?h('button',{type:'button',className:'flow-node-result',title:resultLabel,'aria-label':resultLabel,
                onPointerDown:e=>e.stopPropagation(),onPointerUp:e=>e.stopPropagation(),onClick:e=>{e.stopPropagation();showResults(m.id)}},
                width<140?'结果 ›':'查看结果 ›')
                :runState&&h('span',{className:'flow-node-state'},runState)),
            h('strong',{className:'flow-node-name'},title),
            h('span',{className:'flow-node-detail'},detail))),
        ...anchors.map(a=>{
          const input=a.side==='in'
          return h('g',{'data-flow-port':a.id},h('title',{},a.hint),
            h('circle',{cx:a.x,cy:a.y,r:Math.min(4,a.spacing/3),stroke:color,strokeWidth:1.5,fill:input?'var(--surface)':color}),
            labels.get(a.id)&&h('text',{x:a.x+(vertical?0:input?9:-9),y:a.y+(vertical?(input?14:-6):4),
              textAnchor:vertical?'middle':input?'start':'end',fontSize:11,fill:'var(--muted)'},labels.get(a.id)))
        }))
    }
  }
  lf.register({type:'operator',view:OperatorView,model:Operator})
  const line={stroke:'var(--muted)',strokeWidth:1.5}
  lf.setTheme({polyline:line,line,bezier:line,edgeAnimation:{stroke:'var(--accent-text)',strokeDasharray:'8 4',strokeDashoffset:'12px',animationDuration:'.9s'},anchor:{r:5,fill:'var(--surface)',stroke:'var(--accent-text)'},outline:{stroke:'var(--accent-text)'},resizeControl:{width:7,height:7,fill:'var(--surface)',stroke:'var(--accent-text)'},arrow:{offset:7,verticalLength:4}})
  // 首次显示和后续尺寸变化都由 ResizeObserver 按实际可用空间适配。
  render(props.initial,true,false)
  styleCanvas()
  observer=new ResizeObserver(([{contentRect:{width,height}}])=>{
    if(!width||!height)return
    lf.resize(width,height)
    fit()
  })
  observer.observe(host.value)
  lf.on('graph:transform',()=>{tools.zoom=Math.round(lf.getTransform().SCALE_X*100);menu.value=null})
  if(props.readOnly){
    lf.updateEditConfig({isSilentMode:true,stopMoveGraph:false,stopZoomGraph:false})
    lf.on('node:click',({data})=>{
      if(data.type!=='operator')return
      if(props.inspectable)emit('inspect',data.id)
      else showResults(data.id)
    })
    return
  }
  lf.on('edge:click,blank:click,selection:selected',()=>queueMicrotask(sync))
  lf.on('blank:click,edge:click',()=>emit('edit-properties',''))
  lf.on('node:click,node:dbclick',({data})=>{
    if(sync()===data.id){emit('edit-properties',data.id);ensureVisible(data.id)}
  })
  lf.on('node:dbclick',({data})=>{
    if(data.type==='dynamic-group')renameNode(lf.getNodeModelById(data.id))
  })
  lf.on('node:contextmenu',openContext)
  lf.on('edge:contextmenu',openEdgeContext)
  let gesture=null
  lf.on('anchor:mousedown',({e})=>{gesture={x:e.clientX,y:e.clientY,moved:false}})
  lf.on('anchor:drag',({e})=>{if(gesture&&Math.hypot(e.clientX-gesture.x,e.clientY-gesture.y)>4)gesture.moved=true})
  lf.on('anchor:click,anchor:dragend',payload=>{if(!gesture?.moved&&!payload.edgeModel)openNext(payload)})
  lf.on('edge:add',({data})=>{
    if(data.properties?.input_order!=null)return
    const target=lf.getNodeModelById(data.targetNodeId)
    const port=portId(data.targetAnchorId,data.targetNodeId,'in')
    if(!props.catalog[target?.properties.op]?.input_ports?.some(p=>p.id===port&&p.multiple))return
    const siblings=lf.graphModel.edges.filter(e=>e.targetNodeId===data.targetNodeId&&e.targetAnchorId===data.targetAnchorId)
    lf.setProperties(data.id,{input_order:1+Math.max(0,...siblings.map(e=>e.properties?.input_order||0))})
  })
  lf.on('connection:not-allowed',({msg})=>emit('error',msg))
  lf.on('node:drop,node:delete,edge:add,edge:delete,history:change',queueGraphChange)
  document.addEventListener('pointerdown',outside);document.addEventListener('keydown',escape)
})
onBeforeUnmount(()=>{document.removeEventListener('pointerdown',outside);document.removeEventListener('keydown',escape);observer?.disconnect();lf?.destroy();lf=null})
defineExpose({snapshot:graph,render,fit,focus,add,drop,update,remove,inputs,ruleInputs,select,reveal,point,tools,action,addNext})
</script>
<template>
  <svg class="flow-icon-defs" width="0" height="0" aria-hidden="true"><defs>
    <symbol v-for="(style,category) in icons" :id="iconPrefix+category" :key="category" viewBox="0 0 24 24">
      <component :is="style.icon" width="24" height="24"/>
    </symbol>
  </defs></svg>
  <div ref="host" class="flow-surface" :class="{inspectable}" aria-label="流程节点与连线" @dragover.prevent @drop.prevent="!readOnly && drop($event)" @pointerup="tools.area && requestSelectionSync()"/>
  <div v-if="menu" class="flow-next-menu" role="menu" :aria-label="menu.kind==='context'?'节点操作':menu.kind==='edge'?'连线操作':menu.kind==='ports'?'选择输入参数':'新增下一个节点'" :style="{left:menu.x+'px',top:menu.y+'px',width:menu.width+'px',maxHeight:menu.height+'px'}">
    <template v-if="menu.kind==='context'"><button v-for="(label,command) in nodeCommands" :key="command" role="menuitem" @click="nodeAction(command)">{{label}}</button></template>
    <template v-else-if="menu.kind==='edge'"><button v-for="(label,command) in edgeCommands" :key="command" role="menuitem" @click="edgeAction(command)">{{label}}</button></template>
    <template v-else-if="menu.kind==='ports'">
      <button type="button" role="menuitem" @click="menu.kind='next'">‹ 返回节点列表</button>
      <strong>连接到{{catalog[menu.op].label}}</strong>
      <button v-for="p in menu.slots" :key="p.id" role="menuitem" :title="p.binding" @click="chooseNext(menu.op,p.id)">{{p.label}}</button>
    </template>
    <template v-else>
      <div class="flow-next-search">
        <strong>新增下一个节点</strong>
        <el-input v-model="nextQuery" size="small" :prefix-icon="Search" clearable placeholder="搜索可连接的节点" aria-label="搜索可连接的节点"/>
      </div>
      <div class="flow-next-list">
        <section v-for="[name,items] in nextOptions" :key="name">
          <strong><el-icon :style="{color:categoryStyle(name).color}"><component :is="categoryStyle(name).icon"/></el-icon>{{name}}</strong>
          <button v-for="{op,spec} in items" :key="op" role="menuitem" :title="spec.guide?.purpose" @click="chooseNext(op)">
            {{operatorTitle(op,spec)}}<el-icon aria-hidden="true"><ArrowRight/></el-icon>
          </button>
        </section>
        <strong v-if="!nextOptions.length" role="status">未找到匹配的节点</strong>
      </div>
    </template>
  </div>
</template>
<style scoped>
.flow-surface{height:100%;width:100%;min-width:0;min-height:0;background:var(--soft)}
.flow-surface :deep(.lf-graph){background:var(--soft)}
.flow-surface :deep(.lf-node-text){font-family:var(--app-font)}
.flow-surface :deep(.lf-mini-map){background:var(--surface);border:1px solid var(--border);box-shadow:0 2px 10px var(--shadow)}
.flow-surface :deep(.lf-mini-map-graph){background:var(--soft)}
.flow-surface :deep(.lf-minimap-viewport){box-sizing:border-box;border:2px solid var(--accent-text);background:color-mix(in srgb,var(--accent-text) 9%,transparent);box-shadow:0 0 0 180px color-mix(in srgb,var(--text) 26%,transparent)}
.flow-icon-defs{position:absolute;pointer-events:none}
.flow-surface :deep([data-flow-node]>rect:first-child){filter:drop-shadow(0 2px 3px var(--shadow))}
.flow-surface :deep([data-result-link="true"]),.flow-surface.inspectable :deep([data-flow-node]){cursor:pointer}
.flow-surface :deep([data-run-state="运行中"]>rect:first-child){stroke:var(--accent);stroke-width:2px}
.flow-surface :deep([data-run-state="失败"]>rect:first-child){stroke:var(--danger);stroke-width:2px}
.flow-surface :deep(.flow-node-info){display:flex;flex-direction:column;justify-content:center;gap:4px;width:100%;height:100%;overflow:hidden;font-family:var(--app-font);text-align:left}
.flow-surface :deep(.flow-node-head){display:flex;align-items:center;gap:5px;min-width:0;line-height:16px;font-size:12px;color:color-mix(in srgb,var(--category-color) 62%,var(--text))}
.flow-surface :deep(.flow-node-icon){flex:none;display:grid;place-items:center;width:22px;height:22px;background:color-mix(in srgb,var(--category-color) 13%,var(--surface))}
.flow-surface :deep(.flow-node-icon svg){fill:currentColor}
.flow-surface :deep(.flow-node-state),.flow-surface :deep(.flow-node-result){margin-left:auto;padding:2px 4px;white-space:nowrap;line-height:16px;font-size:11px;color:var(--muted);background:var(--soft)}
.flow-surface :deep(.flow-node-result){border:0;pointer-events:auto;color:var(--accent-text);background:var(--accent-soft);cursor:pointer}
.flow-surface :deep(.flow-node-result:is(:hover,:focus-visible)){text-decoration:underline;outline-offset:-1px}
.flow-surface :deep([data-run-state="运行中"] .flow-node-state){background:var(--accent-soft);color:var(--accent-text)}
.flow-surface :deep([data-run-state="已完成"] .flow-node-state){color:var(--success);background:var(--success-bg)}
.flow-surface :deep([data-run-state="失败"] .flow-node-state){color:var(--danger);background:var(--danger-bg)}
.flow-surface :deep(.flow-node-category),.flow-surface :deep(.flow-node-name),.flow-surface :deep(.flow-node-detail){max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.flow-surface :deep(.flow-node-name){color:var(--text);font-size:15px;line-height:19px}
.flow-surface :deep(.flow-node-detail){color:var(--muted);font-size:12px;line-height:16px}
.flow-surface :deep(.flow-node-info.compact){gap:0}
.flow-surface :deep(.compact .flow-node-icon){width:16px;height:16px}
.flow-surface :deep(.compact .flow-node-name){line-height:15px;font-size:13px}
.flow-surface :deep(.compact .flow-node-detail){line-height:13px;font-size:11px}
.flow-surface :deep(.compact .flow-node-state),.flow-surface :deep(.compact .flow-node-result){padding-block:0}
.flow-next-menu{box-sizing:border-box;position:absolute;z-index:9;background:var(--surface);border:1px solid var(--border);padding:6px;overflow:auto;box-shadow:0 4px 16px var(--shadow);display:flex;flex-direction:column}
.flow-next-menu strong{display:flex;align-items:center;gap:6px;padding:5px 8px;color:var(--muted);font-size:12px}
.flow-next-menu button{display:flex;align-items:center;justify-content:space-between;gap:6px;width:100%;border:0;background:transparent;color:var(--text);text-align:left;font-size:13px;min-height:32px;padding:5px 8px;cursor:pointer;overflow-wrap:anywhere}
.flow-next-menu button:is(:hover,:focus-visible){background:var(--accent-soft);color:var(--accent-text);outline-offset:-2px}
.flow-next-menu button .el-icon{flex:none;color:var(--muted);font-size:11px}
.flow-next-search{padding:0 3px 6px}
.flow-next-search strong{color:var(--text);font-size:13px;padding:4px 0 8px}
.flow-next-list{min-height:0;overflow:auto;overscroll-behavior:contain}
.flow-next-list section strong{background:var(--soft)}
</style>
