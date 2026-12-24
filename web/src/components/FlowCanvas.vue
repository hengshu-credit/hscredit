<script setup>
import {useDatasetLabels} from '../dataset-labels'
import {nextTick,onBeforeUnmount,onMounted,reactive,ref,useId,watch} from 'vue'
import LogicFlow,{RectNode,RectNodeModel,h} from '@logicflow/core'
import '@logicflow/core/dist/index.css'
import {MiniMap,SelectionSelect,DynamicGroup} from '@logicflow/extension'
import '@logicflow/extension/dist/index.css'
import {readDraft,writeDraft} from '../form-drafts'
import {arrangeNodes,canvasFragment,connectionError,frameMethod,clone,groupingSelection,groupSelection,inputPorts,nodeSize,nodeSummary,normalizeCanvas,outputPorts,portPosition,portSpacing,removeCanvasNodes,selectionPositions} from '../flow-graph'
import {categoryName,categoryStyle,flowCategories,fallbackCategory} from '../flow-categories'
import {routePolylines} from '../flow-routing'
import {windowMessageBox} from '../window-message-box'
const props=defineProps({initial:Object,catalog:Object,sourceNames:Object,models:Object,readOnly:Boolean,nodeStates:Object,running:Boolean})
const iconPrefix=useId()+'-flow-icon-'
const icons={...flowCategories,other:fallbackCategory}
const emit=defineEmits(['change','select','edit-properties','error','palette-drop','next-node'])
const host=ref(null)
const menu=ref(null)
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
  return props.sourceNames?.[params.dataset_id+'/'+params.revision]||bindingLabel(null,{id:params.dataset_id,revision:params.revision},'')
}
function fitLabel(text,limit){return text.length>limit?text.slice(0,limit-1)+'…':text}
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
  sync();if(fitContent)nextTick(fit)
}
function viewport(){
  const rect=host.value.getBoundingClientRect()
  const toolbar=host.value.closest('.flow-board')?.querySelector('.flow-view-controls')?.getBoundingClientRect()
  const top=toolbar?toolbar.bottom-rect.top+12:12
  const height=Math.max(1,rect.height-top-12)
  return {width:rect.width,height,top,center:point({clientX:rect.left+rect.width/2,clientY:rect.top+top+height/2})}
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
function syncEdgeAnimation(operators){
  for(const link of lf.graphModel.edges){
    const active=props.nodeStates
      ? props.running && props.nodeStates[link.targetNodeId]!=='已完成'
      : tools.grid.animateEdges && (operators.has(link.sourceNodeId)||operators.has(link.targetNodeId))
    if(active!==link.isAnimation){
      if(active)lf.openEdgeAnimation(link.id)
      else lf.closeEdgeAnimation(link.id)
    }
  }
}
function syncExecution(){
  if(!lf||!props.nodeStates)return
  for(const model of lf.graphModel.nodes){
    if(model.type==='operator' && model.properties.runState!==props.nodeStates[model.id])
      lf.setProperties(model.id,{runState:props.nodeStates[model.id]})
  }
  syncEdgeAnimation()
}
watch([()=>props.nodeStates,()=>props.running],syncExecution)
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
function editNode(id){select(id);emit('edit-properties',id)}
function point(e){return lf.getPointByClient(e.clientX,e.clientY).canvasOverlayPosition}
function add(op,params,event,title,rule_inputs){
  const center=viewport().center
  const pos=event?point(event):freePosition(center.x,center.y,nodeSize(),tools.direction==='TB')
  const n=lf.addNode(nodeData({op,params,title,rule_inputs,...pos}))
  if(!event&&(pos.x!==center.x||pos.y!==center.y))lf.focusOn(n.id)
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
  const selected=lf.getSelectElements(true).nodes.map(node=>node.id)
  clipboard=selected.length?{fragment:canvasFragment(graph(),selected),selected,offset:0}:null
  return false
}
function pasteSelection(){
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
  if(!lf)return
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
    refreshSourceNames()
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
  menu.value={...content,x:Math.max(0,Math.min(e.clientX-rect.left+3,rect.width-196)),y:Math.max(0,Math.min(e.clientY-rect.top+3,rect.height-Math.min(280,38+count*30)))}
}
function openContext({data,e}){
  if(data.type!=='operator')return
  select(data.id)
  showMenu(e,{kind:'context',id:data.id},4)
}
function openEdgeContext({data,e}){
  if(!lf.getEdgeModelById(data.id))return
  select(data.id)
  emit('edit-properties','')
  showMenu(e,{kind:'edge',id:data.id},3)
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
  editNode(nodeId);lf.focusOn(nodeId)
}
async function nodeAction(command){
  const {id}=menu.value
  menu.value=null
  const m=lf.getNodeModelById(id)
  if(!m)return
  if(command==='delete'){remove(id);return}
  if(command==='properties'){select(id);emit('edit-properties',id);return}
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
  if(!nodeModel||!data.id.startsWith(nodeModel.id+'_out'))return
  const port=outputPorts({id:nodeModel.id,...nodeModel.properties},props.catalog,graph()).find(p=>anchorId(nodeModel.id,'out',p.id)===data.id)
  if(!port)return
  const options=Object.entries(props.catalog).filter(([,op])=>!op.legacy&&!op.unavailable&&op.inputs.includes(port.type))
  if(!options.length)return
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
  lf.addEdge(edge(source,n.id,sourcePort,slot.id));emit('change',graph());editNode(n.id);lf.focusOn(n.id)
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
      // 数据集名称由异步快照提供，加载名称不应占用一次撤销。
      delete data.properties.caption
      return data
    }
    setAttributes(){
      const size=nodeSize(this.properties)
      this.width=size.width;this.height=size.height;this.radius=0
      this.minWidth=144;this.minHeight=80
    }
    getDefaultAnchor(){
      const direction=this.properties.direction
      const anchors=(ports,side)=>ports.map((p,i)=>({
        ...portPosition(this,side,i,ports.length,direction),id:anchorId(this.id,side,p.id),side,edgeAddable:side==='out',
        spacing:portSpacing(this,ports.length,direction),
        label:p.label==='上游节点'?'输入':p.label,hint:p.label+(p.multiple?'（可多接）':'')+' · '+p.binding
      }))
      const ports=this.properties.ports||portsFor({id:this.id,...this.properties},props.initial)
      return [...anchors(ports.inputs,'in'),...anchors(ports.outputs,'out')]
    }
    getConnectedSourceRules(){
      this.sourceRules=[{message:'请从输出端连接兼容的输入端，避免重复连接或环路',validate:(s,t,a,b)=>
        a?.id.startsWith(s.id+'_out') && b?.id.startsWith(t.id+'_in') && !connectionError(graph(),props.catalog,s.id,t.id,portId(a.id,s.id,'out'),portId(b.id,t.id,'in'))}]
      return this.sourceRules
    }
    getNodeStyle(){
      const active=this.isSelected||this.isHovered
      const spec=props.catalog[this.properties.op]
      const {color}=categoryStyle(categoryName(spec))
      return {...super.getNodeStyle(),fill:`color-mix(in srgb,${color} 10%,var(--surface))`,
        stroke:active?color:`color-mix(in srgb,${color} 60%,var(--surface))`,strokeWidth:active?2.5:1.5}
    }
    getTextStyle(){return {...super.getTextStyle(),color:'var(--text)',fontSize:13}}
  }
  class OperatorView extends RectNode{
    getAnchorShape(a){
      const {color}=categoryStyle(categoryName(props.catalog[this.props.model.properties.op]))
      return h('g',{'data-port':a.id},h('title',{},a.hint),h('circle',{cx:a.x,cy:a.y,r:Math.min(9,a.spacing/2),fill:'transparent'}),
        h('circle',{cx:a.x,cy:a.y,r:Math.min(4,a.spacing/3),fill:'var(--surface)',stroke:color,strokeWidth:1.5}))
    }
    getShape(){
      const m=this.props.model,{op,params}=m.properties,spec=props.catalog[op]
      const category=categoryName(spec),iconKey=icons[category]?category:'other'
      const title=m.properties.title||spec.label
      const summary=nodeSummary(m.properties,spec,m.properties.caption||sourceName(params),props.models)
      const detail=m.properties.title&&title!==spec.label?spec.label+' · '+summary:summary
      const color=icons[iconKey].color
      const vertical=m.properties.direction==='TB',left=m.x-m.width/2,top=m.y-m.height/2
      const anchors=m.getDefaultAnchor()
      // 标签占用两侧（纵向为上下）的独立空间，缩放或增减端口不会覆盖节点正文。
      const sideChars=Math.min(6,Math.max(2,Math.floor((m.width-108)/20)))
      function inset(side){
        const ports=anchors.filter(a=>a.side===side&&a.spacing>=12)
        if(!ports.length)return 10
        if(vertical)return 17
        return 12+Math.min(sideChars,Math.max(...ports.map(a=>a.label.length)))*10
      }
      const start=inset('in'),end=inset('out')
      return h('g',{'data-flow-node':m.id,'data-flow-category':category,'data-run-state':m.properties.runState},super.getShape(),
        h('title',{},[category,title,detail].join(' · ')),
        h('rect',{x:left,y:top,width:5,height:m.height,fill:color}),
        h('foreignObject',{x:left+(vertical?10:start),y:top+(vertical?start:4),
          width:m.width-(vertical?20:start+end),height:m.height-(vertical?start+end:8),pointerEvents:'none'},
          h('div',{xmlns:'http://www.w3.org/1999/xhtml',className:vertical&&m.height<90?'flow-node-info compact':'flow-node-info',style:{'--category-color':color}},
            h('span',{className:'flow-node-category'},
              h('svg',{width:13,height:13,'aria-hidden':'true'},h('use',{href:'#'+iconPrefix+iconKey,width:13,height:13})),
              h('span',{},m.properties.runState||category)),
            h('strong',{className:'flow-node-name'},title),
            h('span',{className:'flow-node-detail'},detail))),
        ...anchors.map(a=>{
          const input=a.side==='in'
          const limit=vertical?Math.floor((a.spacing-4)/10):sideChars
          return h('g',{'data-flow-port':a.id},h('title',{},a.hint),h('circle',{cx:a.x,cy:a.y,r:Math.min(3.5,a.spacing/3),stroke:color,fill:'var(--surface)'}),
            a.spacing>=12&&limit>0&&h('text',{x:a.x+(vertical?0:input?9:-9),y:a.y+(vertical?(input?14:-7):3),
              textAnchor:vertical?'middle':input?'start':'end',fontSize:10,fill:'var(--muted)'},fitLabel(a.label,limit)))
        }))
    }
  }
  lf.register({type:'operator',view:OperatorView,model:Operator})
  lf.setTheme({polyline:{stroke:'var(--muted)',strokeWidth:1.5},edgeAnimation:{stroke:'var(--accent-text)',strokeDasharray:'8 4',strokeDashoffset:'12px',animationDuration:'.9s'},anchor:{r:5,fill:'var(--surface)',stroke:'var(--accent-text)'},outline:{stroke:'var(--accent-text)'},resizeControl:{width:7,height:7,fill:'var(--surface)',stroke:'var(--accent-text)'},arrow:{offset:7,verticalLength:4}})
  // 首次显示和后续尺寸变化都由 ResizeObserver 按实际可用空间适配。
  render(props.initial,true,false)
  syncExecution()
  styleCanvas()
  observer=new ResizeObserver(([{contentRect:{width,height}}])=>{
    if(!width||!height)return
    lf.resize(width,height)
    fit()
  })
  observer.observe(host.value)
  if(props.readOnly){
    lf.updateEditConfig({isSilentMode:true,stopMoveGraph:false,stopZoomGraph:false})
    return
  }
  lf.on('edge:click,blank:click,selection:selected',()=>queueMicrotask(sync))
  lf.on('blank:click,edge:click',()=>emit('edit-properties',''))
  lf.on('node:click,node:dbclick',({data})=>{
    if(sync()===data.id)emit('edit-properties',data.id)
  })
  lf.on('node:dbclick',({data})=>{
    if(data.type==='dynamic-group')renameNode(lf.getNodeModelById(data.id))
  })
  lf.on('node:contextmenu',openContext)
  lf.on('edge:contextmenu',openEdgeContext)
  lf.on('graph:transform',()=>{tools.zoom=Math.round(lf.getTransform().SCALE_X*100);menu.value=null})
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
defineExpose({snapshot:graph,render,fit,focus,add,update,remove,inputs,ruleInputs,select,point,tools,action,addNext})
</script>
<template>
  <svg class="flow-icon-defs" width="0" height="0" aria-hidden="true"><defs>
    <symbol v-for="(style,category) in icons" :id="iconPrefix+category" :key="category" viewBox="0 0 24 24">
      <component :is="style.icon" width="24" height="24"/>
    </symbol>
  </defs></svg>
  <div ref="host" class="flow-surface" aria-label="流程节点与连线" @dragover.prevent @drop.prevent="!readOnly && drop($event)" @pointerup="tools.area && requestSelectionSync()"/>
  <div v-if="menu" class="flow-next-menu" role="menu" :aria-label="menu.kind==='context'?'节点操作':menu.kind==='edge'?'连线操作':menu.kind==='ports'?'选择输入参数':'新增下一个节点'" :style="{left:menu.x+'px',top:menu.y+'px'}">
    <template v-if="menu.kind==='context'"><button v-for="(label,command) in {rename:'编辑节点名称',properties:'编辑属性',copy:'复制节点',delete:'删除节点'}" :key="command" role="menuitem" @click="nodeAction(command)">{{label}}</button></template>
    <template v-else-if="menu.kind==='edge'"><button v-for="(label,command) in {source:'查看上游节点',target:'查看下游节点',delete:'删除连线'}" :key="command" role="menuitem" @click="edgeAction(command)">{{label}}</button></template>
    <template v-else-if="menu.kind==='ports'"><strong>连接到输入参数</strong><button v-for="p in menu.slots" :key="p.id" role="menuitem" @click="chooseNext(menu.op,p.id)">{{p.label}} · {{p.binding}}</button></template>
    <template v-else><strong>新增下一个节点</strong><button v-for="[op,s] in menu.options" :key="op" role="menuitem" @click="chooseNext(op)">{{s.label}}</button></template>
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
.flow-surface :deep(.flow-node-info){display:flex;flex-direction:column;align-items:center;justify-content:center;gap:2px;width:100%;height:100%;overflow:hidden;font-family:var(--app-font);text-align:center}
.flow-surface :deep(.flow-node-category){display:inline-flex;align-items:center;gap:4px;max-width:100%;padding:1px 5px;border-radius:3px;background:color-mix(in srgb,var(--category-color) 16%,var(--surface));color:color-mix(in srgb,var(--category-color) 63%,var(--text));font-size:var(--font-caption);line-height:14px}
.flow-surface :deep([data-run-state="运行中"] .flow-node-category){background:var(--accent);color:white}
.flow-surface :deep([data-run-state="运行中"]>rect:first-child){stroke:var(--accent);stroke-width:3px}
.flow-surface :deep([data-run-state="已完成"] .flow-node-category){color:var(--el-color-success-dark-2);background:var(--el-color-success-light-9)}
.flow-surface :deep([data-run-state="失败"] .flow-node-category){color:var(--el-color-danger);background:var(--el-color-danger-light-9)}
.flow-surface :deep(.flow-node-info.compact){gap:0}.flow-surface :deep(.compact .flow-node-category){padding-block:0}
.flow-surface :deep(.flow-node-category svg){flex:none;fill:currentColor}
.flow-surface :deep(.flow-node-category span),.flow-surface :deep(.flow-node-name),.flow-surface :deep(.flow-node-detail){max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.flow-surface :deep(.flow-node-name){color:var(--text);font-size:14px;line-height:17px}
.flow-surface :deep(.flow-node-detail){color:var(--muted);font-size:var(--font-caption);line-height:14px}
.flow-next-menu{position:absolute;z-index:9;background:var(--surface);border:1px solid var(--border);padding:6px;width:186px;max-height:280px;overflow:auto;box-shadow:0 4px 16px var(--shadow)}
.flow-next-menu strong{display:block;padding:5px 8px;color:var(--muted);font-size:12px}.flow-next-menu button{width:100%;border:0;background:transparent;color:var(--text);text-align:left;font-size:13px;height:30px;padding-inline:8px}.flow-next-menu button:hover{background:var(--accent-soft);color:var(--accent-text)}
</style>
