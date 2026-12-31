import {computed, reactive, ref, watch} from 'vue'

const limit = {type:'integer', minimum:0, description:'最大读取行数，0 表示读取全部'}
const fieldList = {type:'array', items:{type:'string'}}
const jsonObject = {type:'object'}
const schema = (required, properties) => ({type:'object',required:[required],properties,additionalProperties:false})
export const databases = {
  mysql:{label:'MySQL / MariaDB', port:3306},
  starrocks:{label:'StarRocks', port:9030},
  clickhouse:{label:'ClickHouse', port:8123},
  hive:{label:'Hive', port:10000},
  impala:{label:'Impala', port:21050},
  oracle:{label:'Oracle', hideDatabase:true},
  maxcompute:{label:'MaxCompute', databaseLabel:'项目名', required:true},
  mongodb:{
    label:'MongoDB', port:27017, required:true, format:'JSON',
    hint:'填写集合名 collection。可用 filter 筛选，projection 选择字段，sort 排序，skip 和 limit 控制范围。',
    example:'{\n  "collection": "customers",\n  "filter": {"score": {"$gte": 600}},\n  "projection": {"_id": 0, "customer_id": 1, "score": 1},\n  "limit": 100\n}',
    dictionary:'{\n  "collection": "field_dictionary",\n  "projection": {"_id": 0, "field_name": 1, "cn_name": 1}\n}',
    schema:schema('collection',{collection:{type:'string',minLength:1},filter:jsonObject,projection:{oneOf:[jsonObject,fieldList]},
      sort:{type:'array',items:{type:'array',items:[{type:'string'},{enum:[1,-1]}],minItems:2,maxItems:2}},
      skip:{type:'integer',minimum:0},limit}),
  },
  redis:{
    label:'Redis', port:6379, databaseLabel:'数据库编号', database:'0', format:'JSON',
    hint:'keys 为字符串键列表，结果包含「键」「值」两列。如需展开 JSON 对象字段，请设置 decode_json 为 true。',
    example:'{\n  "keys": ["customer:1", "customer:2"]\n}',
    dictionary:'{\n  "keys": ["age_year", "loan_amt"]\n}',
    schema:schema('keys',{keys:{...fieldList,minItems:1},decode_json:{type:'boolean'}}),
  },
  elasticsearch:{
    label:'Elasticsearch', port:9200, hideDatabase:true, format:'JSON',
    hint:'index 支持索引名或模式。可用 query 填写 Query DSL，_source 选择字段，sort 排序，limit 限制行数。',
    example:'{\n  "index": "customers",\n  "query": {"match_all": {}},\n  "_source": ["customer_id", "score"],\n  "limit": 100\n}',
    dictionary:'{\n  "index": "field_dictionary",\n  "_source": ["field_name", "cn_name"]\n}',
    schema:schema('index',{index:{type:'string',minLength:1},query:jsonObject,_source:fieldList,sort:{type:'array'},limit}),
  },
  neo4j:{
    label:'Neo4j', port:7687, databaseHint:'留空使用账号默认库', format:'Cypher',
    example:'MATCH (c:Customer)\nRETURN c.id AS customer_id, c.score AS score\nLIMIT 100',
    dictionary:'MATCH (f:Field)\nRETURN f.name AS field_name, f.label AS cn_name',
  },
  nebula:{
    label:'NebulaGraph', port:9669, databaseLabel:'图空间名', required:true, format:'nGQL',
    example:'MATCH (c:customer)\nRETURN id(c) AS customer_id, c.customer.score AS score\nLIMIT 100',
    dictionary:'MATCH (f:field)\nRETURN f.field.name AS field_name, f.field.label AS cn_name\nLIMIT 10000',
  },
  arangodb:{
    label:'ArangoDB', port:8529, databaseHint:'留空使用 _system', format:'AQL',
    example:'FOR c IN customers\n  LIMIT 100\n  RETURN {customer_id: c._key, score: c.score}',
    dictionary:'FOR f IN field_dictionary\n  RETURN {field_name: f.name, cn_name: f.label}',
  },
}

export const sqlEngines = Object.keys(databases).filter(key=>!databases[key].format)
export const noSqlGroups = {
  '文档、键值与搜索':['mongodb','redis','elasticsearch'],
  '图数据库':['neo4j','nebula','arangodb'],
}

function queryError(engine, text) {
  if (!databases[engine].schema || !text.trim()) return ''
  let input
  try { input = JSON.parse(text) } catch { return '请检查查询条件的 JSON 格式' }
  if (!input || typeof input!=='object' || Array.isArray(input)) return '请填写 JSON 对象'
  if (engine==='redis') {
    if (!Array.isArray(input.keys) || !input.keys.length || input.keys.some(key=>typeof key!=='string'||!key.length))
      return 'keys 必须是非空的字符串键列表'
  } else {
    const field = engine==='mongodb'?'collection':'index'
    if (typeof input[field]!=='string' || !input[field].trim()) return '请填写 '+(field==='collection'?'集合名 collection':'索引名 index')
  }
  return ''
}

// 切换数据库时保留各自的查询草稿。连接凭据不在引擎之间复用，也不写入草稿或流程。
export function useDatabaseImport() {
  const engine = ref('mysql'), queries = reactive({})
  const config = computed(()=>databases[engine.value])
  const noSql = computed(()=>!!config.value.format)
  const last = {sql:'mysql', nosql:'mongodb'}
  const mode = computed({
    get:()=>noSql.value?'nosql':'sql',
    set:value=>{engine.value=last[value]},
  })
  const query = computed({
    get:()=>queries[engine.value]||'',
    set:text=>{queries[engine.value]=text},
  })
  const connection = reactive({})
  watch(engine, key=>{
    last[mode.value] = key
    Object.assign(connection,{address:'',port:config.value.port,database:config.value.database||'',username:'',password:'',
      secure:false,auth_mechanism:key==='impala'?'NOSASL':'PLAIN',auth_source:''})
  }, {immediate:true,flush:'sync'})
  const databaseValid = computed(()=>engine.value==='redis'?/^\d+$/.test(connection.database.trim()):!config.value.required||!!connection.database.trim())
  const validation = computed(()=>queryError(engine.value,query.value))
  const recipe = computed(()=>({db_type:engine.value,[noSql.value?'query':'sql']:query.value}))
  function settings() {
    const {address,port,database,secure,auth_mechanism,auth_source} = connection
    const data = {address,port,database,secure}
    if (['hive','impala'].includes(engine.value)) data.auth_mechanism = auth_mechanism
    if (engine.value==='mongodb' && auth_source.trim()) data.auth_source = auth_source.trim()
    return data
  }
  function restore(saved) {
    const key = saved.engine||saved.db_type
    if (!Object.hasOwn(databases,key)) return
    engine.value = key
    query.value = (noSql.value?saved.query:saved.sql)||''
    if (saved.connection) {
      for (const field of ['address','port','database','secure','auth_mechanism','auth_source']) {
        if (saved.connection[field]!=null) connection[field] = saved.connection[field]
      }
    }
  }
  return {engine,config,mode,noSql,query,connection,databaseValid,validation,recipe,settings,restore}
}
