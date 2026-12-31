import test from 'node:test'
import assert from 'node:assert/strict'
import {databases,noSqlGroups,sqlEngines,useDatabaseImport} from '../src/database-import.js'

test('保留原有 SQL 类型，NoSQL 下的文档、键值、搜索和图数据库各有默认端口与独立示例',()=>{
  assert.deepEqual(sqlEngines,['mysql','starrocks','clickhouse','hive','impala','oracle','maxcompute'])
  const ports={mongodb:27017,redis:6379,elasticsearch:9200,neo4j:7687,nebula:9669,arangodb:8529}
  assert.deepEqual(Object.values(noSqlGroups).flat(),Object.keys(ports))
  const form=useDatabaseImport()
  for(const [key,port] of Object.entries(ports)){
    form.engine.value=key
    assert.equal(form.mode.value,'nosql')
    assert.equal(form.connection.port,port)
    assert.equal(form.query.value,'')
    for(const text of [databases[key].example,databases[key].dictionary]){
      form.query.value=text
      assert.deepEqual(form.recipe.value,{db_type:key,query:text})
      assert.equal(form.validation.value,'')
      if(databases[key].schema){
        const [field]=databases[key].schema.required
        assert.ok(JSON.parse(text)[field])
      }else assert.match(text,/\bRETURN\b/)
    }
  }
})

test('切换方式保留各库独立查询，凭据、认证参数和连接地址均不跨库携带',()=>{
  const form=useDatabaseImport()
  form.engine.value='impala'
  form.query.value='SELECT 1'
  assert.equal(form.settings().auth_mechanism,'NOSASL')
  form.mode.value='nosql'
  assert.equal(form.engine.value,'mongodb')
  assert.equal(form.query.value,'')
  form.query.value='{"collection":"客户"}'
  Object.assign(form.connection,{address:'localhost',database:'risk',username:'reader',password:'secret',secure:true,auth_source:'auth'})
  assert.deepEqual(form.settings(),{address:'localhost',port:27017,database:'risk',secure:true,auth_source:'auth'})
  assert.deepEqual(form.recipe.value,{db_type:'mongodb',query:'{"collection":"客户"}'})
  form.engine.value='neo4j'
  assert.equal(form.connection.username,'')
  assert.equal(form.connection.password,'')
  assert.equal(form.connection.auth_source,'')
  assert.deepEqual(form.settings(),{address:'',port:7687,database:'',secure:false})
  form.query.value='RETURN 1 AS n'
  form.mode.value='sql'
  assert.deepEqual(form.recipe.value,{db_type:'impala',sql:'SELECT 1'})
  form.mode.value='nosql'
  assert.deepEqual(form.recipe.value,{db_type:'neo4j',query:'RETURN 1 AS n'})
  form.engine.value='mongodb'
  assert.equal(form.query.value,'{"collection":"客户"}')
  assert.equal(form.connection.password,'')
})

test('恢复旧版 SQL 草稿及流程的 NoSQL 查询，忽略凭据和其他引擎的查询字段',()=>{
  const form=useDatabaseImport()
  form.restore({engine:'mysql',sql:'SELECT 2',connection:{port:3333,username:'reader',password:'secret'}})
  assert.deepEqual(form.recipe.value,{db_type:'mysql',sql:'SELECT 2'})
  assert.equal(form.connection.port,3333)
  assert.equal(form.connection.password,'')
  assert.equal(form.connection.username,'')
  form.restore({db_type:'arangodb',sql:'SELECT 1',query:'RETURN {id: 1}'})
  assert.equal(form.mode.value,'nosql')
  assert.deepEqual(form.recipe.value,{db_type:'arangodb',query:'RETURN {id: 1}'})
  form.restore({db_type:'redis',sql:'SELECT 1'})
  assert.equal(form.query.value,'')
})

test('校验数据库名、图空间、Redis 库编号、JSON 格式和必填查询字段',()=>{
  const form=useDatabaseImport()
  for(const key of ['mongodb','nebula','maxcompute']){
    form.engine.value=key
    assert.equal(form.databaseValid.value,false)
    form.connection.database='risk'
    assert.equal(form.databaseValid.value,true)
  }
  form.engine.value='redis'
  assert.equal(form.connection.database,'0')
  for(const invalid of ['-1','1.5','a','']){
    form.connection.database=invalid
    assert.equal(form.databaseValid.value,false)
  }
  form.connection.database='5'
  assert.equal(form.databaseValid.value,true)
  for(const [key,invalid] of Object.entries({
    redis:['{}','{"keys":[]}','{"keys":["a",2]}'],
    mongodb:['null','{"collection":" "}'],
    elasticsearch:['{','[]','{"index":false}'],
  })){
    form.engine.value=key
    for(const text of invalid){
      form.query.value=text
      assert.ok(form.validation.value)
    }
  }
})
