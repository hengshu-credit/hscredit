// 使用 playwright-cli run-code --filename 调用，页面由 benchmark_web.py --browser 启动。
async page => {
  await page.setViewportSize({width:1440,height:900})
  await page.addInitScript(()=>{
    window.slow=[]
    new PerformanceObserver(list=>window.slow.push(...list.getEntries().map(e=>[e.startTime,e.duration]))).observe({type:'longtask',buffered:true})
    document.addEventListener('click',()=>window.lastClick=performance.now(),true)
  })
  await page.reload()
  const region=page.getByRole('region',{name:'数据预览',exact:true})
  const first=region.locator('tbody tr td').first()
  await first.waitFor({state:'visible'})
  const measure=async (expected,initial=false)=>{
    await page.waitForFunction(value=>{
      const root=document.querySelector('[aria-label="数据预览"]')
      return root.querySelector('tbody tr td')?.textContent.trim()===String(value)
        && (value!==0||root.querySelector('tbody tr:nth-child(100) td')?.textContent.trim()==='99'||root.textContent.includes('20条/页'))
    },expected)
    const data=await region.evaluate(async (el,initial)=>{
      await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))
      const start=initial?0:window.lastClick
      const res=performance.getEntriesByType('resource').filter(r=>r.name.includes('/preview?')).at(-1)
      return {ms:Math.round(performance.now()-start),api:Math.round(res.duration),bytes:res.transferSize,
        cells:el.querySelectorAll('td').length,nodes:el.querySelectorAll('*').length,
        longest:Math.round(Math.max(0,...window.slow.filter(([t])=>t>=start-5).map(([,d])=>d)))}
    },initial)
    return data
  }
  const start=await measure(0,true)
  await region.getByText('20条/页',{exact:true}).click()
  await page.getByRole('option',{name:'100条/页',exact:true}).click()
  await region.locator('tbody tr:nth-child(100) td').first().waitFor({state:'attached'})
  const hundred=await measure(0)
  const pages=[]
  for(let i=1;i<=5;i++){
    await region.getByRole('button',{name:'下一页',exact:true}).click()
    pages.push(await measure(i*100))
  }
  return {start,hundred,pages}
}
