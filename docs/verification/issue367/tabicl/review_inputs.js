function auditTables() {
  const share=(count,total=1)=>(100*count/total).toFixed(2)+'%'
  const {original_categories:known,mixtures:m,fresh}=data.population
  const n=data.inputs['2500'].features
  el('origins').textContent='The original generators produced '+nums(known)+' known categorical columns out of '+
      nums(n)+' ('+share(known,n)+'). Marking a discrete column as categorical changes how it is read. It does not create new source data.'
  const sets=[['Four sources',m['10000']],['45% Native',m.native45],['History and Nine-wide',m['history-nine']],['Fresh pilot',fresh]]
  el('population').innerHTML=table(['Training set','Binary tasks','Typed features','Known categories'],sets.map(
    ([title,d])=>[title,share(d.binary,d.tables),share(d.declared,d.features),share(d.generated,d.features)]))
  el('scope').textContent='The first three rows count 10,000 source tables per seed over two seeds. The fresh pilot counts each of its '+
      nums(fresh.tables)+' sources once. It has '+nums(fresh.above_32)+' categorical columns with more than 32 observed levels.'
  el('raw').hidden=!data.raw
  if(!data.raw) return
  const models=[['Seed A',data.raw['paper-v2-10000-a']],['Seed B',data.raw['paper-v2-10000-b']],['Released',data.raw.released]]
  function classification(key,title) {
    return '<h3>'+title+'</h3>'+table(['Predictor','Accuracy','Brier','Log loss'],models.map(
      ([label,m])=>[label,share(m[key].accuracy),fmt(m[key].brier),fmt(m[key].log_loss)]))
  }
  el('losses').innerHTML='<p class="note">Original mix, one prediction per example. Each dataset counts equally. Lower Brier score and log loss are better.</p>'+
    classification('binary','Binary · 29 datasets')+classification('multiclass','Multiclass · 7 datasets')+
    '<h3>Regression · 12 datasets</h3>'+table(['Predictor','90% interval coverage'],
      models.map(([label,m])=>[label,share(m.regression.coverage90)]))
}

function renderScreen(schedule,task) {
  const d=data.screen
  el('screen').hidden=!(d&&schedule==='long')
  if(el('screen').hidden) return
  const mixes=[['10000','Four sources'],['native45','45% Native'],['history-nine','History and Nine-wide']]
  const variants=mixes.slice(1)
  const field={macro:'Equal task mean',binary:'Binary',multiclass:'Multiclass',regression:'Regression'}[task]
  const labels=new Map(mixes)
  const lower=variants.every(([k])=>d.effects[k].macro.per_seed.every(v=>v<0))
  const uncertain=variants.every(([k])=>d.effects[k].macro.interval[0]<=0&&d.effects[k].macro.interval[1]>=0)
  el('choice').textContent=d.chosen.length?
    d.chosen.map(k=>labels.get(k)).join(', ')+' passed the two-seed check with an adjusted interval above zero.':
    'Keep four sources as the control. '+(lower&&uncertain?
      'Both alternatives scored lower on the equal task mean for each seed. Both intervals include zero.':
      'The two alternatives failed the paired test for an improvement on the equal task mean.')
  el('mix-task').textContent=field+' · 10,000 steps'
  el('mix-table').innerHTML=table(['Training mix','Real','Synthetic'],
    mixes.map(([k,label])=>[label,fmt(mean(d.real[k],task)),fmt(mean(d.panel[k],task))]))
  el('mix-difference').innerHTML=intervals(variants.map(([k,label])=>[label,d.effects[k][task]]))
  el('mix-method').textContent=(task==='macro'?
    'Paired 97.5% intervals adjust for the two planned comparisons.':
    'Paired 95% intervals describe this task alone. The mixture decision uses the equal task mean.')+
    ' Each interval resamples datasets and keeps both seeds together. The middle of each track is zero.'
  el('mix-seeds').innerHTML=table(['Real data','Seed A','Seed B'],
    mixes.map(([k,label])=>[label,...d.real[k].map(p=>fmt(p[task]))]))+
    table(['Synthetic data','Seed A','Seed B'],
    mixes.map(([k,label])=>[label,...d.panel[k].map(p=>fmt(p[task]))]))
  const binary=d.binary.both
  el('mix-binary').innerHTML=table(['Predictor','Skill','AUC','Average precision'],
    [...mixes,['released','Released']].map(([k,label])=>[label,...['skill','auc','ap'].map(m=>{
       const a=binary.scores[k][m]
       return fmt(a.reduce((x,y)=>x+y,0)/a.length)
    })]))
  el('mix-minority').innerHTML=table(['Training mix','Minority','Other','Total'],variants.map(([k,label])=>{
    const v=binary.effects[k+'_minus_10000']
    return [label,...['minority','other','skill'].map(t=>diff(v[t].gain))]
  }))
}
