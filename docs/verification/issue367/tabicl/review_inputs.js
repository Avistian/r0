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
