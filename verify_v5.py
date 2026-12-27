"""Verify the final submission and optionally regenerate compact evaluation reports.

This does not crawl, invoke BGE, use annotation labels for scoring, or mutate
any annotation. The before-predictions CSV is a frozen reference for comparison.
"""
import argparse,csv,hashlib,json,sqlite3
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs_v5_improved'
BASE=ROOT/'outputs_v5_fresh_base'
EV=ROOT/'evaluation'
CACHE=ROOT/'cache/crawl_cache_v5_fresh.sqlite'
ANN={'human_review_v5_fresh_140_original.csv':'23163525f9527d2ba2d2bb8314e66f98aad4762341d503bffeb92a788b1bb1fd',
     'AtomicAds_V5_Fresh_Human_Review_Audit_Corrected.csv':'5973f1277f06cb53fcdd42abc9af82aa990d2da19e316bc604560d64aab45af9',
     'human_review_v3_100_labeled.csv':'f2eb534619fa4c881c7c7940102a1ac811ab920e4363774c4d821ec08b0d3cb8'}
BANDS=('relevant','review','irrelevant')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')
def write(p,rs):
 if not rs:raise ValueError('Nothing to write')
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def band(score):return 'relevant' if score>=70 else 'review' if score>=40 else 'irrelevant'
def matched(u,targets):
 # Raw URL prefix matching with exact slash boundary. Repeated slashes/trailing slash
 # normalization is as used by supplied dataset (no schemes, no query strings).
 parts=u.rstrip('/').split('/')
 return next(('/'.join(parts[:i]) for i in range(len(parts),0,-1) if '/'.join(parts[:i]) in targets),None)
def metrics(ann,pred):
 c={a:{b:0 for b in BANDS} for a in BANDS}
 for row in ann:
  v=row['human_label'];u=row['url']
  if v in BANDS:c[v][pred[u]['band']]+=1
 n=sum(sum(x.values()) for x in c.values());correct=sum(c[x][x] for x in BANDS)
 out={'n':n,'correct':correct,'agreement':correct/n,'matrix':c}
 for b in BANDS:
  tp=c[b][b]; p=tp/sum(c[x][b] for x in BANDS) if sum(c[x][b] for x in BANDS) else 0
  r=tp/sum(c[b].values()) if sum(c[b].values()) else 0
  out[b]={'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0}
 return out
def verify(write_reports=False):
 orig=load(BASE/'evaluation/run_manifest.json');m=load(OUT/'evaluation/run_manifest.json')
 assert orig['embedding_backend'].startswith('bge:') and m['base_backend']==orig['embedding_backend']
 assert m['new_embedding_inference'] is False and m['new_network_requests']==0
 assert sha(BASE/'evaluation/run_manifest.json')==m['base_manifest_sha256']
 for name,h in orig['input_hashes'].items():assert sha(ROOT/'data/raw'/name)==h
 for name,h in orig['output_hashes'].items():assert sha(BASE/name.replace('\\','/'))==h
 for name,h in m['input_hashes'].items():assert sha(ROOT/name.replace('\\','/'))==h
 for name,h in m['base_diagnostics_sha256'].items():assert sha(BASE/'diagnostics'/name)==h
 for name,h in m['source_hashes'].items():assert sha(ROOT/'src/atomicads'/name)==h
 for name,h in m['config_hashes'].items():assert sha(ROOT/'config'/name)==h
 assert sha(ROOT/'main_v5.py')==m['entrypoint_sha256']
 for name,h in m['output_hashes'].items():assert sha(OUT/name.replace('\\','/'))==h,name
 assert sha(CACHE)==m['cache_sha256']==orig['cache_sha256']
 for name,h in ANN.items():assert sha(EV/name)==h,name
 with sqlite3.connect(CACHE.as_uri()+'?mode=ro',uri=True) as con:
  assert con.execute('PRAGMA quick_check').fetchone()[0]=='ok'
  cache_count=con.execute('SELECT count(*) FROM crawl_cache').fetchone()[0]
 targetrows=rows(ROOT/'data/raw/target_list.csv')
 ts={r['target'].rstrip('/') for r in targetrows}
 assert len(targetrows)==1000 and len(ts)==1000
 before={r['url']:r for r in rows(EV/'before_v5_fresh_predictions.csv')}
 current={};dists={};raw_by={};changed=[]
 for log in ('match','miss'):
  raw=rows(ROOT/'data/raw'/f'{log}_log.csv')
  preds=rows(OUT/f'scored_{log}es.csv'); diag=rows(OUT/'diagnostics'/f'{log}_diagnostics.csv')
  assert len(raw)==len(preds)==len(diag)==10000
  assert list(preds[0])==['url','score','scored_from','reason']+(['matched_target'] if log=='match' else [])
  for a,r,d in zip(raw,preds,diag):
   u=a['url']; assert u==r['url']==d['url'] and u not in current
   assert int(a['sampled_count'])==int(d['sampled_count']) and before[u]['log']==log
   assert r['scored_from'] in ('url','crawl','crawl_failed')
   assert 0<=int(r['score'])<=100 and d['band']==band(int(r['score']))
   assert all(r[k]==d[k] for k in ('score','scored_from','reason')) and r['reason']
   t=matched(u,ts)
   if log=='match':assert t is not None and r['matched_target'].rstrip('/')==t,(u,t,r['matched_target'])
   else:assert t is None
   d['log']=log;current[u]=d;raw_by[u]=a
   b=before[u]
   if any(d[k]!=b[k] for k in ('score','band','geo_status')):
    changed.append({'url':u,'log':log,'previous_score':b['score'],'updated_score':d['score'],'previous_classification':b['band'],'updated_classification':d['band'],'previous_geo':b['geo_status'],'updated_geo':d['geo_status'],'scored_from':d['scored_from'],'applied_rule':d['v5_rule'],'reason_for_change':d['reason']})
  dists[log]={'before':dict(Counter(r['band'] for r in before.values() if r['log']==log)), 'after':dict(Counter(r['band'] for r in diag))}
 assert len(current)==len(before)==20000 and set(current)==set(before)
 recs=rows(OUT/'recommendations.csv');assert list(recs[0])==['target','action','level','score','url_count','sampled_count','reason']
 add={r['target'].rstrip('/') for r in recs if r['action']=='add'};remove={r['target'].rstrip('/') for r in recs if r['action']=='remove'}
 assert len(add)+len(remove)==len(recs) and remove<=ts and not add&remove
 for r in recs:
  t=r['target'].rstrip('/'); log='match' if r['action']=='remove' else 'miss'
  covered=[u for u,d in current.items() if d['log']==log and (u==t or u.startswith(t+'/'))]
  assert len(covered)==int(r['url_count']) and sum(int(raw_by[u]['sampled_count']) for u in covered)==int(r['sampled_count'])
 new_ts=ts-remove|add
 assert new_ts=={r['target'].rstrip('/') for r in rows(OUT/'diagnostics/proposed_target_list.csv')}
 sim=load(OUT/'evaluation/simulation_summary.json')
 lost=removed=recovered=introduced=0
 for u,d in current.items():
  c=int(raw_by[u]['sampled_count']); hit=matched(u,new_ts) is not None
  if d['log']=='match' and not hit:
   if d['band']=='relevant':lost+=c
   elif d['band']=='irrelevant':removed+=c
  elif d['log']=='miss' and hit:
   if d['band']=='relevant':recovered+=c
   elif d['band']=='irrelevant':introduced+=c
 assert (lost,removed,recovered,introduced)==tuple(sim[k] for k in ('relevant_traffic_lost','irrelevant_traffic_removed','relevant_traffic_recovered','irrelevant_traffic_introduced'))
 assert lost==0 and introduced==0
 evals={};remaining=[]
 for name,filename in list(zip(('original','audited','historical'),ANN)):
  a=rows(EV/filename); b=metrics(a,before); n=metrics(a,current)
  if name!='historical':assert len(a)==140 and b['n']==137
  regressions=sum(r['human_label'] in BANDS and before[r['url']]['band']==r['human_label'] and current[r['url']]['band']!=r['human_label'] for r in a)
  fixed=sum(r['human_label'] in BANDS and before[r['url']]['band']!=r['human_label'] and current[r['url']]['band']==r['human_label'] for r in a)
  evals[name]={'before':b,'after':n,'regressions':regressions,'resolved':fixed}
  if name=='audited':
   for r in a:
    u=r['url'];d=current[u]
    if r['human_label'] in BANDS and r['human_label']!=d['band']:
     remaining.append({**r,'previous_band':before[u]['band'],'new_band':d['band'],'new_score':d['score'],'scored_from':d['scored_from'],'reason':d['reason']})
 assert evals['original']['before']['correct']==65 and evals['audited']['before']['correct']==77
 summary={'passed':True,'input_urls':len(current),'targets':len(ts),'cache_records':cache_count,'recommendations':len(recs),'additions':len(add),'removals':len(remove),'changed_score_band_or_geo':len(changed),'band_changes':sum(x['previous_classification']!=x['updated_classification'] for x in changed),'distributions':dists,'evaluation':evals,'simulation':sim,'evidence_sources':dict(Counter(r['scored_from'] for r in current.values())),'annotation_sha256':ANN}
 if write_reports:
  dump(EV/'final_verification.json',summary)
  write(EV/'V5_Changed_Predictions.csv',changed);write(EV/'V5_Remaining_Disagreements.csv',remaining)
  cmp=[]
  def comp(metric,b,a):cmp.append(dict(metric=metric,before_v5_fresh=b,after_v5_improved=a))
  for name,e in evals.items():
   b,n=e['before'],e['after']
   comp(name+' annotation agreement',f"{b['correct']}/{b['n']} ({b['agreement']:.2%})",f"{n['correct']}/{n['n']} ({n['agreement']:.2%})")
   comp(name+' regressions',0,e['regressions']);comp(name+' resolved',0,e['resolved'])
   comp(name+' confusion matrix',json.dumps(b['matrix']),json.dumps(n['matrix']))
   for label in BANDS:
    for met in ('precision','recall','f1'):comp(f'{name} {label} {met}',round(b[label][met],4),round(n[label][met],4))
  for log in dists:
   for label in BANDS:comp(f'{log} {label} URLs',dists[log]['before'].get(label,0),dists[log]['after'].get(label,0))
  oldsim=load(EV/'before_v5_fresh_simulation.json')
  for k in ('removals_count','additions_count','old_irrelevant_traffic','relevant_traffic_lost','irrelevant_traffic_removed','relevant_traffic_recovered','irrelevant_traffic_introduced'):comp(k,oldsim[k],sim[k])
  comp('changed score/band/geo',0,len(changed));comp('changed bands',0,summary['band_changes'])
  comp('review rate (20,000 URLs)',f"{sum(x['before'].get('review',0) for x in dists.values())/20000:.2%}",f"{sum(x['after'].get('review',0) for x in dists.values())/20000:.2%}")
  write(EV/'V5_Before_After_Comparison.csv',cmp)
 return summary
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--write-reports',action='store_true');a=p.parse_args()
 print(json.dumps(verify(a.write_reports),indent=2))
