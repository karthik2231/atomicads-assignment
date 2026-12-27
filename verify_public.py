"""Check the published deliverables without the private assignment inputs."""
import csv, hashlib, json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs_v5_improved'
summary=json.loads((ROOT/'evaluation/summary.json').read_text())
def read(name):
 p=OUT/name
 assert hashlib.sha256(p.read_bytes()).hexdigest()==summary['published_output_sha256'][name], name
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def band(s):return 'relevant' if s>=70 else 'review' if s>=40 else 'irrelevant'
all_urls=set()
for log in ('match','miss'):
 rows=read(f'scored_{log}es.csv')
 assert len(rows)==10000
 assert list(rows[0])==['url','score','scored_from','reason']+(['matched_target'] if log=='match' else [])
 for row in rows:
  assert row['url'] and row['url'] not in all_urls
  all_urls.add(row['url'])
  assert 0<=int(row['score'])<=100
  assert row['scored_from'] in {'url','crawl','crawl_failed'}
  assert row['reason']
  if log=='match':
   target=row['matched_target'].rstrip('/')
   assert target and (row['url']==target or row['url'].startswith(target+'/'))
 assert dict(Counter(band(int(r['score'])) for r in rows))==summary['distributions'][log]['after']
recs=read('recommendations.csv')
assert list(recs[0])==['target','action','level','score','url_count','sampled_count','reason']
assert len(recs)==16 and len({(r['target'],r['action']) for r in recs})==16
assert Counter(r['action'] for r in recs)=={'add':10,'remove':6}
assert all(0<=int(r['score'])<=100 and int(r['url_count'])>0 and int(r['sampled_count'])>0 and r['level'] in ('site','section','page') for r in recs)
print('Public deliverables PASS: 20,000 unique URLs, 16 proposals, all three hashes verified.')
print('Full private verification requires the authorized submission ZIP.')
