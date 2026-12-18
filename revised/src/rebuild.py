"""Audit existing pairs and reconstruct packed training inputs from supplied clean text.
Usage: python src/rebuild.py --stage audit [--stage pack] [--stage all]
Packing requires: pip install transformers pyarrow. No LLM calls are made.
"""
import argparse, collections, hashlib, json, random, re, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'
REPORTS = ROOT/'reports'
MODEL = 'Qwen/Qwen2.5-0.5B'
SEED = 167
PROMPT_FOR_FUTURE_GENERATION = '''Read only the source text below. Generate varied, grounded question-answer pairs in JSON with instruction and response keys. Include factual, procedural, and comparative questions when supported. Each response must be a concise 1–3 sentence answer in your own words. Do not copy text verbatim. Target 30–80 words where the source supports it; reject questions that cannot be answered accurately in at least 30 words. Cite the source document and applicable section when available. Do not invent dates, thresholds, exceptions, or comparisons. SOURCE: {source_text}'''

def words(s): return re.findall(r"\b[\w]+(?:[-’'][\w]+)*\b", s)
def norm(s): return re.findall(r'[a-z0-9]+',s.lower())
def kind(q):
 q=q.lower().strip()
 if any(x in q for x in (' compared with ',' compared to ',' difference between ',' differ from ',' versus ',' vs. ',' contrast ',' relative to ',' compare ')): return 'comparative'
 if q.startswith(('how must ','how should ','how can ','what steps','what procedure','what process','how does a ','how do ')): return 'procedural'
 return 'factual or other'
def prefix(s,n=3): return ' '.join(norm(s)[:n])
def read_rows(path):
 with path.open(encoding='utf8') as f:
  return [json.loads(line) for line in f if line.strip()]
def save_rows(path,rows):
 with path.open('w',encoding='utf8') as f:
  for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
def corpus():
 z=zipfile.ZipFile(ROOT/'domain_corpus.zip')
 return {Path(n).stem:z.read(n).decode('utf8','replace') for n in z.namelist() if n.endswith('.txt')}
def overlap(response,grams,n=12):
 a=norm(response)
 if len(a)<n or not grams:return 0
 return sum(tuple(a[i:i+n]) in grams for i in range(len(a)-n+1)) / (len(a)-n+1)
def audit():
 REPORTS.mkdir(exist_ok=True)
 src=corpus(); rows=read_rows(DATA/'original_instruction_dataset.jsonl'); accepted=[]; rejected=[]; seen=set()
 grams_by_doc={}
 for doc in {r.get("source_doc","") for r in rows} & src.keys():
  t=norm(src[doc]); grams_by_doc[doc]={tuple(t[j:j+12]) for j in range(len(t)-11)}
 for i,r in enumerate(rows):
  q=r.get('instruction','').strip();a=r.get('response','').strip();doc=r.get('source_doc',''); reasons=[]
  if not q or not a:reasons.append('empty field')
  if doc not in src:reasons.append('source missing')
  if len(a.split())<30:reasons.append('response under 30 words')
  if len(re.split(r'[.!?]+(?:\s|$)',a.strip()))-1>3:reasons.append('over three sentences; review manually')
  key=tuple(norm(q));
  if key in seen: reasons.append('duplicate question')
  seen.add(key)
  ratio=overlap(a,grams_by_doc.get(doc,set()))
  if ratio>.20:reasons.append('source overlap above 20%; manual rewrite required')
  r=dict(r);r['_audit']={'word_count':len(a.split()),'source_12gram_overlap':round(ratio,3),'question_type':kind(q)}
  (rejected if reasons else accepted).append((i,r,reasons))
 # Audited data is only machine screened; do not equate it to human verified data.
 clean=[{k:v for k,v in r.items() if k!='_audit'} for _,r,_ in accepted]
 save_rows(ROOT/'instruction_dataset.jsonl',clean)
 random.Random(SEED).shuffle(clean);cut=int(len(clean)*.8)
 save_rows(DATA/'train.jsonl',clean[:cut]);save_rows(DATA/'eval.jsonl',clean[cut:])
 templates=collections.Counter(prefix(r['response'],2) for r in rows)
 qs=collections.Counter(prefix(r['instruction'],3) for r in rows)
 issues=collections.Counter(reason for _,_,rr in rejected for reason in rr)
 report={'original_pairs':len(rows),'machine_screened_pairs':len(clean),'train':cut,'eval':len(clean)-cut,'distinct_source_docs':len({r['source_doc'] for r in rows}), 'corpus_text_files':len(src),'rejection_reasons':dict(issues),'top_response_prefixes':templates.most_common(20),'top_question_prefixes':qs.most_common(20),'response_prefixes_exceeding_20_percent':[[k,v,round(v/len(rows),3)] for k,v in templates.items() if v/len(rows)>.2], 'question_prefixes_exceeding_20_percent':[[k,v,round(v/len(rows),3)] for k,v in qs.items() if v/len(rows)>.2],'question_types':dict(collections.Counter(kind(r['instruction']) for r in rows)),'generation_prompt_provenance':'Historical prompt unavailable. Prompt above is proposed for future regeneration, NOT a record of prior generation.', 'quality_caveat':'Machine screening does not verify factual correctness or paraphrasing; rejected rows are retained in original dataset.'}
 (REPORTS/'audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
 with (REPORTS/'manual_review.csv').open('w',encoding='utf8') as f:
  import csv
  w=csv.writer(f);w.writerow(['original_row','question_type','source_doc','instruction','response','12gram_overlap','human_verdict','human_notes'])
  for i,r,_ in random.Random(SEED).sample(accepted,min(15,len(accepted))):w.writerow([i,kind(r['instruction']),r['source_doc'],r['instruction'],r['response'],r['_audit']['source_12gram_overlap'],'PENDING',''])
 with (REPORTS/'rejected.jsonl').open('w',encoding='utf8') as f:
  for i,r,reasons in rejected:f.write(json.dumps({'row':i,'reasons':reasons,'pair':r},ensure_ascii=False)+'\n')
 print(json.dumps(report,indent=2))

def pack():
 from transformers import AutoTokenizer
 import pyarrow as pa, pyarrow.parquet as pq
 src=corpus();tok=AutoTokenizer.from_pretrained(MODEL);docs=sorted(src)
 # A stable, document-level 90/10 partition before tokenization prevents train/eval leakage.
 rng=random.Random(SEED);rng.shuffle(docs);split=int(len(docs)*.9)
 stats={'model':MODEL,'documents':len(docs),'train_docs':split,'eval_docs':len(docs)-split,'context_length':1024,'start_token':tok.bos_token or '<|im_start|>','end_token':tok.eos_token or '<|im_end|>'}
 DATA.mkdir(exist_ok=True)
 for label,names in [('train',docs[:split]),('eval',docs[split:])]:
  stream=[];lengths=[]
  for name in names:
   ids=tok(src[name],add_special_tokens=False)['input_ids'];lengths.append(len(ids))
   stream.append(tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids('<|im_start|>'))
   stream.extend(ids)
   stream.append(tok.eos_token_id if tok.eos_token_id is not None else tok.convert_tokens_to_ids('<|im_end|>'))
  chunks=[stream[j:j+1024] for j in range(0,len(stream)-1023,1024)]
  pq.write_table(pa.table({'input_ids':pa.array(chunks,type=pa.list_(pa.int32()))}),DATA/(label+'_packed.parquet'))
  stats[label]={'tokens':len(stream),'mean_document_tokens':round(sum(lengths)/len(lengths),1),'packed_sequences':len(chunks),'unused_tail_tokens':len(stream)%1024}
 (REPORTS/'packing.json').write_text(json.dumps(stats,indent=2),encoding='utf8');print(json.dumps(stats,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['audit','pack','all'],default='audit');a=p.parse_args()
 if a.stage in ('audit','all'):audit()
 if a.stage in ('pack','all'):pack()
