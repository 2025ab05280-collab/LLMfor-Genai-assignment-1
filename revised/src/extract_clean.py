"""Optional Step 1 pipeline for raw PDFs when they become available.
Usage: pip install pymupdf langdetect; python src/extract_clean.py raw_pdfs extracted_txt
"""
import argparse,collections,hashlib,json,re
from pathlib import Path
import fitz
from langdetect import detect,DetectorFactory
DetectorFactory.seed=167
p=argparse.ArgumentParser();p.add_argument('pdf_dir',type=Path);p.add_argument('output_dir',type=Path);a=p.parse_args()
a.output_dir.mkdir(parents=True,exist_ok=True)
files=sorted(a.pdf_dir.rglob('*.pdf'));counts=collections.Counter();counts['PDFs found']=len(files);seen=set()
for file in files:
 try:
  with fitz.open(file) as pdf: text='\n\n'.join(page.get_text('text') for page in pdf)
 except Exception:counts['extraction errors']+=1;continue
 counts['extracted']+=1
 text=re.sub(r'\s+',' ',text).strip()
 if len(text.split())<100:counts['length rejected']+=1;continue
 counts['length passed']+=1
 digest=hashlib.sha256(text.casefold().encode()).hexdigest()
 if digest in seen:counts['duplicate rejected']+=1;continue
 seen.add(digest);counts['deduplicated']+=1
 try:language=detect(text[:5000])
 except Exception:language='und'
 if language!='en':counts['non-English rejected']+=1;continue
 counts['English retained']+=1
 (a.output_dir/(file.stem+'.txt')).write_text(text,encoding='utf8')
(a.output_dir/'step1_counts.json').write_text(json.dumps(dict(counts),indent=2),encoding='utf8')
print(json.dumps(dict(counts),indent=2))
