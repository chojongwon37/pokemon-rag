from pathlib import Path
import unicodedata
import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

def read_pdf(source, name):
    name = unicodedata.normalize('NFC', name)
    return [{'file':name,'page':i,'text':' '.join((p.extract_text() or '').split())} for i,p in enumerate(PdfReader(source).pages,1)]

def load_pdfs(folder):
    return [p for f in sorted(Path(folder).glob('*.pdf'),key=lambda f:unicodedata.normalize('NFC',f.name)) for p in read_pdf(f,f.name)]

def make_chunks(pages,size=300,overlap=50):
    if not 0 <= overlap < size: raise ValueError('invalid overlap')
    out=[]
    for p in pages:
        for n,start in enumerate(range(0,len(p['text']),size-overlap),1):
            out.append({**p,'id':f"{Path(p['file']).stem}-p{p['page']}-{n}",'text':p['text'][start:start+size]})
            if start+size>=len(p['text']): break
    return out

def build_index(chunks):
    v=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,2))
    return {'vectorizer':v,'matrix':v.fit_transform([c['text'] for c in chunks]),'chunks':chunks}

def search(index,question,k=3):
    scores=(index['matrix'] @ index['vectorizer'].transform([question]).T).toarray().ravel()
    return [{'chunk':index['chunks'][i],'score':round(float(scores[i]),4)} for i in np.argsort(-scores,kind='stable')[:k]]

def build_prompt(question,results):
    lines=['[시스템] 너는 포켓몬 정보 도우미다.','아래 <자료>에 있는 내용만 근거로 답하라.','자료에 답이 없으면 "제공된 자료에서 찾을 수 없습니다"라고 말하라.','각 문장 끝에 근거 자료 번호를 [1]처럼 붙여라.','','<자료>']
    for i,r in enumerate(results,1):
        c=r['chunk']; lines.append(f"[{i}] ({c['file']} p.{c['page']}) {c['text']}")
    return '\n'.join(lines+['</자료>','',f'[질문] {question}'])
