from pathlib import Path
from io import BytesIO
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import rag as R
import analysis as A
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "tests"))
from check import run_cases

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='포켓몬 문서 RAG',layout='wide')
st.title('포켓몬 문서 RAG')
@st.cache_data
def base(): return R.load_pdfs(ROOT/'docs/pdf'), A.load_data(ROOT/'data/pokemon.csv')
pages,df=base()
uploads=st.sidebar.file_uploader('PDF 올리기',type=['pdf'],accept_multiple_files=True)
for f in uploads:
    try:
        if f.name in {p['file'] for p in pages}: st.sidebar.warning(f'중복 파일: {f.name}'); continue
        pages.extend(R.read_pdf(BytesIO(f.getvalue()),f.name))
    except Exception as e: st.sidebar.error(f'{f.name}: {e}')
chunks=R.make_chunks(pages); index=R.build_index(chunks)
files=sorted({p['file'] for p in pages})
st.sidebar.write(f'검색 대상: PDF {len(files)}개 · {len(pages)}쪽 · 청크 {len(chunks)}개')
STATS=A.STATS[:6]
def radar(series,key):
    fig=go.Figure()
    for name,values in series:
        vals=list(values); fig.add_trace(go.Scatterpolar(r=vals+vals[:1],theta=STATS+STATS[:1],fill='toself',name=name))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True)),margin=dict(l=35,r=35,t=35,b=35))
    st.plotly_chart(fig,use_container_width=True,key=key)
def stat_for(q):
    for s in ['특수공격','특수방어','HP','공격','방어','스피드','총합']:
        if s.lower() in q.lower(): return s
    if any(x in q for x in ['빠르','빨라','속도']): return '스피드'
    if '체력' in q: return 'HP'
    return '총합'
def type_for(q):
    compact=''.join(q.split())
    return next((t for t in A.TYPES if (t+'타입' if t in ['물','풀','독','땅','악'] else t) in compact),None)
def verify(q):
    stat=stat_for(q); names=A.find_pokemon(df,q); t=type_for(q)
    if names:
        for i,name in enumerate(names):
            row=df[df['이름']==name].iloc[0]; rank=A.stat_rank(df,name,stat)
            st.markdown(f'**{name}** · {stat} {row[stat]} · {rank["순위"]}위 · 상위 {rank["상위%"]}%')
            radar([(name,row[STATS])],f'pokemon_{i}')
    elif t:
        subset=df[(df['타입1']==t)|(df['타입2']==t)]
        st.write(f'{t} 타입 {A.type_counts(df)[t]}종 · {stat} 평균 {A.type_stat_mean(df,stat)[t]:.1f} · 전체 평균 {A.stat_stats(df,stat)["평균"]:.1f}')
        radar([(t,[A.type_stat_mean(df,s)[t] for s in STATS]),('전체',[A.stat_stats(df,s)['평균'] for s in STATS])],'answer_type')
        st.write(f'{t} 타입 {stat} 상위 5')
        st.dataframe(subset.nlargest(5,stat)[['이름','구분',stat]],hide_index=True)
    else: st.info('질문에서 포켓몬 이름이나 타입을 찾지 못했습니다. 포켓몬 이름 또는 타입을 포함해 질문하면 CSV 정답을 확인할 수 있습니다.')
chat,docs,stats,test=st.tabs(['채팅 RAG','문서와 청크','전체 통계','자체 테스트'])
with chat:
    q=st.chat_input('포켓몬에 대해 질문하세요')
    if q: st.session_state['question']=q
    q=st.session_state.get('question','')
    left,right=st.columns([3,2])
    if q:
        with left:
            with st.chat_message('user'): st.write(q)
            results=R.search(index,q)
            st.subheader('① 검색한 청크 3개')
            st.dataframe([{'순위':i,'출처':f"{r['chunk']['file']} p.{r['chunk']['page']}",'청크 id':r['chunk']['id'],'점수':r['score'],'내용':r['chunk']['text']} for i,r in enumerate(results,1)],hide_index=True)
            st.subheader('② RAG 프롬프트'); st.code(R.build_prompt(q,results),language=None)
        with right:
            st.subheader('③ 정답 확인 (CSV)'); verify(q)
    else: st.info('질문을 입력하면 검색 결과와 복사 가능한 RAG 프롬프트를 표시합니다.')
with docs:
    rows=[{'PDF':f,'쪽 수':sum(p['file']==f for p in pages),'청크 수':sum(c['file']==f for c in chunks)} for f in files]
    st.dataframe(rows+[{'PDF':'전체','쪽 수':len(pages),'청크 수':len(chunks)}],hide_index=True)
    f=st.selectbox('문서',files); selected=[p for p in pages if p['file']==f]
    n=st.selectbox('쪽',[p['page'] for p in selected]); p=next(p for p in selected if p['page']==n)
    st.write(p['text']); st.dataframe([{'청크 id':c['id'],'글자 수':len(c['text']),'내용':c['text']} for c in chunks if c['file']==f and c['page']==n],hide_index=True)
    a,b=index['matrix'].shape; st.write(f'색인: 청크 {a}개 × 글자 조각 {b}종')
with stats:
    cols=st.columns(4)
    for col,(label,value) in zip(cols,[('포켓몬 수',len(df)),('타입이 하나인 포켓몬 수',int(df['타입2'].isna().sum())),('총합 평균',A.stat_stats(df,'총합')['평균']),('공격과 방어의 상관계수',A.stat_corr(df,'공격','방어'))]): col.metric(label,value)
    l,r=st.columns(2)
    with l:
        counts=df['구분'].value_counts().rename_axis('구분').reset_index(name='수'); st.plotly_chart(px.pie(counts,names='구분',values='수',hole=.5,title='구분 비율'),key='donut',use_container_width=True)
        t=st.selectbox('비교할 타입',A.TYPES,index=A.TYPES.index('드래곤')); radar([(t,[A.type_stat_mean(df,s)[t] for s in STATS]),('전체',[A.stat_stats(df,s)['평균'] for s in STATS])],'stats_radar')
    with r:
        tc=A.type_counts(df).rename_axis('타입').reset_index(name='수'); st.plotly_chart(px.treemap(tc,path=['타입'],values='수',title='타입별 수'),key='treemap',use_container_width=True)
        st.plotly_chart(px.scatter(df,x='공격',y='방어',color='구분',hover_name='이름',title='공격 · 방어'),key='scatter',use_container_width=True)
with test:
    if st.button('자체 테스트 실행'): st.session_state['tests']=run_cases(R,A,str(ROOT))
    if 'tests' in st.session_state:
        rows=st.session_state['tests']; st.write(f"{sum(r['ok'] for r in rows)}/{len(rows)} 통과")
        st.dataframe([{'번호':r['no'],'단계':r['stage'],'확인하는 것':r['what'],'실제 결과':r['got'],'판정':'통과' if r['ok'] else '실패'} for r in rows],hide_index=True)
st.divider(); st.caption('14조')
